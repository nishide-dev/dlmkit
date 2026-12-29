"""A PEFT ``PeftModel`` bound to a method: the declarations are read from the
base model, every network call goes through the ``PeftModel``, and the
gradients reach the adapters; a reloaded adapter gives the same losses and
samples; ``all-linear`` leaves out the output layer. Nothing here needs
Lightning or Accelerate's trainer."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch import Tensor, nn

from dlmkit.evaluation import (
    EvaluationResult,
    HeldOutBatchOneLoss,
    MaskedLikelihoodBound,
    UnconditionalGeneration,
    evaluate,
    evaluate_bound,
)
from dlmkit.methods import (
    BoundMethod,
    DiffusionMethod,
    diffucoder_sampler,
    dream_method,
    llada_method,
    llada_sampler,
    mdlm_method,
    nemotron_diffusion_method,
    nemotron_diffusion_sampler,
    nemotron_sigma_distilled_sampler,
    nemotron_sigma_method,
    nemotron_sigma_sampler,
)
from dlmkit.methods.method import unwrapped
from dlmkit.models import ELF, MDLM, DDiTConfig, DDiTModel, DreamModel, MDLMConfig
from dlmkit.objectives import ELFState
from dlmkit.protocols import check_capabilities
from dlmkit.samplers import ELFSampler, MaskedAncestralSampler, StepSampler
from dlmkit.schedules import LinearTimeGrid
from dlmkit.types import DiffusionState
from tests.baseline import inputs, weighted
from tests.baseline.inputs import EOS
from tests.support import bound_families as families
from tests.support.bits import assert_same_bits
from tests.support.bound_methods import Counter, check_routing, network


def test_a_peft_model_is_called_through_its_wrapper() -> None:
    inner = network(dropout=0.0)
    adapted = get_peft_model(
        inner, LoraConfig(r=4, lora_alpha=8, target_modules=["qkv", "attn_out"])
    )
    # get_peft_model keeps the model and injects the adapters into it.
    assert adapted.get_base_model() is inner
    assert unwrapped(adapted) is inner
    check_routing(adapted, inner)
    # The adapters (zero in B at the start) are trained: their gradients flow.
    assert all(
        p.grad is not None for n, p in adapted.named_parameters() if "lora_" in n
    )


# --- a tiny MDLM --------------------------------------------------------------------

MASK = 31


def base(path: Path) -> MDLM:
    """A tiny MDLM with random weights, saved to ``path`` and read back."""
    torch.manual_seed(0)
    model = MDLM(
        MDLMConfig(
            vocab_size=MASK + 1, hidden_dim=32, n_blocks=2, n_heads=2, cond_dim=16,
            dropout=0.0,
        )
    )  # fmt: skip
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        # A random output layer, so that the predictions are not uniform.
        for parameter in model.parameters():
            parameter.add_(0.1 * torch.randn(parameter.shape, generator=generator))
    model.save_pretrained(path)
    return MDLM.from_pretrained(path)


def lora() -> LoraConfig:
    return LoraConfig(r=4, lora_alpha=8, target_modules=["attn_qkv", "attn_out"])


def bind(model: nn.Module) -> BoundMethod:
    return mdlm_method(mask_token_id=MASK).bind(model)


def batch() -> Tensor:
    return torch.randint(0, MASK, (4, 10), generator=torch.Generator().manual_seed(2))


def loss(model: BoundMethod) -> Tensor:
    value = model(input_ids=batch(), generator=torch.Generator().manual_seed(3)).loss
    assert value is not None
    return value


def sample(model: BoundMethod) -> Tensor:
    """Masked ancestral sampling from all-masked sequences, fixed generator."""
    sampler = MaskedAncestralSampler(LinearTimeGrid(num_steps=4))
    generator = torch.Generator().manual_seed(4)
    return sampler.sample_bound(
        model, batch_size=32, seq_len=10, generator=generator
    ).tokens


def test_a_reloaded_adapter_gives_the_same_losses_and_samples(tmp_path: Path) -> None:
    adapted = get_peft_model(base(tmp_path / "base"), lora())
    assert isinstance(adapted, PeftModel)
    trained = bind(adapted).train()
    optimizer = torch.optim.AdamW(
        [p for p in trained.parameters() if p.requires_grad], lr=1e-2
    )
    for _ in range(2):
        optimizer.zero_grad()
        loss(trained).backward()
        optimizer.step()
    trained.eval()
    adapted.save_pretrained(str(tmp_path / "adapter"))
    assert (tmp_path / "adapter" / "adapter_model.safetensors").is_file()
    reloaded = bind(
        PeftModel.from_pretrained(
            MDLM.from_pretrained(tmp_path / "base"), tmp_path / "adapter"
        )
    ).eval()
    without = bind(MDLM.from_pretrained(tmp_path / "base")).eval()
    assert torch.equal(loss(reloaded), loss(trained))
    assert not torch.equal(loss(trained), loss(without))
    assert torch.equal(sample(reloaded), sample(trained))
    assert not torch.equal(sample(reloaded), sample(without))


class Declaring(MDLM):
    """A class that declares MDLM's method and a sampler."""

    def default_method(self) -> DiffusionMethod:
        return mdlm_method(mask_token_id=MASK)

    def default_sampler(self) -> MaskedAncestralSampler:
        return MaskedAncestralSampler(LinearTimeGrid(num_steps=4))


def declaring(path: Path) -> Declaring:
    """The tiny MDLM as a class that declares its defaults."""
    model = Declaring(base(path).config)
    model.load_state_dict(MDLM.from_pretrained(path).state_dict())
    return model.eval()


def with_random_adapters(model: nn.Module) -> nn.Module:
    adapted = get_peft_model(model, lora()).eval()
    generator = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for name, parameter in adapted.named_parameters():
            if "lora_" in name:
                parameter.add_(torch.randn(parameter.shape, generator=generator))
    return adapted


def test_the_evaluation_takes_a_peft_model_with_or_without_the_components(
    tmp_path: Path,
) -> None:
    """The defaults are read from the base model; the calls go through the
    ``PeftModel``, so the adapters act."""
    model = declaring(tmp_path)
    tasks = (
        UnconditionalGeneration(num_samples=3, seq_len=10),
        MaskedLikelihoodBound(batch().tolist(), num_time_samples=2),
        HeldOutBatchOneLoss(batch().tolist(), num_replicates=2),
    )

    def record(call: Callable[..., EvaluationResult], given: Any, **options: Any):
        seeded = torch.Generator().manual_seed(4)
        return [
            call(given, task, generator=seeded, **options[task.kind]) for task in tasks
        ]

    sampler = model.default_sampler()
    chosen: dict[str, Any] = {
        "generation": {"sampler": sampler, "keep_tokens": True},
        "model_scoring": {},
    }
    plain = record(evaluate_bound, bind(model), **chosen)
    adapted = with_random_adapters(model)
    expected = record(evaluate_bound, bind(adapted), **chosen)
    assert expected[0].tokens != plain[0].tokens
    assert expected[1].metrics != plain[1].metrics
    method = {"method": mdlm_method(mask_token_id=MASK)}
    given = {kind: {**options, **method} for kind, options in chosen.items()}
    declared = {"generation": {"keep_tokens": True}, "model_scoring": {}}
    for options in (given, declared):
        actual = record(evaluate, adapted, **options)
        assert [r.to_json() for r in actual] == [r.to_json() for r in expected]


def test_a_sampler_takes_a_peft_model_with_or_without_the_method(
    tmp_path: Path,
) -> None:
    """The default is read from the base model; the calls go through the
    ``PeftModel``, so the adapters act."""
    model = declaring(tmp_path)
    plain = sample(bind(model))
    adapted = with_random_adapters(model)
    expected = sample(bind(adapted))
    assert not torch.equal(expected, plain)

    sampler = MaskedAncestralSampler(LinearTimeGrid(num_steps=4))
    canvas: dict[str, Any] = {"batch_size": 32, "seq_len": 10}
    method = mdlm_method(mask_token_id=MASK)
    for given in ({"method": method}, {}):
        for call in (
            sampler.sample,
            StepSampler(sampler.scheduler(adapted, **given)).sample,
        ):
            seeded = torch.Generator().manual_seed(4)
            out = call(adapted, generator=seeded, **canvas, **given)
            assert torch.equal(out.tokens, expected)


def test_all_linear_leaves_out_a_token_networks_output_layer() -> None:
    """PEFT's ``all-linear`` leaves out the layer ``get_output_embeddings``
    names, as for transformers' language models."""
    torch.manual_seed(0)
    network = DDiTModel(
        DDiTConfig(vocab_size=16, hidden_size=16, num_layers=1, num_heads=2,
                   cond_dim=8)
    )  # fmt: skip
    peft_model = get_peft_model(network, LoraConfig(r=2, target_modules="all-linear"))
    wrapped = {
        name for name, module in peft_model.named_modules() if hasattr(module, "lora_A")
    }
    assert wrapped
    assert not any(name.endswith(".head") for name in wrapped)


def test_capabilities_are_read_from_the_network_peft_leaves_in_place(
    tmp_path: Path,
) -> None:
    # PEFT replaces layers inside the network, not the network itself, so its
    # class-level declaration holds.
    class NeedsStructure:
        requires_network = ("attention_structure", "position_ids")

    bound = bind(get_peft_model(base(tmp_path), lora()))
    assert isinstance(bound.network, MDLM)
    check_capabilities(NeedsStructure(), network=bound.network, process=bound.process)
    block = torch.arange(10) // 5
    state = DiffusionState(
        x=batch(),
        t=torch.full((4,), 0.5),
        attention_structure=(block[None, :] <= block[:, None])[None, None],
        position_ids=torch.arange(10)[None],
    )
    with torch.no_grad():
        assert bound.predict(state).log_probs is not None


def test_an_elf_model_with_adapters_takes_its_self_conditioning_input() -> None:
    # PEFT replaces layers inside the ELF network, not the network, so the
    # network still declares self-conditioning, and the adapter on the layer
    # that reads the input sees it.
    plain = families.bound("elf").eval()
    assert isinstance(plain.network, ELF)
    generator = torch.Generator().manual_seed(5)
    shape = (2, 6, plain.network.encoder.config.d_model)
    state = ELFState(
        x=torch.randn(shape, generator=generator),
        t=torch.tensor([0.3, 0.6]),
        decode=torch.tensor([False, False]),
        self_condition=torch.randn(shape, generator=generator),
        guidance_scale=torch.ones(2),
    )
    with torch.no_grad():
        before = plain.predict(state).x0
    assert before is not None
    peft_model = get_peft_model(
        plain.network, LoraConfig(r=2, target_modules=["attn.qkv", "self_cond_proj"])
    )
    bound = plain.method.bind(peft_model).eval()
    with torch.no_grad():
        # The adapters start at zero, so the prediction is unchanged.
        adapted = bound.predict(state).x0
        assert adapted is not None and torch.equal(adapted, before)
        for name, parameter in peft_model.named_parameters():
            if "self_cond_proj.lora_B" in name:
                parameter.fill_(0.5)
        changed = bound.predict(state).x0
        assert changed is not None and not torch.equal(changed, before)
        out = ELFSampler(2, gamma=1.0, guidance_scale=1.0).sample_bound(
            bound,
            batch_size=2,
            seq_len=6,
            generator=torch.Generator().manual_seed(4),
        )
    assert out.tokens.shape == (2, 6)


# --- a class with defaults and a generate ---------------------------------------------


def _adapted(family: Callable[[], BoundMethod]) -> tuple[PeftModel, nn.Module]:
    """A small model of ``family`` with trained-looking LoRA adapters, and the
    same model without them."""
    torch.manual_seed(0)
    base = family().network
    adapted = get_peft_model(base, LoraConfig(r=2, target_modules=["q_proj", "v_proj"]))
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, parameter in adapted.named_parameters():
            if "lora_B" in name:
                parameter.normal_(generator=generator)
    assert isinstance(adapted, PeftModel)
    return adapted.eval(), family().network.eval()


def test_an_adapted_llada_samples_and_generates_with_its_class_defaults() -> None:
    """The defaults are read from the model inside; the sampler calls the
    ``PeftModel``. ``PeftModel`` hands ``generate`` to the model inside, whose
    layers are the adapted ones, so the tokens are the same."""
    adapted, plain = _adapted(weighted.llada)
    prompt = torch.tensor([[5, 6, 7], [0, 8, 9]])
    mask = torch.tensor([[1, 1, 1], [0, 1, 1]])
    options: dict[str, Any] = {
        "prompt_ids": prompt,
        "attention_mask": mask,
        "seq_len": 11,
    }
    counted = Counter(adapted)

    def sample(model: nn.Module, **given: Any) -> Tensor:
        generator = torch.Generator().manual_seed(2)
        sampler = llada_sampler()
        return sampler.sample(model, generator=generator, **options, **given).tokens

    declared = sample(adapted)
    assert counted.calls == 128
    method = llada_method(mask_token_id=MASK)
    assert_same_bits(declared, sample(adapted, method=method), "tokens")
    generated = adapted.generate(
        prompt,
        mask,
        max_new_tokens=8,
        generator=torch.Generator().manual_seed(2),
    )
    assert_same_bits(generated, declared, "tokens")
    assert not torch.equal(sample(plain), declared)


def test_the_record_of_an_adapted_llada_is_that_of_the_defaults_written() -> None:
    adapted, _ = _adapted(weighted.llada)

    def record(**given: Any) -> str:
        return evaluate(
            adapted,
            UnconditionalGeneration(num_samples=2, seq_len=6),
            generator=torch.Generator().manual_seed(2),
            **given,
        ).to_json()

    method = llada_method(mask_token_id=MASK)
    assert record() == record(method=method, sampler=llada_sampler())


def test_an_adapted_dream_generates_with_the_end_it_is_given() -> None:
    """As for LLaDA, but for the sampler, which is never chosen: the tokens of
    ``generate`` with DiffuCoder's ``eps`` are those of its sampler on the
    ``PeftModel``, and the record is that of the method written."""
    adapted, plain = _adapted(weighted.dream)
    prompt = torch.tensor([[5, 6, 7], [0, 8, 9]])
    mask = torch.tensor([[1, 1, 1], [0, 1, 1]])
    counted = Counter(adapted)

    def sample(model: nn.Module, **given: Any) -> Tensor:
        return (
            diffucoder_sampler()
            .sample(
                model,
                prompt_ids=prompt,
                attention_mask=mask,
                seq_len=11,
                generator=torch.Generator().manual_seed(2),
                **given,
            )
            .tokens
        )

    declared = sample(adapted)
    assert counted.calls == 512
    method = dream_method(mask_token_id=MASK)
    assert_same_bits(declared, sample(adapted, method=method), "tokens")
    options: dict[str, Any] = {"max_new_tokens": 8}
    generated = adapted.generate(
        prompt,
        mask,
        eps=1e-12,
        generator=torch.Generator().manual_seed(2),
        **options,
    )
    assert_same_bits(generated, declared, "tokens")
    # At temperature 0 the adapters show in the tokens.
    options |= {"eps": 1e-3, "steps": 4, "temperature": 0.0}
    assert isinstance(plain, DreamModel)
    unadapted = plain.generate(prompt, mask, **options)
    assert isinstance(unadapted, Tensor)
    assert not torch.equal(unadapted, adapted.generate(prompt, mask, **options))
    del options["eps"]
    with pytest.raises(TypeError, match="for DiffuCoder"):
        adapted.generate(prompt, mask, **options)

    def record(**given: Any) -> str:
        return evaluate(
            adapted,
            UnconditionalGeneration(num_samples=2, seq_len=6),
            sampler=diffucoder_sampler(),
            generator=torch.Generator().manual_seed(2),
            **given,
        ).to_json()

    assert record() == record(method=method)


def test_an_adapted_nemotron_diffusion_generates_with_its_class_defaults() -> None:
    """As for LLaDA, but for the width: the tokens of ``generate`` end where the
    longest row does."""
    adapted, plain = _adapted(weighted.nemotron)
    prompt = torch.tensor([[5, 6, 7], [4, 8, 9]])
    sampler = nemotron_diffusion_sampler(eos_token_id=EOS, pad_token_id=EOS)
    options: dict[str, Any] = {"prompt_ids": prompt, "seq_len": 35}
    counted = Counter(adapted)
    declared = sampler.sample(adapted, **options)
    assert counted.calls == declared.nfe
    method = nemotron_diffusion_method(mask_token_id=MASK)
    written = sampler.sample(adapted, method=method, **options)
    assert_same_bits(declared.tokens, written.tokens, "tokens")
    assert declared.lengths is not None
    end = int(declared.lengths.max())
    generated = adapted.generate(prompt, max_new_tokens=32)
    assert_same_bits(generated, declared.tokens[:, :end], "tokens")
    assert not torch.equal(sampler.sample(plain, **options).tokens, declared.tokens)


@pytest.mark.parametrize("distilled", [False, True])
def test_an_adapted_sigma_generates_with_its_class_defaults(distilled: bool) -> None:
    """As for LLaDA, with the sampler of the configuration of the model inside,
    distilled or not."""
    adapted, plain = _adapted(lambda: weighted.sigma(seed=20, distilled=distilled))
    prompt = torch.tensor([[5, 6, 7]])
    steps = inputs.SIGMA_STEPS
    sampler = (
        nemotron_sigma_distilled_sampler(steps)
        if distilled
        else nemotron_sigma_sampler()
    )
    counted = Counter(adapted)

    def sample(model: nn.Module, **given: Any) -> Any:
        generator = torch.Generator().manual_seed(2)
        options: dict[str, Any] = {"prompt_ids": prompt, "seq_len": 3 + 128}
        return sampler.sample(model, generator=generator, **options, **given)

    declared = sample(adapted)
    assert counted.calls == declared.nfe
    written = sample(adapted, method=nemotron_sigma_method())
    assert_same_bits(declared.tokens, written.tokens, "tokens")
    generated = adapted.generate(prompt, generator=torch.Generator().manual_seed(2))
    assert_same_bits(generated, declared.tokens, "tokens")
    assert not torch.equal(sample(plain).tokens, declared.tokens)
