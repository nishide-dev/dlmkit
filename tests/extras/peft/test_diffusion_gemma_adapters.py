"""PEFT on DiffusionGemma, for inference, at a tiny size with random weights on
the CPU (float32, SDPA attention, eager experts, one thread).

- A ``PeftModel`` around DLMKit's ``DiffusionGemmaForBlockDiffusion`` is bound
  as it is: the method sees the model inside it. Its predictions are those of
  transformers' own generation calls on an object of transformers' own class
  with the same weights and adapters, bit for bit, and differ from the
  predictions without the adapters; with the adapters disabled they are the
  latter's bits. The same holds after the adapters are merged, and after they
  are saved and read again.
- Around transformers' own class, which has no call of DLMKit's, it is refused
  by ``predict`` and by the sampler before the model runs.
- Target modules named ``q_proj`` alone also match the vision tower's
  attention, whose layers PEFT does not adapt: it raises. ``TEXT_TARGETS``
  names the text encoder's and the decoder's layers only.

The adapters here hold seeded random values: nothing is trained, and the
method's objective refuses the loss.
"""

from collections.abc import Iterator
from pathlib import Path
from typing import Any, TypeVar, cast

import pytest
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from peft.tuners.lora import Linear as LoraLinear
from torch import Tensor
from transformers.models.diffusion_gemma import DiffusionGemmaForBlockDiffusion

from dlmkit.evaluation import CountdownPrompted, evaluate
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods.presets import diffusion_gemma_method, diffusion_gemma_sampler
from dlmkit.models import DiffusionGemmaForBlockDiffusion as OwnDiffusionGemma
from dlmkit.samplers import DiffusionGemmaSampler
from tests.baseline import inputs
from tests.models.ports import test_diffusion_gemma as port
from tests.samplers import test_diffusion_gemma_sampler as port_sampler
from tests.support import small_diffusion_gemma as small
from tests.support.bits import assert_same_bits

# The suite's configuration does not turn warnings into errors; this does.
pytestmark = pytest.mark.filterwarnings("error")

V, C = small.V, small.C
LAYERS = len(small.LAYER_TYPES)

TEXT_TARGETS = (
    r"model\.(encoder\.language_model|decoder)\.layers\.\d+"
    r"\.self_attn\.(q_proj|v_proj|o_proj)"
)
"""The attention projections of the text encoder and of the decoder, as a
regular expression that PEFT matches against the whole module name."""


@pytest.fixture(autouse=True)
def _one_thread() -> Iterator[None]:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        yield
    torch.set_num_threads(threads)


def lora(targets: str | list[str]) -> LoraConfig:
    return LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=targets)


def upstream() -> DiffusionGemmaForBlockDiffusion:
    """transformers' own class; the same weights at every call."""
    return small.upstream(torch.float32)


def own() -> OwnDiffusionGemma:
    """DLMKit's class with those weights."""
    return small.own(upstream())


def assert_same_prediction(actual: Any, expected: Any, what: str) -> None:
    for field in ("logits", "log_probs"):
        mine, theirs = getattr(actual, field), getattr(expected, field)
        assert mine is not None and theirs is not None, field
        assert_same_bits(mine, theirs, f"{what}: {field}")
        # Equal bits let a NaN match a NaN; none is expected here.
        assert not bool(theirs.isnan().any()), f"{what}: {field}"


Model = TypeVar("Model", bound=DiffusionGemmaForBlockDiffusion)


def adapted(model: Model) -> tuple[Model, PeftModel]:
    """``model`` with adapters of seeded random values on the text layers, in
    eval mode, and the ``PeftModel`` around it."""
    peft_model = get_peft_model(model, lora(TEXT_TARGETS))
    assert isinstance(peft_model, PeftModel)
    generator = torch.Generator().manual_seed(8)
    with torch.no_grad():
        for name, parameter in peft_model.named_parameters():
            if "lora_" in name:
                parameter.copy_(0.2 * torch.randn(parameter.shape, generator=generator))
    return model, peft_model.eval()


SAME_NAME = (
    r"DiffusionGemmaForBlockDiffusion.*load the model with its subclass of the "
    r"same name, dlmkit\.models\.DiffusionGemmaForBlockDiffusion\.from_pretrained"
)


def test_adapters_on_transformers_own_class_are_refused_before_it_runs() -> None:
    model, peft_model = adapted(upstream())
    calls: list[str] = []
    for part in (model, model.model.encoder, model.model.decoder):
        part.register_forward_pre_hook(lambda *_: calls.append("forward"))
    bound = diffusion_gemma_method(vocab_size=V).bind(peft_model)
    assert bound.network is model
    with pytest.raises(IncompatibleComponentsError, match=SAME_NAME):
        bound.predict(small.state(small.tokens(2, 5 + C, seed=62), 5))
    generator = torch.Generator().manual_seed(0)
    before = generator.get_state()
    with pytest.raises(IncompatibleComponentsError, match=SAME_NAME):
        DiffusionGemmaSampler(**port_sampler._options(3)).sample_bound(
            bound,
            prompt_ids=small.tokens(2, 5, seed=62),
            seq_len=5 + C,
            generator=generator,
        )
    assert torch.equal(generator.get_state(), before)
    assert calls == []


def test_a_target_that_matches_the_vision_tower_is_refused_by_peft() -> None:
    model = own()
    matched = [name for name, _ in model.named_modules() if name.endswith(".q_proj")]
    assert any(name.startswith("model.encoder.vision_tower.") for name in matched)
    with pytest.raises(ValueError, match=r"not supported"):
        get_peft_model(model, lora(["q_proj"]))


def test_the_text_targets_adapt_the_text_layers_only() -> None:
    model, peft_model = adapted(own())
    # PEFT puts the adapters into the object it is given.
    assert peft_model.get_base_model() is model
    layers = [n for n, m in model.named_modules() if isinstance(m, LoraLinear)]
    assert sorted(layers) == sorted(
        f"{part}.layers.{index}.self_attn.{name}"
        for part in ("model.encoder.language_model", "model.decoder")
        for index in range(LAYERS)
        for name in ("q_proj", "v_proj", "o_proj")
        # A full-attention layer has no v_proj: its values are the keys'.
        if name != "v_proj" or small.LAYER_TYPES[index] == "sliding_attention"
    )


@pytest.mark.parametrize("prompt", [5, 13], ids=["inside", "beyond"])
def test_the_adapted_model_predicts_with_the_adapters(
    prompt: int,
) -> None:
    method = diffusion_gemma_method(vocab_size=V)
    tokens = small.tokens(2, prompt + C, seed=63)
    state = small.state(tokens, prompt)
    with torch.no_grad():
        base = method.bind(own()).predict(state)
    model, peft_model = adapted(own())
    bound = method.bind(peft_model)
    assert bound.network is model
    with torch.no_grad():
        mine = bound.predict(state)
        with peft_model.disable_adapter():
            assert_same_prediction(bound.predict(state), base, "disabled")
        assert_same_prediction(bound.predict(state), mine, "enabled again")
    # transformers' generation calls on its own class with the same adapters.
    reference, _ = adapted(upstream())
    encoder, canvas = port._publisher_call(
        reference,
        port._publisher_cache(reference),
        tokens[:, :prompt],
        tokens[:, prompt:],
    )
    logits, without = cast(Tensor, mine.logits), cast(Tensor, base.logits)
    assert_same_bits(logits[:, :prompt], encoder, "clean positions")
    assert_same_bits(logits[:, prompt:], canvas, "canvas")
    # The adapters of the encoder and of the decoder both have an effect.
    assert not torch.equal(logits[:, :prompt], without[:, :prompt])
    assert not torch.equal(logits[:, prompt:], without[:, prompt:])


@pytest.mark.parametrize("use_cache", [True, False], ids=["cache", "no-cache"])
def test_the_sampler_runs_the_adapted_model(use_cache: bool) -> None:
    """The tokens and the number of calls of transformers' ``generate`` on its
    own class with the same adapters, which are not those without the
    adapters. The same from the ``PeftModel`` alone, whose method is the one
    the class inside it declares."""
    _, peft_model = adapted(own())
    bound = diffusion_gemma_method(vocab_size=V).bind(peft_model)
    prompt = small.tokens(2, 5, seed=75)
    options = port_sampler._options(6, use_cache=use_cache)
    sampled = DiffusionGemmaSampler(**options).sample_bound(
        bound,
        prompt_ids=prompt,
        seq_len=5 + 2 * C,
        generator=torch.Generator().manual_seed(76),
    )
    reference, _ = adapted(upstream())
    expected, calls, _ = port_sampler._routine(reference, prompt, 2, 76, options)
    assert torch.equal(sampled.tokens, expected)
    assert sampled.nfe == calls
    alone = DiffusionGemmaSampler(**options).sample(
        peft_model,
        prompt_ids=prompt,
        seq_len=5 + 2 * C,
        generator=torch.Generator().manual_seed(76),
    )
    assert torch.equal(alone.tokens, expected) and alone.nfe == calls
    without, _, _ = port_sampler._routine(upstream(), prompt, 2, 76, options)
    assert not torch.equal(expected, without)


def test_the_adapted_model_is_evaluated_with_the_defaults_of_the_class_inside() -> None:
    """The whole record, with the tokens, and the generator's state are those of
    the preset method and sampler given; the tokens are not those without the
    adapters."""
    _, peft_model = adapted(own())
    task = CountdownPrompted(
        [([3, 5, 7], 8)],
        tokenizer=inputs.CharacterTokenizer(),
        gen_length=256,  # one canvas of the published length
        system_prompt="Solve.",
    )

    def run(given: Any, **options: Any) -> tuple[Any, Tensor]:
        generator = torch.Generator().manual_seed(77)
        result = evaluate(given, task, generator=generator, keep_tokens=True, **options)
        return result.to_dict(), generator.get_state()

    record, state = run(
        peft_model,
        method=diffusion_gemma_method(vocab_size=V),
        sampler=diffusion_gemma_sampler(),
    )
    declared, after = run(peft_model)
    assert declared == record and torch.equal(after, state)
    with peft_model.disable_adapter():
        without, _ = run(peft_model)
    assert without["tokens"] != record["tokens"]


def test_merged_adapters_predict_as_transformers_merged_ones() -> None:
    """``merge_and_unload`` gives DLMKit's object back, without the adapters'
    modules and with their product in its weights."""
    model, peft_model = adapted(own())
    merged = cast(Any, peft_model).merge_and_unload()
    assert merged is model
    assert not any(isinstance(module, LoraLinear) for module in model.modules())
    _, reference_peft = adapted(upstream())
    reference = cast(Any, reference_peft).merge_and_unload()
    tokens = small.tokens(2, 5 + C, seed=63)
    bound = diffusion_gemma_method(vocab_size=V).bind(merged)
    plain = diffusion_gemma_method(vocab_size=V).bind(own())
    state = small.state(tokens, 5)
    with torch.no_grad():
        logits = cast(Tensor, bound.predict(state).logits)
        without = cast(Tensor, plain.predict(state).logits)
    encoder, canvas = port._publisher_call(
        reference, port._publisher_cache(reference), tokens[:, :5], tokens[:, 5:]
    )
    assert_same_bits(logits[:, :5], encoder, "clean positions")
    assert_same_bits(logits[:, 5:], canvas, "canvas")
    assert not torch.equal(logits, without)


def test_saved_adapters_are_read_onto_either_class(tmp_path: Path) -> None:
    """Adapters saved from DLMKit's class, read onto a new object of DLMKit's
    class and onto one of transformers', and the other way round."""
    state = small.state(small.tokens(2, 5 + C, seed=63), 5)
    method = diffusion_gemma_method(vocab_size=V)
    model, peft_model = adapted(own())
    peft_model.save_pretrained(str(tmp_path / "own"))
    _, theirs = adapted(upstream())
    theirs.save_pretrained(str(tmp_path / "upstream"))
    with torch.no_grad():
        expected = method.bind(peft_model).predict(state)
    for source in ("own", "upstream"):
        again = PeftModel.from_pretrained(own(), str(tmp_path / source)).eval()
        with torch.no_grad():
            assert_same_prediction(method.bind(again).predict(state), expected, source)
    onto = PeftModel.from_pretrained(upstream(), str(tmp_path / "own")).eval()
    values = onto.get_base_model().state_dict()
    assert values.keys() == model.state_dict().keys()
    for name, value in model.state_dict().items():
        assert_same_bits(values[name], value, name)


def test_the_loss_of_the_adapted_model_is_refused() -> None:
    _, peft_model = adapted(own())
    bound = diffusion_gemma_method(vocab_size=V).bind(peft_model)
    with pytest.raises(ValueError, match=r"for inference only: its objective"):
        bound(input_ids=small.tokens(2, 5 + C, seed=61))
