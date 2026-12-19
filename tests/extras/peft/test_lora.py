"""LoRA through the PEFT API on a composed model: training only the adapters,
saving and reloading them (losses and samples bitwise equal), merging."""

from pathlib import Path
from typing import Any

import pytest
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch import Tensor

from dlmkit.models import DDiTConfig, DDiTModel, DiffusionLanguageModel, mdlm_config
from dlmkit.samplers import MaskedAncestralSampler
from dlmkit.schedules import LinearTimeGrid

MASK = 31


def base(path: Path) -> DiffusionLanguageModel:
    """A tiny MDLM with random weights, saved to ``path`` and read back."""
    torch.manual_seed(0)
    config = mdlm_config(
        vocab_size=MASK + 1, hidden_size=32, num_layers=2, num_heads=2, cond_dim=16,
        dropout=0.0,
    )  # fmt: skip
    model = DiffusionLanguageModel(config)
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        # A random output layer, so that the predictions are not uniform.
        for parameter in model.parameters():
            parameter.add_(0.1 * torch.randn(parameter.shape, generator=generator))
    model.save_pretrained(path)
    return DiffusionLanguageModel.from_pretrained(path)


def lora() -> LoraConfig:
    return LoraConfig(r=4, lora_alpha=8, target_modules=["attn_qkv", "attn_out"])


def batch() -> Tensor:
    return torch.randint(0, MASK, (4, 10), generator=torch.Generator().manual_seed(2))


def loss(model: Any) -> Tensor:
    return model(input_ids=batch(), generator=torch.Generator().manual_seed(3)).loss


def sample(model: Any) -> Tensor:
    """Masked ancestral sampling from all-masked sequences, fixed generator."""
    sampler = MaskedAncestralSampler(LinearTimeGrid(num_steps=4))
    generator = torch.Generator().manual_seed(4)
    return sampler.sample(model, batch_size=3, seq_len=10, generator=generator).tokens


def trained_adapter(path: Path) -> PeftModel:
    model = get_peft_model(base(path / "base"), lora())
    model.train()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=1e-2
    )
    for _ in range(2):
        optimizer.zero_grad()
        loss(model).backward()
        optimizer.step()
    return model.eval()


def test_only_the_adapters_train(tmp_path: Path) -> None:
    reference = base(tmp_path / "reference")
    model = trained_adapter(tmp_path)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    assert trainable and all("lora_" in name for name in trainable)
    frozen = {
        name.removeprefix("base_model.model.").replace(".base_layer", ""): p
        for name, p in model.named_parameters()
        if "lora_" not in name
    }
    for name, value in reference.named_parameters():
        assert torch.equal(frozen[name], value), name
    assert not torch.equal(loss(model), loss(reference.eval()))


def test_a_reloaded_adapter_gives_the_same_losses_and_samples(tmp_path: Path) -> None:
    model = trained_adapter(tmp_path)
    model.save_pretrained(str(tmp_path / "adapter"))
    assert (tmp_path / "adapter" / "adapter_model.safetensors").is_file()
    reloaded = PeftModel.from_pretrained(
        DiffusionLanguageModel.from_pretrained(tmp_path / "base"), tmp_path / "adapter"
    ).eval()
    assert torch.equal(loss(reloaded), loss(model))
    assert torch.equal(sample(reloaded), sample(model))
    assert not torch.equal(
        sample(reloaded),
        sample(DiffusionLanguageModel.from_pretrained(tmp_path / "base")),
    )


def test_the_peft_wrapper_generates_through_the_composed_model(
    tmp_path: Path,
) -> None:
    # PEFT's wrapper hands `generate` to the wrapped model with the adapters
    # in place, so it samples as the sampler does on the wrapper.
    model = trained_adapter(tmp_path)
    sampler = MaskedAncestralSampler(LinearTimeGrid(num_steps=4))
    out = model.generate(
        sampler=sampler,
        batch_size=3,
        seq_len=10,
        generator=torch.Generator().manual_seed(4),
    )
    assert torch.equal(out.tokens, sample(model))


def test_merge_and_unload_gives_a_composed_model_that_saves(tmp_path: Path) -> None:
    model = trained_adapter(tmp_path)
    expected = loss(model)
    merged = model.merge_and_unload()
    assert type(merged) is DiffusionLanguageModel
    torch.testing.assert_close(loss(merged), expected, rtol=1e-5, atol=1e-6)
    merged.save_pretrained(tmp_path / "merged")
    reloaded = DiffusionLanguageModel.from_pretrained(tmp_path / "merged")
    assert torch.equal(loss(reloaded), loss(merged))
    assert torch.equal(sample(reloaded), sample(merged))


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


@pytest.mark.parametrize("target", [["attn_qkv"], ["attn_qkv", "attn_out"]])
def test_explicit_target_modules_name_the_networks_layers(target: list[str]) -> None:
    torch.manual_seed(0)
    model = DiffusionLanguageModel(
        mdlm_config(vocab_size=16, hidden_size=16, num_layers=1, num_heads=2,
                    cond_dim=8)
    )  # fmt: skip
    peft_model = get_peft_model(model, LoraConfig(r=2, target_modules=target))
    wrapped = {
        name.rsplit(".", 1)[-1]
        for name, module in peft_model.named_modules()
        if hasattr(module, "lora_A")
    }
    assert wrapped == set(target)


def test_capabilities_are_read_from_the_network_peft_leaves_in_place(
    tmp_path: Path,
) -> None:
    # PEFT wraps the whole composed model and replaces layers inside the
    # network, not the network itself, so its class-level declaration holds.
    from dlmkit.protocols import check_capabilities
    from dlmkit.types import DiffusionState

    class NeedsStructure:
        requires_network = ("attention_structure", "position_ids")

    model = get_peft_model(base(tmp_path), lora())
    inner = model.get_base_model()
    assert isinstance(inner, DiffusionLanguageModel)
    check_capabilities(NeedsStructure(), network=inner.network, process=inner.process)
    block = torch.arange(10) // 5
    state = DiffusionState(
        x=batch(),
        t=torch.full((4,), 0.5),
        attention_structure=(block[None, :] <= block[:, None])[None, None],
        position_ids=torch.arange(10)[None],
    )
    with torch.no_grad():
        assert inner.predict(state).log_probs is not None


def test_an_elf_model_with_adapters_takes_its_self_conditioning_input() -> None:
    # PEFT replaces layers inside the ELF network, not the network, so the
    # network still declares self-conditioning, and the adapter on the layer
    # that reads the input sees it.
    from dlmkit.objectives import ELFState
    from dlmkit.samplers import ELFSampler
    from tests.models.test_diffusion_language_model import _elf, _randomized

    torch.manual_seed(0)
    # Random weights, so that the zero-initialised output head gives an output.
    model = _randomized(DiffusionLanguageModel(_elf())).eval()
    width = model.network.config.embedding_dim
    generator = torch.Generator().manual_seed(5)
    state = ELFState(
        x=torch.randn(2, 6, width, generator=generator),
        t=torch.tensor([0.3, 0.6]),
        decode=torch.tensor([False, False]),
        self_condition=torch.randn(2, 6, width, generator=generator),
        guidance_scale=torch.ones(2),
    )
    with torch.no_grad():
        before = model.predict(state).x0
    assert before is not None
    peft_model = get_peft_model(
        model, LoraConfig(r=2, target_modules=["qkv", "self_cond_proj"])
    )
    inner = peft_model.get_base_model()
    assert isinstance(inner, DiffusionLanguageModel)
    with torch.no_grad():
        # The adapters start at zero, so the prediction is unchanged.
        adapted = inner.predict(state).x0
        assert adapted is not None and torch.equal(adapted, before)
        for name, parameter in peft_model.named_parameters():
            if "self_cond_proj.lora_B" in name:
                parameter.fill_(0.5)
        changed = inner.predict(state).x0
        assert changed is not None and not torch.equal(changed, before)
        out = peft_model.generate(
            sampler=ELFSampler(2, gamma=1.0, guidance_scale=1.0),
            batch_size=2,
            seq_len=6,
            generator=torch.Generator().manual_seed(4),
        )
    assert out.tokens.shape == (2, 6)
