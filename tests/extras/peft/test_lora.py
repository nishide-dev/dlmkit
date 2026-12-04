"""LoRA through the PEFT API on a composed model: training only the adapters,
saving and reloading them (losses and samples bitwise equal), merging."""

import itertools
from pathlib import Path
from typing import Any

import pytest
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from torch import Tensor

from dlmkit.functional.masked import ancestral_step, unmask_probability
from dlmkit.models import DiffusionLMModel, mdlm_config

MASK = 31


def base(path: Path) -> DiffusionLMModel:
    """A tiny MDLM with random weights, saved to ``path`` and read back."""
    torch.manual_seed(0)
    config = mdlm_config(
        vocab_size=MASK + 1, hidden_size=32, num_layers=2, num_heads=2, cond_dim=16,
        dropout=0.0,
    )  # fmt: skip
    model = DiffusionLMModel(config)
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        # A random output layer, so that the predictions are not uniform.
        for parameter in model.parameters():
            parameter.add_(0.1 * torch.randn(parameter.shape, generator=generator))
    model.save_pretrained(path)
    return DiffusionLMModel.from_pretrained(path)


def lora() -> LoraConfig:
    return LoraConfig(r=4, lora_alpha=8, target_modules=["attn_qkv", "attn_out"])


def batch() -> Tensor:
    return torch.randint(0, MASK, (4, 10), generator=torch.Generator().manual_seed(2))


def loss(model: Any) -> Tensor:
    return model(input_ids=batch(), generator=torch.Generator().manual_seed(3)).loss


@torch.no_grad()
def sample(model: Any, *, steps: int = 4) -> Tensor:
    """Ancestral sampling of masked diffusion from all-masked sequences."""
    generator = torch.Generator().manual_seed(4)
    schedule = model.process.schedule
    x = torch.full((3, 10), MASK)
    times = torch.linspace(1.0, 0.0, steps + 1)
    for t, s in itertools.pairwise(times):
        log_probs = model(input_ids=x, timesteps=t.expand(3)).log_probs
        p = unmask_probability(schedule.alpha(s), schedule.alpha(t)).expand(3)
        x = ancestral_step(log_probs, x, p, MASK, generator=generator)
    return x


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
        DiffusionLMModel.from_pretrained(tmp_path / "base"), tmp_path / "adapter"
    ).eval()
    assert torch.equal(loss(reloaded), loss(model))
    assert torch.equal(sample(reloaded), sample(model))
    assert not torch.equal(
        sample(reloaded), sample(DiffusionLMModel.from_pretrained(tmp_path / "base"))
    )


def test_merge_and_unload_gives_a_composed_model_that_saves(tmp_path: Path) -> None:
    model = trained_adapter(tmp_path)
    expected = loss(model)
    merged = model.merge_and_unload()
    assert type(merged) is DiffusionLMModel
    torch.testing.assert_close(loss(merged), expected, rtol=1e-5, atol=1e-6)
    merged.save_pretrained(tmp_path / "merged")
    reloaded = DiffusionLMModel.from_pretrained(tmp_path / "merged")
    assert torch.equal(loss(reloaded), loss(merged))
    assert torch.equal(sample(reloaded), sample(merged))


@pytest.mark.parametrize("target", [["attn_qkv"], ["attn_qkv", "attn_out"]])
def test_explicit_target_modules_name_the_networks_layers(target: list[str]) -> None:
    torch.manual_seed(0)
    model = DiffusionLMModel(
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
