"""Quantized loading with torchao through transformers' ``TorchAoConfig``: the
Linear weights become int8 and the composed model still computes its loss."""

from pathlib import Path

import torch

# torchao is in its own dependency group, outside the environment that ty reads.
from torchao.quantization import (  # ty: ignore[import-not-found]
    Int8WeightOnlyConfig,
)
from transformers import TorchAoConfig

from dlmkit.models import DiffusionLanguageModel, mdlm_config


def _loss(model: DiffusionLanguageModel) -> torch.Tensor:
    ids = torch.randint(0, 63, (4, 16), generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        loss = model(input_ids=ids, generator=torch.Generator().manual_seed(3)).loss
    assert loss is not None
    return loss


def test_int8_weight_only_loading(tmp_path: Path) -> None:
    torch.manual_seed(0)
    config = mdlm_config(
        vocab_size=64, hidden_size=64, num_layers=2, num_heads=4, cond_dim=16,
        dropout=0.0,
    )  # fmt: skip
    model = DiffusionLanguageModel(config)
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.05 * torch.randn(parameter.shape, generator=generator))
    model.save_pretrained(tmp_path)
    whole = DiffusionLanguageModel.from_pretrained(tmp_path)
    quantized = DiffusionLanguageModel.from_pretrained(
        tmp_path, quantization_config=TorchAoConfig(Int8WeightOnlyConfig())
    )
    qkv = quantized.network.get_submodule("backbone.blocks.0.attn_qkv").weight
    assert "Int8" in type(qkv).__name__  # torchao's tensor subclass
    expected, actual = _loss(whole), _loss(quantized)
    assert bool(torch.isfinite(actual))
    assert not torch.equal(actual, expected)
    # int8 weights with one scale per row: a small change of the loss.
    torch.testing.assert_close(actual, expected, rtol=0, atol=0.05)
