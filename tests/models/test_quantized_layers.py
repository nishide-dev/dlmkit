"""Networks whose Linear layers store their weights as integers, as
bitsandbytes' 8-bit and 4-bit layers do, give those layers their input in a
floating-point dtype (the layers cast it themselves)."""

from collections.abc import Callable
from typing import Any

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from dlmkit.models import DDiTConfig, DDiTModel, TransformerConfig, TransformerModel


class _IntegerLinear(nn.Module):
    """A Linear layer with an int8 weight and a float32 scale per row."""

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        scale = linear.weight.detach().abs().amax(dim=1, keepdim=True) / 127 + 1e-12
        weight = torch.round(linear.weight.detach() / scale).to(torch.int8)
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.scale = nn.Parameter(scale, requires_grad=False)
        self.bias = linear.bias

    def forward(self, x: Tensor) -> Tensor:
        if not x.is_floating_point():
            raise TypeError(f"the input must be floating point, got {x.dtype}")
        weight = self.weight.float() * self.scale
        return F.linear(x.float(), weight, self.bias).to(x.dtype)


def _quantize(module: nn.Module) -> nn.Module:
    for name, child in module.named_children():
        if isinstance(child, nn.Linear):
            setattr(module, name, _IntegerLinear(child))
        else:
            _quantize(child)
    return module


def _ddit(**options: Any) -> nn.Module:
    config = DDiTConfig(
        hidden_size=16, num_layers=1, num_heads=2, cond_dim=8, **options
    )
    return DDiTModel(config)


def _transformer(**options: Any) -> nn.Module:
    return TransformerModel(
        TransformerConfig(hidden_size=16, num_layers=1, num_heads=2, **options)
    )


@pytest.mark.parametrize(
    "network",
    [
        lambda: _ddit(vocab_size=8),
        lambda: _ddit(embedding_dim=4, time_conditioning=True),
        lambda: _transformer(vocab_size=8),
        lambda: _transformer(embedding_dim=4),
    ],
    ids=["ddit", "ddit-latents", "transformer", "transformer-latents"],
)
def test_integer_weights_get_a_floating_point_input(
    network: Callable[[], nn.Module],
) -> None:
    torch.manual_seed(0)
    model = _quantize(network())
    t = torch.tensor([0.2, 0.7])
    if model.reads_tokens:
        out = model(input_ids=torch.randint(0, 8, (2, 5)), timesteps=t)
    else:
        out = model(latents=torch.randn(2, 5, 4), timesteps=t)
    assert out.logits.is_floating_point()
    assert bool(torch.isfinite(out.logits).all())
