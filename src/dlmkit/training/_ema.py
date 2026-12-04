"""The exponential moving average of a model's weights, shared by the
Lightning callback and the ``Trainer`` callback (no Lightning here)."""

from collections.abc import Mapping

import torch
from torch import Tensor, nn


def accumulator_dtype(like: Tensor) -> torch.dtype:
    """The dtype of the average of ``like``: float64 for float64, float32 for
    other floating-point dtypes, ``like``'s own otherwise."""
    if not like.is_floating_point():
        return like.dtype
    return torch.float64 if like.dtype == torch.float64 else torch.float32


def accumulator(value: Tensor, like: Tensor | None = None) -> Tensor:
    """``value`` as an entry of the average: on the device of ``like`` (or of
    ``value``), and, for floating point, in float64 if ``like`` (or ``value``)
    is float64, else float32. A new tensor, detached.

    float32 whatever the model's dtype: with bf16 accumulators, ``decay * ema
    + (1 - decay) * param`` rounds back to ``ema`` for a decay such as 0.9999,
    and the average would not move.
    """
    like = value if like is None else like
    dtype = accumulator_dtype(like) if like.is_floating_point() else value.dtype
    return value.detach().to(device=like.device, dtype=dtype, copy=True)


def start_average(model: nn.Module) -> dict[str, Tensor]:
    """A new average of ``model``'s ``state_dict``, equal to its entries."""
    return {name: accumulator(value) for name, value in model.state_dict().items()}


@torch.no_grad()
def update_average(ema: Mapping[str, Tensor], model: nn.Module, decay: float) -> None:
    """``ema = decay * ema + (1 - decay) * param`` for every floating-point
    parameter, in place; other entries (buffers, integers) are copied."""
    parameters = {name for name, _ in model.named_parameters(remove_duplicate=False)}
    for name, value in model.state_dict().items():
        if name in parameters and ema[name].is_floating_point():
            ema[name].lerp_(value.to(ema[name].dtype), 1 - decay)
        else:
            ema[name].copy_(value)


def check_decay(decay: float) -> None:
    if not 0.0 <= decay <= 1.0:
        raise ValueError(f"decay must be in [0, 1], got {decay}")
