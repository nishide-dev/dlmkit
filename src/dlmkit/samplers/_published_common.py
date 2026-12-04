"""Helpers shared by the samplers that reproduce published generation
routines (:mod:`dlmkit.samplers.llada`, :mod:`dlmkit.samplers.dream`)."""

import math

import torch
from torch import Tensor

from dlmkit.samplers.base import Canvas


def nonnegative(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not (math.isfinite(number) and number >= 0):
        raise ValueError(f"{name} must be finite and at least 0, got {value!r}")
    return number


def free_positions(canvas: Canvas, like: Tensor) -> Tensor:
    """``[B, L]`` bool: the positions the canvas leaves to generate."""
    if canvas.prompt_mask is None:
        return torch.ones_like(like, dtype=torch.bool)
    return ~canvas.prompt_mask


def check_fixed(fixed: Tensor | None, num_positions: int | None) -> Tensor | None:
    if fixed is None:
        return None
    if not isinstance(fixed, Tensor) or fixed.dtype != torch.bool or fixed.dim() != 2:
        raise TypeError("fixed_positions must be a [B, L] torch.bool tensor")
    if num_positions is not None and bool(((~fixed).sum(-1) != num_positions).any()):
        raise ValueError("fixed_positions leaves another number of positions free")
    return fixed
