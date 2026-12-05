"""Checks of arguments shared by several components (private)."""

import math
import operator
from typing import SupportsFloat, SupportsIndex

import torch
from torch import Tensor


def positive_int(name: str, value: object) -> int:
    """Return ``value`` as an ``int`` if it is an integer of at least one.

    Any integer-like value (one with ``__index__``, such as a NumPy integer)
    is accepted and converted; ``bool`` is not.

    Raises:
        TypeError: If ``value`` is not an integer, naming ``name`` and ``value``.
        ValueError: If it is below one, naming ``name`` and ``value``.
    """
    if isinstance(value, bool) or not isinstance(value, SupportsIndex):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    number = operator.index(value)
    if number < 1:
        raise ValueError(f"{name} must be at least 1, got {number}")
    return number


def check_vocab_size(value: object) -> int:
    """Return ``value`` as an ``int`` of at least 2, read with ``operator.index``.

    The rule for the integers that components hold: any integer-like value
    (a NumPy integer, an integer tensor of one element) is accepted and
    converted; ``bool`` (also a bool tensor) is not.

    Raises:
        TypeError: If ``value`` is not an integer.
        ValueError: If it is below 2.
    """
    error = TypeError(f"vocab_size must be an integer, got {value!r}")
    if isinstance(value, bool) or (
        isinstance(value, Tensor) and value.dtype == torch.bool
    ):
        raise error
    try:
        # Any object may arrive here; operator.index raises TypeError for one
        # without __index__, which is the check.
        size = operator.index(value)  # ty: ignore[invalid-argument-type]
    except TypeError:
        raise error from None
    if size < 2:
        raise ValueError(f"vocab_size must be at least 2, got {size}")
    return size


def nonnegative_finite(name: str, value: object) -> float:
    """Return ``value`` as a ``float`` if it is a finite real number of at least 0.

    Any value with ``__float__`` (a Python or NumPy number, a one-element
    tensor) is accepted; callers that keep the value as given use the result
    only for the check.

    Raises:
        TypeError: If ``value`` is not a real number, naming ``name`` and ``value``.
        ValueError: If it is negative, infinite or NaN, naming ``name`` and ``value``.
    """
    if not isinstance(value, SupportsFloat):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not (math.isfinite(number) and number >= 0):
        raise ValueError(f"{name} must be finite and at least 0, got {number}")
    return number


def check_attention_mask(attention_mask: Tensor | None) -> None:
    """Raise ``TypeError`` if ``attention_mask`` is given and is not ``torch.bool``.

    An integer or floating-point mask is rejected, not converted.
    """
    if attention_mask is None:
        return
    if not isinstance(attention_mask, Tensor):
        raise TypeError(
            "attention_mask must be a torch.bool tensor, got "
            f"{type(attention_mask).__name__}"
        )
    if attention_mask.dtype != torch.bool:
        raise TypeError(
            f"attention_mask must be torch.bool, got {attention_mask.dtype}"
        )


def check_time(t: Tensor, x0: Tensor) -> None:
    """Raise ``ValueError`` unless ``t`` is one time per row, ``[B]``, one per
    position, ``[B, L]``, for the clean states ``x0`` (``[B, L]`` or
    ``[B, L, D]``), or a single time (0-dimensional or ``[1]``) for every row,
    which the processes have always accepted."""
    if t.dim() <= 1 and t.numel() == 1:
        return
    if t.dim() not in (1, 2) or tuple(t.shape) != tuple(x0.shape[: t.dim()]):
        raise ValueError(
            f"t has shape {tuple(t.shape)}; it must be [B] (one time per row) or "
            f"[B, L] (one per position) for clean states of shape {tuple(x0.shape)}"
        )
