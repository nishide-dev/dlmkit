"""Comparisons by bit pattern, for the tests that claim "bit for bit".

``torch.equal`` compares values: it takes ``+0.0`` and ``-0.0`` for equal and
never matches a NaN. A bit-for-bit claim means more: the same dtype, the same
shape and, element by element, the same bits. Floating-point tensors are
therefore compared through an integer view of the same width (a complex
tensor through its real and imaginary parts), so the sign of a zero counts
and two NaNs match exactly when their payloads (sign included) are the same.
Integer and boolean tensors are compared by value, which for them is the same
thing. Python values (as in the records of a run) are compared recursively,
floats by their IEEE 754 double bit pattern.
"""

import math
import struct
from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor

_INTEGERS = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
"""The signed integer dtype of each element width in bytes."""


def _bits(tensor: Tensor) -> Tensor:
    """The tensor's elements as integers of the same width: their bits."""
    return tensor.contiguous().view(_INTEGERS[tensor.element_size()])


def bit_differences(actual: Tensor, expected: Tensor) -> str | None:
    """``None`` when the two tensors have the same dtype, shape, device and
    bit patterns; otherwise a description of the first difference found:
    the dtype, the shape or the device, or how many elements differ, the
    largest absolute difference between finite elements, and whether the
    differing elements are only zeros of opposite sign or only NaNs with
    different payloads."""
    if actual.dtype != expected.dtype:
        return f"dtype {actual.dtype} != {expected.dtype}"
    if actual.shape != expected.shape:
        return f"shape {tuple(actual.shape)} != {tuple(expected.shape)}"
    if actual.device != expected.device:
        return f"device {actual.device} != {expected.device}"
    if actual.is_complex():
        found = bit_differences(
            torch.view_as_real(actual), torch.view_as_real(expected)
        )
        return None if found is None else f"real and imaginary parts: {found}"
    if not actual.is_floating_point():
        differ = actual != expected
    else:
        differ = _bits(actual) != _bits(expected)
    count = int(differ.sum())
    if count == 0:
        return None
    message = f"{count} of {actual.numel()} elements differ"
    if not actual.is_floating_point():
        if actual.dtype != torch.bool:
            largest = (actual[differ].double() - expected[differ].double()).abs().max()
            message += f", the largest difference {largest.item()}"
        return message
    mine, theirs = actual[differ].double(), expected[differ].double()
    finite = mine.isfinite() & theirs.isfinite()
    if bool(finite.any()):
        largest = (mine[finite] - theirs[finite]).abs().max().item()
        message += f", the largest difference between finite elements {largest}"
    if bool(((mine == 0) & (theirs == 0)).all()):
        message += "; only zeros of opposite sign differ"
    elif bool((mine.isnan() & theirs.isnan()).all()):
        message += "; only NaNs with different payloads differ"
    return message


def same_bits(actual: Tensor, expected: Tensor) -> bool:
    """Whether the two tensors have the same dtype, shape, device and bit
    patterns."""
    return bit_differences(actual, expected) is None


def assert_same_bits(actual: Tensor, expected: Tensor, what: str) -> None:
    """Assert :func:`same_bits`, naming ``what`` and the difference."""
    found = bit_differences(actual, expected)
    assert found is None, f"{what}: {found}"


def _float_bits(value: float) -> bytes:
    return struct.pack("<d", value)


def same_values(actual: Any, expected: Any) -> bool:
    """Whether two Python values are equal, floats by their bit patterns:
    mappings with the same keys and lists or tuples of the same type and
    length are compared element by element, two floats by their IEEE 754
    double bits (``-0.0`` is not ``0.0``; a NaN matches a NaN with the same
    payload), and anything else with ``==``."""
    if isinstance(actual, Mapping) and isinstance(expected, Mapping):
        return actual.keys() == expected.keys() and all(
            same_values(actual[key], expected[key]) for key in expected
        )
    if isinstance(actual, list | tuple) and isinstance(expected, list | tuple):
        return (
            type(actual) is type(expected)
            and len(actual) == len(expected)
            and all(same_values(a, b) for a, b in zip(actual, expected, strict=True))
        )
    if isinstance(actual, float) and isinstance(expected, float):
        return _float_bits(actual) == _float_bits(expected)
    if isinstance(actual, Tensor) or isinstance(expected, Tensor):
        return (
            isinstance(actual, Tensor)
            and isinstance(expected, Tensor)
            and same_bits(actual, expected)
        )
    if isinstance(actual, float) or isinstance(expected, float):
        # An int and a float: equal values, and a float that is not -0.0
        # (an int has no sign of zero).
        number = actual if isinstance(actual, float) else expected
        return actual == expected and math.copysign(1.0, number) > 0
    return actual == expected
