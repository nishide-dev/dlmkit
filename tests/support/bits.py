"""Comparisons by bit pattern, for the tests that claim "bit for bit".

``torch.equal`` compares values: it takes ``+0.0`` and ``-0.0`` for equal and
never matches a NaN. A bit-for-bit claim means more: the same dtype, the same
shape and, element by element, the same bits. Floating-point tensors are
therefore compared through an integer view of the same width (a complex
tensor through its real and imaginary parts), so the sign of a zero counts
and two NaNs match exactly when their payloads (sign included) are the same.
On that one point this is more permissive than ``torch.equal``, which
rejects every NaN, even against itself: a caller that must also refuse NaNs
asserts so itself. Integer and boolean tensors are compared by value, which
for them is the same thing. Python values (as in the records of a run) are
compared recursively, numbers by kind and floats by their IEEE 754 double
bit pattern.

Not covered: tensors whose bits cannot be read as they are, such as an
unresolved conjugate view of a complex tensor (``torch.view_as_real``
refuses it) and ``meta`` tensors (which hold no data), nor tensor
subclasses and sparse or quantized layouts; the keys of mappings are
compared with Python's equality, so float keys ``0.0`` and ``-0.0`` match.
"""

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


def _kind(value: Any) -> str | None:
    """The kind of a Python number (``bool``, ``int`` or ``float``), else
    ``None``."""
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    return None


def same_values(actual: Any, expected: Any) -> bool:
    """Whether two Python values are exactly the same, recursively:

    - mappings: the same keys (by Python's equality) and the same value for
      each key;
    - lists and tuples: the same type and length, element by element;
    - numbers: the same kind (a bool, an int and a float never match one
      another, so ``1`` is not ``1.0`` and ``True`` is not ``1``); ints and
      bools by value, floats by their IEEE 754 double bits (``-0.0`` is not
      ``0.0``; a NaN matches only a NaN with the same payload);
    - tensors: :func:`same_bits`;
    - anything else with ``==``.
    """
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
    if isinstance(actual, Tensor) or isinstance(expected, Tensor):
        return (
            isinstance(actual, Tensor)
            and isinstance(expected, Tensor)
            and same_bits(actual, expected)
        )
    kind = _kind(actual)
    if kind is not None or _kind(expected) is not None:
        if kind != _kind(expected):
            return False
        if kind == "float":
            return _float_bits(actual) == _float_bits(expected)
        return actual == expected
    return actual == expected
