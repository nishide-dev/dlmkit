"""The comparison behind the model and method tests' "bit for bit"
(``tests/support/bits.py``) compares bit patterns, not values:
``torch.equal`` takes ``+0.0`` and ``-0.0`` for equal and never matches a
NaN, while this comparison tells the zeros apart and matches two NaNs exactly
when their payloads are the same (on that point more permissive than
``torch.equal``, which rejects every NaN). Python numbers match only within
their kind (bool, int, float), floats by their bits."""

import dataclasses
import struct

import pytest
import torch
from torch import Tensor

from dlmkit.evaluation import ScoreEntropyBound
from tests.support.bits import (
    assert_same_bits,
    bit_differences,
    same_bits,
    same_values,
)
from tests.support.likelihood_bounds import assert_same_bounds

FLOATS = [torch.float16, torch.bfloat16, torch.float32, torch.float64]
NAN_BITS = {
    torch.float16: (torch.int16, 0x7E01, 0x7E02),
    torch.bfloat16: (torch.int16, 0x7FC1, 0x7FC2),
    torch.float32: (torch.int32, 0x7FC00001, 0x7FC00002),
    torch.float64: (torch.int64, 0x7FF8000000000001, 0x7FF8000000000002),
}
"""For each float dtype: the integer of its width and the full bit patterns
of two quiet NaNs that differ only in their payload."""


def nan_with_bits(dtype: torch.dtype, which: int) -> Tensor:
    """A one-element NaN of ``dtype`` built from the full bit pattern
    ``NAN_BITS[dtype][which]``."""
    integer, *patterns = NAN_BITS[dtype]
    return torch.tensor([patterns[which]], dtype=integer).view(dtype)


@pytest.mark.parametrize("dtype", FLOATS, ids=str)
def test_zeros_of_opposite_sign_differ_though_torch_equal_takes_them_for_equal(
    dtype: torch.dtype,
) -> None:
    positive = torch.tensor([0.0, 1.0], dtype=dtype)
    negative = torch.tensor([-0.0, 1.0], dtype=dtype)
    assert torch.equal(positive, negative)
    assert not same_bits(positive, negative)
    found = bit_differences(positive, negative)
    assert found is not None
    assert found.startswith("1 of 2 elements differ")
    assert found.endswith("only zeros of opposite sign differ")
    with pytest.raises(AssertionError, match="loss: 1 of 2 elements differ"):
        assert_same_bits(positive, negative, "loss")


@pytest.mark.parametrize("dtype", FLOATS, ids=str)
def test_nans_match_by_payload(dtype: torch.dtype) -> None:
    first, second = nan_with_bits(dtype, 0), nan_with_bits(dtype, 1)
    assert first.isnan().all() and second.isnan().all()
    # Value equality never matches a NaN, so it refuses even identical ones.
    assert not torch.equal(first, first.clone())
    assert same_bits(first, first.clone())
    assert not same_bits(first, second)
    found = bit_differences(first, second)
    assert found is not None
    assert found.endswith("only NaNs with different payloads differ")


@pytest.mark.parametrize("dtype", FLOATS, ids=str)
def test_other_differences_give_the_count_and_the_largest_difference(
    dtype: torch.dtype,
) -> None:
    expected = torch.tensor([1.0, 2.0, 3.0, 0.0], dtype=dtype)
    actual = torch.tensor([1.0, 2.5, 5.0, -0.0], dtype=dtype)
    found = bit_differences(actual, expected)
    assert found == (
        "3 of 4 elements differ, the largest difference between finite elements 2.0"
    )
    assert same_bits(expected, expected.clone())


@pytest.mark.parametrize(
    "tensor",
    [
        torch.tensor([[1, -2], [3, 4]]),
        torch.tensor([1, 2], dtype=torch.int8),
        torch.tensor([True, False]),
        torch.tensor([1 + 2j, -0.0 + 0j]),
        torch.tensor([1 + 2j], dtype=torch.complex128),
        torch.empty(0, 3),
        torch.empty(2, 0, dtype=torch.bfloat16),
        torch.arange(6.0).reshape(2, 3).t(),
    ],
    ids=[
        "int64",
        "int8",
        "bool",
        "complex64",
        "complex128",
        "empty",
        "empty-bf16",
        "strided",
    ],
)
def test_the_same_tensor_matches(tensor: Tensor) -> None:
    assert same_bits(tensor, tensor.clone())


def test_integers_booleans_and_complex_numbers_are_compared() -> None:
    assert bit_differences(torch.tensor([1, 2, 7]), torch.tensor([1, 5, 7])) == (
        "1 of 3 elements differ, the largest difference 3.0"
    )
    assert bit_differences(torch.tensor([True]), torch.tensor([False])) == (
        "1 of 1 elements differ"
    )
    found = bit_differences(
        torch.tensor([0.0 + 1j]), torch.tensor([complex(-0.0, 1.0)])
    )
    assert found is not None and "only zeros of opposite sign differ" in found


def test_the_dtype_shape_and_device_must_be_the_same() -> None:
    value = torch.zeros(2, 3)
    assert bit_differences(value, value.double()) == (
        "dtype torch.float32 != torch.float64"
    )
    assert bit_differences(value, value.reshape(3, 2)) == "shape (2, 3) != (3, 2)"
    assert bit_differences(value, torch.zeros(2, 3, device="meta")) == (
        "device cpu != meta"
    )


def test_python_values_compare_floats_by_bit_pattern() -> None:
    nan = struct.unpack("<d", struct.pack("<Q", 0x7FF8000000000001))[0]
    same_nan = struct.unpack("<d", struct.pack("<Q", 0x7FF8000000000001))[0]
    other_nan = struct.unpack("<d", struct.pack("<Q", 0x7FF8000000000002))[0]
    assert 0.0 == -0.0
    assert not same_values({"loss": [0.0]}, {"loss": [-0.0]})
    assert same_values({"loss": [nan, 1.5]}, {"loss": [same_nan, 1.5]})
    assert not same_values([nan], [other_nan])
    assert same_values([-2.5, -1e-300], [-2.5, -1e-300])
    assert not same_values(-2.5, -2.5000000000000004)
    assert same_values({"a": (1, "x", None)}, {"a": (1, "x", None)})
    assert not same_values([1], (1,))
    assert not same_values({"a": 1}, {"b": 1})
    assert same_values(torch.tensor([0.0]), torch.tensor([0.0]))
    assert not same_values(torch.tensor([0.0]), torch.tensor([-0.0]))
    assert not same_values(torch.tensor([0.0]), [0.0])


@pytest.mark.parametrize(
    ("actual", "expected", "same"),
    [
        (-1, -1, True),
        (-3, -3, True),
        (-1, -2, False),
        (False, False, True),
        # Numbers of different kinds never match, whatever their values.
        (-1, -1.0, False),
        (-1.0, -1, False),
        (1, 1.0, False),
        (0, 0.0, False),
        (0, -0.0, False),
        (True, 1, False),
        (False, 0.0, False),
    ],
)
def test_python_numbers_match_only_within_their_kind(
    actual: object, expected: object, same: bool
) -> None:
    assert same_values(actual, expected) is same
    assert same_values([actual], [expected]) is same


def _bound(**changes: object) -> ScoreEntropyBound:
    """A result whose fields are set by hand; every tensor is a new one."""
    fields: dict[str, object] = {
        "value": 0.5,
        "standard_error": 0.0,
        "replicates": torch.tensor([0.5, 0.5]),
        "sequence_estimates": torch.ones(2, 1),
        "per_sequence": torch.tensor([0.5]),
        "prior": torch.zeros(1),
        "diffusion": torch.ones(2, 1),
        "tokens_per_sequence": torch.tensor([2]),
        "num_tokens": 2,
        "num_time_samples": 3,
        "t_min": 0.0,
        "alpha_one": 0.001,
        "absorbing": True,
    }
    return ScoreEntropyBound(**{**fields, **changes})  # ty: ignore[invalid-argument-type] - built from a dict


def test_two_results_of_a_bound_match_by_every_field() -> None:
    """Each field in turn, the ones that ``to_dict`` leaves out too, with a
    change that value equality or a comparison of the summaries would miss
    where there is one."""
    assert_same_bounds(_bound(), _bound())
    changes: dict[str, object] = {
        "value": 0.5000000000000001,
        "standard_error": -0.0,
        "replicates": torch.tensor([0.5, 0.5]).nextafter(torch.tensor(1.0)),
        "sequence_estimates": torch.tensor([[1.0], [2.0]]),
        "per_sequence": torch.tensor([0.25]),
        "prior": torch.tensor([-0.0]),
        "diffusion": torch.tensor([[1.0], [2.0]]),
        "tokens_per_sequence": torch.tensor([3]),
        "num_tokens": 2.0,
        "num_time_samples": 4,
        "t_min": -0.0,
        "alpha_one": 0.002,
        "absorbing": False,
    }
    assert changes.keys() == {f.name for f in dataclasses.fields(ScoreEntropyBound)}
    for name, value in changes.items():
        with pytest.raises(AssertionError, match=f"^{name}"):
            assert_same_bounds(_bound(**{name: value}), _bound())
    for name, value in (
        ("standard_error", float("nan")),
        ("per_sequence", torch.tensor([float("nan")])),
    ):
        with pytest.raises(AssertionError):
            assert_same_bounds(_bound(**{name: value}), _bound(**{name: value}))
