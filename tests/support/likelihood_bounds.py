"""The comparison of two results of a likelihood bound, field by field."""

import dataclasses
import math
from typing import Any

from torch import Tensor

from tests.support.bits import assert_same_bits, same_values


def assert_same_bounds(actual: Any, expected: Any) -> None:
    """Every field of the two results, which ``to_dict`` does not give in full
    (it leaves out the tensors and, for some results, other fields), and then
    their summaries: floats and tensors by their bits, with no NaN."""
    assert type(actual) is type(expected)
    fields = {field.name for field in dataclasses.fields(expected)}
    mine, theirs = vars(actual), vars(expected)
    assert mine.keys() == theirs.keys() == fields
    for name, value in theirs.items():
        if isinstance(value, Tensor):
            assert_same_bits(mine[name], value, name)
            assert not bool(value.isnan().any()), f"{name}: NaN"
        else:
            assert same_values(mine[name], value), name
    summary = expected.to_dict()
    assert same_values(actual.to_dict(), summary)
    assert not any(math.isnan(value) for value in summary.values())
