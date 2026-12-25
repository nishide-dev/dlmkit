"""``shortest_decimal``: a stored float32 scalar read as the shortest decimal
that rounds to it."""

import pytest
import torch

from dlmkit._dtypes import shortest_decimal
from tests.support.bits import assert_same_bits

NINE_DIGITS = 0.100701205
SUBNORMAL = 2.0**-149
"""The smallest positive float32."""


@pytest.mark.parametrize(
    ("written", "expected"),
    [
        (0.0, 0.0),
        (1.0, 1.0),
        (0.45, 0.45),
        (0.001, 0.001),
        (NINE_DIGITS, NINE_DIGITS),
        (SUBNORMAL, 1e-45),
        (3 * SUBNORMAL, 4e-45),
    ],
)
def test_the_decimal_is_the_shortest_and_keeps_the_float32_bits(
    written: float, expected: float
) -> None:
    stored = torch.tensor(written, dtype=torch.float32)
    read = shortest_decimal(stored.item())
    assert read == expected
    assert_same_bits(torch.tensor(read, dtype=torch.float32), stored, "scalar")


def test_the_nine_digit_value_needs_them() -> None:
    stored = torch.tensor(NINE_DIGITS, dtype=torch.float32)
    shorter = torch.tensor(float(f"{stored.item():.8g}"), dtype=torch.float32)
    assert not torch.equal(shorter, stored)
