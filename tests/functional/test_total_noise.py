"""Tests for ``total_noise``, the total noise level ``sigma_bar(t) = -log alpha_t``.

The function takes ``1 - alpha_t`` and returns ``-log1p(-(1 - alpha_t))``, so
that it is accurate where ``alpha_t`` is close to one (small ``t``) without
forming ``alpha_t`` by subtraction.

Oracles, independent of the function:

- Python's ``math.log1p`` on the same float64 input, the reference's
  ``-log1p(-(1 - eps) t)`` for the log-linear schedule;
- ``-log alpha_t`` evaluated with ``decimal`` at 50 digits from the exact
  ``alpha_t = 1 - (1 - eps) t`` of the float64 ``t`` and ``eps``.

Tolerances. ``math.log1p`` and ``torch.log1p`` are both correctly rounded to
within one unit in the last place in float64 on these inputs, so the first
comparison allows 2 ulp of the result (``4 u |sigma_bar|``, ``u = 2^-53``).
Against the exact value, the input ``(1 - eps) t`` is rounded once by the
schedule (relative error ``u`` in ``1 - alpha``), which moves ``sigma_bar``
by at most ``u (1 - alpha) / alpha`` (the derivative of ``-log1p(-x)`` is
``1 / (1 - x)``); with the rounding of ``1 - eps`` and of the result this
gives ``3 u (1 - alpha) / alpha + 2 u sigma_bar``, doubled for margin.
"""

import math
from decimal import Decimal, localcontext

import pytest
import torch

from dlmkit.functional.interpolating import total_noise
from dlmkit.schedules.interpolating import LogLinearInterpolatingSchedule

U = 2.0**-53
TIMES = [0.0, 1e-12, 1e-6, 1e-3, 0.1, 0.25, 0.5, 0.75, 0.9, 0.999, 1.0]


def _exact(t: float, eps: float) -> Decimal:
    """``-log alpha_t`` at 50 digits for the float64 ``t`` and ``eps``."""
    with localcontext() as context:
        context.prec = 50
        alpha = 1 - (1 - Decimal(eps)) * Decimal(t)
        return -alpha.ln()


@pytest.mark.parametrize("eps", [1e-3, 0.25, 0.0])
def test_equals_the_reference_form_and_minus_log_alpha(eps: float) -> None:
    schedule = LogLinearInterpolatingSchedule(eps=eps)
    times = [t for t in TIMES if not (eps == 0.0 and t == 1.0)]
    t = torch.tensor(times, dtype=torch.float64)

    value = total_noise(schedule.one_minus_alpha(t))

    assert value.dtype == torch.float64 and value.shape == t.shape
    for i, time in enumerate(times):
        got = float(value[i])
        reference = -math.log1p(-(1 - eps) * time)
        assert abs(got - reference) <= 4 * U * abs(reference), (time, eps)
        exact = _exact(time, eps)
        alpha = 1 - (1 - eps) * time
        bound = 2 * (3 * U * (1 - alpha) / alpha + 2 * U * float(exact))
        assert abs(Decimal(got) - exact) <= Decimal(bound), (time, eps)


def test_zero_at_time_zero_and_monotone() -> None:
    schedule = LogLinearInterpolatingSchedule(eps=1e-3)
    t = torch.linspace(0, 1, 2001, dtype=torch.float64)

    value = total_noise(schedule.one_minus_alpha(t))

    assert float(value[0]) == 0.0
    assert bool((value[1:] > value[:-1]).all())
    assert math.isclose(float(value[-1]), -math.log(1e-3), rel_tol=1e-15)


def test_infinite_where_alpha_is_zero() -> None:
    # eps = 0 at t = 1, and an eps so small that 1 - alpha rounds to 1.
    for eps in (0.0, 1e-20):
        one_minus_alpha = LogLinearInterpolatingSchedule(eps=eps).one_minus_alpha(
            torch.ones(1, dtype=torch.float64)
        )
        assert float(total_noise(one_minus_alpha)[0]) == math.inf


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_keeps_the_dtype_and_shape(dtype: torch.dtype) -> None:
    one_minus_alpha = torch.tensor([[0.0, 0.5], [0.25, 0.75]], dtype=dtype)

    value = total_noise(one_minus_alpha)

    assert value.dtype == dtype and value.shape == (2, 2)
    expected = -torch.log1p(-one_minus_alpha)
    assert torch.equal(value, expected)


def test_computes_in_the_input_dtype_under_autocast() -> None:
    one_minus_alpha = torch.tensor([0.3, 0.6])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        value = total_noise(one_minus_alpha)
    assert value.dtype == torch.float32
    assert torch.equal(value, -torch.log1p(-one_minus_alpha))


def test_rejects_what_is_not_a_floating_point_tensor() -> None:
    with pytest.raises(TypeError, match="tensor"):
        total_noise(0.5)  # ty: ignore[invalid-argument-type]  # a float on purpose
    with pytest.raises(TypeError, match="floating point"):
        total_noise(torch.tensor([0, 1]))
