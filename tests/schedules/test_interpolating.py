"""Tests for masking schedules."""

import math
from fractions import Fraction

import pytest
import torch
from torch import Tensor

from dlmkit.schedules.interpolating import (
    InterpolatingSchedule,
    LogLinearInterpolatingSchedule,
)


def test_alpha_limits() -> None:
    eps = 1e-3
    schedule = LogLinearInterpolatingSchedule(eps=eps)
    t = torch.tensor([0.0, 1.0])

    alpha = schedule.alpha(t)

    torch.testing.assert_close(alpha, torch.tensor([1.0, eps]))


def test_alpha_prime_matches_autograd() -> None:
    schedule = LogLinearInterpolatingSchedule(eps=1e-3)
    t = torch.linspace(0.0, 1.0, 11, dtype=torch.float64, requires_grad=True)

    (expected,) = torch.autograd.grad(schedule.alpha(t).sum(), t)

    torch.testing.assert_close(schedule.alpha_prime(t.detach()), expected)


@pytest.mark.parametrize("eps", [-0.1, 1.0, 1.5, math.nan])
def test_log_linear_rejects_eps_outside_unit_interval(eps: float) -> None:
    with pytest.raises(ValueError, match=r"eps must be in \[0, 1\), got"):
        LogLinearInterpolatingSchedule(eps=eps)


def test_log_linear_accepts_eps_zero() -> None:
    schedule = LogLinearInterpolatingSchedule(eps=0.0)

    assert schedule.alpha(torch.tensor(1.0)).item() == 0.0


# --- time_at_masked_fraction -------------------------------------------------------


class _CosineMaskingSchedule(InterpolatingSchedule):
    """``alpha(t) = cos(pi t / 2)``: alpha(0) = 1, alpha(1) = 0 (to rounding)."""

    def alpha(self, t: Tensor) -> Tensor:
        return torch.cos(0.5 * math.pi * t)

    def alpha_prime(self, t: Tensor) -> Tensor:
        return -0.5 * math.pi * torch.sin(0.5 * math.pi * t)


class _QuadraticMaskingSchedule(InterpolatingSchedule):
    """``alpha(t) = 0.95 - 0.75 t^2``: 1 - alpha runs over [0.05, 0.8]."""

    def alpha(self, t: Tensor) -> Tensor:
        return 0.95 - 0.75 * t**2

    def alpha_prime(self, t: Tensor) -> Tensor:
        return -1.5 * t


class _PlateauMaskingSchedule(InterpolatingSchedule):
    """Flat at 0.7 on [0.3, 0.6] and at 0.2 on [0.9, 1]; slope -1 elsewhere."""

    def alpha(self, t: Tensor) -> Tensor:
        return 1 - t.clamp(max=0.3) - (t - 0.6).clamp(0, 0.3) * (5 / 3)

    def alpha_prime(self, t: Tensor) -> Tensor:
        raise NotImplementedError


class _GenericLogLinear(InterpolatingSchedule):
    """The log-linear schedule without its closed-form inverse."""

    def __init__(self, eps: float = 1e-3) -> None:
        super().__init__()
        self.eps = eps

    def alpha(self, t: Tensor) -> Tensor:
        return 1 - (1 - self.eps) * t

    def alpha_prime(self, t: Tensor) -> Tensor:
        return torch.full_like(t, -(1 - self.eps))


class _QuadraticLogLinearSubclass(LogLinearInterpolatingSchedule):
    """Subclasses the log-linear schedule but changes alpha to 1 - t^2."""

    def alpha(self, t: Tensor) -> Tensor:
        return 1 - t**2

    def alpha_prime(self, t: Tensor) -> Tensor:
        return -2 * t


# Bisection leaves a solution within 2^-(k + 2) above the result (k mantissa
# bits); the slopes of 1 - alpha here are at most pi / 2, and evaluating alpha
# rounds by about one unit of the dtype, so a few units of the dtype's eps
# bound |1 - alpha(t) - m|.
def _tolerance(dtype: torch.dtype) -> float:
    return 8 * torch.finfo(dtype).eps


@pytest.mark.parametrize(
    "schedule",
    [_CosineMaskingSchedule(), _QuadraticMaskingSchedule(), _GenericLogLinear()],
    ids=["cosine", "quadratic", "log-linear-generic"],
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_generic_inverse_solves_one_minus_alpha_in_range(
    schedule: InterpolatingSchedule, dtype: torch.dtype
) -> None:
    low = 1 - schedule.alpha(torch.tensor(0.0, dtype=torch.float64)).item()
    high = 1 - schedule.alpha(torch.tensor(1.0, dtype=torch.float64)).item()
    fractions = torch.linspace(low, high, 101, dtype=torch.float64)[1:-1].to(dtype)

    times = schedule.time_at_masked_fraction(fractions)

    assert times.dtype == dtype
    assert bool(((times >= 0) & (times <= 1)).all())
    torch.testing.assert_close(
        1 - schedule.alpha(times.double()),
        fractions.double(),
        atol=_tolerance(dtype),
        rtol=0,
    )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_inverse_clamps_at_both_ends(dtype: torch.dtype) -> None:
    # 1 - alpha runs over [0.05, 0.8]: fractions above it (the all-mask state
    # among them) give t = 1, fractions below it t = 0, exactly.
    fractions = torch.tensor([1.0, 0.9, 0.8, 0.04, 0.0, -0.5, 0.5], dtype=dtype)

    times = _QuadraticMaskingSchedule().time_at_masked_fraction(fractions)

    assert times[:3].tolist() == [1.0, 1.0, 1.0]
    assert times[3:6].tolist() == [0.0, 0.0, 0.0]
    # m = 0.5 is attainable: t = sqrt(0.6), at expected masked fraction 0.5.
    assert times[6].item() == pytest.approx(math.sqrt(0.6), abs=_tolerance(dtype))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_all_mask_fraction_is_t_one_exactly(dtype: torch.dtype) -> None:
    # cos(pi / 2) rounds to a tiny negative alpha(1) in float32; the all-mask
    # fraction must still give t = 1 exactly.
    for schedule in [_CosineMaskingSchedule(), _QuadraticMaskingSchedule()]:
        times = schedule.time_at_masked_fraction(torch.ones(3, dtype=dtype))
        assert times.tolist() == [1.0, 1.0, 1.0]


def test_inverse_on_a_plateau_is_the_late_end() -> None:
    schedule = _PlateauMaskingSchedule()
    fractions = torch.tensor([0.3, 0.8, 0.85, 1.0, 0.15], dtype=torch.float64)

    times = schedule.time_at_masked_fraction(fractions)

    # 1 - alpha = 0.3 on [0.3, 0.6]: the late end 0.6. 1 - alpha = 0.8 on
    # [0.9, 1] and beyond: t = 1 exactly, also for the all-mask fraction.
    assert times[0].item() == pytest.approx(0.6, abs=1e-15)
    assert times[1:4].tolist() == [1.0, 1.0, 1.0]
    assert times[4].item() == pytest.approx(0.15, abs=1e-15)


def test_log_linear_closed_form() -> None:
    eps = 1e-3
    schedule = LogLinearInterpolatingSchedule(eps=eps)
    fractions = torch.tensor([1.0, 1 - eps, 0.5, 1 / 256, 0.0, -0.1])

    times = schedule.time_at_masked_fraction(fractions)

    assert times[0].item() == 1.0
    assert times[1].item() == pytest.approx(1.0, abs=1e-7)
    assert times[2].item() == pytest.approx(0.5 / (1 - eps), rel=1e-7)
    assert times[3].item() == pytest.approx(1 / 256 / (1 - eps), rel=1e-7)
    assert times[4:].tolist() == [0.0, 0.0]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_log_linear_closed_form_agrees_with_the_generic_inverse(
    dtype: torch.dtype,
) -> None:
    fractions = torch.cat(
        [
            torch.linspace(-0.2, 1.2, 141, dtype=dtype),
            torch.tensor([0.999], dtype=dtype),
        ]
    )

    closed = LogLinearInterpolatingSchedule().time_at_masked_fraction(fractions)
    generic = _GenericLogLinear().time_at_masked_fraction(fractions)

    torch.testing.assert_close(closed, generic, atol=_tolerance(dtype), rtol=0)


def test_log_linear_subclass_with_its_own_alpha_gets_the_generic_inverse() -> None:
    # The closed form m / (1 - eps) holds only for the log-linear alpha; a
    # subclass that changes alpha must not inherit it.
    schedule = _QuadraticLogLinearSubclass()
    fractions = torch.tensor([0.25, 0.5, 0.75, 1.0], dtype=torch.float64)

    times = schedule.time_at_masked_fraction(fractions)

    torch.testing.assert_close(
        1 - schedule.alpha(times), fractions, atol=_tolerance(torch.float64), rtol=0
    )
    torch.testing.assert_close(times, fractions.sqrt(), atol=1e-12, rtol=0)


def test_inverse_keeps_shape_dtype_and_device() -> None:
    fractions = torch.full((3, 2), 0.25, dtype=torch.float64)

    for schedule in [_CosineMaskingSchedule(), LogLinearInterpolatingSchedule()]:
        times = schedule.time_at_masked_fraction(fractions)
        assert times.shape == (3, 2)
        assert times.dtype == torch.float64
        assert times.device == fractions.device
        assert schedule.time_at_masked_fraction(torch.tensor(0.25)).shape == ()


def test_inverse_follows_the_device() -> None:
    # The meta device stands in for an accelerator: nothing leaves the device.
    fractions = torch.full((4,), 0.25, device="meta")

    for schedule in [_CosineMaskingSchedule(), LogLinearInterpolatingSchedule()]:
        assert schedule.time_at_masked_fraction(fractions).device == fractions.device


class _FlatStartSchedule(InterpolatingSchedule):
    """``alpha(t) = 0.75 - max(t - 0.5, 0)^2``: flat at 0.75 on [0, 0.5].

    Continuous and non-increasing; the attainable masked fractions are
    ``[0.25, 0.5]``, and near the start ``alpha`` is flat within rounding
    for some way beyond t = 0.5.
    """

    def alpha(self, t: Tensor) -> Tensor:
        return 0.75 - (t - 0.5).clamp(min=0) ** 2

    def alpha_prime(self, t: Tensor) -> Tensor:
        return -2 * (t - 0.5).clamp(min=0)


def _exact_fraction_error(t: float, m: float) -> float:
    """``|(1 - alpha(t)) - clamp(m, 0.25, 0.5)|`` in exact rational arithmetic."""
    t_exact, m_exact = Fraction(t), Fraction(m)
    over = max(t_exact - Fraction(1, 2), Fraction(0))
    masked = Fraction(1, 4) + over**2
    target = min(max(m_exact, Fraction(1, 4)), Fraction(1, 2))
    return float(abs(masked - target))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_inverse_meets_the_masked_fraction_tolerance_near_range_ends(
    dtype: torch.dtype,
) -> None:
    # The bound of the docstring: tol <= 2.5 eps for this alpha (evaluated
    # within eps, slope at most 1). Fractions at and next to both ends of the
    # attainable range, on the plateau's boundary, inside and outside it.
    def neighbours(x: float) -> list[float]:
        v = torch.tensor(x, dtype=dtype)
        below = torch.nextafter(v, torch.tensor(-1.0, dtype=dtype)).item()
        above = torch.nextafter(v, torch.tensor(2.0, dtype=dtype)).item()
        return [below, x, above]

    fractions = [*neighbours(0.25), *neighbours(0.5), 0.3, 0.4, 0.1, 0.0, 0.9]
    tol = 2.5 * torch.finfo(dtype).eps

    times = _FlatStartSchedule().time_at_masked_fraction(
        torch.tensor(fractions, dtype=dtype)
    )

    for t, m in zip(times.tolist(), fractions, strict=True):
        assert 0.0 <= t <= 1.0
        assert _exact_fraction_error(t, m) <= tol, (m, t)
    # Below the range by more than tol: exactly 0. The all-mask fraction and
    # fractions above the range: exactly 1.
    assert times[fractions.index(0.1)].item() == 0.0
    assert times[fractions.index(0.0)].item() == 0.0
    assert times[fractions.index(0.9)].item() == 1.0
    assert _FlatStartSchedule().time_at_masked_fraction(
        torch.ones(2, dtype=dtype)
    ).tolist() == [1.0, 1.0]


class _RoundedDownLinear(InterpolatingSchedule):
    """``alpha(t) = 1 - 0.25 t``, evaluated one representable value low.

    Within one eps of the true value, as the tolerance allows; the evaluated
    alpha(1) lies below 0.75, so at m = 0.25 (the upper end of the range) the
    clamp to t = 1 is not taken and the bisection ends just below 1.
    """

    def alpha(self, t: Tensor) -> Tensor:
        value = 1 - 0.25 * t
        return torch.nextafter(value, torch.full_like(value, -1.0))

    def alpha_prime(self, t: Tensor) -> Tensor:
        return torch.full_like(t, -0.25)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_inverse_near_the_upper_end_meets_the_tolerance_not_exactness(
    dtype: torch.dtype,
) -> None:
    fractions = [0.25, 0.2, 0.25 - 1e-9]
    times = _RoundedDownLinear().time_at_masked_fraction(
        torch.tensor(fractions, dtype=dtype)
    )
    tol = 2.5 * torch.finfo(dtype).eps

    for t, m in zip(times.tolist(), fractions, strict=True):
        assert 0.0 <= t <= 1.0
        # Exact: true alpha(t) = 1 - t / 4, attainable fractions [0, 1/4].
        masked = Fraction(t) / 4
        target = min(max(Fraction(m), Fraction(0)), Fraction(1, 4))
        assert float(abs(masked - target)) <= tol, (m, t)
    # The all-mask fraction is exact regardless.
    assert _RoundedDownLinear().time_at_masked_fraction(
        torch.ones(1, dtype=dtype)
    ).tolist() == [1.0]


# --- one_minus_alpha --------------------------------------------------------------


@pytest.mark.parametrize("eps", [0.0, 1e-3, 0.25])
def test_log_linear_one_minus_alpha_is_the_closed_form(eps: float) -> None:
    schedule = LogLinearInterpolatingSchedule(eps=eps)
    t = torch.tensor([0.0, 1e-7, 1e-3, 0.5, 1.0], dtype=torch.float64)

    result = schedule.one_minus_alpha(t)

    assert torch.equal(result, (1 - eps) * t)
    # Not rounded through alpha: near t = 0 the subtraction loses digits.
    tiny = torch.tensor([1e-7])
    assert schedule.one_minus_alpha(tiny).item() == pytest.approx(
        (1 - eps) * 1e-7, rel=1e-6
    )


def test_one_minus_alpha_of_other_schedules_subtracts_alpha() -> None:
    # The base class's implementation, also for a log-linear subclass that
    # changes alpha (the closed form holds only for the log-linear alpha).
    t = torch.linspace(0, 1, 9, dtype=torch.float64)
    for schedule in [
        _CosineMaskingSchedule(),
        _QuadraticLogLinearSubclass(),
        _GenericLogLinear(),
    ]:
        assert torch.equal(schedule.one_minus_alpha(t), 1 - schedule.alpha(t))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_one_minus_alpha_keeps_shape_dtype_and_device(dtype: torch.dtype) -> None:
    for schedule in [_CosineMaskingSchedule(), LogLinearInterpolatingSchedule()]:
        t = torch.full((3, 2), 0.25, dtype=dtype)
        result = schedule.one_minus_alpha(t)
        assert result.shape == (3, 2)
        assert result.dtype == dtype
        assert schedule.one_minus_alpha(torch.tensor(0.25, dtype=dtype)).shape == ()
        meta = torch.full((4,), 0.25, dtype=dtype, device="meta")
        assert schedule.one_minus_alpha(meta).device == meta.device


def test_one_minus_alpha_is_not_abstract() -> None:
    # A concrete method: existing schedules need no change.
    assert "one_minus_alpha" not in InterpolatingSchedule.__abstractmethods__
