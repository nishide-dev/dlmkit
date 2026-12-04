"""Tests for Gaussian noise schedules."""

import math

import pytest
import torch

from dlmkit.schedules.gaussian import CosineGaussianSchedule

DTYPES = [torch.float32, torch.float64]


def test_cosine_schedule_values() -> None:
    schedule = CosineGaussianSchedule()
    t = torch.tensor([0.0, 0.25, 0.5, 1.0])

    expected_alpha = torch.tensor([math.cos(math.pi * v / 2) for v in t.tolist()])
    expected_sigma = torch.tensor([math.sin(math.pi * v / 2) for v in t.tolist()])

    torch.testing.assert_close(schedule.alpha(t), expected_alpha)
    torch.testing.assert_close(schedule.sigma(t), expected_sigma)


def test_cosine_schedule_is_variance_preserving_and_monotone() -> None:
    schedule = CosineGaussianSchedule()
    t = torch.linspace(0, 1, 101)

    alpha, sigma = schedule.alpha(t), schedule.sigma(t)

    torch.testing.assert_close(alpha**2 + sigma**2, torch.ones_like(t))
    assert (alpha.diff() < 0).all()
    assert (sigma.diff() > 0).all()
    assert alpha[0] == 1 and sigma[0] == 0


def _dense_grid(dtype: torch.dtype) -> torch.Tensor:
    """A uniform grid on ``[0, 1]`` plus every float32 value in ``[1 - 2^-10, 1]``.

    Near ``t = 1`` the rounded angle ``(pi / 2) t`` can pass ``pi / 2``, where
    the cosine changes sign, so the last float32 steps before 1 are all
    included rather than sampled.
    """
    uniform = torch.linspace(0, 1, 100_001, dtype=torch.float64)
    last = torch.arange(2**23 - 2**13, 2**23 + 1, dtype=torch.float64) / 2**23
    return torch.cat([uniform, last]).to(dtype).unique()


@pytest.mark.parametrize("dtype", DTYPES)
def test_cosine_schedule_endpoints(dtype: torch.dtype) -> None:
    schedule = CosineGaussianSchedule()
    t = torch.tensor([0.0, 1.0], dtype=dtype)

    alpha, sigma = schedule.alpha(t), schedule.sigma(t)

    assert alpha.dtype == sigma.dtype == dtype
    assert alpha[0].item() == 1.0 and sigma[0].item() == 0.0
    assert sigma[1].item() == 1.0
    # The rounded angle at t = 1 is the dtype's nearest value to pi / 2. In
    # float32 it lies above pi / 2, so the cosine there is negative and alpha
    # is clamped to exactly 0; in float64 it lies below, and alpha is the
    # cosine of that angle, a positive number below the dtype's epsilon.
    if dtype == torch.float32:
        assert alpha[1].item() == 0.0
        assert not alpha[1].signbit()
    else:
        assert alpha[1].item() == math.cos(math.pi / 2)
        assert 0 < alpha[1].item() < torch.finfo(dtype).eps


@pytest.mark.parametrize("dtype", DTYPES)
def test_cosine_schedule_is_non_negative(dtype: torch.dtype) -> None:
    schedule = CosineGaussianSchedule()
    t = _dense_grid(dtype)

    alpha, sigma = schedule.alpha(t), schedule.sigma(t)

    assert (alpha >= 0).all() and not alpha.signbit().any()
    assert (sigma >= 0).all() and not sigma.signbit().any()
    assert (alpha <= 1).all() and (sigma <= 1).all()


@pytest.mark.parametrize("dtype", DTYPES)
def test_cosine_schedule_is_variance_preserving_on_dense_grid(
    dtype: torch.dtype,
) -> None:
    schedule = CosineGaussianSchedule()
    t = _dense_grid(dtype)

    alpha, sigma = schedule.alpha(t), schedule.sigma(t)

    # alpha and sigma are evaluated at the same rounded angle, so the identity
    # holds exactly for their true values and only evaluation rounding remains.
    # With cos and sin within 1 ulp (at most eps for values in [0, 1]), the
    # sum of squares moves by at most 2 (|alpha| + |sigma|) eps <= 2 sqrt(2) eps,
    # and the two squarings and the addition add at most 3 eps / 2. Clamping
    # alpha at t = 1 changes alpha^2 by less than eps^2.
    eps = torch.finfo(dtype).eps
    tol = (2 * math.sqrt(2) + 1.5) * eps
    assert ((alpha**2 + sigma**2 - 1).abs() <= tol).all()


@pytest.mark.parametrize("dtype", DTYPES)
def test_cosine_schedule_matches_plain_trigonometry_away_from_the_end(
    dtype: torch.dtype,
) -> None:
    schedule = CosineGaussianSchedule()
    t = _dense_grid(dtype)
    angle = 0.5 * math.pi * t
    plain_alpha, plain_sigma = torch.cos(angle), torch.sin(angle)

    alpha, sigma = schedule.alpha(t), schedule.sigma(t)

    # Identical bit patterns (compared as integers, so signed zeros count)
    # wherever the plain cosine is non-negative, which is every grid point
    # except float32 t = 1.
    bits = torch.int32 if dtype == torch.float32 else torch.int64
    kept = plain_alpha >= 0
    assert torch.equal(alpha[kept].view(bits), plain_alpha[kept].view(bits))
    assert torch.equal(sigma.view(bits), plain_sigma.view(bits))
    expected_clamped = 1 if dtype == torch.float32 else 0
    assert (~kept).sum().item() == expected_clamped


@pytest.mark.parametrize("dtype", DTYPES)
def test_cosine_schedule_gradient_at_the_end(dtype: torch.dtype) -> None:
    schedule = CosineGaussianSchedule()
    t = torch.tensor(1.0, dtype=dtype, requires_grad=True)

    schedule.alpha(t).backward()

    # Where the clamp acts (float32 t = 1) the gradient is 0; in float64 the
    # cosine at t = 1 is positive and the gradient is -(pi / 2) sin(pi / 2),
    # which is -pi / 2 to the dtype's rounding.
    assert t.grad is not None
    if dtype == torch.float32:
        assert t.grad.item() == 0.0
    else:
        assert t.grad.item() == pytest.approx(-math.pi / 2, rel=torch.finfo(dtype).eps)
