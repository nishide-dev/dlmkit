"""``velocity_from_x0``: the formula, its entrance checks, and the identity
with the probability-flow ODE of Song et al. (2021)."""

import math
from fractions import Fraction

import pytest
import torch
from torch import Tensor

from dlmkit.functional.gaussian import velocity_from_x0
from dlmkit.schedules.gaussian import CosineGaussianSchedule

SCHEDULE = CosineGaussianSchedule()


def _quantities(t: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    return (
        SCHEDULE.alpha(t),
        SCHEDULE.sigma(t),
        SCHEDULE.alpha_prime(t),
        SCHEDULE.sigma_prime(t),
    )


def _per(value: Tensor) -> Tensor:
    return value[:, None, None]


def test_formula_against_two_independent_forms() -> None:
    generator = torch.Generator().manual_seed(0)
    shape = (3, 5, 4)
    t = 0.05 + 0.9 * torch.rand(3, generator=generator, dtype=torch.float64)
    x0 = torch.randn(shape, generator=generator, dtype=torch.float64)
    noise = torch.randn(shape, generator=generator, dtype=torch.float64)
    alpha, sigma, alpha_prime, sigma_prime = _quantities(t)
    xt = _per(alpha) * x0 + _per(sigma) * noise

    u = velocity_from_x0(x0, xt, alpha, sigma, alpha_prime, sigma_prime)

    d = alpha * sigma_prime - alpha_prime * sigma
    # Rounding of a few operations on terms of these sizes, with margin.
    scale = (_per(sigma_prime) * xt / _per(sigma)).abs() + (
        _per(d) * x0 / _per(sigma)
    ).abs()
    tolerance = 16 * torch.finfo(torch.float64).eps * scale + 1e-300
    direct = _per(alpha_prime) * x0 + _per(sigma_prime) * (
        xt - _per(alpha) * x0
    ) / _per(sigma)
    path = _per(alpha_prime) * x0 + _per(sigma_prime) * noise
    assert u.dtype == torch.float64 and u.shape == shape
    assert bool(((u - direct).abs() <= tolerance).all())
    assert bool(((u - path).abs() <= tolerance).all())


def test_cancellation_against_exact_rationals() -> None:
    # sigma' x_t / sigma and D x_0 / sigma nearly cancel.
    t = torch.tensor([0.02], dtype=torch.float64)
    alpha, sigma, alpha_prime, sigma_prime = _quantities(t)
    xt = torch.tensor([[[1.25]]], dtype=torch.float64)
    x0 = xt - 1e-6

    u = velocity_from_x0(x0, xt, alpha, sigma, alpha_prime, sigma_prime)

    a, s, ap, sp = (
        Fraction(float(q[0])) for q in (alpha, sigma, alpha_prime, sigma_prime)
    )
    exact = (sp * Fraction(float(xt)) - (a * sp - ap * s) * Fraction(float(x0))) / s
    term = abs(float(sp * Fraction(float(xt)) / s))
    tolerance = 16 * torch.finfo(torch.float64).eps * 2 * term
    assert abs(float(u) - float(exact)) <= tolerance


def test_float32_states_with_float64_schedule_quantities() -> None:
    generator = torch.Generator().manual_seed(1)
    t = torch.tensor([0.3, 0.7], dtype=torch.float64)
    alpha, sigma, alpha_prime, sigma_prime = _quantities(t)
    x0 = torch.randn(2, 3, 2, generator=generator)
    xt = torch.randn(2, 3, 2, generator=generator)

    u = velocity_from_x0(x0, xt, alpha, sigma, alpha_prime, sigma_prime)

    # The quantities are converted to the dtype of xt, then the formula runs.
    a, s, ap, sp = (q.float() for q in (alpha, sigma, alpha_prime, sigma_prime))
    d = a * sp - ap * s
    expected = (_per(sp) * xt - _per(d) * x0) / _per(s)
    assert u.dtype == torch.float32
    assert torch.equal(u, expected)


def _args() -> dict[str, object]:
    t = torch.tensor([0.4, 0.6], dtype=torch.float64)
    alpha, sigma, alpha_prime, sigma_prime = _quantities(t)
    x = torch.zeros(2, 3, 2, dtype=torch.float64)
    return {
        "x0": x,
        "xt": x.clone(),
        "alpha": alpha,
        "sigma": sigma,
        "alpha_prime": alpha_prime,
        "sigma_prime": sigma_prime,
    }


def _with(name: str, value: object) -> dict[str, object]:
    args = _args()
    args[name] = value
    return args


def _sigma_at(value: float) -> Tensor:
    sigma = _args()["sigma"]
    assert isinstance(sigma, Tensor)
    sigma = sigma.clone()
    sigma[1] = value
    return sigma


@pytest.mark.parametrize(
    ("args", "error"),
    [
        (_with("x0", [[0.0]]), TypeError),
        (_with("xt", torch.zeros(2, 3, 2, dtype=torch.long)), TypeError),
        (_with("xt", torch.zeros(2, 3, 2, dtype=torch.float16)), ValueError),
        (_with("x0", torch.zeros(2, 3, 2, dtype=torch.float32)), ValueError),
        (_with("x0", torch.zeros(2, 3, 3, dtype=torch.float64)), ValueError),
        (_with("alpha", torch.ones(3, dtype=torch.float64)), ValueError),
        (_with("sigma", torch.ones(2, dtype=torch.long)), TypeError),
        (_with("sigma", _sigma_at(0.0)), ValueError),
        (_with("sigma", _sigma_at(-0.5)), ValueError),
        (_with("sigma", _sigma_at(math.nan)), ValueError),
        (_with("sigma", _sigma_at(math.inf)), ValueError),
        # D = alpha sigma' - alpha' sigma <= 0.
        (
            _with("alpha_prime", torch.tensor([10.0, 10.0], dtype=torch.float64)),
            ValueError,
        ),
        (
            _with("alpha_prime", torch.tensor([math.nan, -1.0], dtype=torch.float64)),
            ValueError,
        ),
        # D overflows to +inf.
        (
            {
                **_args(),
                "alpha_prime": torch.full((2,), -1.5e308, dtype=torch.float64),
                "sigma_prime": torch.full((2,), 1.5e308, dtype=torch.float64),
            },
            ValueError,
        ),
    ],
)
def test_rejects(args: dict[str, object], error: type[Exception]) -> None:
    with pytest.raises(error):
        velocity_from_x0(**args)  # ty: ignore[invalid-argument-type]


def test_probability_flow_identity() -> None:
    # Song et al. (2021), eq. 13: dx = [f x - g^2 s / 2] dt for the linear
    # SDE of the marginal N(alpha x0, sigma^2), with f = alpha' / alpha,
    # g^2 = 2 sigma sigma' - 2 (alpha' / alpha) sigma^2, and the exact score
    # of Gaussian data N(mu, c^2).
    mu, c = 0.5, 0.3
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(64, generator=generator, dtype=torch.float64)
    for k in range(1, 20):
        t = torch.tensor([0.05 * k], dtype=torch.float64)
        alpha, sigma, alpha_prime, sigma_prime = _quantities(t)
        a, s, ap, sp = (float(q[0]) for q in (alpha, sigma, alpha_prime, sigma_prime))
        variance = a * a * c * c + s * s
        score = -(x - a * mu) / variance
        f = ap / a
        g2 = 2 * s * sp - 2 * (ap / a) * s * s
        drift, correction = f * x, 0.5 * g2 * score
        left = drift - correction
        posterior_mean = mu + (a * c * c / variance) * (x - a * mu)

        right = velocity_from_x0(
            posterior_mean[None, :], x[None, :], alpha, sigma, alpha_prime, sigma_prime
        )[0]

        tolerance = 1e-12 * (drift.abs() + correction.abs() + right.abs())
        assert bool(((left - right).abs() <= tolerance).all()), k
