"""``x0_from_velocity`` and ``velocity_loss_weight``."""

import math

import pytest
import torch
from torch import Tensor

from dlmkit.functional.gaussian import (
    velocity_from_x0,
    velocity_loss_weight,
    x0_from_velocity,
)
from dlmkit.schedules.gaussian import (
    CosineGaussianSchedule,
    DifferentiableGaussianSchedule,
    LinearGaussianSchedule,
)

EPS = torch.finfo(torch.float64).eps
SCHEDULES = [LinearGaussianSchedule(), CosineGaussianSchedule()]


def _per(value: Tensor) -> Tensor:
    return value[:, None, None]


def _quantities(
    schedule: DifferentiableGaussianSchedule, t: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    return (
        schedule.alpha(t),
        schedule.sigma(t),
        schedule.alpha_prime(t),
        schedule.sigma_prime(t),
    )


def _times() -> Tensor:
    generator = torch.Generator().manual_seed(0)
    fixed = torch.tensor([0.0, 0.25, 0.5, 1.0], dtype=torch.float64)
    return torch.cat([fixed, torch.rand(16, generator=generator, dtype=torch.float64)])


@pytest.mark.parametrize("schedule", SCHEDULES, ids=["linear", "cosine"])
def test_recovers_x0_from_the_path(schedule: DifferentiableGaussianSchedule) -> None:
    t = _times()
    generator = torch.Generator().manual_seed(1)
    x0 = torch.randn(len(t), 5, 4, generator=generator, dtype=torch.float64)
    noise = torch.randn(len(t), 5, 4, generator=generator, dtype=torch.float64)
    alpha, sigma, alpha_prime, sigma_prime = _quantities(schedule, t)
    xt = _per(alpha) * x0 + _per(sigma) * noise
    u = _per(alpha_prime) * x0 + _per(sigma_prime) * noise
    d = alpha * sigma_prime - alpha_prime * sigma

    got = x0_from_velocity(u, xt, alpha, sigma, alpha_prime, sigma_prime)

    scale = (_per(sigma_prime) * xt / _per(d)).abs() + (_per(sigma) * u / _per(d)).abs()
    assert bool(((got - x0).abs() <= 16 * EPS * (scale + x0.abs()) + 1e-300).all())
    if isinstance(schedule, LinearGaussianSchedule):
        assert torch.equal(got[0], xt[0])  # t = 0 gives x_t exactly (D = sigma' = 1)


@pytest.mark.parametrize("schedule", SCHEDULES, ids=["linear", "cosine"])
def test_round_trip_with_velocity_from_x0(
    schedule: DifferentiableGaussianSchedule,
) -> None:
    generator = torch.Generator().manual_seed(2)
    t = 0.05 + 0.95 * torch.rand(16, generator=generator, dtype=torch.float64)
    x0 = torch.randn(16, 5, 4, generator=generator, dtype=torch.float64)
    xt = torch.randn(16, 5, 4, generator=generator, dtype=torch.float64)
    q = _quantities(schedule, t)
    back = x0_from_velocity(velocity_from_x0(x0, xt, *q), xt, *q)
    assert torch.allclose(back, x0, rtol=1e-12, atol=1e-12)


def _args() -> dict[str, object]:
    t = torch.tensor([0.4, 0.6], dtype=torch.float64)
    alpha, sigma, alpha_prime, sigma_prime = _quantities(CosineGaussianSchedule(), t)
    x = torch.zeros(2, 3, 2, dtype=torch.float64)
    return {
        "velocity": x,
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


def _at(name: str, value: float) -> Tensor:
    quantity = _args()[name]
    assert isinstance(quantity, Tensor)
    quantity = quantity.clone()
    quantity[1] = value
    return quantity


BAD = [
    *(
        (_with(name, _at(name, bad)), ValueError)
        for name in ("alpha", "sigma", "alpha_prime", "sigma_prime")
        for bad in (math.nan, math.inf)
    ),
    (_with("alpha_prime", torch.tensor([10.0, 10.0], dtype=torch.float64)), ValueError),
    (
        {
            **_args(),
            "alpha_prime": torch.full((2,), -1.5e308, dtype=torch.float64),
            "sigma_prime": torch.full((2,), 1.5e308, dtype=torch.float64),
        },
        ValueError,
    ),
    (_with("velocity", torch.zeros(2, 3, 3, dtype=torch.float64)), ValueError),
    (_with("velocity", torch.zeros(2, 3, 2, dtype=torch.float32)), ValueError),
    (_with("xt", torch.zeros(2, 3, 2, dtype=torch.long)), TypeError),
    (_with("alpha", torch.ones(3, dtype=torch.float64)), ValueError),
    (_with("velocity", [[0.0]]), TypeError),
]


@pytest.mark.parametrize(("args", "error"), BAD)
def test_x0_from_velocity_rejects(
    args: dict[str, object], error: type[Exception]
) -> None:
    with pytest.raises(error):
        x0_from_velocity(**args)  # ty: ignore[invalid-argument-type]


def test_sigma_zero_is_allowed_for_x0_but_not_for_the_weight() -> None:
    args = _with("sigma", _at("sigma", 0.0))
    x0_from_velocity(**args)  # ty: ignore[invalid-argument-type]
    alpha, sigma, alpha_prime, sigma_prime = (
        args[name] for name in ("alpha", "sigma", "alpha_prime", "sigma_prime")
    )
    assert isinstance(alpha, Tensor) and isinstance(sigma, Tensor)
    assert isinstance(alpha_prime, Tensor) and isinstance(sigma_prime, Tensor)
    with pytest.raises(ValueError, match="sigma"):
        velocity_loss_weight(alpha, sigma, alpha_prime, sigma_prime)


@pytest.mark.parametrize("schedule", SCHEDULES, ids=["linear", "cosine"])
def test_velocity_loss_weight(schedule: DifferentiableGaussianSchedule) -> None:
    t = torch.linspace(1e-3, 1, 101, dtype=torch.float64)
    weight = velocity_loss_weight(*_quantities(schedule, t))
    if isinstance(schedule, LinearGaussianSchedule):
        expected = 1 / t**2
    else:
        expected = (math.pi / 2) ** 2 / torch.sin(math.pi / 2 * t) ** 2
    assert bool(((weight - expected).abs() <= 16 * EPS * expected).all())


def test_velocity_loss_weight_rejects() -> None:
    t = torch.tensor([0.4, 0.6], dtype=torch.float64)
    alpha, sigma, _, sigma_prime = _quantities(CosineGaussianSchedule(), t)
    with pytest.raises(ValueError):
        velocity_loss_weight(alpha, sigma, torch.full_like(t, 10.0), sigma_prime)
    with pytest.raises(TypeError):
        velocity_loss_weight(alpha, torch.ones(2, dtype=torch.long), alpha, sigma_prime)
