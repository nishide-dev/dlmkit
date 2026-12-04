"""The derivatives of the cosine schedule and the differentiable capability.

The values of ``alpha`` and ``sigma`` themselves are pinned in
``test_unchanged_gaussian.py``.
"""

import math

import pytest
import torch
from torch import Tensor

from dlmkit.processes.gaussian import GaussianDiffusion
from dlmkit.protocols import (
    HasDifferentiableGaussianSchedule,
    HasGaussianSchedule,
    satisfies,
    unsatisfied,
)
from dlmkit.schedules.gaussian import (
    CosineGaussianSchedule,
    DifferentiableGaussianSchedule,
    GaussianSchedule,
)


class _MarginalOnly(GaussianSchedule):
    """A Gaussian schedule without derivatives."""

    def alpha(self, t: Tensor) -> Tensor:
        return 1 - t

    def sigma(self, t: Tensor) -> Tensor:
        return t


def test_derivatives_match_central_differences() -> None:
    schedule = CosineGaussianSchedule()
    t = torch.linspace(0.01, 0.99, 101, dtype=torch.float64)
    h = 1e-5
    # Truncation h^2 max|f'''| / 6 <= (pi/2)^3 1e-10 / 6 ~ 6.5e-11 and
    # rounding eps_64 / h ~ 2.2e-11, with margin.
    tolerance = 1e-9
    for value, derivative in (
        (schedule.alpha, schedule.alpha_prime),
        (schedule.sigma, schedule.sigma_prime),
    ):
        difference = (value(t + h) - value(t - h)) / (2 * h)
        assert torch.allclose(derivative(t), difference, rtol=0, atol=tolerance)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_derivatives_at_the_endpoints(dtype: torch.dtype) -> None:
    schedule = CosineGaussianSchedule()
    zero = torch.zeros(1, dtype=dtype)
    one = torch.ones(1, dtype=dtype)
    half_pi = torch.tensor(math.pi / 2, dtype=dtype)
    assert schedule.alpha_prime(zero).item() == 0.0
    assert schedule.sigma_prime(zero).item() == half_pi.item()
    # The analytic one-sided derivative, not the automatic derivative of the
    # clamped alpha (0 at float32 t = 1).
    assert schedule.alpha_prime(one).item() == -half_pi.item()
    if dtype == torch.float32:
        assert schedule.sigma_prime(one).item() == 0.0
    else:
        assert 0.0 <= schedule.sigma_prime(one).item() < 1e-15
    assert schedule.alpha_prime(zero).dtype == dtype


def test_d_is_positive_on_the_unit_interval() -> None:
    schedule = CosineGaussianSchedule()
    for dtype in (torch.float32, torch.float64):
        t = torch.linspace(0, 1, 1025, dtype=torch.float64).to(dtype)
        d = schedule.alpha(t) * schedule.sigma_prime(t) - schedule.alpha_prime(
            t
        ) * schedule.sigma(t)
        assert bool((d > 0).all())


def test_cosine_process_has_the_capability() -> None:
    process = GaussianDiffusion(CosineGaussianSchedule())
    assert isinstance(process.schedule, DifferentiableGaussianSchedule)
    assert satisfies(process, HasDifferentiableGaussianSchedule)
    assert satisfies(process, HasGaussianSchedule)


def test_a_schedule_without_derivatives_lacks_the_capability() -> None:
    process = GaussianDiffusion(_MarginalOnly())
    assert satisfies(process, HasGaussianSchedule)
    assert not satisfies(process, HasDifferentiableGaussianSchedule)
    problems = unsatisfied(process, HasDifferentiableGaussianSchedule)
    assert len(problems) == 1 and "schedule" in problems[0]


def test_a_schedule_must_implement_both_derivatives() -> None:
    class _OneDerivative(DifferentiableGaussianSchedule):
        def alpha(self, t: Tensor) -> Tensor:
            return 1 - t

        def sigma(self, t: Tensor) -> Tensor:
            return t

        def alpha_prime(self, t: Tensor) -> Tensor:
            return -torch.ones_like(t)

    with pytest.raises(TypeError):
        # Instantiated on purpose to show that the missing method is required.
        _OneDerivative()  # ty: ignore[abstract-class-instantiation]
