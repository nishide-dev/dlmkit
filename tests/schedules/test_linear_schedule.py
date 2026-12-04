"""The linear Gaussian schedule of rectified flow and flow matching."""

import math
import pickle

import pytest
import torch

from dlmkit.functional.gaussian import gaussian_posterior
from dlmkit.processes.gaussian import GaussianDiffusion
from dlmkit.protocols import HasDifferentiableGaussianSchedule, satisfies
from dlmkit.schedules.gaussian import LinearGaussianSchedule


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_endpoints_and_derivatives_are_exact(dtype: torch.dtype) -> None:
    schedule = LinearGaussianSchedule()
    ends = torch.tensor([0.0, 1.0], dtype=dtype)
    assert schedule.alpha(ends).tolist() == [1.0, 0.0]
    assert schedule.sigma(ends).tolist() == [0.0, 1.0]
    t = torch.linspace(0, 1, 1025, dtype=torch.float64).to(dtype)
    alpha_prime, sigma_prime = schedule.alpha_prime(t), schedule.sigma_prime(t)
    assert alpha_prime.dtype == dtype and bool((alpha_prime == -1).all())
    assert bool((sigma_prime == 1).all())
    d = schedule.alpha(t.double()) * 1.0 + schedule.sigma(t.double())
    assert bool((d == 1).all())


def test_capability() -> None:
    assert satisfies(
        GaussianDiffusion(LinearGaussianSchedule()), HasDifferentiableGaussianSchedule
    )


def test_markov_transition_variance_is_positive() -> None:
    schedule = LinearGaussianSchedule()
    t = torch.linspace(0, 1, 1025, dtype=torch.float64)
    s, u = t[:-1], t[1:]  # s < u
    alpha_s, sigma_s = schedule.alpha(s), schedule.sigma(s)
    alpha_t, sigma_t = schedule.alpha(u), schedule.sigma(u)
    variance = sigma_t**2 - (alpha_t / alpha_s) ** 2 * sigma_s**2
    assert bool((variance > 0).all())
    x = torch.zeros(1024, 1)
    _, std = gaussian_posterior(x, x, alpha_s, sigma_s, alpha_t, sigma_t)
    assert bool((std[1:] > 0).all()) and std[0].item() == 0.0  # s = 0


# --- The noise scale ------------------------------------------------------------


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64]
)
def test_default_noise_scale_gives_sigma_equal_to_t(dtype: torch.dtype) -> None:
    # The default scale must not change a single bit of sigma or its derivative.
    schedule = LinearGaussianSchedule()
    assert schedule.noise_scale == 1.0
    t = torch.linspace(0, 1, 1025, dtype=torch.float64).to(dtype)
    sigma = schedule.sigma(t)
    assert sigma.dtype == dtype and torch.equal(sigma, t)
    assert sigma.data_ptr() != t.data_ptr()
    sigma_prime = schedule.sigma_prime(t)
    assert sigma_prime.dtype == dtype and bool((sigma_prime == 1).all())


@pytest.mark.parametrize("scale", [2.0, 0.5, 3.0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_noise_scale_multiplies_sigma_and_its_derivative(
    scale: float, dtype: torch.dtype
) -> None:
    # alpha(t) = 1 - t, sigma(t) = c t, alpha' = -1, sigma' = c and
    # D = alpha sigma' - alpha' sigma = c (1 - t) + c t = c.
    schedule = LinearGaussianSchedule(noise_scale=scale)
    t = torch.linspace(0, 1, 1025, dtype=torch.float64).to(dtype)
    assert torch.equal(schedule.alpha(t), 1 - t)
    # Multiplying by a power of two is exact; 3 t is rounded once.
    assert torch.equal(schedule.sigma(t), t * scale)
    assert schedule.sigma(torch.ones(1, dtype=dtype)).item() == scale
    assert bool((schedule.alpha_prime(t) == -1).all())
    sigma_prime = schedule.sigma_prime(t)
    assert sigma_prime.dtype == dtype and bool((sigma_prime == scale).all())
    td = t.double()
    d = schedule.alpha(td) * schedule.sigma_prime(td) - schedule.alpha_prime(
        td
    ) * schedule.sigma(td)
    # Two roundings of terms at most c in size.
    assert torch.allclose(d, torch.full_like(d, scale), rtol=0, atol=4 * scale * 2**-52)


def test_noise_scale_derivative_matches_central_differences() -> None:
    schedule = LinearGaussianSchedule(noise_scale=2.0)
    t = torch.linspace(0.01, 0.99, 101, dtype=torch.float64)
    h = 1e-5
    # sigma is linear: no truncation error; rounding about 2 c eps_64 / h.
    tolerance = 1e-9
    difference = (schedule.sigma(t + h) - schedule.sigma(t - h)) / (2 * h)
    assert torch.allclose(schedule.sigma_prime(t), difference, rtol=0, atol=tolerance)


def test_noise_scale_keeps_the_markov_transition_variance_positive() -> None:
    # sigma / alpha = c t / (1 - t) strictly increases for any c > 0.
    schedule = LinearGaussianSchedule(noise_scale=2.0)
    t = torch.linspace(0, 1, 1025, dtype=torch.float64)
    s, u = t[:-1], t[1:]
    alpha_s, sigma_s = schedule.alpha(s), schedule.sigma(s)
    alpha_t, sigma_t = schedule.alpha(u), schedule.sigma(u)
    variance = sigma_t**2 - (alpha_t / alpha_s) ** 2 * sigma_s**2
    assert bool((variance > 0).all())


@pytest.mark.parametrize("scale", [0.0, -1.0, math.inf, math.nan])
def test_noise_scale_must_be_positive_and_finite(scale: float) -> None:
    with pytest.raises(ValueError, match="noise_scale"):
        LinearGaussianSchedule(noise_scale=scale)


def test_noise_scale_must_be_a_real_number() -> None:
    with pytest.raises(TypeError, match="noise_scale"):
        LinearGaussianSchedule(noise_scale="2")  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError, match="noise_scale"):
        LinearGaussianSchedule(noise_scale=True)


@pytest.mark.parametrize("scale", [1e-50, 1e39, 3.5e38])
def test_noise_scale_must_be_a_positive_finite_float32(scale: float) -> None:
    # 1e-50 rounds to 0 in float32, 1e39 and 3.5e38 to infinity.
    with pytest.raises(ValueError, match="noise_scale"):
        LinearGaussianSchedule(noise_scale=scale)


@pytest.mark.parametrize("scale", [1e-40, 3.4e38])
def test_noise_scale_at_the_ends_of_the_float32_range_is_accepted(
    scale: float,
) -> None:
    # A float32 subnormal and a value near the largest finite float32 round to
    # positive finite values.
    schedule = LinearGaussianSchedule(noise_scale=scale)
    sigma_1 = schedule.sigma(torch.ones(1))
    assert bool(torch.isfinite(sigma_1).all()) and sigma_1.item() > 0


def test_noise_scale_is_configuration_not_state() -> None:
    # The scale is not in the state dict: a checkpoint holds no scale, and a
    # schedule must be rebuilt with the same value. Pickling keeps it.
    schedule = LinearGaussianSchedule(2.0)
    assert schedule.noise_scale == 2.0
    assert schedule.state_dict() == {}
    assert repr(schedule) == "LinearGaussianSchedule(noise_scale=2.0)"
    restored = pickle.loads(pickle.dumps(schedule))
    assert isinstance(restored, LinearGaussianSchedule)
    assert restored.noise_scale == 2.0
    t = torch.linspace(0, 1, 9)
    assert torch.equal(restored.sigma(t), schedule.sigma(t))
