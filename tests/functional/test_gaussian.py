"""Tests for the math of Gaussian diffusion."""

import math

import pytest
import torch

from dlmkit.functional.gaussian import gaussian_corrupt, gaussian_posterior


def _cosine(t: float) -> tuple[float, float]:
    return math.cos(math.pi * t / 2), math.sin(math.pi * t / 2)


def test_corrupt_is_alpha_x0_plus_sigma_noise() -> None:
    generator = torch.Generator().manual_seed(0)
    x0 = torch.randn(3, 4, 5, generator=generator)
    alpha = torch.tensor([1.0, 0.6, 0.0])
    sigma = torch.tensor([0.0, 0.8, 1.0])

    xt, noise = gaussian_corrupt(x0, alpha, sigma, generator=generator)

    assert xt.shape == noise.shape == x0.shape
    torch.testing.assert_close(
        xt, alpha[:, None, None] * x0 + sigma[:, None, None] * noise
    )


def test_corrupt_is_determined_by_generator() -> None:
    x0 = torch.zeros(2, 3, 4)
    alpha, sigma = torch.full((2,), 0.6), torch.full((2,), 0.8)

    first, _ = gaussian_corrupt(
        x0, alpha, sigma, generator=torch.Generator().manual_seed(1)
    )
    torch.manual_seed(5)  # the global RNG must not matter
    second, _ = gaussian_corrupt(
        x0, alpha, sigma, generator=torch.Generator().manual_seed(1)
    )

    torch.testing.assert_close(first, second, rtol=0, atol=0)


def _closed_form(x0: float, xt: float, s: float, t: float) -> tuple[float, float]:
    """Mean and std of x_s given (x_t, x_0) by conditioning the joint Gaussian.

    x_s = a_s x0 + s_s e1 and x_t = a_t x0 + s_t e, so (x_s, x_t) is jointly
    Gaussian given x0 with Cov(x_s, x_t) = Cov of the shared part. Written with
    the joint covariance, independent of the formula under test.
    """
    a_s, s_s = _cosine(s)
    a_t, s_t = _cosine(t)
    a_ts = a_t / a_s
    cov = a_ts * s_s**2  # Cov(x_s, x_t | x0)
    mean = a_s * x0 + cov / s_t**2 * (xt - a_t * x0)
    var = s_s**2 - cov**2 / s_t**2
    return mean, math.sqrt(max(var, 0.0))


@pytest.mark.parametrize(
    ("s", "t"), [(0.1, 0.2), (0.3, 0.9), (0.5, 0.51), (0.01, 1.0), (0.7, 0.99)]
)
def test_posterior_matches_closed_form(s: float, t: float) -> None:
    x0, xt = 0.7, -1.3
    a_s, s_s = _cosine(s)
    a_t, s_t = _cosine(t)

    mean, std = gaussian_posterior(
        torch.tensor([[[x0]]], dtype=torch.float64),
        torch.tensor([[[xt]]], dtype=torch.float64),
        torch.tensor([a_s], dtype=torch.float64),
        torch.tensor([s_s], dtype=torch.float64),
        torch.tensor([a_t], dtype=torch.float64),
        torch.tensor([s_t], dtype=torch.float64),
    )

    expected_mean, expected_std = _closed_form(x0, xt, s, t)
    assert mean.item() == pytest.approx(expected_mean, rel=1e-9, abs=1e-12)
    assert std.item() == pytest.approx(expected_std, rel=1e-9, abs=1e-12)


def test_posterior_broadcasts_per_sequence() -> None:
    x0 = torch.randn(2, 3, 4, generator=torch.Generator().manual_seed(0))
    xt = torch.randn(2, 3, 4, generator=torch.Generator().manual_seed(1))
    a_s, s_s = _cosine(0.2)
    a_t, s_t = _cosine(0.6)
    params = [torch.tensor([v, v]) for v in (a_s, s_s, a_t, s_t)]

    mean, std = gaussian_posterior(x0, xt, *params)

    assert mean.shape == x0.shape
    assert std.shape == (2, 1, 1)
    expected_mean, expected_std = _closed_form(
        x0[1, 2, 3].item(), xt[1, 2, 3].item(), 0.2, 0.6
    )
    assert mean[1, 2, 3].item() == pytest.approx(expected_mean, rel=1e-5, abs=1e-6)
    assert std[1, 0, 0].item() == pytest.approx(expected_std, rel=1e-5)


def test_posterior_at_data_end_returns_x0() -> None:
    # The last ancestral step reaches s = 0, where sigma_s = 0: x_s is x0.
    x0 = torch.randn(2, 3, 4, generator=torch.Generator().manual_seed(0))
    xt = torch.randn(2, 3, 4, generator=torch.Generator().manual_seed(1))
    a_t, s_t = _cosine(0.01)

    mean, std = gaussian_posterior(
        x0,
        xt,
        torch.ones(2),
        torch.zeros(2),
        torch.full((2,), a_t),
        torch.full((2,), s_t),
    )

    torch.testing.assert_close(mean, x0)
    assert (std == 0).all()


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_posterior_is_finite_over_a_fine_grid(dtype: torch.dtype) -> None:
    # Every step of a 1000-step grid from t = 1 to s = 0, including the steps
    # with sigma_s near zero and s close to t, where cancellation could make
    # the variance negative.
    grid = torch.linspace(1, 0, 1001, dtype=dtype)
    t, s = grid[:-1], grid[1:]
    alpha = lambda u: torch.cos(torch.pi * u / 2)  # noqa: E731
    sigma = lambda u: torch.sin(torch.pi * u / 2)  # noqa: E731
    x0 = torch.ones(1000, 1, 2, dtype=dtype)
    xt = -torch.ones(1000, 1, 2, dtype=dtype)

    mean, std = gaussian_posterior(x0, xt, alpha(s), sigma(s), alpha(t), sigma(t))

    assert torch.isfinite(mean).all()
    assert torch.isfinite(std).all()
    assert (std >= 0).all()
    # The std never exceeds sigma_s, the marginal std of x_s given x0.
    assert (std.flatten() <= sigma(s) + 1e-6).all()


def _cosine_posterior_std(s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Posterior std of the cosine schedule from the time difference, float64.

    With theta = pi u / 2, sigma_t^2 alpha_s^2 - alpha_t^2 sigma_s^2 factors into
    sin(theta_t - theta_s) sin(theta_t + theta_s), so

        var = sigma_s^2 sin(theta_t - theta_s) sin(theta_t + theta_s)
              / (alpha_s^2 sigma_t^2).

    ``t - s`` is computed from the times themselves, so the small difference
    never comes from subtracting nearly equal schedule values.
    """
    half_pi = math.pi / 2
    s, t = s.double(), t.double()
    var = (
        torch.sin(half_pi * s) ** 2
        * torch.sin(half_pi * (t - s))
        * torch.sin(half_pi * (t + s))
        / (torch.cos(half_pi * s) ** 2 * torch.sin(half_pi * t) ** 2)
    )
    return var.sqrt()


def test_posterior_std_over_100k_steps_with_float64_schedule_values() -> None:
    # The steps of a 100,000-step grid (float32 times, as LinearTimeGrid gives
    # them), except the last one, which reaches sigma_s = 0. The relative error
    # of the variance is about eps / (theta_t - theta_s): the subtraction in
    # sigma_ts^2 cancels to a fraction (theta_t - theta_s) ~ 1.6e-5 of its terms.
    # In float64 (eps 1.1e-16) that is about 1e-11, measured 1.0e-11; the
    # tolerance leaves a factor of 100. In float32 (eps 6e-8) the same bound is
    # 4e-3, measured 5.8e-3: float32 schedule values cannot reach it.
    times = torch.linspace(1, 1e-3, 100_001)
    t, s = times[:-2].double(), times[1:-1].double()
    alpha = lambda u: torch.cos(torch.pi * u / 2)  # noqa: E731
    sigma = lambda u: torch.sin(torch.pi * u / 2)  # noqa: E731
    x = torch.zeros(len(t), 1, 1, dtype=torch.float64)

    _, std = gaussian_posterior(x, x, alpha(s), sigma(s), alpha(t), sigma(t))

    expected = _cosine_posterior_std(s, t)
    relative_error = ((std.flatten() - expected) / expected).abs()
    assert relative_error.max().item() < 1e-9


def _posterior_inputs(sigma_s: float) -> list[torch.Tensor]:
    a_t, s_t = _cosine(0.3)
    a_s = math.sqrt(1 - sigma_s**2)
    return [
        torch.tensor([v], dtype=torch.float64, requires_grad=True)
        for v in (a_s, sigma_s, a_t, s_t)
    ]


def test_posterior_std_gradient_is_nan_at_sigma_s_zero() -> None:
    # Documented: the variance is zero there, the square root's derivative is
    # infinite and the variance's derivative zero, and their product is nan.
    x = torch.ones(1, 1, 1, dtype=torch.float64)
    params = _posterior_inputs(sigma_s=0.0)

    mean, std = gaussian_posterior(x, x, *params)
    std.sum().backward(retain_graph=True)

    # Every schedule input is connected to the graph and gets a nan gradient.
    grads = [p.grad for p in params]
    assert all(g is not None and bool(g.isnan().all()) for g in grads), grads
    for p in params:
        p.grad = None
    mean.sum().backward()
    grads = [p.grad for p in params]
    assert all(g is not None and bool(g.isfinite().all()) for g in grads), grads


def test_posterior_std_gradient_is_not_finite_where_the_variance_is_clamped() -> None:
    # At s = t, sigma_ts^2 is zero up to rounding and the clamp makes it zero:
    # the variance is zero with sigma_s > 0, and the gradient of std is nan
    # with respect to some schedule inputs. The mean's gradients stay finite.
    x = torch.ones(1, 1, 1, dtype=torch.float64)
    a, s = _cosine(0.4)
    params = [
        torch.tensor([v], dtype=torch.float64, requires_grad=True) for v in (a, s, a, s)
    ]

    mean, std = gaussian_posterior(x, x, *params)
    std.sum().backward(retain_graph=True)

    assert std.item() == 0
    grads = [p.grad for p in params]
    assert all(g is not None for g in grads)
    assert any(bool(g.isnan().any()) for g in grads if g is not None)
    for p in params:
        p.grad = None
    mean.sum().backward()
    grads = [p.grad for p in params]
    assert all(g is not None and bool(g.isfinite().all()) for g in grads), grads


def test_posterior_std_gradient_matches_finite_differences() -> None:
    # Where sigma_s > 0 and sigma_ts^2 > 0 (here sigma_s = 0.2, s < t) the
    # gradient is finite and correct. Central
    # differences with h = 1e-6 in float64 have truncation error O(h^2) and
    # rounding error O(eps / h) ~ 1e-10, far below the tolerance.
    x = torch.ones(1, 1, 1, dtype=torch.float64)
    params = _posterior_inputs(sigma_s=0.2)
    _, std = gaussian_posterior(x, x, *params)
    std.sum().backward()

    h = 1e-6
    for i, p in enumerate(params):
        shifted = [q.detach().clone() for q in params]
        shifted[i] += h
        upper = gaussian_posterior(x, x, *shifted)[1].item()
        shifted[i] -= 2 * h
        lower = gaussian_posterior(x, x, *shifted)[1].item()
        assert p.grad is not None, f"input {i} is not connected to std"
        assert p.grad.item() == pytest.approx((upper - lower) / (2 * h), rel=1e-6)
