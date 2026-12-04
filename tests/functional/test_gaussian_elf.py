"""The math of the ELF (Embedded Language Flows) objective.

The clipped velocity, the self-conditioning guidance target, the guidance
scale distribution and the logit-normal draw. The statistical tests fix their
seeds and take their tolerances from the sample size with the
Dvoretzky-Kiefer-Wolfowitz inequality: the empirical distribution function of
``n`` independent draws is further than ``eps`` from the true one anywhere
with probability at most ``2 exp(-2 n eps^2)``.
"""

import math

import pytest
import torch
from torch import Tensor

from dlmkit.functional.gaussian import (
    elf_guidance_scale,
    elf_guided_velocity,
    elf_velocity,
    sample_elf_guidance_scale,
    sample_logit_normal,
)

FAILURE_PROBABILITY = 1e-6


def _dkw_tolerance(n: int) -> float:
    return math.sqrt(math.log(2 / FAILURE_PROBABILITY) / (2 * n))


def _empirical_cdf(draws: Tensor, points: Tensor) -> Tensor:
    return (draws.double()[None, :] <= points.double()[:, None]).double().mean(dim=1)


def _normal_cdf(x: Tensor) -> Tensor:
    return 0.5 * (1 + torch.erf(x / math.sqrt(2)))


# The clipped velocity.


def test_velocity_is_the_flow_velocity_above_the_clip() -> None:
    # On z = (1 - t) x + c t noise, (x - z) / t = x - c noise: the velocity of
    # ELF's straight path from the noise to the data, the same at every t.
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(4, 3, 5, generator=generator, dtype=torch.float64)
    noise = torch.randn(4, 3, 5, generator=generator, dtype=torch.float64)
    t = torch.tensor([0.05, 0.2, 0.7, 1.0], dtype=torch.float64)
    c = 2.0
    z = (1 - t)[:, None, None] * x + c * t[:, None, None] * noise
    torch.testing.assert_close(elf_velocity(x, z, t), x - c * noise)


def test_velocity_is_clipped_below_the_minimum_time() -> None:
    # Below min_time the division is by min_time, so the velocity shrinks in
    # proportion to t: t / min_time of the flow velocity.
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(3, 2, 4, generator=generator, dtype=torch.float64)
    noise = torch.randn(3, 2, 4, generator=generator, dtype=torch.float64)
    t = torch.tensor([0.0, 0.01, 0.04], dtype=torch.float64)
    z = (1 - t)[:, None, None] * x + 2.0 * t[:, None, None] * noise
    expected = (t / 0.05)[:, None, None] * (x - 2.0 * noise)
    torch.testing.assert_close(elf_velocity(x, z, t), expected)


def test_velocity_hand_computed() -> None:
    x = torch.tensor([[[1.0, -2.0]], [[3.0, 0.5]]])
    z = torch.tensor([[[0.5, 0.0]], [[1.0, 1.5]]])
    t = torch.tensor([0.5, 0.02])
    expected = torch.tensor([[[1.0, -4.0]], [[40.0, -20.0]]])
    torch.testing.assert_close(elf_velocity(x, z, t), expected)
    # Another minimum time.
    expected_01 = torch.tensor([[[1.0, -4.0]], [[20.0, -10.0]]])
    torch.testing.assert_close(elf_velocity(x, z, t, min_time=0.1), expected_01)


def test_velocity_error_is_the_clipped_weight_times_the_x0_error() -> None:
    # For one z, |v(x_hat) - v(x)|^2 = |x_hat - x|^2 / max(t, 0.05)^2: the
    # loss on the velocity weights the error of x by 1 / max(t, 0.05)^2.
    generator = torch.Generator().manual_seed(2)
    x = torch.randn(5, 4, 3, generator=generator, dtype=torch.float64)
    x_hat = torch.randn(5, 4, 3, generator=generator, dtype=torch.float64)
    z = torch.randn(5, 4, 3, generator=generator, dtype=torch.float64)
    t = torch.tensor([0.0, 0.001, 0.05, 0.3, 1.0], dtype=torch.float64)
    velocity_error = (elf_velocity(x_hat, z, t) - elf_velocity(x, z, t)).pow(2)
    weight = 1 / t.clamp_min(0.05).pow(2)
    torch.testing.assert_close(
        velocity_error, weight[:, None, None] * (x_hat - x).pow(2)
    )


def test_velocity_keeps_dtype_and_gradient() -> None:
    x = torch.randn(2, 3, 4, requires_grad=True)
    z = torch.randn(2, 3, 4)
    t = torch.tensor([0.3, 0.6])
    v = elf_velocity(x, z, t)
    assert v.dtype == torch.float32
    v.sum().backward()
    assert x.grad is not None
    torch.testing.assert_close(x.grad, (1 / t)[:, None, None].expand(2, 3, 4))


@pytest.mark.parametrize("min_time", [0.0, -0.1, math.inf, math.nan])
def test_velocity_rejects_a_bad_minimum_time(min_time: float) -> None:
    x = torch.zeros(1, 2, 3)
    with pytest.raises(ValueError, match="min_time"):
        elf_velocity(x, x, torch.ones(1), min_time=min_time)


def test_velocity_rejects_a_time_of_another_shape() -> None:
    x = torch.zeros(2, 2, 3)
    with pytest.raises(ValueError, match=r"\[B\]"):
        elf_velocity(x, x, torch.ones(2, 2))


def test_velocity_rejects_states_of_different_shapes() -> None:
    with pytest.raises(ValueError, match="same shape"):
        elf_velocity(torch.zeros(2, 2, 3), torch.zeros(2, 3, 3), torch.ones(2))


# The guidance target.


def test_guided_velocity_hand_computed() -> None:
    # v + (1 - 1/omega)(v_c - v_u), row by row:
    # omega 2: 1 + 0.5 * (3 - 2) = 1.5, and -1 + 0.5 * (0 - 4) = -3;
    # omega 0.5: 1 + (1 - 2) * (3 - 2) = 0, and -1 - (0 - 4) = 3;
    # omega 1: no guidance, 1 and -1;
    # omega 5: 1 + 0.8 * (3 - 2) = 1.8, and -1 + 0.8 * (0 - 4) = -4.2.
    velocity = torch.tensor([[[1.0, -1.0]]]).expand(4, 1, 2)
    cond = torch.tensor([[[3.0, 0.0]]]).expand(4, 1, 2)
    uncond = torch.tensor([[[2.0, 4.0]]]).expand(4, 1, 2)
    omega = torch.tensor([2.0, 0.5, 1.0, 5.0])
    expected = torch.tensor([[[1.5, -3.0]], [[0.0, 3.0]], [[1.0, -1.0]], [[1.8, -4.2]]])
    torch.testing.assert_close(
        elf_guided_velocity(velocity, cond, uncond, omega), expected
    )


def test_guided_velocity_without_difference_is_the_velocity() -> None:
    generator = torch.Generator().manual_seed(3)
    velocity = torch.randn(3, 4, 2, generator=generator)
    same = torch.randn(3, 4, 2, generator=generator)
    omega = torch.tensor([0.5, 2.0, 5.0])
    torch.testing.assert_close(
        elf_guided_velocity(velocity, same, same, omega), velocity
    )


@pytest.mark.parametrize("omega", [0.0, -1.0, math.inf, math.nan])
def test_guided_velocity_rejects_a_bad_scale(omega: float) -> None:
    v = torch.zeros(1, 2, 3)
    with pytest.raises(ValueError, match="guidance_scale"):
        elf_guided_velocity(v, v, v, torch.tensor([omega]))


def test_guided_velocity_rejects_mismatched_shapes() -> None:
    v = torch.zeros(2, 2, 3)
    with pytest.raises(ValueError, match="same shape"):
        elf_guided_velocity(v, torch.zeros(2, 2, 4), v, torch.ones(2))
    with pytest.raises(ValueError, match=r"\[B\]"):
        elf_guided_velocity(v, v, v, torch.ones(3))


# The guidance scale.


def test_guidance_scale_map_hand_computed() -> None:
    # omega = 1.5 * 4^u - 1: u 0, 1/2 and 1 give 0.5, 2 and 5.
    u = torch.tensor([0.0, 0.5, 1.0])
    torch.testing.assert_close(elf_guidance_scale(u), torch.tensor([0.5, 2.0, 5.0]))
    # Other bounds: (1 + low)((1 + high) / (1 + low))^u - 1.
    torch.testing.assert_close(
        elf_guidance_scale(torch.tensor([0.0, 0.5, 1.0]), low=0.0, high=3.0),
        torch.tensor([0.0, 1.0, 3.0]),
    )


def test_equal_guidance_bounds_give_that_scale() -> None:
    u = torch.tensor([0.0, 0.3, 1.0])
    assert torch.equal(elf_guidance_scale(u, low=2.0, high=2.0), torch.full((3,), 2.0))


@pytest.mark.parametrize(
    ("low", "high"),
    [
        (-0.9999999999999999, 1e308),
        (-0.9999999999999999, 1.7976931348623157e308),
        (0.5, 1e308),
        (-0.9999999999999999, -0.5),
        (1e300, 1e308),
    ],
)
def test_guidance_scale_map_at_extreme_bounds(low: float, high: float) -> None:
    # The map is computed without forming (1 + high) / (1 + low), which can
    # overflow: the ends map exactly to the bounds and every value is finite,
    # inside them and non-decreasing.
    u = torch.linspace(0, 1, 101, dtype=torch.float64)
    omega = elf_guidance_scale(u, low=low, high=high)
    assert bool(torch.isfinite(omega).all())
    assert float(omega[0]) == low
    assert float(omega[-1]) == high
    assert float(omega.min()) >= low and float(omega.max()) <= high
    assert bool((omega.diff() >= 0).all())
    # The middle is the geometric middle of 1 + omega (in logarithms).
    middle = (math.log1p(low) + math.log1p(high)) / 2
    assert math.isclose(
        math.log1p(float(omega[50])), middle, rel_tol=1e-12, abs_tol=1e-12
    )


def test_guidance_scale_map_ends_are_the_bounds() -> None:
    for low, high in ((0.5, 5.0), (0.0, 3.0), (-0.5, 0.25)):
        ends = elf_guidance_scale(
            torch.tensor([0.0, 1.0], dtype=torch.float64), low=low, high=high
        )
        assert ends.tolist() == [low, high]


def test_guidance_scale_map_matches_the_closed_form_for_the_defaults() -> None:
    # omega = 1.5 * 4^u - 1, to float64 rounding.
    u = torch.linspace(0, 1, 1001, dtype=torch.float64)
    torch.testing.assert_close(
        elf_guidance_scale(u), 1.5 * 4.0**u - 1, rtol=4e-16, atol=4e-16
    )


def test_guidance_scale_map_is_increasing() -> None:
    u = torch.linspace(0, 1, 1001)
    omega = elf_guidance_scale(u)
    assert bool((omega.diff() > 0).all())


@pytest.mark.parametrize(
    ("low", "high"), [(-1.0, 5.0), (-2.0, 5.0), (3.0, 1.0), (0.5, math.inf)]
)
def test_guidance_scale_rejects_bad_bounds(low: float, high: float) -> None:
    with pytest.raises(ValueError, match=r"low|high"):
        elf_guidance_scale(torch.zeros(1), low=low, high=high)
    with pytest.raises(ValueError, match=r"low|high"):
        sample_elf_guidance_scale(1, low=low, high=high)


def test_guidance_scale_draws_lie_in_the_support() -> None:
    generator = torch.Generator().manual_seed(4)
    omega = sample_elf_guidance_scale(100_000, generator=generator)
    assert omega.shape == (100_000,)
    assert omega.dtype == torch.float32
    assert float(omega.min()) >= 0.5
    assert float(omega.max()) <= 5.0
    # The ends are reached up to the sampling resolution.
    assert float(omega.min()) < 0.51
    assert float(omega.max()) > 4.9


def test_guidance_scale_distribution() -> None:
    # 1 + omega is log-uniform on [1.5, 6]: F(omega) = ln((1 + omega) / 1.5) / ln 4.
    n = 40_000
    generator = torch.Generator().manual_seed(5)
    omega = sample_elf_guidance_scale(n, generator=generator)
    points = torch.linspace(0.5, 5.0, 46, dtype=torch.float64)
    expected = torch.log((1 + points) / 1.5) / math.log(4)
    gap = (_empirical_cdf(omega, points) - expected).abs().max()
    assert float(gap) <= _dkw_tolerance(n)


def test_guidance_scale_quantiles() -> None:
    # The quantile at level q is 1.5 * 4^q - 1; with the DKW band the
    # empirical quantile lies between the true quantiles at q -+ eps.
    n = 40_000
    eps = _dkw_tolerance(n)
    generator = torch.Generator().manual_seed(6)
    omega = sample_elf_guidance_scale(n, generator=generator).double()
    for q in (0.05, 0.25, 0.5, 0.75, 0.95):
        empirical = float(torch.quantile(omega, q))
        lower = 1.5 * 4 ** max(q - eps, 0.0) - 1
        upper = 1.5 * 4 ** min(q + eps, 1.0) - 1
        assert lower <= empirical <= upper, (q, empirical, lower, upper)


def test_guidance_scale_is_reproducible_with_a_generator() -> None:
    first = sample_elf_guidance_scale(64, generator=torch.Generator().manual_seed(7))
    second = sample_elf_guidance_scale(64, generator=torch.Generator().manual_seed(7))
    other = sample_elf_guidance_scale(64, generator=torch.Generator().manual_seed(8))
    assert torch.equal(first, second)
    assert not torch.equal(first, other)


def test_guidance_scale_maps_one_uniform_draw_per_row() -> None:
    # The draw is torch.rand from the generator, mapped by elf_guidance_scale.
    generator = torch.Generator().manual_seed(9)
    u = torch.rand(32, generator=torch.Generator().manual_seed(9))
    torch.testing.assert_close(
        sample_elf_guidance_scale(32, generator=generator), elf_guidance_scale(u)
    )


# The logit-normal draw.


def test_logit_normal_is_the_logistic_of_a_normal_draw() -> None:
    # sigmoid(mean + std n) with n drawn by torch.randn from the generator:
    # no affine map onto [eps, 1], unlike LogitNormalTimeSampler.
    generator = torch.Generator().manual_seed(10)
    draws = sample_logit_normal((6, 3), mean=1.5, std=0.8, generator=generator)
    n = torch.randn(6, 3, generator=torch.Generator().manual_seed(10))
    assert draws.shape == (6, 3)
    assert draws.dtype == torch.float32
    torch.testing.assert_close(draws, torch.sigmoid(1.5 + 0.8 * n))


def test_logit_normal_distribution() -> None:
    # F(s) = Phi((logit(s) - mean) / std); ELF's time, written in this
    # library's time (t = 0 is data), has mean 1.5 and std 0.8.
    n = 40_000
    generator = torch.Generator().manual_seed(11)
    s = sample_logit_normal((n,), mean=1.5, std=0.8, generator=generator)
    assert float(s.min()) >= 0.0
    assert float(s.max()) <= 1.0
    points = torch.linspace(0.02, 0.98, 49, dtype=torch.float64)
    expected = _normal_cdf((torch.logit(points) - 1.5) / 0.8)
    gap = (_empirical_cdf(s, points) - expected).abs().max()
    assert float(gap) <= _dkw_tolerance(n)


def test_logit_normal_reaches_below_a_remapped_floor() -> None:
    # Without the affine map, a low mean puts many draws below 1e-3, where
    # LogitNormalTimeSampler(eps=1e-3) can put none.
    generator = torch.Generator().manual_seed(12)
    s = sample_logit_normal((1000,), mean=-9.0, std=0.8, generator=generator)
    assert int((s < 1e-3).sum()) > 0


@pytest.mark.parametrize(("mean", "std"), [(math.nan, 1.0), (0.0, 0.0), (0.0, -1.0)])
def test_logit_normal_rejects_bad_parameters(mean: float, std: float) -> None:
    with pytest.raises(ValueError, match=r"mean|std"):
        sample_logit_normal((2,), mean=mean, std=std)
