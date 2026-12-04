"""The math of the ELF (Embedded Language Flows) sampler: the clipped
velocity, the re-noising step, the flow step and the random time grid.

Times are this library's: ``t = 0`` is data and ``t = 1`` is noise. ELF's own
time runs the other way, ``tau = 1 - t``.
"""

import math

import pytest
import torch
from torch import Tensor

from dlmkit.functional.gaussian import (
    elf_flow_step,
    elf_renoise,
    elf_renoise_time,
    elf_time_grid,
    elf_velocity,
)

F64 = torch.float64


def _per(value: Tensor) -> Tensor:
    return value[:, None, None]


# --- elf_velocity -----------------------------------------------------------


def test_velocity_divides_by_the_time_clipped_below() -> None:
    generator = torch.Generator().manual_seed(0)
    x0 = torch.randn(4, 3, 2, generator=generator, dtype=F64)
    xt = torch.randn(4, 3, 2, generator=generator, dtype=F64)
    t = torch.tensor([0.0, 0.01, 0.05, 0.75], dtype=F64)

    v = elf_velocity(x0, xt, t, min_time=0.05)

    denominator = torch.tensor([0.05, 0.05, 0.05, 0.75], dtype=F64)
    torch.testing.assert_close(v, (x0 - xt) / _per(denominator), rtol=0, atol=0)
    assert v.dtype == F64 and v.shape == x0.shape


def test_velocity_of_the_true_data_is_the_path_derivative() -> None:
    # On z_t = (1 - t) x + c t eps, d z / d(1 - t) = x - c eps = (x - z_t) / t.
    generator = torch.Generator().manual_seed(1)
    x = torch.randn(3, 5, 4, generator=generator, dtype=F64)
    eps = torch.randn(3, 5, 4, generator=generator, dtype=F64)
    t = torch.tensor([0.2, 0.5, 0.9], dtype=F64)
    c = 2.0
    zt = _per(1 - t) * x + c * _per(t) * eps

    v = elf_velocity(x, zt, t, min_time=0.05)

    torch.testing.assert_close(v, x - c * eps, rtol=1e-12, atol=1e-12)


def test_velocity_keeps_the_dtype_of_the_state() -> None:
    x0 = torch.ones(2, 3, 4)
    t = torch.tensor([0.5, 0.25], dtype=F64)
    v = elf_velocity(x0, torch.zeros(2, 3, 4), t, min_time=0.05)
    assert v.dtype == torch.float32
    torch.testing.assert_close(v[1], torch.full((3, 4), 4.0), rtol=0, atol=0)


@pytest.mark.parametrize(
    ("arguments", "error", "message"),
    [
        ({"t": torch.ones(3)}, ValueError, "t must be"),
        ({"min_time": 0.0}, ValueError, "min_time must be positive"),
        ({"min_time": math.inf}, ValueError, "min_time must be positive"),
        ({"min_time": True}, TypeError, "min_time must be a real number"),
        ({"t": torch.tensor([0.5, math.nan])}, ValueError, "t must be finite"),
        ({"t": torch.tensor([1, 0])}, TypeError, "t must be floating point"),
        ({"x0": torch.ones(2, 3, 4, dtype=F64)}, ValueError, "same dtype"),
    ],
)
def test_velocity_checks(arguments: dict, error: type[Exception], message: str) -> None:
    values = {
        "x0": torch.ones(2, 3, 4),
        "xt": torch.zeros(2, 3, 4),
        "t": torch.tensor([0.5, 0.25]),
        "min_time": 0.05,
    }
    values.update(arguments)
    with pytest.raises(error, match=message):
        elf_velocity(
            values["x0"], values["xt"], values["t"], min_time=values["min_time"]
        )


# --- elf_renoise_time -------------------------------------------------------


def test_renoise_time_hand_values() -> None:
    t = torch.tensor([0.75, 0.5, 0.5, 0.25], dtype=F64)
    t_next = torch.tensor([0.5, 0.25, 0.375, 0.0], dtype=F64)
    gamma = 1.5
    # h = t - t_next = 0.25, 0.25, 0.125, 0.25: alpha = 1 - 1.5 h.
    alpha, t_back = elf_renoise_time(t, t_next, gamma)
    expected_alpha = torch.tensor([0.625, 0.625, 0.8125, 0.625], dtype=F64)
    torch.testing.assert_close(alpha, expected_alpha, rtol=0, atol=0)
    # ELF's time is scaled by alpha: 1 - t_back = alpha (1 - t).
    torch.testing.assert_close(1 - t_back, expected_alpha * (1 - t), rtol=0, atol=1e-15)


def test_renoise_time_clips_alpha_to_zero() -> None:
    t = torch.tensor([0.9, 0.5], dtype=F64)
    t_next = torch.tensor([0.1, 0.0], dtype=F64)
    alpha, t_back = elf_renoise_time(t, t_next, 10.0)
    assert torch.equal(alpha, torch.zeros(2, dtype=F64))
    assert torch.equal(t_back, torch.ones(2, dtype=F64))


def test_gamma_zero_keeps_the_time_bit_for_bit() -> None:
    generator = torch.Generator().manual_seed(2)
    t = torch.rand(64, generator=generator, dtype=F64)
    t_next = t * torch.rand(64, generator=generator, dtype=F64)
    alpha, t_back = elf_renoise_time(t, t_next, 0.0)
    assert torch.equal(alpha, torch.ones_like(t))
    assert torch.equal(t_back, t)


def test_renoise_time_moves_toward_noise_only() -> None:
    generator = torch.Generator().manual_seed(3)
    t = torch.rand(256, generator=generator, dtype=F64)
    t_next = t * torch.rand(256, generator=generator, dtype=F64)
    alpha, t_back = elf_renoise_time(t, t_next, 2.5)
    assert bool(((alpha >= 0) & (alpha <= 1)).all())
    assert bool(((t_back >= t) & (t_back <= 1)).all())


@pytest.mark.parametrize(
    ("gamma", "error", "message"),
    [
        (-0.5, ValueError, "gamma must be finite and at least 0"),
        (math.nan, ValueError, "gamma must be finite and at least 0"),
        ("1", TypeError, "gamma must be a real number"),
    ],
)
def test_renoise_time_checks_gamma(
    gamma: object, error: type[Exception], message: str
) -> None:
    t = torch.tensor([0.5])
    with pytest.raises(error, match=message):
        elf_renoise_time(t, t / 2, gamma)  # ty: ignore[invalid-argument-type]  # wrong type on purpose


def test_renoise_time_checks_the_shapes() -> None:
    with pytest.raises(ValueError, match="same shape"):
        elf_renoise_time(torch.ones(2), torch.zeros(3), 1.0)


# --- elf_renoise ------------------------------------------------------------


def test_renoise_mixes_the_state_and_scaled_noise() -> None:
    generator = torch.Generator().manual_seed(4)
    xt = torch.randn(3, 4, 2, generator=generator, dtype=F64)
    noise = torch.randn(3, 4, 2, generator=generator, dtype=F64)
    alpha = torch.tensor([1.0, 0.625, 0.0], dtype=F64)

    out = elf_renoise(xt, noise, alpha, noise_scale=2.0)

    expected = _per(alpha) * xt + _per(1 - alpha) * 2.0 * noise
    torch.testing.assert_close(out, expected, rtol=0, atol=1e-15)
    assert torch.equal(out[0], xt[0])
    assert torch.equal(out[2], 2.0 * noise[2])


def test_renoise_of_a_path_state_lands_on_the_data_coefficient_of_t_back() -> None:
    # The data's coefficient becomes alpha (1 - t) = 1 - t_back: the state's
    # signal is that of time t_back (its noise is not the path's c t_back eps).
    generator = torch.Generator().manual_seed(5)
    x = torch.randn(2, 3, 4, generator=generator, dtype=F64)
    t = torch.tensor([0.5, 0.25], dtype=F64)
    alpha, t_back = elf_renoise_time(t, torch.tensor([0.25, 0.0], dtype=F64), 1.5)
    zero = torch.zeros_like(x)
    out = elf_renoise(_per(1 - t) * x, zero, alpha, noise_scale=2.0)
    torch.testing.assert_close(out, _per(1 - t_back) * x, rtol=1e-15, atol=1e-15)


def test_renoise_checks() -> None:
    xt = torch.zeros(2, 3, 4)
    with pytest.raises(ValueError, match="noise_scale must be positive"):
        elf_renoise(xt, xt, torch.ones(2), noise_scale=0.0)
    with pytest.raises(ValueError, match="alpha must be in"):
        elf_renoise(xt, xt, torch.tensor([1.5, 0.5]), noise_scale=2.0)
    with pytest.raises(ValueError, match="same shape"):
        elf_renoise(xt, torch.zeros(2, 3, 5), torch.ones(2), noise_scale=2.0)


# --- elf_flow_step ----------------------------------------------------------


def test_flow_step_hand_values() -> None:
    xt = torch.full((2, 1, 1), 3.0, dtype=F64)
    velocity = torch.tensor([[[2.0]], [[-4.0]]], dtype=F64)
    out = elf_flow_step(
        xt,
        velocity,
        torch.tensor([0.75, 0.5], dtype=F64),
        torch.tensor([0.5, 0.0], dtype=F64),
    )
    torch.testing.assert_close(
        out, torch.tensor([[[3.5]], [[1.0]]], dtype=F64), rtol=0, atol=0
    )


def test_a_step_with_the_true_data_stays_on_the_straight_path() -> None:
    # With the exact x and t >= min_time, the step from t to t_next lands on
    # z_{t_next} = (1 - t_next) x + c t_next eps: the path is straight.
    generator = torch.Generator().manual_seed(6)
    x = torch.randn(3, 4, 2, generator=generator, dtype=F64)
    eps = torch.randn(3, 4, 2, generator=generator, dtype=F64)
    t = torch.tensor([0.9, 0.5, 0.06], dtype=F64)
    t_next = torch.tensor([0.4, 0.0, 0.01], dtype=F64)
    c = 2.0
    zt = _per(1 - t) * x + c * _per(t) * eps

    out = elf_flow_step(zt, elf_velocity(x, zt, t, min_time=0.05), t, t_next)

    torch.testing.assert_close(
        out, _per(1 - t_next) * x + c * _per(t_next) * eps, rtol=1e-12, atol=1e-12
    )


# --- elf_time_grid ----------------------------------------------------------


@pytest.mark.parametrize("num_steps", [1, 2, 5, 32])
def test_grid_endpoints_order_and_length(num_steps: int) -> None:
    generator = torch.Generator().manual_seed(7)
    grid = elf_time_grid(
        num_steps,
        location=1.5,
        scale=0.8,
        generator=generator,
        device=torch.device("cpu"),
    )
    assert grid.dtype == F64 and grid.shape == (num_steps + 1,)
    assert grid[0].item() == 1.0 and grid[-1].item() == 0.0
    assert bool((grid[1:] <= grid[:-1]).all())
    assert bool(((grid[1:-1] > 0) & (grid[1:-1] < 1)).all())


def test_one_step_draws_nothing() -> None:
    generator = torch.Generator().manual_seed(8)
    state = generator.get_state()
    grid = elf_time_grid(
        1, location=1.5, scale=0.8, generator=generator, device=torch.device("cpu")
    )
    assert grid.tolist() == [1.0, 0.0]
    assert torch.equal(generator.get_state(), state)


def test_grid_interior_is_the_sorted_logistic_of_the_draws() -> None:
    num_steps = 9
    grid = elf_time_grid(
        num_steps,
        location=1.5,
        scale=0.8,
        generator=torch.Generator().manual_seed(9),
        device=torch.device("cpu"),
    )
    draws = torch.randn(num_steps - 1, generator=torch.Generator().manual_seed(9))
    expected = torch.sigmoid(1.5 + 0.8 * draws.double()).sort(descending=True).values
    torch.testing.assert_close(grid[1:-1], expected, rtol=0, atol=0)


def test_grid_reproducible_with_a_generator() -> None:
    def grid(seed: int) -> Tensor:
        return elf_time_grid(
            16,
            location=1.5,
            scale=0.8,
            generator=torch.Generator().manual_seed(seed),
            device=torch.device("cpu"),
        )

    assert torch.equal(grid(10), grid(10))
    assert not torch.equal(grid(10), grid(11))


def test_grid_interior_times_are_logit_normal() -> None:
    # The interior times of a grid are a sorted sample of N - 1 independent
    # draws, and the grids are independent, so the pooled times are n
    # independent draws of t = sigmoid(m), m ~ N(1.5, 0.8^2). By the
    # Dvoretzky-Kiefer-Wolfowitz inequality (Massart's constant), the
    # empirical CDF is within eps = sqrt(log(2 / delta) / (2 n)) of the true
    # one everywhere with probability at least 1 - delta.
    generator = torch.Generator().manual_seed(12)
    grids, num_steps = 400, 32
    times = torch.cat(
        [
            elf_time_grid(
                num_steps,
                location=1.5,
                scale=0.8,
                generator=generator,
                device=torch.device("cpu"),
            )[1:-1]
            for _ in range(grids)
        ]
    )
    n = times.numel()
    assert n == grids * (num_steps - 1)
    delta = 1e-6
    eps = math.sqrt(math.log(2 / delta) / (2 * n))
    values = times.sort().values
    cdf = torch.special.ndtr((torch.logit(values) - 1.5) / 0.8)
    above = torch.arange(1, n + 1, dtype=F64) / n - cdf
    below = cdf - torch.arange(0, n, dtype=F64) / n
    assert max(above.max().item(), below.max().item()) <= eps
    # The ELF time 1 - t is logit-normal with location -1.5: its median.
    median = torch.sigmoid(torch.tensor(-1.5, dtype=F64)).item()
    share = (1 - times < median).double().mean().item()
    assert abs(share - 0.5) <= eps


@pytest.mark.parametrize(
    ("arguments", "error", "message"),
    [
        ({"num_steps": 0}, ValueError, "num_steps must be at least 1"),
        ({"num_steps": 2.5}, TypeError, "num_steps must be an integer"),
        ({"scale": 0.0}, ValueError, "scale must be positive"),
        ({"scale": -1.0}, ValueError, "scale must be positive"),
        ({"location": math.inf}, ValueError, "location must be finite"),
    ],
)
def test_grid_checks(arguments: dict, error: type[Exception], message: str) -> None:
    values: dict = {"num_steps": 4, "location": 1.5, "scale": 0.8}
    values.update(arguments)
    with pytest.raises(error, match=message):
        elf_time_grid(
            values["num_steps"],
            location=values["location"],
            scale=values["scale"],
            device=torch.device("cpu"),
        )
