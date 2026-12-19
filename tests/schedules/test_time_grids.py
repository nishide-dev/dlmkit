"""Tests for inference-time grids."""

import hashlib

import pytest
import torch

from dlmkit.schedules.time_grids import LinearTimeGrid

CPU = torch.device("cpu")


def test_linear_grid_values() -> None:
    grid = LinearTimeGrid(4, t_start=1.0, t_end=0.2)

    times = grid.times(device=CPU)

    torch.testing.assert_close(times, torch.tensor([1.0, 0.8, 0.6, 0.4, 0.2]))


def test_linear_grid_defaults_are_descending_and_positive() -> None:
    times = LinearTimeGrid(128).times(device=CPU)

    assert times.shape == (129,)
    assert times.dtype == torch.float32
    assert times[0].item() == 1.0
    assert times[-1].item() == pytest.approx(1e-3)
    assert bool((times[1:] < times[:-1]).all())


# SHA-256 of the times' float.hex() strings, joined by spaces, recorded before
# t_end = 0 was accepted: the grids of the earlier arguments must stay
# the same bit for bit, since samples recorded with the earlier implementation
# were drawn on them (LinearTimeGrid(256), and grids of 64 and 1000 steps).
EARLIER_GRIDS = [
    ((4, 1.0, 0.2), "ae1dbd6c5adbf987668d20dd33cf00b157238c68c47cebba70ba2d891421da8d"),
    (
        (8, 1.0, 1e-3),
        "313569a0f2198c392d9d4418bcd0353eb41d94b89a4d33469ace5812bf7f7c6d",
    ),
    (
        (128, 1.0, 1e-3),
        "33c351492c271dee456e1ded92241e63e613a4e57a3e2eadfa6dde4006696898",
    ),
    (
        (256, 1.0, 1e-3),
        "962f2a0957629d87da6fcdbe06f161234879817507699f9da852cab4bb255d90",
    ),
    (
        (1000, 1.0, 1e-3),
        "3c05d77ae9dd32664a238a4d6541283d1468538ed96e979200e423100d7b6a08",
    ),
    ((5, 0.9, 0.2), "251662d5719efe9dc619cf23f4c4ed7ce043bccd5abfc5b98cdc1b5d3486cfdd"),
    (
        (300, 0.5, 1e-4),
        "dfd70667230abe2f3a2d43b4e3d7cef0894574698c3043325d74610a1ed605cb",
    ),
    (
        (300, 0.05, 1e-4),
        "db21345703f2a424fdab02fdb9b0c65a5f4698473b4136608d6634272f8d0edc",
    ),
    ((7, 1.0, 0.5), "85662ab694d09d190118e5b42bf680d9f1ea4b58e873038fbc1c75fc1b06c00e"),
]


@pytest.mark.parametrize(("arguments", "digest"), EARLIER_GRIDS)
def test_linear_grid_keeps_the_times_of_earlier_arguments(
    arguments: tuple[int, float, float], digest: str
) -> None:
    num_steps, t_start, t_end = arguments
    times = LinearTimeGrid(num_steps, t_start=t_start, t_end=t_end).times(device=CPU)

    assert times.dtype == torch.float32
    text = " ".join(float(time).hex() for time in times.tolist())
    assert hashlib.sha256(text.encode()).hexdigest() == digest


# The bound of the t_end = 0 grid, derived (see LinearTimeGrid): t_start * (k /
# T) in float64 is off by a relative 2^-52 at most (two correctly rounded
# operations, each 2^-53), and rounding it to float32 adds at most half an
# ulp, 2^-25 on [0.5, 1) and less below; a value rounded up to 1 is off by the
# float64 error only. So every time is within 2^-25 + 2^-52 of the exact one,
# inside 2^-24, the overall error allowed for each grid time.
GRID_TOLERANCE = 2.0**-25 + 2.0**-52
LARGEST_STEPS_TO_ZERO = 2**23 - 1


def _check_grid_to_zero(grid: LinearTimeGrid, t_start: float) -> None:
    times = grid.times(device=CPU)
    num_steps = grid.num_steps

    assert times.shape == (num_steps + 1,)
    assert times.dtype == torch.float32
    assert times[0].item() == torch.tensor(t_start, dtype=torch.float32).item()
    assert times[-1].item() == 0.0
    assert bool((times[1:] < times[:-1]).all())
    k = torch.arange(num_steps, -1, -1, dtype=torch.float64)
    exact = t_start * k / num_steps
    assert (times.double() - exact).abs().max().item() <= GRID_TOLERANCE


@pytest.mark.parametrize(
    "num_steps", [*range(1, 65), 100, 256, 1000, 1024, 4096, 100_000]
)
def test_linear_grid_ending_at_zero_gives_the_discrete_times(num_steps: int) -> None:
    # The D3PM grid 1, (T - 1)/T, ..., 1/T, 0: exact ends, strictly
    # decreasing, each time (T - k)/T within the derived bound, and accepted
    # by the samplers' check of the times.
    grid = LinearTimeGrid(num_steps, t_end=0.0)

    _check_grid_to_zero(grid, 1.0)


@pytest.mark.parametrize("t_start", [1.0, 0.9, 0.5 + 2.0**-30, 1e-3])
def test_linear_grid_ending_at_zero_at_the_largest_supported_num_steps(
    t_start: float,
) -> None:
    # The derivation's edge: 2^23 - 1 steps, also from times just above a
    # power of 2, where the float32 spacing is largest relative to t_start.
    _check_grid_to_zero(
        LinearTimeGrid(LARGEST_STEPS_TO_ZERO, t_start=t_start, t_end=0), t_start
    )


@pytest.mark.parametrize(
    ("num_steps", "t_start"),
    [(LARGEST_STEPS_TO_ZERO + 1, 1.0), (2**24 + 1, 1.0), (4, 2.0**-124)],
)
def test_linear_grid_ending_at_zero_rejects_unsupported_arguments(
    num_steps: int, t_start: float
) -> None:
    # 2^24 + 1 steps from 1 would repeat a float32 time; the range is the
    # derived sufficient one. t_end > 0 has no such limit (unchanged).
    with pytest.raises(ValueError, match=r"with t_end = 0, need num_steps < 2\^23"):
        LinearTimeGrid(num_steps, t_start=t_start, t_end=0)
    LinearTimeGrid(num_steps, t_start=t_start, t_end=t_start / 2)


def test_linear_grid_ending_at_zero_is_the_same_on_every_device() -> None:
    grid = LinearTimeGrid(7, t_start=0.9, t_end=0)

    assert torch.equal(grid.times(device=CPU), grid.times(device=torch.device("cpu:0")))
    torch.testing.assert_close(
        grid.times(device=CPU),
        torch.tensor([0.9 * k / 7 for k in range(7, -1, -1)]),
        rtol=0,
        atol=GRID_TOLERANCE,
    )


def test_linear_grid_ending_at_zero_may_start_below_one() -> None:
    times = LinearTimeGrid(4, t_start=0.5, t_end=0).times(device=CPU)

    assert torch.equal(times, torch.tensor([0.5, 0.375, 0.25, 0.125, 0.0]))


@pytest.mark.parametrize(
    ("num_steps", "t_start", "t_end"),
    [
        (0, 1.0, 1e-3),
        (4, 1.0, -1e-3),
        (4, 1.0, -1.0),
        (4, 0.5, 0.5),
        (4, 0.5, 0.7),
        (4, 0.0, 0.0),
        (4, 1.5, 0.1),
        (4, 1.5, 0.0),
    ],
)
def test_linear_grid_rejects_invalid_arguments(
    num_steps: int, t_start: float, t_end: float
) -> None:
    with pytest.raises(ValueError):
        LinearTimeGrid(num_steps, t_start=t_start, t_end=t_end)


def test_linear_grid_names_the_rule_it_breaks() -> None:
    with pytest.raises(
        ValueError,
        match=r"need 0 <= t_end < t_start <= 1, got t_start=1.0, t_end=-0.5",
    ):
        LinearTimeGrid(4, t_end=-0.5)


def test_linear_grid_ending_at_zero_ignores_the_default_device() -> None:
    # Regression: the t_end = 0 grid is computed on the CPU whatever
    # torch's default device is (a "meta" default cannot compute values).
    # The context manager sets the default device and restores the earlier
    # state on exit. Restoring with set_default_device(get_default_device())
    # would instead leave a "cpu" default, and the torch function mode behind
    # it, active for the tests after this one.
    with torch.device("meta"):
        # Where a tensor is created, not torch.get_default_device(), which
        # does not see this context manager in some supported torch releases.
        assert torch.empty(0).device == torch.device("meta")
        times = LinearTimeGrid(4, t_end=0).times(device=CPU)

    assert times.device == CPU
    assert torch.equal(times, torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0]))
