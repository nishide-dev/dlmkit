"""Tests for the discrete-time sampler of D3PM's grid.

The claim under test is that each sequence's index ``i`` is uniform on ``{1,
..., T}`` whatever its position in the batch, with or without stratification,
since the D3PM estimate ``L_prior + T * l_i`` is unbiased for a fixed batch
only then (``docs/discrete-diffusion.md``, 5.2). A stratification that gives
sequence ``b`` stratum ``b`` is uniform over the batch but not at each
position, so a check of the per-position marginal must be able to tell the
two apart: the negative control below draws in that way and fails the same
check.

Tolerance: with ``N`` batches, the frequency of each index at each position
is compared with ``1 / T`` within ``Z * sqrt(p (1 - p) / N)``. At ``Z = 5`` a
correct sampler fails one comparison with probability below ``1e-6``.
"""

import math
from collections.abc import Callable

import pytest
import torch
from torch import Tensor

from dlmkit.schedules.time_samplers import DiscreteTimeSampler

CPU = torch.device("cpu")
Z = 5.0
NUM_BATCHES = 20_000


def _indices(t: Tensor, num_steps: int) -> Tensor:
    return torch.round(t.double() * num_steps).long()


def test_times_are_the_float32_grid_points() -> None:
    num_steps = 1000
    sampler = DiscreteTimeSampler(num_steps, low_discrepancy=False)

    t = sampler.sample(5000, device=CPU, generator=torch.Generator().manual_seed(0))

    assert t.shape == (5000,)
    assert t.dtype == torch.float32
    i = _indices(t, num_steps)
    assert int(i.min()) >= 1
    assert int(i.max()) <= num_steps
    # Exactly the float32 rounding of the float64 i / T.
    assert torch.equal(t, (i.double() / num_steps).float())


@pytest.mark.parametrize("low_discrepancy", [True, False])
def test_both_ends_of_the_grid_are_drawn(low_discrepancy: bool) -> None:
    sampler = DiscreteTimeSampler(3, low_discrepancy=low_discrepancy)

    t = sampler.sample(300, device=CPU, generator=torch.Generator().manual_seed(1))

    assert set(_indices(t, 3).tolist()) == {1, 2, 3}
    assert t.max().item() == 1.0
    assert t.min().item() == pytest.approx(1 / 3)


def test_one_step_always_draws_t_equal_one() -> None:
    sampler = DiscreteTimeSampler(1)

    t = sampler.sample(7, device=CPU, generator=torch.Generator().manual_seed(0))

    assert torch.equal(t, torch.ones(7))


def _counts(
    draw: Callable[[torch.Generator], Tensor], batch_size: int, num_steps: int
) -> Tensor:
    """Counts ``[batch_size, num_steps]`` of each index at each position."""
    generator = torch.Generator().manual_seed(0)
    indices = torch.stack([draw(generator) for _ in range(NUM_BATCHES)]) - 1
    return torch.stack(
        [
            torch.bincount(indices[:, position], minlength=num_steps)
            for position in range(batch_size)
        ]
    ).double()


def _uniform_per_position(counts: Tensor) -> bool:
    num_steps = counts.shape[1]
    p = 1 / num_steps
    tolerance = Z * math.sqrt(p * (1 - p) / NUM_BATCHES)
    return bool(((counts / NUM_BATCHES - p).abs() <= tolerance).all())


# B = 4 and T = 6: B does not divide T, so the strata straddle indices.
BATCH = 4
STEPS = 6


@pytest.mark.parametrize("low_discrepancy", [True, False])
def test_each_sequence_index_is_uniform_whatever_its_position(
    low_discrepancy: bool,
) -> None:
    sampler = DiscreteTimeSampler(STEPS, low_discrepancy=low_discrepancy)

    def draw(generator: torch.Generator) -> Tensor:
        t = sampler.sample(BATCH, device=CPU, generator=generator)
        return _indices(t, STEPS)

    assert _uniform_per_position(_counts(draw, BATCH, STEPS))


def test_per_position_check_rejects_strata_assigned_by_position() -> None:
    # Negative control: sequence b draws from stratum b. Over the batch the
    # indices are uniform, but not at each position.
    def draw(generator: torch.Generator) -> Tensor:
        u = (torch.arange(BATCH) + torch.rand(BATCH, generator=generator)) / BATCH
        return (u * STEPS).long().clamp(max=STEPS - 1) + 1

    counts = _counts(draw, BATCH, STEPS)

    assert not _uniform_per_position(counts)
    # The pooled frequencies of the control are uniform, so only the check
    # per position can tell it from the right sampler.
    pooled = counts.sum(0) / (NUM_BATCHES * BATCH)
    p = 1 / STEPS
    assert bool(
        ((pooled - p).abs() <= Z * math.sqrt(p * (1 - p) / (NUM_BATCHES * BATCH))).all()
    )


def test_stratified_batch_covers_the_grid_evenly() -> None:
    # With T = 8 and B = 4 the strata are the index pairs {1, 2}, {3, 4},
    # {5, 6}, {7, 8}: each holds exactly one sequence of every batch.
    sampler = DiscreteTimeSampler(8, low_discrepancy=True)
    generator = torch.Generator().manual_seed(0)

    for _ in range(50):
        i = _indices(sampler.sample(4, device=CPU, generator=generator), 8)
        assert torch.equal(((i - 1) // 2).sort().values, torch.arange(4))


def test_reproducible_with_generator() -> None:
    sampler = DiscreteTimeSampler(100)

    first = sampler.sample(8, device=CPU, generator=torch.Generator().manual_seed(3))
    second = sampler.sample(8, device=CPU, generator=torch.Generator().manual_seed(3))

    assert torch.equal(first, second)


@pytest.mark.parametrize("num_steps", [1.5, "4", True, None])
def test_rejects_num_steps_that_are_not_integers(num_steps: object) -> None:
    with pytest.raises(TypeError, match="num_steps"):
        DiscreteTimeSampler(num_steps)  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("num_steps", [0, -3, 2**23])
def test_rejects_num_steps_out_of_range(num_steps: int) -> None:
    with pytest.raises(ValueError, match="num_steps"):
        DiscreteTimeSampler(num_steps)


class _Five:
    def __index__(self) -> int:
        return 5


def test_accepts_integer_like_num_steps() -> None:
    sampler = DiscreteTimeSampler(_Five())  # ty: ignore[invalid-argument-type]

    assert sampler.num_steps == 5
    assert type(sampler.num_steps) is int


def test_rejects_a_low_discrepancy_that_is_not_a_bool() -> None:
    with pytest.raises(TypeError, match="low_discrepancy"):
        DiscreteTimeSampler(5, low_discrepancy=1)  # ty: ignore[invalid-argument-type]
