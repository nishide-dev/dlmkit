"""The times of the block-diffusion objective: each (row, block) cell's time is
uniform over the sampler's range whatever the block's position, the set of
times keeps its stratification, and the loss is unbiased for a loss that
depends on the block's position.

The model here is a stand-in whose prediction at a noisy position ``i`` of
block ``b`` gives the negative log-likelihood ``c_i * t_b``. With
``alpha(t) = 1 - t`` the weight is ``1 / t``, so the expected loss given the
times is ``sum_b C_b t_b / N`` (``C_b`` the sum of ``c_i`` over the block,
``N`` the number of tokens), and under uniform times on ``[low, high]`` it is
``sum_b C_b (low + high) / 2 / N``.
"""

import math

import pytest
import torch
from torch import Tensor

from dlmkit.objectives import BlockDiffusionObjective
from dlmkit.processes import MaskedDiffusion
from dlmkit.schedules import (
    ClippedUniformTimeSampler,
    LogLinearInterpolatingSchedule,
    TimeSampler,
    UniformTimeSampler,
)
from dlmkit.types import DiffusionState, Prediction

V, MASK = 4, 3
LOW, HIGH = 0.3, 0.8


class _PositionModel:
    """Negative log-likelihood ``c_i * t_i`` at noisy position ``i``; records
    the time of each block."""

    def __init__(self, c: Tensor, block_size: int) -> None:
        self.process = MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), MASK)
        self.representation = None
        self.c = c
        self.block_size = block_size
        self.times: list[Tensor] = []

    def predict(self, state: DiffusionState) -> Prediction:
        assert isinstance(state.t, Tensor)
        batch, n = state.x.shape
        length = n // 2
        t = state.t[:, :length]
        self.times.append(t[:, :: self.block_size].clone())
        log_probs = torch.zeros(batch, n, V)
        log_probs[:, :length] = (-self.c * t)[..., None]
        return Prediction(log_probs=log_probs)


def _losses(
    c: Tensor, block_size: int, batch: int, seeds: range, sampler: TimeSampler
) -> tuple[Tensor, Tensor]:
    model = _PositionModel(c, block_size)
    objective = BlockDiffusionObjective(block_size, sampler)
    ids = torch.zeros(batch, c.shape[0], dtype=torch.long)
    losses = []
    for seed in seeds:
        out = objective(model, ids, generator=torch.Generator().manual_seed(seed))
        losses.append(out.loss)
    return torch.stack(losses).double(), torch.cat(model.times)


@pytest.mark.parametrize("block", [0, 3])
@pytest.mark.parametrize("batch", [1, 2])
def test_the_loss_is_unbiased_for_a_loss_that_depends_on_the_block(
    block: int, batch: int
) -> None:
    block_size, length, seeds = 4, 16, 4000
    c = torch.zeros(length)
    c[block * block_size : (block + 1) * block_size] = 1.0
    losses, _ = _losses(
        c, block_size, batch, range(seeds), ClippedUniformTimeSampler(LOW, HIGH)
    )
    tokens = batch * length
    exact = batch * block_size * (LOW + HIGH) / 2 / tokens
    # Each loss lies in [0, block_size / length], so its standard deviation is
    # at most half that (Popoviciu); five standard errors of the mean.
    bound = block_size / length / 2
    tolerance = 5 * bound / math.sqrt(seeds)
    assert abs(float(losses.mean()) - exact) < tolerance
    # Without the shuffle, the first block of a single row would always take
    # the lowest stratum: its mean time would be LOW + (HIGH - LOW) / 8.
    if batch == 1 and block == 0:
        ordered = block_size * (LOW + (HIGH - LOW) / 8) / tokens
        assert abs(ordered - exact) > 4 * tolerance


@pytest.mark.parametrize(
    "sampler",
    [
        ClippedUniformTimeSampler(LOW, HIGH),
        ClippedUniformTimeSampler(LOW, HIGH, independent_strata=False),
    ],
)
def test_each_block_position_takes_a_uniform_time(sampler: TimeSampler) -> None:
    block_size, length, batch, seeds, bins = 4, 16, 2, 2000, 4
    _, times = _losses(torch.ones(length), block_size, batch, range(seeds), sampler)
    assert times.shape == (seeds * batch, length // block_size)
    n = times.shape[0]
    # Each bin's count is binomial(n, 1 / bins); five standard deviations.
    tolerance = 5 * math.sqrt(n * (1 / bins) * (1 - 1 / bins))
    for position in range(times.shape[1]):
        t = times[:, position].double()
        assert float(t.min()) >= LOW - 1e-6 and float(t.max()) <= HIGH + 1e-6
        index = ((t - LOW) / (HIGH - LOW) * bins).floor().clamp(0, bins - 1).long()
        counts = torch.bincount(index, minlength=bins)
        assert (counts - n / bins).abs().max().item() < tolerance, (position, counts)


def test_the_times_keep_their_stratification() -> None:
    # One row, four blocks, independent strata: one time in each quarter of
    # the range, in an order drawn from the generator.
    block_size, length = 4, 16
    _, times = _losses(
        torch.ones(length),
        block_size,
        1,
        range(50),
        ClippedUniformTimeSampler(LOW, HIGH),
    )
    strata = ((times.double() - LOW) / (HIGH - LOW) * 4).floor().clamp(0, 3)
    assert all(sorted(row.tolist()) == [0, 1, 2, 3] for row in strata)
    assert len({tuple(row.tolist()) for row in strata}) > 1


def test_the_times_drawn_and_their_order() -> None:
    # The documented procedure: the sampler draws B * num_blocks times, then
    # a permutation of the cells is drawn from the same generator; cell j
    # (row-major) takes time number order[j]; the corruption draws after.
    block_size, length, batch = 4, 16, 2
    sampler = UniformTimeSampler(eps=1e-3, independent_strata=True)
    _, times = _losses(torch.ones(length), block_size, batch, range(7, 8), sampler)
    g = torch.Generator().manual_seed(7)
    drawn = sampler.sample(batch * 4, device=torch.device("cpu"), generator=g)
    order = torch.randperm(batch * 4, generator=g)
    assert torch.equal(times, drawn[order].view(batch, 4))


def test_one_block_draws_no_permutation() -> None:
    # With one block per row the times are the sampler's, in its order.
    length, batch = 8, 3
    sampler = UniformTimeSampler(eps=1e-3, independent_strata=True)
    _, times = _losses(torch.ones(length), length, batch, range(5, 6), sampler)
    g = torch.Generator().manual_seed(5)
    drawn = sampler.sample(batch, device=torch.device("cpu"), generator=g)
    assert torch.equal(times, drawn.view(batch, 1))
