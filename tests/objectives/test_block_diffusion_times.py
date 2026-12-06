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

from dlmkit.objectives import BlockDiffusionObjective, MDLMObjective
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
    # One cell per seed (the first row): the cells of one call share a draw
    # and are dependent, the seeds are independent. So each bin's count over
    # the seeds is exactly binomial(seeds, 1 / bins) when the cell's time is
    # uniform; five standard deviations.
    first_rows = times.view(seeds, batch, -1)[:, 0]
    n = seeds
    tolerance = 5 * math.sqrt(n * (1 / bins) * (1 - 1 / bins))
    for position in range(first_rows.shape[1]):
        t = first_rows[:, position].double()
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


class _RowTimeModel:
    """Records the time of each row of a single-stream (MDLM) or two-stream
    (block diffusion) state."""

    def __init__(self) -> None:
        self.process = MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), MASK)
        self.representation = None
        self.times: list[Tensor] = []

    def predict(self, state: DiffusionState) -> Prediction:
        assert isinstance(state.t, Tensor)
        t = state.t if state.t.dim() == 1 else state.t[:, 0]
        self.times.append(t.clone())
        return Prediction(log_probs=torch.zeros(*state.x.shape, V))


def test_one_block_per_row_takes_the_rows_strata_as_mdlm_does() -> None:
    # A characterisation of the documented behaviour, not a bias test: with
    # one block per row no permutation is drawn, so the draws are exactly
    # MDLMObjective's, and with independent strata row i always takes the
    # i-th stratum of the batch. The estimate is unbiased over batches whose
    # row order is random (shuffled data), not for one fixed ordered batch.
    length, batch, eps = 8, 2, 1e-3
    sampler = UniformTimeSampler(eps=eps, independent_strata=True)
    middle = eps + (1 - eps) / 2
    block, mdlm = _RowTimeModel(), _RowTimeModel()
    ids = torch.zeros(batch, length, dtype=torch.long)
    for seed in range(200):
        BlockDiffusionObjective(length, sampler)(
            block, ids, generator=torch.Generator().manual_seed(seed)
        )
        MDLMObjective(sampler)(mdlm, ids, generator=torch.Generator().manual_seed(seed))
    block_times, mdlm_times = torch.stack(block.times), torch.stack(mdlm.times)
    assert torch.equal(block_times, mdlm_times)
    # Each row's marginal is its stratum: row 0 below the middle, row 1 above.
    assert bool((block_times[:, 0] <= middle + 1e-6).all())
    assert bool((block_times[:, 1] >= middle - 1e-6).all())
