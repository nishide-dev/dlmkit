"""The rejection resampling of the block-diffusion objective (``resample=True``):
the masked fraction of a block is counted over its eligible positions (valid
and not context), blocks without one are skipped, the input the network sees
satisfies the condition, an unsatisfiable batch is refused before anything is
drawn, the draws are reproducible, the rounds are bounded, and it is off by
default."""

import pytest
import torch
from torch import Tensor

import dlmkit.objectives.block_diffusion as block_diffusion
from dlmkit.objectives import BlockDiffusionObjective
from dlmkit.processes import MaskedDiffusion
from dlmkit.schedules import (
    ClippedUniformTimeSampler,
    LogLinearInterpolatingSchedule,
    UniformTimeSampler,
)
from dlmkit.types import DiffusionState, Prediction

V, MASK = 8, 7
LOW, HIGH = 0.3, 0.8


class _RecordingModel:
    """Records the noisy half of every two-stream input."""

    def __init__(self) -> None:
        self.process = MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), MASK)
        self.representation = None
        self.inputs: list[Tensor] = []

    def predict(self, state: DiffusionState) -> Prediction:
        batch, n = state.x.shape
        self.inputs.append(state.x[:, : n // 2].clone())
        return Prediction(log_probs=torch.zeros(batch, n, V))


def _ids(batch: int, length: int, seed: int = 0) -> Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, MASK, (batch, length), generator=g)


def _objective(block_size: int, low: float = LOW, high: float = HIGH):
    return BlockDiffusionObjective(
        block_size, ClippedUniformTimeSampler(low, high), resample=True
    )


def _check_accepted(
    xt: Tensor, x0: Tensor, eligible: Tensor, block_size: int, low: float, high: float
) -> int:
    """Assert the condition on every block with an eligible position; return
    the number of such blocks."""
    batch = x0.shape[0]
    assert torch.equal(xt[~eligible], x0[~eligible])  # padding, context: clean
    counts = eligible.view(batch, -1, block_size).sum(-1)
    masked = ((xt == MASK) & eligible).view(batch, -1, block_size).sum(-1)
    checked = 0
    for n, k in zip(counts.flatten().tolist(), masked.flatten().tolist(), strict=True):
        if n:
            assert low <= k / n <= high, (k, n)
            checked += 1
    return checked


@pytest.mark.parametrize("seed", range(5))
def test_padded_blocks_count_only_their_valid_positions(seed: int) -> None:
    model, ids = _RecordingModel(), _ids(2, 8)
    mask = torch.ones(2, 8, dtype=torch.bool)
    mask[0, 4:] = False  # a fully padded block: skipped
    mask[1, 6:] = False  # a block with two valid positions
    _objective(4)(model, ids, mask, generator=torch.Generator().manual_seed(seed))
    assert _check_accepted(model.inputs[0], ids, mask, 4, LOW, HIGH) == 3


@pytest.mark.parametrize("seed", range(5))
def test_context_is_restored_before_the_condition_is_checked(seed: int) -> None:
    model, ids = _RecordingModel(), _ids(2, 8)
    target = torch.ones(2, 8, dtype=torch.bool)
    target[:, :2] = False  # two context positions in the first block
    mask = torch.ones(2, 8, dtype=torch.bool)
    mask[1, 7] = False
    _objective(4)(
        model,
        ids,
        mask,
        target_mask=target,
        generator=torch.Generator().manual_seed(seed),
    )
    assert _check_accepted(model.inputs[0], ids, mask & target, 4, LOW, HIGH) == 4


def test_a_block_that_can_never_be_accepted_is_refused_before_any_draw() -> None:
    # Three context positions leave one eligible position: its fraction is
    # 0 or 1, neither in [0.3, 0.8].
    model, ids = _RecordingModel(), _ids(1, 8)
    target = torch.ones(1, 8, dtype=torch.bool)
    target[0, :3] = False
    g = torch.Generator().manual_seed(0)
    state = g.get_state()
    with pytest.raises(ValueError, match=r"block 0 of row 0 has 1 eligible"):
        _objective(4)(model, ids, target_mask=target, generator=g)
    assert torch.equal(g.get_state(), state) and not model.inputs


def test_the_draws_are_reproducible_from_the_generator() -> None:
    ids = _ids(4, 16)
    seen = []
    for seed in (3, 3, 4):
        model = _RecordingModel()
        _objective(4)(model, ids, generator=torch.Generator().manual_seed(seed))
        seen.append(model.inputs[0])
    assert torch.equal(seen[0], seen[1])
    assert not torch.equal(seen[0], seen[2])


def test_the_rounds_are_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    # Exactly half of each block of 8 masked, for 32 blocks: almost never all
    # at once in one round.
    monkeypatch.setattr(block_diffusion, "_MAX_RESAMPLE_ROUNDS", 1)
    with pytest.raises(RuntimeError, match="1 rounds"):
        _objective(8, 0.5, 0.5)(
            _RecordingModel(), _ids(4, 64), generator=torch.Generator().manual_seed(0)
        )


def test_resampling_is_off_by_default() -> None:
    assert BlockDiffusionObjective(4).resample is False
    model, ids = _RecordingModel(), _ids(4, 64)
    objective = BlockDiffusionObjective(4, ClippedUniformTimeSampler(LOW, HIGH))
    for seed in range(5):
        objective(model, ids, generator=torch.Generator().manual_seed(seed))
    fractions = torch.cat(
        [(xt == MASK).double().view(4, -1, 4).mean(-1).flatten() for xt in model.inputs]
    )
    # Without resampling some blocks fall outside the range.
    assert bool(((fractions < LOW) | (fractions > HIGH)).any())


def test_resampling_needs_a_clipped_range() -> None:
    with pytest.raises(ValueError, match="ClippedUniformTimeSampler"):
        BlockDiffusionObjective(4, UniformTimeSampler(), resample=True)


@pytest.mark.parametrize("seed", range(3))
def test_feasibility_is_decided_by_the_eligible_positions_of_the_batch(
    seed: int,
) -> None:
    # No fraction k / 4 lies in [0.3, 0.35], but 1 / 3 does: blocks with three
    # eligible positions (one context position each) are accepted.
    objective = _objective(4, 0.3, 0.35)
    model, ids = _RecordingModel(), _ids(2, 8)
    target = torch.ones(2, 8, dtype=torch.bool)
    target[:, ::4] = False
    objective(
        model, ids, target_mask=target, generator=torch.Generator().manual_seed(seed)
    )
    assert _check_accepted(model.inputs[0], ids, target, 4, 0.3, 0.35) == 4
    # Full blocks of four could never be accepted: refused before any draw.
    g = torch.Generator().manual_seed(seed)
    state = g.get_state()
    with pytest.raises(ValueError, match="4 eligible"):
        objective(_RecordingModel(), ids, generator=g)
    assert torch.equal(g.get_state(), state)
