"""The confidence threshold of ``llada_step``, from hand-computed examples.

With a threshold, each row ranks its eligible positions by confidence with
one ``topk`` of ``k = counts[b]``, always reveals the first of that order, and
drops each later one whose confidence is below the threshold
(``confidence < threshold``; equal is kept). The published Nemotron-Labs-
Diffusion routine reveals this way with ``k`` the number of masked positions
of the row.

Every example uses float64 logits ``log p`` over a vocabulary of 8, so that a
position's candidate is the token given probability ``p`` and its
confidence is ``p`` up to rounding; the thresholds are chosen away from those
values, except where a test compares with the exact confidence.
"""

import math

import pytest
import torch

from dlmkit.functional.remasking import llada_step

VOCAB = 8
MASK = 7


def _position(token: int, probability: float) -> torch.Tensor:
    """Log-probabilities with ``probability`` on ``token`` and the rest spread
    evenly over the other tokens."""
    probabilities = torch.full((VOCAB,), (1 - probability) / (VOCAB - 1))
    probabilities[token] = probability
    return probabilities.to(torch.float64).log()


def _logits(rows: list[list[tuple[int, float]]]) -> torch.Tensor:
    return torch.stack([torch.stack([_position(t, p) for t, p in row]) for row in rows])


def _step(
    logits: torch.Tensor,
    x: torch.Tensor,
    counts: list[int],
    threshold: float | None,
    **options,
) -> torch.Tensor:
    beyond = options.pop("beyond", torch.zeros_like(x, dtype=torch.bool))
    return llada_step(
        logits, x, torch.tensor(counts), beyond, MASK, threshold=threshold, **options
    )


def test_the_most_confident_position_is_revealed_even_below_the_threshold() -> None:
    # Confidences 0.4 and 0.3, both below 0.9: only the first (0.4) opens.
    logits = _logits([[(1, 0.3), (2, 0.4)]])
    x = torch.tensor([[MASK, MASK]])
    out = _step(logits, x, [2], 0.9)
    assert out.tolist() == [[MASK, 2]]


def test_only_positions_below_the_threshold_are_dropped() -> None:
    # Confidences 0.95, 0.5, 0.8, 0.6 against 0.7: 0.95 and 0.8 open, the
    # others stay masked; position 4 is not masked and keeps its token.
    logits = _logits([[(1, 0.95), (2, 0.5), (3, 0.8), (4, 0.6), (5, 0.99)]])
    x = torch.tensor([[MASK, MASK, MASK, MASK, 6]])
    out = _step(logits, x, [4], 0.7)
    assert out.tolist() == [[1, MASK, 3, MASK, 6]]


def test_a_confidence_equal_to_the_threshold_is_kept() -> None:
    logits = _logits([[(1, 0.95), (2, 0.6), (3, 0.3)]])
    x = torch.tensor([[MASK, MASK, MASK]])
    # The exact confidence of position 1, computed as the step computes it.
    equal = logits[0, 1].softmax(-1)[2].item()
    assert _step(logits, x, [3], equal).tolist() == [[1, 2, MASK]]
    # Just above it, position 1 is dropped.
    above = math.nextafter(equal, math.inf)
    assert _step(logits, x, [3], above).tolist() == [[1, MASK, MASK]]


def test_the_count_bounds_the_ranking() -> None:
    # k = 1: only the first opens, though 0.8 is above the threshold too.
    logits = _logits([[(1, 0.95), (2, 0.8), (3, 0.3)]])
    x = torch.tensor([[MASK, MASK, MASK]])
    assert _step(logits, x, [1], 0.5).tolist() == [[1, MASK, MASK]]
    assert _step(logits, x, [3], 0.5).tolist() == [[1, 2, MASK]]


def test_rows_with_nothing_to_reveal_are_left_as_they_are() -> None:
    logits = _logits(
        [
            [(1, 0.9), (2, 0.9), (3, 0.9)],
            [(1, 0.9), (2, 0.9), (3, 0.9)],
            [(1, 0.9), (2, 0.9), (3, 0.9)],
            [(1, 0.9), (2, 0.9), (3, 0.9)],
        ]
    )
    x = torch.tensor(
        [
            [4, 5, 6],  # no masked position
            [MASK, MASK, 6],  # masked, but all of them beyond the block
            [MASK, MASK, MASK],  # masked, but a count of 0
            [MASK, 5, 6],  # one to reveal, a count above it (not above the length)
        ]
    )
    beyond = torch.zeros_like(x, dtype=torch.bool)
    beyond[1, :2] = True
    out = _step(logits, x, [3, 3, 0, 3], 0.95, beyond=beyond)
    assert out.tolist() == [[4, 5, 6], [MASK, MASK, 6], [MASK, MASK, MASK], [1, 5, 6]]


def test_a_mask_candidate_takes_the_first_place_and_leaves_its_position_masked() -> (
    None
):
    # Position 0's candidate is the mask token (confidence 0.8, the highest):
    # it is the one always revealed and stays masked. Position 1 (0.6) is
    # below 0.7 and dropped, so nothing changes.
    logits = _logits([[(MASK, 0.8), (2, 0.6)]])
    x = torch.tensor([[MASK, MASK]])
    assert _step(logits, x, [2], 0.7).tolist() == [[MASK, MASK]]
    # Below 0.6, position 1 opens beside it.
    assert _step(logits, x, [2], 0.5).tolist() == [[MASK, 2]]


def test_ties_follow_the_order_of_one_topk_over_the_count() -> None:
    # Seven masked positions with the same confidence, all below the
    # threshold: the one revealed is the first of the row's topk with k = 7
    # (the number of positions that may be revealed). A topk with another k
    # may order the ties differently.
    logits = _logits([[(1, 0.3)] * 7])
    x = torch.full((1, 7), MASK)
    out = _step(logits, x, [7], 0.9)
    revealed = (out[0] != MASK).nonzero().flatten().tolist()
    confidence = logits[0].softmax(-1)[:, 1]
    first = int(confidence.topk(7).indices[0])
    assert revealed == [first]


@pytest.mark.parametrize("threshold", [None, 0.5])
def test_each_row_is_ranked_with_one_topk_of_its_count(
    monkeypatch: pytest.MonkeyPatch, threshold: float | None
) -> None:
    # The k of every topk the step takes, whatever the backend does with
    # ties: one call per row with a positive count, with k the row's count.
    calls: list[int] = []
    topk = torch.Tensor.topk

    def recording(self: torch.Tensor, k: int, *args, **kwargs):
        calls.append(k)
        return topk(self, k, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "topk", recording)
    logits = _logits([[(1, 0.9), (2, 0.8), (3, 0.3), (4, 0.6)]] * 3)
    x = torch.full((3, 4), MASK)
    _step(logits, x, [4, 0, 2], threshold)
    assert calls == [4, 2]


@pytest.mark.parametrize("threshold", [math.nan, math.inf, -math.inf])
def test_a_threshold_that_is_not_finite_is_refused_before_any_draw(
    threshold: float,
) -> None:
    logits = _logits([[(1, 0.9), (2, 0.8)]])
    x = torch.tensor([[MASK, MASK]])
    generator = torch.Generator().manual_seed(0)
    state = generator.get_state()
    with pytest.raises(ValueError, match="threshold"):
        _step(logits, x, [2], threshold, temperature=1.0, generator=generator)
    assert torch.equal(generator.get_state(), state)


def test_random_remasking_with_a_threshold_is_refused_before_any_draw() -> None:
    logits = _logits([[(1, 0.9), (2, 0.8)]])
    x = torch.tensor([[MASK, MASK]])
    generator = torch.Generator().manual_seed(0)
    state = generator.get_state()
    with pytest.raises(ValueError, match="random"):
        _step(
            logits,
            x,
            [2],
            0.5,
            remasking="random",
            temperature=1.0,
            generator=generator,
        )
    assert torch.equal(generator.get_state(), state)


def test_a_nan_confidence_is_never_dropped() -> None:
    # Positions 0 and 1 have a NaN logit: the candidate is that token (argmax
    # takes NaN as the largest) and the confidence is NaN, which is not below
    # the threshold, so both open wherever topk ranks them (at most one of
    # them can be the first, which always opens). Position 2 (0.95) is above
    # the threshold and opens; position 3 (0.3) is below and does not.
    logits = _logits([[(1, 0.5), (1, 0.5), (2, 0.95), (3, 0.3)]])
    logits[0, 0, 4] = math.nan
    logits[0, 1, 5] = math.nan
    x = torch.full((1, 4), MASK)
    assert _step(logits, x, [4], 0.9).tolist() == [[4, 5, 2, MASK]]


def test_bfloat16_confidences_are_compared_in_bfloat16() -> None:
    # softmax([2.171875, 0, ...]) is 0.8984375 in bfloat16, which is 0.9
    # rounded to bfloat16: compared in bfloat16 it is not below 0.9 and
    # opens; compared in a wider type it would be dropped.
    # Token 2 is the mask; its logit is low enough to leave the others'
    # probabilities as they are.
    logits = torch.tensor(
        [[[3.0, 0.0, -100.0], [0.0, 2.171875, -100.0]]], dtype=torch.bfloat16
    )
    confidence = logits[0].softmax(-1).amax(-1)
    # Position 0 is first (0.953...), position 1 is second.
    assert confidence[0].item() > 0.95
    assert confidence[1].item() == 0.8984375 < 0.9
    beyond = torch.zeros(1, 2, dtype=torch.bool)
    out = llada_step(
        logits, torch.tensor([[2, 2]]), torch.tensor([2]), beyond, 2, threshold=0.9
    )
    assert out.tolist() == [[0, 1]]


def test_with_a_temperature_the_threshold_draws_nothing_more() -> None:
    # The candidates come from the same Gumbel draws as without a threshold,
    # and the threshold draws nothing itself.
    generator = torch.Generator().manual_seed(4)
    logits = torch.randn(3, 6, VOCAB, generator=generator, dtype=torch.float64)
    x = torch.full((3, 6), MASK)
    beyond = torch.zeros_like(x, dtype=torch.bool)
    counts = torch.tensor([6, 6, 6])
    runs = []
    for threshold in (None, 0.0, 0.3):
        g = torch.Generator().manual_seed(9)
        out = llada_step(
            logits,
            x,
            counts,
            beyond,
            MASK,
            temperature=0.8,
            threshold=threshold,
            generator=g,
        )
        runs.append((out, g.get_state()))
    (everything, state), (zero, zero_state), (some, some_state) = runs
    # Threshold 0 keeps every position, as revealing them all by count does.
    assert torch.equal(zero, everything)
    assert torch.equal(zero_state, state) and torch.equal(some_state, state)
    # A higher threshold reveals a subset of the same candidates.
    revealed = some != MASK
    assert torch.equal(some[revealed], everything[revealed])
    assert bool(revealed.any(-1).all())
