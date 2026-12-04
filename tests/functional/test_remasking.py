"""The step functions of the published generation routines (LLaDA, Dream)."""

import itertools
import math

import pytest
import torch

from dlmkit.functional.remasking import (
    dream_confidence_step,
    dream_origin_step,
    dream_tokens,
    dream_transfer_count,
    guided_logits,
    gumbel_scores,
    llada_step,
    top_k_filter,
    top_p_filter,
    transfer_counts,
)

MASK = 7


@pytest.mark.parametrize(("masked", "steps"), [(10, 4), (3, 5), (8, 8), (0, 2)])
def test_transfer_counts_split_evenly_earlier_steps_first(
    masked: int, steps: int
) -> None:
    counts = transfer_counts(torch.tensor([masked, masked + 1]), steps)
    assert counts.shape == (2, steps)
    assert counts.sum(-1).tolist() == [masked, masked + 1]
    for row in counts.tolist():
        # Non-increasing, by at most one.
        assert all(a >= b for a, b in itertools.pairwise(row))
        assert max(row) - min(row) <= 1


def test_gumbel_scores_at_zero_temperature_are_the_logits() -> None:
    logits = torch.randn(2, 3, 5)
    assert gumbel_scores(logits, 0.0) is logits


@pytest.mark.parametrize("temperature", [0.5, 1.0, 2.0])
def test_the_gumbel_argmax_draws_from_the_tempered_softmax(temperature: float) -> None:
    n = 40_000
    logits = torch.tensor([1.0, 0.0, -1.0, 0.5]).expand(n, 4)
    generator = torch.Generator().manual_seed(0)
    drawn = gumbel_scores(logits, temperature, generator=generator).argmax(-1)
    frequencies = torch.bincount(drawn, minlength=4).double() / n
    expected = torch.softmax(logits[0].double() / temperature, -1)
    # Five standard errors of a frequency.
    tolerance = 5 * torch.sqrt(expected * (1 - expected) / n)
    assert bool(((frequencies - expected).abs() < tolerance).all())


def test_gumbel_scores_are_float64_and_use_the_generator() -> None:
    logits = torch.randn(2, 3, 5, dtype=torch.bfloat16)
    first = gumbel_scores(logits, 0.7, generator=torch.Generator().manual_seed(1))
    second = gumbel_scores(logits, 0.7, generator=torch.Generator().manual_seed(1))
    assert first.dtype == torch.float64 and torch.equal(first, second)


def _llada_inputs() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    logits = torch.randn(2, 6, 8, generator=generator)
    x = torch.tensor(
        [[1, 2, MASK, MASK, MASK, MASK], [3, MASK, MASK, MASK, MASK, MASK]]
    )
    return logits, x


def test_llada_step_reveals_the_most_confident_masked_positions() -> None:
    logits, x = _llada_inputs()
    logits[..., MASK] = -10.0  # no candidate is the mask
    beyond = torch.zeros_like(x, dtype=torch.bool)
    beyond[:, 5] = True
    out = llada_step(logits, x, torch.tensor([2, 1]), beyond, MASK)
    revealed = (out != x) & (x == MASK)
    assert revealed.sum(-1).tolist() == [2, 1]
    assert not bool(revealed[:, 5].any())  # beyond the block
    assert torch.equal(out[x != MASK], x[x != MASK])
    candidates = logits.argmax(-1)
    assert torch.equal(out[revealed], candidates[revealed])
    probability = torch.softmax(logits, -1).gather(-1, candidates[..., None])[..., 0]
    for row in range(2):
        left = (x[row] == MASK) & ~beyond[row] & ~revealed[row]
        assert probability[row][revealed[row]].min() >= probability[row][left].max()


def test_a_chosen_mask_token_leaves_the_position_masked() -> None:
    logits, x = _llada_inputs()
    logits[..., MASK] = 10.0  # every candidate is the mask
    beyond = torch.zeros_like(x, dtype=torch.bool)
    out = llada_step(logits, x, torch.tensor([2, 2]), beyond, MASK)
    assert torch.equal(out, x)


def test_random_remasking_draws_its_confidences_from_the_generator() -> None:
    logits, x = _llada_inputs()
    beyond = torch.zeros_like(x, dtype=torch.bool)
    outs = [
        llada_step(
            logits,
            x,
            torch.tensor([1, 1]),
            beyond,
            MASK,
            remasking="random",
            generator=torch.Generator().manual_seed(seed),
        )
        for seed in (0, 0, 1, 2, 3)
    ]
    assert torch.equal(outs[0], outs[1])
    assert any(not torch.equal(outs[0], other) for other in outs[2:])


def test_guided_logits() -> None:
    c, u = torch.tensor([2.0]), torch.tensor([1.0])
    assert guided_logits(c, u, 0.0).item() == 2.0
    assert guided_logits(c, u, 1.0).item() == 3.0


def test_the_filters_keep_the_largest_logits() -> None:
    logits = torch.tensor([[3.0, 1.0, 2.0, 0.0]])
    low = torch.finfo(torch.float32).min
    assert top_k_filter(logits, 2).tolist() == [[3.0, low, 2.0, low]]
    assert top_k_filter(logits, 9).tolist() == logits.tolist()
    # Softmax of [3, 2, 1, 0]: 0.644, 0.237, 0.087, 0.032.
    assert top_p_filter(logits, 0.5).tolist() == [[3.0, low, low, low]]
    assert top_p_filter(logits, 0.85).tolist() == [[3.0, low, 2.0, low]]


def test_dream_tokens_without_temperature_take_the_most_probable() -> None:
    logits = torch.tensor([[0.0, 2.0, 1.0], [3.0, 0.0, 2.9]])
    probs = torch.softmax(logits, -1)
    value, tokens = dream_tokens(logits, temperature=0.0, top_p=None, top_k=None)
    assert tokens.tolist() == [1, 0]
    assert torch.equal(value, probs.max(-1).values)
    margin, _ = dream_tokens(
        logits, temperature=0.0, top_p=None, top_k=None, confidence="topk_margin"
    )
    ordered = probs.sort(-1, descending=True).values
    assert torch.equal(margin, ordered[:, 0] - ordered[:, 1])
    entropy, _ = dream_tokens(
        logits, temperature=0.0, top_p=None, top_k=None, confidence="entropy"
    )
    assert torch.allclose(entropy, (probs * torch.log(probs + 1e-10)).sum(-1))


def test_dream_tokens_draw_from_the_filtered_distribution() -> None:
    n = 20_000
    logits = torch.tensor([1.0, 0.5, 0.0, -5.0]).expand(n, 4)
    generator = torch.Generator().manual_seed(0)
    _, tokens = dream_tokens(
        logits, temperature=1.0, top_p=None, top_k=3, generator=generator
    )
    frequencies = torch.bincount(tokens, minlength=4).double() / n
    expected = torch.softmax(logits[0, :3].double(), -1)
    tolerance = 5 * torch.sqrt(expected * (1 - expected) / n)
    assert frequencies[3] == 0
    assert bool(((frequencies[:3] - expected).abs() < tolerance).all())


def test_dream_tokens_fall_back_to_the_mode_when_the_draw_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The routine takes the most probable tokens when Categorical refuses
    # the probabilities (its validation), as it can in low precision.
    def refuse(*args: object, **kwargs: object) -> None:
        raise ValueError("not a simplex")

    monkeypatch.setattr(torch.distributions, "Categorical", refuse)
    logits = torch.tensor([[0.0, 1.0, 0.5], [2.0, 0.0, 1.0]])
    probs = torch.softmax(logits, -1)
    value, tokens = dream_tokens(
        logits,
        temperature=1.0,
        top_p=None,
        top_k=None,
        generator=torch.Generator().manual_seed(0),
    )
    assert tokens.tolist() == [1, 0]
    assert torch.equal(value, probs.max(-1).values)


def test_dream_origin_unmasks_with_the_transfer_probability() -> None:
    n = 4_000
    x = torch.full((1, n), MASK)
    logits = torch.zeros(1, n, 8)
    logits[..., 3] = 50.0
    out = dream_origin_step(
        logits,
        x,
        torch.tensor(0.25),
        MASK,
        temperature=0.0,
        top_p=None,
        top_k=None,
        generator=torch.Generator().manual_seed(0),
    )
    fraction = (out == 3).double().mean().item()
    assert abs(fraction - 0.25) < 5 * math.sqrt(0.25 * 0.75 / n)
    assert bool(((out == 3) | (out == MASK)).all())


def test_dream_confidence_step_reveals_the_count_in_every_row() -> None:
    generator = torch.Generator().manual_seed(0)
    logits = torch.randn(2, 6, 8, generator=generator)
    logits[..., MASK] = -10.0
    x = torch.tensor(
        [[1, MASK, MASK, MASK, MASK, MASK], [2, MASK, MASK, MASK, MASK, MASK]]
    )
    for temperature in (None, 0.5):
        out = dream_confidence_step(
            logits,
            x,
            2,
            MASK,
            confidence="maskgit_plus",
            temperature=0.0,
            top_p=None,
            top_k=None,
            algorithm_temperature=temperature,
            generator=torch.Generator().manual_seed(1),
        )
        assert ((out != x).sum(-1) == 2).all()
        assert torch.equal(out[:, 0], x[:, 0])
    assert torch.equal(
        dream_confidence_step(
            logits,
            x,
            0,
            MASK,
            confidence="entropy",
            temperature=0.0,
            top_p=None,
            top_k=None,
        ),
        x,
    )


def test_dream_transfer_count() -> None:
    is_masked = torch.tensor([[True, True, True, False], [True, True, True, True]])
    t, s = torch.tensor(1.0), torch.tensor(0.5)
    # m = 3.5; int(3.5 * 0.5) = 1; all of int(3.5) = 3 in the last step.
    assert dream_transfer_count(is_masked, t, s, last=False) == 1
    assert dream_transfer_count(is_masked, t, s, last=True) == 3
