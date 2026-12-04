"""Tests for the masked-diffusion steps behind the samplers' options.

``ancestral_step`` with a ``dtype`` draws the revealed tokens with
``sample_exponential_race`` in that dtype and the reveals with uniforms in
that dtype; ``argmax_unmask`` fills every masked position with the mode of its
prediction. Frequencies are compared within ``Z`` binomial standard errors,
``Z`` the two-sided normal quantile at a family-wise level of ``1e-4`` with a
Bonferroni correction over the quantities tested.
"""

import math
from unittest import mock

import pytest
import torch

from dlmkit.functional import _categorical
from dlmkit.functional._categorical import race_choice
from dlmkit.functional.masked import (
    ancestral_step,
    argmax_unmask,
    subs_log_probs,
)

VOCAB_SIZE = 6
MASK_ID = VOCAB_SIZE - 1
F32 = torch.float32
F64 = torch.float64
INF = math.inf
FAMILY_WISE = 1e-4


def _z(tests: int) -> float:
    quantile = torch.tensor(1 - FAMILY_WISE / (2 * tests), dtype=F64)
    return float(torch.special.ndtri(quantile))


# argmax_unmask


def test_argmax_unmask_fills_masks_with_the_mode() -> None:
    xt = torch.tensor([[MASK_ID, 2, MASK_ID]])
    log_probs = torch.log(
        torch.tensor(
            [
                [
                    [0.1, 0.6, 0.1, 0.1, 0.1, 0.0],
                    [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
                    [0.3, 0.1, 0.1, 0.1, 0.4, 0.0],
                ]
            ]
        )
    )
    assert argmax_unmask(log_probs, xt, MASK_ID).tolist() == [[1, 2, 4]]


def test_argmax_unmask_keeps_unmasked_positions_whatever_their_prediction() -> None:
    xt = torch.tensor([[3, MASK_ID]])
    log_probs = torch.zeros(1, 2, VOCAB_SIZE)
    log_probs[0, 0, 0] = 5.0  # the mode differs from the token held
    log_probs[0, 1, 2] = 1.0
    assert argmax_unmask(log_probs, xt, MASK_ID).tolist() == [[3, 2]]


def test_argmax_unmask_never_gives_the_mask_token() -> None:
    # Even where the prediction puts its largest weight on the mask token.
    xt = torch.tensor([[MASK_ID]])
    log_probs = torch.tensor([[[-3.0, -1.0, -2.0, -4.0, -5.0, 0.0]]])
    assert argmax_unmask(log_probs, xt, MASK_ID).tolist() == [[1]]


def test_argmax_unmask_ties_go_to_the_lowest_index() -> None:
    xt = torch.tensor([[MASK_ID, MASK_ID]])
    log_probs = torch.tensor(
        [[[0.0, 1.0, 1.0, 0.0, 0.0, 9.0], [-INF, -INF, -2.0, -2.0, -INF, 0.0]]]
    )
    assert argmax_unmask(log_probs, xt, MASK_ID).tolist() == [[1, 2]]


def test_argmax_unmask_without_masks_is_the_identity() -> None:
    xt = torch.tensor([[0, 1, 2], [3, 4, 0]])
    log_probs = torch.randn(2, 3, VOCAB_SIZE)
    assert torch.equal(argmax_unmask(log_probs, xt, MASK_ID), xt)


@pytest.mark.parametrize(
    "row",
    [
        [0.0, math.nan, 0.0, 0.0, 0.0, -INF],
        [0.0, INF, 0.0, 0.0, 0.0, -INF],
        [-INF, -INF, -INF, -INF, -INF, 0.0],  # no weight off the mask token
    ],
)
def test_argmax_unmask_rejects_invalid_rows_at_masked_positions(
    row: list[float],
) -> None:
    xt = torch.tensor([[0, MASK_ID]])
    log_probs = torch.zeros(1, 2, VOCAB_SIZE)
    log_probs[0, 1] = torch.tensor(row)
    with pytest.raises(ValueError, match="position"):
        argmax_unmask(log_probs, xt, MASK_ID)
    # The same row at an unmasked position is not read.
    xt = torch.tensor([[MASK_ID, 0]])
    log_probs = torch.zeros(1, 2, VOCAB_SIZE)
    log_probs[0, 1] = torch.tensor(row)
    assert argmax_unmask(log_probs, xt, MASK_ID).tolist() == [[0, 0]]


# ancestral_step with a dtype


def _masked_rows(batch: int, seq_len: int) -> torch.Tensor:
    return torch.full((batch, seq_len), MASK_ID)


@pytest.mark.parametrize("dtype", [F32, F64])
def test_ancestral_step_draws_in_the_dtype(dtype: torch.dtype) -> None:
    # The tokens are the race over the masked rows (in the dtype), then the
    # reveals compare uniforms in the dtype with the unmask probability.
    xt = torch.tensor([[MASK_ID, 3, MASK_ID, MASK_ID]])
    logits = torch.randn(1, 4, VOCAB_SIZE, generator=torch.Generator().manual_seed(0))
    log_probs = subs_log_probs(logits, xt, MASK_ID)
    unmask_prob = torch.tensor([0.5])
    with mock.patch.object(_categorical.torch, "rand", wraps=torch.rand) as spy:
        out = ancestral_step(
            log_probs,
            xt,
            unmask_prob,
            MASK_ID,
            generator=torch.Generator().manual_seed(1),
            dtype=dtype,
        )
    assert spy.call_args.kwargs["dtype"] == dtype
    replay = torch.Generator().manual_seed(1)
    masked = xt == MASK_ID
    rows = log_probs[masked].to(dtype)
    tokens = race_choice(rows, torch.rand(rows.shape, generator=replay, dtype=dtype))
    u = torch.rand(xt.shape, generator=replay, dtype=dtype)
    expected = xt.clone()
    reveal = masked & (u < unmask_prob.to(dtype)[:, None])
    drawn = xt.clone()
    drawn[masked] = tokens
    expected[reveal] = drawn[reveal]
    assert torch.equal(out, expected)


@pytest.mark.parametrize("dtype", [F32, F64])
def test_ancestral_step_in_a_dtype_keeps_the_limits(dtype: torch.dtype) -> None:
    xt = torch.tensor([[MASK_ID, 3, MASK_ID, 0]] * 3)
    logits = torch.randn(3, 4, VOCAB_SIZE, generator=torch.Generator().manual_seed(2))
    log_probs = subs_log_probs(logits, xt, MASK_ID)
    generator = torch.Generator().manual_seed(3)
    unchanged = ancestral_step(
        log_probs, xt, torch.zeros(3), MASK_ID, generator=generator, dtype=dtype
    )
    filled = ancestral_step(
        log_probs, xt, torch.ones(3), MASK_ID, generator=generator, dtype=dtype
    )
    assert torch.equal(unchanged, xt)
    assert not bool((filled == MASK_ID).any())
    assert torch.equal(filled[:, [1, 3]], xt[:, [1, 3]])


@pytest.mark.parametrize("dtype", [F32, F64])
def test_ancestral_step_in_a_dtype_reveal_rate_and_tokens(dtype: torch.dtype) -> None:
    n = 40_000
    probs = torch.tensor([0.1, 0.2, 0.3, 0.4, 0.0, 0.0], dtype=F64)
    xt = _masked_rows(2, n)
    log_probs = subs_log_probs(probs.log().float().expand(2, n, -1), xt, MASK_ID)
    unmask_prob = torch.tensor([0.25, 0.75])
    xs = ancestral_step(
        log_probs,
        xt,
        unmask_prob,
        MASK_ID,
        generator=torch.Generator().manual_seed(4),
        dtype=dtype,
    )
    revealed = xs != MASK_ID
    z = _z(2 + 4)
    rate = revealed.double().mean(-1)
    p = unmask_prob.double()
    assert bool(((rate - p).abs() <= z * (p * (1 - p) / n).sqrt()).all())
    tokens = xs[revealed]
    m = tokens.numel()
    counts = torch.bincount(tokens, minlength=VOCAB_SIZE).double()
    assert counts[4:].sum() == 0  # zero-probability ids and the mask
    frequency = counts[:4] / m
    q = probs[:4]
    assert bool(((frequency - q).abs() <= z * (q * (1 - q) / m).sqrt()).all())


def test_ancestral_step_in_a_dtype_rejects_invalid_rows_at_masked_positions() -> None:
    xt = torch.tensor([[MASK_ID, 0]])
    log_probs = torch.zeros(1, 2, VOCAB_SIZE)
    log_probs[0, 0, 2] = math.nan
    with pytest.raises(ValueError, match="row"):
        ancestral_step(log_probs, xt, torch.tensor([0.5]), MASK_ID, dtype=F64)
    # A NaN at an unmasked position is not read.
    xt = torch.tensor([[0, MASK_ID]])
    ancestral_step(log_probs, xt, torch.tensor([0.5]), MASK_ID, dtype=F64)


def test_ancestral_step_rejects_other_dtypes() -> None:
    xt = torch.tensor([[MASK_ID]])
    with pytest.raises(ValueError, match="dtype"):
        ancestral_step(
            torch.zeros(1, 1, VOCAB_SIZE),
            xt,
            torch.tensor([0.5]),
            MASK_ID,
            dtype=torch.float16,
        )
