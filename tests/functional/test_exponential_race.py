"""Tests for ``sample_exponential_race``, the categorical draw in a chosen dtype.

The draw of a row of log-weights ``l_k``: a uniform ``u_k`` in ``[0, 1)`` per
entry, ``e_k = -log1p(-u_k)``, and the index of the largest key ``l_k - ln
e_k``; ``e_k = 0`` gives the key ``+inf``, an entry with ``l_k = -inf`` has
the key ``-inf`` whatever ``e_k``, and equal keys go to the lowest index.

The frequency tests compare each entry's frequency with its probability
within ``Z`` binomial standard errors ``sqrt(p (1 - p) / n)``, ``n`` the
number of draws and ``Z`` the two-sided normal quantile at a family-wise
level of ``1e-4`` with a Bonferroni correction over the entries tested.
"""

import math
from unittest import mock

import pytest
import torch

from dlmkit.functional import _categorical, sample_exponential_race
from dlmkit.functional._categorical import race_choice

F32 = torch.float32
F64 = torch.float64
FAMILY_WISE = 1e-4
INF = math.inf


def _z(tests: int) -> float:
    quantile = torch.tensor(1 - FAMILY_WISE / (2 * tests), dtype=F64)
    return float(torch.special.ndtri(quantile))


@pytest.mark.parametrize("dtype", [F32, F64])
def test_a_hand_computed_choice(dtype: torch.dtype) -> None:
    # l = log(0.5, 0.3, 0.2), u = (0.5, 0.1, 0.9):
    # e = (ln 2, -ln 0.9, ln 10) = (0.69315, 0.10536, 2.30259)
    # keys = l - ln e = (-0.32663, 1.04639, -2.44347): index 1.
    log_w = torch.tensor([0.5, 0.3, 0.2], dtype=dtype).log()
    u = torch.tensor([0.5, 0.1, 0.9], dtype=dtype)
    assert race_choice(log_w, u).item() == 1
    # u = (0.05, 0.6, 0.5): e = (0.05129, 0.91629, 0.69315),
    # keys = (2.27705, -1.11655, -1.24292): index 0.
    u = torch.tensor([0.05, 0.6, 0.5], dtype=dtype)
    assert race_choice(log_w, u).item() == 0


@pytest.mark.parametrize("dtype", [F32, F64])
def test_unnormalized_weights_give_the_same_choice(dtype: torch.dtype) -> None:
    log_w = torch.tensor([0.5, 0.3, 0.2], dtype=dtype).log()
    u = torch.tensor([[0.5, 0.1, 0.9], [0.05, 0.6, 0.5]], dtype=dtype)
    shifted = race_choice((log_w + 7.0).expand(2, 3), u)
    assert shifted.tolist() == race_choice(log_w.expand(2, 3), u).tolist()


def test_u_zero_gives_an_infinite_key() -> None:
    # e = 0 gives +inf, which beats any finite key, however small its weight.
    log_w = torch.tensor([0.0, -50.0, 0.0], dtype=F64)
    u = torch.tensor([0.999, 0.0, 0.999], dtype=F64)
    assert race_choice(log_w, u).item() == 1


def test_a_zero_weight_is_never_chosen_even_with_u_zero() -> None:
    log_w = torch.tensor([-INF, 0.0, -INF], dtype=F64)
    u = torch.tensor([0.0, 0.9999, 0.0], dtype=F64)
    assert race_choice(log_w, u).item() == 1


def test_ties_go_to_the_lowest_index() -> None:
    log_w = torch.zeros(4, dtype=F64)
    u = torch.full((4,), 0.5, dtype=F64)
    assert race_choice(log_w, u).item() == 0
    # Two infinite keys (u = 0 twice): the lower index.
    u = torch.tensor([0.5, 0.0, 0.3, 0.0], dtype=F64)
    assert race_choice(log_w, u).item() == 1
    # Equal finite keys after the first entry.
    log_w = torch.tensor([-1.0, 0.0, 0.0], dtype=F64)
    u = torch.tensor([0.5, 0.5, 0.5], dtype=F64)
    assert race_choice(log_w, u).item() == 1


@pytest.mark.parametrize(
    "row",
    [
        [0.0, math.nan, 0.0],
        [0.0, INF, 0.0],
        [-INF, -INF, -INF],
    ],
)
@pytest.mark.parametrize("dtype", [F32, F64])
def test_invalid_rows_raise(row: list[float], dtype: torch.dtype) -> None:
    log_w = torch.tensor([[0.0, -1.0, -2.0], row], dtype=dtype)
    with pytest.raises(ValueError, match="row 1"):
        sample_exponential_race(log_w, generator=torch.Generator().manual_seed(0))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.int64])
def test_other_dtypes_raise(dtype: torch.dtype) -> None:
    with pytest.raises(ValueError, match="float32 or float64"):
        sample_exponential_race(torch.zeros(2, 3, dtype=dtype))


def test_an_empty_last_dimension_raises() -> None:
    with pytest.raises(ValueError, match="at least one entry"):
        sample_exponential_race(torch.zeros(2, 0))


@pytest.mark.parametrize("dtype", [F32, F64])
def test_the_uniforms_come_from_the_generator_in_the_dtype(dtype: torch.dtype) -> None:
    log_w = torch.randn(4, 5, 6, generator=torch.Generator().manual_seed(1)).to(dtype)
    with mock.patch.object(_categorical.torch, "rand", wraps=torch.rand) as spy:
        generator = torch.Generator().manual_seed(2)
        out = sample_exponential_race(log_w, generator=generator)
    assert spy.call_count == 1
    assert spy.call_args.kwargs["dtype"] == dtype
    assert spy.call_args.kwargs["generator"] is generator
    expected = race_choice(
        log_w,
        torch.rand(4, 5, 6, generator=torch.Generator().manual_seed(2), dtype=dtype),
    )
    assert out.dtype == torch.long
    assert out.shape == (4, 5)
    assert torch.equal(out, expected)


@pytest.mark.parametrize("dtype", [F32, F64])
def test_the_same_generator_state_gives_the_same_draws(dtype: torch.dtype) -> None:
    log_w = torch.randn(8, 16, generator=torch.Generator().manual_seed(3)).to(dtype)
    draws = [
        sample_exponential_race(log_w, generator=torch.Generator().manual_seed(4))
        for _ in range(2)
    ]
    assert torch.equal(draws[0], draws[1])
    other = sample_exponential_race(log_w, generator=torch.Generator().manual_seed(5))
    assert not torch.equal(draws[0], other)


@pytest.mark.parametrize("dtype", [F32, F64])
def test_frequencies_match_the_probabilities(dtype: torch.dtype) -> None:
    probs = torch.tensor([0.5, 0.25, 0.15, 0.07, 0.03, 0.0], dtype=F64)
    n = 200_000
    log_w = (probs.log() + 3.0).to(dtype).expand(n, -1)  # unnormalized
    draws = sample_exponential_race(log_w, generator=torch.Generator().manual_seed(6))
    counts = torch.bincount(draws, minlength=probs.numel()).double()
    assert counts[-1] == 0  # the zero-probability entry is never chosen
    positive = probs > 0
    error = (probs * (1 - probs) / n).sqrt()[positive]
    deviation = (counts / n - probs)[positive].abs()
    assert bool((deviation <= _z(int(positive.sum())) * error).all())
