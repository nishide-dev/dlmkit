"""Tests for the context-adaptive token weight (CART) of Dream 7B.

Ye et al. (2025), arXiv:2508.15487, section 4.2, equation 5:

    w(t, x_t, n) = 1/2 sum_i 1[x_t^i != MASK] Geo(p, |n - i| - 1),

with ``Geo(p, k) = p (1 - p)^k`` for ``k >= 0``.
"""

import math

import pytest
import torch

from dlmkit.functional.masked import cart_weight, masked_nll


def test_the_weight_matches_a_hand_computation() -> None:
    # p = 0.5, positions 0 and 2 clean; per position, 1/2 sum over the clean
    # i of p (1 - p)^(|n - i| - 1):
    clean = torch.tensor([[True, False, True, False, False]])
    p = 0.5
    expected = torch.tensor(
        [
            [
                0.5 * (p * (1 - p) ** 1),  # n = 0: i = 2 (distance 2)
                0.5 * (p + p),  # n = 1: i = 0, 2 (distance 1 each)
                0.5 * (p * (1 - p) ** 1),  # n = 2: i = 0 (distance 2)
                0.5 * (p * (1 - p) ** 2 + p),  # n = 3: i = 0 (3), i = 2 (1)
                0.5 * (p * (1 - p) ** 3 + p * (1 - p)),  # n = 4: i = 0 (4), 2 (2)
            ]
        ]
    )
    assert expected.tolist() == [[0.125, 0.5, 0.125, 0.3125, 0.15625]]

    weight = cart_weight(clean, p)

    assert weight.dtype == torch.float32
    torch.testing.assert_close(weight, expected, rtol=0, atol=0)


def test_with_p_one_only_the_neighbours_count() -> None:
    # Geo(1, k) is 1 at k = 0 and 0 otherwise: half the number of clean
    # neighbours. A position's own token never counts.
    clean = torch.tensor([[False, True, False, False, True]])

    weight = cart_weight(clean, 1.0)

    assert weight.tolist() == [[0.5, 0.0, 0.5, 0.5, 0.0]]


def test_rows_are_independent_and_batched() -> None:
    clean = torch.tensor(
        [[True, False, True, False, False], [False, True, False, False, True]]
    )
    weight = cart_weight(clean, 0.3)
    for b in range(2):
        torch.testing.assert_close(weight[b], cart_weight(clean[b : b + 1], 0.3)[0])


def test_no_clean_token_gives_zero() -> None:
    weight = cart_weight(torch.zeros(2, 7, dtype=torch.bool), 0.1)
    assert torch.equal(weight, torch.zeros(2, 7))


def test_one_clean_token_spreads_a_total_weight_of_one() -> None:
    # Each side of a clean token receives half of a geometric distribution,
    # so far from the ends the weights it gives sum to 1 (up to the tails
    # beyond the sequence, (1 - p)^k on each side).
    length, p = 401, 0.1
    clean = torch.zeros(1, length, dtype=torch.bool)
    clean[0, length // 2] = True

    total = cart_weight(clean, p).double().sum().item()

    tail = (1 - p) ** (length // 2)
    assert math.isclose(total, 1 - tail, rel_tol=1e-5)


def test_the_weight_is_linear_in_the_clean_tokens() -> None:
    generator = torch.Generator().manual_seed(0)
    clean = torch.rand(3, 16, generator=generator) < 0.5
    total = torch.zeros(3, 16)
    for i in range(16):
        one = torch.zeros_like(clean)
        one[:, i] = clean[:, i]
        total += cart_weight(one, 0.2)
    torch.testing.assert_close(cart_weight(clean, 0.2), total)


@pytest.mark.parametrize("p", [0.0, -0.5, 1.5, math.nan, math.inf])
def test_p_outside_the_range_is_rejected(p: float) -> None:
    with pytest.raises(ValueError, match="p"):
        cart_weight(torch.ones(1, 3, dtype=torch.bool), p)


def test_the_weight_stays_float32_under_autocast() -> None:
    # An enclosing bfloat16 autocast must not lower the product's precision.
    clean = torch.tensor([[True, False, True, False, False]])
    with torch.autocast("cpu", dtype=torch.bfloat16):
        weight = cart_weight(clean, 0.1)
    assert weight.dtype == torch.float32
    assert torch.equal(weight, cart_weight(clean, 0.1))


def test_the_kernel_is_the_float64_formula_rounded_once() -> None:
    length, p = 64, 0.1
    clean = torch.zeros(length, length, dtype=torch.bool)
    clean[range(length), range(length)] = True  # row i: only i is clean
    kernel = cart_weight(clean, p)
    expected = torch.tensor(
        [
            [
                0.0 if i == n else 0.5 * p * (1 - p) ** (abs(i - n) - 1)
                for n in range(length)
            ]
            for i in range(length)
        ],
        dtype=torch.float64,
    ).float()
    assert torch.equal(kernel, expected)


def test_zero_weights_and_excluded_positions_keep_an_infinite_nll_out() -> None:
    # A masked position whose weight is 0 (no clean token) or that is not
    # valid contributes nothing, even when its NLL is infinite: the sum and
    # its gradient stay finite, as for the unweighted sum at excluded
    # positions.
    x0 = torch.tensor([[1, 2, 3]])
    xt = torch.full_like(x0, 7)
    log_probs = torch.full((1, 3, 8), -2.0)
    log_probs[0, 0, 1] = -torch.inf  # weight 0 below
    log_probs[0, 2, 3] = -torch.inf  # padding below
    log_probs.requires_grad_()
    attention = torch.tensor([[True, True, False]])
    weight = torch.tensor([[0.0, 0.5, 0.5]])

    total = masked_nll(log_probs, x0, xt, 7, attention, weight=weight)
    total.sum().backward()

    assert torch.equal(total, torch.tensor([1.0]))
    assert log_probs.grad is not None
    assert not bool(log_probs.grad.isnan().any())
    expected = torch.zeros(1, 3, 8)
    expected[0, 1, 2] = -0.5
    assert torch.equal(log_probs.grad, expected)
