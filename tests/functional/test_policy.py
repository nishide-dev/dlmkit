"""The advantages and losses of group-based policy optimization."""

import math
from typing import Any

import pytest
import torch
from torch import Tensor

from dlmkit.functional.policy import group_advantages, grpo_loss, wd1_loss


def _random(*shape: int, seed: int = 0) -> Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=generator, dtype=torch.float64)


def test_the_mean_baseline_centres_each_group() -> None:
    advantages = group_advantages(torch.tensor([1.0, 3.0, 10.0, 20.0]), 2)

    assert advantages.tolist() == [-1.0, 1.0, -5.0, 5.0]


def test_leaving_one_out_scales_the_centred_rewards() -> None:
    rewards = _random(12)

    centred = group_advantages(rewards, 4)
    left_out = group_advantages(rewards, 4, baseline="leave_one_out")

    # The mean of the others, written out for one row.
    others = (rewards[4] + rewards[6] + rewards[7]) / 3
    torch.testing.assert_close(left_out[5], rewards[5] - others)
    torch.testing.assert_close(left_out, centred * 4 / 3)


@pytest.mark.parametrize(
    ("rewards", "size", "options", "message"),
    [
        (torch.zeros(5), 2, {}, "5 rows, which are not groups"),
        (torch.zeros(4), 0, {}, "not groups"),
        (torch.zeros(4, 1), 2, {}, r"must be \[B\]"),
        (torch.zeros(4), 2, {"baseline": "median"}, "median"),
        (torch.zeros(4), 1, {"baseline": "leave_one_out"}, "at least 2"),
    ],
)
def test_malformed_groups_are_refused(
    rewards: Tensor, size: int, options: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        group_advantages(rewards, size, **options)


def test_at_the_old_policy_grpo_is_the_policy_gradient() -> None:
    log_probs = _random(3, 4).requires_grad_()
    advantages = torch.tensor([1.0, -2.0, 0.5], dtype=torch.float64)
    mask = torch.tensor([[1, 1, 1, 0], [1, 0, 0, 0], [1, 1, 0, 0]]).bool()

    loss = grpo_loss(
        log_probs,
        log_probs.detach(),
        advantages,
        mask,
        clip_epsilon=0.2,
        ref_log_probs=log_probs.detach(),
        kl_coef=0.5,
    )
    loss.backward()

    # Six tokens count, whatever row they are in; the KL penalty and its
    # gradient vanish at the reference.
    torch.testing.assert_close(loss.item(), -(3 * 1.0 - 2.0 + 2 * 0.5) / 6)
    torch.testing.assert_close(log_probs.grad, -advantages[:, None] * mask / 6)


@pytest.mark.parametrize(
    ("ratio", "advantage", "value", "gradient"),
    [
        (1.1, 2.0, -2.2, -2.2),
        (1.5, 2.0, -2.4, 0.0),  # clipped at 1.2
        (0.5, 2.0, -1.0, -1.0),  # a lower ratio is not clipped here
        (0.5, -2.0, 1.6, 0.0),  # clipped at 0.8
        (1.5, -2.0, 3.0, 3.0),  # a higher ratio is not clipped here
    ],
)
def test_the_ratio_is_clipped_on_the_side_that_lowers_the_loss(
    ratio: float, advantage: float, value: float, gradient: float
) -> None:
    log_probs = torch.tensor([[math.log(ratio)]], dtype=torch.float64)
    log_probs.requires_grad_()

    loss = grpo_loss(
        log_probs,
        torch.zeros_like(log_probs),
        torch.tensor([advantage], dtype=torch.float64),
        torch.tensor([[True]]),
        clip_epsilon=0.2,
    )
    loss.backward()

    assert log_probs.grad is not None
    assert loss.item() == pytest.approx(value)
    assert log_probs.grad.item() == pytest.approx(gradient)


def test_the_kl_penalty_estimates_the_kl_divergence() -> None:
    # Under tokens drawn from the policy, the mean of exp(d) - d - 1 is
    # KL(policy || reference); here the mean is exact, over the vocabulary.
    policy = _random(6, seed=1).log_softmax(0)
    reference = _random(6, seed=2).log_softmax(0)

    penalties = torch.stack(
        [
            grpo_loss(
                policy[token].view(1, 1),
                policy[token].view(1, 1),
                torch.zeros(1, dtype=torch.float64),
                torch.tensor([[True]]),
                clip_epsilon=0.2,
                ref_log_probs=reference[token].view(1, 1),
                kl_coef=1.0,
            )
            for token in range(6)
        ]
    )

    assert (penalties >= 0).all()
    divergence = (policy.exp() * (policy - reference)).sum()
    torch.testing.assert_close((policy.exp() * penalties).sum(), divergence)


def test_tokens_outside_the_mask_do_not_enter() -> None:
    log_probs = _random(2, 3).requires_grad_()
    old = _random(2, 3, seed=1)
    old[:, 2] = -torch.inf
    mask = torch.tensor([[True, True, False]] * 2)
    advantages = torch.tensor([1.0, -1.0], dtype=torch.float64)

    loss = grpo_loss(
        log_probs,
        old,
        advantages,
        mask,
        clip_epsilon=0.2,
        ref_log_probs=old,
        kl_coef=0.1,
    )
    short = grpo_loss(
        log_probs[:, :2],
        old[:, :2],
        advantages,
        mask[:, :2],
        clip_epsilon=0.2,
        ref_log_probs=old[:, :2],
        kl_coef=0.1,
    )

    torch.testing.assert_close(loss, short)
    (gradient,) = torch.autograd.grad(loss, log_probs)
    (expected,) = torch.autograd.grad(short, log_probs)
    torch.testing.assert_close(gradient, expected)
    empty = grpo_loss(
        log_probs, old, advantages, torch.zeros_like(mask), clip_epsilon=0.2
    )
    assert empty.item() == 0


def test_a_penalty_needs_the_reference() -> None:
    values = torch.zeros(1, 1)
    with pytest.raises(ValueError, match="ref_log_probs"):
        grpo_loss(
            values,
            values,
            torch.zeros(1),
            torch.tensor([[True]]),
            clip_epsilon=0.2,
            kl_coef=0.1,
        )


def test_wd1_weighs_the_log_probs_by_both_softmaxes() -> None:
    log_probs = _random(2, seed=3).requires_grad_()
    advantages = torch.tensor([0.5, -0.5], dtype=torch.float64)

    loss = wd1_loss(log_probs, advantages, 2)
    loss.backward()

    # softmax([a, -a]) - softmax([-a, a]) = [tanh(a), -tanh(a)].
    gap = math.tanh(0.5)
    expected = -gap * (log_probs[0] - log_probs[1])
    torch.testing.assert_close(loss, expected.detach())
    assert log_probs.grad is not None
    torch.testing.assert_close(
        log_probs.grad, torch.tensor([-gap, gap], dtype=torch.float64)
    )


def test_wd1_averages_over_the_groups() -> None:
    log_probs, advantages = _random(6, seed=4), _random(6, seed=5)

    loss = wd1_loss(log_probs, advantages, 3)

    parts = [wd1_loss(log_probs[i : i + 3], advantages[i : i + 3], 3) for i in (0, 3)]
    torch.testing.assert_close(loss, (parts[0] + parts[1]) / 2)


def test_wd1_stops_where_the_advantages_are_equal() -> None:
    log_probs = _random(4, seed=6).requires_grad_()

    loss = wd1_loss(log_probs, torch.full((4,), 0.3, dtype=torch.float64), 4)
    loss.backward()

    assert loss.item() == pytest.approx(0, abs=1e-15)
    torch.testing.assert_close(log_probs.grad, torch.zeros(4, dtype=torch.float64))


def test_wd1_refuses_rows_that_are_not_groups() -> None:
    with pytest.raises(ValueError, match="sequence_log_probs has 4 rows"):
        wd1_loss(torch.zeros(4), torch.zeros(4), 3)


@pytest.mark.parametrize("shape", [(3,), (4,), (6, 1), (1, 6)])
def test_wd1_refuses_advantages_of_another_shape(shape: tuple[int, ...]) -> None:
    # Those of one group would broadcast over the two.
    with pytest.raises(ValueError, match=r"advantages must have the shape \[6\]"):
        wd1_loss(torch.zeros(6), torch.zeros(shape), 3)


def test_wd1_refuses_an_empty_batch() -> None:
    with pytest.raises(ValueError, match="sequence_log_probs is empty"):
        wd1_loss(torch.zeros(0), torch.zeros(0), 3)


@pytest.mark.parametrize(
    ("name", "shape"),
    [
        ("old_log_probs", (1, 3)),
        ("ref_log_probs", (2, 1)),
        ("mask", (1, 3)),
        ("mask", (3,)),
        ("advantages", (1,)),
        ("advantages", (2, 1)),
    ],
)
def test_grpo_refuses_arguments_that_would_broadcast(
    name: str, shape: tuple[int, ...]
) -> None:
    arguments = {
        "log_probs": torch.zeros(2, 3),
        "old_log_probs": torch.zeros(2, 3),
        "ref_log_probs": torch.zeros(2, 3),
        "mask": torch.ones(2, 3, dtype=torch.bool),
        "advantages": torch.zeros(2),
    }
    arguments[name] = torch.ones(shape, dtype=arguments[name].dtype)
    with pytest.raises(ValueError, match=f"{name} must have the shape"):
        grpo_loss(**arguments, clip_epsilon=0.2, kl_coef=0.1)


def test_grpo_refuses_other_ranks_and_masks_that_are_not_bool() -> None:
    row, mask = torch.zeros(3), torch.ones(3, dtype=torch.bool)
    with pytest.raises(ValueError, match=r"log_probs must be \[B, L\]"):
        grpo_loss(row, row, row, mask, clip_epsilon=0.2)
    rows = torch.zeros(2, 3)
    with pytest.raises(TypeError, match=r"mask must be torch\.bool"):
        grpo_loss(rows, rows, torch.zeros(2), torch.ones(2, 3), clip_epsilon=0.2)
