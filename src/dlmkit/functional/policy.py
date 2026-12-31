"""Advantages and losses of group-based policy optimization.

They are functions of rewards and log-probabilities only, whatever estimated
the latter (:func:`dlmkit.rl.response_log_probs` for masked diffusion). The
completions of a prompt, its *group*, are consecutive rows: a batch holds ``B
= P * num_generations`` rows for ``P`` prompts.
"""

from typing import Literal

import torch
from torch import Tensor

__all__ = ["group_advantages", "grpo_loss", "wd1_loss"]


def _groups(values: Tensor, num_generations: int, name: str) -> Tensor:
    if values.ndim != 1:
        raise ValueError(f"{name} must be [B], got {list(values.shape)}")
    if num_generations < 1 or values.shape[0] % num_generations:
        raise ValueError(
            f"{name} has {values.shape[0]} rows, which are not groups of "
            f"num_generations={num_generations}"
        )
    return values.view(-1, num_generations)


def _check_shape(values: Tensor, shape: tuple[int, ...], name: str) -> None:
    # Broadcasting would otherwise give a value for the wrong tokens or rows.
    if values.shape != shape:
        raise ValueError(
            f"{name} must have the shape {list(shape)}, got {list(values.shape)}"
        )


def group_advantages(
    rewards: Tensor,
    num_generations: int,
    *,
    baseline: Literal["mean", "leave_one_out"] = "mean",
) -> Tensor:
    """Each reward minus a baseline from its group.

    ``"mean"`` subtracts the mean of the group (d1, wd1);
    ``"leave_one_out"`` the mean of the group's other rewards (coupled-GRPO),
    which is ``G / (G - 1)`` times the former for groups of ``G``. The
    advantages are not divided by the group's standard deviation.

    Args:
        rewards: ``[B]``, the rows of each group consecutive.
        num_generations: The size ``G`` of a group.
        baseline: The baseline.

    Returns:
        ``[B]``.

    Raises:
        ValueError: If the rows are not whole groups, ``baseline`` is unknown,
            or ``"leave_one_out"`` is asked of groups of one.
    """
    grouped = _groups(rewards, num_generations, "rewards")
    if baseline == "mean":
        return (grouped - grouped.mean(dim=1, keepdim=True)).view(-1)
    if baseline != "leave_one_out":
        raise ValueError(
            f"baseline must be 'mean' or 'leave_one_out', got {baseline!r}"
        )
    if num_generations < 2:
        raise ValueError("baseline='leave_one_out' needs num_generations of at least 2")
    others = grouped.sum(dim=1, keepdim=True) - grouped
    return (grouped - others / (num_generations - 1)).view(-1)


def grpo_loss(
    log_probs: Tensor,
    old_log_probs: Tensor,
    advantages: Tensor,
    mask: Tensor,
    *,
    clip_epsilon: float,
    ref_log_probs: Tensor | None = None,
    kl_coef: float = 0.0,
) -> Tensor:
    """The clipped GRPO loss per token, with a KL penalty to a reference.

    With ``rho = exp(log_probs - old_log_probs)`` and ``d = ref_log_probs -
    log_probs``, each token of a row with advantage ``A`` gives

        -min(rho A, clamp(rho, 1 - epsilon, 1 + epsilon) A)
            + kl_coef (exp(d) - d - 1),

    and the loss is the mean over the tokens of ``mask`` in the whole batch:
    a row counts in proportion to its number of tokens. The published
    implementations of d1 and coupled-GRPO do this; the equation of d1's
    paper averages within each row first, that of coupled-GRPO's sums over
    the tokens. An empty ``mask`` gives 0.

    Args:
        log_probs: The current policy's, ``[B, L]``, with gradients.
        old_log_probs: Those of the policy that generated the rows, ``[B,
            L]``; for the first update on new rollouts,
            ``log_probs.detach()`` has the same value.
        advantages: ``[B]``.
        mask: ``[B, L]`` bool, True at the tokens that count (the response up
            to and including its first end-of-sequence token).
        clip_epsilon: The clipping range ``epsilon``.
        ref_log_probs: The reference policy's, ``[B, L]``; needed when
            ``kl_coef`` is not 0, else not read.
        kl_coef: The coefficient of the KL penalty.

    Returns:
        The scalar loss.

    Raises:
        TypeError: If ``mask`` is not ``torch.bool``.
        ValueError: If the shapes are not those above, or ``kl_coef`` is not 0
            and ``ref_log_probs`` is missing.
    """
    if mask.dtype != torch.bool:
        raise TypeError(f"mask must be torch.bool, got {mask.dtype}")
    if log_probs.ndim != 2:
        raise ValueError(f"log_probs must be [B, L], got {list(log_probs.shape)}")
    shape = log_probs.shape
    _check_shape(old_log_probs, shape, "old_log_probs")
    _check_shape(mask, shape, "mask")
    _check_shape(advantages, shape[:1], "advantages")
    # Selected before the exponential as well, so that a value outside the mask
    # that is not finite gives no NaN in the gradient.
    ratio = torch.where(mask, log_probs - old_log_probs, 0.0).exp()
    clipped = ratio.clamp(1 - clip_epsilon, 1 + clip_epsilon)
    advantage = advantages.unsqueeze(-1)
    per_token = -torch.minimum(ratio * advantage, clipped * advantage)
    if kl_coef != 0:
        if ref_log_probs is None:
            raise ValueError("kl_coef is not 0, so ref_log_probs is needed")
        _check_shape(ref_log_probs, shape, "ref_log_probs")
        difference = torch.where(mask, ref_log_probs - log_probs, 0.0)
        per_token = per_token + kl_coef * (difference.exp() - difference - 1)
    return torch.where(mask, per_token, 0.0).sum() / mask.sum().clamp(min=1)


def wd1_loss(
    sequence_log_probs: Tensor, advantages: Tensor, num_generations: int
) -> Tensor:
    """The weighted log-likelihood loss of wd1.

    Tang et al. (2025), "wd1: Weighted Policy Optimization for Reasoning in
    Diffusion Language Models", arXiv:2507.08838, equations 8 and 9 with
    ``psi = 1``. In each group, with ``w+ = softmax(A)`` and ``w- =
    softmax(-A)``,

        sum_i (w-_i - w+_i) log p(o_i),

    averaged over the groups. The weights sum to 1 in a group, and the sum is
    not divided by ``num_generations`` (the published implementation does not
    either; the paper's equation has the factor ``1 / G``). No old or
    reference policy enters.

    Args:
        sequence_log_probs: ``[B]``, the log-probability of each response, a
            sum over its tokens, with gradients.
        advantages: ``[B]``.
        num_generations: The size ``G`` of a group.

    Returns:
        The scalar loss.

    Raises:
        ValueError: If the rows are not whole groups, there are none, or
            ``advantages`` does not have the shape of ``sequence_log_probs``.
    """
    log_probs = _groups(sequence_log_probs, num_generations, "sequence_log_probs")
    if not len(log_probs):
        raise ValueError("sequence_log_probs is empty: the loss needs a group")
    _check_shape(advantages, sequence_log_probs.shape, "advantages")
    grouped = _groups(advantages, num_generations, "advantages")
    weight = (-grouped).softmax(dim=1) - grouped.softmax(dim=1)
    return (weight * log_probs).sum(dim=1).mean()
