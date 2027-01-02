"""The algorithms of ``DiffusionRLTrainer``: what differs between the methods.

Each class holds the settings of one method and, in underscored members that
only the trainer calls, the views of an update, the policies it compares and
its loss. The members are not an extension point.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor

from dlmkit.functional.policy import grpo_loss, wd1_loss
from dlmkit.protocols import HasMaskingSchedule
from dlmkit.rl._views import MaskedView, coupled_views, full_mask_views


@dataclass(frozen=True)
class Update:
    """What the loss of one update reads besides the current log-probabilities.

    Attributes:
        advantages: ``[B]``, the rows of each group consecutive.
        counted: ``[B, L]`` bool, True at the response tokens up to and
            including the first end-of-sequence token.
        num_generations: The size of a group.
        old: ``[B, L]``, the log-probabilities under the policy that generated
            the rows, or ``None`` if the algorithm does not compare with it.
        reference: ``[B, L]``, those under the reference policy, or ``None``.
    """

    advantages: Tensor
    counted: Tensor
    num_generations: int
    old: Tensor | None = None
    reference: Tensor | None = None


def _check_probability(name: str, value: float) -> None:
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be in [0, 1], got {value!r}")


@dataclass(frozen=True)
class _ClippedLoss:
    """What d1 and coupled-GRPO share: the policies and the loss."""

    clip_epsilon: float
    kl_coef: float

    def __post_init__(self) -> None:
        if not self.clip_epsilon > 0:
            raise ValueError(f"clip_epsilon must be positive, got {self.clip_epsilon}")
        if not self.kl_coef >= 0:
            raise ValueError(f"kl_coef must not be negative, got {self.kl_coef}")

    @property
    def _uses_old(self) -> bool:
        return True

    @property
    def _uses_reference(self) -> bool:
        return self.kl_coef != 0

    def _loss(self, log_probs: Tensor, update: Update) -> Tensor:
        assert update.old is not None
        return grpo_loss(
            log_probs,
            update.old,
            update.advantages,
            update.counted,
            clip_epsilon=self.clip_epsilon,
            ref_log_probs=update.reference,
            kl_coef=self.kl_coef,
        )

    def _metrics(self, log_probs: Tensor, update: Update) -> dict[str, Tensor]:
        """``clip_ratio``, the share of the counted tokens whose loss is the
        clipped term (they give the ratio no gradient), and ``kl``, the mean of
        the penalty before its coefficient."""
        assert update.old is not None
        counted = update.counted
        ratio = (log_probs - update.old)[counted].exp()
        advantage = update.advantages.unsqueeze(-1).expand_as(counted)[counted]
        clipped = ratio.clamp(1 - self.clip_epsilon, 1 + self.clip_epsilon)
        metrics = {"clip_ratio": (ratio * advantage > clipped * advantage).float()}
        if update.reference is not None:
            difference = (update.reference - log_probs)[counted]
            metrics["kl"] = difference.exp() - difference - 1
        return {name: values.mean() for name, values in metrics.items()}


@dataclass(frozen=True)
class DiffuGRPO(_ClippedLoss):
    """diffu-GRPO, the algorithm of d1, for
    :class:`~dlmkit.training.DiffusionRLTrainer`.

    Zhao et al. (2025), "d1: Scaling Reasoning in Diffusion Large Language
    Models via Reinforcement Learning", arXiv:2504.12216. Each update
    evaluates the current, the old and the reference policy on one view
    (:func:`~dlmkit.rl.full_mask_views`) and takes
    :func:`~dlmkit.functional.policy.grpo_loss` with the group's mean reward
    as the baseline. The defaults are those of the published training
    configuration.

    Args:
        clip_epsilon: The clipping range of the ratio to the old policy.
        kl_coef: The coefficient of the KL penalty to the reference policy,
            which is the model with its PEFT adapter disabled. With 0, no
            reference is evaluated and the model need not have an adapter.
        prompt_mask_prob: The probability with which a view masks each token
            of the prompt.

    Raises:
        ValueError: If ``clip_epsilon`` is not positive, ``kl_coef`` is
            negative or ``prompt_mask_prob`` is not in ``[0, 1]``.
    """

    clip_epsilon: float = 0.5
    kl_coef: float = 0.04
    prompt_mask_prob: float = 0.15

    def __post_init__(self) -> None:
        super().__post_init__()
        _check_probability("prompt_mask_prob", self.prompt_mask_prob)

    @property
    def _baseline(self) -> Literal["mean", "leave_one_out"]:
        return "mean"

    def _views(
        self,
        input_ids: Tensor,
        response: Tensor,
        process: HasMaskingSchedule,
        *,
        attention_mask: Tensor | None,
        generator: torch.Generator,
    ) -> Sequence[MaskedView]:
        return full_mask_views(
            input_ids,
            response,
            process,
            prompt_mask_prob=self.prompt_mask_prob,
            attention_mask=attention_mask,
            generator=generator,
        )


@dataclass(frozen=True)
class CoupledGRPO(_ClippedLoss):
    """coupled-GRPO, the algorithm of DiffuCoder, for
    :class:`~dlmkit.training.DiffusionRLTrainer`.

    Gong et al. (2025), "DiffuCoder: Understanding and Improving Masked
    Diffusion Models for Code Generation", arXiv:2506.20639. Each update
    evaluates the current, the old and the reference policy on three views
    (:func:`~dlmkit.rl.coupled_views`), so each policy takes three calls of
    the model, and takes :func:`~dlmkit.functional.policy.grpo_loss` with the
    mean of the group's other rewards as the baseline. The defaults are those
    of the published code and training configuration, which trains on 10
    completions of a prompt and 2 updates: these are ``num_generations`` and
    ``updates_per_rollout`` of
    :class:`~dlmkit.training.DiffusionRLArguments`, whose defaults are d1's.

    Args:
        clip_epsilon: The clipping range of the ratio to the old policy.
        kl_coef: The coefficient of the KL penalty to the reference policy,
            which is the model with its PEFT adapter disabled. With 0, no
            reference is evaluated and the model need not have an adapter.
        mask_ratio_range: The range, inside ``(0, 1)``, from which each
            update draws the probability of masking each response token in the
            second view, one for the whole batch; the third view masks the
            other tokens. The share that is masked can lie outside the range.
            transformers' ``HfArgumentParser`` cannot read it from a command
            line.

    Raises:
        ValueError: If ``clip_epsilon`` is not positive, ``kl_coef`` is
            negative or ``mask_ratio_range`` is not ``0 < low <= high < 1``.
    """

    clip_epsilon: float = 0.5
    kl_coef: float = 0.01
    mask_ratio_range: tuple[float, float] = (0.2, 0.8)

    def __post_init__(self) -> None:
        super().__post_init__()
        low, high = self.mask_ratio_range
        if not 0 < low <= high < 1:
            raise ValueError(
                "mask_ratio_range must satisfy 0 < low <= high < 1, got "
                f"{self.mask_ratio_range}"
            )

    @property
    def _baseline(self) -> Literal["mean", "leave_one_out"]:
        return "leave_one_out"

    def _views(
        self,
        input_ids: Tensor,
        response: Tensor,
        process: HasMaskingSchedule,
        *,
        attention_mask: Tensor | None,
        generator: torch.Generator,
    ) -> Sequence[MaskedView]:
        return coupled_views(
            input_ids,
            response,
            process,
            mask_ratio_range=self.mask_ratio_range,
            attention_mask=attention_mask,
            generator=generator,
        )


@dataclass(frozen=True)
class WD1:
    """wd1, the weighted log-likelihood algorithm, for
    :class:`~dlmkit.training.DiffusionRLTrainer`.

    Tang et al. (2025), "wd1: Weighted Policy Optimization for Reasoning in
    Diffusion Language Models", arXiv:2507.08838. Each update evaluates the
    current policy on one view (:func:`~dlmkit.rl.full_mask_views`) and takes
    :func:`~dlmkit.functional.policy.wd1_loss`: no old or reference policy
    enters, so nothing corrects the updates after the first one on the same
    rollouts. The default is that of the published training configuration.

    Args:
        prompt_mask_prob: The probability with which a view masks each token
            of the prompt.

    Raises:
        ValueError: If ``prompt_mask_prob`` is not in ``[0, 1]``.
    """

    prompt_mask_prob: float = 0.15

    def __post_init__(self) -> None:
        _check_probability("prompt_mask_prob", self.prompt_mask_prob)

    @property
    def _uses_old(self) -> bool:
        return False

    @property
    def _uses_reference(self) -> bool:
        return False

    @property
    def _baseline(self) -> Literal["mean", "leave_one_out"]:
        return "mean"

    def _views(
        self,
        input_ids: Tensor,
        response: Tensor,
        process: HasMaskingSchedule,
        *,
        attention_mask: Tensor | None,
        generator: torch.Generator,
    ) -> Sequence[MaskedView]:
        return full_mask_views(
            input_ids,
            response,
            process,
            prompt_mask_prob=self.prompt_mask_prob,
            attention_mask=attention_mask,
            generator=generator,
        )

    def _loss(self, log_probs: Tensor, update: Update) -> Tensor:
        # Selected, so that a value that is not finite outside the counted
        # tokens gives no NaN.
        scored = torch.where(update.counted, log_probs, 0.0)
        return wd1_loss(scored.sum(-1), update.advantages, update.num_generations)

    def _metrics(self, log_probs: Tensor, update: Update) -> dict[str, Tensor]:
        return {}


Algorithm = DiffuGRPO | WD1 | CoupledGRPO
"""What the trainer accepts."""
