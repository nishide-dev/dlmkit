"""The views of a response and the log-probability estimate over them."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from dlmkit._validation import check_attention_mask
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.objectives.base import check_target_mask, scored_positions
from dlmkit.protocols import HasMaskingSchedule
from dlmkit.types import DiffusionState

if TYPE_CHECKING:
    # At run time it would import transformers, which nothing here needs.
    from dlmkit.methods import BoundMethod


@dataclass(frozen=True)
class MaskedView:
    """One corrupted copy of a batch of prompts and responses.

    Attributes:
        state: The corrupted tokens, their time and the validity mask, as
            the model receives them.
        weight: ``[B, L]`` float32: the factor of each position's
            log-probability in the estimate; 0 where the view does not score
            the position (the prompt, padding, a response token that the view
            shows).
    """

    state: DiffusionState
    weight: Tensor


def _check_masks(
    input_ids: Tensor, target_mask: Tensor, attention_mask: Tensor | None
) -> None:
    check_target_mask(target_mask, input_ids)
    check_attention_mask(attention_mask)
    if attention_mask is not None and attention_mask.shape != input_ids.shape:
        raise ValueError(
            f"attention_mask must have the shape of input_ids {list(input_ids.shape)}, "
            f"got {list(attention_mask.shape)}"
        )


def _view(
    input_ids: Tensor,
    hidden: Tensor,
    weight: Tensor,
    t: Tensor,
    process: HasMaskingSchedule,
    attention_mask: Tensor | None,
) -> MaskedView:
    x = torch.where(hidden, process.mask_token_id, input_ids)
    state = DiffusionState(x=x, t=t, attention_mask=attention_mask)
    return MaskedView(state=state, weight=weight)


def full_mask_views(
    input_ids: Tensor,
    target_mask: Tensor,
    process: HasMaskingSchedule,
    *,
    prompt_mask_prob: float = 0.0,
    attention_mask: Tensor | None = None,
    generator: torch.Generator | None = None,
) -> tuple[MaskedView]:
    """The view of d1 and wd1: the whole response masked, with weight 1.

    Every response token is predicted from the prompt alone, independently of
    the others. Zhao et al. (2025), "d1: Scaling Reasoning in Diffusion Large
    Language Models via Reinforcement Learning", arXiv:2504.12216, also mask
    each prompt token with a small probability (0.15 in their
    configuration), drawn anew for every update on the same rollouts; Tang et
    al. (2025), "wd1: Weighted Policy Optimization for Reasoning in Diffusion
    Language Models", arXiv:2507.08838, use the same view.

    Args:
        input_ids: Prompts followed by responses, ``[B, L]``.
        target_mask: ``[B, L]`` bool, True at the response: every position
            that was generated, those after an end-of-sequence token
            included.
        process: The masked process of the method (``method.process``); its
            mask token is used. The time of the view is 1.
        prompt_mask_prob: Probability of masking each valid prompt token.
        attention_mask: ``[B, L]`` bool, True at valid positions; padding is
            neither masked nor scored.
        generator: Random number generator. ``B * L`` uniforms are drawn
            whatever ``prompt_mask_prob`` is.

    Returns:
        One view, in a tuple as :func:`response_log_probs` takes it.

    Raises:
        TypeError: If a mask is not ``torch.bool``.
        ValueError: If a mask does not have the shape of ``input_ids``
            or ``prompt_mask_prob`` is outside ``[0, 1]``.
    """
    _check_masks(input_ids, target_mask, attention_mask)
    if not 0 <= prompt_mask_prob <= 1:
        raise ValueError(f"prompt_mask_prob must be in [0, 1], got {prompt_mask_prob}")
    u = torch.rand(input_ids.shape, generator=generator, device=input_ids.device)
    hidden = target_mask | (u < prompt_mask_prob)
    if attention_mask is not None:
        hidden = hidden & attention_mask
    scored = scored_positions(attention_mask, target_mask)
    assert scored is not None
    t = torch.ones(input_ids.shape[0], device=input_ids.device)
    return (_view(input_ids, hidden, scored.float(), t, process, attention_mask),)


def coupled_views(
    input_ids: Tensor,
    target_mask: Tensor,
    process: HasMaskingSchedule,
    *,
    mask_ratio_range: tuple[float, float] = (0.2, 0.8),
    attention_mask: Tensor | None = None,
    generator: torch.Generator | None = None,
) -> tuple[MaskedView, MaskedView, MaskedView]:
    """The three views of coupled-GRPO: the whole response masked, a random
    part of it, and the other part.

    Gong et al. (2025), "DiffuCoder: Understanding and Improving Masked
    Diffusion Models for Code Generation", arXiv:2506.20639, equation 13 with
    one pair of times. A ratio ``r`` is drawn uniformly from
    ``mask_ratio_range``, one for the whole batch, and each response token is
    masked with probability ``r`` in the second view and shown there
    otherwise; the third view masks exactly the tokens that the second shows.
    Every response token is thus scored twice, in the first view and in one of
    the pair, and its estimate is

        1/2 [log p(x_i | all masked) + log p(x_i | its view) / P(that view)]

    where ``P`` is ``r`` or ``1 - r``. The weights are therefore ``1/2``,
    ``1 / (2 r)`` and ``1 / (2 (1 - r))``. The prompt is never masked.

    Args:
        input_ids: Prompts followed by responses, ``[B, L]``.
        target_mask: ``[B, L]`` bool, True at the response, as for
            :func:`full_mask_views`.
        process: The masked process of the method (``method.process``): its
            mask token, and its schedule for the times of the pair (those at
            which the expected masked fraction is ``r`` and ``1 - r``).
        mask_ratio_range: The range of ``r``, inside ``(0, 1)``.
        attention_mask: ``[B, L]`` bool, True at valid positions; padding is
            neither masked nor scored.
        generator: Random number generator: one uniform for ``r``, then ``B *
            L`` for the masks.

    Raises:
        TypeError: If a mask is not ``torch.bool``.
        ValueError: If a mask does not have the shape of ``input_ids``
            or ``mask_ratio_range`` is not ``0 < low <= high < 1``.
    """
    _check_masks(input_ids, target_mask, attention_mask)
    low, high = mask_ratio_range
    if not 0 < low <= high < 1:
        raise ValueError(
            f"mask_ratio_range must satisfy 0 < low <= high < 1, got {mask_ratio_range}"
        )
    device = input_ids.device
    scored = scored_positions(attention_mask, target_mask)
    assert scored is not None
    ratio = low + (high - low) * torch.rand((), generator=generator, device=device)
    first = torch.rand(input_ids.shape, generator=generator, device=device) < ratio

    def view(part: Tensor, probability: Tensor) -> MaskedView:
        fraction = probability.expand(input_ids.shape[0])
        t = process.schedule.time_at_masked_fraction(fraction)
        weight = torch.where(part, 0.5 / probability, 0.0)
        return _view(input_ids, part, weight, t, process, attention_mask)

    return (
        view(scored, torch.ones((), device=device)),
        view(scored & first, ratio),
        view(scored & ~first, 1 - ratio),
    )


def response_log_probs(
    bound: "BoundMethod", input_ids: Tensor, views: Sequence[MaskedView]
) -> Tensor:
    """The estimated log-probability of each response token.

    At position ``i`` it is ``sum_v w_v[i] log p(x_i | view v)``, over the
    views that score the position; ``.sum(-1)`` gives the estimate of a
    sequence. Two policies are compared by evaluating both on the same
    ``views``. The model is called once per view.

    The result carries gradients to the model's parameters unless it is
    computed under ``torch.no_grad()``. The model's train or eval mode is
    neither read nor changed: with dropout active, two evaluations differ
    even for equal parameters.

    ``p`` is the method's own prediction (``log_probs``). With
    ``SoftmaxParameterization`` (LLaDA, Dream) it is normalised over the whole
    vocabulary, as in the published implementations of d1, wd1 and
    coupled-GRPO; with ``SUBSParameterization`` the mask token is left out.

    Args:
        bound: The policy: a model bound to its method
            (``method.bind(model)``).
        input_ids: The clean tokens the views were made from, ``[B, L]``.
        views: The views, at least one.

    Returns:
        ``[B, L]``, 0 at the positions that no view scores.

    Raises:
        IncompatibleComponentsError: If the method's parameterization does not
            provide ``log_probs``.
        ValueError: If ``views`` is empty.
    """
    if not views:
        raise ValueError("views is empty")
    total: Tensor | None = None
    for view in views:
        log_probs = bound.predict(view.state).log_probs
        if log_probs is None:
            raise IncompatibleComponentsError(
                f"{type(bound.parameterization).__name__} does not provide "
                "log_probs, which response_log_probs reads"
            )
        token = log_probs.gather(-1, input_ids.unsqueeze(-1)).squeeze(-1)
        # Selected before the product, so that an infinite value at a
        # position that is not scored gives no NaN.
        term = torch.where(view.weight != 0, token, 0.0) * view.weight
        total = term if total is None else total + term
    assert total is not None
    return total
