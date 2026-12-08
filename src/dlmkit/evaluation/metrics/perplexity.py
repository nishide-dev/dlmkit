"""Perplexity from per-position negative log-likelihoods."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

import torch
from torch import Tensor

if TYPE_CHECKING:
    from dlmkit.evaluation.metrics.scorer import Scorer
    from dlmkit.evaluation.metrics.scoring import ScoredTexts

_REDUCTIONS = ("tokens", "samples")


def perplexity(value: float) -> float:
    """``exp(value)``, or ``inf`` where the result overflows a float
    (``math.exp`` raises ``OverflowError`` there); ``inf`` and ``nan`` pass
    through as ``math.exp`` gives them."""
    try:
        return math.exp(value)
    except OverflowError:
        return math.inf


def mean_perplexity(row_means: Tensor) -> Tensor:
    """``mean_i exp(r_i)`` of non-empty float64 row means ``r``, computed as
    ``exp(r_max) * mean_i exp(r_i - r_max)`` so that no intermediate overflow
    makes it ``inf``. Nothing is refused: it is ``inf`` where the result
    overflows or a mean is ``inf``, and ``nan`` where a mean is ``nan``."""
    if bool(torch.isnan(row_means).any()):
        return torch.tensor(math.nan, dtype=torch.float64)
    largest = row_means.max()
    if bool(largest == math.inf):
        return torch.tensor(math.inf, dtype=torch.float64)
    scaled_mean = torch.exp(row_means - largest).mean()
    result = torch.exp(largest) * scaled_mean
    if not bool(torch.isfinite(result)):
        # exp(largest) alone may overflow while the mean, at least
        # exp(largest) / N, does not.
        result = torch.exp(largest + torch.log(scaled_mean))
    return result


def perplexity_from_nll(nll: Tensor, mask: Tensor, reduction: str) -> Tensor:
    """Perplexity of the scored positions, token-weighted or as a sample mean.

    With ``m`` the mask and ``l`` the negative log-likelihood, both of shape
    ``[N, L]``, the result is computed in float64:

    - ``"tokens"``: ``exp(sum_ij m_ij l_ij / sum_ij m_ij)``, every scored
      token weighs the same.
    - ``"samples"``: ``(1/N) sum_i exp(sum_j m_ij l_ij / sum_j m_ij)``, the
      mean over rows of each row's perplexity.

    Values at unscored positions are not used, whatever they are. Negative
    scored values are accepted: the definition does not require them to be
    non-negative.

    The sample mean is computed as ``exp(r_max) * mean_i exp(r_i - r_max)``
    of the row means ``r_i``, so it fails only when its result is not
    finite, not because an intermediate sum overflows.

    Args:
        nll: Floating-point negative log-likelihoods in nats, shape ``[N, L]``.
        mask: Boolean tensor of the same shape; ``True`` marks a scored position.
        reduction: ``"tokens"`` or ``"samples"``.

    Returns:
        Scalar float64 tensor.

    Raises:
        ValueError: If ``reduction`` is neither ``"tokens"`` nor ``"samples"``;
            if the shapes or dtypes are wrong, or the two tensors are on
            different devices; if no position is scored
            (including empty inputs); with ``"samples"``, if a row has no
            scored position; if a scored value is not finite; or if the result
            is not finite (the exponential overflows).
    """
    if reduction not in _REDUCTIONS:
        raise ValueError(f"reduction must be one of {_REDUCTIONS}, got {reduction!r}")
    if nll.dim() != 2:
        raise ValueError(f"nll must have shape [N, L], got {tuple(nll.shape)}")
    if mask.shape != nll.shape:
        raise ValueError(
            f"mask must have the shape of nll {tuple(nll.shape)}, "
            f"got {tuple(mask.shape)}"
        )
    if not nll.is_floating_point():
        raise ValueError(f"nll must be floating point, got {nll.dtype}")
    if mask.dtype != torch.bool:
        raise ValueError(f"mask must be boolean, got {mask.dtype}")
    if mask.device != nll.device:
        raise ValueError(
            f"nll and mask must be on the same device, got {nll.device} and "
            f"{mask.device}"
        )
    if not bool(mask.any()):
        raise ValueError("no scored position: the mask selects nothing")
    nll = nll.to(torch.float64)
    if not bool(torch.isfinite(nll[mask]).all()):
        raise ValueError("a scored negative log-likelihood is not finite")
    scored = torch.where(mask, nll, torch.zeros_like(nll))
    if reduction == "tokens":
        result = torch.exp(scored.sum() / mask.sum())
    else:
        counts = mask.sum(dim=1)
        if not bool((counts > 0).all()):
            empty = torch.nonzero(counts == 0).flatten().tolist()
            raise ValueError(f"no scored position in row(s) {empty}")
        result = mean_perplexity(scored.sum(dim=1) / counts)
    if not bool(torch.isfinite(result)):
        raise ValueError("the perplexity is not finite: the exponential overflows")
    return result


@dataclass(frozen=True)
class GenerativePerplexity:
    """What :func:`generative_perplexity` returns.

    Attributes:
        perplexity: The perplexity of the scored targets.
        scored_tokens: The number of scored targets.
        truncated_texts: The texts longer than ``max_length`` scorer ids,
            scored on their first ``max_length`` ids only.
        dropped_tokens: The scorer ids cut off by that truncation.
        scored: The per-position scores (:class:`ScoredTexts`).
    """

    perplexity: float
    scored_tokens: int
    truncated_texts: int
    dropped_tokens: int
    scored: "ScoredTexts"


def check_truncation(scored: "ScoredTexts", truncation: str, max_length: int) -> None:
    """Refuse truncated texts unless ``truncation`` is ``"allow"``.

    Raises:
        ValueError: If ``truncation`` is neither ``"error"`` nor ``"allow"``,
            or it is ``"error"`` and a text was truncated.
    """
    if truncation not in ("error", "allow"):
        raise ValueError(f"truncation must be 'error' or 'allow', got {truncation!r}")
    rows = torch.nonzero(scored.truncated).flatten().tolist()
    if rows and truncation == "error":
        raise ValueError(
            f"text(s) {rows} have more than max_length={max_length} scorer ids and "
            "would be scored on a prefix only; pass truncation='allow' to accept "
            "that (the counts are recorded)"
        )


def generative_perplexity(
    scorer: "Scorer",
    texts: Sequence[str],
    *,
    eos_targets: Literal["exclude", "first"],
    reduction: Literal["tokens", "samples"],
    max_length: int = 1024,
    truncation: Literal["error", "allow"] = "error",
) -> GenerativePerplexity:
    """The perplexity of generated texts under a fixed scorer.

    The texts are scored with :func:`dlmkit.evaluation.score_texts` (with
    ``eos_targets`` and ``max_length``) and the scored targets reduced by
    :func:`perplexity_from_nll` with ``reduction``. Nothing is dropped: a
    text without a scored target is an error for ``"samples"``, and is left
    out of the sums (it has none) for ``"tokens"``. A text longer than
    ``max_length`` scorer ids is an error unless ``truncation="allow"``; the
    result counts the truncated texts and the dropped ids either way.

    Raises:
        ValueError: As :func:`perplexity_from_nll`, naming the rows without
            targets, or for a truncated text under ``truncation="error"``.
    """
    from dlmkit.evaluation.metrics.scoring import score_texts

    scored = score_texts(scorer, texts, max_length=max_length, eos_targets=eos_targets)
    check_truncation(scored, truncation, max_length)
    value = float(perplexity_from_nll(scored.nll, scored.mask, reduction).item())
    return GenerativePerplexity(
        perplexity=value,
        scored_tokens=int(scored.count.sum()),
        truncated_texts=int(scored.truncated.sum()),
        dropped_tokens=int((scored.encoded_lengths - scored.lengths).sum()),
        scored=scored,
    )
