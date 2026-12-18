"""Math that only uniform-state diffusion uses.

The math shared with masked diffusion (the marginal, the posterior, the reverse
step) is in :mod:`dlmkit.functional.interpolating`. Import the
functions from the module that defines them.

The plug-in reading (``docs/discrete-diffusion.md``, cited as "the note",
3.7 and 6.12) follows the conventions of :mod:`dlmkit.functional.interpolating`:
``xt`` is ``[B, L]`` ``torch.long``, the prediction ``log_probs`` is ``[B, L,
V]`` float32 or float64, ``alpha`` and ``one_minus_alpha`` are single values
or one per row, and ``attention_mask`` is ``[B, L]`` bool or ``None``.
"""

import math

import torch
from torch import Tensor

from dlmkit._time_shapes import against, layout_of, read_times
from dlmkit._validation import check_vocab_size
from dlmkit.functional.interpolating import (
    _in_range,
    _no_autocast,
    _point_mass,
    _positive,
    _same_device,
    _support,
    _tensor,
    _time,
    _tokens,
    _valid,
)

__all__ = [
    "plug_in_log_probs",
    "plug_in_log_score",
    "resample_tokens",
]

_FLOATS = (torch.float32, torch.float64)


def resample_tokens(
    x0: Tensor,
    keep_prob: Tensor,
    vocab_size: int,
    *,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Keep each token with probability ``keep_prob``, else redraw it uniformly.

    A redrawn token is drawn from all ``vocab_size`` tokens, its own included,
    so it stays the same with probability ``1 / V``. Each position therefore
    follows the marginal ``q(x_t = j | x_0 = v) = keep_prob delta(j, v) + (1 -
    keep_prob) / V`` of uniform diffusion, independently of the others.

    Two draws are made, in this order, for every position whatever
    ``keep_prob`` is: one uniform number in ``[0, 1)`` (the token is kept when
    it is below ``keep_prob``, so ``keep_prob = 1`` keeps every token), then one
    token in ``[0, V)``. With a fixed seed and device the result is
    reproducible.

    Args:
        x0: Clean tokens, ``[B, L]`` long, in ``[0, V)`` (not checked).
        keep_prob: Probability of keeping a token, a tensor: a single value
            (one element, such as ``torch.tensor(0.5)``), one per row
            (``[B]``) or one per position (``[B, L]``), read by the
            time-shape rule (``docs/concepts/attention-structure.md``, "The
            shape of a time"); the draws are the same whatever the kind.
        vocab_size: Number of tokens ``V``, at least 2. Read with
            ``operator.index``.
        generator: Random number generator.

    Returns:
        Corrupted tokens ``x_t``, ``[B, L]`` long, on the device of ``x0``.

    Raises:
        TypeError: If ``vocab_size`` is a ``bool`` or not an integer, or
            ``keep_prob`` is not a tensor (a Python number included).
        ValueError: If ``vocab_size`` is below 2, or ``keep_prob`` has
            another shape.
    """
    size = check_vocab_size(vocab_size)
    _, read = read_times({"keep_prob": keep_prob}, *layout_of(x0))
    keep_prob = against(read["keep_prob"], x0)
    u = torch.rand(x0.shape, generator=generator, device=x0.device)
    noise = torch.randint(0, size, x0.shape, generator=generator, device=x0.device)
    keep = u < keep_prob
    return torch.where(keep, x0, noise)


def _plug_in_inputs(
    log_probs: object,
    xt: object,
    alpha: object,
    one_minus_alpha: object,
    attention_mask: object,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """The inputs of the plug-in functions, checked; and the valid positions."""
    xt = _tokens("xt", xt)
    log_probs = _tensor("log_probs", log_probs)
    if log_probs.dtype not in _FLOATS:
        raise ValueError(
            "log_probs must be torch.float32 or torch.float64 log-probabilities, "
            f"got {log_probs.dtype}"
        )
    if log_probs.dim() != 3 or log_probs.shape[:2] != xt.shape:
        raise ValueError(
            f"log_probs must be [B, L, V] with [B, L] = {list(xt.shape)}, got "
            f"{list(log_probs.shape)}"
        )
    _same_device("log_probs", log_probs, xt.device)
    size = check_vocab_size(log_probs.shape[-1])
    batch, length = xt.shape
    alpha = _time("alpha", alpha, batch, xt.device, length)
    one_minus_alpha = _time(
        "one_minus_alpha", one_minus_alpha, batch, xt.device, length
    )
    _positive("one_minus_alpha", one_minus_alpha)
    _in_range("xt", xt, size, None)
    valid = _valid(attention_mask, xt)
    _support(log_probs, valid, None, xt)
    return log_probs, xt, alpha, one_minus_alpha, valid


def _log_time(value: Tensor, dtype: torch.dtype) -> Tensor:
    """``log`` of a ``[B]`` quantity of the time, as ``[B, 1, 1]`` in ``dtype``.

    The logarithm is taken in the wider of the value's dtype and ``dtype``,
    then converted: a positive float64 value below the range of float32 keeps
    a finite logarithm instead of becoming ``log 0``.
    """
    wide = torch.promote_types(value.dtype, dtype)
    return value.to(wide).log().to(dtype)[:, None, None]


def _log_marginal_at_xt(
    xt: Tensor, size: int, alpha: Tensor, one_minus_alpha: Tensor, dtype: torch.dtype
) -> Tensor:
    """``log q(x_t | v) = log(alpha delta(x_t, v) + (1 - alpha) / V)``, ``[B, L,
    V]``."""
    log_rest = _log_time(one_minus_alpha, dtype) - math.log(size)
    same = xt[..., None] == torch.arange(size, device=xt.device)
    log_rest = log_rest.expand(*xt.shape, size)
    return torch.where(
        same, torch.logaddexp(_log_time(alpha, dtype), log_rest), log_rest
    )


def plug_in_log_probs(
    log_probs: Tensor,
    xt: Tensor,
    alpha: Tensor,
    one_minus_alpha: Tensor,
    attention_mask: Tensor | None = None,
) -> Tensor:
    """``log p^B``: the prediction reweighted by the marginal at ``x_t`` (note, 3.7).

    ``p^B(v) = p(v) q(x_t | v) / sum_u p(u) q(x_t | u)`` with ``q(x_t | v) =
    alpha_t delta(x_t, v) + (1 - alpha_t) / V`` the marginal of uniform
    diffusion and ``p = exp(log_probs)``. The posterior mixture (A) of
    ``p^B`` (:func:`dlmkit.functional.interpolating.reverse_log_probs`) is
    the plug-in reverse step ``q(x_s | x_t, x_0 = p)`` that UDLM (Schiff et
    al., arXiv:2412.10193v3, eq. 15) and Duo (Sahoo et al.,
    arXiv:2506.10892v3, eq. 5) use, (B) of the note, 3.4. When ``p`` is the
    posterior of the token given the other positions, ``q(x_0^i | x_t^{-i})``,
    ``p^B`` is its posterior given every position, ``q(x_0^i | x_t)``.

    Computed in the log domain as ``log_softmax(log_probs + log q(x_t |
    .))``, so a finite log-probability whose ``exp`` underflows keeps a
    finite result. At ``alpha_t = 0`` the reweighting is constant and
    ``p^B = p``. The tokens other than ``x_t`` keep at most ``(1 -
    alpha_t) / (V alpha_t p(x_t))``, so ``p^B`` concentrates on ``x_t`` as
    ``alpha_t -> 1`` when ``(1 - alpha_t) / (alpha_t p(x_t)) -> 0``: for a
    fixed prediction with ``p(x_t) > 0``, but not for every prediction that
    changes with the time (one with ``p(x_t)`` of order ``1 - alpha_t`` or
    smaller need not concentrate). With ``p(x_t) = 0`` the reweighting is the
    same on every token with mass and ``p^B = p`` for every ``alpha_t < 1``.
    The logarithms of ``alpha_t`` and ``1 - alpha_t`` are taken in the wider
    of their dtype and the prediction's, then converted to the prediction's
    dtype, so a positive float64 value below float32's range does not become
    zero.

    The prediction is checked where it is used, as in
    :func:`~dlmkit.functional.interpolating.reverse_log_probs` (normalized,
    no NaN; the note, 3.6). Ignored positions get the point mass on ``x_t``
    (``0`` at ``x_t``, ``-inf`` elsewhere). Gradients flow to ``log_probs``.

    Args:
        log_probs: Predicted log-probabilities ``[B, L, V]``, float32 or
            float64.
        xt: Tokens at time ``t``, ``[B, L]`` long, in ``[0, V)``.
        alpha: ``alpha_t``, a single value or one per row, in ``[0, 1]``.
        one_minus_alpha: ``1 - alpha_t`` from the schedule, the same kind, in
            ``(0, 1]`` (``t > 0``).
        attention_mask: ``[B, L]`` bool, or ``None`` (all valid).

    Returns:
        ``[B, L, V]`` in the dtype of ``log_probs``.

    Raises:
        TypeError: For an argument of the wrong type (a Python number as a
            time included).
        ValueError: For a shape, device, dtype or value outside the contract,
            or a prediction that is not normalized where it is used.
    """
    log_probs, xt, alpha, one_minus_alpha, valid = _plug_in_inputs(
        log_probs, xt, alpha, one_minus_alpha, attention_mask
    )
    size, dtype = log_probs.shape[-1], log_probs.dtype
    with _no_autocast(xt.device):
        # Safe finite inputs at ignored positions, as the functions of
        # interpolating do: their results are replaced at the end, and an
        # invalid row there must not make the gradient NaN.
        log_p = torch.where(valid[..., None], log_probs, 0.0)
        log_q = _log_marginal_at_xt(xt, size, alpha, one_minus_alpha, dtype)
        out = (log_p + log_q).log_softmax(-1)
        return torch.where(valid[..., None], out, _point_mass(xt, size, dtype))


def plug_in_log_score(
    log_probs: Tensor,
    xt: Tensor,
    alpha: Tensor,
    one_minus_alpha: Tensor,
    attention_mask: Tensor | None = None,
) -> Tensor:
    """``log s_y = log xbar_y - log xbar_{x_t}``, the plug-in score (note, 6.12).

    ``xbar = V alpha_t p + (1 - alpha_t)`` with ``p = exp(log_probs)``. This
    is the score UDLM's continuous-time bound uses (Schiff et al.,
    arXiv:2412.10193v3, Appendix C.1, eq. 54): the score entropy of it
    (:func:`~dlmkit.functional.interpolating.score_entropy_from_log_score`)
    is the integrand of UDLM's eq. 18. It equals the score
    :func:`~dlmkit.functional.interpolating.log_score_from_x0` derives from
    :func:`plug_in_log_probs` (the note, 6.12), computed here directly.

    ``log xbar`` is formed as ``logaddexp(log(V alpha_t) + log_probs, log(1
    - alpha_t))``, so every entry is finite for ``1 - alpha_t > 0``, also
    where ``exp(log_probs)`` underflows, and also when ``1 - alpha_t`` is
    below the range of the prediction's dtype (the logarithms of the time
    quantities are taken as in :func:`plug_in_log_probs`). The entry ``x_t``
    is ``0``. Ignored
    positions get the filler of ``log_score_from_x0``, ``0`` at ``x_t`` and
    ``-inf`` elsewhere. The checks are those of :func:`plug_in_log_probs`.
    Gradients flow to ``log_probs``.

    Args:
        log_probs: Predicted log-probabilities ``[B, L, V]``, float32 or
            float64.
        xt: Tokens at time ``t``, ``[B, L]`` long, in ``[0, V)``.
        alpha: ``alpha_t``, a single value or one per row, in ``[0, 1]``.
        one_minus_alpha: ``1 - alpha_t`` from the schedule, the same kind, in
            ``(0, 1]`` (``t > 0``).
        attention_mask: ``[B, L]`` bool, or ``None`` (all valid).

    Returns:
        ``[B, L, V]`` in the dtype of ``log_probs``.

    Raises:
        TypeError: For an argument of the wrong type (a Python number as a
            time included).
        ValueError: For a shape, device, dtype or value outside the contract,
            or a prediction that is not normalized where it is used.
    """
    log_probs, xt, alpha, one_minus_alpha, valid = _plug_in_inputs(
        log_probs, xt, alpha, one_minus_alpha, attention_mask
    )
    size, dtype = log_probs.shape[-1], log_probs.dtype
    with _no_autocast(xt.device):
        # Safe finite inputs at ignored positions (as in plug_in_log_probs).
        log_p = torch.where(valid[..., None], log_probs, 0.0)
        log_scaled = _log_time(alpha, dtype) + math.log(size) + log_p
        log_rest = _log_time(one_minus_alpha, dtype).expand_as(log_p)
        log_xbar = torch.logaddexp(log_scaled, log_rest)
        at_xt = log_xbar.gather(-1, xt[..., None])
        out = log_xbar - at_xt
        same = xt[..., None] == torch.arange(size, device=xt.device)
        out = torch.where(same, 0.0, out)
        return torch.where(valid[..., None], out, _point_mass(xt, size, dtype))
