"""Math of masked (absorbing-state) diffusion, as used by MDLM.

Conventions: tokens ``[B, L]`` long, logits and log-probabilities ``[B, L, V]``.
Per-sequence quantities (``keep_prob``, ``alpha``, ``alpha_prime``) are ``[B]``
and broadcast over the sequence dimension; :func:`mask_tokens` also takes a
``keep_prob`` per position, ``[B, L]``.
"""

import itertools
from typing import Literal, cast

import torch
from torch import Tensor

from dlmkit._time_shapes import (
    PER_ROW_KINDS,
    against,
    layout_of,
    read_elementwise,
    read_times,
)
from dlmkit.functional._categorical import (
    RACE_DTYPES,
    check_race_rows,
    sample_exponential_race,
)
from dlmkit.functional._categorical import (
    sample_categorical as _sample_categorical,
)

__all__ = [
    "CONFIDENCE_RULES",
    "REMASKING_SCHEDULES",
    "all_mask_conditioned_mask_probability",
    "ancestral_step",
    "argmax_unmask",
    "cart_weight",
    "confidence_unmask_step",
    "loop_alpha",
    "mask_tokens",
    "masked_nll",
    "mdlm_weight",
    "remask_probability",
    "remasking_step",
    "remasking_unmask_probability",
    "reveal_counts",
    "subs_log_probs",
    "unmask_probability",
]

CONFIDENCE_RULES = ("max_probability", "margin")
"""The rules :func:`confidence_unmask_step` ranks masked positions by."""


def mask_tokens(
    x0: Tensor,
    keep_prob: Tensor,
    mask_token_id: int,
    *,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Mask each token independently with probability ``1 - keep_prob``.

    Args:
        x0: Clean tokens, ``[B, L]``.
        keep_prob: Probability of keeping a token, a tensor: a single value
            (one element, such as ``torch.tensor(0.5)``), one per row or one
            per position, read by the time-shape rule
            (``docs/concepts/attention-structure.md``, "The shape of a
            time"). The uniform draws are the same whatever the kind, so a
            ``[B, L]`` probability that is constant along each row gives the
            same tokens as the ``[B]`` one.
        mask_token_id: Id of the mask token.
        generator: Random number generator.

    Returns:
        Corrupted tokens ``x_t``, ``[B, L]``.

    Raises:
        TypeError: If ``keep_prob`` is not a tensor (a Python number
            included).
        ValueError: If ``keep_prob`` has another shape.
    """
    _, read = read_times({"keep_prob": keep_prob}, *layout_of(x0))
    keep_prob = against(read["keep_prob"], x0)
    u = torch.rand(x0.shape, generator=generator, device=x0.device)
    keep = u < keep_prob
    return torch.where(keep, x0, mask_token_id)


def all_mask_conditioned_mask_probability(
    one_minus_alpha_t: Tensor, one_minus_alpha_one: Tensor | float
) -> Tensor:
    """The mask probability at time ``t`` of the absorbing process conditioned
    on every position being masked at ``t = 1``.

    For absorbing diffusion with independent positions, ``P(x_t^i = m) = 1 -
    alpha(t)`` and a mask is never undone, so conditioning on ``x_1^i = m``
    gives (``docs/discrete-diffusion.md``, "The bound conditioned on the
    all-mask end")

        P(x_t^i = m | x_1^i = m) = (1 - alpha(t)) / (1 - alpha(1)),

    with the positions still independent. It is the mask probability ``1 -
    alpha~(t)`` of the absorbing process with the schedule ``alpha~(t) =
    (alpha(t) - alpha(1)) / (1 - alpha(1))``, which has ``alpha~(1) = 0``.
    With ``alpha(1) = 0`` it is ``1 - alpha(t)`` itself (a division by one,
    exact).

    The result is computed as the quotient of the two arguments, which
    should be the schedule's ``one_minus_alpha`` values: no difference with
    one is formed, so a small probability (``t`` near 0) keeps its relative
    precision. It is clamped to ``[0, 1]``, against a schedule whose rounding
    puts ``1 - alpha(t)`` slightly outside ``[0, 1 - alpha(1)]``.

    Args:
        one_minus_alpha_t: ``1 - alpha(t)``, any shape.
        one_minus_alpha_one: ``1 - alpha(1)``, a tensor that broadcasts
            against ``one_minus_alpha_t`` (the dtypes are promoted as usual)
            or a Python number (taken in the dtype of ``one_minus_alpha_t``);
            every entry finite and positive.

    Returns:
        The probability, of the broadcast shape and the promoted dtype.

    Raises:
        ValueError: If an entry of ``one_minus_alpha_one`` is not finite and
            positive (``alpha(1) = 1`` masks nothing at ``t = 1``, so there
            is nothing to condition on).
    """
    if isinstance(one_minus_alpha_one, Tensor):
        rest_one = one_minus_alpha_one.to(device=one_minus_alpha_t.device)
    else:
        # A Python number takes the numerator's floating dtype, as in ordinary
        # arithmetic with a tensor (the default dtype would round a float64
        # quotient to float32 and could underflow a tiny denominator to 0).
        dtype = (
            one_minus_alpha_t.dtype
            if one_minus_alpha_t.is_floating_point()
            else torch.get_default_dtype()
        )
        rest_one = torch.tensor(
            float(one_minus_alpha_one), dtype=dtype, device=one_minus_alpha_t.device
        )
    if not bool((torch.isfinite(rest_one) & (rest_one > 0)).all()):
        raise ValueError(
            "one_minus_alpha_one must be finite and positive, got "
            f"{rest_one.tolist()!r}: with alpha(1) = 1 no position is masked at "
            "t = 1"
        )
    return (one_minus_alpha_t / rest_one).clamp(0.0, 1.0)


def subs_log_probs(logits: Tensor, xt: Tensor, mask_token_id: int) -> Tensor:
    """Apply the SUBS parameterization to denoiser logits.

    The mask token gets probability zero, and positions that are not masked in
    ``xt`` put probability one on their current token. Computed in float32 so that
    half-precision logits do not overflow.

    Memory: besides the logits, the call holds at most two float32 tensors of
    the logits' shape ``[B, L, V]`` and a boolean one: the result, the
    log-softmax and the mask of the positions set to probability one. With
    gradients enabled, autograd keeps the log-softmax and the mask until the
    backward pass. In units of one float32 ``[B, L, V]`` tensor, that is a
    peak of 2.25 during the call and, with gradients, 2.25 held after it,
    whatever the logits' dtype; for half-precision logits it is 4.5 times the
    memory of the logits. (Measured on CUDA with
    ``torch.cuda.max_memory_allocated``; dlmkit 0.1.0 peaked at 4.)

    Args:
        logits: Denoiser logits, ``[B, L, V]``. Must be finite; ``nan`` or
            infinite entries can make the log-probabilities ``nan``.
        xt: Corrupted tokens, ``[B, L]``.
        mask_token_id: Id of the mask token.

    Returns:
        Log-probabilities over clean tokens, ``[B, L, V]`` float32.
    """
    filled = logits.float().index_fill(
        -1, torch.tensor([mask_token_id], device=logits.device), -torch.inf
    )
    log_probs = filled.log_softmax(dim=-1)
    del filled  # free it before the result is allocated
    is_masked = xt == mask_token_id
    # The current token of each unmasked position; masked positions get -1,
    # which matches no token.
    current = xt.masked_fill(is_masked, -1).unsqueeze(-1) == torch.arange(
        logits.shape[-1], device=logits.device
    )
    out = log_probs.masked_fill(~is_masked.unsqueeze(-1), -torch.inf)
    return out.masked_fill_(current, 0.0)


def mdlm_weight(alpha: Tensor, alpha_prime: Tensor) -> Tensor:
    """MDLM loss weight ``-alpha' / (1 - alpha)``, entry by entry.

    ``alpha`` and ``alpha_prime`` are read by the time-shape rule
    (``docs/concepts/attention-structure.md``, "The shape of a time"): each
    is a single value, one per row or one per position, and those that are
    not single are of the same kind (else ``ValueError``). The result has the
    normalised shape (``[]``, ``[B]`` or ``[B, L]``).

    The caller must ensure ``alpha < 1`` (i.e. ``t > 0``); at ``alpha = 1`` the
    division by ``1 - alpha`` is undefined.
    """
    read = read_elementwise(
        {"alpha": alpha, "alpha_prime": alpha_prime}, function="mdlm_weight"
    )
    return -read["alpha_prime"] / (1 - read["alpha"])  # ty: ignore[invalid-explicit-return] - a Python number in, a Python number out, as before


def masked_nll(
    log_probs: Tensor,
    x0: Tensor,
    xt: Tensor,
    mask_token_id: int,
    attention_mask: Tensor | None = None,
    *,
    weight: Tensor | None = None,
) -> Tensor:
    """Negative log-likelihood of ``x0`` summed over masked positions.

    Args:
        log_probs: Log-probabilities over clean tokens, ``[B, L, V]``.
        x0: Clean tokens, ``[B, L]``.
        xt: Corrupted tokens, ``[B, L]``; only positions masked here count.
        mask_token_id: Id of the mask token.
        attention_mask: ``[B, L]`` bool; positions where it is False are ignored.
        weight: ``[B, L]`` weight of each position, multiplied into its
            negative log-likelihood before the sum (such as
            :func:`cart_weight`); a position of weight 0 contributes 0, even
            with an infinite NLL. ``None`` sums them unweighted.

    Returns:
        ``-sum log p(x0)`` (times ``weight``) over masked, valid positions,
        ``[B]``. Zero for a sequence with no such position.
    """
    nll = -log_probs.gather(-1, x0.unsqueeze(-1)).squeeze(-1)
    counted = xt == mask_token_id
    if attention_mask is not None:
        counted = counted & attention_mask
    if weight is None:
        # where (not multiplication) keeps inf at ignored positions out of the sum.
        return torch.where(counted, nll, 0.0).sum(dim=-1)
    # Positions are selected before the weight is applied, and positions of
    # weight 0 are left out, so that an infinite NLL there gives neither a
    # NaN (0 * inf) in the sum nor in its gradient.
    counted = counted & (weight != 0)
    return (torch.where(counted, nll, 0.0) * weight).sum(dim=-1)


def cart_weight(clean: Tensor, p: float) -> Tensor:
    """Dream's context-adaptive token weight (CART), at every position.

    Ye et al. (2025), "Dream 7B: Diffusion Large Language Models",
    arXiv:2508.15487, section 4.2, equation 5:

        w(n) = 1/2 sum_i 1[x_t^i is clean] Geo(p, |n - i| - 1),
        Geo(p, k) = p (1 - p)^k  (k >= 0),

    so each clean token gives half of a geometric distribution to each side,
    starting at its neighbours, and a position's own token does not count.
    The time does not enter. Equation 4 uses ``w(n)`` at the masked
    positions in place of the time weight.

    The weights by distance form an ``[L, L]`` matrix, computed in float64
    and rounded once to float32; the sum over ``i`` is a float32 product with
    it, with autocast disabled (an enclosing lower-precision autocast does not
    apply). Each call builds the matrix once: ``O(L^2)`` memory (a few
    float64 ``[L, L]`` temporaries and the float32 matrix, about 32 MB per
    float64 matrix at ``L = 2048``, the length of Dream's SFT example, and
    four times that at ``L = 4096``) and ``O(B L^2)`` time for the product.

    Args:
        clean: ``[B, L]`` bool, True at the clean positions that count as
            context (for the loss, the valid positions not masked in
            ``x_t``).
        p: The sharpness of the geometric distribution, in ``(0, 1]``.

    Returns:
        ``[B, L]`` float32, ``w(n)`` at every position.

    Raises:
        ValueError: If ``p`` is not in ``(0, 1]``.
    """
    if not 0 < p <= 1:
        raise ValueError(f"p must be in (0, 1], got {p!r}")
    # Distances are integers, exact in float64.
    positions = torch.arange(clean.shape[-1], dtype=torch.float64, device=clean.device)
    distance = (positions[:, None] - positions[None, :]).abs()
    # The clamp keeps the unused diagonal finite (0^-1 at p = 1).
    by_distance = 0.5 * p * (1 - p) ** (distance - 1).clamp(min=0)
    kernel = torch.where(distance > 0, by_distance, 0.0).float()
    with torch.autocast(device_type=clean.device.type, enabled=False):
        return clean.float() @ kernel


def unmask_probability(alpha_s: Tensor, alpha_t: Tensor) -> Tensor:
    """Probability that a token masked at time ``t`` is unmasked by time ``s < t``.

    Entry by entry; ``alpha_s`` and ``alpha_t`` are read by the time-shape
    rule (``docs/concepts/attention-structure.md``, "The shape of a time";
    the same kind unless single, else ``ValueError``), and the result has the
    normalised shape.

    Equals ``(alpha_s - alpha_t) / (1 - alpha_t)``. The caller must ensure
    ``alpha_t < 1`` (i.e. ``t > 0``); at ``alpha_t = 1`` the division by
    ``1 - alpha_t`` is undefined.
    """
    read = read_elementwise(
        {"alpha_s": alpha_s, "alpha_t": alpha_t}, function="unmask_probability"
    )
    return (read["alpha_s"] - read["alpha_t"]) / (1 - read["alpha_t"])  # ty: ignore[invalid-explicit-return] - a Python number in, a Python number out, as before


def ancestral_step(
    log_probs: Tensor,
    xt: Tensor,
    unmask_prob: Tensor,
    mask_token_id: int,
    *,
    generator: torch.Generator | None = None,
    dtype: torch.dtype | None = None,
) -> Tensor:
    """One reverse step of masked diffusion from time ``t`` to ``s < t``.

    Each masked position is unmasked with probability ``unmask_prob`` (see
    :func:`unmask_probability`); an unmasked position takes a token drawn from
    its predicted distribution. This is ``p(x_s | x_t)`` of MDLM (Sahoo et al.,
    2024) with ``x_0`` replaced by the prediction. Positions that are not masked
    are left unchanged. Positions are treated independently.

    With ``dtype=None`` the tokens are drawn for every position with
    :func:`~dlmkit.functional.sample_categorical` (``torch.multinomial``
    on the probabilities in float32), then one float32 uniform per position
    decides the reveals. With ``dtype`` float32 or float64, ``log_probs`` and
    ``unmask_prob`` are converted to it first; the tokens of the masked
    positions are drawn with
    :func:`~dlmkit.functional.sample_exponential_race` in that dtype
    (the rows of the other positions are not read), then one uniform per
    position in that dtype decides the reveals (``u < unmask_prob``).

    Args:
        log_probs: Predicted log-probabilities over clean tokens, ``[B, L, V]``.
        xt: Tokens at time ``t``, ``[B, L]``.
        unmask_prob: Probability of unmasking a masked position, a tensor,
            ``[B]`` (one per row) or a single value (one element); refused
            per position.
        mask_token_id: Id of the mask token.
        generator: Random number generator.
        dtype: ``None``, ``torch.float32`` or ``torch.float64``: the dtype of
            the draws, as above.

    Returns:
        Tokens at time ``s``, ``[B, L]``.

    Raises:
        TypeError: If ``unmask_prob`` is not a tensor (a Python number
            included).
        ValueError: If ``dtype`` is not one of the values above, if
            ``unmask_prob`` is not one value per row (``[B]``, or a single
            value; a time per position is not taken), or, with a
            ``dtype``, if the prediction of a masked position holds a NaN or
            ``+inf`` or has no finite entry.
    """
    _, read = read_times(
        {"unmask_prob": unmask_prob},
        *layout_of(xt),
        accept=PER_ROW_KINDS,
        function="ancestral_step",
    )
    unmask_prob = read["unmask_prob"]  # 0-dimensional or [B]
    tokens, u = _ancestral_draws(
        log_probs, xt, mask_token_id, generator, dtype, "ancestral_step"
    )
    if dtype is not None:
        unmask_prob = unmask_prob.to(dtype)
    unmask = (xt == mask_token_id) & (u < unmask_prob.unsqueeze(-1))
    return torch.where(unmask, tokens, xt)


def _ancestral_draws(
    log_probs: Tensor,
    xt: Tensor,
    mask_token_id: int,
    generator: torch.Generator | None,
    dtype: torch.dtype | None,
    function: str,
) -> tuple[Tensor, Tensor]:
    """The draws of :func:`ancestral_step`, in its order: the candidate
    tokens ``[B, L]`` (every position for ``dtype`` None, the masked
    positions otherwise, the others holding their current token), then one
    uniform per position ``[B, L]`` (float32 for ``dtype`` None, else in
    ``dtype``)."""
    if dtype is None:
        tokens = _sample_categorical(log_probs, generator=generator)
        u = torch.rand(xt.shape, generator=generator, device=xt.device)
        return tokens, u
    if dtype not in RACE_DTYPES:
        raise ValueError(f"{function} draws in float32 or float64, got dtype {dtype}")
    masked = xt == mask_token_id
    rows = log_probs[masked].to(dtype)
    check_race_rows(rows, f"{function}: the prediction at a masked position")
    tokens = xt.clone()
    if rows.shape[0] > 0:
        tokens[masked] = sample_exponential_race(rows, generator=generator)
    u = torch.rand(xt.shape, generator=generator, device=xt.device, dtype=dtype)
    return tokens, u


REMASKING_SCHEDULES = ("max_capped", "rescaled")
"""The remasking schedules of :func:`remask_probability` (ReMDM section 4.1)."""


def remask_probability(
    alpha_s: Tensor,
    alpha_t: Tensor,
    eta: float,
    schedule: Literal["max_capped", "rescaled"],
) -> Tensor:
    """The probability ``sigma`` of remasking a decoded position in a step
    from ``t`` to ``s < t`` of the remasking posterior (Wang et al., 2025,
    "Remasking Discrete Diffusion Models with Inference-Time Scaling", v4;
    ``docs/discrete-diffusion.md``, section 7.3).

    The posterior is a valid distribution for ``0 <= sigma <= sigma_max``,
    ``sigma_max = min(1, (1 - alpha_s) / alpha_t)`` (the paper's eq. 7),
    taken as 1 where ``alpha_t = 0`` (there eq. 7 is undefined, and every
    ``sigma`` in ``[0, 1]`` gives a valid distribution, as no position is
    decoded under the process). The schedules (section 4.1):

    - ``"max_capped"``: ``min(eta, (1 - alpha_s) / alpha_t)``, that is
      ``min(eta, sigma_max)`` since ``eta <= 1``.
    - ``"rescaled"``: ``eta * sigma_max``; ``eta = 1`` gives the bound
      itself.

    Both lie in ``[0, sigma_max]`` also after rounding (a minimum, or a
    product by a factor in ``[0, 1]``, of a value does not exceed it).

    ``alpha_s`` and ``alpha_t`` are tensors read by the time-shape rule
    (``docs/concepts/attention-structure.md``, "The shape of a time"; the
    same kind unless single, else ``ValueError``), and the result has the
    normalised shape. The caller must ensure ``alpha_t <= alpha_s`` (that
    ``s`` is the earlier time); it is not checked.

    Args:
        alpha_s: ``alpha`` at the next time ``s``.
        alpha_t: ``alpha`` at the current time ``t``.
        eta: ``eta_cap`` or ``eta_rescale``, a number in ``[0, 1]``.
        schedule: ``"max_capped"`` or ``"rescaled"``.

    Raises:
        ValueError: If ``eta`` is not a number in ``[0, 1]`` or ``schedule``
            is not one of the two names.
    """
    if schedule not in REMASKING_SCHEDULES:
        raise ValueError(
            f"schedule must be one of {REMASKING_SCHEDULES}, got {schedule!r}"
        )
    if not 0 <= float(eta) <= 1:
        raise ValueError(f"eta must be in [0, 1], got {eta!r}")
    read = read_elementwise(
        {"alpha_s": alpha_s, "alpha_t": alpha_t}, function="remask_probability"
    )
    sigma_max = _max_remask_probability(
        cast(Tensor, read["alpha_s"]), cast(Tensor, read["alpha_t"])
    )
    if schedule == "max_capped":
        return sigma_max.clamp(max=float(eta))
    return float(eta) * sigma_max


def _max_remask_probability(alpha_s: Tensor, alpha_t: Tensor) -> Tensor:
    """``min(1, (1 - alpha_s) / alpha_t)``, and 1 where ``alpha_t = 0``."""
    alpha_s, alpha_t = torch.broadcast_tensors(alpha_s, alpha_t)
    decoded = alpha_t > 0
    # A safe denominator first, so that no 0/0 is formed where alpha_t = 0.
    ratio = (1 - alpha_s) / torch.where(decoded, alpha_t, torch.ones_like(alpha_t))
    return torch.where(decoded, ratio.clamp(max=1), torch.ones_like(ratio))


def remasking_unmask_probability(
    alpha_s: Tensor, alpha_t: Tensor, sigma: Tensor
) -> Tensor:
    """Probability that a masked position is revealed in a step from ``t`` to
    ``s < t`` of the remasking posterior with remasking probability
    ``sigma``.

    Equals ``(alpha_s - (1 - sigma) alpha_t) / (1 - alpha_t)``, the
    coefficient of ``x`` in the masked branch of the paper's eq. 6
    (``docs/discrete-diffusion.md``, section 7.3). It is computed in that
    order, so with ``sigma = 0`` it equals :func:`unmask_probability` bit
    for bit. With a ``sigma`` in ``[0, sigma_max]`` it is a probability;
    at ``sigma = sigma_max = (1 - alpha_s) / alpha_t <= 1`` it is 1. The
    result is clamped to ``[0, 1]`` against rounding there (a value already
    in the interval is returned as computed).

    The three arguments are tensors read by the time-shape rule (as
    :func:`remask_probability`). The caller must ensure ``alpha_t < 1`` and
    ``alpha_t <= alpha_s``; they are not checked.

    Raises:
        ValueError: If ``sigma`` is outside ``[0, sigma_max]`` (the paper's
            eq. 7) anywhere; it is refused, not clamped, since the posterior
            is not a distribution there. ``sigma_max`` is computed here, as
            :func:`remask_probability` computes it, in the arguments' dtype,
            so a ``sigma`` from that function always passes, while a value
            rounded from the exact bound may exceed it by rounding and be
            refused.
    """
    read = read_elementwise(
        {"alpha_s": alpha_s, "alpha_t": alpha_t, "sigma": sigma},
        function="remasking_unmask_probability",
    )
    a_s, a_t, sig = (
        cast(Tensor, read["alpha_s"]),
        cast(Tensor, read["alpha_t"]),
        cast(Tensor, read["sigma"]),
    )
    bound = _max_remask_probability(a_s, a_t)
    if not bool(((sig >= 0) & (sig <= bound)).all()):
        raise ValueError(
            "sigma must be in [0, sigma_max], sigma_max = min(1, (1 - alpha_s) / "
            f"alpha_t), got sigma {sig!r} with sigma_max {bound!r}"
        )
    return ((a_s - (1 - sig) * a_t) / (1 - a_t)).clamp(0, 1)


def remasking_step(
    log_probs: Tensor,
    xt: Tensor,
    unmask_prob: Tensor,
    remask_prob: Tensor,
    mask_token_id: int,
    *,
    remaskable: Tensor | None = None,
    generator: torch.Generator | None = None,
    dtype: torch.dtype | None = None,
) -> Tensor:
    """One step of the remasking posterior from ``t`` to ``s < t``, with the
    clean token replaced by the prediction (the paper's Algorithm 1;
    ``docs/discrete-diffusion.md``, section 7.3).

    Every masked position is revealed with probability ``unmask_prob`` (see
    :func:`remasking_unmask_probability`) and takes a token drawn from its
    prediction, as in :func:`ancestral_step`; ``remaskable`` does not
    restrict this. A decoded (not masked) position that ``remaskable``
    marks is remasked with probability ``remask_prob`` and otherwise keeps
    its token; a decoded position that it does not mark keeps its token. A
    decoded token is never replaced by another one. No position is both
    revealed and remasked in one step. Positions are treated independently.

    Whether the prediction of a decoded position is read depends on the
    draws, which are :func:`ancestral_step`'s. With ``dtype`` None a token is
    drawn at every position, decoded ones included, and then discarded
    there, so a decoded position's prediction must be a row that
    ``torch.multinomial`` accepts (an all ``-inf`` row makes it fail, as in
    ``ancestral_step``); its value does not change the result. With a
    ``dtype``, only the masked positions' predictions are read.

    The draws are those of :func:`ancestral_step`, in the same order and of
    the same amount: the candidate tokens, then one uniform ``u`` per
    position, which decides both a reveal (``u < unmask_prob``) and a
    remasking (``u < remask_prob``). So with ``remask_prob`` 0 the result,
    and the generator's state after it, are those of ``ancestral_step``
    bit for bit, for each ``dtype``.

    Args:
        log_probs: Predicted log-probabilities over clean tokens, ``[B, L, V]``.
        xt: Tokens at time ``t``, ``[B, L]``.
        unmask_prob: Probability of revealing a masked position, a tensor,
            ``[B]`` (one per row) or a single value.
        remask_prob: Probability of remasking a decoded position that
            ``remaskable`` marks, a tensor, ``[B]`` or a single value.
        mask_token_id: Id of the mask token.
        remaskable: ``[B, L]`` bool, the decoded positions that may be
            remasked; ``None`` for every decoded position. Its value at a
            masked position is not read. A sampler passes the positions it
            generates, so that the decoded tokens it was given (a prompt)
            are never remasked.
        generator: Random number generator.
        dtype: ``None``, ``torch.float32`` or ``torch.float64``: the dtype
            of the draws, as for :func:`ancestral_step`.

    Returns:
        Tokens at time ``s``, ``[B, L]``.

    Raises:
        TypeError: If a probability is not a tensor.
        ValueError: As :func:`ancestral_step` (the dtype, the predictions at
            masked positions), or if a probability is not one value per row
            or a single value.
    """
    _, read = read_times(
        {"unmask_prob": unmask_prob, "remask_prob": remask_prob},
        *layout_of(xt),
        accept=PER_ROW_KINDS,
        function="remasking_step",
    )
    unmask_prob, remask_prob = read["unmask_prob"], read["remask_prob"]
    tokens, u = _ancestral_draws(
        log_probs, xt, mask_token_id, generator, dtype, "remasking_step"
    )
    if dtype is not None:
        unmask_prob, remask_prob = unmask_prob.to(dtype), remask_prob.to(dtype)
    masked = xt == mask_token_id
    decoded = ~masked if remaskable is None else ~masked & remaskable
    unmask = masked & (u < unmask_prob.unsqueeze(-1))
    remask = decoded & (u < remask_prob.unsqueeze(-1))
    out = torch.where(unmask, tokens, xt)
    return out.masked_fill(remask, mask_token_id)


def loop_alpha(
    times: Tensor,
    *,
    t_on: float,
    t_off: float,
    alpha_on: float,
    alpha_one: float,
) -> Tensor:
    """``alpha`` at grid times under the loop strategy of the remasking
    posterior (the paper's section 4.2 and Algorithm 3;
    ``docs/discrete-diffusion.md``, section 7.3).

    The piecewise-linear function of the grid time ``tau`` through ``(1,
    alpha_one)``, ``(t_on, alpha_on)``, ``(t_off, alpha_on)`` and ``(0, 1)``:

    - ``tau > t_on`` (before the loop): ``alpha_on + (alpha_one - alpha_on)
      (tau - t_on) / (1 - t_on)``;
    - ``t_off <= tau <= t_on`` (the loop): ``alpha_on``, held constant;
    - ``tau < t_off`` (after the loop): ``1 - (1 - alpha_on) tau / t_off``.

    It is continuous, non-increasing in ``tau``, ``alpha_one`` at ``tau = 1``
    and 1 at ``tau = 0``. In floating point these two ends and the held level
    are returned as the given values rounded to the dtype of ``times``. The
    values before the loop are clamped to ``[alpha_one, alpha_on]`` and those
    after it to ``[alpha_on, 1]`` (``alpha_on`` rounded to that dtype), and
    each segment is computed with operations that rounding keeps monotone,
    so the result is non-increasing in ``tau`` also in floating point,
    across the loop's boundaries included. ``alpha_one`` is the schedule's
    ``alpha(1)`` (the all-mask end; ``eps`` for
    ``LogLinearInterpolatingSchedule(eps)``).
    Under a log-linear schedule, ``alpha`` is linear in its time, so this is
    the paper's Algorithm 3: the schedule's time rescaled linearly before
    and after the loop, and held during it, with ``1 - t_on`` and ``t_on -
    t_off`` the fractions of the grid spent before and in the loop (the
    paper's ``n_phase1 / T`` and ``n_phase2 / T``) and the loop level given
    as ``alpha_on``.

    Args:
        times: Grid times, a floating-point tensor of any shape. They must
            lie in ``[0, 1]``; this is not checked.
        t_on: Grid time at which the loop starts, ``t_off < t_on < 1``.
        t_off: Grid time at which the loop ends, ``0 < t_off``.
        alpha_on: ``alpha`` held during the loop, ``alpha_one < alpha_on <
            1``.
        alpha_one: ``alpha`` at ``tau = 1``, in ``[0, alpha_on)``.

    Returns:
        ``alpha``, of the shape and dtype of ``times``.

    Raises:
        TypeError: If ``times`` is not a floating-point tensor (integer
            times would be truncated).
        ValueError: If the settings break the ranges above.
    """
    if not 0 < t_off < t_on < 1:
        raise ValueError(
            f"need 0 < t_off < t_on < 1, got t_on={t_on!r}, t_off={t_off!r}"
        )
    if not 0 < alpha_on < 1:
        raise ValueError(f"alpha_on must be in (0, 1), got {alpha_on!r}")
    if not 0 <= alpha_one < alpha_on:
        raise ValueError(
            f"alpha_one must be in [0, alpha_on), got alpha_one={alpha_one!r} with "
            f"alpha_on={alpha_on!r}"
        )
    if not isinstance(times, Tensor) or not times.is_floating_point():
        raise TypeError(f"times must be a floating-point tensor, got {times!r}")
    # Each side is clamped against the held level, so that rounding never
    # puts a time before the loop above alpha_on or one after it below.
    before = alpha_on + (alpha_one - alpha_on) * (times - t_on) / (1 - t_on)
    before = before.clamp(min=alpha_one, max=alpha_on)
    after = (1 - (1 - alpha_on) * times / t_off).clamp(min=alpha_on, max=1)
    held = torch.full_like(times, alpha_on)
    alpha = torch.where(times > t_on, before, torch.where(times < t_off, after, held))
    alpha = alpha.where(times != 1, torch.full_like(times, alpha_one))
    return alpha.where(times != 0, torch.ones_like(times))


def argmax_unmask(log_probs: Tensor, xt: Tensor, mask_token_id: int) -> Tensor:
    """Fill every masked position with the most probable token of its prediction.

    The final step of MDLM's reference sampler (Sahoo et al., 2024): after the
    last grid step, the positions still masked take the argmax of one more
    prediction. Here the mask token itself is never chosen (its entry is left
    out of the argmax), equal values go to the lowest index, and positions
    that are not masked are left unchanged whatever their prediction. The
    argmax is taken in the dtype of ``log_probs``.

    Args:
        log_probs: Predicted log-probabilities (or any log-weights) over clean
            tokens, ``[B, L, V]``.
        xt: Tokens, ``[B, L]``.
        mask_token_id: Id of the mask token.

    Returns:
        Tokens without the mask token, ``[B, L]``, where every masked position
        was resolved.

    Raises:
        ValueError: If the prediction of a masked position holds a NaN or
            ``+inf``, or has no finite entry other than the mask token's.
    """
    masked = xt == mask_token_id
    rows = log_probs[masked]
    if rows.shape[0] == 0:
        return xt.clone()
    rows = rows.index_fill(
        -1, torch.tensor([mask_token_id], device=rows.device), -torch.inf
    )
    bad = (torch.isnan(rows) | torch.isposinf(rows)).any(-1)
    empty = torch.isneginf(rows).all(-1)
    invalid = bad | empty
    if bool(invalid.any()):
        i = int(invalid.nonzero()[0, 0])
        position = tuple(int(v) for v in masked.nonzero()[i].tolist())
        reason = (
            "holds NaN or +inf"
            if bool(bad[i])
            else "has no finite entry other than the mask token's"
        )
        raise ValueError(
            f"argmax_unmask: the prediction at masked position {position} {reason}"
        )
    best = rows.amax(dim=-1, keepdim=True)
    size = rows.shape[-1]
    index = torch.arange(size, device=rows.device)
    out = xt.clone()
    out[masked] = torch.where(rows == best, index, size).amin(dim=-1)
    return out


def reveal_counts(num_positions: int, num_steps: int) -> list[int]:
    """Split ``num_positions`` reveals as evenly as possible over the steps.

    Step ``k`` (1-based) brings the total number revealed to
    ``floor(k * num_positions / num_steps)``. Steps that would reveal nothing
    are dropped, so the result has ``min(num_steps, num_positions)`` positive
    entries summing to ``num_positions``.
    """
    if num_positions < 1 or num_steps < 1:
        raise ValueError(
            "num_positions and num_steps must be positive, "
            f"got {num_positions} and {num_steps}"
        )
    totals = [k * num_positions // num_steps for k in range(num_steps + 1)]
    counts = [after - before for before, after in itertools.pairwise(totals)]
    return [count for count in counts if count > 0]


def confidence_unmask_step(
    log_probs: Tensor,
    xt: Tensor,
    num_reveal: int,
    mask_token_id: int,
    *,
    generator: torch.Generator | None = None,
    confidence: Literal["max_probability", "margin"] = "max_probability",
) -> Tensor:
    """Reveal the ``num_reveal`` most confident masked positions of each sequence.

    The confidence of a masked position is a function of its predicted
    distribution only, not of the token drawn, so the choice of positions does
    not bias the tokens:

    - ``"max_probability"``: the largest probability (the "top probability"
      of Kim et al., 2025, "Train for the Worst, Plan for the Best", section
      4.1).
    - ``"margin"``: the largest probability minus the second largest (their
      "top probability margin"), which ranks a position split between two
      tokens as uncertain however large the two probabilities are.

    Probabilities are compared in float32. Each revealed position takes a token
    drawn from its distribution (the same draw whatever the rule). Ties are
    broken by ``torch.topk``.

    Args:
        log_probs: Predicted log-probabilities over clean tokens, ``[B, L, V]``.
        xt: Current tokens, ``[B, L]``; every sequence must have at least
            ``num_reveal`` masked positions.
        num_reveal: Number of positions to reveal in each sequence.
        mask_token_id: Id of the mask token.
        generator: Random number generator.
        confidence: The rule that ranks the masked positions.

    Returns:
        Tokens with ``num_reveal`` more positions revealed, ``[B, L]``.

    Raises:
        ValueError: If ``confidence`` is not one of the two rules.
    """
    if confidence not in CONFIDENCE_RULES:
        raise ValueError(
            f"confidence must be one of {CONFIDENCE_RULES}, got {confidence!r}"
        )
    is_masked = xt == mask_token_id
    if confidence == "max_probability":
        score = log_probs.float().amax(dim=-1)
    else:
        top = log_probs.float().exp().topk(2, dim=-1).values
        score = top[..., 0] - top[..., 1]
    score = score.masked_fill(~is_masked, -torch.inf)
    chosen = score.topk(num_reveal, dim=-1).indices
    reveal = torch.zeros_like(is_masked).scatter(-1, chosen, True) & is_masked
    tokens = _sample_categorical(log_probs, generator=generator)
    return torch.where(reveal, tokens, xt)
