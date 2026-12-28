"""A Monte Carlo upper bound on the negative log-likelihood of masked diffusion."""

import dataclasses
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, cast

import torch
from torch import Tensor, nn

from dlmkit.evaluation.metrics.perplexity import perplexity
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.block import (
    block_diffusion_structure,
    block_ids,
    block_masked_nll,
)
from dlmkit.functional.masked import (
    all_mask_conditioned_mask_probability,
    mask_tokens,
    masked_nll,
)
from dlmkit.parameterizations.base import Parameterization
from dlmkit.processes.base import GenerativeProcess
from dlmkit.processes.masked import MaskedDiffusion
from dlmkit.protocols import (
    HasMaskingSchedule,
    check_capabilities,
    check_required_structure,
    requires_structure,
    satisfies,
    unsatisfied,
)
from dlmkit.schedules.interpolating import InterpolatingSchedule
from dlmkit.types import DiffusionState, Prediction

if TYPE_CHECKING:
    from dlmkit.methods.method import DiffusionMethod

ALPHA_TOLERANCE = 1e-12
"""The absolute tolerance of the check ``alpha(0) = 1``, evaluated in float64.
``alpha(1)`` is taken as it is: exactly 0 gives the unconditioned estimator,
any value in ``(0, 1)`` the one conditioned on the all-mask end."""

ESTIMAND = {
    "generative_model": "all-mask start at t = 1, continuous-time ancestral "
    "reverse process of the model's schedule",
    "variational_process": "the forward process conditioned on every "
    "position masked at t = 1",
    "time": "continuous",
    "network_time": "the model's own time t",
}
"""What :func:`masked_diffusion_nelbo` estimates, as the task
``MaskedLikelihoodBound`` records it (with ``t_min``, the counts and, among
the metrics, ``alpha_one``)."""


class _BoundModel(Protocol):
    @property
    def process(self) -> GenerativeProcess: ...

    @property
    def parameterization(self) -> Parameterization: ...

    @property
    def representation(self) -> nn.Module | None: ...

    def predict(self, state: DiffusionState) -> Prediction: ...


@dataclass(frozen=True)
class LikelihoodBound:
    """What :func:`masked_diffusion_nelbo` returns.

    Attributes:
        value: The estimate, in nats per target token: the mean of
            ``replicates``. With ``t_min = 0`` the expectation of the ideal
            estimator (exact arithmetic; see :func:`masked_diffusion_nelbo`
            for the implementation's rounding) is the negative evidence lower
            bound of the all-mask-start,
            continuous-time ancestral model (see
            :func:`masked_diffusion_nelbo`), an upper bound on that model's
            negative log-likelihood of the targets given the context (read it
            as :attr:`nelbo`); with ``t_min > 0`` it is the truncated
            integral, which is not a bound. ``inf`` when a draw met a
            prediction that gives a masked target probability zero (see
            :func:`masked_diffusion_nelbo`).
        standard_error: The sample standard deviation of ``replicates`` over
            ``sqrt(R)`` (``nan`` for one replicate). See
            :func:`masked_diffusion_nelbo` for what it does and does not
            guarantee.
        replicates: ``[R]`` float64, the estimate of each independent
            stratified replicate, in nats per target token.
        sequence_nll: ``[R, B]`` float64, each replicate's estimate of each
            sequence's bound, in nats (summed over its target tokens).
        per_sequence: ``[B]`` float64, each sequence's estimate in nats per
            target token of the sequence, averaged over the replicates.
        tokens_per_sequence: ``[B]`` int64, the target tokens of each row.
        num_tokens: The target tokens of the batch.
        num_time_samples: The strata (time draws) per replicate (per
            sequence, or per sequence and block with ``block_size``).
        t_min: The lower cut-off of the times (0 for the bound).
        block_size: The block size of the block-diffusion bound, or ``None``
            for the masked-diffusion bound over whole sequences.
        alpha_one: ``alpha(1)`` of the model's schedule, in float64: 0 for
            the unconditioned estimator, positive when the masks were drawn
            from the process conditioned on the all-mask end.
    """

    value: float
    standard_error: float
    replicates: Tensor
    sequence_nll: Tensor
    per_sequence: Tensor
    tokens_per_sequence: Tensor
    num_tokens: int
    num_time_samples: int
    t_min: float
    block_size: int | None = None
    alpha_one: float = 0.0

    @property
    def is_bound(self) -> bool:
        """Whether the estimate is of the bound (``t_min = 0``)."""
        return self.t_min == 0.0

    def _bound(self, name: str) -> None:
        if not self.is_bound:
            raise ValueError(
                f"with t_min = {self.t_min} the estimate is a truncated integral, "
                f"not a bound: {name} is not defined (read value)"
            )

    @property
    def nelbo(self) -> float:
        """The bound's estimate (``t_min = 0`` only)."""
        self._bound("nelbo")
        return self.value

    @property
    def bits_per_token(self) -> float:
        """``value / ln 2``."""
        return self.value / math.log(2)

    @property
    def perplexity_bound(self) -> float:
        """``exp(nelbo)`` (``t_min = 0`` only); ``inf`` on overflow. For the
        ideal estimator (exact arithmetic), whose expectation is the bound,
        Jensen's inequality makes it an upper bound on the perplexity in
        expectation; for the finite-precision implementation this is not
        established (see :func:`masked_diffusion_nelbo`)."""
        self._bound("perplexity_bound")
        return perplexity(self.value)

    def to_dict(self) -> dict[str, float | int]:
        """The scalars, for an evaluation record. With ``t_min > 0`` the
        names say ``truncated`` and there is no perplexity bound. With a
        block size, it is recorded as ``block_size``. ``alpha_one`` is
        always recorded."""
        common: dict[str, float | int] = {
            "alpha_one": self.alpha_one,
            "num_replicates": int(self.replicates.numel()),
            "num_time_samples": self.num_time_samples,
            "num_tokens": self.num_tokens,
            "t_min": self.t_min,
        }
        if self.block_size is not None:
            common["block_size"] = self.block_size
        if not self.is_bound:
            return {
                "truncated_nelbo": self.value,
                "truncated_nelbo_standard_error": self.standard_error,
                "truncated_bits_per_token": self.bits_per_token,
                **common,
            }
        return {
            "nelbo": self.value,
            "nelbo_standard_error": self.standard_error,
            "bits_per_token": self.bits_per_token,
            "perplexity_bound": self.perplexity_bound,
            **common,
        }


_BLOCK_BOUND = type(
    "the block-diffusion likelihood bound",
    (),
    {
        "requires_network": (
            "attention_structure",
            "position_ids",
            "positionwise_time",
        ),
        "requires_process": ("positionwise_time",),
    },
)()
"""What the block-diffusion bound requires of the network and the process,
declared as an objective declares it, for ``check_capabilities`` (it predicts
on the two-stream input of ``BlockDiffusionObjective``)."""


def _block_size(value: object) -> int | None:
    return None if value is None else _positive_int("block_size", value)


def check_masked_bound(
    model: nn.Module,
    *,
    method: "DiffusionMethod | None" = None,
    block_size: int | None = None,
) -> HasMaskingSchedule:
    """Check that :func:`masked_diffusion_nelbo` applies to ``model`` with
    ``method``.

    The bound's formula (``docs/discrete-diffusion.md``, 6.5, 6.7 and "The
    bound conditioned on the all-mask end") needs, and this checks in order:

    1. An absorbing (masked) process (``HasMaskingSchedule``) that is
       ``MaskedDiffusion`` or a subclass of it, whose prior is all masks
       (``sample_prior``). ``HasMaskingSchedule`` names a mask token and a
       schedule but does not promise how positions are masked; the bound is
       derived for each position masked independently with probability ``1 -
       alpha(t)``, which ``MaskedDiffusion.corrupt`` does. A subclass must
       keep that forward process (its ``corrupt`` is not inspected); any
       other process is refused.
    2. A model of tokens, without a representation.
    3. A parameterization that provides ``log_probs`` (score parameterizations,
       which provide ``log_score``, are refused here, whatever their
       schedule and time input).
    4. A schedule with the derivative the estimator uses (``alpha_prime`` and
       ``one_minus_alpha``, as ``InterpolatingSchedule`` has them).
    5. ``alpha(0) = 1`` within :data:`ALPHA_TOLERANCE` (float64): the latent at
       ``t = 0`` is the data, so no reconstruction term is left out.
    6. ``alpha(1)`` in ``[0, 1)`` and ``one_minus_alpha(1)`` finite and
       positive (float64). With ``alpha(1) = 0`` every token is masked at ``t
       = 1`` and the prior term of the all-mask prior is zero. With
       ``alpha(1) > 0`` the standard bound's prior term is infinite, and the
       estimator uses the forward process conditioned on every position
       being masked at ``t = 1`` instead, whose prior term is zero.
       ``alpha(1) = 1`` masks nothing at ``t = 1`` and is refused.
    7. Without ``block_size``: a current objective that requires no
       attention structure (:func:`dlmkit.protocols.check_required_structure`):
       the estimator then predicts on states without one, so for a model
       whose objective reads the predictions under one (block diffusion) it
       would bound another model; pass ``block_size`` for such a model. With
       ``block_size``: a network that declares ``"attention_structure"``,
       ``"position_ids"`` and ``"positionwise_time"`` and a process that
       declares ``"positionwise_time"``
       (:func:`dlmkit.protocols.check_capabilities`), as
       ``BlockDiffusionObjective`` requires: the estimator predicts on its
       two-stream input, one time per block. (Whether blocks smaller than
       the sequence suit the model's objective depends on the length, and is
       checked by :func:`masked_diffusion_nelbo`.) That input's clean half
       is block-causal, so a model whose current objective is a
       ``BlockDiffusionObjective`` with ``clean_stream="causal"`` is
       refused.

    Not checked, and assumed: ``alpha`` is differentiable and non-increasing
    on ``[0, 1]`` with ``alpha_prime`` its derivative (it cannot be verified
    exactly from samples of the function). Any schedule class meeting these
    is accepted, subclasses included: in the library, every
    ``LogLinearInterpolatingSchedule`` (the MDLM preset's ``eps = 1e-3``
    included, and ``eps = 0`` of the LLaDA and Dream presets). Refused:
    uniform and Gaussian diffusion, ELF, and log-score parameterizations
    (SEDD).

    Args:
        model: The model, as :func:`masked_diffusion_nelbo` takes it.
        method: The method, as :func:`masked_diffusion_nelbo` takes it.
        block_size: The block size of the block-diffusion bound, or ``None``.

    Returns:
        The method's process.

    Raises:
        IncompatibleComponentsError: If the model and the method do not fit,
            or naming the first violated assumption.
        TypeError: If ``block_size`` is not an integer; for the model and the
            method, as :func:`masked_diffusion_nelbo`.
        ValueError: If ``block_size`` is below 1.
    """
    from dlmkit.methods._entry import bind_for

    return _check_masked_bound(
        bind_for(model, method, entry="check_masked_bound"), block_size=block_size
    )


def _check_masked_bound(
    model: object, *, block_size: int | None = None
) -> HasMaskingSchedule:
    """:func:`check_masked_bound` for a model bound to its method, or one made
    by hand."""
    block_size = _block_size(block_size)
    process = getattr(model, "process", None)
    if not satisfies(process, HasMaskingSchedule):
        missing = "; ".join(unsatisfied(process, HasMaskingSchedule))
        raise IncompatibleComponentsError(
            "the masked-diffusion likelihood bound needs an absorbing (masked) "
            f"process: {type(process).__name__} lacks HasMaskingSchedule ({missing})"
        )
    if not isinstance(process, MaskedDiffusion):
        raise IncompatibleComponentsError(
            "the masked-diffusion likelihood bound is derived for each position "
            "masked independently with probability 1 - alpha(t), as MaskedDiffusion "
            f"masks; {type(process).__name__} is not MaskedDiffusion or a subclass, "
            "and HasMaskingSchedule does not promise how a process masks. Derive "
            "the process from MaskedDiffusion, keeping its forward process (each "
            "position masked independently with probability 1 - alpha(t))"
        )
    if getattr(model, "representation", None) is not None:
        raise IncompatibleComponentsError(
            "the masked-diffusion likelihood bound is for models of tokens, "
            "without a representation"
        )
    parameterization = getattr(model, "parameterization", None)
    if "log_probs" not in tuple(getattr(parameterization, "provides", ())):
        raise IncompatibleComponentsError(
            f"the parameterization {type(parameterization).__name__} does not "
            "provide log_probs, which the masked-diffusion likelihood bound reads"
        )
    prior = cast(GenerativeProcess, process).sample_prior(
        (1, 4), device=torch.device("cpu"), generator=torch.Generator()
    )
    if not bool((prior == process.mask_token_id).all()):
        raise IncompatibleComponentsError(
            "the process's prior is not all masks: the bound's prior term is "
            "derived for the all-mask prior of absorbing diffusion"
        )
    schedule = process.schedule
    for name in ("alpha_prime", "one_minus_alpha"):
        if not callable(getattr(schedule, name, None)):
            raise IncompatibleComponentsError(
                f"the schedule {type(schedule).__name__} has no {name}, which the "
                "estimator's weight -alpha'(t) / (1 - alpha(t)) uses"
            )
    times = torch.tensor([0.0, 1.0], dtype=torch.float64)
    start, end = (float(v) for v in schedule.alpha(times).tolist())
    if abs(start - 1.0) > ALPHA_TOLERANCE:
        raise IncompatibleComponentsError(
            f"the schedule has alpha(0) = {start!r}, not 1 (tolerance "
            f"{ALPHA_TOLERANCE}): the latent at t = 0 is not the data, and the "
            "bound would need a reconstruction term that is not implemented"
        )
    if not 0.0 <= end < 1.0:
        raise IncompatibleComponentsError(
            f"the schedule has alpha(1) = {end!r}, outside [0, 1): the bound is "
            "conditioned on every position being masked at t = 1, which needs "
            "a positive mask probability 1 - alpha(1) there"
        )
    rest = float(schedule.one_minus_alpha(times[1:])[0])
    if not (math.isfinite(rest) and rest > 0.0):
        raise IncompatibleComponentsError(
            f"the schedule has one_minus_alpha(1) = {rest!r} (float64), not finite "
            "and positive: the bound conditioned on the all-mask end divides by it"
        )
    if block_size is None:
        check_required_structure(
            "the masked-diffusion likelihood bound without a block_size (with "
            "block_size it is the block-diffusion bound, which builds the "
            "structure)",
            model,
        )
    else:
        check_capabilities(
            _BLOCK_BOUND, network=getattr(model, "network", None), process=process
        )
        from dlmkit.objectives.block_diffusion import BlockDiffusionObjective

        objective = getattr(model, "objective", None)
        if (
            isinstance(objective, BlockDiffusionObjective)
            and objective.clean_stream == "causal"
        ):
            raise IncompatibleComponentsError(
                "the block-diffusion likelihood bound predicts each block given a "
                "block-causal clean prefix, but the model's BlockDiffusionObjective "
                "has clean_stream='causal' (a prefix computed causally token by "
                "token), so the bound would evaluate other conditionals than "
                "those trained"
            )
    return process


def stratified_times(
    offsets: Tensor, k: int, num_time_samples: int, t_min: float
) -> Tensor:
    """The times of stratum ``k`` of ``num_time_samples`` from offsets in ``[0, 1)``.

    Stratum ``k`` is ``(1 - (k + 1) / K, 1 - k / K]`` of the unit interval,
    mapped onto ``(t_min, 1]``. The time is built from the distance above the
    stratum's lower end, ``(1 - offset) / K``, which is exact in float64 and
    at least ``2^-53 / K`` for an offset below one, so that no rounding of
    ``k + offset`` can reach ``t = t_min`` (``t = 0`` would give an infinite
    weight). The result is float32 (the times the model reads) and lies in
    ``(0, 1]``, in ``[t_min, 1]`` for ``t_min > 0`` (the float32 rounding may
    reach ``t_min`` itself, where the weight is finite).
    """
    offsets = offsets.to(torch.float64)
    lower = 1.0 - (k + 1) / num_time_samples
    unit = lower + (1.0 - offsets) / num_time_samples
    t = t_min + (1.0 - t_min) * unit
    # The smallest time, 2^-53 / K, is a normal float32 number (for any K
    # below 2^70), so the rounding to float32 keeps it positive; rounding
    # may only lift a sum just above one back to one.
    return t.to(torch.float32).clamp(max=1.0)


def _positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    if value < 1:
        raise ValueError(f"{name} must be at least 1, got {value}")
    return value


def masked_diffusion_nelbo(
    model: nn.Module,
    input_ids: Tensor,
    attention_mask: Tensor | None = None,
    *,
    method: "DiffusionMethod | None" = None,
    target_mask: Tensor | None = None,
    num_time_samples: int,
    num_replicates: int = 4,
    generator: torch.Generator,
    t_min: float = 0.0,
    block_size: int | None = None,
) -> LikelihoodBound:
    """Estimate the negative evidence lower bound of masked diffusion, over
    whole sequences or, with ``block_size``, of block diffusion.

    The target. The model whose likelihood is bounded starts with every
    position masked at ``t = 1`` and reveals positions by the continuous-time
    ancestral process of its schedule (the limit of ``MaskedAncestralSampler``
    on a grid from ``t = 1`` to 0 as the steps shrink), each revealed token
    drawn from the prediction ``p(. | x_t, t)`` at the current state and the
    model's own time ``t``. With ``t_min = 0`` the ideal estimator (times
    uniform within their strata, exact arithmetic) has that model's negative
    evidence lower bound, an upper bound on its negative log-likelihood, as
    its expectation; the implementation approximates it in finite precision
    (each time is rounded to float32 before the schedule and the model see
    it, and the masks are drawn as described below); the size of the effect
    of this rounding on the expectation is not quantified (no bound on it is
    derived). It is not a bound on the
    likelihood of a finite-step sampler, of ``ConfidenceUnmaskingSampler``,
    of a sampler with an ``argmax`` final step, or of a grid that does not
    start at 1.

    For absorbing diffusion with ``alpha(0) = 1`` and ``alpha(1) = a1`` in
    ``[0, 1)`` (:func:`check_masked_bound`), that bound on ``-log p(x_0)``
    (MDLM, Sahoo et al., 2024; MD4, Shi et al., 2024; ``docs/discrete-diffusion.md``,
    6.5, 6.7 and "The bound conditioned on the all-mask end") is

        NELBO(x_0) = int_0^1 -alpha'(t) / (1 - alpha(t))
            E_{x_t ~ q~(x_t | x_0)} [ sum_{masked i} -log p(x_0^i | x_t, t) ] dt,

    with no prior term, where ``q~`` masks each position independently with
    probability ``(1 - alpha(t)) / (1 - a1)``
    (:func:`dlmkit.functional.masked.all_mask_conditioned_mask_probability`):
    the forward process conditioned on every position being masked at ``t =
    1``, whose marginal at ``t = 1`` is the all-mask prior. With ``a1 = 0``,
    ``q~`` is the forward process ``q`` itself. With ``a1 > 0`` the standard
    bound under ``q`` has an infinite prior term (``q`` leaves a token clean
    at ``t = 1`` with probability ``a1``, the prior never does); ``q~`` is the
    absorbing process of the schedule ``(alpha - a1) / (1 - a1)``, whose
    reverse step unmasks with the same probability as that of ``alpha``, so
    the model is the same, and so is the weight (for a network given the
    time ``t``; a network that reads the total noise ``-log alpha(t)`` is
    given the trained schedule's, as when it samples). With a ``target_mask``, the
    context positions (valid, not targets) are kept clean and are not
    scored: the result bounds ``-log p(targets | context)``, the form of
    prompt-completion training.

    Block diffusion. With ``block_size = L'`` (Arriola et al., 2025,
    arXiv:2503.09573, eqs. 4, 6 and 8), the sequence is split into blocks of
    ``L'`` positions aligned to position 0, and ``-log p(x_0) = -sum_b log
    p(x^b | x^{<b})`` is bounded by the sum of the blocks' bounds,

        NELBO_BD(x_0) = sum_b int_0^1 -alpha'(t) / (1 - alpha(t))
            E_{x_t^b ~ q} [ sum_{masked i in b} -log p(x_0^i | x_t^b, x^{<b}) ] dt,

    over the full time range, each block with its own time. The prediction
    is that of ``BlockDiffusionObjective``: one forward pass over its
    two-stream input ``x_t (+) x_0`` (the structure of Suppl. B.6, both
    halves at the positions ``0 .. L - 1``, the clean half at time 0), the
    noisy half's predictions read. Padding and context are as above (blocks do not
    move: padding is not attended to, a context position is clean in the noisy
    half), except that all of a row's context must lie in or before the row's first
    scored block: a context position in a later block is refused, since an earlier
    block's predictions do not see it and the estimate would not bound ``-log
    p(targets | context)``. The bound is that of the block structure given by
    ``block_size``: it is not compared with the block size of the model's objective,
    and a value computed with another block size (or structure) than the model was
    trained with is not validated as that model's likelihood. The model must satisfy
    :func:`check_masked_bound` with the block size, and ``L`` must be a whole number
    of blocks; blocks smaller than ``L`` also need a model whose current objective
    requires the attention structure (``BlockDiffusionObjective``), as
    ``BlockDiffusionSampler`` does: a network that is not declared to have been
    trained under block-causal attention would be bounded on predictions it was not
    trained to make. With one block (``block_size = L``) the estimate is the
    masked-diffusion estimate of a model whose objective requires no structure, bit
    for bit on the CPU when the network's output on the noisy half does not depend
    on the clean half, the explicit positions or a time constant over the row (DDiT
    without time conditioning, in eval mode: tested).

    Estimator. ``R = num_replicates`` independent replicates, each a
    stratified estimate over ``K = num_time_samples`` strata of the time: for
    stratum ``k`` and each sequence, ``v ~ U[0, 1)`` in float64 and ``t =
    t_min + (1 - t_min)(1 - (k + v) / K)``, built as the distance above the
    stratum's lower end so that ``t > 0`` (:func:`stratified_times`); the
    sequence is masked (context restored), the integrand is evaluated with
    ``model.predict`` on the masked state at time ``t`` (the weighting of
    ``MDLMObjective``) and multiplied by ``(1 - t_min) / K``. With ``a1 = 0``
    the masks are drawn by the model's process (``corrupt``), and the weight
    is computed from the schedule at the float32 time. The branch is taken on
    ``alpha(1)`` as computed in float64: exactly 0 takes this route, and any
    positive value, however small, the conditioned one, whose arithmetic
    differs (tested to agree within float32 rounding at ``a1 = 1e-12``). With
    ``a1 > 0`` each
    valid position is masked with :func:`dlmkit.functional.masked.mask_tokens`
    and the keep probability ``1 - m``, where the mask probability ``m`` is
    the quotient of the schedule's ``one_minus_alpha`` at ``t`` and at 1
    (both in float64, no difference with one) rounded to the dtype of ``t``;
    the weight is computed in float64 at the float64 time and rounded to the
    dtype of ``t``. Ideally each position is masked with probability ``m``
    and the estimate is unbiased; in the implementation a position is kept
    where a float32 uniform is below the float32 keep probability ``1 - m``,
    and ``1 - m`` rounds to exactly 1 when ``m`` is small (below about
    ``2^-25``), so such a mask probability is lost, as with ``alpha(t)`` on
    the route of ``a1 = 0``. For the log-linear schedule ``m`` is ``t``, so
    the bias is confined to times of that order; for another schedule a
    small mask probability need not occur at a comparably small time. For the
    log-linear schedule the rounded ``m`` is ``t`` and the rounded weight
    ``1 / t``, so for a network fed the time the draws were those of ``eps =
    0`` bit for bit in the tests (an observation, not a guarantee: a
    float64 intermediate may fall on the other side of a float32 rounding
    boundary). A draw that masks no
    target, or whose weight is 0 (a plateau of ``alpha``), contributes
    exactly 0. A replicate's estimate is its sum over the strata
    and the batch divided by the number of target tokens; ``value`` is the
    mean of the replicates and ``standard_error`` their standard deviation
    over ``sqrt(R)``. Random numbers come from ``generator``, for each
    replicate in this order: the ``[K, B]`` offsets ``v``, then the masking
    of each stratum in turn. With ``block_size``, each (sequence, block)
    cell is stratified alike and independently: the offsets are ``[K, B, L /
    L']``, stratum ``k`` gives every cell its own time in the same stratum,
    each position takes its block's time, the masking of the stratum is one
    call of the process at that time per position, and each block's masked
    negative log-likelihood is weighted by its own time's weight. (The
    paper's evaluation, Suppl. C.4, draws one time per cell with the strata
    spread over the cells of a batch instead; both are unbiased for the same
    integral.)

    Heavy tail. With the log-linear schedule and ``t_min = 0``, a target is
    masked with probability about ``t`` and then weighted by about ``1 / t``:
    unless its negative log-likelihood given the rest vanishes, a single
    draw has a contribution of about ``c / t`` with probability about ``t``,
    so its second moment contains ``int_0 dt / t`` and is infinite.
    Stratification keeps the first stratum ``(0, 1 / K]`` and does not
    remove this. A positive ``t_min`` excludes this region; other schedules
    have their own behaviour near ``t = 0``. The ideal estimate is
    unbiased (with ``t_min = 0``; up to the rounding above) and converges as
    ``K R`` grows (the mean is finite), but more slowly than a finite-variance
    estimate, and its error is dominated by rare draws with small ``t``.
    ``standard_error`` describes the spread of the ``R`` replicates that were
    drawn: it is not a confidence bound, and it tends to understate the error
    when no replicate drew such a rare event. Use it to compare runs of the
    same estimator, and report it with ``K`` and ``R``. Conditioning on the
    all-mask end does not change this: it divides the mask probability by ``1
    - a1`` and leaves the weight as it is, so a target's contribution is still
    about ``c / t`` with probability about ``t / (1 - a1)``.

    Cut-off. With ``t_min > 0`` the times are drawn on ``(t_min, 1]`` and the
    result estimates ``int_{t_min}^1 f(t) dt``, which is below the bound by
    ``int_0^{t_min} f(t) dt >= 0`` (about ``t_min`` times the integrand
    near 0, the sum of each target's negative log-likelihood given all the
    other tokens). It is then not an upper bound on the negative
    log-likelihood; its second moment is finite (it grows like ``log(1 /
    t_min)``). The default is 0.

    The bound holds for any prediction of ``log_probs``: one that puts
    probability on the mask token gives a larger (looser) value. A draw whose
    prediction gives a masked target probability zero, and whose weight is
    positive, contributes ``+inf`` (with weight 0 it contributes 0):
    the value, the row's estimate and that replicate are then ``inf`` (not
    ``nan``), and the standard error ``nan``. One infinite draw does not
    mean that the model's likelihood of the sequence is zero (another reveal
    order or time may give it positive probability); the bound itself is
    infinite when the pairs of time and masked state at which the
    prediction gives a target probability zero have positive probability
    under the joint distribution of the time and the conditioned state, with
    positive weight. The model's likelihood is not inferred from draws.
    Near ``a1 = 1`` the mask probability is as precise as the
    schedule's ``one_minus_alpha`` (the log-linear schedule's closed form
    keeps it to rounding; a schedule that computes it as ``1 - alpha`` loses
    relative precision as ``1 - a1`` shrinks). The model is put in eval mode
    (and back afterwards), without gradients.

    Args:
        model: The model, as ``method.bind`` takes it (a training wrapper
            included). :func:`check_masked_bound` must accept it with the
            method.
        method: The method to predict with, used as given. When it is left
            out, the one that the model's class declares
            (``default_method()``).
        input_ids: Clean tokens ``[B, L]``.
        attention_mask: ``[B, L]``, True (or 1) at valid positions.
        target_mask: ``[B, L]``, True at the positions to score; the other
            valid positions are context. By default every valid position.
        num_time_samples: ``K``, the strata per replicate, at least 1.
        num_replicates: ``R``, the independent replicates, at least 1 (at
            least 2 for a standard error).
        generator: The generator of every random number, on the device of
            ``input_ids`` (index included).
        t_min: The lower cut-off of the times, in ``[0, 1)``; not the bound
            unless 0.
        block_size: Positions per block for the block-diffusion bound (at
            least 1, dividing ``L``); ``None`` (the default) for the
            masked-diffusion bound over whole sequences.

    Raises:
        IncompatibleComponentsError: If the bound does not apply to the model
            (with or without the block size), including blocks smaller than
            ``L`` for a model whose objective requires no attention
            structure.
        ValueError: For counts or a block size below 1, a ``t_min`` outside
            ``[0, 1)``, a length that is not a whole number of blocks, a
            context position in a later block than a scored one, masks
            of another shape, a row without a target token (all padding or
            all context; leave such rows out), a valid position holding the
            mask token, or a generator on another device.
        TypeError: For counts or a block size that are not integers.
        TypeError: If the model is already bound to a method or made by hand
            (:func:`~dlmkit.evaluation.evaluate_bound` takes these, with the
            task ``MaskedLikelihoodBound``), or ``method`` is left out and
            the model's class declares no default.

    Every check of the model's components (:func:`check_masked_bound`, whose
    probe of the prior uses a fresh generator), the counts and the inputs is
    made before any random number is drawn from ``generator`` or the model
    is called, in each call; a prediction without ``log_probs`` can only be
    refused after a draw and a model call (the task
    ``MaskedLikelihoodBound`` calls it once per batch, so it refuses at the
    batch that holds the offending example).
    """
    from dlmkit.methods._entry import bind_for

    return _masked_diffusion_nelbo(
        bind_for(model, method, entry="masked_diffusion_nelbo"),
        input_ids,
        attention_mask,
        target_mask=target_mask,
        num_time_samples=num_time_samples,
        num_replicates=num_replicates,
        generator=generator,
        t_min=t_min,
        block_size=block_size,
    )


def _masked_diffusion_nelbo(
    model: object,
    input_ids: Tensor,
    attention_mask: Tensor | None = None,
    *,
    target_mask: Tensor | None = None,
    num_time_samples: int,
    num_replicates: int = 4,
    generator: torch.Generator,
    t_min: float = 0.0,
    block_size: int | None = None,
) -> LikelihoodBound:
    """:func:`masked_diffusion_nelbo` for a model bound to its method, or one
    made by hand."""
    from dlmkit.samplers.base import same_device

    block_size = _block_size(block_size)
    process = _check_masked_bound(model, block_size=block_size)
    num_time_samples = _positive_int("num_time_samples", num_time_samples)
    num_replicates = _positive_int("num_replicates", num_replicates)
    if not 0.0 <= float(t_min) < 1.0:
        raise ValueError(f"t_min must be in [0, 1), got {t_min!r}")
    if input_ids.dim() != 2:
        raise ValueError(f"input_ids must be [B, L], got {tuple(input_ids.shape)}")
    batch, length = input_ids.shape
    # The time cells: one per sequence, or one per sequence and block.
    cells: tuple[int, ...] = (batch,)
    if block_size is not None:
        cells = (batch, block_ids(length, block_size).shape[0] // block_size)
        if block_size < length and not requires_structure(model):
            name = type(getattr(model, "objective", None)).__name__
            raise IncompatibleComponentsError(
                f"the model's objective {name} requires no attention structure, so "
                "its network is not declared to have been trained under "
                f"block-causal attention, and blocks of block_size {block_size} in "
                f"sequences of {length} positions would bound predictions it was "
                f"not trained to make. Use one block (block_size {length}) or "
                "block_size None; or, if the network was trained under blocks, "
                "swap in an objective that requires the structure "
                "(method.swap(objective=BlockDiffusionObjective(block_size)))"
            )
    if not same_device(generator.device, input_ids.device):
        raise ValueError(
            f"the generator is on {generator.device}, the tokens on {input_ids.device}"
        )
    valid = (
        torch.ones_like(input_ids, dtype=torch.bool)
        if attention_mask is None
        else attention_mask.to(torch.bool)
    )
    if valid.shape != input_ids.shape:
        raise ValueError("attention_mask must have the shape of input_ids")
    if target_mask is not None and target_mask.shape != input_ids.shape:
        raise ValueError("target_mask must have the shape of input_ids")
    target = valid if target_mask is None else valid & target_mask.to(torch.bool)
    context = valid & ~target
    tokens_per_sequence = target.sum(dim=1).to("cpu")
    empty = torch.nonzero(tokens_per_sequence == 0).flatten().tolist()
    if empty:
        raise ValueError(
            f"row(s) {empty} have no target token (all padding or all context); "
            "leave them out"
        )
    num_tokens = int(tokens_per_sequence.sum())
    if block_size is not None:
        _check_later_context(context, target, block_size)
    if bool((valid & (input_ids == process.mask_token_id)).any()):
        raise ValueError("input_ids holds the mask token at a valid position")
    bound_model = cast(_BoundModel, model)
    schedule = process.schedule
    corrupt = cast(GenerativeProcess, process).corrupt
    one = torch.ones(1, dtype=torch.float64, device=input_ids.device)
    alpha_one = float(schedule.alpha(one)[0])
    # The quotient's denominator, 1 - alpha(1), for the conditioned masks;
    # None when the float64 alpha(1) is exactly 0, where the masks are drawn
    # by the process itself.
    rest_one = schedule.one_minus_alpha(one) if alpha_one != 0.0 else None
    low = float(t_min)
    values = torch.zeros(num_replicates, batch, dtype=torch.float64)
    modules = [] if not isinstance(model, torch.nn.Module) else list(model.modules())
    modes = [(module, module.training) for module in modules]
    try:
        for module, _ in modes:
            module.train(False)
        with torch.no_grad():
            for r in range(num_replicates):
                offsets = torch.rand(
                    num_time_samples,
                    *cells,
                    dtype=torch.float64,
                    device=input_ids.device,
                    generator=generator,
                )
                for k in range(num_time_samples):
                    t = stratified_times(offsets[k], k, num_time_samples, low)
                    if block_size is not None:
                        contribution = _block_contribution(
                            bound_model,
                            input_ids,
                            valid,
                            context,
                            target,
                            t,
                            block_size,
                            generator,
                            rest_one,
                        )
                        values[r] += contribution * ((1 - low) / num_time_samples)
                        continue
                    if rest_one is None:
                        state = corrupt(
                            input_ids, t, attention_mask=valid, generator=generator
                        ).state
                        weight = -schedule.alpha_prime(t) / schedule.one_minus_alpha(t)
                    else:
                        xt = _conditioned_masks(
                            process, input_ids, t, valid, rest_one, generator
                        )
                        state = DiffusionState(x=xt, t=t, attention_mask=valid)
                        weight = _conditioned_weight(schedule, t)
                    if bool(context.any()):
                        state = dataclasses.replace(
                            state, x=torch.where(context, input_ids, state.x)
                        )
                    log_probs = bound_model.predict(state).log_probs
                    if log_probs is None:
                        raise IncompatibleComponentsError(
                            "the prediction has no log_probs"
                        )
                    nll = masked_nll(
                        log_probs, input_ids, state.x, process.mask_token_id, target
                    )
                    contribution = _weighted(weight, nll).to(
                        device="cpu", dtype=torch.float64
                    )
                    values[r] += contribution * ((1 - low) / num_time_samples)
    finally:
        for module, training in modes:
            module.train(training)
    replicates = values.sum(dim=1) / num_tokens
    per_sequence = values.mean(dim=0) / tokens_per_sequence.to(torch.float64)
    error = (
        float(replicates.std().item()) / math.sqrt(num_replicates)
        if num_replicates > 1
        else math.nan
    )
    return LikelihoodBound(
        value=float(replicates.mean().item()),
        standard_error=error,
        replicates=replicates,
        sequence_nll=values,
        per_sequence=per_sequence,
        tokens_per_sequence=tokens_per_sequence.to(torch.int64),
        num_tokens=num_tokens,
        num_time_samples=num_time_samples,
        t_min=low,
        block_size=block_size,
        alpha_one=alpha_one,
    )


def _weighted(weight: Tensor, nll: Tensor) -> Tensor:
    """``weight * nll``, but exactly 0 where nothing is scored (``nll`` 0) or
    the weight is 0: the integrand is then 0 even where the other factor is
    infinite (a weight ``0 / 0`` on a plateau of ``alpha = 1``, an infinite
    ``-log p`` where ``alpha' = 0``)."""
    return torch.where((nll == 0) | (weight == 0), 0.0, weight * nll)


def _conditioned_masks(
    process: HasMaskingSchedule,
    input_ids: Tensor,
    t: Tensor,
    valid: Tensor,
    rest_one: Tensor,
    generator: torch.Generator,
) -> Tensor:
    """``x_t`` from the process conditioned on every position being masked
    at ``t = 1``: each valid position masked independently with probability
    ``(1 - alpha(t)) / (1 - alpha(1))``, from ``one_minus_alpha`` in float64,
    rounded to the dtype of ``t`` (``[B]`` or ``[B, L]``); the uniform draws
    are those of ``MaskedDiffusion.corrupt``."""
    rest = process.schedule.one_minus_alpha(t.to(torch.float64))
    masked = all_mask_conditioned_mask_probability(rest, rest_one).to(t.dtype)
    xt = mask_tokens(input_ids, 1 - masked, process.mask_token_id, generator=generator)
    return torch.where(valid, xt, input_ids)


def _conditioned_weight(schedule: InterpolatingSchedule, t: Tensor) -> Tensor:
    """``-alpha'(t) / (1 - alpha(t))`` in float64 at the float64 time, rounded
    to the dtype of ``t``."""
    t64 = t.to(torch.float64)
    weight = -schedule.alpha_prime(t64) / schedule.one_minus_alpha(t64)
    return weight.to(t.dtype)


def _check_later_context(context: Tensor, target: Tensor, block_size: int) -> None:
    """Refuse a context position in a later block than a scored position of
    its row: a block's predictions see only that block and the ones before
    it, so the estimate would not condition on the later context, and would
    not bound the conditional likelihood that the target mask asks for."""
    length = target.shape[1]
    block = torch.arange(length, device=target.device) // block_size
    first_scored = torch.where(target, block, length).amin(dim=-1)  # [B]
    later = context & (block[None] > first_scored[:, None])
    if bool(later.any()):
        row, position = (int(v) for v in later.nonzero()[0])
        raise ValueError(
            f"row {row} has context position {position} in a later block than its "
            f"scored position(s) in block {int(first_scored[row])}: the predictions "
            "of a block see only that block and the ones before it, so the "
            "estimate cannot condition on context placed later, and would not "
            "bound -log p(targets | context). Put context only in a row's first "
            "scored block or before it"
        )


def _block_contribution(
    model: _BoundModel,
    input_ids: Tensor,
    valid: Tensor,
    context: Tensor,
    target: Tensor,
    t_blocks: Tensor,
    block_size: int,
    generator: torch.Generator,
    rest_one: Tensor | None,
) -> Tensor:
    """One stratum of the block-diffusion bound: each block masked at its own
    time ``t_blocks`` (``[B, L / L']``), the context restored, every block
    predicted in one pass over the two-stream input, and each block's masked,
    scored negative log-likelihood weighted by its time's weight; summed per
    row, ``[B]`` float64 on the CPU. With ``rest_one`` (``1 - alpha(1)``, for
    ``alpha(1) > 0``) the masks are drawn from the process conditioned on the
    all-mask end, as in the bound over whole sequences."""
    from dlmkit.objectives.block_diffusion import two_stream_state

    process = cast(HasMaskingSchedule, model.process)
    schedule = process.schedule
    t = t_blocks.repeat_interleave(block_size, dim=1)
    if rest_one is None:
        corrupted = model.process.corrupt(
            input_ids, t, attention_mask=valid, generator=generator
        ).state
        xt = corrupted.x
        attention_mask = corrupted.attention_mask
        weight = -schedule.alpha_prime(t_blocks) / schedule.one_minus_alpha(t_blocks)
    else:
        xt = _conditioned_masks(process, input_ids, t, valid, rest_one, generator)
        attention_mask = valid
        weight = _conditioned_weight(schedule, t_blocks)
    if bool(context.any()):
        xt = torch.where(context, input_ids, xt)
    structure = block_diffusion_structure(
        input_ids.shape[1], block_size, device=input_ids.device
    )
    state = two_stream_state(xt, input_ids, t, attention_mask, structure)
    log_probs = model.predict(state).log_probs
    if log_probs is None:
        raise IncompatibleComponentsError("the prediction has no log_probs")
    nll = block_masked_nll(
        log_probs[:, : input_ids.shape[1]],
        input_ids,
        xt,
        process.mask_token_id,
        block_size,
        target,
    )
    return _weighted(weight, nll).sum(dim=1).to(device="cpu", dtype=torch.float64)
