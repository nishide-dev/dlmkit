"""A Monte Carlo upper bound on the negative log-likelihood of masked diffusion."""

import dataclasses
import math
from dataclasses import dataclass
from typing import Protocol, cast

import torch
from torch import Tensor

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.masked import masked_nll
from dlmkit.processes.base import GenerativeProcess
from dlmkit.protocols import HasMaskingSchedule, satisfies, unsatisfied
from dlmkit.types import DiffusionState, Prediction

ALPHA_TOLERANCE = 1e-12
"""The absolute tolerance of the endpoint checks ``alpha(0) = 1`` and
``alpha(1) = 0``, evaluated in float64."""


class _BoundModel(Protocol):
    @property
    def process(self) -> object: ...

    @property
    def parameterization(self) -> object: ...

    @property
    def representation(self) -> object | None: ...

    def predict(self, state: DiffusionState) -> Prediction: ...


@dataclass(frozen=True)
class LikelihoodBound:
    """What :func:`masked_diffusion_nelbo` returns.

    Attributes:
        nelbo: The estimate, in nats per target token: the mean of
            ``replicates``. With ``t_min = 0`` its expectation is the
            negative evidence lower bound, an upper bound on the model's
            negative log-likelihood of the targets given the context.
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
        num_samples: The strata (time draws) per replicate.
        t_min: The lower cut-off of the times (0 for the bound).
    """

    nelbo: float
    standard_error: float
    replicates: Tensor
    sequence_nll: Tensor
    per_sequence: Tensor
    tokens_per_sequence: Tensor
    num_tokens: int
    num_samples: int
    t_min: float

    @property
    def bits_per_token(self) -> float:
        """``nelbo / ln 2``."""
        return self.nelbo / math.log(2)

    @property
    def perplexity_bound(self) -> float:
        """``exp(nelbo)``: an upper bound on the perplexity, in expectation
        (with ``t_min = 0``)."""
        return math.exp(self.nelbo)

    def to_dict(self) -> dict[str, float | int]:
        """The scalars, for an evaluation record."""
        return {
            "nelbo": self.nelbo,
            "nelbo_standard_error": self.standard_error,
            "bits_per_token": self.bits_per_token,
            "perplexity_bound": self.perplexity_bound,
            "num_replicates": int(self.replicates.numel()),
            "num_samples": self.num_samples,
            "num_tokens": self.num_tokens,
            "t_min": self.t_min,
        }


def check_masked_bound(model: object) -> HasMaskingSchedule:
    """Check that :func:`masked_diffusion_nelbo` applies to ``model``.

    The bound's formula (``docs/discrete-diffusion.md``, 2.3, 6.5 and 6.7)
    assumes, and this checks in order:

    1. An absorbing (masked) process: ``HasMaskingSchedule``.
    2. A model of tokens, without a representation.
    3. A parameterization that provides ``log_probs``.
    4. ``alpha(0) = 1``: the latent at ``t = 0`` is the data, so no
       reconstruction term is left out.
    5. ``alpha(1) = 0``: every token is masked at ``t = 1``, so the prior term
       of the all-mask prior is zero (it is infinite otherwise).
    6. The schedule family the formula and its checks are derived for:
       ``LogLinearInterpolatingSchedule`` itself (``alpha(t) = 1 - (1 - eps)
       t``, here with ``eps = 0``); a subclass may override ``alpha`` and is
       refused.

    The endpoints are evaluated in float64 within :data:`ALPHA_TOLERANCE`.
    Accepted: the MDLM assembly with ``LogLinearInterpolatingSchedule(eps=0)``
    and the LLaDA and Dream presets. Refused: uniform and Gaussian diffusion,
    ELF, log-score parameterizations (SEDD) and every other schedule,
    including the MDLM preset's ``eps = 1e-3``.

    Returns:
        The process.

    Raises:
        IncompatibleComponentsError: Naming the first violated assumption.
    """
    from dlmkit.schedules.interpolating import LogLinearInterpolatingSchedule

    process = getattr(model, "process", None)
    if not satisfies(process, HasMaskingSchedule):
        missing = "; ".join(unsatisfied(process, HasMaskingSchedule))
        raise IncompatibleComponentsError(
            "the masked-diffusion likelihood bound needs an absorbing (masked) "
            f"process: {type(process).__name__} lacks HasMaskingSchedule ({missing})"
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
    schedule = process.schedule
    times = torch.tensor([0.0, 1.0], dtype=torch.float64)
    start, end = (float(v) for v in schedule.alpha(times).tolist())
    if abs(start - 1.0) > ALPHA_TOLERANCE:
        raise IncompatibleComponentsError(
            f"the schedule has alpha(0) = {start!r}, not 1 (tolerance "
            f"{ALPHA_TOLERANCE}): the latent at t = 0 is not the data, and the "
            "bound would need a reconstruction term that is not implemented"
        )
    if abs(end) > ALPHA_TOLERANCE:
        raise IncompatibleComponentsError(
            f"the schedule has alpha(1) = {end!r}, not 0 (tolerance "
            f"{ALPHA_TOLERANCE}): with the all-mask prior, the prior term of the "
            "bound is then infinite. A network that does not read the time can "
            "be evaluated under LogLinearInterpolatingSchedule(eps=0.0), by "
            "swapping the process"
        )
    if type(schedule) is not LogLinearInterpolatingSchedule:
        raise IncompatibleComponentsError(
            f"the schedule {type(schedule).__name__} is not "
            "LogLinearInterpolatingSchedule, the family alpha(t) = 1 - (1 - eps) t "
            "that the bound's formula is derived and checked for"
        )
    return process


def _positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    if value < 1:
        raise ValueError(f"{name} must be at least 1, got {value}")
    return value


def masked_diffusion_nelbo(
    model: object,
    input_ids: Tensor,
    attention_mask: Tensor | None = None,
    *,
    target_mask: Tensor | None = None,
    num_samples: int,
    num_replicates: int = 4,
    generator: torch.Generator,
    t_min: float = 0.0,
) -> LikelihoodBound:
    """Estimate the negative evidence lower bound of masked diffusion.

    For absorbing diffusion with ``alpha(t) = 1 - t`` (``alpha(0) = 1``,
    ``alpha(1) = 0``), the continuous-time bound on ``-log p(x_0)`` (MDLM,
    Sahoo et al., 2024; MD4, Shi et al., 2024; ``docs/discrete-diffusion.md``,
    6.5 and 6.7) is

        NELBO(x_0) = int_0^1 -alpha'(t) / (1 - alpha(t))
                     E_{x_t ~ q(x_t | x_0)} [ sum_{masked i} -log p(x_0^i | x_t) ] dt,

    with no prior term. With a ``target_mask``, the context positions (valid,
    not targets) are kept clean and are not scored: the result bounds
    ``-log p(targets | context)``, the form of prompt-completion training.

    Estimator. ``R = num_replicates`` independent replicates, each a
    stratified estimate over ``K = num_samples`` strata of the time: for
    stratum ``k`` and each sequence, ``u = (k + v) / K`` with ``v ~ U[0, 1)``
    and ``t = t_min + (1 - t_min)(1 - u)``; the sequence is masked with the
    model's process (context restored), the integrand is evaluated with
    ``model.predict`` (the weighting of ``MDLMObjective``) and multiplied by
    ``(1 - t_min) / K``. A replicate's estimate is its sum over the strata
    and the batch divided by the number of target tokens; ``nelbo`` is the
    mean of the replicates and ``standard_error`` their standard deviation
    over ``sqrt(R)``. Random numbers come from ``generator``, for each
    replicate in this order: the ``[K, B]`` offsets ``v``, then the masking
    of each stratum in turn.

    Heavy tail. A target is masked with probability ``t`` and then weighted
    by ``1 / t``: unless its negative log-likelihood given the rest vanishes,
    a single draw has a contribution of about ``c / t`` with probability
    about ``t``, so its second moment contains ``int_0 dt / t`` and is
    infinite. Stratification keeps the first stratum ``(0, 1 / K]`` and does
    not remove this. The estimate is unbiased (with ``t_min = 0``) and
    converges as ``K R`` grows (the mean is finite), but more slowly than a
    finite-variance estimate, and its error is dominated by rare draws with
    small ``t``. ``standard_error`` describes the spread of the ``R``
    replicates that were drawn: it is not a confidence bound, and it tends
    to understate the error when no replicate drew such a rare event. Use it
    to compare runs of the same estimator, and report it with ``K`` and
    ``R``.

    Cut-off. With ``t_min > 0`` the times are drawn on ``(t_min, 1]`` and the
    result estimates ``int_{t_min}^1 f(t) dt``, which is below the bound by
    ``int_0^{t_min} f(t) dt >= 0`` (about ``t_min`` times the integrand
    near 0, the sum of each target's negative log-likelihood given all the
    other tokens). It is then not an upper bound on the negative
    log-likelihood; its second moment is finite (it grows like ``log(1 /
    t_min)``). The default is 0.

    The bound holds for any prediction of ``log_probs``: one that puts
    probability on the mask token gives a larger (looser) value. The model is
    put in eval mode (and back afterwards), without gradients.

    Args:
        model: A model that :func:`check_masked_bound` accepts.
        input_ids: Clean tokens ``[B, L]``.
        attention_mask: ``[B, L]``, True (or 1) at valid positions.
        target_mask: ``[B, L]``, True at the positions to score; the other
            valid positions are context. By default every valid position.
        num_samples: ``K``, the strata per replicate, at least 1.
        num_replicates: ``R``, the independent replicates, at least 1 (at
            least 2 for a standard error).
        generator: The generator of every random number, on the device of
            ``input_ids`` (index included).
        t_min: The lower cut-off of the times, in ``[0, 1)``; not the bound
            unless 0.

    Raises:
        IncompatibleComponentsError: If the bound does not apply to the model.
        ValueError: For counts below 1, a ``t_min`` outside ``[0, 1)``, masks
            of another shape, a row without a target token (all padding or
            all context; leave such rows out), a valid position holding the
            mask token, or a generator on another device.
        TypeError: For counts that are not integers.
    """
    from dlmkit.samplers.base import same_device

    process = check_masked_bound(model)
    num_samples = _positive_int("num_samples", num_samples)
    num_replicates = _positive_int("num_replicates", num_replicates)
    if not 0.0 <= float(t_min) < 1.0:
        raise ValueError(f"t_min must be in [0, 1), got {t_min!r}")
    if input_ids.dim() != 2:
        raise ValueError(f"input_ids must be [B, L], got {tuple(input_ids.shape)}")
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
    if bool((valid & (input_ids == process.mask_token_id)).any()):
        raise ValueError("input_ids holds the mask token at a valid position")
    bound_model = cast(_BoundModel, model)
    schedule = process.schedule
    corrupt = cast(GenerativeProcess, process).corrupt
    batch = input_ids.shape[0]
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
                    num_samples, batch, device=input_ids.device, generator=generator
                )
                for k in range(num_samples):
                    u = (k + offsets[k]) / num_samples
                    t = low + (1 - low) * (1 - u)
                    state = corrupt(
                        input_ids, t, attention_mask=valid, generator=generator
                    ).state
                    if bool(context.any()):
                        state = dataclasses.replace(
                            state, x=torch.where(context, input_ids, state.x)
                        )
                    log_probs = bound_model.predict(state).log_probs
                    if log_probs is None:
                        raise IncompatibleComponentsError(
                            "the prediction has no log_probs"
                        )
                    weight = -schedule.alpha_prime(t) / schedule.one_minus_alpha(t)
                    nll = masked_nll(
                        log_probs, input_ids, state.x, process.mask_token_id, target
                    )
                    contribution = (weight * nll).to(device="cpu", dtype=torch.float64)
                    values[r] += contribution * ((1 - low) / num_samples)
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
        nelbo=float(replicates.mean().item()),
        standard_error=error,
        replicates=replicates,
        sequence_nll=values,
        per_sequence=per_sequence,
        tokens_per_sequence=tokens_per_sequence.to(torch.int64),
        num_tokens=num_tokens,
        num_samples=num_samples,
        t_min=low,
    )
