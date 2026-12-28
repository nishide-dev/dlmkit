"""A Monte Carlo upper bound on the negative log-likelihood of the
continuous-time chain of a model that outputs a log-score (SEDD), the chain
that ``AnalyticScoreSampler(final_step="to_zero")`` approximates on a grid."""

import math
import operator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, cast

import torch
from torch import Tensor, nn

from dlmkit._family import check_log_score_components, check_prior_log_probs
from dlmkit.evaluation.metrics.discrete_time import _draw, _standard_error
from dlmkit.evaluation.metrics.likelihood import stratified_times
from dlmkit.evaluation.metrics.perplexity import perplexity
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.interpolating import prior_kl, score_entropy_from_log_score
from dlmkit.functional.masked import all_mask_conditioned_mask_probability
from dlmkit.parameterizations.base import Parameterization
from dlmkit.processes.base import GenerativeProcess
from dlmkit.processes.masked import MaskedDiffusion
from dlmkit.processes.uniform import UniformDiffusion
from dlmkit.protocols import check_required_structure
from dlmkit.types import DiffusionState, Prediction

if TYPE_CHECKING:
    from dlmkit.methods.method import DiffusionMethod

ESTIMAND = {
    "generative_model": "the continuous-time Markov chain from the process's "
    "prior at t = 1 (target positions; context positions fixed) to t = 0 in "
    "which position i jumps from x^i to y != x^i at rate sigma(t) pi(x^i) "
    "s(x, t)^i_y, with sigma = -alpha'(t) / alpha(t) of the model's schedule "
    "and s = exp(log_score) of the model at the state and the time t: the "
    "chain that AnalyticScoreSampler(final_step='to_zero') approximates on a "
    "grid (an analytic step moves with these rates to first order in the "
    "step). The likelihood is that of the chain being at x_0 at t = 0",
    "transition": "the ideal rates in exact arithmetic; not the distribution "
    "of a sampler on a finite grid or of its finite-precision draws",
    "variational_process": "uniform diffusion: the forward process; absorbing "
    "diffusion: the forward process conditioned on every target position "
    "masked at t = 1",
    "terms": "prior KL(q(x_1 | x_0) || pi) (0 under absorbing diffusion) and "
    "the integral over t of the expected score entropy of the model's score "
    "and schedule",
    "time": "continuous",
    "network_time": "the model's own time t",
}
"""What :func:`score_entropy_nelbo` estimates, as the task
``ScoreEntropyLikelihoodBound`` records it (with ``t_min``, the counts and,
among the metrics, ``alpha_one``)."""

_BOUND = type("the score-entropy likelihood bound", (), {})()
"""The consumer named in the messages of the family's checks."""


class _ScoreModel(Protocol):
    @property
    def process(self) -> GenerativeProcess: ...

    @property
    def parameterization(self) -> Parameterization: ...

    @property
    def representation(self) -> nn.Module | None: ...

    def predict(self, state: DiffusionState) -> Prediction: ...


@dataclass(frozen=True)
class ScoreEntropyBound:
    """What :func:`score_entropy_nelbo` returns: a Monte Carlo estimate of the
    continuous-time bound of the chain of a log-score model, with its two
    terms.

    With ``t_min = 0`` the expectation of the ideal estimator (exact
    arithmetic) is the negative evidence lower bound of that chain, an upper
    bound on its negative log-likelihood of the targets given the context,
    per target token; the implementation approximates it in finite precision
    (see :func:`score_entropy_nelbo`). That is a property of the estimator
    under its stated assumptions, not of a single estimate: one replicate, and one
    sequence's estimate, may lie below the negative log-likelihood. With
    ``t_min > 0`` the diffusion integral is truncated to ``(t_min, 1]`` and
    the value is not a bound (:attr:`truncated`; :attr:`nelbo` and
    :attr:`perplexity_bound` raise ``ValueError``, and :meth:`to_dict` writes
    the names with ``truncated_``).

    Attributes:
        value: The estimate in nats per target token: the mean of
            ``replicates``. ``inf`` when a draw met a score of exactly 0
            where the variational process has a positive rate.
        standard_error: The sample standard deviation of ``replicates`` over
            ``sqrt(R)`` (``nan`` for one replicate, or when a replicate is
            infinite). Not a confidence interval: see the heavy tail in
            :func:`score_entropy_nelbo`.
        replicates: ``[R]`` float64, each independent replicate's estimate in
            nats per target token.
        sequence_estimates: ``[R, B]`` float64, each replicate's estimate of
            each sequence's bound in nats (summed over its target tokens):
            ``prior + diffusion``. A Monte Carlo estimate of the bound, not a
            negative log-likelihood.
        per_sequence: ``[B]`` float64, each sequence's estimate in nats per
            target token of the sequence, averaged over the replicates.
        prior: ``[B]`` float64, the prior term of each sequence, exact (no
            draw): ``KL(q(x_1 | x_0) || pi)`` summed over the target
            positions; 0 under absorbing diffusion.
        diffusion: ``[R, B]`` float64, each replicate's estimate of the
            integral of the expected score entropy over ``(t_min, 1]``.
        tokens_per_sequence: ``[B]`` int64, the target tokens of each row.
        num_tokens: The target tokens of the batch.
        num_time_samples: The strata (time draws) per replicate.
        t_min: The lower cut-off of the times (0 for the bound).
        alpha_one: ``alpha(1)`` of the model's schedule, in float64.
        absorbing: Whether the process is absorbing (masked) diffusion.
    """

    value: float
    standard_error: float
    replicates: Tensor
    sequence_estimates: Tensor
    per_sequence: Tensor
    prior: Tensor
    diffusion: Tensor
    tokens_per_sequence: Tensor
    num_tokens: int
    num_time_samples: int
    t_min: float
    alpha_one: float
    absorbing: bool

    @property
    def truncated(self) -> bool:
        """Whether the diffusion integral was truncated (``t_min > 0``): the
        value is then not a bound."""
        return self.t_min > 0.0

    def _bound(self, name: str) -> None:
        if self.truncated:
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
        """``exp(value)`` (``t_min = 0`` only); ``inf`` on overflow. For the
        ideal estimator (exact arithmetic), whose expectation is the bound,
        Jensen's inequality makes it an upper bound on the chain's perplexity
        of the targets in expectation over the draws; for the
        finite-precision implementation this is not established (see
        :func:`score_entropy_nelbo`)."""
        self._bound("perplexity_bound")
        return perplexity(self.value)

    def _per_token(self, term: Tensor) -> Tensor:
        return term.sum(dim=-1) / self.num_tokens

    @property
    def prior_term(self) -> float:
        """The prior term in nats per target token (exact)."""
        return float(self._per_token(self.prior).item())

    @property
    def diffusion_term(self) -> float:
        """The diffusion term's estimate in nats per target token."""
        return float(self._per_token(self.diffusion).mean().item())

    def to_dict(self) -> dict[str, float | int]:
        """The scalars, for an evaluation record. With ``t_min > 0`` every
        name of an estimate starts with ``truncated_`` and there is no
        perplexity bound."""
        prefix = "truncated_" if self.truncated else ""
        name = f"{prefix}score_entropy_nelbo"
        out: dict[str, float | int] = {
            name: self.value,
            f"{name}_standard_error": self.standard_error,
            f"{prefix}score_entropy_bits_per_token": self.bits_per_token,
        }
        if not self.truncated:
            out["score_entropy_perplexity_bound"] = self.perplexity_bound
        out.update(
            {
                f"{name}/prior": self.prior_term,
                f"{name}/diffusion": self.diffusion_term,
                f"{name}/diffusion_standard_error": _standard_error(
                    self._per_token(self.diffusion)
                ),
                "alpha_one": self.alpha_one,
                "num_replicates": int(self.replicates.numel()),
                "num_time_samples": self.num_time_samples,
                "num_tokens": self.num_tokens,
                "t_min": self.t_min,
            }
        )
        return out


def check_score_entropy_bound(
    model: nn.Module, *, method: "DiffusionMethod | None" = None
) -> GenerativeProcess:
    """Check that :func:`score_entropy_nelbo` applies to ``model`` with
    ``method`` (both as that function takes them).

    The bound is derived for the continuous-time chain of the model's score
    (see :func:`score_entropy_nelbo`); this checks, in order, and raises
    ``IncompatibleComponentsError`` naming the first violation:

    1. The process is the library's ``MaskedDiffusion`` or
       ``UniformDiffusion`` (or a subclass that keeps their forward process,
       ``corrupt`` and ``sample_prior``, which are not inspected): the bound
       needs the forward marginal and the prior exactly.
    2. A model of tokens, without a representation.
    3. A parameterization that provides ``log_score``. A model of
       ``log_probs`` is refused: its continuous-time bound under absorbing
       diffusion is ``masked_diffusion_nelbo`` (``MaskedLikelihoodBound``);
       under uniform diffusion a score derived from ``log_probs`` can make
       the continuous-time bound infinite, and the discrete-time bound
       (``DiscreteTimeLikelihoodBound``) is the route.
    4. The family's rules for a component that reads ``log_score``, as
       ``ScoreEntropyObjective(score_from="log_score")`` applies them: a
       schedule whose class overrides none of ``alpha``, ``alpha_prime`` and
       ``one_minus_alpha`` of ``LogLinearInterpolatingSchedule`` (as
       ``AnalyticScoreSampler`` also asks), ``alpha(1)``, computed in
       float64, positive with a finite log, and ``one_minus_alpha(1)`` below
       1 (``eps = 0`` is refused: the integrand is computed for ``0 < alpha
       < 1``, and a time of 1 is drawn).
    5. A current objective that requires no attention structure
       (:func:`dlmkit.protocols.check_required_structure`): the estimator
       predicts on states without one, as the samplers do.
    6. For absorbing diffusion, an all-mask prior (``sample_prior``, drawn
       with a fresh generator).

    A network conditioned on the total noise ``-log alpha(t)`` is accepted:
    with ``alpha(1) > 0`` it is finite at every time, and the estimator feeds
    the model its own time ``t``, as the sampler does.

    Returns:
        The method's process.

    Raises:
        IncompatibleComponentsError: If the model and the method do not fit,
            or naming the first violated assumption.
        TypeError: For the model and the method, as
            :func:`score_entropy_nelbo`.
    """
    from dlmkit.methods._entry import bind_for

    return _check_score_entropy_bound(
        bind_for(model, method, entry="check_score_entropy_bound")
    )


def _check_score_entropy_bound(model: object) -> GenerativeProcess:
    """:func:`check_score_entropy_bound` for a model bound to its method, or
    one made by hand."""
    process = getattr(model, "process", None)
    if not isinstance(process, MaskedDiffusion | UniformDiffusion):
        raise IncompatibleComponentsError(
            "the score-entropy likelihood bound needs the forward marginal and "
            "the prior of the process exactly; it is derived for MaskedDiffusion "
            "and UniformDiffusion (or subclasses keeping their forward process), "
            f"got {type(process).__name__}"
        )
    if getattr(model, "representation", None) is not None:
        raise IncompatibleComponentsError(
            "the score-entropy likelihood bound is for models of tokens, without a "
            "representation"
        )
    parameterization = getattr(model, "parameterization", None)
    if "log_score" not in tuple(getattr(parameterization, "provides", ())):
        route = (
            "masked_diffusion_nelbo (task MaskedLikelihoodBound)"
            if isinstance(process, MaskedDiffusion)
            else "discrete_time_nelbo (task DiscreteTimeLikelihoodBound); a score "
            "derived from log_probs can make the continuous-time bound of uniform "
            "diffusion infinite"
        )
        raise IncompatibleComponentsError(
            f"the parameterization {type(parameterization).__name__} does not "
            "provide log_score, which the score-entropy likelihood bound reads; "
            f"for a model of log_probs use {route}"
        )
    check_log_score_components(_BOUND, process=process, objective=True)
    check_required_structure("the score-entropy likelihood bound", model)
    if isinstance(process, MaskedDiffusion):
        prior = process.sample_prior(
            (1, 4), device=torch.device("cpu"), generator=torch.Generator()
        )
        if not bool((prior == process.mask_token_id).all()):
            raise IncompatibleComponentsError(
                "the process's prior is not all masks: the bound of absorbing "
                "diffusion is derived for the all-mask start"
            )
    return process


def _positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    if value < 1:
        raise ValueError(f"{name} must be at least 1, got {value}")
    return value


def _check_inputs(
    process: GenerativeProcess,
    model: object,
    input_ids: Tensor,
    target_mask: Tensor | None,
    generator: torch.Generator,
) -> tuple[Tensor, Tensor]:
    """The target mask and the token counts, after the checks of the
    arguments (before any draw)."""
    from dlmkit.samplers.base import same_device

    if not isinstance(input_ids, Tensor) or input_ids.dtype != torch.long:
        raise TypeError("input_ids must be a torch.long tensor")
    if input_ids.dim() != 2:
        raise ValueError(f"input_ids must be [B, L], got {tuple(input_ids.shape)}")
    if not isinstance(generator, torch.Generator):
        raise TypeError(
            f"generator must be a torch.Generator, got {type(generator).__name__}"
        )
    if not same_device(generator.device, input_ids.device):
        raise ValueError(
            f"the generator is on {generator.device}, the tokens on {input_ids.device}"
        )
    if target_mask is None:
        target = torch.ones_like(input_ids, dtype=torch.bool)
    else:
        if target_mask.shape != input_ids.shape:
            raise ValueError("target_mask must have the shape of input_ids")
        target = target_mask.to(device=input_ids.device, dtype=torch.bool)
    counts = target.sum(dim=1).to("cpu")
    empty = torch.nonzero(counts == 0).flatten().tolist()
    if empty:
        raise ValueError(
            f"row(s) {empty} have no target token (all context); leave them out"
        )
    if bool((input_ids < 0).any()):
        raise ValueError("input_ids holds a negative token id")
    size = getattr(process, "vocab_size", None)
    if size is None:
        size = getattr(getattr(model, "network", None), "vocab_size", None)
    if isinstance(size, int) and bool((input_ids >= size).any()):
        raise ValueError(f"input_ids holds a token outside the vocabulary [0, {size})")
    if isinstance(process, MaskedDiffusion):
        if bool((input_ids == process.mask_token_id).any()):
            raise ValueError("input_ids holds the mask token")
    elif not bool(target.all()):
        raise IncompatibleComponentsError(
            "a target mask with context is for absorbing diffusion only: under "
            "uniform diffusion a context position kept clean is not a state of "
            "the chain, whose every position jumps"
        )
    return target, counts.to(torch.int64)


def score_entropy_nelbo(
    model: nn.Module,
    input_ids: Tensor,
    *,
    method: "DiffusionMethod | None" = None,
    target_mask: Tensor | None = None,
    num_time_samples: int,
    num_replicates: int = 4,
    generator: torch.Generator,
    t_min: float = 0.0,
) -> ScoreEntropyBound:
    """Estimate the continuous-time negative evidence lower bound of the chain
    of a model that outputs a log-score (masked or uniform diffusion; SEDD).

    The target. The generative model is the continuous-time Markov chain that
    draws ``x_1`` from the process's prior at ``t = 1`` (all masks, or uniform
    tokens, at the target positions; the context positions fixed to their
    tokens) and runs to ``t = 0``, each position ``i`` jumping from its token
    ``j`` to ``y != j`` at the rate

        R_t(j -> y) = sigma(t) pi_j s(x_t, t)^i_y,    sigma = -alpha'(t) / alpha(t),

    with ``s = exp(log_score)`` of the model at the current state and the
    model's own time ``t``, and ``pi`` the prior (under absorbing diffusion
    only masked positions jump; ``docs/discrete-diffusion.md``, 6.2 and
    6.11). It is the chain that ``AnalyticScoreSampler(final_step=
    "to_zero")`` approximates on a grid: an analytic step from ``t`` to ``t -
    h`` moves a position from ``j`` to ``y`` with probability ``sigma(t) pi_j
    s_y h + O(h^2)``. The convergence of the sampler's chain to this chain as
    the grid is refined is not proven here (tests observe it on a tiny state
    space). The likelihood bounded is the probability that the chain is at
    ``x_0`` at ``t = 0``, in exact arithmetic: the result is not claimed to
    bound a sampler on a finite grid, ``final_step="denoise"``, or its
    finite-precision draws. Under absorbing diffusion a position still
    masked at ``t = 0`` does not count as ``x_0``; the sampler's last step
    draws such positions, which can only add probability to ``x_0``.

    The bound (SEDD's Theorem 3.6, Lou et al., 2024; ``docs/discrete-diffusion.md``,
    6.1, 6.3 and 6.11): for the targets ``x_0`` given the context,

        NELBO(x_0) = KL(q(x_1 | x_0) || pi^L)
            + int_0^1 E_{x_t ~ q(x_t | x_0)} [ sum_i l_SE(t, x_t, x_0, s) ] dt,

    the prior and diffusion terms, with ``l_SE`` the score entropy of the
    model's schedule and score at the target positions
    (:func:`dlmkit.functional.interpolating.score_entropy_from_log_score`).
    ``q`` is the variational process: under uniform diffusion the forward
    process, whose prior term is ``prior_kl`` (positive when ``alpha(1) >
    0``); under absorbing diffusion the forward process conditioned on every
    target position masked at ``t = 1`` (each masked with probability ``(1 -
    alpha(t)) / (1 - alpha(1))``, the conditioning of
    ``masked_diffusion_nelbo``), whose prior term is 0. The integrand under
    this conditioning is the path-KL integrand of the conditioned process,
    ``l_SE`` of the conditioned schedule ``alpha~ = (alpha - alpha(1)) / (1 -
    alpha(1))`` and the score ``s~ = s (alpha - alpha(1)) / alpha`` (which
    keeps the rate ``sigma s``); at every masked position it equals ``l_SE``
    of the model's own schedule and score (``docs/discrete-diffusion.md``,
    6.11), which is what is
    computed: only the masks are drawn from the conditioned process.

    Estimator. ``R = num_replicates`` independent replicates. In each, the
    prior term is exact; the diffusion integral is stratified over ``K =
    num_time_samples`` strata as in ``masked_diffusion_nelbo``
    (:func:`stratified_times`: for stratum ``k`` and each sequence ``v ~
    U[0, 1)`` in float64 and ``t = t_min + (1 - t_min)(1 - (k + v) / K)``,
    float32), ``x_t`` is drawn once from ``q`` at that ``t``, the model is
    called on it at ``t``, and the score entropy of the target positions
    (computed in float64 from the float64 schedule at the float32 time) is
    multiplied by ``(1 - t_min) / K``. ``x_t`` is drawn with a float64
    uniform per position against the float64 probability of changing it,
    ``(1 - alpha(t)) / (1 - alpha(1))`` (masking) or ``1 - alpha(t)``
    (redrawing uniformly over the ``V`` tokens), from the schedule's
    ``one_minus_alpha`` (an error of at most ``2^-53``; under uniform
    diffusion also a uniform token per position). Draws, in this order per
    replicate, from ``generator``: the ``[K, B]`` offsets ``v``; then, for
    each stratum in turn, ``x_t``. A replicate's estimate is the sum of the
    prior and the strata over the batch divided by the number of target
    tokens; ``value`` is the mean of the replicates and ``standard_error``
    their standard deviation over ``sqrt(R)``.

    Ideal estimator and implementation. With ``t_min = 0`` the ideal
    estimator (times uniform within their strata, exact arithmetic) is
    unbiased: its expectation is the bound above. The implementation is a
    finite-precision approximation of it: each time is rounded to float32
    before the schedule and the model see it, and ``x_t`` is drawn with
    float64 uniforms. The size of the effect of this rounding on the
    expectation is not quantified: no bound on it is derived. In the tests
    (stand-ins that vary slowly in ``t``) the truncated estimates agree with
    the exact values within Chebyshev tolerances of about 3% and 6%; the
    tests do not isolate the effect of the rounding, and this agreement does
    not bound it.

    Heavy tail and infinite values. The ideal estimator's variance is not
    finite in general: under absorbing
    diffusion with the log-linear schedule a target is masked with
    probability about ``t`` and its score entropy is then about ``c / t``,
    the tail of ``masked_diffusion_nelbo``; under uniform diffusion a
    position with ``x_t != x_0`` (probability about ``t``) contributes about
    ``log(1 / t) / t``. ``standard_error`` describes the spread of the ``R``
    replicates that were drawn: it is not a confidence interval, and it tends
    to understate the error when no replicate drew a rare small time. The
    bound itself can be infinite: a score of exactly 0 (``log_score =
    -inf``) where the variational process has a positive reverse rate makes
    that draw's score entropy ``+inf``, and the row's estimate, the replicate
    and ``value`` are then ``inf`` (not NaN) and ``standard_error`` NaN; and
    whether the integral is finite for a given score is not decided by the
    estimator: a bounded score alone does not make it finite, and
    finiteness depends on the integrability of the full expected path-KL
    integrand near ``t = 0`` (``docs/discrete-diffusion.md``, 6.10 and
    6.11).

    Times where ``alpha(t)`` rounds to 1. The score entropy is computed for
    ``alpha(t) < 1``; a drawn time at which the schedule's float64
    ``alpha(t)`` is 1 raises ``ValueError``. The threshold depends on the
    schedule: for ``alpha(t) = 1 - (1 - eps) t`` it is about ``2^-54 / (1 -
    eps)`` (``5.6e-17`` for ``eps = 1e-3``, ``5.6e-5`` for ``eps = 1 -
    1e-12``), up to the float32 rounding of the time. With ``t_min`` above
    it no draw is affected. Otherwise, while it lies in the lowest stratum,
    each draw there falls below it with probability about ``K (t* - t_min)
    / (1 - t_min)`` for the threshold ``t*``, so a call fails with
    probability about ``B R K (t* - t_min) / (1 - t_min)`` when that is
    small. The remedies, in order: when the threshold is tiny, run again
    with another seed; otherwise raise ``t_min`` above it (the result is then
    a truncated estimate, named as such), or use a schedule for which
    ``alpha(t) < 1`` is representable over the range. The generator is not
    restored on this failure: the offsets of the current replicate, and the
    draws of the earlier replicates and of the earlier strata of the current
    one, have been drawn, and the model has been called for those strata.

    Cut-off. With ``t_min > 0`` the times are drawn on ``(t_min, 1]`` and the
    diffusion term estimates ``int_{t_min}^1``; the result is then not an
    upper bound (:attr:`ScoreEntropyBound.truncated`). The default is 0.

    Args:
        model: The model, as ``method.bind`` takes it (a training wrapper
            included). :func:`check_score_entropy_bound` must accept it with
            the method.
        method: The method to predict with, used as given. When it is left
            out, the one that the model's class declares
            (``default_method()``).
        input_ids: Clean tokens ``[B, L]`` long; every row is one sequence of
            length ``L`` (no padding).
        target_mask: ``[B, L]``, True at the positions to score; the others
            are context, kept clean and not scored, which bounds ``-log
            p(targets | context)`` of the chain with the context fixed.
            Absorbing diffusion only. By default every position.
        num_time_samples: ``K``, the strata per replicate, at least 1.
        num_replicates: ``R``, at least 1 (at least 2 for a standard error).
        generator: The generator of every random number, on the device of
            ``input_ids``.
        t_min: The lower cut-off of the times, in ``[0, 1)``; not the bound
            unless 0.

    Raises:
        IncompatibleComponentsError: If the bound does not apply to the model
            (:func:`check_score_entropy_bound`), or the target mask leaves
            context under uniform diffusion.
        ValueError: For counts below 1, a ``t_min`` outside ``[0, 1)``, a
            mask of another shape, a row without a target, a token outside
            the vocabulary or holding the mask token, a generator on another
            device, or a score with a NaN or ``+inf`` where it is read.
        TypeError: For counts that are not integers, or tokens that are not
            ``torch.long``. If the model is already bound to a method or made
            by hand (:func:`~dlmkit.evaluation.evaluate_bound` takes these,
            with the task ``ScoreEntropyLikelihoodBound``), or ``method`` is left
            out and the model's class declares no default.

    The checks of the model's components (:func:`check_score_entropy_bound`,
    whose probe of the prior uses a fresh generator), the counts and the
    inputs are made before any random number is drawn from ``generator`` or
    the model is called. The checks that need a prediction (a missing
    ``log_score``, a prior that does not match the family, a NaN or ``+inf``
    in the score where it is read) can only raise after a draw of ``x_t``
    and a model call. The refusal of a time whose ``alpha(t)`` rounds to 1
    raises after the current replicate's offsets are drawn and before the
    failing stratum's draw of ``x_t`` and its model call, so it can come
    before any model call (in the first stratum that meets such a time) or
    after the earlier strata's draws and calls. The model is put in eval
    mode without gradients and its modes are restored afterwards, as the
    samplers do.
    """
    from dlmkit.methods._entry import bind_for

    return _score_entropy_nelbo(
        bind_for(model, method, entry="score_entropy_nelbo"),
        input_ids,
        target_mask=target_mask,
        num_time_samples=num_time_samples,
        num_replicates=num_replicates,
        generator=generator,
        t_min=t_min,
    )


def _score_entropy_nelbo(
    model: object,
    input_ids: Tensor,
    *,
    target_mask: Tensor | None = None,
    num_time_samples: int,
    num_replicates: int = 4,
    generator: torch.Generator,
    t_min: float = 0.0,
) -> ScoreEntropyBound:
    """:func:`score_entropy_nelbo` for a model bound to its method, or one
    made by hand."""
    from dlmkit.samplers.base import sampling_mode

    process = _check_score_entropy_bound(model)
    num_time_samples = _positive_int("num_time_samples", num_time_samples)
    num_replicates = _positive_int("num_replicates", num_replicates)
    if isinstance(t_min, bool) or not 0.0 <= float(t_min) < 1.0:
        raise ValueError(f"t_min must be in [0, 1), got {t_min!r}")
    low = float(t_min)
    target, tokens_per_sequence = _check_inputs(
        process, model, input_ids, target_mask, generator
    )
    num_tokens = int(tokens_per_sequence.sum())
    scored = cast(_ScoreModel, model)
    absorbing = isinstance(process, MaskedDiffusion)
    interpolating = cast(Any, process)
    schedule = interpolating.schedule
    device = input_ids.device
    one = torch.ones(1, dtype=torch.float64, device=device)
    alpha_one = float(schedule.alpha(one)[0])
    rest_one = schedule.one_minus_alpha(one)
    vocab_size = None if absorbing else operator.index(interpolating.vocab_size)
    batch = input_ids.shape[0]
    diffusion = torch.zeros(num_replicates, batch, dtype=torch.float64)
    log_pi: Tensor | None = None

    def integrand(t: Tensor) -> Tensor:
        """Draw ``x_t`` at the times ``t`` (``[B]`` float32), predict, and
        return the score entropy of each row on the CPU, float64."""
        nonlocal log_pi
        t64 = t.to(torch.float64)
        alpha = schedule.alpha(t64)
        if not bool((alpha < 1).all()):
            raise ValueError(
                f"a drawn time, {float(t.min())!r}, is below the time at which "
                "alpha(t) of the model's schedule rounds to 1 in float64 (about "
                "2^-54 / (1 - eps) for the log-linear schedule), where the score "
                "entropy is not computed. If that threshold is tiny, run again "
                "with another seed; otherwise raise t_min above it (the result is "
                "then a truncated estimate, named as such) or use a schedule for "
                "which alpha(t) < 1 is representable over the range"
            )
        rest = schedule.one_minus_alpha(t64)
        change = (
            all_mask_conditioned_mask_probability(rest, rest_one) if absorbing else rest
        )
        xt = _draw(process, input_ids, change, target, vocab_size, generator)
        log_score = scored.predict(DiffusionState(x=xt, t=t)).log_score
        if log_score is None:
            raise IncompatibleComponentsError("the prediction has no log_score")
        if log_pi is None:
            size = log_score.shape[-1]
            log_pi = interpolating.prior_log_probs(
                size, dtype=torch.float64, device=device
            )
            check_prior_log_probs(
                _BOUND,
                process=process,
                log_pi=log_pi,
                vocab_size=size,
                dtype=torch.float64,
            )
        if log_score.dtype not in (torch.float32, torch.float64):
            raise ValueError(
                f"the prediction's log_score must be float32 or float64, got "
                f"{log_score.dtype}"
            )
        value = score_entropy_from_log_score(
            log_score.detach().to(torch.float64),
            input_ids,
            xt,
            alpha,
            rest,
            schedule.alpha_prime(t64),
            log_pi,
            target,
        )
        return value.to(device="cpu", dtype=torch.float64)

    with sampling_mode(model):
        for r in range(num_replicates):
            offsets = torch.rand(
                num_time_samples,
                batch,
                dtype=torch.float64,
                device=device,
                generator=generator,
            )
            for k in range(num_time_samples):
                t = stratified_times(offsets[k], k, num_time_samples, low)
                diffusion[r] += integrand(t) * ((1 - low) / num_time_samples)
        assert log_pi is not None
        if absorbing:
            # The conditioned process is all masks at t = 1, as the chain's
            # start: its prior term is 0 at every position.
            prior = torch.zeros(batch, dtype=torch.float64)
        else:
            ends = (
                schedule.alpha(one).expand(batch),
                rest_one.expand(batch),
            )
            prior = prior_kl(input_ids, *ends, log_pi, target).to(
                device="cpu", dtype=torch.float64
            )
    estimates = prior[None] + diffusion
    replicates = estimates.sum(dim=1) / num_tokens
    per_sequence = estimates.mean(dim=0) / tokens_per_sequence.to(torch.float64)
    return ScoreEntropyBound(
        value=float(replicates.mean().item()),
        standard_error=_standard_error(replicates),
        replicates=replicates,
        sequence_estimates=estimates,
        per_sequence=per_sequence,
        prior=prior,
        diffusion=diffusion,
        tokens_per_sequence=tokens_per_sequence,
        num_tokens=num_tokens,
        num_time_samples=num_time_samples,
        t_min=low,
        alpha_one=alpha_one,
        absorbing=absorbing,
    )
