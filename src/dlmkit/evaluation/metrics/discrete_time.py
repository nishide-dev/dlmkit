"""A Monte Carlo upper bound on the negative log-likelihood of the finite-step
chain of ``InterpolatingAncestralSampler`` (masked and uniform diffusion)."""

import math
import operator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, cast

import torch
from torch import Tensor, nn

from dlmkit._family import check_prior_log_probs
from dlmkit.evaluation.metrics.perplexity import perplexity
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.interpolating import (
    _log_pi,
    _support,
    posterior_kl,
    prior_kl,
)
from dlmkit.functional.masked import all_mask_conditioned_mask_probability
from dlmkit.parameterizations.base import Parameterization
from dlmkit.processes.base import GenerativeProcess
from dlmkit.processes.masked import MaskedDiffusion
from dlmkit.processes.uniform import UniformDiffusion
from dlmkit.types import DiffusionState, Prediction

if TYPE_CHECKING:
    from dlmkit.methods.method import DiffusionMethod

KL_ROUNDING_TOLERANCE = 1e-10
"""The largest negative value, in nats, accepted for one position's step KL
as rounding; it is set to 0.

Each step KL is non-negative in exact arithmetic. It is computed in float64
(:func:`dlmkit.functional.interpolating.posterior_kl` on the prediction
renormalized in float64) as a sum over the states of ``q_k log(q_k / p_k)``.
A KL is near 0 only where ``p`` is near ``q``, where the logarithms of the
ratios are near 0; the pieces they are formed from are logarithms of the
schedule's values and of probabilities near ``q``'s. The prediction's
log-probabilities themselves can be as large in magnitude as float32
allows (``log_softmax`` of logits ``[0, -1000]`` gives ``[0, -1000]``), but
a token whose log-probability is that far from ``q``'s makes the KL large,
not near 0. The negative residuals measured against references in 60 to
120 decimal digits (log-probabilities down to ``-3.4e38`` in float32 and
float64, ``eps`` up to ``1 - 1e-6``, steps from ``t = 1e-30`` to 0 and of
``2^-24`` near ``t = 0.5``, 3 to 50 states) were at most ``3.6e-15`` in
magnitude, and the absolute errors at most ``4.7e-15``; the tolerance
leaves a margin above ten thousand over these measurements. It is a
tolerance set from measurements, not a proven bound on the rounding. A value
below ``-KL_ROUNDING_TOLERANCE`` is treated as a numerical failure of the
computation, not a property of the model: it raises ``RuntimeError`` instead
of being clamped."""

ESTIMAND = {
    "generative_model": "the ideal-transition chain of "
    "InterpolatingAncestralSampler on its grid: x at t = 1 drawn from the "
    "process's prior (target positions; context positions fixed), then at "
    "each grid step from t to the next time s every position drawn from "
    "p(x_s | x_t) = sum_v q(x_s | x_t, x_0 = v) p(v | x_t, t), the last step "
    "to s = 0 (the grid's last time replaced by 0)",
    "transition": "exact (ideal) probabilities, with the prediction "
    "renormalized in float64; not the distribution of the float32 "
    "categorical draws of the implementation",
    "variational_process": "uniform diffusion: the forward process; absorbing "
    "diffusion: the forward process conditioned on every target position "
    "masked at t = 1 (the forward process itself when alpha(1) = 0)",
    "terms": "prior KL(q(x_1 | x_0) || pi), the step KLs of the steps from "
    "t_i to t_(i-1) for i = 2..T, and the reconstruction -log p(x_0 | x_t_1)",
    "time": "discrete",
    "network_time": "the grid times, as the sampler feeds them",
}
"""What :func:`discrete_time_nelbo` estimates, as the task
``DiscreteTimeLikelihoodBound`` records it (with the sampler's configuration,
the chain's times, the counts and, among the metrics, ``alpha_one``)."""


class _ChainModel(Protocol):
    @property
    def process(self) -> GenerativeProcess: ...

    @property
    def parameterization(self) -> Parameterization: ...

    @property
    def representation(self) -> nn.Module | None: ...

    def predict(self, state: DiffusionState) -> Prediction: ...


def _standard_error(replicates: Tensor) -> float:
    if replicates.numel() < 2:
        return math.nan
    return float(replicates.std().item()) / math.sqrt(replicates.numel())


@dataclass(frozen=True)
class DiscreteTimeBound:
    """What :func:`discrete_time_nelbo` returns: a Monte Carlo estimate of
    the discrete-time bound of the chain of an
    ``InterpolatingAncestralSampler``, with its three terms.

    The expectation of :attr:`value` is the negative evidence lower bound of
    that chain (see :func:`discrete_time_nelbo` for the chain, the
    variational process and the assumptions): an upper bound on the chain's
    negative log-likelihood of the targets given the context, per target
    token. That is a property of this estimator under its stated
    assumptions, not of a single estimate: one replicate, and one sequence's
    estimate, may lie below the negative log-likelihood.

    Attributes:
        value: The estimate in nats per target token: the mean of
            ``replicates``. ``inf`` when a draw met a prediction that gives a
            required token probability 0.
        standard_error: The sample standard deviation of ``replicates`` over
            ``sqrt(R)`` (``nan`` for one replicate, or when a replicate is
            infinite).
        replicates: ``[R]`` float64, each independent replicate's estimate in
            nats per target token.
        sequence_estimates: ``[R, B]`` float64, each replicate's estimate of
            each sequence's bound in nats (summed over its target tokens):
            ``prior + diffusion + reconstruction``. A Monte Carlo estimate of
            the bound, not a negative log-likelihood.
        per_sequence: ``[B]`` float64, each sequence's estimate in nats per
            target token of the sequence, averaged over the replicates.
        prior: ``[B]`` float64, the prior term of each sequence, exact (no
            draw): ``KL(q(x_1 | x_0) || pi)`` summed over the target
            positions; 0 under absorbing diffusion.
        diffusion: ``[R, B]`` float64, each replicate's estimate of the sum of
            the step KLs of the steps ``i = 2..T`` (0 for ``T = 1``).
        reconstruction: ``[R, B]`` float64, each replicate's estimate of
            ``-log p(x_0 | x_{t_1})`` over the target positions.
        tokens_per_sequence: ``[B]`` int64, the target tokens of each row.
        num_tokens: The target tokens of the batch.
        num_steps: ``T``, the chain's steps.
        num_step_samples: The strata over the steps ``2..T`` per replicate
            (0 for ``T = 1``).
        times: The chain's times, ``T + 1`` floats decreasing from 1 to 0:
            the sampler's grid times (the times the network reads, float32
            values) with its last time replaced by 0.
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
    reconstruction: Tensor
    tokens_per_sequence: Tensor
    num_tokens: int
    num_steps: int
    num_step_samples: int
    times: tuple[float, ...]
    alpha_one: float
    absorbing: bool

    @property
    def nelbo(self) -> float:
        """The estimate (:attr:`value`)."""
        return self.value

    @property
    def bits_per_token(self) -> float:
        """``value / ln 2``."""
        return self.value / math.log(2)

    @property
    def perplexity_bound(self) -> float:
        """``exp(value)``: an upper bound on the chain's perplexity of the
        targets in expectation over the estimate's draws only through
        Jensen's inequality (``exp`` of an unbiased estimate is not unbiased
        for ``exp`` of the bound); ``inf`` on overflow."""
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

    @property
    def reconstruction_term(self) -> float:
        """The reconstruction term's estimate in nats per target token."""
        return float(self._per_token(self.reconstruction).mean().item())

    def to_dict(self) -> dict[str, float | int]:
        """The scalars, for an evaluation record."""
        return {
            "discrete_time_nelbo": self.value,
            "discrete_time_nelbo_standard_error": self.standard_error,
            "discrete_time_bits_per_token": self.bits_per_token,
            "discrete_time_perplexity_bound": self.perplexity_bound,
            "discrete_time_nelbo/prior": self.prior_term,
            "discrete_time_nelbo/diffusion": self.diffusion_term,
            "discrete_time_nelbo/diffusion_standard_error": _standard_error(
                self._per_token(self.diffusion)
            ),
            "discrete_time_nelbo/reconstruction": self.reconstruction_term,
            "discrete_time_nelbo/reconstruction_standard_error": _standard_error(
                self._per_token(self.reconstruction)
            ),
            "alpha_one": self.alpha_one,
            "num_replicates": int(self.replicates.numel()),
            "num_step_samples": self.num_step_samples,
            "num_steps": self.num_steps,
            "num_tokens": self.num_tokens,
        }


def check_discrete_time_bound(
    model: nn.Module, *, sampler: object, method: "DiffusionMethod | None" = None
) -> GenerativeProcess:
    """Check that :func:`discrete_time_nelbo` applies to ``model`` with
    ``method`` and ``sampler`` (all as that function takes them).

    The bound is derived for the chain that ``sampler`` defines with
    ``model``'s predictions; this checks, in order, and raises
    ``IncompatibleComponentsError`` naming the first violation:

    1. The sampler is an ``InterpolatingAncestralSampler`` (that class, not a
       subclass, which could change the transition or the last step), with
       ``final_step="to_zero"``: its last step is then the sampled transition
       to ``s = 0`` from the grid's second-to-last time, and it has no
       temperature and no other modification of the transition. The other
       final steps draw another chain (``"stop"`` ends at ``t_end > 0``,
       ``"denoise"`` adds a step from ``t_end`` to 0, ``"greedy"`` replaces it
       with an argmax), for which this bound is not derived.
       ``sampling_dtype`` is accepted with every value: it changes the
       arithmetic of the draws, not the chain's transitions.
    2. The process is the library's ``MaskedDiffusion`` or
       ``UniformDiffusion`` (or a subclass that keeps their forward process,
       ``corrupt`` and ``sample_prior``, which are not inspected):
       ``HasInterpolatingMarginal`` alone names the marginal but does not
       prove how a process corrupts or draws its prior, and the bound needs
       the forward marginal, the posterior and the prior exactly.
    3. A model of tokens, without a representation.
    4. A parameterization that provides ``log_probs`` (a model of the score,
       which provides ``log_score``, is refused: this sampler does not take
       it).
    5. What the sampler itself checks when sampling starts
       (``InterpolatingAncestralSampler.check``): the declarations, a
       log-linear schedule whose class overrides none of ``alpha``,
       ``alpha_prime`` and ``one_minus_alpha``, for absorbing diffusion a
       parameterization that guarantees ``zero_mask_probability``, and an
       objective that requires no attention structure (block diffusion is
       bounded by ``masked_diffusion_nelbo(..., block_size=...)``).
    6. For absorbing diffusion, an all-mask prior (``sample_prior``, drawn
       with a fresh generator).

    The sampler's grid is checked again (it starts at 1 and decreases; the
    last time may be 0), with ``ValueError`` if it breaks the rules.

    A network conditioned on the total noise ``-log alpha(t)`` is accepted:
    the chain's predictions are the network's at the grid times, which all
    lie in ``(0, 1]``, and a model conditioned on the total noise is refused
    at assembly unless that noise is finite at ``t = 1`` (and so at every
    earlier time); the estimator feeds the network the grid times, as the
    sampler does.

    Returns:
        The method's process.

    Raises:
        IncompatibleComponentsError: If the model and the method do not fit,
            or naming the first violated assumption.
        ValueError: If the sampler's grid breaks its rules.
        TypeError: For the model and the method, as
            :func:`discrete_time_nelbo`.
    """
    from dlmkit.methods._entry import bind_for

    return _check_discrete_time_bound(
        bind_for(model, method, entry="check_discrete_time_bound"), sampler
    )


def _check_discrete_time_bound(model: object, sampler: object) -> GenerativeProcess:
    """:func:`check_discrete_time_bound` for a model bound to its method, or
    one made by hand."""
    from dlmkit.samplers._options import grid_times
    from dlmkit.samplers.interpolating import InterpolatingAncestralSampler

    if type(sampler) is not InterpolatingAncestralSampler:
        raise IncompatibleComponentsError(
            "the discrete-time likelihood bound is derived for the chain of "
            "InterpolatingAncestralSampler (that class itself, whose last step is "
            f"the sampled transition to t = 0), got {type(sampler).__name__}; "
            "another sampler, or a subclass, may draw another chain"
        )
    if sampler.final_step != "to_zero":
        raise IncompatibleComponentsError(
            "the discrete-time likelihood bound is derived for the chain of "
            "InterpolatingAncestralSampler with final_step 'to_zero' (its last "
            "step the sampled transition to t = 0), got final_step "
            f"{sampler.final_step!r}, which draws another chain"
        )
    process = getattr(model, "process", None)
    if not isinstance(process, MaskedDiffusion | UniformDiffusion):
        raise IncompatibleComponentsError(
            "the discrete-time likelihood bound needs the forward marginal, the "
            "posterior and the prior of the process exactly; it is derived for "
            "MaskedDiffusion and UniformDiffusion (or subclasses keeping their "
            f"forward process), got {type(process).__name__}. HasInterpolatingMarginal "
            "names the marginal but does not prove how a process corrupts or "
            "draws its prior"
        )
    if getattr(model, "representation", None) is not None:
        raise IncompatibleComponentsError(
            "the discrete-time likelihood bound is for models of tokens, without "
            "a representation"
        )
    parameterization = getattr(model, "parameterization", None)
    if "log_probs" not in tuple(getattr(parameterization, "provides", ())):
        raise IncompatibleComponentsError(
            f"the parameterization {type(parameterization).__name__} does not "
            "provide log_probs, which the chain of InterpolatingAncestralSampler "
            "and its discrete-time bound read"
        )
    sampler.check(cast(Any, model))
    if isinstance(process, MaskedDiffusion):
        prior = process.sample_prior(
            (1, 4), device=torch.device("cpu"), generator=torch.Generator()
        )
        if not bool((prior == process.mask_token_id).all()):
            raise IncompatibleComponentsError(
                "the process's prior is not all masks: the bound of absorbing "
                "diffusion is derived for the all-mask start"
            )
    grid_times(sampler.time_grid, torch.device("cpu"), start_at_one=True)
    return process


def check_step_samples(num_step_samples: object, num_steps: int) -> int:
    """``num_step_samples`` resolved for a chain of ``num_steps`` steps:
    ``None`` gives ``T - 1`` (every step of ``2..T`` in each replicate); an
    integer must lie in ``[1, T - 1]``, or be 0 when ``T = 1`` (there is no
    step to stratify).

    Raises:
        TypeError: If it is neither ``None`` nor an integer.
        ValueError: If it is out of range.
    """
    if num_step_samples is None:
        return num_steps - 1
    if isinstance(num_step_samples, bool) or not isinstance(num_step_samples, int):
        raise TypeError(
            f"num_step_samples must be an integer or None, got {num_step_samples!r}"
        )
    low = 1 if num_steps > 1 else 0
    if not low <= num_step_samples <= num_steps - 1:
        raise ValueError(
            f"num_step_samples must be in [{low}, {num_steps - 1}] for a chain of "
            f"{num_steps} step(s) (one stratum per step of 2..T at most), got "
            f"{num_step_samples}"
        )
    return num_step_samples


def chain_times(sampler: object, device: torch.device) -> Tensor:
    """The times the network reads, ``[T]``: the sampler's grid times but the
    last (float32 values, as the grid gives them), from ``t = 1`` down. The
    chain's last step goes from the last of them to ``s = 0``."""
    from dlmkit.samplers._options import grid_times

    grid = grid_times(cast(Any, sampler).time_grid, device, start_at_one=True)
    return grid[:-1]


def chain_schedule(process: object, times: Tensor) -> tuple[Tensor, Tensor]:
    """The float64 schedule of the chain on ``times`` (from
    :func:`chain_times`), computed as the sampler computes it.

    Returns:
        ``[T, 5]``: for each of the sampler's steps ``i = 0 .. T - 1`` (from
        ``times[i]`` to the next time, the last to ``s = 0``), ``alpha_s``,
        ``1 - alpha_s``, ``alpha_t``, ``1 - alpha_t`` and ``alpha_s -
        alpha_t``; and ``[T]``, the variational process's probability of
        changing a target position at ``times[i]``: under absorbing diffusion
        the mask probability conditioned on the all-mask end, ``(1 -
        alpha(t)) / (1 - alpha(1))``, under uniform diffusion the probability
        ``1 - alpha(t)`` of a redraw.
    """
    from dlmkit.samplers.interpolating import _schedule_to_zero, _step_values

    grid = torch.cat([times, times.new_zeros(1)])
    alpha, one_minus_alpha = _schedule_to_zero(
        cast(Any, process), grid, keep_last=False
    )
    count = times.shape[0]
    table = torch.stack(
        [torch.stack(_step_values(alpha, one_minus_alpha, i)) for i in range(count)]
    )
    if isinstance(process, MaskedDiffusion):
        change = all_mask_conditioned_mask_probability(
            one_minus_alpha[:count], one_minus_alpha[0]
        )
    else:
        change = one_minus_alpha[:count]
    return table, change


def _strata(num_steps: int, num_step_samples: int) -> list[tuple[int, int]]:
    """The strata over the sampler's step indices ``0 .. T - 2`` (the steps
    ``i = T .. 2`` of the bound), contiguous, sizes as equal as possible, as
    ``(first, end)`` pairs."""
    count = num_steps - 1
    return [
        (k * count // num_step_samples, (k + 1) * count // num_step_samples)
        for k in range(num_step_samples)
    ]


def _draw(
    process: GenerativeProcess,
    x0: Tensor,
    probability: Tensor,
    target: Tensor,
    vocab_size: int | None,
    generator: torch.Generator,
) -> Tensor:
    """``x_t`` of the variational process: each target position changed with
    ``probability`` (``[B]`` float64): masked under absorbing diffusion,
    redrawn uniformly over the ``V`` tokens (its own included) under uniform
    diffusion. A float64 uniform per position (and, under uniform diffusion,
    a uniform token per position) is drawn for every position."""
    u = torch.rand(x0.shape, dtype=torch.float64, device=x0.device, generator=generator)
    hit = (u < probability[:, None]) & target
    if isinstance(process, MaskedDiffusion):
        return torch.where(hit, process.mask_token_id, x0)
    assert vocab_size is not None
    new = torch.randint(0, vocab_size, x0.shape, device=x0.device, generator=generator)
    return torch.where(hit, new, x0)


def step_kl(
    log_probs: Tensor,
    x0: Tensor,
    xt: Tensor,
    values: tuple[Tensor, ...],
    log_pi: Tensor,
    target: Tensor,
) -> Tensor:
    """The step KL of each row, ``[B]`` float64: ``sum_i KL(q(x_s^i | x_t,
    x_0) || p(x_s^i | x_t))`` over the target positions, with ``p`` the
    posterior mixture of the prediction (the sampler's transition).

    ``log_probs`` (float32 or float64) is checked where it is used by the
    rules the sampler applies (no NaN, ``-inf`` at the mask token under
    absorbing diffusion, normalized within ``(V + 8) eps`` of its dtype),
    then renormalized in float64; ``values`` are the five float64 schedule
    quantities of the step (``[B]``) and ``log_pi`` the float64 prior. Each
    position's KL is computed by
    :func:`dlmkit.functional.interpolating.posterior_kl` in float64; a value
    in ``[-KL_ROUNDING_TOLERANCE, 0)`` is set to 0, and a lower one, a
    numerical failure of the computation, raises.

    Raises:
        ValueError: For a prediction of another dtype or shape, or one that
            breaks the rules where it is used.
        RuntimeError: For a per-position KL computed below
            ``-KL_ROUNDING_TOLERANCE`` (a numerical failure, to be reported).
    """
    batch, length = x0.shape
    if log_probs.dtype not in (torch.float32, torch.float64):
        raise ValueError(
            "the prediction's log_probs must be float32 or float64, as the "
            f"sampler requires, got {log_probs.dtype}"
        )
    size = log_pi.shape[0]
    if log_probs.shape != (batch, length, size):
        raise ValueError(
            f"log_probs must be [B, L, V] = {[batch, length, size]}, got "
            f"{list(log_probs.shape)}"
        )
    _, mask_index = _log_pi(log_pi, xt.device)
    used = target & ~torch.isneginf(log_pi[xt])
    _support(log_probs, used, mask_index, xt)
    log_p = log_probs.detach().to(torch.float64)
    total = torch.where(used, log_p.logsumexp(-1), 0.0)
    log_p = torch.where(used[..., None], log_p - total[..., None], log_p)
    flat = batch * length
    kl = posterior_kl(
        log_p.reshape(flat, 1, size),
        x0.reshape(flat, 1),
        xt.reshape(flat, 1),
        *(value.repeat_interleave(length) for value in values),
        log_pi,
        target.reshape(flat, 1),
    ).reshape(batch, length)
    low = kl < -KL_ROUNDING_TOLERANCE
    if bool(low.any()):
        b, i = (int(v) for v in low.nonzero()[0])
        raise RuntimeError(
            f"the step KL at position [{b}, {i}] was computed as "
            f"{kl[b, i].item()!r}, below -{KL_ROUNDING_TOLERANCE}, the tolerance "
            "for its float64 rounding: a numerical failure of the computation (a KL "
            "is non-negative). Please report it with the prediction's "
            "log-probabilities at that position, x_0, x_t and the five schedule "
            "values of the step"
        )
    return kl.clamp_min(0.0).sum(dim=-1)


def _check_inputs(
    process: GenerativeProcess,
    model: object,
    sampler: object,
    input_ids: Tensor,
    target_mask: Tensor | None,
    generator: torch.Generator,
) -> tuple[Tensor, Tensor]:
    """The target mask and the token counts, after the checks of the
    arguments (before any draw)."""
    from dlmkit.samplers.base import make_canvas, same_device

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
    if isinstance(process, MaskedDiffusion) and bool(
        (input_ids == process.mask_token_id).any()
    ):
        raise ValueError("input_ids holds the mask token")
    context = ~target
    batch, length = input_ids.shape
    if bool(context.any()):
        # The chain with context is the sampler's chain with the context as
        # its prompt: the sampler's own checks decide whether it takes it
        # (absorbing diffusion only).
        canvas = make_canvas(
            batch_size=None,
            seq_len=None,
            prompt_ids=input_ids,
            prompt_mask=context,
            device=input_ids.device,
        )
    else:
        canvas = make_canvas(
            batch_size=batch,
            seq_len=length,
            prompt_ids=None,
            prompt_mask=None,
            device=input_ids.device,
        )
    cast(Any, sampler).check_canvas(model, canvas)
    return target, counts.to(torch.int64)


def discrete_time_nelbo(
    model: nn.Module,
    input_ids: Tensor,
    *,
    sampler: object,
    method: "DiffusionMethod | None" = None,
    target_mask: Tensor | None = None,
    num_step_samples: int | None = None,
    num_replicates: int = 4,
    generator: torch.Generator,
) -> DiscreteTimeBound:
    """Estimate the discrete-time negative evidence lower bound of the chain
    of an ``InterpolatingAncestralSampler`` (masked or uniform diffusion).

    The target. ``sampler`` defines the generative model, not a way to
    generate here: its grid ``1 = g_0 > g_1 > ... > g_T`` (the last may be
    0) gives the chain's times ``t_T = 1 > t_{T-1} > ... > t_1 > t_0 = 0``
    with ``t_j = g_{T-j}`` for ``j >= 1`` (the grid's last time is replaced
    by 0, as the sampler replaces it). The chain starts from the process's
    prior at ``t = 1`` (all masks, or uniform tokens) at the target
    positions, with the context positions fixed to their tokens (the
    sampler's prompt), and at each step from ``t = t_j`` to ``s = t_{j-1}``
    draws every position from the ideal transition

        p(x_s = k | x_t) = sum_v q(x_s = k | x_t, x_0 = v) p(v | x_t, t),

    the posterior mixture of the prediction at the state and the grid time
    (:func:`dlmkit.functional.interpolating.reverse_log_probs`, the
    sampler's step), the last one to ``s = 0``. The prediction ``p`` is the
    model's ``log_probs``, renormalized in float64. With a grid of ``T``
    times plus its end, ``T`` is the number of steps and of model calls per
    generated sequence (``nfe``). The bound is derived for these exact
    probabilities. The implementation of the sampler draws categoricals from
    float32 probabilities (``torch.multinomial``), which differ from them by
    rounding, so the result is not claimed to bound the distribution of the
    finite-precision implementation.

    The bound (D3PM's, Austin et al., 2021, on the chain's grid;
    ``docs/discrete-diffusion.md``, 5.1 and 6.9): for the targets ``x_0``
    given the context,

        NELBO(x_0) = KL(q(x_1 | x_0) || pi)
            + sum_{j=2}^{T} E_{q(x_{t_j} | x_0)} KL(q(x_{t_{j-1}} | x_{t_j}, x_0)
                                                    || p(x_{t_{j-1}} | x_{t_j}))
            - E_{q(x_{t_1} | x_0)} log p(x_0 | x_{t_1}),

    the prior, diffusion and reconstruction terms, each a sum over the target
    positions. ``q`` is the variational process: under uniform diffusion the
    forward process (each position kept with probability ``alpha(t)``,
    otherwise redrawn uniformly over the ``V`` tokens), whose prior term is
    ``prior_kl`` (positive when ``alpha(1) > 0``); under absorbing diffusion
    the forward process conditioned on every target position masked at ``t =
    1`` (each masked with probability ``(1 - alpha(t)) / (1 - alpha(1))``,
    the conditioning of ``masked_diffusion_nelbo``), whose prior term is 0
    and whose posterior is that of the forward process (the reverse step
    unmasks with the same probability ``(alpha_s - alpha_t) / (1 -
    alpha_t)``). With ``alpha(1) = 0`` it is the forward process. Since the
    chain and ``q`` both start from the prior's support and the chain is the
    reverse model, ``NELBO(x_0) >= -log p(x_0 | context)`` of the chain
    (Jensen's inequality). For ``T = 1`` there is no diffusion term, and
    under absorbing diffusion the bound is the chain's negative
    log-likelihood itself.

    Estimator. ``R = num_replicates`` independent replicates. In each, the
    prior term is exact. The steps ``j = 2..T`` are split into ``K =
    num_step_samples`` contiguous strata of sizes as equal as possible; for
    each sequence one step is drawn uniformly in each stratum, ``x_{t_j}``
    is drawn once from ``q`` and the step KL is weighted by the stratum's
    size. The reconstruction term is estimated by one draw of ``x_{t_1}``
    per replicate. The network is called at the grid times (as the sampler
    calls it), once per stratum and once for the reconstruction: ``K + 1``
    calls per replicate. ``K = T - 1`` (the default) evaluates every step
    once per replicate. The estimate of each term is unbiased for the finite
    sum, so a replicate's expectation is the bound. Each per-position KL is
    computed by :func:`dlmkit.functional.interpolating.posterior_kl` in
    float64 (see :func:`step_kl`). Its variance is finite when every
    contribution of positive probability is finite (for a fixed grid and a
    deterministic predictor), so ``standard_error`` (the standard deviation
    of the replicates over ``sqrt(R)``) then estimates the spread of
    ``value``.

    Draws, in this order per replicate, from ``generator``: the step of each
    stratum, ``[B]`` per stratum (``torch.randint``); for each stratum in
    turn ``x_{t_j}``; then ``x_{t_1}``. Each ``x_t`` is drawn with a float64
    uniform per position against the float64 probability of changing it (an
    error of at most ``2^-53``), and under uniform diffusion a uniform token
    per position.

    Infinite values. A prediction that gives a token the variational
    process requires probability 0 (``p(x_0) = 0`` at a masked target
    position, or at the reconstruction step) makes that draw's KL ``+inf``:
    the row's estimate, the replicate and ``value`` are then ``inf`` (not
    NaN) and ``standard_error`` is NaN. A draw that leaves a step's KL
    exactly 0 (an unmasked position under absorbing diffusion, whose
    prediction is not read) contributes exactly 0.

    Args:
        model: The model, as ``method.bind`` takes it (a training wrapper
            included). :func:`check_discrete_time_bound` must accept it with
            the method and ``sampler``.
        input_ids: Clean tokens ``[B, L]`` long; every row is one sequence of
            length ``L`` (no padding).
        sampler: The ``InterpolatingAncestralSampler`` whose chain is bounded
            (its grid). It is not called, and it is required: a default
            sampler of the model's class is not read, because the sampler
            defines what is bounded.
        method: The method to predict with, used as given. When it is left
            out, the one that the model's class declares
            (``default_method()``).
        target_mask: ``[B, L]``, True at the positions to score; the others
            are context, kept clean and not scored, which bounds ``-log
            p(targets | context)`` of the chain with the context as its
            prompt. Absorbing diffusion only (the sampler takes a prompt
            under absorbing diffusion only). By default every position.
        num_step_samples: ``K``, strata per replicate over the ``T - 1``
            steps ``2..T``: ``None`` (the default) for ``T - 1``.
        num_replicates: ``R``, at least 1 (at least 2 for a standard error).
        generator: The generator of every random number, on the device of
            ``input_ids``.

    Raises:
        IncompatibleComponentsError: If the bound does not apply to the model
            and sampler (:func:`check_discrete_time_bound`), or the target mask
            leaves context under uniform diffusion.
        ValueError: For counts out of range, a mask of another shape, a row
            without a target, a token outside the vocabulary or holding the
            mask token, a generator on another device, or a prediction that
            breaks the support rules of the family.
        TypeError: For counts that are not integers, or tokens that are not
            ``torch.long``. If the model is already bound to a method or made
            by hand (:func:`~dlmkit.evaluation.evaluate_bound` takes these,
            with the task ``DiscreteTimeLikelihoodBound``), or ``method`` is left
            out and the model's class declares no default.

    Every check of the model's components and the sampler
    (:func:`check_discrete_time_bound`, whose probe of the prior uses a fresh
    generator), the counts and the inputs is made before any random number
    is drawn from ``generator`` or the model is called. The checks that need
    a prediction (a missing ``log_probs``, a prior that does not match the
    family, the support rules) and the rounding check of a step KL can only
    raise later, after draws and model calls. The model is put
    in eval mode without gradients and its modes are restored afterwards, as
    the sampler does.
    """
    from dlmkit.methods._entry import bind_for

    return _discrete_time_nelbo(
        bind_for(model, method, entry="discrete_time_nelbo"),
        input_ids,
        sampler=sampler,
        target_mask=target_mask,
        num_step_samples=num_step_samples,
        num_replicates=num_replicates,
        generator=generator,
    )


def _discrete_time_nelbo(
    model: object,
    input_ids: Tensor,
    *,
    sampler: object,
    target_mask: Tensor | None = None,
    num_step_samples: int | None = None,
    num_replicates: int = 4,
    generator: torch.Generator,
) -> DiscreteTimeBound:
    """:func:`discrete_time_nelbo` for a model bound to its method, or one
    made by hand."""
    from dlmkit.samplers.base import sampling_mode

    process = _check_discrete_time_bound(model, sampler)
    if isinstance(num_replicates, bool) or not isinstance(num_replicates, int):
        raise TypeError(f"num_replicates must be an integer, got {num_replicates!r}")
    if num_replicates < 1:
        raise ValueError(f"num_replicates must be at least 1, got {num_replicates}")
    device = input_ids.device
    times = chain_times(sampler, device)
    num_steps = times.shape[0]
    strata_count = check_step_samples(num_step_samples, num_steps)
    target, tokens_per_sequence = _check_inputs(
        process, model, sampler, input_ids, target_mask, generator
    )
    num_tokens = int(tokens_per_sequence.sum())
    chain = cast(_ChainModel, model)
    absorbing = isinstance(process, MaskedDiffusion)
    interpolating = cast(Any, process)
    table, change = chain_schedule(process, times)
    alpha_one = float(table[0, 2])
    vocab_size = None if absorbing else operator.index(interpolating.vocab_size)
    strata = _strata(num_steps, strata_count)
    batch = input_ids.shape[0]
    diffusion = torch.zeros(num_replicates, batch, dtype=torch.float64)
    reconstruction = torch.zeros(num_replicates, batch, dtype=torch.float64)
    log_pi: Tensor | None = None

    def kl_at(index: Tensor) -> Tensor:
        """Draw ``x_t`` at the chain's time ``times[index]`` (``[B]``),
        predict, and return the step KL of each row on the CPU."""
        nonlocal log_pi
        xt = _draw(process, input_ids, change[index], target, vocab_size, generator)
        state = DiffusionState(x=xt, t=times[index])
        log_probs = chain.predict(state).log_probs
        if log_probs is None:
            raise IncompatibleComponentsError("the prediction has no log_probs")
        if log_pi is None:
            size = log_probs.shape[-1]
            log_pi = interpolating.prior_log_probs(
                size, dtype=torch.float64, device=device
            )
            check_prior_log_probs(
                sampler,
                process=process,
                log_pi=log_pi,
                vocab_size=size,
                dtype=torch.float64,
            )
        values = tuple(table[index, n] for n in range(5))
        return step_kl(log_probs, input_ids, xt, values, log_pi, target).to(
            device="cpu", dtype=torch.float64
        )

    with sampling_mode(model):
        for r in range(num_replicates):
            chosen = [
                torch.randint(first, end, (batch,), device=device, generator=generator)
                for first, end in strata
            ]
            for (first, end), index in zip(strata, chosen, strict=True):
                diffusion[r] += (end - first) * kl_at(index)
            last = torch.full((batch,), num_steps - 1, device=device)
            reconstruction[r] = kl_at(last)
        assert log_pi is not None
        if absorbing:
            # The conditioned process is all masks at t = 1 (alpha~(1) = 0),
            # as the chain's start: its prior term is 0 at every position.
            end = torch.zeros(batch, dtype=torch.float64, device=device)
            ends = (end, 1 - end)
        else:
            ends = (table[0, 2].expand(batch), table[0, 3].expand(batch))
        prior = prior_kl(input_ids, *ends, log_pi, target).to(
            device="cpu", dtype=torch.float64
        )
    estimates = prior[None] + diffusion + reconstruction
    replicates = estimates.sum(dim=1) / num_tokens
    per_sequence = estimates.mean(dim=0) / tokens_per_sequence.to(torch.float64)
    return DiscreteTimeBound(
        value=float(replicates.mean().item()),
        standard_error=_standard_error(replicates),
        replicates=replicates,
        sequence_estimates=estimates,
        per_sequence=per_sequence,
        prior=prior,
        diffusion=diffusion,
        reconstruction=reconstruction,
        tokens_per_sequence=tokens_per_sequence,
        num_tokens=num_tokens,
        num_steps=num_steps,
        num_step_samples=strata_count,
        times=(*(float(t) for t in times.tolist()), 0.0),
        alpha_one=alpha_one,
        absorbing=absorbing,
    )
