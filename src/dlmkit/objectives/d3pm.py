"""The D3PM objective: the discrete-time bound (Austin et al., 2021).

It works on both processes of the discrete diffusion family, masked
(absorbing) and uniform diffusion. The math is in
``docs/discrete-diffusion.md`` ("the note"), section 5.
"""

import math
from typing import cast

import torch
from torch import Tensor

from dlmkit._family import check_interpolating_components, check_prior_log_probs
from dlmkit._validation import nonnegative_finite, positive_int
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.interpolating import posterior_kl, prior_kl
from dlmkit.objectives.base import (
    DenoisingModel,
    Objective,
    check_target_mask,
    keep_context,
    reject_target_mask,
    scored_positions,
)
from dlmkit.protocols import (
    HasInterpolatingMarginal,
    HasMaskingSchedule,
    satisfies,
)
from dlmkit.registry import register
from dlmkit.schedules.time_samplers import DiscreteTimeSampler
from dlmkit.types import LossOutput


@register("d3pm")
class D3PMObjective(Objective):
    """D3PM's discrete-time bound plus its auxiliary cross-entropy.

    The bound (the note, 5.1) on the grid ``t_i = i / T``, ``i = 0, ..., T``:

        L_vb = L_prior + sum_{i=1}^{T} l_i

    with ``L_prior = KL(q(x_1 | x_0) || pi)`` against the process's prior
    ``pi`` (what ``sample_prior`` draws from), and ``l_i = E KL(q(x_{t_{i-1}} |
    x_{t_i}, x_0) || p(x_{t_{i-1}} | x_{t_i}))`` with ``p`` the posterior
    mixture (A) of the prediction (the note, 3.4), the step that
    ``InterpolatingAncestralSampler`` takes on the grid ``LinearTimeGrid(T,
    t_end=0)``. Since ``alpha_0 = 1``, ``l_1`` is the reconstruction term
    ``-log p(x_0)`` of the prediction at ``t_1``. Under uniform diffusion the
    mixture (A) differs from the plug-in form of D3PM's eq. 4, so a uniform
    model trained with this objective is not D3PM uniform's parameterization.

    The estimate (the note, 5.2). For each sequence, the time sampler draws
    one ``t_i``; the process corrupts the data to ``x_{t_i}`` (``corrupt``
    draws from the marginal (M)); the model predicts; and the sequence's
    estimate is ``L_prior + T l_i(x_{t_i})``, with ``L_prior`` computed exactly
    (:func:`dlmkit.functional.interpolating.prior_kl`) and the KL summed
    over positions (:func:`dlmkit.functional.interpolating.posterior_kl`).
    With ``i`` uniform on ``{1, ..., T}`` for each sequence, as
    ``DiscreteTimeSampler`` draws it in both of its modes, the estimate is
    unbiased for each sequence's ``L_vb``, so the batch sum is unbiased for
    any fixed batch. A single estimate is not a bound: it may be below the
    negative log-likelihood. The schedule's values at ``t_i`` and ``t_{i-1}``
    are computed in float64 from the index (``1 - alpha`` with
    ``one_minus_alpha``, ``alpha_{t_{i-1}} - alpha_{t_i}`` as the difference of
    two ``one_minus_alpha``) and rounded to the prediction's dtype; the model
    is called with the sampler's float32 time.

    The auxiliary term (D3PM eq. 5, the note 5.2). ``lambda E[-log p(x_0 |
    x_t)]`` with the same ``t_i`` and ``x_{t_i}`` as the bound, not multiplied
    by ``T``: the literal reading of eq. 5, which writes it as an expectation
    over ``t`` and does not state the distribution. ``-log p(x_0 | x_t)`` is
    the sum over the positions that use the prediction: under masked
    diffusion the masked positions (an unmasked position's prediction is not
    read, and is 0 under SUBS's carry-over anyway), under uniform diffusion
    every valid position.

    The loss is ``(sum_b estimate_b + lambda sum_b aux_b) / N`` with ``N`` the
    number of valid tokens, as for ``MDLMObjective``; with ``lambda = 0`` the
    auxiliary term is left out of the loss (still reported as ``aux_ce``), so
    a prediction with exactly zero probability on a clean token, whose
    cross-entropy is ``+inf``, leaves the loss equal to the bound. With
    ``lambda > 0`` such a prediction makes the loss ``+inf`` (not NaN), the
    mathematical value; its gradient is not promised. The metrics are
    ``nll_bound``, the estimate of the bound per token in nats (prior and
    reconstruction terms included, auxiliary term excluded), ``bpc``
    (``nll_bound / log 2``) and ``aux_ce``, the auxiliary cross-entropy per
    token. ``nll_bound`` is not ``MDLMObjective``'s ``diffusion_loss``: that
    one averages the continuous-time integrand over ``t`` in ``[1e-3, 1]``
    and has no prior term (the note, 8); the two neither
    converge to the same value nor bound the likelihood of the same
    generative model (the note, 5.3 and 5.4).

    Besides the declarations, :meth:`check` rejects, when the model is built
    or a component is assigned, a schedule whose class overrides ``alpha``,
    ``alpha_prime`` or ``one_minus_alpha`` of ``LogLinearInterpolatingSchedule``; a
    masked process with a parameterization that does not guarantee a zero
    mask probability (such as ``SoftmaxParameterization``); and a masked
    process whose schedule has ``eps > 0``, whose prior term is infinite:
    ``x_0`` survives to ``t = 1`` with probability ``eps``, and the all-mask
    prior gives it none (the note, 5.1). Use ``LogLinearInterpolatingSchedule(eps=0)``
    there, which is D3PM's absorbing schedule ``beta_i = 1 / (T - i + 1)`` on
    the grid (the note, 4). Uniform diffusion takes any ``eps`` in ``[0, 1)``.

    Args:
        num_steps: ``T``, an integer of at least one and below ``2^23``.
            D3PM used ``T = 1000`` on text8.
        aux_weight: ``lambda``, finite and at least 0; ``0`` trains on the
            bound alone. D3PM's text8 absorbing model used ``0.01``, its
            uniform model was better with ``0`` (the note, 5.2). Kept as given.
        time_sampler: A ``DiscreteTimeSampler`` (exactly that class, not a
            subclass) with ``num_steps`` steps; defaults to
            ``DiscreteTimeSampler(num_steps)`` (stratified). No other
            distribution is accepted: the estimate is unbiased only for an
            index uniform on ``{1, ..., T}`` for each sequence, and a
            different estimator needs its own objective. A replacement set on
            the sampler instance (such as an instance attribute ``sample``),
            and a later change to its ``num_steps`` or ``low_discrepancy``,
            are not detected.

    Raises:
        TypeError: If ``num_steps`` is not an integer, ``aux_weight`` not a
            real number, or ``time_sampler`` not of the class
            ``DiscreteTimeSampler`` itself (a subclass included).
        ValueError: If ``num_steps`` is out of range, ``aux_weight`` negative,
            infinite or NaN, or ``time_sampler`` has another number of steps.
    """

    requires = (HasInterpolatingMarginal,)
    requires_prediction = ("log_probs",)

    def __init__(
        self,
        num_steps: int = 1000,
        aux_weight: float = 0.01,
        time_sampler: DiscreteTimeSampler | None = None,
    ) -> None:
        super().__init__()
        num_steps = positive_int("num_steps", num_steps)
        nonnegative_finite("aux_weight", aux_weight)
        if time_sampler is None:
            time_sampler = DiscreteTimeSampler(num_steps)
        elif type(time_sampler) is not DiscreteTimeSampler:
            raise TypeError(
                "time_sampler must be a DiscreteTimeSampler, not a subclass or "
                f"another sampler, got {type(time_sampler).__name__}: the "
                "estimator of the bound relies on the exact uniform distribution "
                "over the steps; a different estimator needs its own objective"
            )
        elif time_sampler.num_steps != num_steps:
            raise ValueError(
                f"time_sampler has {time_sampler.num_steps} steps, but num_steps "
                f"is {num_steps}"
            )
        self.num_steps = num_steps
        self.aux_weight = aux_weight
        self.time_sampler = time_sampler

    def check(
        self, *, process: object, representation: object, parameterization: object
    ) -> None:
        """Check the declarations, then the family's other conditions.

        In this order: the declarations; a schedule whose class overrides a
        method of ``LogLinearInterpolatingSchedule``; a masked process with a
        parameterization that does not guarantee a zero mask probability; a
        masked process with ``eps > 0`` (``eps`` compared as it is held).

        Raises:
            IncompatibleComponentsError: For each of the above.
            TypeError: If a declaration is malformed.
            ValueError: If a declaration names an unknown field or guarantee.
        """
        super().check(
            process=process,
            representation=representation,
            parameterization=parameterization,
        )
        check_interpolating_components(
            self, process=process, parameterization=parameterization
        )
        if satisfies(process, HasMaskingSchedule):
            eps = cast(HasInterpolatingMarginal, process).schedule.eps
            if eps != 0:
                raise IncompatibleComponentsError(
                    f"{type(self).__name__} with the absorbing process "
                    f"{type(process).__name__} requires a schedule with eps = 0, "
                    "but its LogLinearInterpolatingSchedule has "
                    f"eps = {eps}: the prior term KL(q(x_1 | x_0) || pi) is "
                    "infinite when x_0 survives to t = 1; use "
                    "LogLinearInterpolatingSchedule(eps=0)"
                )

    def _steps(self, t: Tensor) -> Tensor:
        """The index ``i`` of each time ``t = i / T``; ``ValueError`` off the grid."""
        steps = self.num_steps
        i = torch.round(t.double() * steps).long()
        on_grid = (i >= 1) & (i <= steps) & ((i.double() / steps).to(t.dtype) == t)
        if not bool(on_grid.all()):
            bad = t[~on_grid][0].item()
            raise ValueError(
                f"{type(self.time_sampler).__name__} drew t = {bad}; "
                f"D3PMObjective needs times i / {steps}, i = 1, ..., {steps}"
            )
        return i

    def forward(
        self,
        model: DenoisingModel,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        *,
        generator: torch.Generator | None = None,
        target_mask: Tensor | None = None,
    ) -> LossOutput:
        """Return the loss with metrics ``nll_bound``, ``bpc`` and ``aux_ce``.

        Args:
            model: The model whose process corrupts and whose ``predict``
                predicts.
            input_ids: Clean tokens ``[B, L]``; must have at least one valid
                token; under masked diffusion no valid position may hold the
                mask token.
            attention_mask: ``[B, L]`` bool, True at valid positions.
            target_mask: ``[B, L]`` bool, False at context positions, which
                are kept clean, attended to and not scored (masked diffusion
                only; uniform diffusion raises ``ValueError``); the loss and the
                metrics are then per scored (valid target) token.
            generator: Random number generator for the times and the
                corruption; dropout in the denoiser draws from the global
                random state.

        Raises:
            ValueError: If the batch has no valid token, a valid position
                holds the mask token, a time is off the grid, the process's
                ``prior_log_probs`` does not match it, or the prediction
                breaks the support rules of the family (the note, 3.6).
        """
        x0 = input_ids
        check_target_mask(target_mask, x0)
        # The model checked the process against `requires` when it was assembled.
        process = cast(HasInterpolatingMarginal, model.process)
        if not satisfies(process, HasMaskingSchedule):
            reject_target_mask(
                self,
                target_mask,
                "under uniform diffusion a clean context position is still read "
                "by the loss and a kept-clean position is not a state of the "
                "process",
            )
        scored = scored_positions(attention_mask, target_mask)
        num_tokens = x0.numel() if scored is None else int(scored.sum())
        if num_tokens == 0:
            what = "valid token" if target_mask is None else "valid target token"
            raise ValueError(f"the batch has no {what}")
        if satisfies(process, HasMaskingSchedule):
            is_mask = x0 == process.mask_token_id
            if attention_mask is not None:
                is_mask = is_mask & attention_mask
            if bool(is_mask.any()):
                raise ValueError("input_ids holds the mask token at a valid position")
        t = self.time_sampler.sample(x0.shape[0], device=x0.device, generator=generator)
        i = self._steps(t)
        state = model.process.corrupt(
            x0, t, attention_mask=attention_mask, generator=generator
        ).state
        state = keep_context(state, x0, target_mask)
        log_probs = model.predict(state).log_probs
        assert log_probs is not None  # `requires_prediction`; predict checks it
        dtype = log_probs.dtype
        # A prediction that is neither float32 nor float64 is rejected by
        # posterior_kl, with a message about the prediction.
        pi_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        size = log_probs.shape[-1]
        log_pi = process.prior_log_probs(size, dtype=pi_dtype, device=x0.device)
        check_prior_log_probs(
            self, process=process, log_pi=log_pi, vocab_size=size, dtype=pi_dtype
        )
        # float64 times from the index, so that alpha_s - alpha_t of adjacent
        # times keeps its precision: in float64 the difference of
        # one_minus_alpha is far more precise than float32 rounding.
        schedule = process.schedule
        t64 = i.double() / self.num_steps
        s64 = (i - 1).double() / self.num_steps
        one_minus_t = schedule.one_minus_alpha(t64)
        one_minus_s = schedule.one_minus_alpha(s64)
        sched = (
            schedule.alpha(s64),
            one_minus_s,
            schedule.alpha(t64),
            one_minus_t,
            one_minus_t - one_minus_s,
        )
        kl = posterior_kl(
            log_probs,
            x0,
            state.x,
            *(value.to(dtype) for value in sched),
            log_pi,
            scored,
        )
        end = torch.ones_like(t64)
        prior = prior_kl(
            x0,
            schedule.alpha(end).to(pi_dtype),
            schedule.one_minus_alpha(end).to(pi_dtype),
            log_pi,
            scored,
        )
        bound = (prior.to(dtype) + self.num_steps * kl).sum() / num_tokens
        aux = _cross_entropy(log_probs, x0, state.x, log_pi, scored)
        aux = aux.sum() / num_tokens
        # With lambda = 0 the term is left out, not multiplied by 0: a
        # prediction with exactly zero probability on a clean token makes the
        # cross-entropy +inf, and 0 * inf would be NaN.
        loss = bound if self.aux_weight == 0 else bound + self.aux_weight * aux
        nll_bound = bound.detach()
        return LossOutput(
            loss=loss,
            metrics={
                "nll_bound": nll_bound,
                "bpc": nll_bound / math.log(2),
                "aux_ce": aux.detach(),
            },
        )


def _cross_entropy(
    log_probs: Tensor,
    x0: Tensor,
    xt: Tensor,
    log_pi: Tensor,
    attention_mask: Tensor | None,
) -> Tensor:
    """Per-sequence ``-log p(x_0 | x_t)`` over the positions that use the prediction.

    Those are the valid positions with ``pi_{x_t} > 0``: the masked positions
    of masked diffusion, every valid position of uniform diffusion. Other
    positions are not read (``x0`` there is replaced before the gather, so an
    ignored position may hold any value).
    """
    used = ~torch.isneginf(log_pi[xt])
    if attention_mask is not None:
        used = used & attention_mask
    index = torch.where(used, x0, 0)[..., None]
    picked = log_probs.gather(-1, index)[..., 0]
    return torch.where(used, -picked, 0.0).sum(-1)
