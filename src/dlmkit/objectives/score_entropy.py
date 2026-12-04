"""The score entropy objective, with the score derived from the x0 prediction
or given by the network.

SEDD's diffusion-weighted denoising score entropy (Lou et al., 2024) on both
processes of the discrete diffusion family, masked (absorbing) and uniform
diffusion. By default the score is not an output of the network: it is
derived from the prediction of ``x_0``. With ``score_from="log_score"`` it is
the prediction's ``log_score``. The math is in ``docs/discrete-diffusion.md``
("the note"), section 6.
"""

import math
from typing import Literal, cast

import torch
from torch import Tensor

from dlmkit._family import (
    check_interpolating_components,
    check_log_score_components,
    check_prior_log_probs,
)
from dlmkit.functional.interpolating import (
    score_entropy,
    score_entropy_from_log_score,
)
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
from dlmkit.schedules.time_samplers import TimeSampler, UniformTimeSampler
from dlmkit.types import LossOutput

_SCORE_FROM = ("log_probs", "log_score")


@register("score_entropy")
class ScoreEntropyObjective(Objective):
    """Score entropy, with the score derived from ``x_0``'s prediction or given.

    The integrand (the note, 6.3) at a position, with ``q`` the marginal (M)
    at ``t``: ``sigma(t) pi_{x_t} sum_{y != x_t} [s_y - r_y log s_y +
    K(r_y)]``, ``sigma = -alpha' / alpha``, ``r_y = q(y | x_0) / q(x_t |
    x_0)``, ``K(r) = r log r - r``, and ``s`` the score (S) of the note, 6.4,
    computed from ``model.predict``'s ``log_probs``; the weight is the forward
    rate from ``y`` into ``x_t`` (SEDD's eq. 10). It is
    :func:`dlmkit.functional.interpolating.score_entropy`. Under masked
    diffusion with a prediction that puts no mass on the mask, it is the
    simplified form of the note, 6.5, ``-alpha' / (1 - alpha) (-log p(x_0))``
    at each masked position: for the same ``t``, ``x_t`` and prediction,
    pointwise ``MDLMObjective``'s integrand, so with the same time sampler
    and random numbers the two objectives give the same loss and metrics
    (within rounding: this objective takes ``1 - alpha`` from the schedule in
    float64, MDLM subtracts in the time's dtype).

    The estimate. For each sequence the time sampler draws one ``t``, the
    process corrupts the data to ``x_t``, the model predicts, and the
    sequence's value is the sum of the integrand over its positions; no
    weight is applied. The loss is the sum over the batch divided by the
    number of valid tokens, as for ``MDLMObjective``. The schedule's values
    are computed in float64 from the time (``1 - alpha`` with
    ``one_minus_alpha``) and rounded to the prediction's dtype; the model is
    called with the sampler's time.

    What it estimates: with the default ``UniformTimeSampler()``,
    whose support is ``[e, 1]``, ``e = 10^-3``, the target is, for each
    sequence, ``(1 - e)^-1 int_e^1 E_{x_t}[sum over positions l_SE] dt``, the
    average of the integrand over ``[e, 1]``, summed over the batch and
    divided by the number of valid tokens; the same truncated quantity
    ``MDLMObjective`` estimates. It is not the integral over ``(0, 1)``: the
    sampler puts no density on ``(0, e)``, and the difference depends on the
    model and is not known (the note, 8). It has no prior term, so it is not a
    bound on the negative log-likelihood: the integral becomes one only with
    the prior term ``KL(q(x_1 | x_0) || pi)`` added (the note, 6.1 and 6.3),
    which this objective does not compute (for masked diffusion with ``eps >
    0`` it is infinite).

    When the estimate is unbiased for that target. That each sequence's time
    is marginally uniform on ``[e, 1]`` is sufficient for unbiasedness for any
    fixed batch, in any order; the times of a batch need not be independent.
    ``UniformTimeSampler`` satisfies it in both modes: with independent times
    (``low_discrepancy=False``) and with the default stratification, whose
    shared offset makes each sequence's time uniform whatever its position
    (up to the float32 rounding of the times).
    This is shared with ``MDLMObjective``'s estimate (it comes from the time
    sampler, not from the objective). With a time distribution whose
    per-sequence marginal is not uniform, since no weight is applied, the
    expectation depends on how the times are drawn and may differ from the
    target.

    The metrics are ``diffusion_loss``, the estimate above in nats per token
    (the sum over the batch of each sequence's integrand at its one drawn
    ``t``, divided by the number of valid tokens; the value of the loss), and
    ``diffusion_loss_bits`` (``diffusion_loss / log 2``), with the names and
    the meaning of ``MDLMObjective``'s. With the default time sampler the
    expectation is ``(1 - e)^-1 int_e^1 E[l(t)] dt`` with ``e = 1e-3``,
    without the prior term and the contribution of ``(0, e)``; it is not a
    bound on the negative log-likelihood, and ``diffusion_loss_bits`` is not
    the likelihood in bits per character. They are not comparable with
    ``D3PMObjective``'s ``nll_bound``, which includes the prior and
    reconstruction terms of a discrete-time bound (the note, 5.3 and 8).

    The value is ``+inf`` only where the prediction puts exactly zero
    probability on a clean token at a masked position of masked diffusion
    (as for MDLM); positions with a zero forward rate, the unmasked ones of
    masked diffusion, contribute 0. At ``t = 1`` with ``eps = 0``
    (``alpha_1 = 0``) the integrand is its limit (the note, 8): weight 1
    under masked diffusion, 0 under uniform diffusion.

    With ``score_from="log_probs"`` (the default), besides the declarations,
    :meth:`check` rejects, when the model is built or a component is
    assigned, a schedule whose class overrides ``alpha``, ``alpha_prime`` or
    ``one_minus_alpha`` of ``LogLinearInterpolatingSchedule``, and a masked
    process with a parameterization that does not guarantee a zero mask
    probability (such as ``SoftmaxParameterization``). Any ``eps`` in ``[0,
    1)`` is accepted, for both processes. The paragraphs above describe this
    default; the estimate, the loss and the metrics are the same for both
    values of ``score_from``.

    The score given directly (``score_from="log_score"``). The score is the
    prediction's ``log_score`` (as ``LogScoreParameterization`` gives it), not
    derived from ``log_probs``, and ``requires_prediction`` is
    ``("log_score",)``. The integrand is the same, computed literally with
    :func:`~dlmkit.functional.interpolating.score_entropy_from_log_score`
    (the score is not normalized, so the simplified form of the note, 6.5,
    does not apply). The estimate, the loss, the metrics and their meaning
    are as above. :meth:`check` rejects the same schedule classes, but does
    not ask for a zero mask probability (the score's mask column at a masked
    position is its diagonal, which is not read), and rejects a schedule
    whose ``alpha(1)``, computed in float64, is not positive with a finite
    log, or whose ``one_minus_alpha(1)`` is not below 1: ``eps = 0``, and an
    ``eps`` so small that rounding makes ``alpha(1)`` 0. This is a
    conservative rule, not a claim that ``eps = 0`` is impossible.

    Args:
        time_sampler: Distribution of ``t``; defaults to
            ``UniformTimeSampler()``. It must keep ``t`` above 0, where the
            weight is infinite.
        score_from: ``"log_probs"`` (the default) derives the score from the
            prediction of ``x_0``; ``"log_score"`` reads the prediction's
            ``log_score``.

    Raises:
        TypeError: If ``score_from`` is not a string.
        ValueError: If ``score_from`` is neither ``"log_probs"`` nor
            ``"log_score"``.
    """

    requires = (HasInterpolatingMarginal,)
    requires_prediction = ("log_probs",)

    def __init__(
        self,
        time_sampler: TimeSampler | None = None,
        *,
        score_from: Literal["log_probs", "log_score"] = "log_probs",
    ) -> None:
        super().__init__()
        if not isinstance(score_from, str):
            raise TypeError(f"score_from must be a str, got {score_from!r}")
        if score_from not in _SCORE_FROM:
            raise ValueError(
                f"score_from must be 'log_probs' or 'log_score', got {score_from!r}"
            )
        self.time_sampler: TimeSampler = (
            UniformTimeSampler() if time_sampler is None else time_sampler
        )
        self.score_from = score_from
        self.requires_prediction = (score_from,)

    def check(
        self, *, process: object, representation: object, parameterization: object
    ) -> None:
        """Check the declarations, then the family's other conditions.

        In this order: the declarations; a schedule whose class overrides a
        method of ``LogLinearInterpolatingSchedule``; with ``score_from=
        "log_probs"``, a masked process with a parameterization that does not
        guarantee a zero mask probability; with ``score_from="log_score"``,
        a schedule whose computed ``alpha(1)`` is 0 or ``one_minus_alpha(1)``
        is 1.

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
        if self.score_from == "log_score":
            check_log_score_components(self, process=process, objective=True)
        else:
            check_interpolating_components(
                self, process=process, parameterization=parameterization
            )

    def forward(
        self,
        model: DenoisingModel,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        *,
        generator: torch.Generator | None = None,
        target_mask: Tensor | None = None,
    ) -> LossOutput:
        """Return the loss with metrics ``diffusion_loss`` (nats / token) and
        ``diffusion_loss_bits``.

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
                corruption, drawn in the order of ``MDLMObjective``; dropout
                in the denoiser draws from the global random state.

        Raises:
            ValueError: If the batch has no valid token, a valid position
                holds the mask token, the time sampler drew a ``t <= 0``, the
                process's ``prior_log_probs`` does not match it, or the
                prediction breaks the support rules of the family (the note,
                3.6), or, with ``score_from="log_score"``, the log-score has
                a NaN or ``+inf`` where it is read.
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
        if bool((t <= 0).any()):
            raise ValueError(
                f"{type(self.time_sampler).__name__} drew t = {t.min().item()}; "
                "ScoreEntropyObjective needs t > 0, where the weight is finite"
            )
        state = model.process.corrupt(
            x0, t, attention_mask=attention_mask, generator=generator
        ).state
        state = keep_context(state, x0, target_mask)
        prediction = model.predict(state)
        log_probs = (
            prediction.log_score
            if self.score_from == "log_score"
            else prediction.log_probs
        )
        assert log_probs is not None  # `requires_prediction`; predict checks it
        dtype = log_probs.dtype
        # A prediction that is neither float32 nor float64 is rejected by
        # score_entropy, with a message about the prediction.
        pi_dtype = torch.float64 if dtype == torch.float64 else torch.float32
        size = log_probs.shape[-1]
        log_pi = process.prior_log_probs(size, dtype=pi_dtype, device=x0.device)
        check_prior_log_probs(
            self, process=process, log_pi=log_pi, vocab_size=size, dtype=pi_dtype
        )
        schedule = process.schedule
        t64 = t.double()
        integrand = (
            score_entropy_from_log_score
            if self.score_from == "log_score"
            else score_entropy
        )
        values = integrand(
            log_probs,
            x0,
            state.x,
            schedule.alpha(t64).to(dtype),
            schedule.one_minus_alpha(t64).to(dtype),
            schedule.alpha_prime(t64).to(dtype),
            log_pi,
            scored,
        )
        loss = values.sum() / num_tokens
        diffusion_loss = loss.detach()
        return LossOutput(
            loss=loss,
            metrics={
                "diffusion_loss": diffusion_loss,
                "diffusion_loss_bits": diffusion_loss / math.log(2),
            },
        )
