"""The MDLM training objective (Sahoo et al., 2024)."""

import math
from typing import Literal, cast

import torch
from torch import Tensor

from dlmkit.functional.masked import masked_nll, mdlm_weight
from dlmkit.objectives.base import (
    DenoisingModel,
    Objective,
    check_target_mask,
    keep_context,
    scored_positions,
)
from dlmkit.protocols import HasMaskingSchedule
from dlmkit.registry import register
from dlmkit.schedules.time_samplers import TimeSampler, UniformTimeSampler
from dlmkit.types import LossOutput


@register("mdlm")
class MDLMObjective(Objective):
    """MDLM's continuous-time loss: weighted NLL of the masked tokens.

    For each sequence, draws ``t``, corrupts the data with the model's process,
    predicts through ``model.predict`` and weights the masked-token NLL by
    ``-alpha'(t) / (1 - alpha(t))``. The loss is the sum over the batch divided
    by the number of valid tokens, in nats per token.

    What it estimates (``docs/discrete-diffusion.md``, 8): with the default
    ``UniformTimeSampler()``, the average over ``t`` in ``[1e-3, 1]`` of the
    integrand of MDLM's continuous-time bound, per token. It is not a bound
    on the negative log-likelihood: it leaves out ``t`` in ``(0, 1e-3)`` and
    the prior term, which is infinite for the all-mask prior when ``alpha(1)
    > 0``. The estimate is unbiased for that average under the conditions
    stated for ``ScoreEntropyObjective``, which estimates the same quantity.

    The metrics are ``diffusion_loss`` and ``diffusion_loss_bits``. For each
    sequence one ``t`` is drawn from the time sampler, and the sequence's
    value is ``-alpha'(t) / (1 - alpha(t))`` times the sum of ``-log
    p(x_0)`` over its masked valid positions; ``diffusion_loss`` is the sum
    over the batch divided by the number of valid tokens (nats per token),
    the value of the loss. With the default time sampler its expectation is
    the average above, ``(1 - e)^-1 int_e^1 E[l(t)] dt`` with ``e = 1e-3``,
    without the prior term and the contribution of ``(0, e)``; with another
    time sampler, since no weight is applied, it is the average under that
    sampler's distribution of times. ``diffusion_loss_bits`` is
    ``diffusion_loss / log 2``; it is not the likelihood in bits per
    character.

    The objective needs ``t`` in ``(0, 1]``: at ``t = 0`` the weight is
    infinite and no token is masked, so the loss would be ``nan``. A time
    sampler for this objective must therefore keep ``t`` away from ``0``, as
    ``UniformTimeSampler`` does with its ``eps``.

    Normalisation (``normalization``):

    - ``"token"`` (the default): the weighted NLL summed over the batch,
      divided by the number of scored tokens, as above.
    - ``"sequence"``: the normalisation of LLaDA's supervised fine-tuning
      (Nie et al., 2025, "Large Language Diffusion Models",
      arXiv:2502.09992, Algorithm 2 of Appendix A.3: the estimator of Eq. 5
      divided by the response length ``L'``). Each sequence's weighted NLL
      is divided by its own number of scored tokens ``L'`` (with a target
      mask, the response; LLaDA pads responses with EOS and scores the
      padding, which is then passed as valid targets), and these values
      are averaged over the sequences that have at least one scored token
      (a sequence without one has no ``L'`` and is left out). When every
      sequence has the same ``L'`` the two normalisations give the same
      value; otherwise the sequence normalisation gives each sequence the
      same weight whatever its length. ``diffusion_loss`` is then this
      value.

    Args:
        time_sampler: Distribution of ``t``; defaults to
            ``UniformTimeSampler()``.
        normalization: ``"token"`` or ``"sequence"`` (see above).

    Raises:
        ValueError: For another ``normalization``.
    """

    requires = (HasMaskingSchedule,)
    requires_prediction = ("log_probs",)

    def __init__(
        self,
        time_sampler: TimeSampler | None = None,
        normalization: Literal["token", "sequence"] = "token",
    ) -> None:
        super().__init__()
        if normalization not in ("token", "sequence"):
            raise ValueError(
                f"normalization must be 'token' or 'sequence', got {normalization!r}"
            )
        self.time_sampler: TimeSampler = (
            UniformTimeSampler() if time_sampler is None else time_sampler
        )
        self.normalization: Literal["token", "sequence"] = normalization

    def forward(
        self,
        model: DenoisingModel,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        *,
        generator: torch.Generator | None = None,
        target_mask: Tensor | None = None,
    ) -> LossOutput:
        """Return the loss with metrics ``diffusion_loss`` and
        ``diffusion_loss_bits``.

        ``diffusion_loss`` is the loss's value in nats per token (see the
        class; with ``normalization="sequence"``, the average over the
        sequences of nats per scored token); ``diffusion_loss_bits`` is
        ``diffusion_loss / log 2``.

        Args:
            model: The model whose process corrupts and whose ``predict`` predicts.
            input_ids: Clean tokens ``[B, L]``; must have at least one valid
                token, and no valid position may hold the mask token.
            attention_mask: ``[B, L]`` bool, True at valid positions.
            generator: Random number generator for the times and the
                corruption; dropout in the denoiser draws from the global random
                state.
            target_mask: ``[B, L]`` bool, False at context positions, which
                are kept clean, attended to and not scored; the loss and the
                metrics are then per scored (valid target) token.

        Raises:
            ValueError: If the batch has no scored token, a valid position holds
                the mask token, or the time sampler drew a ``t <= 0``.
        """
        x0 = input_ids
        check_target_mask(target_mask, x0)
        # The model checked the process against `requires` when it was assembled.
        masking = cast(HasMaskingSchedule, model.process)
        is_mask = x0 == masking.mask_token_id
        if attention_mask is not None:
            is_mask = is_mask & attention_mask
        scored = scored_positions(attention_mask, target_mask)
        num_tokens = x0.numel() if scored is None else int(scored.sum())
        if num_tokens == 0:
            what = "valid token" if target_mask is None else "valid target token"
            raise ValueError(f"the batch has no {what}")
        if is_mask.any():
            raise ValueError("input_ids holds the mask token at a valid position")
        t = self.time_sampler.sample(x0.shape[0], device=x0.device, generator=generator)
        if (t <= 0).any():
            raise ValueError(
                f"{type(self.time_sampler).__name__} drew t = {t.min().item()}; "
                "MDLMObjective needs t > 0, where the MDLM weight is finite"
            )
        state = model.process.corrupt(
            x0, t, attention_mask=attention_mask, generator=generator
        ).state
        state = keep_context(state, x0, target_mask)
        log_probs = model.predict(state).log_probs
        assert log_probs is not None  # `requires_prediction`; predict checks it
        weight = mdlm_weight(masking.schedule.alpha(t), masking.schedule.alpha_prime(t))
        nll = masked_nll(log_probs, x0, state.x, masking.mask_token_id, scored)
        if self.normalization == "token":
            loss = (weight * nll).sum() / num_tokens
        else:
            lengths = (
                torch.full_like(nll, x0.shape[1])
                if scored is None
                else scored.sum(dim=-1).to(nll.dtype)
            )
            has_response = lengths > 0
            loss = (weight * nll)[has_response].div(lengths[has_response]).mean()
        diffusion_loss = loss.detach()
        return LossOutput(
            loss=loss,
            metrics={
                "diffusion_loss": diffusion_loss,
                "diffusion_loss_bits": diffusion_loss / math.log(2),
            },
        )
