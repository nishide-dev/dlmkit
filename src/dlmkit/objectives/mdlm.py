"""The MDLM training objective (Sahoo et al., 2024)."""

import math
from typing import Literal, cast

import torch
from torch import Tensor

from dlmkit.functional.masked import cart_weight, masked_nll, mdlm_weight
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
    - ``"masked"``: the weighted NLL summed over the batch, divided by the
      number of masked scored tokens of the batch (those whose NLL enters
      the sum), as Dream's published training code divides each forward
      call's sum. A batch in which no scored token is masked has a loss of
      ``0`` (the sum is ``0`` and is divided by ``1``), with a zero
      gradient. The denominator is random (it depends on the corruption),
      so the loss is not an unbiased estimate of the per-token average of
      the bound's integrand described above, also with ``cart_p=None``.

    Token weight (``cart_p``): with ``None`` (the default), every masked
    token of a sequence carries the time weight ``-alpha'(t) / (1 -
    alpha(t))``, as above. With a number ``p``, each masked token ``n``
    carries instead Dream's context-adaptive weight (CART; Ye et al., 2025,
    "Dream 7B: Diffusion Large Language Models", arXiv:2508.15487, section
    4.2, equations 4 and 5), ``w(n) = 1/2 sum_i 1[x_t^i is clean] p (1 -
    p)^(|n - i| - 1)`` over the valid positions ``i`` that are not masked in
    ``x_t`` (context included, padding excluded): the time weight is not
    applied, and ``t`` only sets how many tokens are masked
    (:func:`dlmkit.functional.masked.cart_weight`, ``O(L^2)`` time and
    memory per call). The loss is then no longer the estimate of the bound
    described above, whatever the normalisation. Dream's SFT is
    ``cart_p=0.1`` with ``normalization="masked"``
    (``docs/models/llada-and-dream.md``).

    Args:
        time_sampler: Distribution of ``t``; defaults to
            ``UniformTimeSampler()``.
        normalization: ``"token"``, ``"sequence"`` or ``"masked"`` (see
            above).
        cart_p: ``None`` for the time weight, or the ``p`` of the CART weight,
            in ``(0, 1]`` (see above). Left out of the configuration when it
            is ``None``, so a configuration without it reads as ``None``.

    Raises:
        ValueError: For another ``normalization``, or a ``cart_p`` outside
            ``(0, 1]``.
        TypeError: If ``cart_p`` is not ``None`` or a real number.
    """

    requires = (HasMaskingSchedule,)
    requires_prediction = ("log_probs",)
    _config_omitted_defaults = ("cart_p",)

    def __init__(
        self,
        time_sampler: TimeSampler | None = None,
        normalization: Literal["token", "sequence", "masked"] = "token",
        cart_p: float | None = None,
    ) -> None:
        super().__init__()
        if normalization not in ("token", "sequence", "masked"):
            raise ValueError(
                "normalization must be 'token', 'sequence' or 'masked', got "
                f"{normalization!r}"
            )
        if cart_p is not None:
            if isinstance(cart_p, bool) or not isinstance(cart_p, (int, float)):
                raise TypeError(f"cart_p must be None or a real number, got {cart_p!r}")
            cart_p = float(cart_p)
            if not 0 < cart_p <= 1:
                raise ValueError(f"cart_p must be in (0, 1], got {cart_p}")
        self.time_sampler: TimeSampler = (
            UniformTimeSampler() if time_sampler is None else time_sampler
        )
        self.normalization: Literal["token", "sequence", "masked"] = normalization
        self.cart_p: float | None = cart_p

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
        sequences of nats per scored token; with ``"masked"``, nats per
        masked scored token); ``diffusion_loss_bits`` is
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
        is_masked = state.x == masking.mask_token_id
        if self.cart_p is None:
            weight = mdlm_weight(
                masking.schedule.alpha(t), masking.schedule.alpha_prime(t)
            )
            nll = masked_nll(log_probs, x0, state.x, masking.mask_token_id, scored)
            weighted = weight * nll
        else:
            clean = ~is_masked
            if attention_mask is not None:
                clean = clean & attention_mask
            weighted = masked_nll(
                log_probs,
                x0,
                state.x,
                masking.mask_token_id,
                scored,
                weight=cart_weight(clean, self.cart_p),
            )
        if self.normalization == "token":
            loss = weighted.sum() / num_tokens
        elif self.normalization == "masked":
            counted = is_masked if scored is None else is_masked & scored
            loss = weighted.sum() / max(int(counted.sum()), 1)
        else:
            lengths = (
                torch.full_like(weighted, x0.shape[1], dtype=log_probs.dtype)
                if scored is None
                else scored.sum(dim=-1).to(log_probs.dtype)
            )
            has_response = lengths > 0
            loss = weighted[has_response].div(lengths[has_response]).mean()
        diffusion_loss = loss.detach()
        return LossOutput(
            loss=loss,
            metrics={
                "diffusion_loss": diffusion_loss,
                "diffusion_loss_bits": diffusion_loss / math.log(2),
            },
        )
