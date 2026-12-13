"""The Gaussian embedding diffusion objective (Li et al., 2022, "Diffusion-LM")."""

from typing import cast

import torch
import torch.nn.functional as F
from torch import Tensor

from dlmkit import _devices
from dlmkit._dtypes import at_least_float32, to_module_input
from dlmkit._validation import nonnegative_finite
from dlmkit.functional.gaussian import velocity_loss_weight
from dlmkit.objectives.base import (
    DenoisingModel,
    Objective,
    reject_target_mask,
)
from dlmkit.protocols import (
    HasDifferentiableGaussianSchedule,
    HasGaussianSchedule,
    HasTokenEncoding,
)
from dlmkit.registry import register
from dlmkit.schedules.time_samplers import TimeSampler, UniformTimeSampler
from dlmkit.types import LossOutput

_WEIGHTINGS = ("x0", "velocity")
# Below this time a sequence counts toward weighted_mse_small_t_share.
_SMALL_T = 0.01


@register("gaussian_x0")
class GaussianX0Objective(Objective):
    """Squared error of the predicted ``x_0`` plus a rounding cross-entropy.

    For each sequence, draws ``t``, embeds the tokens with ``model.representation``,
    corrupts the embeddings with the model's process and predicts ``x_0`` through
    ``model.predict``. The loss is

    ``mse + rounding_weight * rounding_ce``

    where ``mse`` is each token's squared error averaged over its ``D``
    coordinates (the mean, not the sum ``|x0_pred - x_0|^2`` that
    Diffusion-LM writes, so ``rounding_weight`` is relative to the mean),
    averaged over the valid tokens, and ``rounding_ce`` is the cross-entropy
    of the clean tokens under ``representation.decode_logits(x0_pred)``,
    averaged over the valid tokens. The squared-error target is detached:
    no gradient flows through the target branch, so the squared error does
    not pull the embeddings toward the predictions (Diffusion-LM lets its
    target carry gradient). ``x_t`` is built from the embeddings without
    detaching them, so the squared error still reaches the embeddings
    through the denoiser's input, as the rounding loss does through the
    prediction. The differences from
    Diffusion-LM as published are listed in ``docs/continuous-diffusion.md``,
    6.3.

    With ``weighting="velocity"`` each sequence's squared error is weighted by
    ``lambda_t = (D / sigma)^2`` (:func:`~dlmkit.functional.gaussian.
    velocity_loss_weight`, computed from the float64 time and rounded to
    float32), and the loss is

    ``weighted_mse + rounding_weight * rounding_ce``,
    ``weighted_mse = (1/N) sum_b lambda_b sum_{valid l} mse_{b,l}``

    with ``N`` the number of valid tokens; the rounding cross-entropy is not
    weighted. For the same ``x_t`` and noise, the weighted term equals the
    conditional flow matching term ``|u_hat - (alpha' x_0 + sigma' noise)|^2``
    of the velocity ``u_hat`` that the prediction implies (Lipman et al.,
    2023, "Flow Matching for Generative Modeling", eqs. 9 and 15, in this
    library's time), in value and in its gradient with respect to the
    denoiser's raw output. The target ``x_0`` is detached and ``x_t`` is not,
    as in the default weighting, so the gradient reaching the embeddings is
    not that of a flow-matching loss whose target carries gradient. The
    metrics are ``mse`` (unweighted, as for ``"x0"``), ``rounding_ce``,
    ``weighted_mse`` and ``weighted_mse_small_t_share``, the share of
    ``weighted_mse`` (the weighted squared error, not the number of
    sequences) that comes from the sequences with ``t < 0.01`` (where the
    weight is above 1e4 on the linear schedule; a diagnostic of how much the
    smallest times dominate a batch). It needs the schedule's derivatives (the
    instance's ``requires`` adds ``HasDifferentiableGaussianSchedule``) and
    every time drawn must be positive.

    Args:
        rounding_weight: Weight of the rounding cross-entropy, finite and at
            least 0; ``0`` trains without the rounding loss. Kept as given.
        time_sampler: Distribution of ``t``; defaults to
            ``UniformTimeSampler()``.
        weighting: ``"x0"`` (the default: the unweighted squared error of
            ``x_0``) or ``"velocity"``. Keyword-only.

    Raises:
        TypeError: If ``rounding_weight`` is not a real number.
        ValueError: If ``rounding_weight`` is negative, infinite or NaN, or
            ``weighting`` is not one of the two.
    """

    # The objective does not read the schedule: requiring a Gaussian schedule
    # is how it requires a process over continuous states, which `corrupt`
    # must accept as `x0`.
    requires = (HasGaussianSchedule,)
    requires_representation = (HasTokenEncoding,)
    requires_prediction = ("x0",)

    def __init__(
        self,
        rounding_weight: float = 1.0,
        time_sampler: TimeSampler | None = None,
        *,
        weighting: str = "x0",
    ) -> None:
        super().__init__()
        nonnegative_finite("rounding_weight", rounding_weight)
        if weighting not in _WEIGHTINGS:
            raise ValueError(
                f"weighting must be one of {_WEIGHTINGS}, got {weighting!r}"
            )
        self.rounding_weight = rounding_weight
        self.weighting = weighting
        if weighting == "velocity":
            self.requires = (HasGaussianSchedule, HasDifferentiableGaussianSchedule)
        self.time_sampler: TimeSampler = (
            UniformTimeSampler() if time_sampler is None else time_sampler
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
        """Return the loss with its metrics (see the class).

        Args:
            model: The model whose representation embeds and rounds, whose
                process corrupts and whose ``predict`` predicts.
            input_ids: Clean tokens ``[B, L]``; must have at least one valid
                token.
            attention_mask: ``[B, L]`` bool, True at valid positions.
            generator: Random number generator for the times and the noise;
                dropout in the denoiser draws from the global random state.
            target_mask: Not supported: a target mask raises ``ValueError``.

        Raises:
            ValueError: If the batch has no valid token, or, with
                ``weighting="velocity"``, a time drawn is not positive.
        """
        reject_target_mask(
            self,
            target_mask,
            "keeping a context clean in the embedding space is not implemented",
        )
        valid = (
            torch.ones_like(input_ids, dtype=torch.bool)
            if attention_mask is None
            else attention_mask
        )
        num_tokens = int(valid.sum())
        if num_tokens == 0:
            raise ValueError("the batch has no valid token")
        # The model checked the representation against
        # `requires_representation` when it was assembled.
        representation = cast(HasTokenEncoding, model.representation)
        x0 = representation.encode(input_ids)
        # A target that carries gradient lets the squared error move every
        # embedding toward the predictions, i.e. toward each other; without the
        # rounding loss that collapses the embeddings even when they are
        # normalized (all pointing the same way).
        target = x0.detach()
        t = self.time_sampler.sample(
            input_ids.shape[0], device=input_ids.device, generator=generator
        )
        if self.weighting == "velocity" and not bool((t > 0).all()):
            raise ValueError(
                "weighting='velocity' needs every time to be positive (the "
                f"weight (D / sigma)^2 is infinite at t = 0), got {t.min().item()}"
            )
        state = model.process.corrupt(
            x0, t, attention_mask=attention_mask, generator=generator
        ).state
        x0_pred = model.predict(state).x0
        assert x0_pred is not None  # `requires_prediction`; predict checks it
        token_mse = ((x0_pred.float() - target.float()) ** 2).mean(-1)
        ce = F.cross_entropy(
            # The representation gets the prediction in the clean state's dtype
            # when that is bf16 or fp16; the normalisation runs in float32 or
            # higher (float64 logits keep float64).
            at_least_float32(
                representation.decode_logits(to_module_input(x0_pred, x0.dtype))
            ).transpose(1, 2),
            input_ids,
            reduction="none",
        )
        mse = torch.where(valid, token_mse, 0.0).sum() / num_tokens
        ce = torch.where(valid, ce, 0.0).sum() / num_tokens
        if self.weighting == "velocity":
            schedule = cast(HasDifferentiableGaussianSchedule, model.process).schedule
            # A device without float64 (MPS) computes the weight on the CPU.
            t64 = t.to(_devices.float64_device(t.device)).double()
            weight = (
                velocity_loss_weight(
                    schedule.alpha(t64),
                    schedule.sigma(t64),
                    schedule.alpha_prime(t64),
                    schedule.sigma_prime(t64),
                )
                .float()
                .to(t.device)
            )
            per_sequence = weight * torch.where(valid, token_mse, 0.0).sum(-1)
            weighted = per_sequence.sum() / num_tokens
            small = per_sequence[t < _SMALL_T].sum() / num_tokens
            share = small / weighted if bool(weighted > 0) else torch.zeros_like(small)
            return LossOutput(
                loss=weighted + self.rounding_weight * ce,
                metrics={
                    "mse": mse.detach(),
                    "rounding_ce": ce.detach(),
                    "weighted_mse": weighted.detach(),
                    "weighted_mse_small_t_share": share.detach(),
                },
            )
        return LossOutput(
            loss=mse + self.rounding_weight * ce,
            metrics={"mse": mse.detach(), "rounding_ce": ce.detach()},
        )
