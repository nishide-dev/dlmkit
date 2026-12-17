"""The training objective of ELF (Embedded Language Flows; Hu et al., 2026)."""

import math
from dataclasses import dataclass, field
from typing import Protocol, SupportsFloat, cast

import torch
import torch.nn.functional as F
from torch import Tensor

from dlmkit._dtypes import LOW_PRECISION, to_module_input
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.gaussian import (
    elf_guided_velocity,
    elf_velocity,
    sample_elf_guidance_scale,
    sample_logit_normal,
)
from dlmkit.objectives.base import (
    DenoisingModel,
    Objective,
    reject_target_mask,
)
from dlmkit.parameterizations.x0 import X0Parameterization
from dlmkit.protocols import (
    HasEncodingWithMask,
    HasGaussianSchedule,
    HasUnembedding,
)
from dlmkit.registry import register
from dlmkit.schedules.gaussian import LinearGaussianSchedule
from dlmkit.types import DiffusionState, LossOutput


class _EncodingUnembedding(HasUnembedding, HasEncodingWithMask, Protocol):
    """What the objective calls on the representation (for the type checker)."""


def _real(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, SupportsFloat):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {number}")
    return number


def _probability(name: str, value: object) -> float:
    number = _real(name, value)
    if not 0 <= number <= 1:
        raise ValueError(f"{name} must be in [0, 1], got {number}")
    return number


def _positive(name: str, value: object) -> float:
    number = _real(name, value)
    if number <= 0:
        raise ValueError(f"{name} must be positive, got {number}")
    return number


@dataclass(kw_only=True)
class ELFState(DiffusionState):
    """A ``DiffusionState`` with the inputs that the ELF network reads.

    The ELF network takes, besides the state and the time, the mode of each
    row (denoising or decoding), its previous prediction (self-conditioning)
    and a guidance scale (the guidance is learned in training, so the scale
    is an input rather than a second call). The mode and the scale are
    fields of this subclass, not of ``DiffusionState``, so that the other
    components are unchanged; the previous prediction is the base's field
    ``self_condition``, which this subclass makes required. ``ELFObjective``
    builds such states and exposes ``state_type = ELFState``; the network
    that reads them exposes the same.

    The fields below have no default and are keyword-only:
    ``ELFState(x=..., t=..., decode=..., self_condition=..., guidance_scale=...)``.
    The class checks only what the base checks (``self_condition`` is
    ``[B, L, ...]``); the network that reads the state checks the rest.

    Attributes:
        decode: ``[B]`` bool, True for a row in the decoding mode and False
            for a row in the denoising mode.
        self_condition: The previous prediction of the clean state that the
            network is conditioned on, the shape of ``x`` (``[B, L, D]``);
            zero when there is none.
        guidance_scale: The guidance scale ``omega`` that the network takes
            as an input, ``[B]``.
    """

    decode: Tensor
    # The base's optional field, without its default: required here.
    self_condition: Tensor = field()  # ty: ignore[incompatible-mutable-override] - narrows the base's optional field to a required one
    guidance_scale: Tensor


@register("elf")
class ELFObjective(Objective):
    """ELF's training: a denoising branch with learned guidance and a decoding branch.

    Each row of the batch draws its branch: decoding with probability
    ``decode_probability``, denoising otherwise. The tokens are encoded with
    ``model.representation.encode(input_ids, attention_mask)``, ``x``; the
    model is called only through ``model.predict`` with ``ELFState`` states
    (``state_type``).

    **Denoising rows** (the paper's eqs. 1 and 5; times in this library's
    time, ``t = 0`` data):

    - Time ``t = sigmoid(time_mean + time_std n)``, ``n`` standard normal,
      drawn without a floor (ELF's ``sigmoid(N(-1.5, 0.8^2))`` from noise to
      data, reversed); the state ``z = (1 - t) x + c t noise`` comes from
      ``model.process.corrupt`` (``c`` the schedule's ``noise_scale``).
    - Guidance scale ``omega`` from
      :func:`~dlmkit.functional.gaussian.sample_elf_guidance_scale`
      (``1 + omega`` log-uniform on ``[1 + guidance_low, 1 + guidance_high]``).
    - Self-conditioning with probability ``self_condition_probability`` per
      row. For those rows, two passes without gradient: ``x_u`` conditioned
      on zero and ``x_c`` conditioned on ``x_u``. The training pass is
      conditioned on ``x_u`` (on zero in the other rows), and the target is
      :func:`~dlmkit.functional.gaussian.elf_guided_velocity` of the
      velocities (:func:`~dlmkit.functional.gaussian.elf_velocity`,
      clipped at ``min_time``) of ``x``, ``x_c`` and ``x_u``; in the other
      rows it is the velocity of ``x``.
    - Loss per position: the squared error of the predicted velocity, the
      mean over the state's width.

    **Decoding rows:** per position ``lambda = sigmoid(decode_signal_mean +
    decode_signal_std n)`` and the input ``lambda x + (1 - lambda)
    decode_noise_scale noise``, at time 0 (ELF's time 1, data), conditioned
    on zero, with the drawn ``omega``. The loss per position is the
    cross-entropy of ``representation.unembed_logits`` of the prediction
    against the tokens.

    The loss is the sum of both branches' losses over the valid positions,
    divided by the number of valid positions (one denominator, as in the
    publishers' PyTorch code). The metrics ``velocity_mse`` and
    ``decode_ce`` are each branch's mean over its valid positions (0 for a
    branch without rows). Every random draw comes from ``generator``, in
    this order: the branch of each row, its self-conditioning, its guidance
    scale, its time, the process's noise (for the whole ``[B, L, D]`` state,
    padded positions included, whatever ``mask_padding_in_denoiser`` is),
    ``lambda`` of each position and the decoding noise.

    The two passes without gradient run on the self-conditioned denoising
    rows only, and the unembedding on the decoding rows only (the
    publishers' code computes every row and masks the loss). A batch
    without decoding rows still applies the unembedding to no rows (the
    term adds exactly 0 to the loss), so that, with the built-in ELF
    components (the ELF network, which computes both heads for every row,
    and its representation), every trainable parameter takes part in
    every step, with a zero gradient where its branch is absent, as
    distributed training expects. This is not guaranteed for custom
    components: the encoded data is detached, so trainable parameters of a
    custom representation's ``encode`` get no gradient, a custom denoiser
    may skip parameters, and a custom ``unembed_logits`` must accept a batch
    of no rows. Padded positions are left out of
    the loss, but their token ids must still be valid inputs of the
    representation's ``encode`` and of the cross-entropy (ids in ``[0,
    V)``).

    Known difference: the branch is drawn per row, as in the publishers'
    PyTorch code; their JAX training code draws it once per device.

    Requires a Gaussian process whose schedule is exactly a
    ``LinearGaussianSchedule`` (the velocity is that of the straight path; a
    subclass may change the path), a representation that satisfies
    ``HasUnembedding`` and ``HasEncodingWithMask`` (its encoder is called as
    ``encode(input_ids, attention_mask)``), exactly the ``X0Parameterization``
    parameterization (both heads are read from the denoiser's output
    unchanged), and a network with ``state_type = ELFState`` (checked by
    the model).

    Args:
        decode_probability: Probability of the decoding branch per row.
        self_condition_probability: Probability of self-conditioning per
            denoising row.
        min_time: The clip of the velocity's divisor ``max(t, min_time)``.
        time_mean: Location of the normal before the logistic map, for the
            denoising time.
        time_std: Its standard deviation, positive.
        guidance_low: The smallest guidance scale; positive also when
            rounded to float32, since the target divides by the scale.
            Positive and finite bounds do not make the target or the loss
            finite at extreme values: a tiny scale makes ``1/omega`` huge,
            and its products and squares can overflow in float32.
        guidance_high: The largest guidance scale, at least
            ``guidance_low`` and finite in float32.
        decode_signal_mean: Location of the normal before the logistic map,
            for the share ``lambda`` of the data in a decoding input.
        decode_signal_std: Its standard deviation, positive.
        decode_noise_scale: Standard deviation of the noise in a decoding
            input, positive.
        mask_padding_in_denoiser: Whether padded positions are masked in
            the denoiser's input and attention. With ``True`` (the default,
            the behaviour of the recorded reference outputs) the batch's
            validity mask goes to the process's ``corrupt``, so padded
            positions of the denoising input keep the clean latent (zero
            noise), and into every state
            handed to the denoiser (the training pass, both passes without
            gradient, the decoding rows), so a denoiser that attends leaves
            them out of its keys. With ``False``, as in the publishers'
            training, padded positions are noised like any other and no
            state carries a mask: what they hold can then change the
            predictions at valid positions. Either way the encoder receives
            the mask, both losses count only valid positions, the
            self-conditioning input is whatever the passes without gradient
            predicted, and the random draws come in the same order.

    Raises:
        TypeError: If a setting is not a real number, or
            ``mask_padding_in_denoiser`` is not a bool.
        ValueError: If a probability is outside ``[0, 1]``, a setting is not
            finite, a standard deviation, ``min_time`` or
            ``decode_noise_scale`` is not positive, ``guidance_low`` is not
            positive in float32, ``guidance_high`` is not finite in float32,
            or ``guidance_high < guidance_low``.
    """

    requires = (HasGaussianSchedule,)
    requires_representation = (HasUnembedding, HasEncodingWithMask)
    requires_prediction = ("x0",)
    # Every state it builds carries a self-conditioning input.
    requires_network = ("self_condition",)
    state_type = ELFState

    def __init__(
        self,
        *,
        decode_probability: float = 0.2,
        self_condition_probability: float = 0.5,
        min_time: float = 0.05,
        time_mean: float = 1.5,
        time_std: float = 0.8,
        guidance_low: float = 0.5,
        guidance_high: float = 5.0,
        decode_signal_mean: float = 0.8,
        decode_signal_std: float = 0.8,
        decode_noise_scale: float = 5.0,
        mask_padding_in_denoiser: bool = True,
    ) -> None:
        super().__init__()
        if not isinstance(mask_padding_in_denoiser, bool):
            raise TypeError(
                "mask_padding_in_denoiser must be a bool, got "
                f"{mask_padding_in_denoiser!r}"
            )
        self.mask_padding_in_denoiser = mask_padding_in_denoiser
        self.decode_probability = _probability("decode_probability", decode_probability)
        self.self_condition_probability = _probability(
            "self_condition_probability", self_condition_probability
        )
        self.min_time = _positive("min_time", min_time)
        self.time_mean = _real("time_mean", time_mean)
        self.time_std = _positive("time_std", time_std)
        self.guidance_low = _real("guidance_low", guidance_low)
        self.guidance_high = _real("guidance_high", guidance_high)
        # The guided target divides by omega, drawn in float32 in [low, high].
        # This keeps omega positive; it does not keep the target finite at
        # extreme bounds (1/omega times a velocity difference, then squared,
        # can overflow in float32).
        if (
            not float(
                torch.tensor(self.guidance_low, dtype=torch.float32, device="cpu")
            )
            > 0
        ):
            raise ValueError(
                "guidance_low must be positive, also when rounded to float32 "
                f"(the target divides by the scale), got {self.guidance_low}"
            )
        if not math.isfinite(
            float(torch.tensor(self.guidance_high, dtype=torch.float32, device="cpu"))
        ):
            raise ValueError(
                "guidance_high must be finite when rounded to float32, got "
                f"{self.guidance_high}"
            )
        if self.guidance_high < self.guidance_low:
            raise ValueError(
                "guidance_high must be at least guidance_low, got "
                f"{self.guidance_low} and {self.guidance_high}"
            )
        self.decode_signal_mean = _real("decode_signal_mean", decode_signal_mean)
        self.decode_signal_std = _positive("decode_signal_std", decode_signal_std)
        self.decode_noise_scale = _positive("decode_noise_scale", decode_noise_scale)

    def check(
        self, *, process: object, representation: object, parameterization: object
    ) -> None:
        """Check the declarations, then the schedule, the parameterization
        and the encoder.

        The schedule and the parameterization are compared by class
        (``is``), so a subclass is rejected. These checks establish classes,
        not the process's behaviour: a custom process (such as a subclass of
        ``GaussianDiffusion`` that overrides ``corrupt``) must keep the
        straight path ``(1 - t) x + c t noise``, which is not checked.

        Raises:
            IncompatibleComponentsError: As ``Objective.check``, or if the
                process's schedule is not of the class
                ``LinearGaussianSchedule``, or the parameterization is not of
                the class ``X0Parameterization``. The representation's encoder is
                checked by ``requires_representation``
                (``HasEncodingWithMask``: it must take the mask as a second
                positional argument).
        """
        super().check(
            process=process,
            representation=representation,
            parameterization=parameterization,
        )
        name = type(self).__name__
        schedule = cast(HasGaussianSchedule, process).schedule
        # The class itself: a subclass may override the path.
        if type(schedule) is not LinearGaussianSchedule:
            raise IncompatibleComponentsError(
                f"{name} requires a LinearGaussianSchedule, but the process has "
                f"{type(schedule).__name__}"
            )
        # The class itself: both heads must reach the loss unchanged, and
        # another parameterization that provides x0 (VelocityParameterization)
        # converts the output, and returns the state at t = 0.
        if type(parameterization) is not X0Parameterization:
            raise IncompatibleComponentsError(
                f"{name} requires the parameterization X0Parameterization, which "
                "passes the denoiser's output through in both modes, but the model has "
                f"{type(parameterization).__name__}"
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
            model: The model whose representation encodes and unembeds, whose
                process corrupts and whose ``predict`` predicts.
            input_ids: Clean tokens ``[B, L]``; must have at least one valid
                token.
            attention_mask: ``[B, L]`` bool, True at valid positions.
            generator: Random number generator for every draw.
            target_mask: Not supported: a target mask raises ``ValueError``.

        Raises:
            ValueError: If the batch has no valid token.
        """
        reject_target_mask(
            self,
            target_mask,
            "keeping a context clean in the encoder's space is not implemented",
        )
        valid = (
            torch.ones_like(input_ids, dtype=torch.bool)
            if attention_mask is None
            else attention_mask
        )
        num_tokens = int(valid.sum())
        if num_tokens == 0:
            raise ValueError("the batch has no valid token")
        # The model checked the representation when it was assembled (`check`).
        representation = cast(_EncodingUnembedding, model.representation)
        x0 = representation.encode(input_ids, attention_mask).detach()
        batch_size, length = input_ids.shape
        device = x0.device
        decode = (
            torch.rand(batch_size, generator=generator, device=device)
            < self.decode_probability
        )
        self_condition = (
            torch.rand(batch_size, generator=generator, device=device)
            < self.self_condition_probability
        )
        omega = sample_elf_guidance_scale(
            batch_size,
            low=self.guidance_low,
            high=self.guidance_high,
            device=device,
            generator=generator,
        )
        t = sample_logit_normal(
            (batch_size,),
            mean=self.time_mean,
            std=self.time_std,
            device=device,
            generator=generator,
        )
        # The mask the denoising input and the denoiser's states use; the
        # encoder and the losses use the batch's mask either way. The process
        # draws the noise of the whole state with or without it.
        denoiser_mask = attention_mask if self.mask_padding_in_denoiser else None
        z = model.process.corrupt(
            x0, t, attention_mask=denoiser_mask, generator=generator
        ).state.x
        signal = sample_logit_normal(
            (batch_size, length, 1),
            mean=self.decode_signal_mean,
            std=self.decode_signal_std,
            device=device,
            generator=generator,
        ).to(x0.dtype)
        noise = torch.randn(
            x0.shape, generator=generator, device=device, dtype=x0.dtype
        )
        decode_input = signal * x0 + (1 - signal) * self.decode_noise_scale * noise

        # The network sees states in the encoder's dtype; the velocities and
        # the loss are computed in float32 when that dtype is a lower
        # precision (float32 and float64 states compute in their own dtype).
        work = torch.float32 if x0.dtype in LOW_PRECISION else x0.dtype
        x0_work, z_work = x0.to(work), z.to(work)
        target = elf_velocity(x0_work, z_work, t, min_time=self.min_time)
        previous = torch.zeros_like(x0)
        guided = (self_condition & ~decode).nonzero().squeeze(1)
        if guided.numel() > 0:
            rows_mask = None if denoiser_mask is None else denoiser_mask[guided]
            z_rows, t_rows, omega_rows = z[guided], t[guided], omega[guided]
            with torch.no_grad():
                state = ELFState(
                    x=z_rows,
                    t=t_rows,
                    attention_mask=rows_mask,
                    decode=torch.zeros_like(guided, dtype=torch.bool),
                    self_condition=torch.zeros_like(z_rows),
                    guidance_scale=omega_rows,
                )
                uncond = _x0(model.predict(state).x0)
                state = ELFState(
                    x=z_rows,
                    t=t_rows,
                    attention_mask=rows_mask,
                    decode=torch.zeros_like(guided, dtype=torch.bool),
                    self_condition=uncond.to(z_rows.dtype),
                    guidance_scale=omega_rows,
                )
                cond = _x0(model.predict(state).x0)
            uncond = uncond.to(z.dtype)
            z_rows_work = z_work[guided]
            target[guided] = elf_guided_velocity(
                target[guided],
                elf_velocity(
                    cond.to(work), z_rows_work, t_rows, min_time=self.min_time
                ),
                elf_velocity(
                    uncond.to(work), z_rows_work, t_rows, min_time=self.min_time
                ),
                omega_rows,
            )
            previous[guided] = uncond

        rows = decode[:, None, None]
        state = ELFState(
            x=torch.where(rows, decode_input, z),
            t=torch.where(decode, torch.zeros_like(t), t),
            attention_mask=denoiser_mask,
            decode=decode,
            self_condition=previous,
            guidance_scale=omega,
        )
        prediction = _x0(model.predict(state).x0)

        denoising = valid & ~decode[:, None]
        decoding = valid & decode[:, None]
        predicted = elf_velocity(prediction.to(work), z_work, t, min_time=self.min_time)
        squared = (predicted.float() - target.float()).pow(2).mean(-1)
        squared_sum = torch.where(denoising, squared, 0.0).sum()
        # Computed also without decoding rows (on no rows, a sum of nothing,
        # exactly 0): the unembedding then takes part in the graph with a
        # zero gradient, as when every row is computed and masked.
        decode_rows = decode.nonzero().squeeze(1)
        # The unembedding gets the prediction in the clean state's dtype when
        # that is bf16 or fp16 (a weighted module's input).
        logits = representation.unembed_logits(
            to_module_input(prediction[decode_rows], x0.dtype)
        )
        ce = F.cross_entropy(
            logits.float().transpose(1, 2), input_ids[decode_rows], reduction="none"
        )
        ce_sum = torch.where(decoding[decode_rows], ce, 0.0).sum()
        num_denoising = int(denoising.sum())
        num_decoding = int(decoding.sum())
        return LossOutput(
            loss=(squared_sum + ce_sum) / num_tokens,
            metrics={
                "velocity_mse": (squared_sum / max(num_denoising, 1)).detach(),
                "decode_ce": (ce_sum / max(num_decoding, 1)).detach(),
            },
        )


def _x0(x0: Tensor | None) -> Tensor:
    # `requires_prediction`; predict checks that the field is filled.
    assert x0 is not None
    return x0
