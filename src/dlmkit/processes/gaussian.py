"""Gaussian diffusion over continuous states, as in Diffusion-LM."""

import torch
from torch import Tensor

from dlmkit._validation import check_attention_mask, check_time
from dlmkit.functional.gaussian import gaussian_corrupt
from dlmkit.processes.base import GenerativeProcess
from dlmkit.registry import register
from dlmkit.schedules.gaussian import GaussianSchedule
from dlmkit.types import CorruptionOutput, DiffusionState


@register("gaussian")
class GaussianDiffusion(GenerativeProcess):
    """Corrupt ``x_0`` to ``x_t = alpha(t) x_0 + sigma(t) noise``.

    Declares the capability ``"positionwise_time"``: ``corrupt`` also takes a
    time per position, ``[B, L]``, and corrupts each position at its own time.

    Args:
        schedule: Gives ``alpha(t)`` and ``sigma(t)``.
    """

    capabilities = ("positionwise_time",)

    def __init__(self, schedule: GaussianSchedule) -> None:
        super().__init__()
        self.schedule = schedule

    def corrupt(
        self,
        x0: Tensor,
        t: Tensor,
        *,
        attention_mask: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> CorruptionOutput:
        """Sample ``x_t ~ q(x_t | x_0)``.

        Args:
            x0: Clean states, ``[B, L, D]``.
            t: Time, ``[B]``, or ``[B, L]``: one time per position, each
                position corrupted at its own time.
            attention_mask: ``[B, L]`` bool, True at valid positions. Invalid
                positions are left unchanged.
            generator: Random number generator.

        Returns:
            The corrupted state, carrying ``t`` and ``attention_mask``, and the
            noise: ``x_t = alpha(t) x_0 + sigma(t) noise`` at valid positions;
            at invalid positions ``x_t = x_0`` and the noise is zero. A bf16
            or fp16 ``x0`` gives both in its own dtype, so that the state
            reaches the network in its precision (see
            :func:`~dlmkit.functional.gaussian.gaussian_corrupt`).

        Raises:
            TypeError: If ``attention_mask`` is not ``torch.bool``.
            ValueError: If ``t`` is neither ``[B]`` nor ``[B, L]``.
        """
        check_attention_mask(attention_mask)
        check_time(t, x0)
        xt, noise = gaussian_corrupt(
            x0, self.schedule.alpha(t), self.schedule.sigma(t), generator=generator
        )
        if attention_mask is not None:
            valid = attention_mask.unsqueeze(-1)
            xt = torch.where(valid, xt, x0)
            noise = torch.where(valid, noise, 0.0)
        return CorruptionOutput(
            state=DiffusionState(x=xt, t=t, attention_mask=attention_mask),
            noise=noise,
        )

    def sample_prior(
        self,
        shape: tuple[int, ...],
        *,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """States of the given ``[B, L, D]`` shape drawn from ``sigma(1) N(0, I)``,
        the law of ``x_1`` when ``alpha(1) = 0``.

        The standard normal tensor is drawn with ``generator`` exactly as a
        plain ``torch.randn(shape, generator=generator, device=device)``, so
        its dtype is the global default dtype (float32 unless changed). The
        schedule's ``sigma`` is evaluated once, on the one-element time vector
        ``[1.0]`` (the ``[B]`` form every caller uses), and its value, cast to
        the dtype of the draw, multiplies the draw; the result keeps that
        dtype. For a schedule with ``sigma(1)`` exactly 1 (the built-in ones)
        the result is the standard normal draw itself, bit for bit.
        """
        noise = torch.randn(shape, generator=generator, device=device)
        sigma_1 = self.schedule.sigma(torch.ones(1, device=device))[0]
        return noise * sigma_1.to(noise.dtype)
