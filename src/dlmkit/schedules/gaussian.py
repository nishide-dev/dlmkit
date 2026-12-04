"""Schedules for Gaussian diffusion."""

import math
from abc import ABC, abstractmethod
from typing import SupportsFloat

import torch
from torch import Tensor, nn

from dlmkit.registry import Component, register


class GaussianSchedule(Component, nn.Module, ABC):
    """Signal and noise scales of ``x_t = alpha(t) x_0 + sigma(t) noise``.

    Time runs over ``[0, 1]``: ``t = 0`` is data (``alpha = 1``, ``sigma = 0``)
    and ``t = 1`` is noise (``alpha`` about ``0``).
    """

    @abstractmethod
    def alpha(self, t: Tensor) -> Tensor:
        """Scale of the data at time ``t``, same shape as ``t``."""

    @abstractmethod
    def sigma(self, t: Tensor) -> Tensor:
        """Standard deviation of the noise at time ``t``, same shape as ``t``."""


class DifferentiableGaussianSchedule(GaussianSchedule):
    """A Gaussian schedule that also gives the time derivatives of its scales.

    The probability-flow ODE sampler needs the velocity
    ``u = alpha'(t) x_0 + sigma'(t) noise`` of ``x_t = alpha(t) x_0 + sigma(t)
    noise``, which needs ``alpha'`` and ``sigma'``; components that only use
    the marginal ``N(alpha x_0, sigma^2 I)`` keep accepting any
    ``GaussianSchedule``. Components that need the derivatives require
    ``HasDifferentiableGaussianSchedule`` of the process.

    The derivatives are those of the mathematical schedule, written out
    analytically, not the automatic derivative of the implementation: where
    an implementation clamps a value (as ``CosineGaussianSchedule`` clamps
    ``alpha`` at ``t = 1`` in float32), automatic differentiation gives 0
    there, which is not the derivative of the schedule.
    """

    @abstractmethod
    def alpha_prime(self, t: Tensor) -> Tensor:
        """``d alpha / dt`` at time ``t``, same shape as ``t``."""

    @abstractmethod
    def sigma_prime(self, t: Tensor) -> Tensor:
        """``d sigma / dt`` at time ``t``, same shape as ``t``."""


@register("cosine_gaussian")
class CosineGaussianSchedule(DifferentiableGaussianSchedule):
    """``alpha(t) = max(cos(pi t / 2), 0)``, ``sigma(t) = sin(pi t / 2)``.

    Variance preserving (``alpha^2 + sigma^2 = 1``), as in the cosine schedule of
    Nichol & Dhariwal (2021) without its offset.

    Endpoints: ``alpha(0) = 1``, ``sigma(0) = 0`` and ``sigma(1) = 1`` exactly.
    At ``t = 1`` the angle ``pi t / 2`` is rounded to the dtype: in float32 it
    lands just above ``pi / 2``, where the cosine is about ``-4.4e-8``, and the
    clamp makes ``alpha(1)`` exactly 0. In float64 the rounded angle lies below
    ``pi / 2`` and ``alpha(1)`` is about ``6.1e-17`` (in float16 and bfloat16,
    about ``4.8e-4``). ``alpha`` and ``sigma`` are therefore non-negative on
    ``[0, 1]`` in every dtype. On ``[0, 1]`` the clamp acts only where the
    cosine rounds below zero (float32 ``t = 1``); every other value is the plain
    cosine. Outside ``[0, 1]`` every negative cosine is clamped to 0 as well.

    Gradients: where the clamp acts, the gradient of ``alpha`` with respect to
    ``t`` is 0. At float32 ``t = 1`` it is therefore 0 instead of about
    ``-pi / 2``; in float64, float16 and bfloat16 the cosine at ``t = 1`` is
    positive and the gradient stays about ``-pi / 2``.

    Dividing by ``alpha`` (turning a noise or velocity prediction into ``x_0``)
    is undefined at ``t = 1``: ``alpha(1)`` is 0 or a rounding residue, not a
    scale, and ``x_t`` carries no information about ``x_0`` there. Such a
    conversion needs its own rule near the end of the schedule.
    """

    def alpha(self, t: Tensor) -> Tensor:
        return torch.cos(0.5 * math.pi * t).clamp_min(0)

    def sigma(self, t: Tensor) -> Tensor:
        return torch.sin(0.5 * math.pi * t)

    def alpha_prime(self, t: Tensor) -> Tensor:
        return -0.5 * math.pi * torch.sin(0.5 * math.pi * t)

    def sigma_prime(self, t: Tensor) -> Tensor:
        return 0.5 * math.pi * torch.cos(0.5 * math.pi * t).clamp_min(0)


@register("linear_gaussian")
class LinearGaussianSchedule(DifferentiableGaussianSchedule):
    """``alpha(t) = 1 - t``, ``sigma(t) = c t`` with ``c = noise_scale``.

    With ``c = 1`` (the default) this is the straight path between data and
    noise of rectified flow and of flow matching's optimal-transport path with
    ``sigma_min = 0`` (Liu et al., 2023, "Flow Straight and Fast"; Lipman et
    al., 2023, "Flow Matching for Generative Modeling", eq. 20, whose time runs
    the other way). Another ``c`` keeps the path straight and draws the noise
    with standard deviation ``c``, as ELF (Embedded Language Flows) does with
    ``c = 2``.

    ``alpha' = -1``, ``sigma' = c`` and ``alpha sigma' - alpha' sigma = c``.
    The endpoints ``alpha(0) = 1``, ``sigma(0) = 0``, ``alpha(1) = 0`` hold
    exactly in every dtype, and so does ``sigma(1) = c`` when ``c`` is exact in
    the dtype; ``GaussianDiffusion.sample_prior`` draws from ``sigma(1) N(0,
    I)``, the law of ``x_1``. With the default ``c = 1``, ``sigma(t)`` is
    ``t`` bit for bit. ``sigma / alpha = c t / (1 - t)`` strictly increases,
    so in exact arithmetic the Markov transition between two times has a
    positive variance; the ancestral sampler applies for scales whose squares
    and products with the data stay representable in the dtype used (``c = 2``
    is tested).

    ``noise_scale`` is configuration given to the constructor, not a buffer
    or parameter: it is not in ``state_dict``, so loading a checkpoint keeps
    the scale of the schedule it is loaded into. Rebuild the schedule with the
    same value (pickling the module keeps it).

    Args:
        noise_scale: ``c``, a positive real number whose rounding to float32
            is positive and finite. This is a rounding rule, not a pair of
            bounds: a value below the smallest float32 subnormal (about
            ``1.4e-45``) may round up to it, and a value just above the
            largest finite float32 (about ``3.4028e38``) may round down to it.
            The check covers only the scale itself; it does not keep
            computations with an extreme scale finite (``sigma^2`` underflows
            near the small end and overflows near the large end, and a scaled
            normal draw can overflow).

    Raises:
        TypeError: If ``noise_scale`` is a bool or not a real number.
        ValueError: If it, or its float32 rounding, is not positive and finite.
    """

    def __init__(self, noise_scale: float = 1.0) -> None:
        super().__init__()
        if isinstance(noise_scale, bool) or not isinstance(noise_scale, SupportsFloat):
            raise TypeError(f"noise_scale must be a real number, got {noise_scale!r}")
        scale = float(noise_scale)
        rounded = float(torch.tensor(scale, dtype=torch.float32, device="cpu"))
        if not (math.isfinite(scale) and scale > 0) or not (
            math.isfinite(rounded) and rounded > 0
        ):
            raise ValueError(
                "noise_scale must be positive and finite, also when rounded to "
                f"float32, got {scale}"
            )
        self.noise_scale = scale

    def alpha(self, t: Tensor) -> Tensor:
        return 1 - t

    def sigma(self, t: Tensor) -> Tensor:
        # Multiplying by 1.0 is exact, so the default scale returns t's values.
        return t * self.noise_scale

    def alpha_prime(self, t: Tensor) -> Tensor:
        return torch.full_like(t, -1.0)

    def sigma_prime(self, t: Tensor) -> Tensor:
        return torch.full_like(t, self.noise_scale)

    def extra_repr(self) -> str:
        return f"noise_scale={self.noise_scale}"
