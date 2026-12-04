"""Schedules of the discrete diffusion family (absorbing and uniform)."""

import math
from abc import ABC, abstractmethod

import torch
from torch import Tensor, nn

from dlmkit.registry import Component, register


class InterpolatingSchedule(Component, nn.Module, ABC):
    """The coefficient ``alpha(t)`` of a discrete diffusion process's marginal.

    The processes of the discrete family have the marginal ``q(x_t = j | x_0 =
    v) = alpha_t delta(j, v) + (1 - alpha_t) pi_j``: keep ``x_0`` with
    probability ``alpha_t``, otherwise draw anew from the noise distribution
    ``pi``. For masked (absorbing-state) diffusion ``pi`` is a point mass on the
    mask token, so ``alpha_t`` is the probability that a token is still
    unmasked. For uniform diffusion a redraw may give the same token back, so
    ``alpha_t`` is not the probability of an observable event. The name is the
    family's (the marginal interpolates between the data and ``pi``), since
    the schedule serves both processes.

    Time runs over ``[0, 1]``: ``t = 0`` is data and ``t = 1`` is noise, so
    ``alpha`` decreases from (about) one to (about) zero.

    A subclass implements ``alpha`` and ``alpha_prime``. ``alpha`` must be
    continuous and non-increasing on ``[0, 1]``: the objective and the samplers
    assume it, and ``time_at_masked_fraction``, the inverse that a sampler uses
    to find the time of a partly masked state, relies on it. That inverse has a
    generic implementation (bisection with ``alpha`` alone); a subclass may
    override it with a closed form that meets the same contract: the same
    masked-fraction tolerance and the same exact cases (``t = 1`` for ``m =
    1``), not necessarily the same times.
    """

    @abstractmethod
    def alpha(self, t: Tensor) -> Tensor:
        """The probability ``alpha_t`` of keeping ``x_0``, same shape as ``t``.

        Under masked diffusion this is the probability that a token is not
        masked at time ``t``.
        """

    @abstractmethod
    def alpha_prime(self, t: Tensor) -> Tensor:
        """Time derivative ``d alpha / d t``, same shape as ``t``."""

    def one_minus_alpha(self, t: Tensor) -> Tensor:
        """``1 - alpha(t)``, with the same shape, dtype and device as ``t``.

        Equal to ``1 - alpha(t)`` in real arithmetic. In floating point a
        subclass may compute it more accurately than the subtraction, which
        loses relative precision where ``alpha(t)`` is close to one (small
        ``t``). This implementation is the subtraction;
        ``LogLinearInterpolatingSchedule`` overrides it with a closed form.

        Args:
            t: Times, floating point, any shape, in ``[0, 1]``. Times outside
                that range are not checked, and the result for them is not
                specified.
        """
        return 1 - self.alpha(t)

    def time_at_masked_fraction(self, fraction: Tensor) -> Tensor:
        """The time ``t`` in ``[0, 1]`` at which ``1 - alpha(t) = fraction``.

        This is the inverse of ``1 - alpha(t)`` for the schedule of any
        process. Under masked diffusion ``1 - alpha(t)`` is the expected
        fraction of masked positions at time ``t``, so this is the time at
        which the model was trained on states masked as much as one with the
        given fraction ``m``. Under uniform diffusion it is not the inverse of
        the fraction of changed tokens (that fraction is expected to be ``(1 -
        alpha(t)) (1 - 1 / V)``). Fractions outside
        the attainable range ``[1 - alpha(0), 1 - alpha(1)]`` are clamped to
        it: the result satisfies

            |(1 - alpha(t)) - clamp(m, 1 - alpha(0), 1 - alpha(1))| <= tol

        with ``t`` in ``[0, 1]``, where ``tol`` is set by floating point (see
        below). Within that guarantee, where ``alpha`` can tell times apart:

        - In range, a solution of ``1 - alpha(t) = m``. Where ``alpha`` is
          flat, or flat within rounding, the time is determined only up to
          that flat region; the bisection then returns a time near its late
          end, which may lie slightly beyond the exact late end.
        - ``m`` above ``1 - alpha(1)`` by more than ``tol`` gives ``t = 1``
          exactly. Within ``tol`` of that end the bound holds and ``t`` may be
          just below 1. The all-mask state (``m = 1``) always gives ``t = 1``
          exactly (enforced explicitly, since ``alpha(1) >= 0``), even where
          ``alpha(1)`` rounds to a tiny negative value. It is the prior every
          masked sampler starts from, the state the forward process reaches at
          ``t = 1`` with probability ``(1 - alpha(1))^L`` for ``L`` positions,
          and ``t = 1`` is the attainable time whose expected masked fraction
          is closest to it.
        - ``m`` below ``1 - alpha(0)`` by more than ``tol`` gives ``t = 0``
          exactly. Within ``tol`` of that end either answer meets the bound.

        The generic implementation bisects ``[0, 1]``, which needs ``alpha``
        continuous and non-increasing there (``ConfidenceUnmaskingSampler``
        checks the latter on a grid before sampling). It works with the
        target ``a = 1 - m`` rounded to the dtype of ``fraction``; the clamp
        decisions and the bisection compare the computed ``alpha`` with that
        same ``a``, so they cannot disagree. It calls ``alpha`` once for each
        end and ``k + 2`` times in the loop, ``k`` being the mantissa bits of
        the dtype (25 times for float32).

        The tolerance. With ``eps`` the dtype's machine epsilon (``2^-k``),
        ``tol = eps / 2 + delta + omega``: ``eps / 2`` bounds the rounding of
        ``1 - m``; ``delta`` bounds the error of ``alpha`` as evaluated in that
        dtype; ``omega`` bounds how much ``alpha`` drops between the two times
        the bisection ends with, which are at most ``eps / 2`` apart (``L *
        eps / 2`` for an ``L``-Lipschitz ``alpha``). For a schedule whose
        ``alpha`` is evaluated within ``eps`` of its value and has slope at
        most 2, ``tol <= 2.5 eps``: about ``3.0e-7`` in float32 and ``5.6e-16``
        in float64. The bound is on the masked fraction, not on ``t``.

        Args:
            fraction: Masked fractions, floating point, any shape.

        Returns:
            Times of the same shape, dtype and device as ``fraction``.
        """
        target = 1 - fraction  # the alpha to reach, rounded once
        zero = torch.zeros_like(fraction)
        one = torch.ones_like(fraction)
        # The clamps compare alpha with the same rounded target as the loop.
        before_start = self.alpha(zero) < target  # fraction < 1 - alpha(0)
        # fraction >= 1 - alpha(1); alpha(1) >= 0, so a fraction of 1 always is,
        # also where rounding makes alpha(1) slightly negative (cos(pi / 2)).
        at_end = (self.alpha(one) >= target) | (fraction >= 1)
        # Invariant inside the range: alpha(low) >= target > alpha(high).
        low, high = zero, one
        for _ in range(round(-math.log2(torch.finfo(fraction.dtype).eps)) + 2):
            mid = (low + high) / 2
            reached = self.alpha(mid) >= target
            low = torch.where(reached, mid, low)
            high = torch.where(reached, high, mid)
        return torch.where(at_end, one, torch.where(before_start, zero, low))


@register("log_linear")
class LogLinearInterpolatingSchedule(InterpolatingSchedule):
    """``alpha(t) = 1 - (1 - eps) t``.

    ``alpha`` is linear in ``t``, so the total noise ``sigma(t) = -log alpha(t)``
    is the log of a linear function of ``t``; the name follows the MDLM paper's
    usage. ``eps`` keeps ``alpha(1) = eps`` strictly positive.

    Args:
        eps: ``alpha(1)``, in ``[0, 1)``.

    Raises:
        ValueError: If ``eps`` is not in ``[0, 1)``.
    """

    def __init__(self, eps: float = 1e-3) -> None:
        super().__init__()
        if not 0 <= eps < 1:
            raise ValueError(f"eps must be in [0, 1), got {eps}")
        self.eps = eps

    def alpha(self, t: Tensor) -> Tensor:
        return 1 - (1 - self.eps) * t

    def alpha_prime(self, t: Tensor) -> Tensor:
        return torch.full_like(t, -(1 - self.eps))

    def one_minus_alpha(self, t: Tensor) -> Tensor:
        """``(1 - eps) t``, computed directly rather than as ``1 - alpha(t)``.

        A subclass that overrides ``alpha`` gets the base class's subtraction
        instead, since the closed form holds only for this ``alpha``.
        """
        if type(self).alpha is not LogLinearInterpolatingSchedule.alpha:
            return super().one_minus_alpha(t)
        return (1 - self.eps) * t

    def time_at_masked_fraction(self, fraction: Tensor) -> Tensor:
        """``fraction / (1 - eps)``, clamped to ``[0, 1]``.

        The closed form of the base class's contract: ``1 - alpha(t) = (1 -
        eps) t``. Fractions of at least ``1 - eps`` give ``1`` (up to rounding
        right at ``1 - eps``; the all-mask ``m = 1`` gives exactly ``1``), and
        negative ones give ``0``. A subclass that overrides
        ``alpha`` gets the generic inverse instead, since the closed form holds
        only for this ``alpha``.
        """
        if type(self).alpha is not LogLinearInterpolatingSchedule.alpha:
            return super().time_at_masked_fraction(fraction)
        return (fraction / (1 - self.eps)).clamp(0, 1)
