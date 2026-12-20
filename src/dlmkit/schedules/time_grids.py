"""Time grids that samplers step through at inference."""

from abc import ABC, abstractmethod

import torch
from torch import Tensor

from dlmkit._validation import positive_int
from dlmkit.registry import Component, register


class TimeGrid(Component, ABC):
    """The times a sampler steps through at inference."""

    @abstractmethod
    def times(self, *, device: torch.device) -> Tensor:
        """Return the times in decreasing order, float32."""


# The supported range of t_end = 0 (see LinearTimeGrid): fewer steps than
# 2^23, and every nonzero time a normal float32 (above 2^-126) once rounded.
_MAX_STEPS_TO_ZERO = 2**23
_MIN_STEP = 2.0**-125


@register("linear_time_grid")
class LinearTimeGrid(TimeGrid):
    """``num_steps`` equal steps from ``t_start`` down to ``t_end``.

    Args:
        num_steps: Number of steps, an integer of at least one.
        t_start: First time, in ``(0, 1]``.
        t_end: Last time, in ``[0, t_start)``. No built-in sampler but
            ``FLUNGSampler`` computes with it: each resolves its last step
            from that step's prediction (``MaskedAncestralSampler``
            force-unmasks everything, ``GaussianAncestralSampler`` rounds its
            last prediction of ``x_0`` to tokens, and
            ``InterpolatingAncestralSampler`` steps to ``t = 0``).
            ``FLUNGSampler`` reads it only for the size of its last step's
            backtrack and never calls the model at it. The default ``1e-3``
            gives the grids of the recorded reference samples.

    With ``t_end > 0`` the times are ``torch.linspace(t_start, t_end,
    num_steps + 1)``, as in the recorded samples. With ``t_end = 0`` they are
    built so that their precision can be stated: time ``k`` (counting up from
    the end) is ``t_start * (k / T)``, ``T = num_steps``, computed on the CPU
    in float64 (two correctly rounded operations, relative error about
    ``2^-52``) and rounded once to float32 (at most half a float32 ulp, which
    is ``2^-25`` on ``[0.5, 1)``, less below). So each time is within ``2^-25
    + 2^-52`` of ``t_start * k / T``, the last is exactly ``0`` and the first
    exactly ``float32(t_start)``; with ``t_start = 1`` this is D3PM's grid
    ``1, (T - 1)/T, ..., 1/T, 0`` with exact ends. The same values are
    returned on every device.

    Supported range for ``t_end = 0``: ``num_steps < 2^23`` and ``t_start /
    num_steps >= 2^-125``. Then the times are strictly decreasing in float32:
    adjacent exact times differ by ``d = t_start / T``; every nonzero time
    stays a normal float, so rounding moves it by at most ``2^-24`` of its
    value, plus the relative float64 error ``2^-52``; so two adjacent rounded
    times differ by more than ``t_start (1/T - 2^-23 - 2^-50)``, which is
    positive since ``1/T - 2^-23 > 2^-46`` for ``T <= 2^23 - 1``. The range is
    sufficient, not tight (with ``t_start = 1`` every ``T <= 2^24`` works, and
    ``T = 2^24 + 1`` puts more times in ``[0.5, 1)`` than float32 has there,
    so two coincide); outside it the arguments are rejected.

    Raises:
        TypeError: If ``num_steps`` is not an integer.
        ValueError: If ``num_steps`` is below one, the times are out of order,
            or ``t_end = 0`` and the arguments are outside the supported range.
    """

    def __init__(
        self, num_steps: int, t_start: float = 1.0, t_end: float = 1e-3
    ) -> None:
        num_steps = positive_int("num_steps", num_steps)
        if not 0 <= t_end < t_start <= 1:
            raise ValueError(
                f"need 0 <= t_end < t_start <= 1, got t_start={t_start}, t_end={t_end}"
            )
        if t_end == 0 and not (
            num_steps < _MAX_STEPS_TO_ZERO and t_start / num_steps >= _MIN_STEP
        ):
            raise ValueError(
                "with t_end = 0, need num_steps < 2^23 and t_start / num_steps >= "
                f"2^-125 (float32 times strictly decreasing), got num_steps="
                f"{num_steps}, t_start={t_start}"
            )
        self.num_steps = num_steps
        self.t_start = t_start
        self.t_end = t_end

    def times(self, *, device: torch.device) -> Tensor:
        """Return the ``num_steps + 1`` times in decreasing order, float32."""
        if self.t_end == 0:
            k = torch.arange(self.num_steps, -1, -1, dtype=torch.float64, device="cpu")
            times = self.t_start * (k / self.num_steps)
            return times.to(torch.float32).to(device)
        return torch.linspace(
            self.t_start, self.t_end, self.num_steps + 1, device=device
        )
