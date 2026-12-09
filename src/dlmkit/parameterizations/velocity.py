"""The velocity parameterization: the network predicts ``dx_t / dt``."""

from typing import cast

import torch
from torch import Tensor

from dlmkit import _devices
from dlmkit._time_shapes import against, layout_of, read_times
from dlmkit.parameterizations.base import Parameterization
from dlmkit.processes.base import GenerativeProcess
from dlmkit.protocols import HasDifferentiableGaussianSchedule
from dlmkit.registry import register
from dlmkit.types import DiffusionState, Prediction


@register("velocity")
class VelocityParameterization(Parameterization):
    """Read the raw denoiser output ``[B, L, D]`` as the velocity ``u = dx_t /
    dt`` and fill ``Prediction.x0`` with the ``x_0`` it implies.

    ``x_0 = (sigma' x_t - sigma u) / D``, the formula of
    :func:`~dlmkit.functional.gaussian.x0_from_velocity`, which is defined
    at every time of the cosine and linear schedules. With the linear
    schedule this is the velocity of rectified flow and flow matching
    (Liu et al., 2023; Lipman et al., 2023), whose time runs the other way:
    their velocity is ``-u``. On a variance-preserving schedule it is a
    constant multiple of the v-prediction of Salimans & Ho (2022): ``u = D
    v``, with ``D = pi / 2`` for the cosine schedule.

    Precision: the schedule values ``sigma'``, ``sigma`` and ``D`` are computed
    from ``state.t`` in float64 (on the CPU for a device without float64,
    such as MPS) and rounded to float32; the raw output is
    converted to float32 (also under autocast) and ``x_0 = (sigma'_32 x_t -
    sigma_32 u_32) / D_32`` is computed in float32 with autocast disabled. It
    needs the schedule's derivatives
    (``requires = (HasDifferentiableGaussianSchedule,)``). Declares
    ``guarantees = ("positionwise",)``: the schedule's values are taken at
    each position's own time.

    Raises:
        ValueError: If ``D`` is not positive and finite at a time of
            ``state.t`` (a schedule outside the supported domain).
    """

    provides = ("x0",)
    requires = (HasDifferentiableGaussianSchedule,)
    guarantees = ("positionwise",)

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: GenerativeProcess
    ) -> Prediction:
        schedule = cast(HasDifferentiableGaussianSchedule, process).schedule
        # A device without float64 (MPS) computes the schedule on the CPU.
        # The time-shape rule (docs/concepts/attention-structure.md): a
        # single time, one per row or one per position.
        _, read = read_times({"t": state.t}, *layout_of(state.x))
        t = read["t"].to(_devices.float64_device(state.t.device)).double()
        values = (
            schedule.alpha(t),
            schedule.sigma(t),
            schedule.alpha_prime(t),
            schedule.sigma_prime(t),
        )
        alpha, sigma, alpha_prime, sigma_prime = values
        d = alpha * sigma_prime - alpha_prime * sigma
        bad = ~(torch.isfinite(d) & (d > 0))
        if bool(bad.any()):
            i = tuple(bad.nonzero()[0].tolist())
            raise ValueError(
                f"alpha * sigma_prime - alpha_prime * sigma must be positive and "
                f"finite, got {d[i].item()} at t = {t[i].item()}"
            )
        shape = tuple(against(t, raw).shape)
        sigma_prime_, sigma_, d_ = (
            v.float().to(raw.device).reshape(shape) for v in (sigma_prime, sigma, d)
        )
        with torch.autocast(device_type=raw.device.type, enabled=False):
            x0 = (sigma_prime_ * state.x.float() - sigma_ * raw.float()) / d_
        return Prediction(x0=x0)
