"""The log-score parameterization: the network's output read as a log-score."""

import math
from typing import cast

import torch
from torch import Tensor

from dlmkit._time_shapes import against, layout_of, read_times
from dlmkit.parameterizations.base import Parameterization
from dlmkit.processes.base import GenerativeProcess
from dlmkit.protocols import (
    HasInterpolatingMarginal,
    HasMaskingSchedule,
    satisfies,
)
from dlmkit.registry import register
from dlmkit.types import DiffusionState, Prediction


@register("log_score")
class LogScoreParameterization(Parameterization):
    """Read the raw output as the log of the score ``s_y`` (SEDD's output).

    At the positions that use the score, the valid positions with ``pi_{x_t}
    > 0`` (every valid position of uniform diffusion, the masked positions of
    absorbing diffusion), entry ``y != x_t`` of ``log_score`` is ``raw_y +
    c_t`` and entry ``x_t`` is 0, as in the reference. At the other positions
    (the unmasked positions of absorbing diffusion, ignored positions) it is
    the filler of :func:`~dlmkit.functional.interpolating.log_score_from_x0`,
    0 at ``x_t`` and ``-inf`` elsewhere: ``raw`` is not read there and no
    gradient flows to it. The forward rate into those positions is 0, so no
    component reads them. ``log_score`` is float32, also for half-precision
    raw outputs and under autocast.

    The scale ``c_t``. With ``scale_by_noise=False`` (the default) ``c_t =
    0``. With ``scale_by_noise=True`` it is ``log alpha_t - log(1 - alpha_t)
    - log(V - 1) = log a_t - log(V - 1)``, computed in float64 from
    ``schedule.alpha`` and ``schedule.one_minus_alpha`` at the state's time
    (``V`` the last dimension of ``raw``). Since ``alpha_t = e^-sigma_bar``,
    it is SEDD's ``-log(e^sigma_bar - 1) - log(V - 1)``, which the reference
    applies to absorbing diffusion only. A time where the computed
    ``alpha_t`` or ``1 - alpha_t`` is 0 (``t = 0`` among them) raises
    ``ValueError``. The scale is rejected with a uniform process: with
    ``scale_by_noise=True`` the instance's ``requires`` is
    ``(HasInterpolatingMarginal, HasMaskingSchedule)``.

    Declares ``provides = ("log_score",)``, ``requires =
    (HasInterpolatingMarginal,)`` and ``guarantees = ("positionwise",)`` (the
    scale is a function of each position's own time). Under absorbing
    diffusion no guarantee of a zero mask probability is needed: an unmasked
    position gets the filler, and at a masked position the mask column is
    the diagonal, which is not read. It has no parameters, so the state dict
    is empty.

    Args:
        scale_by_noise: Add ``c_t`` (absorbing diffusion only).

    Raises:
        TypeError: If ``scale_by_noise`` is not a ``bool``.
    """

    provides = ("log_score",)
    requires = (HasInterpolatingMarginal,)
    guarantees = ("positionwise",)

    def __init__(self, *, scale_by_noise: bool = False) -> None:
        super().__init__()
        if not isinstance(scale_by_noise, bool):
            raise TypeError(f"scale_by_noise must be a bool, got {scale_by_noise!r}")
        self.scale_by_noise = scale_by_noise
        if scale_by_noise:
            self.requires = (HasInterpolatingMarginal, HasMaskingSchedule)

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: GenerativeProcess
    ) -> Prediction:
        """Map the raw output ``[B, L, V]`` for tokens ``state.x`` to ``log_score``.

        Raises:
            ValueError: With ``scale_by_noise=True``, at a time where the
                computed ``alpha_t`` or ``1 - alpha_t`` is 0.
        """
        xt = state.x
        size = raw.shape[-1]
        valid = (
            torch.ones_like(xt, dtype=torch.bool)
            if state.attention_mask is None
            else state.attention_mask
        )
        # Promise 4 of HasInterpolatingMarginal: pi_{x_t} > 0 at the mask
        # token of an absorbing process, and at every token otherwise.
        if satisfies(process, HasMaskingSchedule):
            used = valid & (xt == process.mask_token_id)
        else:
            used = valid
        with torch.autocast(device_type=raw.device.type, enabled=False):
            score = raw.float()
            if self.scale_by_noise:
                # `requires` guarantees the protocol; the cast is for the
                # type checker.
                marginal = cast(HasInterpolatingMarginal, process)
                # The time-shape rule (docs/concepts/attention-structure.md):
                # a single time, one per row or one per position.
                _, read = read_times({"t": state.t}, *layout_of(xt))
                scale = self._scale(read["t"], marginal, size)
                score = score + against(scale, score)
            states = torch.arange(size, device=xt.device)
            at_xt = xt[..., None] == states
            score = torch.where(at_xt, 0.0, score)
            filler = torch.where(at_xt, 0.0, -torch.inf)
            return Prediction(log_score=torch.where(used[..., None], score, filler))

    @staticmethod
    def _scale(t: Tensor, process: HasInterpolatingMarginal, size: int) -> Tensor:
        """``c_t = log alpha_t - log(1 - alpha_t) - log(V - 1)``, as float32,
        of the shape of ``t`` (``[B]`` or ``[B, L]``)."""
        t64 = t.double()
        alpha = process.schedule.alpha(t64)
        one_minus_alpha = process.schedule.one_minus_alpha(t64)
        zero = (alpha == 0) | (one_minus_alpha == 0)
        if bool(zero.any()):
            i = tuple(zero.nonzero()[0].tolist())
            where = ", ".join(map(str, i))
            raise ValueError(
                f"scale_by_noise needs 0 < alpha_t < 1, but at t[{where}] = "
                f"{t64[i].item()} alpha_t = {alpha[i].item()} and 1 - alpha_t = "
                f"{one_minus_alpha[i].item()}"
            )
        c = alpha.log() - one_minus_alpha.log() - math.log(size - 1)
        return c.float()
