"""The x0 parameterization: the network predicts the clean state directly."""

from torch import Tensor

from dlmkit.parameterizations.base import Parameterization
from dlmkit.processes.base import GenerativeProcess
from dlmkit.registry import register
from dlmkit.types import DiffusionState, Prediction


@register("x0")
class X0Parameterization(Parameterization):
    """Take the raw denoiser output ``[B, L, D]`` as the predicted ``x_0``.

    It needs nothing of the process (``requires`` is empty) and does not read
    it. Declares ``guarantees = ("positionwise",)``.
    """

    provides = ("x0",)
    guarantees = ("positionwise",)

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: GenerativeProcess
    ) -> Prediction:
        return Prediction(x0=raw)
