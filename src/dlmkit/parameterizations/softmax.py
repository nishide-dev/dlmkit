"""The plain softmax parameterization: logits to log-probabilities over x0."""

from torch import Tensor

from dlmkit.parameterizations.base import Parameterization
from dlmkit.processes.base import GenerativeProcess
from dlmkit.registry import register
from dlmkit.types import DiffusionState, Prediction


@register("softmax")
class SoftmaxParameterization(Parameterization):
    """Turn logits into log-probabilities over clean tokens with a log-softmax.

    Every token of the vocabulary keeps the probability the network gives it,
    at every position: under uniform diffusion an unchanged token may also have
    been corrupted, so the prediction needs the whole vocabulary as its support
    (unlike SUBS, which carries unmasked tokens over). The logits are cast to
    float32 before the log-softmax, so the result is float32 also for
    half-precision logits and under autocast.

    It also provides the logits themselves (``logits``, the network's output
    as given, in its dtype), which the samplers that reproduce published
    generation routines compute on.

    It needs nothing of the process (``requires`` is empty) and does not read
    it. It declares no ``guarantees``: it may put probability on any token,
    the mask token of an absorbing process included, so the components of the
    discrete diffusion family reject it with a masked process.
    """

    provides = ("log_probs", "logits")

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: GenerativeProcess
    ) -> Prediction:
        """Map logits ``[B, L, V]`` to float32 log-probabilities ``[B, L, V]``,
        and keep the logits."""
        return Prediction(log_probs=raw.float().log_softmax(dim=-1), logits=raw)
