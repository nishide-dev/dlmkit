"""The plain softmax parameterization: logits to log-probabilities over x0."""

from torch import Tensor

from dlmkit.parameterizations.base import Parameterization
from dlmkit.processes.base import GenerativeProcess
from dlmkit.registry import register
from dlmkit.types import DiffusionState, Prediction


class SoftmaxPrediction(Prediction):
    """A prediction of :class:`SoftmaxParameterization`: the logits, and the
    float32 log-softmax of them computed on first access of ``log_probs``
    (then kept). A sampler that reads only the logits never allocates the
    float32 ``[B, L, V]`` tensor."""

    def __init__(self, logits: Tensor) -> None:
        self.x0 = None
        self.log_score = None
        self.logits = logits
        self._log_probs: Tensor | None = None

    @property
    def log_probs(self) -> Tensor:
        """The float32 log-softmax of the logits, computed on first access."""
        if self._log_probs is None:
            logits = self.logits
            assert logits is not None
            self._log_probs = logits.float().log_softmax(dim=-1)
        return self._log_probs

    def has(self, field: str) -> bool:
        if field == "log_probs":
            return self.logits is not None
        return super().has(field)

    def computed(self) -> tuple[str, ...]:
        return () if self._log_probs is None else ("log_probs",)

    @log_probs.setter
    def log_probs(self, value: Tensor | None) -> None:
        raise AttributeError("log_probs is derived from the logits")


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
    generation routines compute on. The log-probabilities are computed when
    first read (:class:`SoftmaxPrediction`), so that those samplers do not
    allocate a float32 tensor of the batch, the length and the vocabulary.

    It needs nothing of the process (``requires`` is empty) and does not read
    it. It declares no ``guarantees``: it may put probability on any token,
    the mask token of an absorbing process included, so the components of the
    discrete diffusion family reject it with a masked process.
    """

    provides = ("log_probs", "logits")

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: GenerativeProcess
    ) -> Prediction:
        """Map logits ``[B, L, V]`` to float32 log-probabilities ``[B, L, V]``
        (computed when first read), and keep the logits."""
        return SoftmaxPrediction(raw)
