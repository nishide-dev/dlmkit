"""The plain softmax parameterization: logits to log-probabilities over x0."""

import torch
from torch import Tensor

from dlmkit.parameterizations.base import Parameterization
from dlmkit.processes.base import GenerativeProcess
from dlmkit.registry import register
from dlmkit.types import DiffusionState, Prediction

_PENDING = object()
"""The value of ``SoftmaxPrediction._log_probs`` before the first read."""


class _NotSupplied:
    """The type of the default of ``SoftmaxPrediction(log_probs=...)``: no
    value was given, so it is derived from the logits (``None`` is a value)."""


_NOT_SUPPLIED = _NotSupplied()


class SoftmaxPrediction(Prediction):
    """A prediction of :class:`SoftmaxParameterization` whose ``log_probs``,
    the float32 log-softmax of ``logits``, is computed on its first read and
    then kept, so that a sampler that reads only the logits never allocates
    the float32 ``[B, L, V]`` tensor.

    It behaves as the plain :class:`~dlmkit.types.Prediction` dataclass:

    - The value does not depend on where it is first read: it is computed
      with the grad mode that was in effect when the prediction was made
      (``torch.is_grad_enabled()`` at construction), so a first read inside
      ``torch.no_grad()`` of a prediction made with gradients still carries
      the graph, and a prediction made without gradients never does.
    - The logits must not be modified in place before the first read (the
      value is the log-softmax of the logits as they are at that read).
    - Assigning ``log_probs`` (a tensor or ``None``) replaces the derived
      value, as for the plain field.
    - ``dataclasses.replace`` returns a prediction of this class; it reads
      every field, so it computes ``log_probs`` first. ``repr`` shows a
      pending value without computing it. Equality and ``dataclasses.asdict``
      read the fields as for the plain dataclass (and so compute it).

    Args:
        log_probs: Given log-probabilities, or ``None`` (both kept as given,
            no derivation); when not passed, they are derived from
            ``logits``.
        x0, log_score, logits: As for :class:`~dlmkit.types.Prediction`.
    """

    def __init__(
        self,
        log_probs: Tensor | _NotSupplied | None = _NOT_SUPPLIED,
        x0: Tensor | None = None,
        log_score: Tensor | None = None,
        logits: Tensor | None = None,
    ) -> None:
        self.x0 = x0
        self.log_score = log_score
        self.logits = logits
        self._grad_enabled = torch.is_grad_enabled()
        if isinstance(log_probs, _NotSupplied):
            self._log_probs: object = None if logits is None else _PENDING
        else:
            self._log_probs = log_probs

    @property
    def log_probs(self) -> Tensor | None:
        """The float32 log-softmax of the logits, computed on first read
        under the grad mode of the prediction's construction."""
        if self._log_probs is _PENDING:
            logits = self.logits
            assert logits is not None
            with torch.set_grad_enabled(self._grad_enabled):
                self._log_probs = logits.float().log_softmax(dim=-1)
        value = self._log_probs
        assert value is None or isinstance(value, Tensor)
        return value

    @log_probs.setter
    def log_probs(self, value: Tensor | None) -> None:
        self._log_probs = value

    def has(self, field: str) -> bool:
        if field == "log_probs" and self._log_probs is _PENDING:
            return True
        return super().has(field)

    def computed(self) -> tuple[str, ...]:
        pending = self._log_probs is _PENDING or self.logits is None
        return () if pending else ("log_probs",)

    def __repr__(self) -> str:
        if self._log_probs is not _PENDING:
            return super().__repr__()
        return (
            f"{type(self).__name__}(log_probs=<derived from logits on first read>, "
            f"x0={self.x0!r}, log_score={self.log_score!r}, logits={self.logits!r})"
        )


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
    it. Of the ``guarantees`` it declares only ``"positionwise"`` (each
    position from that position alone): it may put probability on any token,
    the mask token of an absorbing process included, so the components of the
    discrete diffusion family reject it with a masked process.
    """

    provides = ("log_probs", "logits")
    guarantees = ("positionwise",)

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: GenerativeProcess
    ) -> Prediction:
        """Map logits ``[B, L, V]`` to float32 log-probabilities ``[B, L, V]``
        (computed when first read), and keep the logits."""
        return SoftmaxPrediction(logits=raw)
