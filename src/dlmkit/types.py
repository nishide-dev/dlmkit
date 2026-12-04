"""Data containers passed between dlmkit components.

Shapes follow the library conventions: tokens ``[B, L]`` long, time ``[B]``.
"""

import dataclasses
from dataclasses import dataclass, field

from torch import Tensor

__all__ = [
    "CorruptionOutput",
    "DiffusionState",
    "ELFState",
    "LossOutput",
    "Prediction",
]


@dataclass
class DiffusionState:
    """The state of a diffusion process at time ``t``.

    Attributes:
        x: The state at time ``t``; tokens ``[B, L]`` or continuous ``[B, L, D]``.
        t: Time in ``[0, 1]``, ``[B]``; ``t = 0`` is data and ``t = 1`` is noise.
        attention_mask: ``[B, L]`` bool, True at valid (non-padding) positions.
        total_noise: The total noise level ``sigma_bar(t) = -log alpha_t`` of
            the discrete diffusion family, ``[B]`` float32
            (:func:`dlmkit.functional.interpolating.total_noise`), for a
            network that is conditioned on it rather than on ``t``. The model
            fills it, from ``t`` and its process, in the copy of the state it
            hands such a network; no component of this package fills or reads
            it.
    """

    x: Tensor
    t: Tensor
    attention_mask: Tensor | None = None
    total_noise: Tensor | None = None


@dataclass
class CorruptionOutput:
    """The result of the forward (noising) process.

    Attributes:
        state: The corrupted state.
        noise: The noise used to corrupt the data, if the process has one
            (zero at padding). Gaussian diffusion fills it as part of its own
            output, and it is the target of a noise-predicting objective. No
            built-in objective reads it.
    """

    state: DiffusionState
    noise: Tensor | None = None


@dataclass
class Prediction:
    """A denoiser output after the parameterization has fixed its meaning.

    Attributes:
        log_probs: Log-probabilities over clean tokens, ``[B, L, V]``.
        x0: Predicted clean continuous state, ``[B, L, D]``.
        log_score: The log of the score ``s_y``, ``[B, L, V]``: at a position
            that uses the prediction (valid, with ``pi_{x_t} > 0``: every
            valid position of uniform diffusion, the masked positions of
            absorbing diffusion), entry ``y != x_t`` estimates ``log p_t(y) /
            p_t(x_t)`` of the sequences that differ at that position only.
            The entry ``y = x_t`` and the other positions are not read
            (the forward rate into them is 0).
        logits: The network's raw logits over clean tokens, ``[B, L, V]``, in
            the network's dtype, for a sampler that reproduces a published
            generation routine computing on them (the softmax
            parameterization provides it beside ``log_probs``).
    """

    log_probs: Tensor | None = None
    x0: Tensor | None = None
    log_score: Tensor | None = None
    logits: Tensor | None = None

    def has(self, field: str) -> bool:
        """Whether the prediction holds the field ``field`` (one of its
        dataclass fields), without computing a field that a subclass derives
        on first read.

        Raises:
            ValueError: If ``field`` is not a field of the prediction.
        """
        if field not in {f.name for f in dataclasses.fields(self)}:
            raise ValueError(f"{field!r} is not a field of {type(self).__name__}")
        return getattr(self, field) is not None

    def computed(self) -> tuple[str, ...]:
        """The fields derived on first read that have been computed (none for
        a prediction whose fields are all given)."""
        return ()


@dataclass
class LossOutput:
    """A training loss and the metrics to log with it.

    Attributes:
        loss: Scalar loss to optimize.
        metrics: Named tensors for logging.
    """

    loss: Tensor
    metrics: dict[str, Tensor] = field(default_factory=dict)


@dataclass(kw_only=True)
class ELFState(DiffusionState):
    """A ``DiffusionState`` with the inputs that the ELF network reads.

    The ELF network takes, besides the state and the time, the mode of each
    row (denoising or decoding), its previous prediction (self-conditioning)
    and a guidance scale (the guidance is learned in training, so the scale
    is an input rather than a second call). They are fields of this
    subclass, not of ``DiffusionState``, so that the other components are
    unchanged. ``ELFObjective`` builds such states and exposes ``state_type =
    ELFState``; the network that reads them exposes the same.

    The fields below have no default and are keyword-only:
    ``ELFState(x=..., t=..., decode=..., self_condition=..., guidance_scale=...)``.
    The class checks nothing; the network that reads the state checks it.

    Attributes:
        decode: ``[B]`` bool, True for a row in the decoding mode and False
            for a row in the denoising mode.
        self_condition: The previous prediction of the clean state that the
            network is conditioned on, the shape of ``x`` (``[B, L, D]``);
            zero when there is none.
        guidance_scale: The guidance scale ``omega`` that the network takes
            as an input, ``[B]``.
    """

    decode: Tensor
    self_condition: Tensor
    guidance_scale: Tensor
