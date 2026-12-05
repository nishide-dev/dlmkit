"""Data containers passed between dlmkit components.

Shapes follow the library conventions: tokens ``[B, L]`` long, time ``[B]``
(or ``[B, L]``, one time per position).
"""

import dataclasses
from dataclasses import dataclass, field

import torch
from torch import Tensor

__all__ = [
    "CorruptionOutput",
    "DiffusionState",
    "LossOutput",
    "Prediction",
]


@dataclass
class DiffusionState:
    """The state of a diffusion process at time ``t``.

    Attributes:
        x: The state at time ``t``; tokens ``[B, L]`` or continuous ``[B, L, D]``.
        t: Time in ``[0, 1]``; ``t = 0`` is data and ``t = 1`` is noise. One
            time per row, ``[B]``, or one time per position, ``[B, L]``. A
            state with a time per position is read only by components that
            declare it: a process and a network list ``"positionwise_time"``
            in their ``capabilities`` (see
            :func:`dlmkit.protocols.check_capabilities`); the model refuses to
            pass such a time to a network that does not.
        attention_mask: ``[B, L]`` bool, True at valid (non-padding) positions.
        total_noise: The total noise level ``sigma_bar(t) = -log alpha_t`` of
            the discrete diffusion family, ``[B]`` float32
            (:func:`dlmkit.functional.interpolating.total_noise`), for a
            network that is conditioned on it rather than on ``t``. The model
            fills it, from ``t`` and its process, in the copy of the state it
            hands such a network; no component of this package fills or reads
            it.
        attention_structure: Which positions each position may attend to, a
            ``[B, 1, L, L]`` or ``[1, 1, L, L]`` (the same for every row)
            ``torch.bool`` tensor: entry ``[b, 0, i, j]`` is True when query
            ``i`` may attend to key ``j``. ``None`` lets every position attend
            to every valid one. The model's ``predict`` combines it with
            ``attention_mask`` and gives the network the result as a
            ``[B, 1, L, L]`` boolean ``attention_mask``: a valid query never
            attends to a padded key, and every query keeps its own key (so a
            padded query attends at least to itself, and no row is empty;
            the output at a padded position stays unspecified). Only a
            network that declares ``"attention_structure"`` receives it.
        position_ids: The positions the network encodes, a ``[B, L]`` or
            ``[1, L]`` integer tensor. ``None`` keeps each network's own
            positions (``0 .. L - 1``, or counted from the first valid token
            under left padding for the networks that do so). Positions may
            repeat (the two halves of a two-stream input share them) and need
            not be increasing. Only a network that declares
            ``"position_ids"`` receives them. The DLMKit networks encode
            positions with RoPE and take any integer (the
            Nemotron-Labs-Diffusion port requires them to be at least 0).

    What is checked, when the state is built (also by
    ``dataclasses.replace``) and again by the model's ``predict``: a ``t`` of
    two or more dimensions must have the shape ``[B, L]`` of ``x``
    (``ValueError``); a ``t`` of zero or one dimension is not checked, and
    the dtype of ``t`` is never checked. The structure must be
    ``torch.bool`` (``TypeError``) of one of the two shapes above
    (``ValueError``); the position ids must be an integer tensor
    (``TypeError``, ``bool`` included) of one of the two shapes above
    (``ValueError``). Only shapes and dtypes are read, no values.

    The two new fields are keyword-only, so the four positional arguments
    (``x``, ``t``, ``attention_mask``, ``total_noise``) and the positional
    fields of a subclass keep their places. A subclass that defines its own
    ``__post_init__`` calls ``super().__post_init__()``; one that does not
    skips the check when it is built, and ``predict`` still makes it.
    """

    x: Tensor
    t: Tensor
    attention_mask: Tensor | None = None
    total_noise: Tensor | None = None
    # Keyword-only, so that the four positional arguments of the base and the
    # positional fields of a subclass keep their places.
    attention_structure: Tensor | None = field(default=None, kw_only=True)
    position_ids: Tensor | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        _check_layout(self)


def _check_layout(state: DiffusionState) -> None:
    """Check a time of two or more dimensions, the structure and the position
    ids against the batch and length of ``state.x`` (shapes and dtypes only;
    no value is read). The state calls it when it is built, and the model's
    ``predict`` calls it again (a subclass whose ``__post_init__`` does not
    call the base's skips the first check).

    Raises:
        TypeError: For a structure that is not ``torch.bool`` or position ids
            that are not integers.
        ValueError: For a shape that does not fit ``x``.
    """
    t, structure, positions = state.t, state.attention_structure, state.position_ids
    per_position = (
        isinstance(t, Tensor)
        and t.dim() >= 2
        # [B, 1, ...]: one time per row, which a state has always held.
        and not all(size == 1 for size in t.shape[1:])
    )
    if not (per_position or structure is not None or positions is not None):
        return
    batch, length = int(state.x.shape[0]), int(state.x.shape[1])
    if per_position and tuple(t.shape) != (batch, length):
        raise ValueError(
            f"t has shape {tuple(t.shape)}; a time per position has the batch and "
            f"length of x, [{batch}, {length}] (a time per row is [B])"
        )
    if structure is not None:
        if not isinstance(structure, Tensor) or structure.dtype != torch.bool:
            raise TypeError(
                "attention_structure must be a torch.bool tensor (True where the "
                "query may attend to the key)"
            )
        if (
            structure.dim() != 4
            or tuple(structure.shape[1:])
            != (
                1,
                length,
                length,
            )
            or int(structure.shape[0]) not in (1, batch)
        ):
            raise ValueError(
                f"attention_structure has shape {tuple(structure.shape)}; it must be "
                f"[B, 1, L, L] or [1, 1, L, L] with B = {batch}, L = {length}"
            )
    if positions is not None:
        if (
            not isinstance(positions, Tensor)
            or positions.dtype == torch.bool
            or positions.is_floating_point()
            or positions.is_complex()
        ):
            raise TypeError("position_ids must be an integer tensor")
        if (
            positions.dim() != 2
            or int(positions.shape[1]) != length
            or int(positions.shape[0]) not in (1, batch)
        ):
            raise ValueError(
                f"position_ids has shape {tuple(positions.shape)}; it must be "
                f"[B, L] or [1, L] with B = {batch}, L = {length}"
            )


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
