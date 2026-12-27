"""Data containers passed between dlmkit components.

Shapes follow the library conventions: tokens ``[B, L]`` long, time ``[B]``
(or ``[B, L]``, one time per position).
"""

import dataclasses
from dataclasses import dataclass, field

import torch
from torch import Tensor

from dlmkit._time_shapes import POSITION_DTYPES, classify_time, layout_of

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
        t: Time in ``[0, 1]``; ``t = 0`` is data and ``t = 1`` is noise. A
            tensor is read by the rule of
            ``docs/concepts/attention-structure.md``, "The shape of a time",
            in this order: exactly one element, of any rank, is a single
            time; ``[B]``, or ``[B]`` followed by singleton dimensions, is one
            time per row; exactly ``[B, L]`` with ``L > 1`` is one time per
            position; any other shape raises ``ValueError``. The time must be
            a ``torch.Tensor``: anything else (a Python number, ``None``, a
            tuple, a NumPy scalar) raises ``TypeError``. A single time is
            given as a one-element tensor, such as ``torch.tensor(0.5)``. A
            time per
            position is read only by components that declare it: a process and
            a network list ``"positionwise_time"`` in their ``capabilities``
            (see :func:`dlmkit.protocols.check_capabilities`); the model
            refuses to pass such a time to a network that does not.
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
            to every valid one. The bound method's ``predict`` combines it with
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
        self_condition: Self-conditioning: the network's previous estimate of
            the clean data, one entry per position, a ``[B, L, ...]`` tensor
            whose trailing shape and meaning the network defines (a clean
            state ``[B, L, D]``, a distribution over the vocabulary ``[B, L,
            V]``). ``None`` means that there is no previous estimate; a
            network that reads the field then uses its own "none" (zeros).
            The method that calls the network decides what it feeds back (the
            sampler carries the previous call's estimate, the objective makes
            a first pass without gradient). Only a network that declares
            ``"self_condition"`` receives it, as the keyword
            ``self_condition``.
        target_time: The target time of a network that takes two times (a
            flow map, which jumps from the state's time ``t`` to this one), in
            ``[0, 1]``: a tensor read by the same rule as ``t`` (a single
            time, one per row or one per position), independently of the
            form of ``t``. It has a meaning only at the positions whose time
            ``t`` is positive; a network that declares ``"target_time"``
            depends on nothing of it at the positions of time 0 (see
            :data:`dlmkit.protocols.NETWORK_CAPABILITIES`), so any value may
            stand there. ``None`` means that there is none. Only a network
            that declares ``"target_time"`` receives it, as the keyword
            ``target_time``.
        clean_tokens: The clean token ids of a network that reads the tokens
            of its clean positions besides the state ``x`` (a continuous
            state whose clean positions it embeds from their tokens), a
            ``[B, L]`` integer tensor. It has a meaning only at the positions
            whose time ``t`` is 0; a network that declares
            ``"clean_tokens"`` depends on nothing of it at the positions of
            positive time (see :data:`dlmkit.protocols.NETWORK_CAPABILITIES`),
            so any id may stand there, one out of the vocabulary's range or
            negative included. ``None`` means that there are none. Only a
            network that declares ``"clean_tokens"`` receives it, as the
            keyword ``clean_tokens``, with its dtype unchanged.
        log_snr: The noise level of a network conditioned on the log
            signal-to-noise ratio ``log(alpha^2 / sigma^2)`` rather than on the
            time: a tensor read by the same rule as ``t`` (a single value,
            one per row or one per position), independently of the form of
            ``t``. It has a meaning only at the positions whose time ``t`` is
            positive; a network that declares ``"log_snr"`` depends on
            nothing of it at the positions of time 0 (see
            :data:`dlmkit.protocols.NETWORK_CAPABILITIES`), so any value may
            stand there. Nothing checks that it agrees with ``t``: the
            component that builds the state keeps the two consistent.
            ``None`` means that there is none. Only a network that declares
            ``"log_snr"`` receives it, as the keyword ``log_snr``, with its
            dtype unchanged (a float64 value stays float64).

    What is checked, when the state is built (also by
    ``dataclasses.replace``) and again by the bound method's ``predict``: ``t`` is a
    tensor (``TypeError`` otherwise) that follows the rule above for the batch
    and length of ``x``, so any other shape (such as ``[2, 1]`` for ``B = 3``)
    raises ``ValueError``; its dtype is not checked. The structure must be
    ``torch.bool`` (``TypeError``) of one of the two shapes above
    (``ValueError``); the position ids must have
    one of the dtypes ``int8``, ``int16``, ``int32``, ``int64`` and ``uint8``
    (``TypeError`` for any other) and one of the two shapes above
    (``ValueError``); ``self_condition`` must be a tensor (``TypeError``)
    whose first two dimensions are the batch and length of ``x``
    (``ValueError``); ``target_time`` and ``log_snr`` must be tensors
    (``TypeError``) that follow the rule of ``t`` (``ValueError``), their
    dtypes not checked; ``clean_tokens`` must be a tensor of one of the dtypes
    of the position ids (``TypeError``) of shape ``[B, L]`` (``ValueError``).
    Only shapes and dtypes are read, no values.

    The fields after ``total_noise`` are keyword-only, so the four positional
    arguments (``x``, ``t``, ``attention_mask``, ``total_noise``) and the
    positional fields of a subclass keep their places. A subclass that defines its own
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
    self_condition: Tensor | None = field(default=None, kw_only=True)
    target_time: Tensor | None = field(default=None, kw_only=True)
    clean_tokens: Tensor | None = field(default=None, kw_only=True)
    log_snr: Tensor | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        _check_layout(self)


def _check_layout(state: DiffusionState) -> None:
    """Check the time, the target time and the log-SNR (by the time-shape
    rule), the structure, the position ids, the self-conditioning input and
    the clean tokens against the batch and length of ``state.x`` (shapes and
    dtypes only; no value is read). The state calls it when it is built, and
    the bound method's ``predict`` calls it again (a subclass whose
    ``__post_init__`` does not call the base's skips the first check).

    Raises:
        TypeError: For a time, target time, log-SNR or self-conditioning
            input that is not a tensor, a structure that is not
            ``torch.bool``, or position ids or clean tokens of another dtype
            than the ordinary integer ones.
        ValueError: For a time, target time, log-SNR, structure, position
            ids, self-conditioning input or clean tokens whose shape does not
            fit ``x``.
    """
    t, structure, positions = state.t, state.attention_structure, state.position_ids
    batch, length = layout_of(state.x)
    if not isinstance(t, Tensor):
        raise TypeError(
            "t must be a torch.Tensor: a single time (one element, of any rank), "
            "one time per row ([B], or [B] followed by singleton dimensions) or "
            "one time per position ([B, L]); a Python number t can be passed as "
            f"torch.tensor(t). Got {type(t).__name__}"
        )
    classify_time("t", t, batch, length)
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
        if not isinstance(positions, Tensor) or positions.dtype not in POSITION_DTYPES:
            raise TypeError(
                "position_ids must be an integer tensor (int8, int16, int32, int64 "
                "or uint8)"
            )
        if (
            positions.dim() != 2
            or int(positions.shape[1]) != length
            or int(positions.shape[0]) not in (1, batch)
        ):
            raise ValueError(
                f"position_ids has shape {tuple(positions.shape)}; it must be "
                f"[B, L] or [1, L] with B = {batch}, L = {length}"
            )
    condition = state.self_condition
    if condition is not None:
        if not isinstance(condition, Tensor):
            raise TypeError(
                f"self_condition must be a torch.Tensor, got {type(condition).__name__}"
            )
        if condition.dim() < 2 or tuple(condition.shape[:2]) != (batch, length):
            raise ValueError(
                f"self_condition has shape {tuple(condition.shape)}; it must be "
                f"[B, L, ...] with B = {batch}, L = {length}"
            )
    for name, single in (("target_time", "time"), ("log_snr", "value")):
        value = getattr(state, name)
        if value is None:
            continue
        if not isinstance(value, Tensor):
            raise TypeError(
                f"{name} must be a torch.Tensor read as a time (a single "
                f"{single}, one per row or one per position), got "
                f"{type(value).__name__}"
            )
        classify_time(name, value, batch, length)
    tokens = state.clean_tokens
    if tokens is not None:
        if not isinstance(tokens, Tensor) or tokens.dtype not in POSITION_DTYPES:
            raise TypeError(
                "clean_tokens must be an integer tensor (int8, int16, int32, int64 "
                "or uint8)"
            )
        if tuple(tokens.shape) != (batch, length):
            raise ValueError(
                f"clean_tokens has shape {tuple(tokens.shape)}; it must be "
                f"[B, L] with B = {batch}, L = {length}"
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
