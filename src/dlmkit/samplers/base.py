"""The base class of samplers, the call they share and its output."""

import operator
from abc import ABC, abstractmethod
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, SupportsIndex, cast

import torch
from torch import Tensor, nn
from transformers.utils import ModelOutput

from dlmkit._devices import model_device
from dlmkit._validation import positive_int
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.parameterizations.base import Parameterization
from dlmkit.processes.base import GenerativeProcess
from dlmkit.protocols import (
    HasMaskingSchedule,
    HasTokenDecoding,
    check_capabilities,
    check_required_structure,
    check_requirements,
    satisfies,
)
from dlmkit.registry import Component
from dlmkit.types import DiffusionState, Prediction

if TYPE_CHECKING:
    from dlmkit.methods.method import DiffusionMethod
    from dlmkit.samplers.steps import StepScheduler


class SamplingModel(Protocol):
    """What a sampler needs of the model it samples: a model bound to its
    method (``method.bind(model)``, which :meth:`Sampler.sample` builds), or an
    object made by hand, which only the entries for extensions take
    (:meth:`Sampler.sample_bound`, :meth:`Sampler.scheduler_bound`).

    - ``process``: the forward process; the sampler draws the prior from it
      and reads its schedule.
    - ``representation``: the map between tokens and a continuous space, or
      ``None``; continuous samplers round their final state with it.
    - ``parameterization``: checked against the sampler's
      ``requires_prediction`` when sampling starts.
    - ``predict(state)``: the prediction for a state. A sampler never calls
      the network itself.

    A sampler also reads, when the model has them: ``device`` (the default
    sampling device), ``network.vocab_size`` (the range of prompt tokens),
    ``network.state_type`` (the ELF sampler), ``get_input_embeddings()``
    (the dtype of the estimates ``DiffusionGemmaSampler`` feeds back) and
    the training mode of the model's modules (restored after sampling).

    The base check when sampling starts (:meth:`Sampler.check`) reads two
    more attributes, when the model has them. ``network``: when the sampler
    lists capabilities in ``requires_network``, the network must declare
    them in ``capabilities`` on its class (a class attribute or a property;
    an instance attribute declares nothing), and a class that overrides
    ``forward`` after the declaring class must declare them again; a model
    without a ``network`` is then refused
    (:func:`dlmkit.protocols.check_capabilities`). ``objective``: one that
    lists ``"attention_structure"`` in its ``requires_network`` makes a
    sampler that does not build a structure refuse the model
    (:func:`dlmkit.protocols.check_required_structure`).

    These are what this interface and the base check read. A particular
    sampler or configuration can need more (such as an objective that
    requires a structure, or ``predict`` taking ``cache`` and
    ``commit_until`` when a cache is used); see that sampler's
    documentation.
    """

    @property
    def process(self) -> GenerativeProcess: ...

    @property
    def representation(self) -> nn.Module | None: ...

    @property
    def parameterization(self) -> Parameterization: ...

    def predict(self, state: DiffusionState) -> Prediction: ...


@dataclass
class SamplerOutput(ModelOutput):
    """What a sampler returns.

    The fields are a documented contract that the built-in samplers are
    written to keep; it is not checked at run time (neither for them nor
    for a user's sampler).

    Attributes:
        tokens: The sampled token ids, ``[B, L]`` long; the prompt's positions
            hold the prompt. With ``lengths``, row ``b``'s output is
            ``tokens[b, :lengths[b]]``, and the positions from ``lengths[b]``
            on are not part of it: they hold the sampler's ``pad_token_id``.
        nfe: The number of model calls (function evaluations) of this run,
            counted by the sampler (one call evaluates every row of the
            batch), or ``None``. With an end-of-sequence rule it depends on
            the data: at most the planned number of calls.
        final_state: For a continuous method, the state that was turned into
            tokens (the input of the representation's ``decode`` or
            ``unembed``), ``[B, L, D]``; ``None`` for a discrete method, and
            for ``FLUNGSampler``, which reads its tokens from its last
            prediction.
        num_masked: For a sampler that can leave mask tokens in its output
            (``LLaDASampler`` and ``DreamSampler``, as the published routines
            they reproduce), the number of mask tokens left at the generated
            positions of each sequence, ``[B]`` long; ``None`` for the
            samplers that leave none. With ``lengths``, only the generated
            positions before each row's end are counted, on the state before
            padding.
        lengths: With an end-of-sequence rule, where each row ends, ``[B]``
            long (exclusive, in the canvas's coordinates, prompt and padding
            included): one past the row's first EOS (the EOS is part of the
            output), or ``L`` for a row that did not end. ``None`` for a
            sampler without the rule, or a run that does not set it; every
            row then has the full width. Appended last, so that the indices
            of the other fields are unchanged; as for every ``ModelOutput``,
            a ``None`` field is left out of ``to_tuple()`` and of integer
            indexing.
    """

    tokens: Tensor
    nfe: int | None = None
    final_state: Tensor | None = None
    num_masked: Tensor | None = None
    lengths: Tensor | None = None


@contextmanager
def sampling_mode(model: object) -> Generator[None]:
    """Run in eval mode without gradients, then restore each module's mode.

    Samplers run their loop inside it. Unlike ``torch.inference_mode``, the
    tensors it produces can enter autograd later, and ``torch.enable_grad()``
    inside it turns gradients back on. A model that is not an ``nn.Module``
    only gets ``torch.no_grad()``.

    The modes are the model's own attributes, shared by every thread: while
    it runs, the model is in eval mode for everyone, and at its end each
    module gets back the mode it had at the start. Do not run it on a model
    that is being trained or sampled at the same time in another thread:
    the training would run in eval mode (without dropout), and the restore
    could put back a mode that another call has changed meanwhile.
    """
    modes = (
        [(module, module.training) for module in model.modules()]
        if isinstance(model, nn.Module)
        else []
    )
    if isinstance(model, nn.Module):
        model.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        for module, training in modes:
            module.training = training


SAMPLING_MODEL = ("process", "parameterization", "representation", "predict")
"""The members of :class:`SamplingModel`."""


def has_sampling_members(model: object) -> bool:
    """Whether ``model`` has the members of :class:`SamplingModel`."""
    return all(hasattr(model, name) for name in SAMPLING_MODEL)


def check_sampling_model(
    model: object,
    *,
    calls: str = "sampler.sample(model, method=method) or "
    "sampler.scheduler(model, method=method)",
) -> None:
    """Refuse a model that is not bound to a method where a
    :class:`SamplingModel` is taken; ``calls`` are the calls that take the
    model itself, for the error.

    Raises:
        TypeError: If ``model`` lacks one of the members, with the calls that
            take the model itself.
    """
    if not has_sampling_members(model):
        raise TypeError(
            f"got {type(model).__name__}, which is not bound to a method (it lacks "
            f"some of {', '.join(SAMPLING_MODEL)}): call {calls}, or bind it with "
            "method.bind(model)"
        )


def sampling_device(model: object, device: torch.device | str | None) -> torch.device:
    """The device to sample on: ``device``, or the model's ``device``, or the
    device of its first parameter, or the CPU; while Accelerate offloads that
    parameter, the execution device of the first of its hooks that has one.

    Raises:
        IncompatibleComponentsError: If ``device`` is ``None``, the model is
            on the meta device and no Accelerate hook names the device its
            calls run on.
    """
    if device is not None:
        return torch.device(device)
    if isinstance(model, nn.Module):
        return model_device(model)
    found = getattr(model, "device", None)
    return found if isinstance(found, torch.device) else torch.device("cpu")


def same_device(first: torch.device, second: torch.device) -> bool:
    """Whether two devices are the same device: the same type and index.

    A CUDA device without an index is the current CUDA device; on another
    device type a missing index is index 0 (the CPU has a single device).
    """

    def resolved(device: torch.device) -> tuple[str, int]:
        if device.index is not None:
            return device.type, device.index
        if device.type == "cuda":
            return device.type, torch.cuda.current_device()
        return device.type, 0

    return resolved(first) == resolved(second)


def check_generator(generator: torch.Generator | None, device: torch.device) -> None:
    """Every draw is made on the sampling device with the generator, so the
    generator must be on that device, index included (torch would otherwise
    fail at the first draw, after the model may have been called, or draw on
    another device).

    Raises:
        TypeError: If ``generator`` is neither ``None`` nor a generator.
        ValueError: If it is on another device (see :func:`same_device`).
    """
    if generator is None:
        return
    if not isinstance(generator, torch.Generator):
        raise TypeError(
            "generator must be a torch.Generator or None, got "
            f"{type(generator).__name__}"
        )
    if not same_device(generator.device, device):
        raise ValueError(
            f"the generator is on {generator.device} but sampling runs on {device}; "
            "create it there (torch.Generator(device=...)), since every draw is "
            "made on the sampling device"
        )


def check_length(model: object, canvas: "Canvas") -> None:
    """Refuse a canvas longer than the model declares it takes.

    The bound is the network's ``config.max_position_embeddings`` when the
    model has one (ELF); a model without it is not bounded here.

    Raises:
        ValueError: If ``canvas.seq_len`` is above the bound.
    """
    config = getattr(getattr(model, "network", None), "config", None)
    bound = getattr(config, "max_position_embeddings", None)
    if (
        isinstance(bound, int)
        and not isinstance(bound, bool)
        and canvas.seq_len > bound
    ):
        raise ValueError(
            f"seq_len {canvas.seq_len} is above the {bound} positions the model's "
            "network takes (max_position_embeddings)"
        )


@dataclass(frozen=True)
class Canvas:
    """The sequences a sampler fills: their shape, the sampling device, and the
    positions a prompt fixes.

    Attributes:
        batch_size: Number of sequences ``B``.
        seq_len: Length of each sequence ``L``.
        device: The sampling device.
        prompt_ids: ``[B, L]`` long, the fixed tokens (read where
            ``prompt_mask`` is True), or ``None`` without a prompt.
        prompt_mask: ``[B, L]`` bool, True at the positions the prompt fixes
            (padding included), or ``None`` without a prompt.
        attention_mask: ``[B, L]`` bool, False at padding, or ``None`` when
            every position is valid. Samplers pass it to the model with every
            state, so padding is not attended to.
    """

    batch_size: int
    seq_len: int
    device: torch.device
    prompt_ids: Tensor | None = None
    prompt_mask: Tensor | None = None
    attention_mask: Tensor | None = None

    def place(self, x: Tensor) -> Tensor:
        """``x`` (the prior's draw) with the prompt's tokens at its positions."""
        if self.prompt_ids is None or self.prompt_mask is None:
            return x
        return torch.where(self.prompt_mask, self.prompt_ids, x)

    def num_free(self) -> int:
        """The number of positions to generate in each sequence.

        Raises:
            ValueError: If the prompt fixes different numbers of positions in
                different sequences.
        """
        if self.prompt_mask is None:
            return self.seq_len
        free = (~self.prompt_mask).sum(-1)
        if bool((free != free[0]).any()):
            raise ValueError(
                "this sampler needs the same number of free positions in every "
                f"sequence, but the prompt leaves {free.tolist()}"
            )
        return int(free[0])


def make_canvas(
    *,
    batch_size: int | None,
    seq_len: int | None,
    prompt_ids: Tensor | None,
    prompt_mask: Tensor | None,
    device: torch.device,
    attention_mask: Tensor | None = None,
) -> Canvas:
    """Check the arguments of ``sample`` that describe the sequences.

    Without a prompt, ``batch_size`` and ``seq_len`` are required. With
    ``prompt_ids`` alone it is a prefix ``[B, P]`` of every sequence, and
    ``seq_len`` (required, above ``P``) is the full length. With
    ``prompt_mask`` too, both are ``[B, L]`` and the mask is True where the
    prompt fixes the token (the other entries of ``prompt_ids`` are not
    read); ``seq_len`` may then be omitted. ``batch_size``, when given with a
    prompt, must equal ``B``. Every sequence keeps at least one free position.

    ``attention_mask`` (with a prompt only) has the shape of ``prompt_ids``
    and is False (or 0) at padding: for a prefix it covers the prefix and
    the generated positions after it are valid; for a full canvas it covers
    the canvas. Padding positions are fixed (they keep the token of
    ``prompt_ids``, are never generated and are not counted among the
    positions to generate) and are not attended to. A mask without padding
    is dropped, so the sampling is exactly that without a mask.

    Raises:
        TypeError: For a value of the wrong type or dtype.
        ValueError: For missing, inconsistent or out-of-range values.
    """
    if prompt_ids is None:
        if prompt_mask is not None:
            raise ValueError("prompt_mask needs prompt_ids")
        if attention_mask is not None:
            raise ValueError(
                "attention_mask marks the padding of a prompt and needs prompt_ids"
            )
        if batch_size is None or seq_len is None:
            raise ValueError("give batch_size and seq_len, or a prompt")
        return Canvas(
            positive_int("batch_size", batch_size),
            positive_int("seq_len", seq_len),
            device,
        )
    if not isinstance(prompt_ids, Tensor) or prompt_ids.dtype != torch.long:
        raise TypeError("prompt_ids must be a torch.long tensor")
    if prompt_ids.dim() != 2:
        raise ValueError(
            f"prompt_ids must be [batch, length], got shape {tuple(prompt_ids.shape)}"
        )
    batch, length = prompt_ids.shape
    valid = _valid_positions(attention_mask, prompt_ids)
    if prompt_mask is None:
        if seq_len is None:
            raise ValueError(
                "a prefix prompt (prompt_ids without prompt_mask) needs seq_len"
            )
        seq_len = positive_int("seq_len", seq_len)
        if seq_len <= length:
            raise ValueError(
                f"seq_len {seq_len} leaves nothing to generate after a prompt of "
                f"{length} tokens"
            )
        mask = torch.zeros(batch, seq_len, dtype=torch.bool, device=device)
        mask[:, :length] = True
        ids = torch.zeros(batch, seq_len, dtype=torch.long, device=device)
        ids[:, :length] = prompt_ids.to(device)
        if valid is not None:
            valid = torch.cat(
                [
                    valid.to(device),
                    torch.ones(
                        batch, seq_len - length, dtype=torch.bool, device=device
                    ),
                ],
                dim=1,
            )
    else:
        if not isinstance(prompt_mask, Tensor) or prompt_mask.dtype != torch.bool:
            raise TypeError("prompt_mask must be a torch.bool tensor")
        if prompt_mask.shape != prompt_ids.shape:
            raise ValueError(
                f"prompt_mask {tuple(prompt_mask.shape)} and prompt_ids "
                f"{tuple(prompt_ids.shape)} must have the same shape"
            )
        if seq_len is not None and positive_int("seq_len", seq_len) != length:
            raise ValueError(
                f"seq_len {seq_len} differs from the prompt's length {length}"
            )
        seq_len = length
        mask = prompt_mask.to(device)
        ids = prompt_ids.to(device)
        if valid is not None:
            valid = valid.to(device)
    if valid is not None:
        # Padding is fixed; a mask without padding is dropped.
        mask = mask | ~valid
        if bool(valid.all()):
            valid = None
    if bool(mask.all(-1).any()):
        raise ValueError(
            "the prompt (with its padding) fixes every position of some sequence"
        )
    if batch_size is not None and positive_int("batch_size", batch_size) != batch:
        raise ValueError(f"batch_size {batch_size} differs from the prompt's {batch}")
    if batch < 1:
        raise ValueError("the prompt has no sequence")
    return Canvas(batch, seq_len, device, ids, mask, valid)


def _valid_positions(
    attention_mask: Tensor | None, prompt_ids: Tensor
) -> Tensor | None:
    """``attention_mask`` as bool (True at valid positions), checked against
    the prompt's shape."""
    if attention_mask is None:
        return None
    if not isinstance(attention_mask, Tensor) or attention_mask.is_floating_point():
        raise TypeError("attention_mask must be a bool or integer tensor")
    if attention_mask.shape != prompt_ids.shape:
        raise ValueError(
            f"attention_mask {tuple(attention_mask.shape)} must have the shape of "
            f"prompt_ids {tuple(prompt_ids.shape)}"
        )
    if attention_mask.dtype == torch.bool:
        return attention_mask
    return attention_mask != 0


def check_prompt(sampler: object, model: SamplingModel, canvas: Canvas) -> None:
    """Check a prompt against the model, before any model call.

    The sampler (or scheduler) must declare ``supports_prompt = True``; an
    object that does not declare it takes no prompt. A prompt fixes tokens
    that the sampler keeps; only absorbing diffusion
    leaves a clean token unchanged at every step, as its training leaves a
    context position clean. The tokens must be ids of the network's
    vocabulary (when the network declares ``vocab_size``) other than the
    mask token's.

    Padding (positions the attention mask marks) may hold the mask token
    only for a sampler that declares ``fixed_by_position = True``: one that
    tells fixed positions from free ones by position, not by token
    (``LLaDASampler``, ``DreamSampler`` and their step forms). The other
    built-in samplers find the positions to generate by the mask token, so
    padding with the mask token's id would be generated; they refuse it.

    Raises:
        IncompatibleComponentsError: If the sampler takes no prompt, or the
            process does not satisfy ``HasMaskingSchedule``.
        ValueError: If a prompt token is the mask token, padding holds it for
            a sampler that does not declare ``fixed_by_position``, or a fixed
            token is outside the vocabulary.
    """
    if canvas.prompt_ids is None or canvas.prompt_mask is None:
        return
    name = type(sampler).__name__
    if not getattr(sampler, "supports_prompt", False):
        raise IncompatibleComponentsError(f"{name} does not take a prompt")
    process = model.process
    if not satisfies(process, HasMaskingSchedule):
        raise IncompatibleComponentsError(
            f"{name} keeps a prompt fixed under absorbing diffusion only (a "
            "process satisfying HasMaskingSchedule), but the model has "
            f"{type(process).__name__}"
        )
    fixed = canvas.prompt_ids[canvas.prompt_mask]
    is_mask = canvas.prompt_ids == process.mask_token_id
    padding = (
        torch.zeros_like(is_mask)
        if canvas.attention_mask is None
        else ~canvas.attention_mask
    )
    if bool((is_mask & canvas.prompt_mask & ~padding).any()):
        raise ValueError(
            f"the prompt holds the mask token {process.mask_token_id} at a fixed "
            "position; fixed positions hold clean tokens"
        )
    if bool((is_mask & padding).any()) and not getattr(
        sampler, "fixed_by_position", False
    ):
        raise ValueError(
            f"the padding holds the mask token {process.mask_token_id}, which {name} "
            "would generate: it finds the positions to generate by the mask token. "
            "Pad with another token, or use a sampler that declares "
            "fixed_by_position (LLaDASampler, DreamSampler)"
        )
    vocab_size = getattr(getattr(model, "network", None), "vocab_size", None)
    if isinstance(vocab_size, SupportsIndex) and not isinstance(vocab_size, bool):
        size = operator.index(vocab_size)
        if bool(((fixed < 0) | (fixed >= size)).any()):
            raise ValueError(
                f"the prompt holds a token outside the network's vocabulary [0, {size})"
            )
    elif bool((fixed < 0).any()):
        raise ValueError("the prompt holds a negative token id")


def check_padding(sampler: object, canvas: Canvas) -> None:
    """Refuse a canvas with padding (an ``attention_mask`` with a False entry)
    for a sampler that does not declare ``supports_padding = True``.

    Padding support is an explicit capability, as ``supports_prompt`` is: a
    sampler that declares it takes ``sample(..., attention_mask=...)``, keeps
    padding fixed, does not count it among the positions to generate and
    passes the mask to the model. The built-in samplers that take prompts
    declare it.

    Raises:
        IncompatibleComponentsError: If the canvas has padding and the
            sampler does not declare ``supports_padding``.
    """
    if canvas.attention_mask is None:
        return
    if not getattr(sampler, "supports_padding", False):
        raise IncompatibleComponentsError(
            f"{type(sampler).__name__} does not take padding (an attention_mask): "
            "it does not declare supports_padding"
        )


def _check_end_of_sequence(owner: object, model: SamplingModel) -> None:
    """Check the end-of-sequence settings of a sampler or a step form
    (``eos_token_id`` and ``pad_token_id``), before any model call.

    Nothing is checked when ``eos_token_id`` is ``None`` (no rule). With the
    rule, ``pad_token_id`` is required: it fills the output after each
    row's end, and the lengths, not the padding, tell where a row ends. When
    the model's process has a mask token, neither the padding nor any EOS id
    may be it: the padding would be indistinguishable from masks left in
    the output, and a mask is never a committed token. The padding may be
    an EOS id.

    Raises:
        TypeError: If an id is not an integer.
        ValueError: If ``pad_token_id`` is missing, an id is negative, no EOS
            id is given, or an id is the mask token.
    """
    from dlmkit.functional._stopping import eos_ids

    eos = getattr(owner, "eos_token_id", None)
    if eos is None:
        return
    name = type(owner).__name__
    ids = eos_ids(eos)
    pad = getattr(owner, "pad_token_id", None)
    if pad is None:
        raise ValueError(
            f"{name} sets eos_token_id but no pad_token_id; the output is padded "
            "after each row's end, so the end-of-sequence rule needs one"
        )
    if isinstance(pad, bool) or not isinstance(pad, SupportsIndex):
        raise TypeError(f"{name}.pad_token_id must be a token id, got {pad!r}")
    pad = operator.index(pad)
    if pad < 0:
        raise ValueError(f"{name}.pad_token_id must be non-negative, got {pad}")
    mask = getattr(model.process, "mask_token_id", None)
    if mask is None:
        return
    if pad == mask:
        raise ValueError(
            f"{name}.pad_token_id is the mask token {mask}: padding would be "
            "indistinguishable from masks left in the output"
        )
    if mask in ids:
        raise ValueError(
            f"{name}.eos_token_id holds the mask token {mask}, which is never a "
            "committed token"
        )


def _check_prefix_canvas(owner: object, canvas: Canvas) -> None:
    """Refuse, for a sampler with the end-of-sequence rule, a canvas with a
    fixed position after a generated one in some row (fixed-position
    infilling): the output is cut at each row's end, which would drop the
    fixed positions after it. A prefix prompt (with left padding) is taken.

    Raises:
        ValueError: If some row has a fixed position after a generated one.
    """
    if canvas.prompt_mask is None:
        return
    free = ~canvas.prompt_mask
    first = free.to(torch.uint8).argmax(-1, keepdim=True)
    positions = torch.arange(canvas.seq_len, device=free.device)[None, :]
    if bool((canvas.prompt_mask & (positions > first)).any()):
        raise ValueError(
            f"{type(owner).__name__} ends rows at EOS and cuts the output there, "
            "so it takes only canvases whose generated positions all come after "
            "the fixed ones (a prefix prompt); this canvas has a fixed position "
            "after a generated one"
        )


def _pad_after(tokens: Tensor, lengths: Tensor, pad_token_id: int) -> Tensor:
    """A copy of ``tokens`` (``[B, L]``) with ``pad_token_id`` from each
    row's end ``lengths`` (``[B]``) on."""
    positions = torch.arange(tokens.shape[1], device=tokens.device)[None, :]
    after = positions >= lengths.to(tokens.device)[:, None]
    return tokens.masked_fill(after, pad_token_id)


class Sampler(Component, ABC):
    """A generation algorithm, kept outside the model so that one trained model
    can be sampled by several of them. It owns its loop, and its state lives
    only inside one call.

    Every sampler has the same call, :meth:`sample`: the model, the method
    where the default of the model's class is not wanted, the sequences (a
    batch size and a length, or a prompt), the generator and the device. It
    binds the method to the model and calls :meth:`sample_bound`, which checks
    the arguments, the model's components (:meth:`check`) and the canvas
    (:meth:`check_canvas`) before any random draw or model call, then runs
    :meth:`generate` under :func:`sampling_mode`. Subclasses implement
    ``generate``, obtain every prediction from ``model.predict`` and declare
    what they need in the attributes below; a check that the declarations
    cannot express goes in an override of :meth:`check` (about the model) or
    :meth:`check_canvas` (about the canvas) that calls the base method first.

    Sampling switches the model to eval mode for its duration and restores
    each module's mode afterwards (:func:`sampling_mode`): do not sample a
    model object while it is being trained, or sampled by another call, in
    another thread.

    Attributes:
        requires: Capability protocols the model's process must satisfy.
        requires_representation: Capability protocols the model's
            representation must satisfy; a model without one fails them.
        requires_network: Capabilities the model's network must declare
            (names of :data:`dlmkit.protocols.NETWORK_CAPABILITIES`).
        requires_process: Capabilities the model's process must declare
            (names of :data:`dlmkit.protocols.PROCESS_CAPABILITIES`).
        requires_prediction: Fields of ``Prediction`` the model's
            parameterization must fill, as declared in its ``provides``.
        supports_prompt: Whether :meth:`sample` takes a prompt (the samplers
            of absorbing diffusion do).
        supports_padding: Whether :meth:`sample` takes padding of the prompt
            (``attention_mask``); the built-in samplers that take a prompt do.
        variable_length: Whether this sampler, as configured, ends rows at
            an end-of-sequence rule and returns ``SamplerOutput.lengths``.
            The evaluation runner reads it before generating, to refuse a
            task that does not take lengths. Among the built-in samplers,
            ``BlockDiffusionSampler``, ``NemotronDiffusionSampler`` and
            ``DiffusionGemmaSampler`` with ``eos_token_id`` set it.

    Samplers are registered components: :func:`dlmkit.registry.to_config`
    writes one as ``{"type": name, **arguments}``.
    Each built-in sampler but ``NemotronDiffusionSampler``,
    ``DiffusionGemmaSampler``, ``FLUNGBlockSampler`` and
    ``NemotronSigmaSampler`` also has a step form (:meth:`scheduler`) that the
    generic loop :class:`~dlmkit.samplers.StepSampler` drives to the same
    result, bit for bit; some options have none.

    A subclass that replaces the whole call overrides :meth:`sample_bound`,
    which the evaluation calls too, and one with a step form of its own
    :meth:`scheduler_bound`. One that defines ``sample`` or ``scheduler``,
    itself or through a mixin, is refused when the class is made
    (``TypeError``): the calls of the bound entries would pass by it without a
    word.
    """

    requires: tuple[type, ...] = ()
    requires_representation: tuple[type, ...] = ()
    requires_prediction: tuple[str, ...] = ()
    # Annotations only: no attributes on the base (absent means nothing is
    # required), so a subclass from before 0.2.0 may still use the names.
    requires_network: tuple[str, ...]
    requires_process: tuple[str, ...]
    supports_prompt: bool = False
    supports_padding: bool = False
    variable_length: bool = False

    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        for name in ("sample", "scheduler"):
            if getattr(cls, name) is not getattr(Sampler, name):
                raise TypeError(
                    f"{cls.__name__} defines {name}, which only binds the model "
                    f"and calls {name}_bound; a call of {name}_bound (the "
                    "evaluation calls sample_bound) would pass by it. Define "
                    f"{name}_bound(self, bound, ...) instead, which takes the "
                    "bound model"
                )

    def check(self, model: SamplingModel) -> None:
        """Check that ``model`` can be sampled by this sampler: the protocols
        and prediction fields it requires
        (:func:`dlmkit.protocols.check_requirements`), then the capabilities
        it requires of the model's network and process
        (:func:`dlmkit.protocols.check_capabilities`; a model without a
        ``network`` attribute declares no network capability), and last
        that the model's current objective does not require an attention
        structure this sampler does not build
        (:func:`dlmkit.protocols.check_required_structure`).

        Raises:
            TypeError: If ``model`` is not bound to a method: it lacks a
                member of :class:`SamplingModel`.
            IncompatibleComponentsError: If the model's components do not
                provide what this sampler requires.
        """
        check_sampling_model(model)
        check_requirements(
            self,
            process=model.process,
            representation=model.representation,
            parameterization=model.parameterization,
        )
        check_capabilities(
            self, network=getattr(model, "network", None), process=model.process
        )
        check_required_structure(self, model)

    def check_canvas(self, model: SamplingModel, canvas: Canvas) -> None:
        """Check that this sampler can fill ``canvas`` for ``model``, without
        drawing a random number or calling the model.

        :meth:`sample` calls it before sampling, and the evaluation runner
        (:func:`dlmkit.evaluation.evaluate`) calls it for every batch before
        the first sample, so that a canvas this sampler cannot fill fails
        before anything is generated. The base checks the length bound of the
        model's network (``max_position_embeddings``) and the prompt and its
        padding (the sampler must declare ``supports_prompt``; fixed tokens
        are vocabulary ids other than the mask token's; padding holds the
        mask token only for a sampler that declares ``fixed_by_position``;
        padding at all only for one that declares ``supports_padding``).
        A sampler with a rule of its own about the canvas (the same number of
        free positions in every row, blocks that divide the free positions)
        overrides it and calls ``super().check_canvas(model, canvas)`` first.

        Raises:
            ValueError: For a canvas the sampler cannot fill.
            IncompatibleComponentsError: If the canvas has a prompt and the
                sampler or the model's process cannot keep it.
        """
        check_length(model, canvas)
        check_prompt(self, model, canvas)
        check_padding(self, canvas)

    def sample(
        self,
        model: nn.Module,
        *,
        method: "DiffusionMethod | None" = None,
        batch_size: int | None = None,
        seq_len: int | None = None,
        prompt_ids: Tensor | None = None,
        prompt_mask: Tensor | None = None,
        attention_mask: Tensor | None = None,
        generator: torch.Generator | None = None,
        device: torch.device | str | None = None,
    ) -> SamplerOutput:
        """Generate sequences.

        Args:
            model: The model to sample from, as ``method.bind`` takes it (a
                training wrapper included); its modules' training modes are
                restored afterwards.
            method: The method to sample it with, used as given. When it is
                left out, the one that the model's class declares
                (``default_method()``); a class that declares none is
                refused. Whether the weights were trained with that method
                cannot be checked.
            batch_size: Number of sequences (without a prompt, required).
            seq_len: Length of each sequence (required, except with a
                ``prompt_mask``).
            prompt_ids: Tokens the sampler keeps fixed: a prefix ``[B, P]``,
                or with ``prompt_mask`` the full ``[B, L]`` canvas. Only the
                samplers of absorbing diffusion take a prompt.
            prompt_mask: ``[B, L]`` bool, True where ``prompt_ids`` fixes the
                token. For confidence unmasking every row must leave the same
                number of positions to generate.
            attention_mask: With a prompt, False (or 0) at padding, in the
                shape of ``prompt_ids`` (the tokenizer's ``attention_mask``
                of a padded batch of prompts). Padding is fixed, not
                generated, not counted among the positions to generate, and
                not attended to (the samplers pass the mask to the model).
                Prompts of different lengths are left-padded to one length,
                so that every row generates the same number of positions.
            generator: The generator every random number is drawn from, on
                the sampling device; ``None`` draws from torch's default
                generator of that device. A fixed seed gives the same output
                on the same device.
            device: The sampling device; by default the model's.

        Returns:
            The tokens, the number of model calls and, for a continuous
            method, the final continuous state.

        Raises:
            TypeError: If the model is already bound to a method or made by
                hand (:meth:`sample_bound` takes these), or ``method`` is left
                out and the model's class declares no default.
            TypeError, ValueError: For invalid arguments (see the arguments
                above), a canvas longer than the model's network
                declares (``max_position_embeddings``), a generator on another
                device, or a prompt token that is the mask token or outside the
                vocabulary; all before any random draw or model call.
            IncompatibleComponentsError: If the model and the method do not
                fit, the model's components do not provide what this sampler
                requires, or a prompt is given to a sampler or a process that
                cannot keep it.
        """
        from dlmkit.methods._entry import bind_for

        return self.sample_bound(
            bind_for(model, method, entry="sample"),
            batch_size=batch_size,
            seq_len=seq_len,
            prompt_ids=prompt_ids,
            prompt_mask=prompt_mask,
            attention_mask=attention_mask,
            generator=generator,
            device=device,
        )

    def sample_bound(
        self,
        bound: SamplingModel,
        *,
        batch_size: int | None = None,
        seq_len: int | None = None,
        prompt_ids: Tensor | None = None,
        prompt_mask: Tensor | None = None,
        attention_mask: Tensor | None = None,
        generator: torch.Generator | None = None,
        device: torch.device | str | None = None,
    ) -> SamplerOutput:
        """:meth:`sample` for extensions: it takes a model bound to its method
        (``method.bind(model)``) or a :class:`SamplingModel` made by hand, and
        chooses no method. The other arguments, the result and the exceptions
        are those of :meth:`sample`, which calls this once with the model it has
        bound; so does the evaluation runner for each batch, and a sampler that
        replaces the whole call overrides this method. A model that is not
        bound is refused (``TypeError``), with the call that takes it.
        """
        check_sampling_model(bound)
        device = sampling_device(bound, device)
        canvas = make_canvas(
            batch_size=batch_size,
            seq_len=seq_len,
            prompt_ids=prompt_ids,
            prompt_mask=prompt_mask,
            device=device,
            attention_mask=attention_mask,
        )
        check_generator(generator, device)
        self.check(bound)
        self.check_canvas(bound, canvas)
        with sampling_mode(bound):
            return self.generate(bound, canvas, generator=generator)

    @abstractmethod
    def generate(
        self,
        model: SamplingModel,
        canvas: Canvas,
        *,
        generator: torch.Generator | None = None,
    ) -> SamplerOutput:
        """Generate as :meth:`sample` does, once the arguments and the model
        have been checked; call ``sample`` rather than this method."""

    def scheduler(
        self, model: nn.Module, *, method: "DiffusionMethod | None" = None
    ) -> "StepScheduler":
        """The step form of this sampler for ``model``: an object of the
        one-step protocol (:class:`~dlmkit.samplers.StepScheduler`) that
        :class:`~dlmkit.samplers.StepSampler` drives to the same result as
        :meth:`sample`.

        ``model`` and ``method`` are those of :meth:`sample`, and are checked
        first as it checks them. A built-in step form remembers both, the
        model without keeping it alive: ``StepSampler(...).sample(model)`` uses
        the method given here when it is given none, and another model or
        method is refused.

        A sampler of one's own implements :meth:`scheduler_bound`, not this
        method. The bound object that one receives from here is built for the
        call and is not kept, so a step form of one's own keeps what it needs
        of it itself. It is returned as it is. It may keep the method as its
        attribute ``diffusion_method`` (``bound.method``); without that,
        ``StepSampler.sample`` needs ``method=``.

        Raises:
            TypeError: As :meth:`sample`, for the model and the method.
            IncompatibleComponentsError: As :meth:`sample`.
            NotImplementedError, ValueError: As :meth:`scheduler_bound`.
        """
        from dlmkit.methods._entry import bind_for
        from dlmkit.samplers.steps import BoundScheduler

        bound = bind_for(model, method, entry="scheduler")
        form = self.scheduler_bound(bound)
        if isinstance(form, BoundScheduler):
            form.hold(bound)
        return form

    def scheduler_bound(self, bound: SamplingModel) -> "StepScheduler":
        """:meth:`scheduler` for extensions: the step form for a model bound to
        its method, or for a :class:`SamplingModel` made by hand. The caller
        keeps ``bound`` and samples with ``StepSampler(...).sample_bound(bound)``.
        A sampler with a step form overrides this method, and checks the model
        first (:meth:`check`), which refuses a model that is not bound. A
        sampler without one, or an option that refuses it before that check,
        gives the error below for any model.

        Raises:
            TypeError: If the sampler has a step form and ``bound`` is not
                bound to a method (:meth:`check`).
            NotImplementedError: If the sampler has no step form (every
                built-in sampler but ``NemotronDiffusionSampler``,
                ``DiffusionGemmaSampler``, ``FLUNGBlockSampler`` and
                ``NemotronSigmaSampler``, which raise ``ValueError`` with their
                reason, has one; some options refuse it with ``ValueError``
                too).
        """
        raise NotImplementedError(f"{type(self).__name__} has no step form")


def predicted(prediction: Prediction, field: str) -> Tensor:
    """The field ``field`` of a prediction; the sampler's
    ``requires_prediction`` has made sure the parameterization fills it."""
    value = getattr(prediction, field)
    assert value is not None  # checked by requires_prediction and predict
    return value


def representation_dim(model: SamplingModel) -> int:
    """The width of the model's continuous state (its representation's
    ``embedding_dim``); the sampler's ``requires_representation`` has made
    sure the model has one."""
    representation = model.representation
    assert representation is not None  # checked by requires_representation
    return int(cast(HasTokenDecoding, representation).embedding_dim)
