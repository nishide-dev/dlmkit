"""The sampler for the generation routine of DiffusionGemma's publisher
(transformers' ``generate`` of ``DiffusionGemmaForBlockDiffusion``):
canvases of uniform noise denoised one after another after the clean
prefix, with entropy-bounded acceptance and an adaptive stop."""

import math
import operator
from collections.abc import Sequence
from typing import SupportsIndex, cast

import torch
from torch import Tensor
from transformers import DynamicCache

from dlmkit._validation import positive_int
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional._entropy_bound import (
    entropy_bound_accept,
    linear_temperature,
    stable_and_confident,
    token_entropy,
)
from dlmkit.functional._stopping import eos_end, eos_ids
from dlmkit.processes.uniform import UniformDiffusion
from dlmkit.protocols import declared_guarantees
from dlmkit.registry import register
from dlmkit.samplers.base import (
    Canvas,
    Sampler,
    SamplerOutput,
    SamplingModel,
    _check_end_of_sequence,
    _pad_after,
    check_length,
    check_padding,
    predicted,
)
from dlmkit.samplers.block_diffusion import _PredictsWithCache
from dlmkit.samplers.steps import StepScheduler
from dlmkit.types import DiffusionState

_REQUIRED_NETWORK = (
    "attention_structure",
    "position_ids",
    "positionwise_time",
    "self_condition",
)


def _positive_finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not (math.isfinite(number) and number > 0):
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return number


def _temperatures(t_min: object, t_max: object) -> tuple[float, float]:
    """``(t_min, t_max)`` as floats with ``0 <= t_min < t_max``, both finite."""
    values = []
    for name, value in (("t_min", t_min), ("t_max", t_max)):
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise TypeError(f"{name} must be a real number, got {value!r}")
        number = float(value)
        if not (math.isfinite(number) and number >= 0):
            raise ValueError(f"{name} must be finite and at least 0, got {value!r}")
        values.append(number)
    low, high = values
    if not low < high:
        raise ValueError(f"t_max must be above t_min, got t_min={low}, t_max={high}")
    return low, high


def _nonnegative_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, SupportsIndex):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    number = operator.index(value)
    if number < 0:
        raise ValueError(f"{name} must be at least 0, got {number}")
    return number


def _pad_option(pad_token_id: object) -> int | None:
    if pad_token_id is None:
        return None
    return _nonnegative_int("pad_token_id", pad_token_id)


def _prompt_length(canvas: Canvas) -> int:
    """The length ``P`` of the prompt, a prefix of the same length in every
    row.

    Raises:
        ValueError: Without a prompt, for an empty one, or for one that is
            not a prefix of one length.
    """
    name = DiffusionGemmaSampler.__name__
    if canvas.prompt_mask is None:
        raise ValueError(
            f"{name} needs a prompt (prompt_ids): the network reads the clean "
            "prefix before every canvas, and it needs at least one position"
        )
    fixed = canvas.prompt_mask
    lengths = fixed.sum(-1)
    if bool((lengths != lengths[0]).any()):
        raise ValueError(
            f"{name} needs a prompt of the same length in every row (it takes no "
            f"padding), but the rows fix {lengths.tolist()} positions"
        )
    length = int(lengths[0])
    if length == 0:
        raise ValueError(
            f"{name} needs a prompt of at least one token, but the prompt is "
            "empty: the network reads the clean prefix before every canvas"
        )
    positions = torch.arange(canvas.seq_len, device=fixed.device)[None, :]
    if not torch.equal(fixed, (positions < length).expand_as(fixed)):
        raise ValueError(
            f"{name} needs the prompt to be a prefix: the fixed positions of each "
            "row must be its first ones"
        )
    return length


def _structure(clean: int, length: int, device: torch.device) -> Tensor:
    """``[1, 1, L, L]``: the clean prefix ``0 .. clean - 1`` causal per token,
    and every canvas row attending to every position."""
    structure = torch.ones(length, length, dtype=torch.bool, device=device).tril()
    structure[clean:] = True
    return structure[None, None]


def _estimate_dtype(model: SamplingModel) -> torch.dtype:
    """The dtype of the model's input embedding, in which the estimates are
    fed back.

    Raises:
        IncompatibleComponentsError: If the model has no input embedding with
            a floating-point weight.
    """
    embeddings = getattr(model, "get_input_embeddings", None)
    weight = getattr(embeddings(), "weight", None) if callable(embeddings) else None
    if not isinstance(weight, Tensor) or not weight.is_floating_point():
        raise IncompatibleComponentsError(
            f"{DiffusionGemmaSampler.__name__} feeds the estimates back in the dtype "
            "of the model's input embedding, but the model has no "
            "get_input_embeddings() with a floating-point weight"
        )
    return weight.dtype


def _network_vocab(model: SamplingModel) -> int | None:
    """The vocabulary size the model's network declares, as the base prompt
    check reads it, or ``None``."""
    size = getattr(getattr(model, "network", None), "vocab_size", None)
    if isinstance(size, SupportsIndex) and not isinstance(size, bool):
        return operator.index(size)
    return None


@register("diffusion_gemma")
class DiffusionGemmaSampler(Sampler):
    """DiffusionGemma's generation routine, as transformers' ``generate`` of
    ``DiffusionGemmaForBlockDiffusion`` runs it (its default path: no padding,
    the dynamic cache), on top of ``model.predict``.

    The canvas is a prompt of ``P`` positions, the same in every row (a
    prefix; no padding), followed by canvases of ``canvas_length``
    positions; ``L - P`` must be a whole number of canvases. They are
    generated one after another. For the canvas ``lo .. hi - 1`` (``hi = lo
    + canvas_length``):

    - The canvas starts as tokens drawn uniformly from the process's
      vocabulary (``torch.randint``), with no estimate.
    - For ``n = num_steps`` down to 1, each step calls ``model.predict`` on
      the state of the network's one accepted form: the tokens ``0 .. lo -
      1`` (the clean prefix, the time 0, causal per token) and the canvas
      (the time ``n / num_steps``, attending to every position), with the
      positions ``0 .. hi - 1`` and ``self_condition`` (below).
    - The processed logits are the canvas's logits divided by the
      temperature ``t_min + (t_max - t_min) * n / num_steps`` (from
      ``t_max`` at the first step down to ``t_min + (t_max - t_min) /
      num_steps``).
    - A token is drawn at each position from their softmax in float32
      (``torch.multinomial``), and their argmax is the argmax canvas.
    - :func:`~dlmkit.functional.entropy_bound_accept` with
      ``entropy_bound`` accepts positions by the entropies of the processed
      logits; the drawn token is kept there, and every other position gets
      a new uniformly drawn token (drawn for the whole canvas at every
      step, ``torch.randint``).
    - In a row that has stopped, the canvas, the argmax canvas and the
      processed logits keep their values of its last step. A row stops when
      its argmax canvas has equalled that of each of the previous
      ``stability_threshold`` steps of this canvas and the mean entropy of
      its processed logits is below ``confidence_threshold`` (strictly).
    - The processed logits, cast to the dtype of the model's input
      embedding, are the next step's estimate.
    - The steps end after step 1 or once every row has stopped. The argmax
      canvas is the canvas's output and joins the clean prefix of the next
      one.

    Self-conditioning. ``self_condition`` holds ``[B, hi, V]`` logits: all
    ``-inf`` (no estimate) at the clean positions, and at the canvas the
    previous step's estimate, or all ``-inf`` at a canvas's first step (the
    network reads a row of ``-inf`` as no estimate, which the publisher's
    routine passes as ``None``). The tensor is given from the first call on.

    With ``use_cache=True`` (the default; the routine always keeps a
    cache), a transformers ``DynamicCache``, created for the run and dropped
    at its end (the network's ``new_cache()`` when it has one, as the
    DiffusionGemma network does: transformers' cache built from the
    configuration, as the routine builds it; ``DynamicCache()`` otherwise),
    is passed to ``model.predict(state, cache=...,
    commit_until=...)``: a canvas's first step commits its clean prefix
    (``commit_until = lo``), so the call writes the positions not yet
    written (the prompt, then the previous canvas) before it reads the
    canvas, as the routine's encoder call does before its first decoder
    call; the other steps read the cache and commit nothing. The model's
    network must then declare ``"prefix_cache"`` and its parameterization
    guarantee ``"positionwise"``. Without the cache every call computes the
    whole state; the predictions agree with the cached ones within rounding,
    and the tokens are not promised to be equal (a small numerical
    difference can change a draw).

    Every draw comes from ``generator``, in the routine's order and shapes:
    for each canvas the initial tokens ``[B, canvas_length]``, then for each
    step the multinomial draw of ``[B * canvas_length]`` rows and the new
    tokens ``[B, canvas_length]``. On the same device and with the same
    logits, a generator of the seed the routine's global generator had
    gives the routine's draws, so its tokens.

    With ``eos_token_id`` (one id or a sequence; ``pad_token_id`` is then
    required), after each canvas, rows end at the end-of-sequence rule
    (:func:`dlmkit.functional.eos_end`) over the generated canvases: a row
    whose canvas holds an EOS ends at its first one. The positions after a
    row's end hold ``pad_token_id``, in the clean prefix that later
    canvases read too (as the routine writes them), and once every row has
    ended no further canvas is generated. The output's ``lengths`` gives
    each row's end (``L`` for a row that did not end). An ended row is still
    computed and drawn for, as in the routine, so the other rows' draws do
    not depend on it.

    ``nfe`` counts the calls of ``model.predict``: one per step of each
    canvas (the clean prefix's write is folded into the canvas's first
    call), the routine's number of decoder calls.

    The defaults are those of the publisher's ``generation_config.json`` of
    ``google/diffusiongemma-26B-A4B-it`` (48 steps, ``t_max`` 0.8, ``t_min``
    0.4, the bound 0.1, stability 1, confidence 0.005, EOS ``[1, 106, 50]``,
    padding 0) and its configuration's canvas of 256 positions. Ties of the
    entropies are ordered as the routine orders them (a sort without a
    stable order), not by position as the paper's Algorithm 1; the stop
    compares the confidence strictly, where the paper has ``<=``.

    What it needs of the model, checked when sampling starts: a process of
    uniform diffusion (``UniformDiffusion``; its vocabulary is the noise's),
    a parameterization that fills ``logits`` (the network's output; the
    sampler assumes it is unchanged, as ``SoftmaxParameterization`` keeps
    it), a network that declares a structure, positions, a time per position
    and self-conditioning, a network vocabulary (when the network declares
    one) equal to the process's, and an input embedding with a
    floating-point weight. It assumes, without being able to check it, that
    the network reads the state as the DiffusionGemma port does (the time 0
    marking the clean prefix); another network that declares the same
    capabilities runs without an error and gives tokens without meaning.

    The prompt is kept as the clean prefix (the time 0), not through the
    mask token as in the absorbing-diffusion samplers: this sampler takes a
    prompt under uniform diffusion and checks its tokens itself (against
    the process's vocabulary and the network's), instead of the base prompt
    check.

    The routine's streamer, logits processors and stopping criteria of the
    caller, its static, offloaded and quantized caches, a starting canvas,
    images and padded prompts are not included.

    The sampler has no step form (:meth:`scheduler` raises): its number of
    calls depends on the data.

    Args:
        num_steps: The most steps per canvas (``max_denoising_steps``).
        t_min: The temperature the schedule tends to (finite, at least 0).
        t_max: The temperature of the first step (finite, above ``t_min``).
        entropy_bound: The bound of the acceptance (finite, positive).
        stability_threshold: The number of previous steps whose argmax
            canvas must equal the current one (0: always stable).
        confidence_threshold: The mean entropy below which a stable row
            stops (finite, positive).
        canvas_length: Positions per canvas.
        eos_token_id: The end-of-sequence rule's id, or ids; ``None`` for no
            rule. Kept as an ``int``, or a list for a sequence.
        pad_token_id: The id written after each row's end; required with
            ``eos_token_id`` (it may be an EOS id).
        use_cache: Cache the clean prefix's keys and values (see above).

    Raises:
        TypeError: For an argument of the wrong type.
        ValueError: For an argument out of range, or ``eos_token_id``
            without ``pad_token_id``.
    """

    requires_prediction = ("logits",)
    requires_network = _REQUIRED_NETWORK
    requires_process = ("positionwise_time",)
    supports_prompt = True
    supports_padding = False

    def __init__(
        self,
        num_steps: int = 48,
        *,
        t_min: float = 0.4,
        t_max: float = 0.8,
        entropy_bound: float = 0.1,
        stability_threshold: int = 1,
        confidence_threshold: float = 0.005,
        canvas_length: int = 256,
        eos_token_id: int | Sequence[int] | None = (1, 106, 50),
        pad_token_id: int | None = 0,
        use_cache: bool = True,
    ) -> None:
        self.num_steps = positive_int("num_steps", num_steps)
        self.t_min, self.t_max = _temperatures(t_min, t_max)
        self.entropy_bound = _positive_finite("entropy_bound", entropy_bound)
        self.stability_threshold = _nonnegative_int(
            "stability_threshold", stability_threshold
        )
        self.confidence_threshold = _positive_finite(
            "confidence_threshold", confidence_threshold
        )
        self.canvas_length = positive_int("canvas_length", canvas_length)
        self.eos_token_id: int | list[int] | None = None
        if eos_token_id is not None:
            ids = eos_ids(eos_token_id)
            self.eos_token_id = (
                list(ids) if isinstance(eos_token_id, Sequence) else ids[0]
            )
        self.pad_token_id = _pad_option(pad_token_id)
        if self.eos_token_id is not None and self.pad_token_id is None:
            raise ValueError(
                "eos_token_id needs pad_token_id: the output is padded after "
                "each row's end"
            )
        if not isinstance(use_cache, bool):
            raise TypeError(f"use_cache must be a bool, got {use_cache!r}")
        self.use_cache = use_cache
        if use_cache:
            self.requires_network = (*_REQUIRED_NETWORK, "prefix_cache")
        self.variable_length = self.eos_token_id is not None

    def check(self, model: SamplingModel) -> None:
        """The declarations (:meth:`Sampler.check`; with ``use_cache``, the
        network must also declare ``"prefix_cache"``), then a process of
        uniform diffusion, then, with ``use_cache``, a parameterization that
        guarantees ``"positionwise"``, then a network vocabulary (when the
        network declares ``vocab_size``) equal to the process's, then an
        input embedding with a
        floating-point weight, then, with ``eos_token_id``, the
        end-of-sequence settings.

        Raises:
            IncompatibleComponentsError: If the model's components do not
                provide what this sampler requires.
        """
        super().check(model)
        name = type(self).__name__
        if not isinstance(model.process, UniformDiffusion):
            raise IncompatibleComponentsError(
                f"{name} denoises canvases of uniform noise, so it requires "
                "UniformDiffusion, but the model has "
                f"{type(model.process).__name__}"
            )
        if self.use_cache and "positionwise" not in declared_guarantees(
            model.parameterization
        ):
            raise IncompatibleComponentsError(
                f"{name}(use_cache=True) passes the parameterization only the "
                "positions after the cache, so it requires a parameterization "
                "that guarantees positionwise, but "
                f"{type(model.parameterization).__name__} does not"
            )
        network_vocab = _network_vocab(model)
        if network_vocab is not None and network_vocab != model.process.vocab_size:
            raise IncompatibleComponentsError(
                f"{name} draws tokens of the process's vocabulary "
                f"({model.process.vocab_size}) and feeds back logits over it, so "
                "it requires the network's vocabulary to be the same, but the "
                f"network declares {network_vocab}"
            )
        _estimate_dtype(model)
        if self.eos_token_id is not None:
            _check_end_of_sequence(self, model)

    def check_canvas(self, model: SamplingModel, canvas: Canvas) -> None:
        """The length bound and the refusal of padding of the base checks
        (:func:`~dlmkit.samplers.base.check_length`,
        :func:`~dlmkit.samplers.base.check_padding`), then a prompt that is a
        prefix of one length in every row with tokens of the process's
        vocabulary and of the network's (when it declares ``vocab_size``, as
        the base prompt check reads it), then positions after it that are a
        whole number of canvases.

        Raises:
            ValueError: Without a prompt, for one that is not a prefix of one
                length or holds a token outside the vocabulary, for positions
                that are not a whole number of canvases, or for a canvas
                longer than the network takes.
            IncompatibleComponentsError: For padding (an ``attention_mask``
                with a False entry).
        """
        check_length(model, canvas)
        check_padding(self, canvas)
        prompt = _prompt_length(canvas)
        ids = cast(Tensor, canvas.prompt_ids)[:, :prompt]
        if bool((ids < 0).any()):
            raise ValueError("the prompt holds a negative token id")
        vocab = getattr(model.process, "vocab_size", None)
        if isinstance(vocab, int) and bool((ids >= vocab).any()):
            raise ValueError(
                f"the prompt holds a token outside the vocabulary [0, {vocab})"
            )
        network_vocab = _network_vocab(model)
        if network_vocab is not None and bool((ids >= network_vocab).any()):
            raise ValueError(
                "the prompt holds a token outside the network's vocabulary "
                f"[0, {network_vocab})"
            )
        generated = canvas.seq_len - prompt
        if generated % self.canvas_length != 0:
            raise ValueError(
                f"the {generated} positions to generate after the prompt are not a "
                f"whole number of canvases of canvas_length {self.canvas_length}"
            )

    def generate(
        self,
        model: SamplingModel,
        canvas: Canvas,
        *,
        generator: torch.Generator | None = None,
    ) -> SamplerOutput:
        prompt = _prompt_length(canvas)
        x = cast(Tensor, canvas.prompt_ids).clone()
        free = ~cast(Tensor, canvas.prompt_mask)
        positions = torch.arange(canvas.seq_len, device=x.device)[None, :]
        lengths = torch.full(
            (canvas.batch_size,), canvas.seq_len, dtype=torch.long, device=x.device
        )
        cache = _new_cache(model) if self.use_cache else None
        # The number of positions the cache holds (0 without one).
        kept = 0
        nfe = 0
        for lo in range(prompt, canvas.seq_len, self.canvas_length):
            hi = lo + self.canvas_length
            tokens, calls, kept = self._canvas(model, x[:, :lo], cache, kept, generator)
            nfe += calls
            x[:, lo:hi] = tokens
            if self.eos_token_id is None:
                continue
            written = free & (positions < hi)
            ended, lengths = eos_end(x, written, free, self.eos_token_id)
            # The positions after each row's end, as later canvases read them.
            x = _pad_after(x, lengths, cast(int, self.pad_token_id))
            if bool(ended.all()):
                break
        if self.eos_token_id is None:
            return SamplerOutput(tokens=x, nfe=nfe)
        return SamplerOutput(
            tokens=_pad_after(x, lengths, cast(int, self.pad_token_id)),
            nfe=nfe,
            lengths=lengths,
        )

    @staticmethod
    def _logits(
        model: SamplingModel,
        state: DiffusionState,
        cache: DynamicCache | None,
        commit_until: int | None,
    ) -> Tensor:
        """The logits of ``model.predict(state)``; with a cache, of the call
        that reads it and keeps the positions before ``commit_until`` (none
        more for ``None``)."""
        if cache is None:
            return predicted(model.predict(state), "logits")
        predicts = cast(_PredictsWithCache, model)
        if commit_until is None:
            prediction = predicts.predict(state, cache=cache)
        else:
            prediction = predicts.predict(state, cache=cache, commit_until=commit_until)
        return predicted(prediction, "logits")

    def _canvas(
        self,
        model: SamplingModel,
        prefix: Tensor,
        cache: DynamicCache | None,
        kept: int,
        generator: torch.Generator | None,
    ) -> tuple[Tensor, int, int]:
        """The denoising of one canvas after the clean ``prefix`` ``[B, lo]``:
        its argmax canvas, the number of calls and the number of positions
        the cache holds afterwards."""
        vocab = cast(UniformDiffusion, model.process).vocab_size
        batch, lo = prefix.shape
        size = self.canvas_length
        hi = lo + size
        device = prefix.device
        dtype = _estimate_dtype(model)
        current = torch.randint(
            0, vocab, (batch, size), generator=generator, device=device
        )
        argmax = current
        stopped = torch.zeros(batch, dtype=torch.bool, device=device)
        history: Tensor | None = None
        estimate: Tensor | None = None
        condition = torch.full(
            (batch, hi, vocab), float("-inf"), dtype=dtype, device=device
        )
        structure = _structure(lo, hi, device)
        position_ids = torch.arange(hi, device=device)[None]
        calls = 0
        for step in range(self.num_steps, 0, -1):
            time = torch.zeros(batch, hi, device=device)
            time[:, lo:] = step / self.num_steps
            state = DiffusionState(
                x=torch.cat([prefix, current], dim=1),
                t=time,
                attention_structure=structure,
                position_ids=position_ids,
                self_condition=condition,
            )
            start = kept
            commit = lo if cache is not None and kept < lo else None
            logits = self._logits(model, state, cache, commit)[:, lo - start :]
            if commit is not None:
                kept = lo
            calls += 1

            processed = logits / linear_temperature(
                step, self.num_steps, self.t_min, self.t_max, device
            )
            probabilities = torch.softmax(processed, dim=-1, dtype=torch.float32)
            drawn = torch.multinomial(
                probabilities.view(-1, vocab), 1, generator=generator
            ).view(batch, size)
            new_argmax = processed.argmax(dim=-1)
            accepted = entropy_bound_accept(
                token_entropy(processed), self.entropy_bound
            )
            # Every position that is not accepted is renoised: drawn for the
            # whole canvas at every step, as the routine draws.
            noise = torch.randint(
                0, vocab, (batch, size), generator=generator, device=device
            )
            new_current = torch.where(accepted, drawn, noise)
            if estimate is not None and bool(stopped.any()):
                new_argmax = torch.where(stopped[:, None], argmax, new_argmax)
                new_current = torch.where(stopped[:, None], current, new_current)
                processed = torch.where(stopped[:, None, None], estimate, processed)
            stop, history = stable_and_confident(
                new_argmax,
                token_entropy(processed),
                history,
                self.stability_threshold,
                self.confidence_threshold,
            )
            stopped = stopped | stop
            estimate = processed.to(dtype)
            condition[:, lo:] = estimate
            current, argmax = new_current, new_argmax
            if bool(stopped.all()):
                break
        return argmax, calls, kept

    def scheduler_bound(self, bound: SamplingModel) -> StepScheduler:
        """There is no step form.

        Raises:
            ValueError: Always: the number of calls depends on the data (the
                steps of a canvas end once every row has stopped, and the
                canvases once every row has ended); use :meth:`sample`.
        """
        raise ValueError(
            "DiffusionGemmaSampler has no step form: its number of calls depends "
            "on the data (a canvas ends once every row has stopped); use "
            "sampler.sample(...)"
        )


def _new_cache(model: SamplingModel) -> DynamicCache:
    """The empty cache of a run: the network's own (``new_cache()``) when it
    builds one, else a plain ``DynamicCache()``."""
    build = getattr(getattr(model, "network", None), "new_cache", None)
    return build() if callable(build) else DynamicCache()
