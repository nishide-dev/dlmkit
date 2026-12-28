"""The sampler for the generation routine of the published FLUNG 8B weights
(Abdessaied et al., 2026, "Towards Training Your Language Flow Model from
Scratch"; ``black-forest-labs/flung-8b``): one row, generated block by block
after a cached clean prefix, each block denoised from Gaussian noise with
backtracking, flow-map jumps to the next grid time and an early stop.

The publisher's code is under a non-commercial licence and is not used: the
sampler is written from a description of the routine, the order and
precision of its arithmetic included. On the CPU, in the runs recorded from
the publisher's code (``tests/models/ports/test_flung_generation.py``), its
tokens, calls and estimates equal the routine's bit for bit.
"""

import contextlib
import itertools
import math
import operator
from collections.abc import Callable
from typing import Protocol, SupportsFloat, SupportsIndex, cast

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import DynamicCache

from dlmkit._validation import positive_int
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.processes.gaussian import GaussianDiffusion
from dlmkit.protocols import HasGaussianSchedule, declared_guarantees
from dlmkit.registry import register
from dlmkit.samplers.base import (
    Canvas,
    Sampler,
    SamplerOutput,
    SamplingModel,
    _pad_after,
    check_length,
    check_padding,
    predicted,
)
from dlmkit.samplers.block_diffusion import _PredictsWithCache
from dlmkit.samplers.flung import _check_schedule
from dlmkit.samplers.steps import StepScheduler
from dlmkit.schedules.gaussian import LinearGaussianSchedule
from dlmkit.types import DiffusionState

BLOCK = 128
"""Positions per block, on a grid shifted so that the reply starts on it."""
GAMMA = 5.0
"""The backtrack rate."""
GRID_END = 0.01
"""The last time of the linear grid, which starts at 1."""
CONTEXT = 16384
"""The positions of the prompt and the reply together, at most."""
_DEVICES = ("cpu", "cuda")

_REQUIRED_NETWORK = (
    "attention_structure",
    "position_ids",
    "positionwise_time",
    "prefix_cache",
    "self_condition",
    "target_time",
)


class _UnitRows(Protocol):
    """What the sampler reads of the model's representation (an
    ``EmbeddingRepresentation`` with ``normalize``): its table, its sizes,
    its clean states (``encode``), its learned rows before any rescaling
    (``_rows``) and the norm they are rescaled to (``_row_scale``)."""

    embedding: nn.Embedding
    embedding_dim: int
    vocab_size: int
    normalize: bool

    def encode(self, input_ids: Tensor) -> Tensor: ...

    def _rows(self, device: torch.device) -> Tensor: ...

    def _row_scale(self) -> float: ...


def _unit_rows(representation: object) -> bool:
    """Whether ``representation`` has what :class:`_UnitRows` describes,
    with ``normalize`` on."""
    return (
        isinstance(getattr(representation, "embedding", None), nn.Embedding)
        and all(
            callable(getattr(representation, name, None))
            for name in ("encode", "_rows", "_row_scale")
        )
        and getattr(representation, "normalize", None) is True
    )


# -- the arithmetic -------------------------------------------------------------


def _budget(prompt_length: int, max_new_tokens: int) -> int:
    """The number of positions to generate: ``max_new_tokens``, within what
    the context leaves after the prompt (0 or less when it leaves none)."""
    return min(max_new_tokens, CONTEXT - prompt_length)


def _shift(prompt_length: int) -> int:
    """The offset of the block grid: the positions of the prompt start at it,
    so that the reply starts on a multiple of ``BLOCK``."""
    return (-prompt_length) % BLOCK


def _prompt_chunks(prompt_length: int) -> list[tuple[int, int]]:
    """The prompt's chunks ``(start, end)`` in prompt indices, cut where the
    shifted position reaches a multiple of ``BLOCK``."""
    first = BLOCK - _shift(prompt_length)
    edges = sorted({0, prompt_length, *range(first, prompt_length, BLOCK)})
    return list(itertools.pairwise(edges))


def _structure(
    length: int, shift: int, device: torch.device, *, block: int = BLOCK
) -> Tensor:
    """``[1, 1, L, L]``: each position attends to the positions of its block
    and of the earlier blocks, the blocks taken on the grid shifted by
    ``shift``."""
    blocks = torch.div(
        torch.arange(length, device=device) + shift, block, rounding_mode="floor"
    )
    return (blocks[None, :] <= blocks[:, None])[None, None]


def _grid(steps: int, device: torch.device) -> Tensor:
    """The ``steps + 1`` grid times, linear from 1 to ``GRID_END``, made on
    ``device`` in torch's default dtype."""
    return torch.linspace(1.0, GRID_END, steps + 1, device=device)


def _backtrack(t: float, t_next: float) -> tuple[float, float, float]:
    """The backtrack of a step from ``t`` towards ``t_next`` (FLUNG eq. 21),
    in double precision: the share ``a = clip(1 - GAMMA (t - t_next), 0,
    1)`` of the state kept (the gap taken as 0 when negative), the time ``s
    = 1 - a (1 - t)`` it moves back to, and the scale ``sqrt(s^2 - (a t)^2)``
    of the fresh noise (0 when the difference is negative), so that ``a x_t
    + scale z`` is on the straight path at ``s``."""
    share = min(1.0, max(0.0, 1.0 - GAMMA * max(0.0, t - t_next)))
    time = 1.0 - share * (1.0 - t)
    scale = math.sqrt(max(0.0, time * time - (share * t) ** 2))
    return share, time, scale


def _nucleus(logits: Tensor, top_p: float) -> Tensor:
    """``logits`` with ``-inf`` at the tokens outside the nucleus: in the
    order of ``torch.sort`` (descending), a token is outside when the softmax
    mass of the tokens before it (a cumulative sum, in the logits' dtype)
    exceeds ``top_p``; the first token is always inside. ``top_p >= 1``
    returns ``logits`` itself."""
    if top_p >= 1.0:
        return logits
    ordered, order = logits.sort(dim=-1, descending=True)
    mass = ordered.softmax(dim=-1).cumsum(dim=-1)
    outside = torch.zeros_like(mass, dtype=torch.bool)
    outside[..., 1:] = mass[..., :-1] > top_p
    dropped = torch.zeros_like(outside).scatter(-1, order, outside)
    return logits.masked_fill(dropped, float("-inf"))


def _normalized_table(
    representation: _UnitRows, dtype: torch.dtype, device: torch.device
) -> Tensor:
    """The unit rows of the representation's embedding, ``[V, D]``: the
    learned rows normalised in the weights' dtype, then cast to ``dtype``."""
    return F.normalize(representation._rows(device), dim=-1).to(dtype)


class _Table:
    """The unit rows of a run, made at the first estimate for the dtype of
    its probabilities and kept for the run (made again for another dtype)."""

    def __init__(self, representation: _UnitRows, device: torch.device) -> None:
        self.representation = representation
        self.device = device
        self.made: dict[torch.dtype, Tensor] = {}

    def __call__(self, dtype: torch.dtype) -> Tensor:
        if dtype not in self.made:
            self.made[dtype] = _normalized_table(
                self.representation, dtype, self.device
            )
        return self.made[dtype]


def _expected_state(
    logits: Tensor, table: Callable[[torch.dtype], Tensor], scale: float
) -> Tensor:
    """The estimate of the clean state (FLUNG eq. 7 with unit rows): the
    probabilities ``softmax(logits)``, their product with the unit rows of
    their dtype, then times ``scale`` (the rows' norm)."""
    probabilities = F.softmax(logits, dim=-1)
    return (probabilities @ table(probabilities.dtype)) * scale


def _arrival(estimate: Tensor, t_next: Tensor, noise: Tensor) -> Tensor:
    """The state at ``t_next`` around the estimate, with fresh noise (FLUNG
    eq. 22): ``(1 - t_next) estimate + t_next noise``, ``t_next`` a
    0-dimensional tensor of the grid."""
    return (1.0 - t_next) * estimate + t_next * noise


def _autocast(
    representation: _UnitRows, device: torch.device
) -> contextlib.AbstractContextManager[object]:
    """The routine's autocast: bf16 on CUDA; on the CPU, that of the
    embedding table's dtype when it is bf16 or fp16, else none."""
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    dtype = representation.embedding.weight.dtype
    if dtype in (torch.bfloat16, torch.float16):
        return torch.autocast(device.type, dtype=dtype)
    return contextlib.nullcontext()


# -- the arguments ----------------------------------------------------------------


def _int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, SupportsIndex):
        raise TypeError(f"{name} must be an integer, got {value!r}")
    return operator.index(value)


def _real(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, SupportsFloat):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    return float(value)


def _token(name: str, value: object) -> int:
    number = _int(name, value)
    if number < 0:
        raise ValueError(f"{name} must be a token id (at least 0), got {number}")
    return number


def _prompt_length(canvas: Canvas) -> int:
    """The length of the prompt of the one row (0 without a prompt).

    Raises:
        ValueError: For more than one row, or a prompt that is not a prefix.
    """
    name = FLUNGBlockSampler.__name__
    if canvas.batch_size != 1:
        raise ValueError(
            f"{name} generates one row, as the publisher's routine does; got "
            f"{canvas.batch_size} rows"
        )
    if canvas.prompt_mask is None:
        return 0
    fixed = canvas.prompt_mask[0]
    length = int(fixed.sum())
    if not bool(fixed[:length].all()):
        raise ValueError(
            f"{name} needs the prompt to be a prefix: the fixed positions must be "
            "the first ones"
        )
    return length


@register("flung_block")
class FLUNGBlockSampler(Sampler):
    """The generation routine of the published FLUNG 8B weights
    (``black-forest-labs/flung-8b``) on top of the cached ``model.predict``,
    for :func:`~dlmkit.methods.flung_8b_method`
    (:func:`~dlmkit.methods.flung_8b_sampler` returns it).

    One row: a prompt of ``P`` tokens (or none) and a reply of at most
    ``max_new_tokens`` tokens within a context of 16,384 positions, so the
    canvas is ``L = P + B`` positions with ``B = min(max_new_tokens, 16384 -
    P)``, and ``seq_len`` must be ``L``. The positions the network sees are
    the canvas's indices plus ``(-P) mod 128``, so that the reply starts on
    a multiple of 128 (they reach up to ``16383`` plus that shift).

    The calls, all through one cache of the clean prefix (a transformers
    ``DynamicCache``, made for the run), each on the state of the written
    prefix and the call's positions, under a structure causal by block of
    128 on the shifted grid (every position of a call attends to every
    position before its end, so the network is given no mask):

    - The prompt is written in chunks that end on the shifted grid (the
      first one shorter unless ``P`` is a multiple of 128): one call per
      chunk at the time 0, the clean state (the representation's ``encode``)
      as the state and as the self-conditioning input, no target time,
      committing the chunk.
    - Blocks of 128 positions follow (the last one shorter when the budget
      ends inside it). A block starts as standard normal noise with a zero
      self-conditioning input, on the grid ``linspace(1, 0.01, steps + 1)``.
      Step ``i`` (from ``t = grid[i]`` to ``t' = grid[i + 1]``) backtracks
      the state to ``s = 1 - a (1 - t)``, ``a = clip(1 - 5 (t - t'), 0,
      1)``, with fresh noise (FLUNG eq. 21); calls the model at the time
      ``s`` with the target time ``t'`` at every position of the block and
      the previous estimate as the self-conditioning input, committing
      nothing; and takes the argmax of the logits. After the last step the
      argmax is the block's tokens. Otherwise the estimate of the clean state
      is ``(p @ N) * 1.2``, ``p = softmax(nucleus(logits / temperature,
      top_p))`` and ``N`` the unit rows of the representation's embedding
      (the rows normalised in the weights' dtype, then cast to that of
      ``p``; made at the run's first estimate), and the state arrives at
      ``t'`` with fresh noise: ``(1 - t') x0 + t' z`` (FLUNG eq. 22). With
      ``stable_stop > 0``, the block also ends after a step whose argmax
      has equalled the previous step's, at every position, in
      ``stable_stop`` steps in a row; its tokens are that argmax.
    - The run ends after a block that holds ``eos_token_id``, or that
      reaches the budget; otherwise the block is written as the prompt is
      (one call, its argmax's clean state), and the next block follows.

    Precision: the whole run is under the routine's autocast: bf16 on CUDA,
    and on the CPU that of the embedding table's dtype when it is bf16 or
    fp16 (none for float32). The states and the noise are float32 (the
    noise drawn with that dtype explicitly); the backtrack's coefficients are
    computed in double precision on the host, its state as ``a x + scale z``;
    the times are float32 values of ``s`` rounded to the grid's dtype and of
    ``t'``; the tempering, the nucleus, the softmax, the product with the
    table and the arrival take the dtypes the autocast and torch's type
    promotion give them (on the CPU with bf16 weights: bf16 logits,
    probabilities, table and estimate, a float32 arrival). The grid takes
    torch's default dtype. Every call is given its state and
    self-conditioning input in float32 at every position (the clean states
    written and the estimates fed back raised exactly to float32 when they
    are in a lower precision), so that each cached position is shown to the
    later calls with the dtype and values it was written with; the network
    casts them to its weights' dtype before its first layer, where the
    routine's inputs, in their own dtypes, are cast the same way.

    Memory: the structure ``predict`` takes is a square boolean tensor of the
    call's length ``n`` (``[1, 1, n, n]``), made once per prompt chunk and
    once per block (its steps and its write share it), never for positions
    not yet reached; at the context's 16,384 positions it is 256 MiB, and
    ``predict`` makes a boolean identity of the same size for its diagonal.
    The routine itself makes no such mask.

    Random draws, all from ``generator`` on the sampling device, each
    ``torch.randn`` of the block's state ``[1, n, D]`` in float32: for each
    block its initial noise, then for each step the backtrack's noise and,
    in every step but the block's last, the arrival's noise (drawn also in
    the step that ends the block early).

    Output: ``tokens`` ``[1, L]`` holds the prompt and then the generated
    blocks in order; a run that stopped at ``eos_token_id`` ends one past
    its first occurrence among the generated positions (``lengths``), and
    the positions after it hold ``pad_token_id``; a run that reached the
    budget has ``lengths = L``. ``lengths`` is always set. ``nfe`` counts
    every ``model.predict`` call: the prompt's chunks, the steps and the
    blocks written (the last block is not written). ``final_state`` is
    ``None``.

    Agreement with the publisher's routine: in terms of its output, the
    tokens after the prompt up to ``lengths`` are its reply followed by the
    end token when it stopped at one, and its whole output when the budget
    ended it; its average number of denoising calls per block is not
    returned. On the CPU, for the configurations, weights, prompts and seeds
    recorded from its code (float32 weights without autocast, bf16 weights
    under the CPU autocast, one thread), the tokens, every call's inputs
    (in float32, rounding exactly to the routine's), logits, keys and values,
    and every estimate are equal bit for bit
    (``tests/models/ports/test_flung_generation.py``). Comparing with it
    needs a generator on the same device seeded as its seed (its default
    1973). The CUDA path is written to the same rule and not compared.

    Fixed, as the published routine fixes them: blocks of 128, the backtrack
    rate 5, the grid from 1 to 0.01 (its last time is above 0.001, so the
    routine's update for a time at or below 0.001, which reads the
    network's velocity head, is never reached and not implemented), the
    context of 16,384, no self-conditioning guidance. Not included: several
    rows, a run without the cache, another grid or block size.

    What it needs of the model, checked when sampling starts: Gaussian
    diffusion on the straight path (``LinearGaussianSchedule`` itself, with
    ``noise_scale`` 1), an ``EmbeddingRepresentation`` with ``normalize``
    whose rows the network reads (the vocabulary of the network, when it
    declares one, is the representation's), a parameterization that fills
    ``logits`` (the network's output; ``SoftmaxParameterization`` keeps it)
    and guarantees ``"positionwise"``, and a network that declares a
    structure, positions, a time per position, the cache of a clean
    prefix, self-conditioning and a target time. It runs only on the CPU and
    CUDA. The sampler has no step form.

    Args:
        steps: Denoising steps per block, at least 2.
        stable_stop: The number of steps in a row whose argmax equals the
            previous step's that ends a block early, from 0 (no early stop)
            to ``steps``.
        temperature: The temperature of the estimate's probabilities,
            positive and finite.
        top_p: The nucleus mass of the estimate's probabilities, in ``(0,
            1]`` (1 keeps every token).
        max_new_tokens: The most positions to generate, at least 1.
        eos_token_id: The end token (one id; the routine's ``end_id``,
            ``<|im_end|>`` 151645 for the published tokenizer).
        pad_token_id: The id written after the end in the output (the
            published configuration's 151643).

    Raises:
        TypeError: For an argument of the wrong type.
        ValueError: For an argument out of range.
    """

    requires = (HasGaussianSchedule,)
    requires_prediction = ("logits",)
    requires_network = _REQUIRED_NETWORK
    supports_prompt = True
    supports_padding = False
    variable_length = True

    def __init__(
        self,
        steps: int = 64,
        *,
        stable_stop: int = 4,
        temperature: float = 0.3,
        top_p: float = 0.9,
        max_new_tokens: int = 2048,
        eos_token_id: int,
        pad_token_id: int,
    ) -> None:
        self.steps = _int("steps", steps)
        if self.steps < 2:
            raise ValueError(f"steps must be at least 2, got {self.steps}")
        self.stable_stop = _int("stable_stop", stable_stop)
        if not 0 <= self.stable_stop <= self.steps:
            raise ValueError(
                f"stable_stop must be between 0 and steps ({self.steps}), got "
                f"{self.stable_stop}"
            )
        self.temperature = _real("temperature", temperature)
        if not (math.isfinite(self.temperature) and self.temperature > 0):
            raise ValueError(
                f"temperature must be positive and finite, got {self.temperature}"
            )
        self.top_p = _real("top_p", top_p)
        if not 0 < self.top_p <= 1:
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")
        self.max_new_tokens = positive_int("max_new_tokens", max_new_tokens)
        self.eos_token_id = _token("eos_token_id", eos_token_id)
        self.pad_token_id = _token("pad_token_id", pad_token_id)

    def check(self, model: SamplingModel) -> None:
        """The declarations (:meth:`Sampler.check`), then the straight path
        (``LinearGaussianSchedule`` itself, ``noise_scale`` 1), then an
        ``EmbeddingRepresentation`` with ``normalize``, a network vocabulary
        (when declared) equal to the representation's, and a parameterization
        that guarantees ``"positionwise"``.

        Raises:
            IncompatibleComponentsError: If the model's components do not
                provide what this sampler requires.
        """
        super().check(model)
        name = type(self).__name__
        if not isinstance(model.process, GaussianDiffusion):
            raise IncompatibleComponentsError(
                f"{name} requires GaussianDiffusion, but the model has "
                f"{type(model.process).__name__}"
            )
        _check_schedule(self, model)
        schedule = cast(LinearGaussianSchedule, model.process.schedule)
        if schedule.noise_scale != 1.0:
            raise IncompatibleComponentsError(
                f"{name} runs on the straight path x_t = (1 - t) x0 + t noise, but "
                f"the schedule's noise_scale is {schedule.noise_scale}"
            )
        if not _unit_rows(model.representation):
            raise IncompatibleComponentsError(
                f"{name} estimates the clean state from the unit rows of an "
                "EmbeddingRepresentation with normalize, but the model has "
                f"{type(model.representation).__name__}"
                + ("" if model.representation is None else " without them")
            )
        representation = cast(_UnitRows, model.representation)
        vocab = getattr(getattr(model, "network", None), "vocab_size", None)
        if isinstance(vocab, int) and vocab != representation.vocab_size:
            raise IncompatibleComponentsError(
                f"{name} weighs the representation's {representation.vocab_size} "
                f"rows by the network's logits over {vocab} tokens; they must be "
                "the same vocabulary"
            )
        if "positionwise" not in declared_guarantees(model.parameterization):
            raise IncompatibleComponentsError(
                f"{name} reads cached predictions, so it requires a "
                "parameterization that guarantees positionwise, but "
                f"{type(model.parameterization).__name__} does not"
            )

    def check_canvas(self, model: SamplingModel, canvas: Canvas) -> None:
        """The length bound and the refusal of padding of the base checks,
        then one row on the CPU or CUDA, a prompt that is a prefix of tokens
        of the representation's vocabulary and leaves room in the context,
        and ``seq_len`` equal to the prompt and the budget.

        Raises:
            ValueError: For more than one row, another device, a prompt that
                is not a prefix, holds a token outside the vocabulary or
                fills the context, or another ``seq_len``.
            IncompatibleComponentsError: For padding.
        """
        check_length(model, canvas)
        check_padding(self, canvas)
        name = type(self).__name__
        prompt = _prompt_length(canvas)
        if canvas.device.type not in _DEVICES:
            raise ValueError(
                f"{name} runs on the CPU and CUDA only (the devices on which the "
                f"routine's autocast is defined here), got {canvas.device}"
            )
        if prompt:
            ids = cast(Tensor, canvas.prompt_ids)[:, :prompt]
            vocab = cast(_UnitRows, model.representation).vocab_size
            if bool(((ids < 0) | (ids >= vocab)).any()):
                raise ValueError(
                    f"the prompt holds a token outside the vocabulary [0, {vocab})"
                )
        budget = _budget(prompt, self.max_new_tokens)
        if budget <= 0:
            raise ValueError(
                f"the prompt of {prompt} tokens leaves no room in the context of "
                f"{CONTEXT} positions"
            )
        if canvas.seq_len != prompt + budget:
            raise ValueError(
                f"{name} fills the prompt and min(max_new_tokens, {CONTEXT} - P) "
                f"positions after it: give seq_len {prompt + budget} for a prompt "
                f"of {prompt} tokens, got {canvas.seq_len}"
            )

    def generate(
        self,
        model: SamplingModel,
        canvas: Canvas,
        *,
        generator: torch.Generator | None = None,
    ) -> SamplerOutput:
        representation = cast(_UnitRows, model.representation)
        with _autocast(representation, canvas.device):
            return _Run(self, model, canvas, generator).generate()

    def scheduler_bound(self, bound: SamplingModel) -> StepScheduler:
        """There is no step form.

        Raises:
            ValueError: Always: the number of calls depends on the data (a
                block ends at the early stop, the run at the end token); use
                :meth:`sample`.
        """
        raise ValueError(
            "FLUNGBlockSampler has no step form: its number of calls depends on "
            "the data (a block ends at the early stop, the run at the end "
            "token); use sampler.sample(...)"
        )


_STATE = torch.float32
"""The dtype in which every call's state and self-conditioning input are
given, at every position: the routine's float32 states, and the exact
float32 values of the tensors it gives in a lower precision (the clean
states it writes, the estimates it feeds back). A cached position is
therefore shown to every later call with the dtype and the values it was
written with, whatever dtypes the autocast produces; the network casts the
joined state and self-conditioning input to its weights' dtype before its
first layer, so its inputs are those of the routine."""


class _Run:
    """One run of :class:`FLUNGBlockSampler`: the cache, the clean prefix
    written so far (its states, which are also its self-conditioning input,
    in ``_STATE``), the structure of the current call's length and the
    number of calls."""

    def __init__(
        self,
        sampler: FLUNGBlockSampler,
        model: SamplingModel,
        canvas: Canvas,
        generator: torch.Generator | None,
    ) -> None:
        self.sampler = sampler
        self.model = cast(_PredictsWithCache, model)
        self.representation = cast(_UnitRows, model.representation)
        self.canvas = canvas
        self.generator = generator
        self.device = canvas.device
        self.prompt = _prompt_length(canvas)
        self.shift = _shift(self.prompt)
        length = canvas.seq_len
        self.positions = torch.arange(length, device=self.device)[None] + self.shift
        # The structure of the last call's length, reused by the calls of the
        # same length (a block's steps and its write).
        self.structure = _structure(0, self.shift, self.device)
        self.cache = DynamicCache()
        self.prefix: Tensor | None = None
        self.table = _Table(self.representation, self.device)
        self.calls = 0

    def generate(self) -> SamplerOutput:
        canvas, sampler = self.canvas, self.sampler
        length = canvas.seq_len
        tokens = (
            torch.zeros(1, length, dtype=torch.long, device=self.device)
            if canvas.prompt_ids is None
            else canvas.prompt_ids.clone()
        )
        for start, end in _prompt_chunks(self.prompt):
            self._write(tokens[:, start:end])
        end = length
        for lo in range(self.prompt, length, BLOCK):
            hi = min(lo + BLOCK, length)
            block = self._block(hi - lo)
            tokens[:, lo:hi] = block
            if bool((block == sampler.eos_token_id).any()):
                first = int((block[0] == sampler.eos_token_id).nonzero()[0])
                end = lo + first + 1
                break
            if hi == length:
                break
            self._write(block)
        lengths = torch.tensor([end], dtype=torch.long, device=self.device)
        return SamplerOutput(
            tokens=_pad_after(tokens, lengths, sampler.pad_token_id),
            nfe=self.calls,
            lengths=lengths,
        )

    def _call(
        self,
        x: Tensor,
        condition: Tensor,
        time: float,
        target_time: float | None,
    ) -> Tensor:
        """The logits of one call on the written prefix and ``x`` (its
        self-conditioning input ``condition``) at ``time``, with the target
        time ``target_time`` (a step, which commits nothing) or without (a
        write, which commits ``x``)."""
        written = 0 if self.prefix is None else self.prefix.shape[1]
        end = written + x.shape[1]
        x, condition = x.to(_STATE), condition.to(_STATE)
        if self.structure.shape[-1] != end:
            self.structure = _structure(end, self.shift, self.device)
        if self.prefix is not None:
            x = torch.cat([self.prefix, x], dim=1)
            condition = torch.cat([self.prefix, condition], dim=1)
        times = torch.zeros(1, end, dtype=torch.float32, device=self.device)
        times[:, written:] = time
        state = DiffusionState(
            x=x,
            t=times,
            attention_structure=self.structure,
            position_ids=self.positions[:, :end],
            self_condition=condition,
            target_time=(
                None
                if target_time is None
                else torch.full(
                    (1, end), target_time, dtype=torch.float32, device=self.device
                )
            ),
        )
        commit = end if target_time is None else None
        prediction = self.model.predict(state, cache=self.cache, commit_until=commit)
        self.calls += 1
        return predicted(prediction, "logits")

    def _write(self, ids: Tensor) -> None:
        """Write the clean tokens ``ids`` ``[1, n]`` after the prefix."""
        clean = self.representation.encode(ids).to(_STATE)
        self._call(clean, clean, 0.0, None)
        self.prefix = (
            clean if self.prefix is None else torch.cat([self.prefix, clean], 1)
        )

    def _noise(self, shape: torch.Size) -> Tensor:
        return torch.randn(
            shape, generator=self.generator, device=self.device, dtype=torch.float32
        )

    def _block(self, size: int) -> Tensor:
        """Denoise a block of ``size`` positions after the prefix; its tokens
        ``[1, size]``."""
        sampler = self.sampler
        scale = self.representation._row_scale()
        x = self._noise(torch.Size((1, size, self.representation.embedding_dim)))
        hint = torch.zeros_like(x)
        grid = _grid(sampler.steps, self.device)
        previous: Tensor | None = None
        unchanged = 0
        for i in range(sampler.steps):
            t, t_next = grid[i], grid[i + 1]
            share, back, spread = _backtrack(float(t), float(t_next))
            x = share * x + spread * self._noise(x.shape)
            # The time moved back to, as a value of the grid's dtype.
            time = float(torch.tensor(back, dtype=grid.dtype))
            logits = self._call(x, hint, time, float(t_next))
            argmax = logits.argmax(dim=-1)
            if previous is not None:
                unchanged = unchanged + 1 if torch.equal(argmax, previous) else 0
            if i == sampler.steps - 1:
                return argmax
            previous = argmax
            tempered = _nucleus(logits / sampler.temperature, sampler.top_p)
            hint = _expected_state(tempered, self.table, scale)
            x = _arrival(hint, t_next, self._noise(x.shape))
            if sampler.stable_stop and unchanged >= sampler.stable_stop:
                return argmax
        raise AssertionError("a block ends at its last step at the latest")
