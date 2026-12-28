"""The sampler for the generation routine that Nemotron-Labs-Diffusion's
publisher describes (its ``generate``, block decoding with a causal seed),
with an optional exact cache of the clean prefix."""

import math
import operator
from collections.abc import Sequence
from typing import SupportsIndex, cast

import torch
from torch import Tensor
from transformers import DynamicCache

from dlmkit._validation import positive_int
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional._stopping import eos_end, eos_ids
from dlmkit.functional.remasking import llada_step, transfer_counts, writable_positions
from dlmkit.protocols import HasMaskingSchedule, declared_guarantees
from dlmkit.registry import register
from dlmkit.samplers._published_common import nonnegative
from dlmkit.samplers.base import (
    Canvas,
    Sampler,
    SamplerOutput,
    SamplingModel,
    _check_end_of_sequence,
    _check_prefix_canvas,
    _pad_after,
    predicted,
)
from dlmkit.samplers.block_diffusion import _PredictsWithCache
from dlmkit.samplers.llada import _masked_time
from dlmkit.samplers.steps import StepScheduler, _masks_before
from dlmkit.types import DiffusionState

_REQUIRED_NETWORK = ("attention_structure", "position_ids")


def _threshold_option(threshold: object) -> float | None:
    """``threshold`` as a finite ``float``, or ``None``."""
    if threshold is None:
        return None
    if isinstance(threshold, bool) or not isinstance(threshold, int | float):
        raise TypeError(f"threshold must be a real number or None, got {threshold!r}")
    value = float(threshold)
    if not math.isfinite(value):
        raise ValueError(f"threshold must be finite, got {threshold!r}")
    return value


def _pad_option(pad_token_id: object) -> int | None:
    """``pad_token_id`` as a non-negative ``int``, or ``None``."""
    if pad_token_id is None:
        return None
    if isinstance(pad_token_id, bool) or not isinstance(pad_token_id, SupportsIndex):
        raise TypeError(f"pad_token_id must be a token id, got {pad_token_id!r}")
    pad = operator.index(pad_token_id)
    if pad < 0:
        raise ValueError(f"pad_token_id must be non-negative, got {pad}")
    return pad


def _prompt_length(canvas: Canvas) -> int:
    """The length ``P`` of the prompt, a prefix of the same length in every
    row.

    Raises:
        ValueError: Without a prompt, for an empty one, or for a prompt that
            is not a prefix of one length.
    """
    if canvas.prompt_mask is None:
        raise ValueError(
            "NemotronDiffusionSampler needs a prompt (prompt_ids): its first call "
            "predicts the first generated token from the prompt's last position"
        )
    fixed = canvas.prompt_mask
    lengths = fixed.sum(-1)
    if bool((lengths != lengths[0]).any()):
        raise ValueError(
            "NemotronDiffusionSampler needs a prompt of the same length in every "
            f"row (it takes no padding), but the rows fix {lengths.tolist()} positions"
        )
    length = int(lengths[0])
    if length == 0:
        raise ValueError(
            "NemotronDiffusionSampler needs a prompt of at least one token, but "
            "the prompt is empty: its first call predicts the first generated "
            "token from the prompt's last position"
        )
    positions = torch.arange(canvas.seq_len, device=fixed.device)[None, :]
    if not torch.equal(fixed, (positions < length).expand_as(fixed)):
        raise ValueError(
            "NemotronDiffusionSampler needs the prompt to be a prefix: the fixed "
            "positions of each row must be its first ones"
        )
    return length


def _check_blocks(canvas: Canvas, block_length: int) -> None:
    """A prompt of one length, then a whole number of blocks.

    Raises:
        ValueError: If one of them does not hold.
    """
    generated = canvas.seq_len - _prompt_length(canvas)
    if generated % block_length != 0:
        raise ValueError(
            f"the {generated} positions to generate after the prompt are not a "
            f"whole number of blocks of block_length {block_length}"
        )


def _causal(length: int, device: torch.device) -> Tensor:
    """``[1, 1, n, n]``: each position attends to itself and the positions
    before it (token-wise causal)."""
    return torch.ones(length, length, dtype=torch.bool, device=device).tril()[
        None, None
    ]


def _block_structure(lo: int, hi: int, device: torch.device) -> Tensor:
    """``[1, 1, hi, hi]``: causal over the positions before ``lo``; each
    position of the block ``lo .. hi - 1`` attends to every position up to
    ``hi - 1``."""
    structure = torch.ones(hi, hi, dtype=torch.bool, device=device).tril()
    structure[lo:hi] = True
    return structure[None, None]


def _read(logits: Tensor, start: int, lo: int, hi: int) -> Tensor:
    """The absolute positions ``lo .. hi - 1`` of a prediction that holds the
    positions from ``start`` on (the cache's length before the call; 0
    without a cache)."""
    return logits[:, lo - start : hi - start]


def _seed(
    logits: Tensor, temperature: float, generator: torch.Generator | None
) -> Tensor:
    """The first token of a block, ``[B]``, from the logits ``[B, V]`` of the
    last position of a causal call: their argmax at temperature 0, otherwise
    one draw from the softmax of ``logits / temperature`` in their dtype."""
    if temperature == 0:
        return logits.argmax(-1)
    probabilities = torch.softmax(logits / temperature, dim=-1)
    return torch.multinomial(probabilities, 1, generator=generator)[:, 0]


@register("nemotron_diffusion")
class NemotronDiffusionSampler(Sampler):
    """Block decoding with a causal seed, as the generation routine
    ``generate`` of Nemotron-Labs-Diffusion's publisher does it
    (``causal_context=True``), with an optional exact cache of the clean
    prefix.

    The canvas is a prompt of ``P`` positions, the same in every row (a
    prefix; no padding), followed by blocks of ``block_length`` positions
    aligned to the prompt's end: block ``b`` is ``lo .. hi - 1`` with ``lo =
    P + b * block_length``. ``L - P`` must be a whole number of blocks. Every
    prediction comes from ``model.predict`` on the tokens ``0 .. n - 1``
    with the positions ``0 .. n - 1``, one time per row and an attention
    structure; there are three kinds of calls:

    - the prompt call: the prompt, token-wise causal; the output at its last
      position gives the first token of the first block (its seed);
    - a block call: the prefix and the block ``x[:, :hi]``, causal over the
      prefix, and every position of the block attends to the prefix and to
      the whole block; its output at the block's positions reveals in the
      block;
    - a causal call after a block, when another block follows: ``x[:, :hi]``,
      token-wise causal; its output at the last position gives the next
      block's seed.

    The seed is placed at the block's first position; the others start
    masked. The seed is the argmax of the logits at ``temperature`` 0,
    otherwise one draw from ``softmax(logits / temperature)`` (in the logits'
    dtype, with ``torch.multinomial``). It is chosen from the whole
    vocabulary, so it may be the mask token, and the position then stays
    masked for the block calls. Within a block, before each call, the loop
    goes to the next block when no row's block holds a mask; at most
    ``block_length`` calls are made per block. Each block call reveals with
    :func:`~dlmkit.functional.remasking.llada_step` on the block's logits
    ``[B, block_length, V]`` (candidates by the argmax, with Gumbel scores
    from float64 uniforms at a positive temperature; confidence the
    candidate's probability under the softmax in the logits' dtype): without
    ``threshold``, the block's masks at its start (after the seed) are split
    over its ``block_length`` calls as LLaDA splits them
    (:func:`~dlmkit.functional.remasking.transfer_counts`); with
    ``threshold``, each row ranks all its masked positions of the block,
    reveals the first and drops each later one whose confidence is below the
    threshold. A candidate that is the mask token leaves its position masked
    (that reveal is spent), so a block can keep masks after its last call;
    they stay masked for the rest of the run. The model time of a block call
    is the schedule's time at the masked fraction of the positions to
    generate (as for ``LLaDASampler``); the other calls are at time 0. The
    published network does not read the time.

    With ``use_cache=True``, each call has the same state and passes a
    transformers ``DynamicCache``, created for the run and dropped at its
    end, to ``model.predict(state, cache=..., commit_until=...)``: the
    prompt call keeps the prompt's keys and values (``commit_until = P``); a
    block call computes only its block and keeps nothing (no
    ``commit_until``); the causal call after a block computes that block and
    keeps it (``commit_until = hi``), so every position kept is one that no
    later call changes. A cached prediction holds only the positions after
    the cache's length before the call, and the sampler reads the block and
    the last position from there. The causal calls cannot be folded into the
    next block's first call (that call's input already holds the seed they
    give), so the run follows the same call plan as the run without the
    cache as far as both run; with the end-of-sequence rule, the two runs
    are not guaranteed to stop on the same call, because rounding
    differences can change a sampled EOS. The prediction of each call is,
    within rounding, the uncached prediction of the same state (the model's
    ``predict`` gives the conditions); the tokens of a cached and an
    uncached run are not promised to be equal, since a small numerical
    difference can change a discrete choice. The model's network must
    declare ``"prefix_cache"`` (the port does under the published rotary
    embedding) and its parameterization guarantee ``"positionwise"``
    (``SoftmaxParameterization`` does); both are checked when sampling
    starts, before any draw or call.

    Every draw comes from ``generator``, in the routine's order: the seed of
    the prompt call, then for each block call the Gumbel uniforms
    (``[B, block_length, V]``, temperature above 0 only), and the seed of
    each causal call. At temperature 0 nothing is drawn.

    The sampler reads the prediction field ``logits`` (the network's raw
    output, which ``SoftmaxParameterization`` provides). It assumes, without
    being able to check it, that under a causal structure the network's
    output at position ``i`` is the raw logits of the token at ``i + 1``,
    and that the parameterization's ``logits`` are that output unchanged.
    That holds for the published Nemotron-Labs-Diffusion weights (trained by
    their publisher with an autoregressive loss too) with
    ``SoftmaxParameterization``. Another network that takes the structures
    (or the port with random weights) runs without an error and gives seeds
    without meaning.

    With ``eos_token_id`` (one id or a sequence of ids; ``pad_token_id`` is
    then required), rows end at the end-of-sequence rule
    (:func:`dlmkit.functional.eos_end`) over the committed positions: the
    generated positions that do not hold the mask token (a seed is placed
    and a token revealed at masked positions only, and never changed). The
    rule is read after every call that changes the tokens (the seed's
    placement included) and draws nothing; ended rows are not frozen, and
    once every row has ended the loop makes no further call. The output's
    ``tokens`` are a copy with ``pad_token_id`` from each row's end on, and
    ``lengths`` gives each row's end (``L`` for a row that did not end). So,
    when each model call is deterministic for its input state, the tokens up
    to each row's end and ``lengths`` are those of the run without the rule
    from the same generator state, cut afterwards. A mask left before an
    EOS keeps its row from ending. ``num_masked`` counts the masks at the
    generated positions (before each row's end, with the rule).

    ``nfe`` counts every call of ``model.predict``, the prompt call
    included. Where it differs from the routine, by design:

    - The routine does not count its prompt call, and makes and counts a
      causal call after the last block it runs; the sampler makes none there
      (no block would read its seed). From the routine's control flow as
      read (not from a comparison with its outputs), for one row, with the
      same EOS, when both make the same decisions and no mask remains
      before the EOS, the two counts are expected to be equal, except when
      a seed is EOS and the block has more than one position: the routine
      then still calls that block once, and the sampler, whose row has
      ended at the seed, makes one call fewer. Outside these conditions
      nothing is promised about the two counts.
    - The routine ends the block of every row as soon as one row's block
      holds an EOS with no mask before it, and returns once every row holds
      an EOS anywhere in its generated part (masks before it included). The
      sampler ends rows only by the rule above and never shortens another
      row's block, so batches, and a single row that keeps a mask before its
      EOS, are not the routine's.
    - The routine uses the model's configured EOS when given none (11 for
      the published Instruct models); here ``eos_token_id=None`` means no
      rule. Pass the id to stop as the model card's call does.

    The routine's thinking budget, ``causal_context=False`` and
    self-speculation are not included. The defaults are the routine's
    (no threshold, temperature 0); the model card calls it with
    ``block_length=32, threshold=0.9``. On a fixed set of 16 single-row CPU
    runs in float32, the tokens and corrected call counts matched the
    routine's in both forms; the strict bitwise criterion on the cached
    form was not met with ``block_length=1``, a difference traced to
    rounding between the transformers releases of the two sides
    (``docs/validation/published-ports.md``).

    The sampler has no step form (:meth:`scheduler` raises): its number of
    calls depends on the data, and the generic loop has no way to skip
    planned entries.

    Args:
        block_length: Positions per block, and the most calls a block takes.
        threshold: The confidence below which a block call's reveals after
            its first are dropped (finite); ``None`` reveals by count.
        temperature: The temperature of the seeds and the candidates, 0 for
            the argmax.
        eos_token_id: The end-of-sequence rule's id, or ids; ``None`` for no
            rule. Kept as an ``int``, or a list for a sequence.
        pad_token_id: The id written after each row's end in the output;
            required with ``eos_token_id`` (it may be an EOS id).
        use_cache: Cache the clean prefix's keys and values between calls
            (see above).

    Raises:
        TypeError: For an argument of the wrong type.
        ValueError: For an argument out of range, or ``eos_token_id``
            without ``pad_token_id``.
    """

    requires = (HasMaskingSchedule,)
    requires_prediction = ("logits",)
    requires_network = _REQUIRED_NETWORK
    supports_prompt = True
    supports_padding = False

    def __init__(
        self,
        block_length: int,
        *,
        threshold: float | None = None,
        temperature: float = 0.0,
        eos_token_id: int | Sequence[int] | None = None,
        pad_token_id: int | None = None,
        use_cache: bool = False,
    ) -> None:
        self.block_length = positive_int("block_length", block_length)
        self.threshold = _threshold_option(threshold)
        self.temperature = nonnegative("temperature", temperature)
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
        network must also declare ``"prefix_cache"``), then, with
        ``use_cache``, that the parameterization guarantees
        ``"positionwise"``, then, with ``eos_token_id``, that neither an EOS
        id nor ``pad_token_id`` is the model's mask token.

        Raises:
            IncompatibleComponentsError: If the model's components do not
                provide what this sampler requires (with the cache, a
                parameterization that does not declare ``positionwise`` in
                ``guarantees`` included).
            ValueError: If an EOS id or ``pad_token_id`` is the mask token.
        """
        super().check(model)
        if self.use_cache and "positionwise" not in declared_guarantees(
            model.parameterization
        ):
            raise IncompatibleComponentsError(
                f"{type(self).__name__}(use_cache=True) passes the parameterization "
                "only the positions after the cache, so it requires a "
                "parameterization that guarantees positionwise, but "
                f"{type(model.parameterization).__name__} does not (a class that "
                "overrides forward declares it again on itself)"
            )
        if self.eos_token_id is not None:
            _check_end_of_sequence(self, model)

    def check_canvas(self, model: SamplingModel, canvas: Canvas) -> None:
        """The base checks (a prompt is taken, padding is not), then, with
        ``eos_token_id``, that no fixed position comes after a generated one,
        then that the prompt is a prefix of one length in every row and the
        positions after it are a whole number of blocks.

        Raises:
            ValueError: Without a prompt, for an empty prompt, for one that
                is not a prefix of one length, for positions that are not a
                whole number of blocks, or as :meth:`Sampler.check_canvas`.
            IncompatibleComponentsError: As :meth:`Sampler.check_canvas`.
        """
        super().check_canvas(model, canvas)
        if self.eos_token_id is not None:
            _check_prefix_canvas(self, canvas)
        _check_blocks(canvas, self.block_length)

    def generate(
        self,
        model: SamplingModel,
        canvas: Canvas,
        *,
        generator: torch.Generator | None = None,
    ) -> SamplerOutput:
        process = cast(HasMaskingSchedule, model.process)
        mask = process.mask_token_id
        x = canvas.place(
            model.process.sample_prior(
                (canvas.batch_size, canvas.seq_len),
                device=canvas.device,
                generator=generator,
            )
        )
        prompt = _prompt_length(canvas)
        free = ~cast(Tensor, canvas.prompt_mask)
        x, nfe = self._loop(model, x, prompt, free, generator)
        if self.eos_token_id is None:
            return SamplerOutput(
                tokens=x,
                nfe=nfe,
                num_masked=writable_positions(x, mask, free).sum(-1),
            )
        _, lengths = self._row_ends(x, free, mask)
        pad = self.pad_token_id
        assert pad is not None  # checked when built
        return SamplerOutput(
            tokens=_pad_after(x, lengths, pad),
            nfe=nfe,
            num_masked=_masks_before(model, canvas, x, lengths),
            lengths=lengths,
        )

    def _row_ends(self, x: Tensor, free: Tensor, mask: int) -> tuple[Tensor, Tensor]:
        """Where each row ends under the rule: the committed positions are
        the generated ones that do not hold the mask token. Reads ``x``
        only."""
        eos = self.eos_token_id
        assert eos is not None
        return eos_end(x, free & (x != mask), free, eos)

    def _ended(self, x: Tensor, free: Tensor, mask: int) -> bool:
        """Whether every row has ended (never, without the rule)."""
        if self.eos_token_id is None:
            return False
        ended, _ = self._row_ends(x, free, mask)
        return bool(ended.all())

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

    def _causal_seed(
        self,
        model: SamplingModel,
        x: Tensor,
        length: int,
        generator: torch.Generator | None,
        cache: DynamicCache | None,
        start: int,
    ) -> Tensor:
        """The causal call on ``x[:, :length]`` and the seed of the position
        ``length`` from its last output. With a cache, which holds the
        positions before ``start``, the call also keeps those up to
        ``length``; without, ``start`` is 0."""
        batch, device = x.shape[0], x.device
        state = DiffusionState(
            x=x[:, :length],
            t=torch.zeros(batch, device=device),
            attention_structure=_causal(length, device),
            position_ids=torch.arange(length, device=device)[None],
        )
        logits = self._logits(model, state, cache, length)
        last = _read(logits, start, length - 1, length)[:, 0]
        return _seed(last, self.temperature, generator)

    def _loop(
        self,
        model: SamplingModel,
        x: Tensor,
        prompt: int,
        free: Tensor,
        generator: torch.Generator | None,
    ) -> tuple[Tensor, int]:
        """The calls of a run, up to its end or the call after which every
        row has ended; the final tokens and the number of calls."""
        process = cast(HasMaskingSchedule, model.process)
        mask = process.mask_token_id
        size = self.block_length
        num_blocks = (x.shape[1] - prompt) // size
        nfe = 0
        # With the cache, ``kept`` is the number of positions it holds (the
        # start of each cached prediction); without, it stays 0.
        cache = DynamicCache() if self.use_cache else None
        kept = 0
        for b in range(num_blocks):
            lo = prompt + b * size
            hi = lo + size
            # The seed of the block: from the prompt call, or from the causal
            # call over the blocks before it. Its position holds the mask
            # token until now.
            seed = self._causal_seed(model, x, lo, generator, cache, kept)
            nfe += 1
            if cache is not None:
                kept = lo
            x = x.clone()
            x[:, lo] = seed
            if self._ended(x, free, mask):
                return x, nfe
            counts = transfer_counts((x[:, lo:hi] == mask).sum(-1), size)
            for step in range(size):
                block = x[:, lo:hi]
                masked = block == mask
                if not bool(masked.any()):
                    break
                state = DiffusionState(
                    x=x[:, :hi],
                    t=_masked_time(process, x, free),
                    attention_structure=_block_structure(lo, hi, x.device),
                    position_ids=torch.arange(hi, device=x.device)[None],
                )
                logits = self._logits(model, state, cache, None)
                nfe += 1
                count = counts[:, step] if self.threshold is None else masked.sum(-1)
                revealed = llada_step(
                    _read(logits, kept, lo, hi),
                    block,
                    count,
                    torch.zeros_like(masked),
                    mask,
                    temperature=self.temperature,
                    threshold=self.threshold,
                    generator=generator,
                )
                x = torch.cat([x[:, :lo], revealed, x[:, hi:]], dim=1)
                if self._ended(x, free, mask):
                    return x, nfe
        return x, nfe

    def scheduler_bound(self, bound: SamplingModel) -> StepScheduler:
        """There is no step form.

        Raises:
            ValueError: Always: the number of calls depends on the data (a
                block ends early once no row's block holds a mask), and the
                generic loop has no way to skip planned entries; use
                :meth:`sample`.
        """
        raise ValueError(
            "NemotronDiffusionSampler has no step form: its number of calls "
            "depends on the data (a block ends once no row's block holds a mask), "
            "and the generic loop has no way to skip planned entries; use "
            "sampler.sample(...)"
        )
