"""The block-diffusion sampler (BD3-LM; Arriola et al., 2025), with an
optional exact cache of the clean prefix."""

import operator
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol, SupportsIndex, cast

import torch
from torch import Tensor
from transformers import DynamicCache

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional._categorical import check_race_rows, sample_exponential_race
from dlmkit.functional._stopping import eos_end, eos_ids
from dlmkit.functional.block import block_causal_structure
from dlmkit.functional.masked import ancestral_step
from dlmkit.functional.remasking import top_p_filter
from dlmkit.protocols import HasMaskingSchedule, declared_guarantees, requires_structure
from dlmkit.registry import register
from dlmkit.samplers._options import (
    check_time_grid,
    grid_with_steps,
    sampling_dtype,
    sampling_dtype_option,
)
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
from dlmkit.samplers.masked import _ancestral_times, _ancestral_unmask_probability
from dlmkit.samplers.steps import BoundScheduler, StepOutput, step_output
from dlmkit.schedules.interpolating import InterpolatingSchedule
from dlmkit.schedules.time_grids import TimeGrid
from dlmkit.types import DiffusionState, Prediction

_REQUIRED_NETWORK = ("attention_structure", "position_ids", "positionwise_time")


class _PredictsWithCache(Protocol):
    """A model whose ``predict`` takes the cache of a clean prefix (the
    composed model's); what the sampler needs of it with ``use_cache``."""

    def predict(
        self,
        state: DiffusionState,
        *,
        cache: DynamicCache | None = None,
        commit_until: int | None = None,
    ) -> Prediction: ...


@register("block_diffusion")
class BlockDiffusionSampler(Sampler):
    """Block-by-block sampling of a block-diffusion model, with an optional
    exact cache of the clean prefix.

    Arriola et al. (2025), "Block Diffusion: Interpolating Between
    Autoregressive and Diffusion Language Models" (arXiv:2503.09573). The
    canvas of ``L`` positions is split into blocks of ``block_size``
    positions, aligned to position 0; ``L`` must be a whole number of
    blocks. The blocks are generated in order. Every model call is on the
    clean prefix and the current block, ``x[:, :hi]`` for the block
    ``lo .. hi - 1``, with the block-causal structure
    (:func:`dlmkit.functional.block.block_causal_structure`), the explicit
    positions ``0 .. hi - 1`` and one time per position: 0 on the prefix and
    the block's time on the block. This is the input under which
    ``BlockDiffusionObjective`` trains the block's predictions (its noisy
    stream sees the clean earlier blocks and its own block). The prediction
    of the block's positions is used. By default nothing is cached between
    calls, so a call processes ``hi`` positions.

    With ``use_cache=True`` (Sec. 3.2 of the paper describes a key-value
    cache), the run follows the same call plan as the run without the cache
    as far as both run, and each call passes a
    transformers ``DynamicCache``, created for the run and dropped at its
    end, to ``model.predict(state, cache=..., commit_until=lo)``. The first
    call of a block computes the previous block (now clean, at time 0) and
    the current one, and keeps the previous block's keys and values (all
    the fully fixed prompt blocks before the first call, which is not made
    for them, are kept by that call); every other call computes only the
    current block. There is no call that only writes the cache: the last
    block's keys and values are never written. So the plan of calls is that
    of the run without the cache; with the end-of-sequence rule, the two runs
    are not guaranteed to stop on the same call, because rounding
    differences can change a sampled EOS. The prediction of each
    call is, within rounding, the uncached prediction of the same state (the
    model's ``predict`` gives the conditions); the tokens of a cached and an
    uncached run are not promised to be equal, since a small numerical
    difference can change a discrete choice. The model's network must
    declare ``"prefix_cache"`` (the DDiT network without time conditioning,
    as in the released BD3-LMs) and its parameterization guarantee
    ``"positionwise"`` (both are checked when sampling starts). The step form
    (:meth:`scheduler`) does not take the cache.

    A block whose positions are all fixed (prompt) is skipped without a
    call. Within a block, ``reveal`` chooses how masked positions are
    revealed:

    - ``"first_hitting"`` (the default): the first-hitting form of the
      reverse process (Zheng et al., 2024, "Masked Diffusion Models are
      Secretly Time-Agnostic Masked Models and Exploit Inaccurate
      Categorical Sampling"; the paper's Suppl. C.5, ``t_{n-1} = t_n
      u^{1/n}`` under the linear schedule). Each call reveals one masked
      position per row. Under independent masking, the ``n`` masked
      positions of a row's block at mask probability ``m`` were masked
      until independent times whose mask probabilities are uniform on ``[0,
      m]``; the next reveal is the largest of them, at mask probability ``m
      * u^(1/n)`` for a uniform ``u``, and the position is uniform among the
      masked ones whatever the schedule. Each block starts, for every row,
      at the mask probability of ``t = 1``, ``m_0 = 1 - alpha(1)`` (1 for
      the preset's linear schedule ``alpha_t = 1 - t``; a position masked at
      ``t = 1`` has its threshold uniform on ``[0, m_0]``), and ``n`` counts
      the row's masked free positions (a block that starts partly fixed
      starts with fewer). The next mask probability is drawn per row, mapped
      to a time with ``schedule.time_at_masked_fraction`` in
      ``sampling_dtype`` (the identity under the linear schedule) and
      rounded to float32, and the network is called at that time on the
      state before the reveal; the revealed token is drawn from the
      prediction at the chosen position. First hitting needs ``alpha(0) =
      1`` (no position masked at ``t = 0``; within ``1e-12`` in float64) and
      a positive mask probability at ``t = 1`` as the run computes it
      (``schedule.one_minus_alpha(1)`` in ``sampling_dtype``, which may
      avoid the cancellation of ``1 - alpha(1)``); another schedule is
      refused when sampling starts (``IncompatibleComponentsError``, which
      says what to do), and the ancestral mode takes it. ``m_0`` is
      computed the same way.
      A block takes as many calls as its row with the most free positions
      has; a row with no masked position
      left in the block keeps its state and mask probability. Without
      nucleus filtering (``top_p`` unset or 1), with independent masking and
      predictions that are the exact conditionals of a model, the output
      follows that model's distribution exactly (an any-order
      autoregressive sampler within each block, the blocks in order); with
      ``top_p < 1`` the distribution is altered on purpose. For a network
      that does not read the time, the drawn times do not change the
      distribution of the tokens.
    - ``"ancestral"``: the steps of ``MaskedAncestralSampler`` with
      ``final_step="reveal"`` over ``time_grid``, restricted to the block:
      at grid time ``t_i`` each masked position of the block is unmasked
      with probability ``(alpha(t_{i+1}) - alpha(t_i)) / (1 - alpha(t_i))``
      and the last step reveals every position still masked. Each block with
      a free position takes the grid's number of steps, one call each (the
      prediction is not reused when the block did not change). Positions
      revealed in the same step are drawn independently. With one block
      covering the canvas, no nucleus and the same ``sampling_dtype``, the
      draws are those of ``MaskedAncestralSampler(time_grid,
      sampling_dtype=...)``.

    ``top_p`` (``None`` or 1: none) filters each prediction with
    :func:`dlmkit.functional.remasking.top_p_filter` before the draw: tokens
    are ordered by decreasing probability, and a token is kept when the
    probability of the tokens before it is at most ``top_p`` (the first is
    always kept). When the tokens before one reach exactly ``top_p``, that
    one is kept too, one more than the smallest set whose probability
    reaches ``top_p``. The paper's released code keeps instead the tokens
    whose cumulative probability including their own is at most ``top_p``
    (at least one), a set that can be smaller.

    Every draw comes from ``generator``, in ``sampling_dtype``, in this
    order. Per first-hitting call: one uniform per row for the hitting time
    (before the model call); one uniform per position of the block (the
    masked position with the largest uniform is revealed); the token of each
    row that has a masked position, by
    :func:`dlmkit.functional.sample_exponential_race`. Per ancestral step:
    the draws of :func:`dlmkit.functional.masked.ancestral_step`.

    With ``eos_token_id`` (one id or a sequence of ids; ``pad_token_id`` is
    then required), rows end at the end-of-sequence rule
    (:func:`dlmkit.functional.eos_end`) over the committed positions: the
    generated positions that do not hold the mask token, since a revealed
    token never changes. A row ends one past its first generated position
    that holds an EOS id, once every generated position before it is
    revealed. The rule is read after each call's reveal, from the tokens
    only: it draws no random number and changes nothing. Ended rows are not
    frozen: they are computed and take part in the draws as without the
    rule. Once every row has ended, the loop makes no further call (with
    the cache too: no call is made to write the cache); otherwise it makes
    every planned call (no block or step is skipped). The output's
    ``tokens`` are a copy of the final tokens with ``pad_token_id`` from
    each row's end on (the running state is never padded), and ``lengths``
    gives each row's end (``L`` for a row that did not end); ``nfe`` is the
    number of calls made. So, when each model call is deterministic for its
    input state and changes no observable state other than the generator,
    the tokens up to each row's end and ``lengths`` are, bit for bit, those
    of the run without the rule from the same generator state cut
    afterwards by the same rule, and ``nfe`` is at most that run's. A
    cached and an uncached run may draw other tokens, and so stop at other
    times; a batch is not promised the results of its rows run one by one.
    With the rule, a canvas with a fixed position after a generated one is
    refused (``ValueError``): cutting at the end would drop it. Neither id
    may be the model's mask token (``ValueError`` when sampling starts). The
    options are written to the sampler's configuration only when set.

    The defaults (first hitting with drawn hitting times, no nucleus, float64
    draws) follow the sampling configuration of the paper's released code;
    the draws differ (they come from ``generator``, one hitting time per
    row, not from global random states), and the released code's options for
    variable lengths (stopping on an EOS token or a low entropy) and a
    sliding window longer than the network's context are not implemented
    (the end-of-sequence rule above is DLMKit's, not that code's).
    The paper's Table 7 used nucleus sampling with ``p = 0.9``, ``T = 5000``
    steps per block with first hitting and 64-bit Gumbel draws,
    variable-length generation with those stopping rules, and 300 samples of
    lengths 1024 and 2048; that configuration is not a default here.

    Prompts and fixed positions are kept: their positions are clean from the
    start and are never masked. The sampler conditions on the fixed
    positions of the current and earlier blocks, which every call of the
    block sees as clean context (a prompt that ends inside a block leaves
    its positions clean inside the noisy block, as context positions are in
    training). Generation goes left to right over blocks, so a fixed
    position in a later block than a free position of its row could not
    condition that free position: such a prompt mask is refused
    (``ValueError``) before anything is drawn. The released models were
    sampled with ``<|endoftext|>`` (50256) fixed at position 0; pass it as a
    one-token prompt to do the same. Padding is not taken (the models were
    trained on packed rows, and padding before a row's text would move its
    block boundaries).

    The sampler requires ``"attention_structure"``, ``"position_ids"`` and
    ``"positionwise_time"`` of the network, and a parameterization that
    guarantees ``zero_mask_probability`` (a drawn token is never the mask
    token, so each first-hitting call reveals a position and the ancestral
    mode's last step leaves no mask). When sampling starts it also refuses
    (``IncompatibleComponentsError``) a model whose current objective
    requires no attention structure (such as ``MDLMObjective``) unless one
    block covers the canvas (``block_size == L``, where the structure allows
    every position and the calls are those of a whole-canvas sampler): its
    network is not declared to have been trained under block-causal
    attention. A user who knows it was swaps in an objective that requires
    the structure (``model.swap(objective=BlockDiffusionObjective(...))``).
    The sampler's block size is not compared with a block objective's:
    sampling with another block size than the one trained with changes the
    attention pattern the network sees and is not validated as equivalent.

    Args:
        block_size: Positions per block.
        reveal: ``"first_hitting"`` or ``"ancestral"``.
        time_grid: The grid of ``"ancestral"`` (required there, refused with
            ``"first_hitting"``), as for ``MaskedAncestralSampler``.
        top_p: Nucleus filtering, in ``(0, 1]``; ``None`` or 1 for none.
        sampling_dtype: ``"float32"`` or ``"float64"`` (or the torch
            dtypes); kept as the name.
        use_cache: Cache the clean prefix's keys and values between calls
            (see above). Off by default: the uncached calls are the
            reference.
        eos_token_id: The end-of-sequence rule's id, or ids (see above);
            ``None`` (the default): no rule, every row has the full width
            and ``lengths`` is ``None``. Kept as an ``int``, or a list for a
            sequence.
        pad_token_id: The id written after each row's end in the output;
            required with ``eos_token_id`` (it may be an EOS id).

    Raises:
        TypeError: If ``time_grid`` is not a ``TimeGrid``, ``use_cache`` is
            not a bool, or an EOS or padding id is not an integer.
        ValueError: If ``block_size`` is below 1, ``reveal`` is not one of
            the two modes, ``time_grid`` is missing for ``"ancestral"`` or
            given for ``"first_hitting"``, ``top_p`` is outside ``(0, 1]``,
            ``sampling_dtype`` is not one of the two dtypes,
            ``eos_token_id`` is given without ``pad_token_id``, names no id,
            or an id is negative.
    """

    requires = (HasMaskingSchedule,)
    requires_prediction = ("log_probs",)
    requires_network = _REQUIRED_NETWORK
    supports_prompt = True
    supports_padding = False
    # Saved configurations keep their form: use_cache is written only when on,
    # the end-of-sequence options only when set.
    _config_omitted_defaults = ("use_cache", "eos_token_id", "pad_token_id")

    def __init__(
        self,
        block_size: int,
        *,
        reveal: Literal["first_hitting", "ancestral"] = "first_hitting",
        time_grid: TimeGrid | None = None,
        top_p: float | None = None,
        sampling_dtype: str | torch.dtype = "float64",
        use_cache: bool = False,
        eos_token_id: int | Sequence[int] | None = None,
        pad_token_id: int | None = None,
    ) -> None:
        self.block_size = operator.index(block_size)
        if self.block_size < 1:
            raise ValueError(f"block_size must be at least 1, got {block_size}")
        if reveal not in ("first_hitting", "ancestral"):
            raise ValueError(
                f"reveal must be 'first_hitting' or 'ancestral', got {reveal!r}"
            )
        self.reveal: Literal["first_hitting", "ancestral"] = reveal
        if reveal == "ancestral":
            if time_grid is None:
                raise ValueError("reveal 'ancestral' needs a time_grid")
            self.time_grid: TimeGrid | None = check_time_grid(time_grid)
            _ancestral_times(
                self.time_grid,
                "reveal",
                _LINEAR,
                torch.float64,
                torch.device("cpu"),
            )
        else:
            if time_grid is not None:
                raise ValueError(
                    "reveal 'first_hitting' takes no time_grid (its calls are "
                    "set by the masked positions); use reveal='ancestral'"
                )
            self.time_grid = None
        if top_p is not None and not 0 < float(top_p) <= 1:
            raise ValueError(f"top_p must be in (0, 1], got {top_p}")
        self.top_p = None if top_p is None else float(top_p)
        if sampling_dtype is None:
            raise ValueError(
                "sampling_dtype must be 'float32' or 'float64' (or the torch "
                "dtypes), got None"
            )
        self.sampling_dtype = cast(str, sampling_dtype_option(sampling_dtype))
        if not isinstance(use_cache, bool):
            raise TypeError(f"use_cache must be a bool, got {use_cache!r}")
        self.use_cache = use_cache
        if use_cache:
            self.requires_network = (*_REQUIRED_NETWORK, "prefix_cache")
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
        self.variable_length = self.eos_token_id is not None

    def check(self, model: SamplingModel) -> None:
        """The declarations (:meth:`Sampler.check`; with ``use_cache``, the
        network must also declare ``"prefix_cache"``), then that the
        parameterization guarantees ``zero_mask_probability``: a drawn token
        must never be the mask token, so that each first-hitting call reveals
        one position and the ancestral mode's last step leaves no mask. With
        ``use_cache``, it must also guarantee ``"positionwise"``.

        With ``eos_token_id``, last, that neither the EOS ids nor
        ``pad_token_id`` is the model's mask token.

        Raises:
            IncompatibleComponentsError: If the model's components do not
                provide what this sampler requires, or the parameterization
                does not declare ``zero_mask_probability`` (and, with the
                cache, ``positionwise``) in ``guarantees``.
            ValueError: If an EOS id or ``pad_token_id`` is the mask token.
        """
        super().check(model)
        guarantees = declared_guarantees(model.parameterization)
        if "zero_mask_probability" not in guarantees:
            raise IncompatibleComponentsError(
                f"{type(self).__name__} counts every drawn token as revealed, so it "
                "requires a parameterization that guarantees zero_mask_probability, "
                f"but {type(model.parameterization).__name__} does not declare it "
                "in `guarantees`"
            )
        if self.use_cache and "positionwise" not in guarantees:
            raise IncompatibleComponentsError(
                f"{type(self).__name__}(use_cache=True) passes the parameterization "
                "only the positions after the cache, so it requires a "
                "parameterization that guarantees positionwise, but "
                f"{type(model.parameterization).__name__} does not (a class that "
                "overrides forward declares it again on itself)"
            )
        if self.reveal == "first_hitting":
            _check_hitting_schedule(
                cast(HasMaskingSchedule, model.process).schedule,
                cast(torch.dtype, sampling_dtype(self.sampling_dtype)),
            )
        if self.eos_token_id is not None:
            _check_end_of_sequence(self, model)

    def check_canvas(self, model: SamplingModel, canvas: Canvas) -> None:
        """The base checks, then, with ``eos_token_id``, that no fixed
        position comes after a generated one in its row, then that the
        canvas is a whole number of blocks, that no fixed position lies in a
        later block than a free position of its row, and that the model may
        be sampled block by block (see the class).

        Raises:
            ValueError: If the canvas is not a whole number of blocks, a fixed
                position lies in a later block than a free one (with
                ``eos_token_id``: after a generated one), or as
                :meth:`Sampler.check_canvas`.
            IncompatibleComponentsError: If the model's objective requires no
                attention structure and the blocks are smaller than the
                canvas; or as :meth:`Sampler.check_canvas`.
        """
        super().check_canvas(model, canvas)
        if self.eos_token_id is not None:
            _check_prefix_canvas(self, canvas)
        if canvas.seq_len % self.block_size != 0:
            raise ValueError(
                f"the canvas of {canvas.seq_len} positions is not a whole number "
                f"of blocks of block_size {self.block_size}"
            )
        if canvas.prompt_mask is not None:
            _check_fixed_positions(canvas.prompt_mask, self.block_size)
        _check_objective(self, model, canvas.seq_len)

    def generate(
        self,
        model: SamplingModel,
        canvas: Canvas,
        *,
        generator: torch.Generator | None = None,
    ) -> SamplerOutput:
        fixed = (
            torch.zeros(
                canvas.batch_size,
                canvas.seq_len,
                dtype=torch.bool,
                device=canvas.device,
            )
            if canvas.prompt_mask is None
            else canvas.prompt_mask
        )
        run = _Run.start(self, model, fixed, self.time_grid)
        x = model.process.sample_prior(
            (canvas.batch_size, canvas.seq_len),
            device=canvas.device,
            generator=generator,
        )
        x = canvas.place(x)
        if self.eos_token_id is not None:
            return self._generate_ending(model, run, x, generator)
        if self.use_cache:
            return self._generate_cached(model, run, x, generator)
        for call in run.plan:
            state = run.state(x, call, generator)
            log_probs = predicted(model.predict(state), "log_probs")
            x = run.step(log_probs, x, call, generator)
        return SamplerOutput(tokens=x, nfe=len(run.plan))

    def _generate_cached(
        self,
        model: SamplingModel,
        run: "_Run",
        x: Tensor,
        generator: torch.Generator | None,
    ) -> SamplerOutput:
        """The loop with the cache: the same calls, each keeping the
        positions before its block (``commit_until = call.lo``) and reading
        its prediction from ``start``, the cache's length before it."""
        predicts = cast(_PredictsWithCache, model)
        cache = DynamicCache()
        start = 0
        for call in run.plan:
            state = run.state(x, call, generator)
            prediction = predicts.predict(state, cache=cache, commit_until=call.lo)
            x = run.step(predicted(prediction, "log_probs"), x, call, generator, start)
            start = call.lo
        return SamplerOutput(tokens=x, nfe=len(run.plan))

    def _generate_ending(
        self,
        model: SamplingModel,
        run: "_Run",
        x: Tensor,
        generator: torch.Generator | None,
    ) -> SamplerOutput:
        """The loop with the end-of-sequence rule: the calls of
        :meth:`generate` (or, with the cache, of :meth:`_generate_cached`),
        each followed by a reading of where the rows end, up to the call
        after which every row has ended."""
        eos, pad = self.eos_token_id, self.pad_token_id
        assert eos is not None and pad is not None  # checked when built
        cache = DynamicCache() if self.use_cache else None
        start = 0
        nfe = 0
        lengths: Tensor | None = None
        for call in run.plan:
            state = run.state(x, call, generator)
            if cache is None:
                log_probs = predicted(model.predict(state), "log_probs")
                x = run.step(log_probs, x, call, generator)
            else:
                prediction = cast(_PredictsWithCache, model).predict(
                    state, cache=cache, commit_until=call.lo
                )
                log_probs = predicted(prediction, "log_probs")
                x = run.step(log_probs, x, call, generator, start)
                start = call.lo
            nfe += 1
            ended, lengths = run.row_ends(x, eos)
            if bool(ended.all()):
                break
        if lengths is None:
            # No call planned (not reached: a canvas keeps a free position).
            _, lengths = run.row_ends(x, eos)
        return SamplerOutput(
            tokens=_pad_after(x, lengths, pad), nfe=nfe, lengths=lengths
        )

    def scheduler(self, model: SamplingModel) -> "BlockDiffusionScheduler":
        """The step form for ``model`` (see :class:`BlockDiffusionScheduler`).

        Raises:
            ValueError: With ``use_cache=True``: the step form does not take
                the cache.
        """
        if self.use_cache:
            raise ValueError(
                "the step form of BlockDiffusionSampler does not take the cache; "
                "use the sampler's own loop (sample) with use_cache=True, or "
                "use_cache=False for the step form"
            )
        self.check(model)
        return BlockDiffusionScheduler(self, model)


class _LinearSchedule:
    """``alpha(t) = 1 - t``, to check a grid at construction (the model's
    schedule is checked again when sampling starts)."""

    def alpha(self, t: Tensor) -> Tensor:
        return 1 - t


_LINEAR = cast(InterpolatingSchedule, _LinearSchedule())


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


def _check_objective(
    sampler: BlockDiffusionSampler, model: object, seq_len: int
) -> None:
    """Refuse blocks smaller than the canvas for a model whose current
    objective requires no attention structure (see
    :class:`BlockDiffusionSampler`)."""
    if requires_structure(model) or sampler.block_size >= seq_len:
        return
    name = type(getattr(model, "objective", None)).__name__
    raise IncompatibleComponentsError(
        f"the model's objective {name} requires no attention structure, so its "
        "network is not declared to have been trained under block-causal "
        f"attention, and blocks of block_size {sampler.block_size} on a canvas of "
        f"{seq_len} positions could sample from predictions it was not trained "
        f"to make. Use one block covering the canvas (block_size {seq_len}); or, "
        "if the network was trained under blocks, swap in an objective that "
        "requires the structure (model.swap(objective=BlockDiffusionObjective"
        "(block_size)))"
    )


_DATA_END_TOLERANCE = 1e-12
"""How far ``alpha(0)`` may be below 1 (float64) for first hitting."""


def _noise_end(schedule: InterpolatingSchedule, dtype: torch.dtype) -> Tensor:
    """The mask probability at ``t = 1``, ``1 - alpha(1)``, in ``dtype``,
    by ``one_minus_alpha`` (which a schedule may compute without the
    cancellation of the subtraction)."""
    return schedule.one_minus_alpha(torch.ones((), dtype=dtype))


def _check_hitting_schedule(
    schedule: InterpolatingSchedule, dtype: torch.dtype
) -> None:
    """Refuse a schedule under which first hitting's times are not defined:
    positions masked at ``t = 0`` (``alpha(0) < 1``), whose reveal would fall
    outside ``[0, 1]``, or no positive mask probability at ``t = 1`` as the
    run computes it (in ``dtype``)."""
    start = float(schedule.alpha(torch.zeros((), dtype=torch.float64)))
    name = type(schedule).__name__
    if abs(start - 1.0) > _DATA_END_TOLERANCE:
        raise IncompatibleComponentsError(
            f"{name} has alpha(0) = {start!r}, not 1: positions are masked at t = 0 "
            "with probability 1 - alpha(0), so a first-hitting reveal time below "
            "that mask probability would fall outside [0, 1]; first hitting needs "
            "alpha(0) = 1 (use reveal='ancestral' for this schedule)"
        )
    noise_end = float(_noise_end(schedule, dtype))
    if not noise_end > 0:
        raise IncompatibleComponentsError(
            f"{name} has a mask probability of {noise_end!r} at t = 1 in {dtype} "
            "(1 - alpha(1), by its one_minus_alpha): first hitting starts each "
            "block there, and needs a positive mask probability at the noise "
            "end. Use a schedule with a positive mask probability at t = 1, "
            "sampling_dtype='float64' if the value only rounds to 0 in float32, "
            "or reveal='ancestral'"
        )


def _check_fixed_positions(prompt_mask: Tensor, block_size: int) -> None:
    """Refuse a fixed position in a later block than a free position of its
    row: generation goes left to right over blocks, so an earlier block's
    calls cannot see it."""
    length = prompt_mask.shape[1]
    block = torch.arange(length, device=prompt_mask.device) // block_size
    free = ~prompt_mask
    first_free = torch.where(free, block, length).amin(dim=-1)  # [B]
    later = prompt_mask & (block[None] > first_free[:, None])
    if bool(later.any()):
        row, position = (int(v) for v in later.nonzero()[0])
        raise ValueError(
            f"row {row} fixes position {position} in a later block than its free "
            f"position(s) in block {int(first_free[row])}: the sampler generates "
            "the blocks left to right, and the calls of an earlier block see only "
            "that block and the ones before it, so it cannot condition on a token "
            "fixed later. Fix only positions in a row's first free block or "
            "before it"
        )


@dataclass(frozen=True)
class _Call:
    """One model call: the block ``lo .. hi - 1`` and the step ``k`` in it."""

    lo: int
    hi: int
    k: int


@dataclass
class _Run:
    """What one sampling run computes with, shared by the loop and the step
    form so that the two agree bit for bit."""

    sampler: BlockDiffusionSampler
    schedule: InterpolatingSchedule
    mask_token_id: int
    free: Tensor  # [B, L] bool, the positions to generate
    plan: list[_Call]
    times: Tensor | None  # the ancestral grid's times
    alphas: Tensor | None
    mask_prob: Tensor | None = None  # first hitting: each row's current one

    @classmethod
    def start(
        cls,
        sampler: BlockDiffusionSampler,
        model: SamplingModel,
        fixed: Tensor,
        time_grid: TimeGrid | None,
    ) -> "_Run":
        process = cast(HasMaskingSchedule, model.process)
        schedule, device = process.schedule, fixed.device
        size = sampler.block_size
        free = ~fixed
        times = alphas = None
        if sampler.reveal == "ancestral":
            assert time_grid is not None
            times, alphas = _ancestral_times(
                time_grid,
                "reveal",
                schedule,
                sampling_dtype(sampler.sampling_dtype),
                device,
            )
        plan: list[_Call] = []
        for lo in range(0, fixed.shape[1], size):
            hi = lo + size
            most = int(free[:, lo:hi].sum(-1).max()) if free.shape[0] else 0
            if most == 0:
                continue
            steps = most if times is None else len(times) - 1
            plan.extend(_Call(lo, hi, k) for k in range(steps))
        return cls(sampler, schedule, process.mask_token_id, free, plan, times, alphas)

    def block_time(
        self, x: Tensor, call: _Call, generator: torch.Generator | None
    ) -> Tensor:
        """The block's time of each row for the call, ``[B]``.

        Ancestral: the grid's time. First hitting: the next hitting time,
        drawn. At the block's first call every row's mask probability is the
        schedule's at ``t = 1``, ``1 - alpha(1)``; with ``n`` masked positions
        left in the row's block and mask probability ``m``, the next reveal is
        at mask probability ``m * u^(1/n)`` for one uniform ``u`` per row
        (rows with no masked position keep theirs), mapped to a time by the
        schedule's ``time_at_masked_fraction`` in ``sampling_dtype`` and
        rounded to float32.
        """
        if self.times is not None:
            return self.times[call.k].expand(x.shape[0])
        dtype = cast(torch.dtype, sampling_dtype(self.sampler.sampling_dtype))
        batch, device = x.shape[0], x.device
        if call.k == 0 or self.mask_prob is None:
            # The mask probability at t = 1, the most the schedule reaches.
            noise_end = _noise_end(self.schedule, dtype).to(device)
            self.mask_prob = noise_end.expand(batch).clone()
        masked = (x[:, call.lo : call.hi] == self.mask_token_id).sum(-1)
        u = torch.rand(batch, generator=generator, dtype=dtype, device=device)
        hit = self.mask_prob * u.pow(1 / masked.clamp(min=1).to(dtype))
        self.mask_prob = torch.where(masked > 0, hit, self.mask_prob)
        # The inverse in sampling_dtype, the time rounded to float32 for the
        # state.
        return self.schedule.time_at_masked_fraction(self.mask_prob).float()

    def state(
        self, x: Tensor, call: _Call, generator: torch.Generator | None
    ) -> DiffusionState:
        """The state of the call: the clean prefix and the block (first
        hitting draws the block's time here)."""
        batch, device = x.shape[0], x.device
        t_block = self.block_time(x, call, generator)
        t = torch.zeros(batch, call.hi, dtype=t_block.dtype, device=device)
        t[:, call.lo : call.hi] = t_block[:, None]
        return DiffusionState(
            x=x[:, : call.hi],
            t=t,
            attention_structure=block_causal_structure(
                call.hi, self.sampler.block_size, device=device
            ),
            position_ids=torch.arange(call.hi, device=device)[None],
        )

    def row_ends(
        self, x: Tensor, eos_token_id: int | Sequence[int]
    ) -> tuple[Tensor, Tensor]:
        """Where each row of ``x`` ends under the end-of-sequence rule: the
        committed positions are the generated ones that do not hold the mask
        token (a revealed token never changes). Reads ``x`` only."""
        committed = self.free & (x != self.mask_token_id)
        return eos_end(x, committed, self.free, eos_token_id)

    def step(
        self,
        log_probs: Tensor,
        x: Tensor,
        call: _Call,
        generator: torch.Generator | None,
        start: int = 0,
    ) -> Tensor:
        """The canvas after the call's reveal; ``log_probs`` hold the
        positions from ``start`` on (the cache's length before the call)."""
        dtype = cast(torch.dtype, sampling_dtype(self.sampler.sampling_dtype))
        top_p = self.sampler.top_p
        block = x[:, call.lo : call.hi]
        predicted_block = log_probs[:, call.lo - start : call.hi - start]
        if self.times is not None:
            assert self.alphas is not None
            if top_p is not None and top_p < 1:
                predicted_block = _nucleus(predicted_block.to(dtype), top_p)
            unmask_prob = _ancestral_unmask_probability(
                self.alphas, call.k, len(self.times) - 1, True, block
            )
            block = ancestral_step(
                predicted_block,
                block,
                unmask_prob,
                self.mask_token_id,
                generator=generator,
                dtype=dtype,
            )
        else:
            block = self._first_hitting(predicted_block, block, generator, dtype, top_p)
        out = x.clone()
        out[:, call.lo : call.hi] = block
        return out

    def _first_hitting(
        self,
        predicted_block: Tensor,
        block: Tensor,
        generator: torch.Generator | None,
        dtype: torch.dtype,
        top_p: float | None,
    ) -> Tensor:
        masked = block == self.mask_token_id
        u = torch.rand(
            block.shape, generator=generator, device=block.device, dtype=dtype
        )
        choice = torch.where(masked, u, -1.0).argmax(dim=-1)  # [B]
        active = masked.any(dim=-1)
        if not bool(active.any()):
            return block
        rows = torch.arange(block.shape[0], device=block.device)
        weights = predicted_block[rows, choice][active].to(dtype)
        if top_p is not None and top_p < 1:
            weights = _nucleus(weights, top_p)
        check_race_rows(
            weights, "BlockDiffusionSampler: the prediction at a masked position"
        )
        tokens = torch.zeros_like(choice)
        tokens[active] = sample_exponential_race(weights, generator=generator)
        position = torch.arange(block.shape[1], device=block.device)
        reveal = (position[None] == choice[:, None]) & active[:, None]
        return torch.where(reveal, tokens[:, None], block)


def _nucleus(log_probs: Tensor, top_p: float) -> Tensor:
    """``log_probs`` with the tokens outside the nucleus at ``-inf``."""
    keep = top_p_filter(log_probs, top_p) > torch.finfo(log_probs.dtype).min
    return log_probs.where(keep, -torch.inf)


class BlockDiffusionScheduler(BoundScheduler):
    """The step form of :class:`BlockDiffusionSampler`.

    ``set_timesteps`` needs ``fixed_positions`` (the generic loop passes
    them), from which it plans the calls. ``timesteps`` holds one nominal
    entry per call, not the model's time: for first hitting the time
    corresponding to the expected mask probability of the call's reveal,
    ``m_0 (n - k) / (n + 1)`` for the ``k``-th call of a block whose
    most-free row has ``n`` free positions (``m_0 = 1 - alpha(1)``; not the
    expected time, since the inverse is not linear in general), for the
    ancestral mode the grid's time. The entries do not
    increase within a block and start again at each block, so over a run
    they are non-increasing only block by block (the generic loop only
    iterates over them). ``num_inference_steps`` replaces the number of
    steps of an ancestral ``LinearTimeGrid``; first hitting takes none.

    ``model_state`` returns the call's state, the clean prefix and the block
    with the block-causal structure (shorter than the canvas); with first
    hitting it draws the call's hitting time from ``generator``. ``step``
    reveals in the block from the prediction of that state, and needs
    ``model_state`` to have been called for the same call (the generic loop
    calls it; ``RuntimeError`` otherwise). A custom loop calls
    ``model_state`` exactly once per step, with the same generator, before
    ``step`` (first hitting draws the call's hitting time there): a second
    ``model_state`` for the same step raises ``RuntimeError`` rather than
    drawing another time. ``step`` counts its calls: the ``k``-th call after
    ``set_timesteps`` is call ``k`` of the plan. ``model_state_fields``
    names the fields its states set beyond the tokens and the time
    (``attention_structure``, ``position_ids``).

    ``eos_token_id`` and ``pad_token_id`` are the sampler's (``None``
    without the end-of-sequence rule). With the rule, ``row_ends(sample)``
    returns where each row of ``sample`` ends, ``(ended, lengths)``, over
    the generated positions that do not hold the mask token; it reads the
    state only (no draw, no change of the run), and the generic loop calls
    it after each step and exits once every row has ended. The step form
    does not take the cache.
    """

    prediction = "log_probs"
    supports_prompt = True
    supports_padding = False
    requires_network = _REQUIRED_NETWORK
    model_state_fields = ("attention_structure", "position_ids")

    def __init__(self, sampler: BlockDiffusionSampler, model: SamplingModel) -> None:
        super().__init__(sampler, model)
        self.block_sampler = sampler
        self.eos_token_id = sampler.eos_token_id
        self.pad_token_id = sampler.pad_token_id
        self._run: _Run | None = None
        self._prepared = -1

    def row_ends(self, sample: Tensor) -> tuple[Tensor, Tensor]:
        """Where each row of ``sample`` ends (see the class).

        Raises:
            RuntimeError: Without the end-of-sequence rule, or before
                ``set_timesteps``.
        """
        if self.eos_token_id is None:
            raise RuntimeError(
                "row_ends needs the end-of-sequence rule; build the sampler with "
                "eos_token_id and pad_token_id"
            )
        if self._run is None:
            raise RuntimeError("call set_timesteps before row_ends")
        return self._run.row_ends(sample, self.eos_token_id)

    def set_timesteps(
        self,
        num_inference_steps: int | None = None,
        device: str | torch.device | None = None,
        *,
        fixed_positions: Tensor | None = None,
    ) -> None:
        model = self.begin()
        if fixed_positions is None:
            raise ValueError(
                "BlockDiffusionScheduler.set_timesteps needs fixed_positions, the "
                "[B, L] positions the prompt fixes, to plan its calls"
            )
        sampler = self.block_sampler
        grid = sampler.time_grid
        if sampler.reveal == "first_hitting":
            if num_inference_steps is not None:
                raise ValueError(
                    "first hitting takes no num_inference_steps: its calls are "
                    "set by the masked positions"
                )
        else:
            assert grid is not None
            grid = grid_with_steps(grid, num_inference_steps)
        fixed = fixed_positions.to(
            torch.device(device) if device is not None else fixed_positions.device
        )
        self._run = _Run.start(sampler, model, fixed, grid)
        run = self._run
        if run.times is not None:
            nominal = [float(run.times[call.k]) for call in run.plan]
        else:
            nominal = []
            noise_end = float(_noise_end(run.schedule, torch.float64))
            for call in run.plan:
                most = int(run.free[:, call.lo : call.hi].sum(-1).max())
                # The expected mask probability of the (k + 1)-th hit of
                # ``most`` hitting thresholds uniform on [0, noise_end] (their
                # order statistic); the entry is its time.
                fraction = torch.tensor([noise_end * (most - call.k) / (most + 1)])
                nominal.append(float(run.schedule.time_at_masked_fraction(fraction)))
        self.timesteps = torch.tensor(nominal, device=fixed.device)
        self._index = 0
        self._prepared = -1

    def _current(self) -> tuple[_Run, _Call]:
        if self._run is None:
            raise RuntimeError("call set_timesteps before model_state and step")
        return self._run, self._run.plan[self._index]

    def model_state(
        self,
        sample: Tensor,
        timestep: Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> DiffusionState:
        run, call = self._current()
        if self._prepared == self._index:
            raise RuntimeError(
                "BlockDiffusionScheduler.model_state was already called for this "
                "call; call it once per step, before step (with first hitting it "
                "draws the call's hitting time, and a second call would draw "
                "another)"
            )
        self._prepared = self._index
        return run.state(sample, call, generator)

    def step(
        self,
        model_output: Tensor,
        timestep: Tensor,
        sample: Tensor,
        *,
        generator: torch.Generator | None = None,
        return_dict: bool = True,
    ) -> StepOutput | tuple[Tensor]:
        run, call = self._current()
        if self._prepared != self._index:
            raise RuntimeError(
                "BlockDiffusionScheduler.step needs model_state for the same call "
                "first (it builds the call's state and, with first hitting, draws "
                "its time); the generic loop calls it"
            )
        self._index += 1
        return step_output(run.step(model_output, sample, call, generator), return_dict)
