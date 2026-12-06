"""The block-diffusion sampler (BD3-LM; Arriola et al., 2025), without a cache."""

import operator
from dataclasses import dataclass
from typing import Literal, cast

import torch
from torch import Tensor

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional._categorical import check_race_rows, sample_exponential_race
from dlmkit.functional.block import block_causal_structure
from dlmkit.functional.masked import ancestral_step
from dlmkit.functional.remasking import top_p_filter
from dlmkit.protocols import HasMaskingSchedule, requires_structure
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
    predicted,
)
from dlmkit.samplers.masked import _ancestral_times, _ancestral_unmask_probability
from dlmkit.samplers.steps import BoundScheduler, StepOutput, step_output
from dlmkit.schedules.interpolating import InterpolatingSchedule
from dlmkit.schedules.time_grids import TimeGrid
from dlmkit.types import DiffusionState

_REQUIRED_NETWORK = ("attention_structure", "position_ids", "positionwise_time")


@register("block_diffusion")
class BlockDiffusionSampler(Sampler):
    """Block-by-block sampling of a block-diffusion model, without a cache.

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
    of the block's positions is used; nothing is cached between calls, so a
    call processes ``hi`` positions (Sec. 3.2 of the paper describes a
    key-value cache, which this sampler does not implement).

    A block whose positions are all fixed (prompt) is skipped without a
    call. Within a block, ``reveal`` chooses how masked positions are
    revealed:

    - ``"first_hitting"`` (the default): each call reveals one masked
      position per row, chosen uniformly among the row's masked positions of
      the block, and draws its token from the prediction at that position.
      This is the first-hitting form of the reverse process (the paper's
      Suppl. C.5, after Zheng et al., 2024): with a reverse step of masked
      diffusion that unmasks positions independently, the next position to
      be revealed is uniform among the masked ones whatever the schedule, and
      the times at which they are revealed matter only to a network that
      reads the time. The block's time given to the network is
      ``schedule.time_at_masked_fraction(m)`` for the row's fraction ``m`` of
      masked positions among the block's free positions; it is computed, not
      drawn. A block takes as many calls as its row with the most free
      positions has; a row with no masked position left in the block is
      left unchanged by the remaining calls. With exact predictions the
      output follows the model's distribution exactly (an any-order
      autoregressive sampler within each block, the blocks in order).
    - ``"ancestral"``: the steps of ``MaskedAncestralSampler`` with
      ``final_step="reveal"`` over ``time_grid``, restricted to the block:
      at grid time ``t_i`` each masked position of the block is unmasked
      with probability ``(alpha(t_{i+1}) - alpha(t_i)) / (1 - alpha(t_i))``
      and the last step reveals every position still masked. Each block with
      a free position takes the grid's number of steps, one call each (the
      prediction is not reused when the block did not change). With one
      block covering the canvas, no nucleus and the same ``sampling_dtype``,
      the draws are those of ``MaskedAncestralSampler(time_grid,
      sampling_dtype=...)``.

    ``top_p`` (``None`` or 1: none) filters each prediction with
    :func:`dlmkit.functional.remasking.top_p_filter` before the draw: a
    token is kept when the probability of the more probable tokens is at
    most ``top_p``, so the kept set is the smallest whose probability
    reaches ``top_p``.

    Every draw comes from ``generator``, in ``sampling_dtype``: per
    first-hitting call, one uniform per position of the block (the masked
    position with the largest uniform is the one revealed), then the token
    of each row that has a masked position, by
    :func:`dlmkit.functional.sample_exponential_race`; per ancestral step,
    the draws of :func:`dlmkit.functional.masked.ancestral_step`.

    The defaults (first hitting, no nucleus, float64 draws) follow the
    sampling configuration of the paper's released code; the draws differ
    (they come from ``generator``, not from global random states), and the
    released code's options for variable lengths, stopping on an EOS token
    or a low entropy and a sliding window longer than the network's context
    are not implemented. The paper's Table 7 used nucleus sampling with
    ``p = 0.9``, ``T = 5000`` steps per block with first hitting and 64-bit
    Gumbel draws, variable-length generation with those stopping rules, and
    300 samples of lengths 1024 and 2048; that configuration is not a
    default here.

    Prompts and fixed positions are kept: their positions are clean from the
    start, are never masked, and the model sees them as clean context; a
    prompt that ends inside a block leaves its positions clean inside the
    noisy block, as context positions are in training. The released models
    were sampled with ``<|endoftext|>`` (50256) fixed at position 0; pass it
    as a one-token prompt to do the same. Padding is not taken (the models
    were trained on packed rows, and padding before a row's text would move
    its block boundaries).

    The sampler requires ``"attention_structure"``, ``"position_ids"`` and
    ``"positionwise_time"`` of the network. When sampling starts it also
    refuses (``IncompatibleComponentsError``) a model whose objective
    requires no attention structure (such as ``MDLMObjective``) unless one
    block covers the canvas (``block_size == L``, where the structure
    allows every position and the calls are those of a whole-canvas
    sampler): such a network was not trained under block-causal attention.
    It refuses a ``BlockDiffusionObjective`` of another ``block_size``.

    Args:
        block_size: Positions per block.
        reveal: ``"first_hitting"`` or ``"ancestral"``.
        time_grid: The grid of ``"ancestral"`` (required there, refused with
            ``"first_hitting"``), as for ``MaskedAncestralSampler``.
        top_p: Nucleus filtering, in ``(0, 1]``; ``None`` or 1 for none.
        sampling_dtype: ``"float32"`` or ``"float64"`` (or the torch
            dtypes); kept as the name.

    Raises:
        TypeError: If ``time_grid`` is not a ``TimeGrid``.
        ValueError: If ``block_size`` is below 1, ``reveal`` is not one of
            the two modes, ``time_grid`` is missing for ``"ancestral"`` or
            given for ``"first_hitting"``, ``top_p`` is outside ``(0, 1]``,
            or ``sampling_dtype`` is not one of the two dtypes.
    """

    requires = (HasMaskingSchedule,)
    requires_prediction = ("log_probs",)
    requires_network = _REQUIRED_NETWORK
    supports_prompt = True
    supports_padding = False

    def __init__(
        self,
        block_size: int,
        *,
        reveal: Literal["first_hitting", "ancestral"] = "first_hitting",
        time_grid: TimeGrid | None = None,
        top_p: float | None = None,
        sampling_dtype: str | torch.dtype = "float64",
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

    def check_canvas(self, model: SamplingModel, canvas: Canvas) -> None:
        """The base checks, then that the canvas is a whole number of blocks
        and that the model's objective may be sampled block by block with
        this block size (see the class).

        Raises:
            ValueError: If the canvas is not a whole number of blocks, or as
                :meth:`Sampler.check_canvas`.
            IncompatibleComponentsError: If the model's objective requires no
                attention structure and the blocks are smaller than the
                canvas, or it is a ``BlockDiffusionObjective`` of another
                block size; or as :meth:`Sampler.check_canvas`.
        """
        super().check_canvas(model, canvas)
        if canvas.seq_len % self.block_size != 0:
            raise ValueError(
                f"the canvas of {canvas.seq_len} positions is not a whole number "
                f"of blocks of block_size {self.block_size}"
            )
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
        for call in run.plan:
            log_probs = predicted(model.predict(run.state(x, call)), "log_probs")
            x = run.step(log_probs, x, call, generator)
        return SamplerOutput(tokens=x, nfe=len(run.plan))

    def scheduler(self, model: SamplingModel) -> "BlockDiffusionScheduler":
        """The step form for ``model`` (see :class:`BlockDiffusionScheduler`)."""
        self.check(model)
        return BlockDiffusionScheduler(self, model)


class _LinearSchedule:
    """``alpha(t) = 1 - t``, to check a grid at construction (the model's
    schedule is checked again when sampling starts)."""

    def alpha(self, t: Tensor) -> Tensor:
        return 1 - t


_LINEAR = cast(InterpolatingSchedule, _LinearSchedule())


def _check_objective(
    sampler: BlockDiffusionSampler, model: object, seq_len: int
) -> None:
    """Refuse an objective whose network was not trained under blocks of this
    size (see :class:`BlockDiffusionSampler`)."""
    from dlmkit.objectives.block_diffusion import BlockDiffusionObjective

    objective = getattr(model, "objective", None)
    name = type(objective).__name__
    if not requires_structure(model):
        if sampler.block_size < seq_len:
            raise IncompatibleComponentsError(
                f"the model's objective {name} requires no attention structure, so "
                "its network was not trained under block-causal attention, and "
                f"blocks of block_size {sampler.block_size} on a canvas of "
                f"{seq_len} positions would sample from predictions it was not "
                "trained to make. Use one block covering the canvas "
                f"(block_size {seq_len}) or a model trained by block diffusion"
            )
        return
    if (
        isinstance(objective, BlockDiffusionObjective)
        and objective.block_size != sampler.block_size
    ):
        raise IncompatibleComponentsError(
            f"the model's BlockDiffusionObjective trains with block_size "
            f"{objective.block_size}, but the sampler has block_size "
            f"{sampler.block_size}; its network was not trained under blocks of "
            "that size"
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

    def block_time(self, x: Tensor, call: _Call) -> Tensor:
        """The block's time of each row, ``[B]``."""
        if self.times is not None:
            return self.times[call.k].expand(x.shape[0])
        free = self.free[:, call.lo : call.hi].sum(-1)
        masked = (x[:, call.lo : call.hi] == self.mask_token_id).sum(-1)
        fraction = masked / free.clamp(min=1)
        return self.schedule.time_at_masked_fraction(fraction.float())

    def state(self, x: Tensor, call: _Call) -> DiffusionState:
        """The state of the call: the clean prefix and the block."""
        batch, device = x.shape[0], x.device
        t_block = self.block_time(x, call)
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

    def step(
        self,
        log_probs: Tensor,
        x: Tensor,
        call: _Call,
        generator: torch.Generator | None,
    ) -> Tensor:
        """The canvas after the call's reveal."""
        dtype = cast(torch.dtype, sampling_dtype(self.sampler.sampling_dtype))
        top_p = self.sampler.top_p
        block = x[:, call.lo : call.hi]
        predicted_block = log_probs[:, call.lo : call.hi]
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
    them), from which it plans the calls: ``timesteps`` holds one entry per
    call, the block's time of the most masked row for first hitting and the
    grid's time for the ancestral mode (the model's state, and its times,
    come from ``model_state``). ``num_inference_steps`` replaces the number
    of steps of an ancestral ``LinearTimeGrid``; first hitting takes none.
    ``model_state`` returns the call's state, the clean prefix and the block
    with the block-causal structure (shorter than the canvas), and ``step``
    reveals in the block from the prediction of that state. ``step`` counts
    its calls: the ``k``-th call after ``set_timesteps`` is call ``k`` of
    the plan.
    """

    prediction = "log_probs"
    supports_prompt = True
    supports_padding = False
    requires_network = _REQUIRED_NETWORK

    def __init__(self, sampler: BlockDiffusionSampler, model: SamplingModel) -> None:
        super().__init__(sampler, model)
        self.block_sampler = sampler
        self._run: _Run | None = None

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
            for call in run.plan:
                most = int(run.free[:, call.lo : call.hi].sum(-1).max())
                fraction = torch.tensor([(most - call.k) / most])
                nominal.append(float(run.schedule.time_at_masked_fraction(fraction)))
        self.timesteps = torch.tensor(nominal, device=fixed.device)
        self._index = 0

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
        return run.state(sample, call)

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
        self._index += 1
        return step_output(run.step(model_output, sample, call, generator), return_dict)
