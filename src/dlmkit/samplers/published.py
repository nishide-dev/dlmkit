"""Samplers that reproduce the generation routines of published models:
LLaDA's ``generate`` and Dream's ``diffusion_generate``.

Both run on absorbing diffusion and compute on the network's raw logits
(``Prediction.logits``, which the softmax parameterization provides) in the
network's dtype, as the routines do, so that on DLMKit's ports they give the
routines' tokens exactly (``docs/validation.md``). The step functions are in
:mod:`dlmkit.functional.remasking`. Neither excludes the mask token from the
tokens it chooses: a position whose chosen token is the mask token stays
masked, as in the routines. They need no guarantee of the parameterization
about the mask token, unlike ``ConfidenceUnmaskingSampler``.

Both take a prompt and its padding (``attention_mask``): padding is fixed,
not attended to and not generated, as the routines treat a left-padded batch
of prompts.
"""

import math
from typing import Literal, cast

import torch
from torch import Tensor

from dlmkit._validation import positive_int
from dlmkit.functional.remasking import (
    dream_confidence_step,
    dream_origin_step,
    dream_transfer_count,
    guided_logits,
    llada_step,
    transfer_counts,
    writable_positions,
)
from dlmkit.protocols import HasMaskingSchedule
from dlmkit.registry import register
from dlmkit.samplers.base import (
    Canvas,
    Sampler,
    SamplerOutput,
    SamplingModel,
    predicted,
)
from dlmkit.samplers.steps import BoundScheduler, StepOutput, step_output
from dlmkit.types import DiffusionState


def _nonnegative(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not (math.isfinite(number) and number >= 0):
        raise ValueError(f"{name} must be finite and at least 0, got {value!r}")
    return number


def _layout(
    free: Tensor, block_length: int | None, num_steps: int
) -> tuple[Tensor, int, int, int]:
    """The block of each position to generate (-1 for fixed positions), the
    block length, the number of blocks and the steps per block.

    Raises:
        ValueError: If the positions to generate are not a whole number of
            blocks, or the steps are not a whole number per block.
    """
    num_free = int(free[0].sum())
    length = num_free if block_length is None else block_length
    if num_free % length != 0:
        raise ValueError(
            f"the {num_free} positions to generate are not a whole number of blocks "
            f"of block_length {length}"
        )
    num_blocks = num_free // length
    if num_steps % num_blocks != 0:
        raise ValueError(
            f"num_steps {num_steps} is not a whole number of steps for each of the "
            f"{num_blocks} blocks"
        )
    rank = free.long().cumsum(-1) - 1
    block = torch.where(free, rank // length, -1)
    return block, length, num_blocks, num_steps // num_blocks


def _check_llada_canvas(
    canvas: Canvas, block_length: int | None, num_steps: int
) -> None:
    """The same number of free positions in every row, a whole number of
    blocks of them, and a whole number of steps per block.

    Raises:
        ValueError: If one of them does not hold.
    """
    num_free = canvas.num_free()
    free = torch.ones(1, num_free, dtype=torch.bool)
    _layout(free, block_length, num_steps)


def _free_positions(canvas: Canvas, like: Tensor) -> Tensor:
    """``[B, L]`` bool: the positions the canvas leaves to generate."""
    if canvas.prompt_mask is None:
        return torch.ones_like(like, dtype=torch.bool)
    return ~canvas.prompt_mask


def _check_fixed(fixed: Tensor | None, num_positions: int | None) -> Tensor | None:
    if fixed is None:
        return None
    if not isinstance(fixed, Tensor) or fixed.dtype != torch.bool or fixed.dim() != 2:
        raise TypeError("fixed_positions must be a [B, L] torch.bool tensor")
    if num_positions is not None and bool(((~fixed).sum(-1) != num_positions).any()):
        raise ValueError("fixed_positions leaves another number of positions free")
    return fixed


def _masked_time(model_process: HasMaskingSchedule, x: Tensor, free: Tensor) -> Tensor:
    """The model time of a state: the schedule's time at the state's fraction
    of masked positions among the positions to generate, ``[B]``."""
    masked = ((x == model_process.mask_token_id) & free).sum(-1)
    fraction = masked / free.sum(-1)
    return model_process.schedule.time_at_masked_fraction(fraction)


def _llada_state(
    x: Tensor,
    t: Tensor,
    attention_mask: Tensor | None,
    fixed: Tensor,
    mask_token_id: int,
    guided: bool,
) -> DiffusionState:
    """The state the model is called on: with guidance, the batch followed by
    its copy with every fixed position masked (the unconditional input)."""
    if not guided:
        return DiffusionState(x=x, t=t, attention_mask=attention_mask)
    unconditional = x.masked_fill(fixed, mask_token_id)
    return DiffusionState(
        x=torch.cat([x, unconditional]),
        t=torch.cat([t, t]),
        attention_mask=(
            None if attention_mask is None else torch.cat([attention_mask] * 2)
        ),
    )


def _llada_logits(logits: Tensor, cfg_scale: float) -> Tensor:
    if cfg_scale <= 0:
        return logits
    conditional, unconditional = torch.chunk(logits, 2, dim=0)
    return guided_logits(conditional, unconditional, cfg_scale)


@register("llada_sampler")
class LLaDASampler(Sampler):
    """LLaDA's generation (Nie et al., 2025), as its published routine
    ``generate`` does it.

    The positions to generate are split into blocks of ``block_length``
    (the whole generation by default; shorter blocks are LLaDA's
    semi-autoregressive remasking), filled in order. Each block gets
    ``num_steps / number of blocks`` steps, and its masked positions are
    split over them: ``n // steps`` per step and one more in the first
    ``n % steps`` steps (:func:`~dlmkit.functional.remasking.transfer_counts`,
    counted at the start of the block). Each step calls the model once, takes
    at every position the argmax of the logits with Gumbel noise at
    ``temperature`` (in float64), and reveals the masked positions of the
    current block (or earlier ones still masked) with the highest confidence
    (:func:`~dlmkit.functional.remasking.llada_step`): the probability of
    the chosen token under the softmax of the logits in their dtype
    (``"low_confidence"``) or a uniform draw (``"random"``).

    With ``cfg_scale`` above 0 (classifier-free guidance), each step calls
    the model once on the batch followed by its copy with every prompt
    position masked, and combines the two logits as ``u + (scale + 1)(c -
    u)``. The number of model calls stays ``num_steps``.

    The model time of each call is the schedule's time at the state's
    fraction of masked positions among those to generate (the published
    network has no time input). A prompt must leave the same number of
    positions to generate in every sequence (a left-padded batch of prompts
    does).

    The routine's options that change the logits of particular tokens
    (``logits_eos_inf``, ``confidence_eos_eot_inf``, the end-of-thinking
    boost) are not reproduced.

    Mask tokens can remain in the output, as in the routine: a position
    whose chosen token is the mask token stays masked. The output's
    ``num_masked`` counts them per sequence. Positions are told fixed or
    free by position (``fixed_by_position``), so padding may hold the mask
    token's id; it is neither generated nor counted.

    The defaults reproduce the routine's defaults (``steps=128``, one block,
    temperature 0, low-confidence remasking, no guidance), which the
    published routine's tokens were checked against. They are not a
    recommendation of the settings that give the best samples.

    Args:
        num_steps: Number of steps (model calls); a multiple of the number of
            blocks. The routine's default is 128.
        block_length: Length of each block, dividing the number of positions
            to generate; ``None`` for one block.
        temperature: Sampling temperature, 0 for the argmax.
        remasking: ``"low_confidence"`` or ``"random"``.
        cfg_scale: Classifier-free guidance scale, 0 for none: the logits
            are ``u + (cfg_scale + 1)(c - u)`` for the conditional ``c`` and
            unconditional ``u`` logits. Not interchangeable with
            ``ELFSampler``'s ``guidance_scale``, a learned input of ELF's
            network.

    Raises:
        TypeError, ValueError: For an option out of range; when sampling
            starts, for blocks or steps that do not divide.
    """

    requires = (HasMaskingSchedule,)
    requires_prediction = ("logits",)
    supports_prompt = True
    supports_padding = True
    fixed_by_position = True

    def __init__(
        self,
        num_steps: int = 128,
        *,
        block_length: int | None = None,
        temperature: float = 0.0,
        remasking: Literal["low_confidence", "random"] = "low_confidence",
        cfg_scale: float = 0.0,
    ) -> None:
        self.num_steps = positive_int("num_steps", num_steps)
        self.block_length = (
            None if block_length is None else positive_int("block_length", block_length)
        )
        self.temperature = _nonnegative("temperature", temperature)
        if remasking not in ("low_confidence", "random"):
            raise ValueError(
                f"remasking must be 'low_confidence' or 'random', got {remasking!r}"
            )
        self.remasking: Literal["low_confidence", "random"] = remasking
        self.cfg_scale = _nonnegative("cfg_scale", cfg_scale)

    def check_canvas(self, model: SamplingModel, canvas: Canvas) -> None:
        """The base checks, then LLaDA's layout: the same number of positions
        to generate in every row, a whole number of blocks of
        ``block_length`` of them, and a whole number of steps per block.

        Raises:
            ValueError: If the layout does not divide, or as
                :meth:`Sampler.check_canvas`.
            IncompatibleComponentsError: As :meth:`Sampler.check_canvas`.
        """
        super().check_canvas(model, canvas)
        _check_llada_canvas(canvas, self.block_length, self.num_steps)

    def generate(
        self,
        model: SamplingModel,
        canvas: Canvas,
        *,
        generator: torch.Generator | None = None,
    ) -> SamplerOutput:
        process = cast(HasMaskingSchedule, model.process)
        mask_token_id = process.mask_token_id
        x = canvas.place(
            model.process.sample_prior(
                (canvas.batch_size, canvas.seq_len),
                device=canvas.device,
                generator=generator,
            )
        )
        free = _free_positions(canvas, x)
        fixed = ~free
        block, _, num_blocks, per_block = _layout(
            free, self.block_length, self.num_steps
        )
        guided = self.cfg_scale > 0
        for b in range(num_blocks):
            in_block = writable_positions(x, mask_token_id, free) & (block == b)
            counts = transfer_counts(in_block.sum(-1), per_block)
            beyond = block > b
            for i in range(per_block):
                state = _llada_state(
                    x,
                    _masked_time(process, x, free),
                    canvas.attention_mask,
                    fixed,
                    mask_token_id,
                    guided,
                )
                logits = predicted(model.predict(state), "logits")
                x = llada_step(
                    _llada_logits(logits, self.cfg_scale),
                    x,
                    counts[:, i],
                    beyond,
                    mask_token_id,
                    free=free,
                    temperature=self.temperature,
                    remasking=self.remasking,
                    generator=generator,
                )
        return SamplerOutput(
            tokens=x,
            nfe=self.num_steps,
            num_masked=writable_positions(x, mask_token_id, free).sum(-1),
        )

    def scheduler(self, model: SamplingModel) -> "LLaDAScheduler":
        """The step form for ``model`` (see :class:`LLaDAScheduler`)."""
        self.check(model)
        return LLaDAScheduler(self, model)


class LLaDAScheduler(BoundScheduler):
    """The step form of :class:`LLaDASampler`.

    ``set_timesteps`` takes the number of positions to generate
    (``num_positions``) and the fixed positions (``fixed_positions``, the
    prompt and its padding; the generic loop passes both); ``timesteps``
    are the model times of the planned masked fractions. Without
    ``fixed_positions``, the first ``model_state`` call takes the positions
    that do not hold the mask token as fixed. ``model_state`` builds the
    model's state as the sampler does (doubled with guidance).
    """

    prediction = "logits"
    supports_prompt = True
    supports_padding = True
    fixed_by_position = True

    def __init__(self, sampler: LLaDASampler, model: SamplingModel) -> None:
        super().__init__(sampler, model)
        self.settings = sampler
        self._num_steps = sampler.num_steps
        self._fixed = torch.empty(0, dtype=torch.bool)
        self._given_fixed: Tensor | None = None
        self._block = torch.empty(0, dtype=torch.long)
        self._counts = torch.empty(0, dtype=torch.long)
        self._per_block = 1

    def check_canvas(
        self,
        model: SamplingModel,
        canvas: Canvas,
        *,
        num_inference_steps: int | None = None,
    ) -> None:
        """The sampler's checks of :meth:`LLaDASampler.check_canvas`, with
        ``num_inference_steps`` (the generic loop's) in place of the
        sampler's number of steps when given."""
        Sampler.check_canvas(self.settings, model, canvas)
        steps = (
            self.settings.num_steps
            if num_inference_steps is None
            else positive_int("num_inference_steps", num_inference_steps)
        )
        _check_llada_canvas(canvas, self.settings.block_length, steps)

    def set_timesteps(
        self,
        num_inference_steps: int | None = None,
        device: str | torch.device | None = None,
        *,
        num_positions: int | None = None,
        fixed_positions: Tensor | None = None,
    ) -> None:
        if num_positions is None:
            raise ValueError(
                "LLaDAScheduler.set_timesteps needs num_positions, the number of "
                "positions to generate in each sequence"
            )
        self._given_fixed = _check_fixed(fixed_positions, num_positions)
        self.process = cast(HasMaskingSchedule, self.begin().process)
        steps = (
            self.settings.num_steps
            if num_inference_steps is None
            else (num_inference_steps)
        )
        self._num_steps = positive_int("num_steps", steps)
        free = torch.ones(
            1, positive_int("num_positions", num_positions), dtype=torch.bool
        )
        _, length, num_blocks, per_block = _layout(
            free, self.settings.block_length, self._num_steps
        )
        planned = torch.cat(
            [
                transfer_counts(torch.tensor([length]), per_block)[0]
                for _ in range(num_blocks)
            ]
        )
        masked = num_positions - torch.cat([torch.zeros(1), planned.cumsum(0)[:-1]])
        device = torch.device("cpu" if device is None else device)
        self.timesteps = self.process.schedule.time_at_masked_fraction(
            (masked / num_positions).to(device)
        )
        self._per_block = per_block
        self._index = 0

    def model_state(
        self,
        sample: Tensor,
        timestep: Tensor,
        *,
        generator: torch.Generator | None = None,
        attention_mask: Tensor | None = None,
    ) -> DiffusionState:
        mask_token_id = self.process.mask_token_id
        if self._index == 0:
            self._fixed = (
                sample != mask_token_id
                if self._given_fixed is None
                else self._given_fixed.to(sample.device)
            )
            self._block, _, _, _ = _layout(
                ~self._fixed, self.settings.block_length, self._num_steps
            )
        free = ~self._fixed
        return _llada_state(
            sample,
            _masked_time(self.process, sample, free),
            attention_mask,
            self._fixed,
            mask_token_id,
            self.settings.cfg_scale > 0,
        )

    def step(
        self,
        model_output: Tensor,
        timestep: Tensor,
        sample: Tensor,
        *,
        generator: torch.Generator | None = None,
        return_dict: bool = True,
    ) -> StepOutput | tuple[Tensor]:
        i = self._index
        self._index += 1
        mask_token_id = self.process.mask_token_id
        b, j = divmod(i, self._per_block)
        free = ~self._fixed
        if j == 0:
            in_block = writable_positions(sample, mask_token_id, free) & (
                self._block == b
            )
            self._counts = transfer_counts(in_block.sum(-1), self._per_block)
        x = llada_step(
            _llada_logits(model_output, self.settings.cfg_scale),
            sample,
            self._counts[:, j],
            self._block > b,
            mask_token_id,
            free=free,
            temperature=self.settings.temperature,
            remasking=self.settings.remasking,
            generator=generator,
        )
        return step_output(x, return_dict)

    def remaining_masks(self, sample: Tensor) -> Tensor:
        """The mask tokens left at free positions of each sequence, ``[B]``."""
        free = ~self._fixed.to(sample.device)
        return writable_positions(sample, self.process.mask_token_id, free).sum(-1)


_DREAM_ALGORITHMS = ("origin", "maskgit_plus", "topk_margin", "entropy")


@register("dream_sampler")
class DreamSampler(Sampler):
    """Dream's generation (Ye et al., 2025), as its published routine
    ``diffusion_generate`` does it.

    The steps run over the times ``linspace(1, eps, num_steps + 1)``; each
    calls the model once (at the step's first time) and, by ``algorithm``:

    - ``"origin"``: ancestral sampling of masked diffusion with ``alpha(t) =
      1 - t``. Each masked position is unmasked with probability ``1 - s /
      t`` (1 in the last step) and takes a token drawn from the filtered
      distribution
      (:func:`~dlmkit.functional.remasking.dream_origin_step`). This is the
      algorithm of ``MaskedAncestralSampler`` with that schedule, the grid
      above and ``final_step="reveal"``, but the tokens are drawn as the
      routine draws them (temperature, top-p, top-k, a softmax in the
      logits' dtype), so the two do not give the same tokens.
    - ``"maskgit_plus"``, ``"topk_margin"``, ``"entropy"``: every masked
      position gets a token and a confidence (its probability, the margin of
      the two largest probabilities, or the negative entropy), and each
      sequence reveals ``int(m (1 - s / t))`` positions (all in the last
      step), ``m`` the mean number of masked positions per sequence: the
      most confident, or with ``algorithm_temperature`` above 0 a draw by
      the softmax of the confidences
      (:func:`~dlmkit.functional.remasking.dream_confidence_step`).

    Tokens are drawn by :func:`~dlmkit.functional.remasking.dream_tokens`
    (temperature, then top-p, then top-k; at a temperature above 0 the
    routine falls back to the most probable tokens of the step whenever its
    categorical draw rejects the probabilities, which happens occasionally
    in bfloat16).

    The defaults are what ``diffusion_generate`` uses when it is given no
    generation configuration (as the publishers' examples call it): the
    routine builds one from the model's configuration, which under
    transformers 4.46.2 carries transformers' old generation defaults
    ``temperature=1.0``, ``top_k=50`` and ``top_p=1.0`` (no effect) besides
    its own ``steps=512``, ``eps=1e-3`` and ``alg="origin"``. Its own
    ``generation_config.json`` says ``top_k: null``, which the routine does
    not read. The defaults reproduce that effective configuration under the
    publishers' pinned transformers, which the published routine's tokens
    were checked against; they are not a recommendation of the settings
    that give the best samples.

    Mask tokens can remain in the output, as in the routine: a position
    whose chosen token is the mask token stays masked. The output's
    ``num_masked`` counts them per sequence. Positions are told fixed or
    free by position (``fixed_by_position``), so padding may hold the mask
    token's id; it is neither generated nor counted. Where the confidence
    algorithms' common count exceeds the masked positions a sequence has
    left (prompts of different lengths on a full canvas, or a chosen mask
    token), that sequence reveals what it has
    (:func:`~dlmkit.functional.remasking.dream_confidence_step`), where the
    routine would overwrite fixed positions with the mask token.

    The model's output at a position must be its prediction for that
    position (DLMKit's Dream port shifts the published network's output).

    Args:
        num_steps: Number of steps (model calls).
        eps: The last time of the grid, in ``(0, 1)``.
        algorithm: ``"origin"``, ``"maskgit_plus"``, ``"topk_margin"`` or
            ``"entropy"``.
        temperature: Sampling temperature, 0 for the most probable token.
        top_p: Nucleus filtering; ``None`` (or 1) for none.
        top_k: Keep the ``top_k`` largest logits; ``None`` for all.
        algorithm_temperature: For the confidence algorithms, draw the
            positions to reveal with this temperature instead of taking the
            most confident; ``None`` or 0 to take the most confident.

    Raises:
        TypeError, ValueError: For an option out of range.
    """

    requires = (HasMaskingSchedule,)
    requires_prediction = ("logits",)
    supports_prompt = True
    supports_padding = True
    fixed_by_position = True

    def __init__(
        self,
        num_steps: int = 512,
        *,
        eps: float = 1e-3,
        algorithm: Literal["origin", "maskgit_plus", "topk_margin", "entropy"] = (
            "origin"
        ),
        temperature: float = 1.0,
        top_p: float | None = None,
        top_k: int | None = 50,
        algorithm_temperature: float | None = None,
    ) -> None:
        self.num_steps = positive_int("num_steps", num_steps)
        eps_value = _nonnegative("eps", eps)
        if not 0 < eps_value < 1:
            raise ValueError(f"eps must be in (0, 1), got {eps!r}")
        self.eps = eps_value
        if algorithm not in _DREAM_ALGORITHMS:
            raise ValueError(
                f"algorithm must be one of {_DREAM_ALGORITHMS}, got {algorithm!r}"
            )
        self.algorithm: Literal["origin", "maskgit_plus", "topk_margin", "entropy"] = (
            algorithm
        )
        self.temperature = _nonnegative("temperature", temperature)
        if top_p is not None:
            top_p = _nonnegative("top_p", top_p)
            if not 0 < top_p <= 1:
                raise ValueError(f"top_p must be in (0, 1], got {top_p!r}")
        self.top_p = top_p
        self.top_k = None if top_k is None else positive_int("top_k", top_k)
        self.algorithm_temperature = (
            None
            if algorithm_temperature is None
            else _nonnegative("algorithm_temperature", algorithm_temperature)
        )

    def _times(self, num_steps: int, device: torch.device) -> Tensor:
        """The grid ``linspace(1, eps, num_steps + 1)`` in float32."""
        return torch.linspace(
            1, self.eps, num_steps + 1, device=device, dtype=torch.float32
        )

    def _advance(
        self,
        logits: Tensor,
        x: Tensor,
        t: Tensor,
        s: Tensor,
        last: bool,
        mask_token_id: int,
        free: Tensor | None,
        generator: torch.Generator | None,
    ) -> Tensor:
        """One step from time ``t`` to ``s`` (shared by both forms)."""
        if self.algorithm == "origin":
            return dream_origin_step(
                logits,
                x,
                1 if last else 1 - s / t,
                mask_token_id,
                free=free,
                temperature=self.temperature,
                top_p=self.top_p,
                top_k=self.top_k,
                generator=generator,
            )
        count = dream_transfer_count(x, mask_token_id, t, s, last, free=free)
        return dream_confidence_step(
            logits,
            x,
            count,
            mask_token_id,
            free=free,
            confidence=self.algorithm,
            temperature=self.temperature,
            top_p=self.top_p,
            top_k=self.top_k,
            algorithm_temperature=self.algorithm_temperature,
            generator=generator,
        )

    def generate(
        self,
        model: SamplingModel,
        canvas: Canvas,
        *,
        generator: torch.Generator | None = None,
    ) -> SamplerOutput:
        mask_token_id = cast(HasMaskingSchedule, model.process).mask_token_id
        x = canvas.place(
            model.process.sample_prior(
                (canvas.batch_size, canvas.seq_len),
                device=canvas.device,
                generator=generator,
            )
        )
        free = _free_positions(canvas, x)
        times = self._times(self.num_steps, canvas.device)
        for i in range(self.num_steps):
            state = DiffusionState(
                x=x,
                t=times[i].expand(canvas.batch_size),
                attention_mask=canvas.attention_mask,
            )
            logits = predicted(model.predict(state), "logits")
            x = self._advance(
                logits,
                x,
                times[i],
                times[i + 1],
                i == self.num_steps - 1,
                mask_token_id,
                free,
                generator,
            )
        return SamplerOutput(
            tokens=x,
            nfe=self.num_steps,
            num_masked=writable_positions(x, mask_token_id, free).sum(-1),
        )

    def scheduler(self, model: SamplingModel) -> "DreamScheduler":
        """The step form for ``model`` (see :class:`DreamScheduler`)."""
        self.check(model)
        return DreamScheduler(self, model)


class DreamScheduler(BoundScheduler):
    """The step form of :class:`DreamSampler`: ``timesteps`` are the grid's
    times but the last; ``set_timesteps(n)`` replaces the number of steps and
    takes the fixed positions (``fixed_positions``, the prompt and its
    padding; the generic loop passes them). Without them, the first step
    takes the positions that do not hold the mask token as fixed."""

    prediction = "logits"
    supports_prompt = True
    supports_padding = True
    fixed_by_position = True

    def __init__(self, sampler: DreamSampler, model: SamplingModel) -> None:
        super().__init__(sampler, model)
        self.settings = sampler
        self._times = torch.empty(0)
        self._given_fixed: Tensor | None = None
        self._free = torch.empty(0, dtype=torch.bool)

    def set_timesteps(
        self,
        num_inference_steps: int | None = None,
        device: str | torch.device | None = None,
        *,
        fixed_positions: Tensor | None = None,
    ) -> None:
        model = self.begin()
        self._given_fixed = _check_fixed(fixed_positions, None)
        self.mask_token_id = cast(HasMaskingSchedule, model.process).mask_token_id
        steps = (
            self.settings.num_steps
            if num_inference_steps is None
            else (positive_int("num_inference_steps", num_inference_steps))
        )
        self._times = self.settings._times(
            steps, torch.device("cpu" if device is None else device)
        )
        self.timesteps = self._times[:-1]
        self._index = 0

    def step(
        self,
        model_output: Tensor,
        timestep: Tensor,
        sample: Tensor,
        *,
        generator: torch.Generator | None = None,
        return_dict: bool = True,
    ) -> StepOutput | tuple[Tensor]:
        i = self._index
        self._index += 1
        if i == 0:
            self._free = (
                sample == self.mask_token_id
                if self._given_fixed is None
                else ~self._given_fixed.to(sample.device)
            )
        last = i == len(self.timesteps) - 1
        x = self.settings._advance(
            model_output,
            sample,
            self._times[i],
            self._times[i + 1],
            last,
            self.mask_token_id,
            self._free,
            generator,
        )
        return step_output(x, return_dict)

    def remaining_masks(self, sample: Tensor) -> Tensor:
        """The mask tokens left at free positions of each sequence, ``[B]``."""
        return writable_positions(sample, self.mask_token_id, self._free).sum(-1)
