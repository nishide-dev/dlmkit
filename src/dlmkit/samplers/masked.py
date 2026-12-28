"""Samplers of masked (absorbing-state) diffusion, such as MDLM.

Both work on any model whose process satisfies ``HasMaskingSchedule`` and
whose parameterization provides ``log_probs``, under any masking schedule whose
``alpha`` is continuous and non-increasing. Both take a prompt: its positions
are clean from the start and are never masked, so no step changes them, and
the model sees them as context, as in training.
"""

from typing import Literal, cast

import torch
from torch import Tensor

from dlmkit._validation import positive_int
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.masked import (
    CONFIDENCE_RULES,
    ancestral_step,
    argmax_unmask,
    confidence_unmask_step,
    reveal_counts,
    unmask_probability,
)
from dlmkit.protocols import HasMaskingSchedule, declared_guarantees
from dlmkit.registry import register
from dlmkit.samplers._options import (
    check_time_grid,
    grid_times,
    grid_with_steps,
    nucleus,
    sampling_dtype,
    sampling_dtype_option,
    top_p_option,
)
from dlmkit.samplers.base import (
    Canvas,
    Sampler,
    SamplerOutput,
    SamplingModel,
    predicted,
)
from dlmkit.samplers.steps import BoundScheduler, StepOutput, step_output
from dlmkit.schedules.interpolating import InterpolatingSchedule
from dlmkit.schedules.time_grids import TimeGrid
from dlmkit.types import DiffusionState

# Points at which ConfidenceUnmaskingSampler checks that alpha does not
# increase, and the increase it tolerates (float32 rounding of values in
# [0, 1] is below 6e-8).
_MONOTONE_CHECK_POINTS = 1025
_MONOTONE_CHECK_TOLERANCE = 1e-6


def _check_non_increasing(schedule: InterpolatingSchedule) -> None:
    """Raise ``ValueError`` if ``alpha`` increases on a grid over ``[0, 1]``.

    The inverse ``time_at_masked_fraction`` silently gives wrong times for an
    increasing ``alpha``. A grid cannot prove monotonicity, but it catches a
    schedule that is plainly not a masking schedule.
    """
    tensors = [*schedule.parameters(), *schedule.buffers()]
    device = tensors[0].device if tensors else torch.device("cpu")
    t = torch.linspace(0, 1, _MONOTONE_CHECK_POINTS, device=device)
    alpha = schedule.alpha(t)
    name = type(schedule).__name__
    if not bool(torch.isfinite(alpha).all()):
        raise ValueError(f"{name}.alpha is not finite on [0, 1]")
    rise = alpha[1:] - alpha[:-1]
    if bool((rise > _MONOTONE_CHECK_TOLERANCE).any()):
        i = int(rise.argmax())
        raise ValueError(
            f"{name}.alpha must be non-increasing on [0, 1], but it rises from "
            f"{alpha[i].item():g} at t = {t[i].item():g} to "
            f"{alpha[i + 1].item():g} at t = {t[i + 1].item():g}"
        )


def _final_times(time_grid: TimeGrid, final_step: str, device: torch.device) -> Tensor:
    """The grid's times on ``device``, checked; ``"argmax"`` needs a last time
    above 0."""
    times = grid_times(time_grid, device)
    if final_step == "argmax" and not bool(times[-1] > 0):
        raise ValueError(
            f"final_step 'argmax' calls the model at the grid's last time "
            f"t_end, which must be above 0; time_grid "
            f"{type(time_grid).__name__} ends at {times[-1].item()}"
        )
    return times


def _ancestral_times(
    time_grid: TimeGrid,
    final_step: str,
    schedule: InterpolatingSchedule,
    dtype: torch.dtype | None,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """The grid's times on ``device`` and ``alpha`` at them, checked."""
    times = _final_times(time_grid, final_step, device)
    alphas = schedule.alpha(times if dtype is None else times.to(dtype))
    if not bool(alphas[0] < 1):
        raise ValueError(
            f"the time grid starts at t = {times[0].item()}, where "
            f"{type(schedule).__name__} has alpha = "
            f"{alphas[0].item()}: nothing is masked there, so the all-mask "
            "start is not a state of the forward process"
        )
    return times, alphas


def _filtered(
    log_probs: Tensor,
    xt: Tensor,
    mask_token_id: int,
    top_p: float | None,
    dtype: torch.dtype | None,
) -> Tensor:
    """The prediction of a grid step from ``xt``, restricted to its nucleus
    when ``top_p`` is below 1; unchanged otherwise.

    A step reveals only positions masked in ``xt``, so only their rows are
    filtered: each is converted to ``dtype`` (the prediction's own for
    ``None``) and its nucleus taken there, and the tokens outside it get
    ``-inf``. The result stays in the prediction's dtype, and the other rows
    keep the prediction unfiltered. The two draws of
    :func:`~dlmkit.functional.masked.ancestral_step` use them differently:

    - With ``dtype`` None, ``torch.multinomial`` draws at every position, the
      unmasked rows included; their draws are discarded, but the rows must
      still be acceptable to it, as the prediction's rows are without a
      nucleus. In the CPU tests the generator's state after the run, and
      the tokens drawn at the masked positions, matched those of the
      filter over every row; this is not claimed for other backends.
    - With ``dtype`` float32 or float64, the race reads and converts the
      masked rows only. A conversion commutes with setting entries to
      ``-inf``, so these rows are those of the whole prediction converted
      and then filtered.
    """
    if top_p is None or top_p == 1:
        return log_probs
    masked = xt == mask_token_id
    rows = log_probs[masked]
    outside = nucleus(rows if dtype is None else rows.to(dtype), top_p).isneginf()
    return log_probs.index_put((masked,), rows.masked_fill(outside, -torch.inf))


def _ancestral_unmask_probability(
    alphas: Tensor, i: int, num_steps: int, reveal_all: bool, like: Tensor
) -> Tensor:
    """The probability of unmasking a masked position in step ``i``, ``[B]``."""
    batch_size = like.shape[0]
    if reveal_all and i == num_steps - 1:
        return torch.ones(batch_size, device=like.device)
    return unmask_probability(alphas[i + 1], alphas[i]).expand(batch_size)


@register("masked_ancestral")
class MaskedAncestralSampler(Sampler):
    """Ancestral sampling of masked diffusion over a time grid (MDLM).

    Starting from all masks at the first grid time, each step from ``t`` to the
    next time ``s`` predicts the clean tokens and unmasks every masked position
    with probability ``(alpha(s) - alpha(t)) / (1 - alpha(t))``, drawing its
    token from the prediction (Sahoo et al., 2024, "Simple and Effective Masked
    Diffusion Language Models"). How the masks left at the end are resolved
    is the ``final_step`` option:

    - ``"reveal"`` (the default): the last grid step unmasks every position
      that is still masked with probability 1, drawing from that step's
      prediction. The grid's last time ``t_end`` does not enter the
      computation: predictions use the first ``num_steps`` times only, and
      ``nfe == num_steps``.
    - ``"argmax"`` (the final step of the paper's reference implementation):
      every grid step, the last included, is the ordinary step above, so the
      last one ends at ``t_end`` with some positions possibly still masked.
      The model is then called once more, at ``t_end`` on that state, and
      each position still masked takes the argmax of that prediction
      (:func:`~dlmkit.functional.masked.argmax_unmask`: never the mask
      token, equal values to the lowest id); the other positions are left as
      they are. The extra call is made even when nothing is left masked.
      ``nfe == num_steps + 1``. It needs ``t_end > 0``.

    Without nucleus filtering (``top_p`` unset or 1), with exact predictions
    and ``"reveal"``, the output distribution is exact when the target
    factorizes over positions. Otherwise its only error comes from positions
    revealed in the same step, which are drawn independently; the total
    variation distance is at most the probability that some step reveals two
    or more positions. That probability vanishes when the largest reveal
    interval of the grid tends to zero, the last step (which reveals
    everything, as a step to time zero would) included: for example a grid
    ending at 0, or one whose ``t_end`` tends to 0. It does not vanish by
    adding steps alone: with ``t_end = 0.5`` the last step still reveals
    every position left masked at once. With
    ``top_p`` below 1 neither statement holds: the draws come from the
    nucleus, not from the prediction. ``"argmax"`` replaces the draw at the
    positions left by the grid with the mode, which is not a draw from the
    model's distribution.

    The grid may start below ``t = 1``, and the start then means: the state
    at the first time is all masks. Every position is masked independently of
    the tokens, so the data given an all-mask state at any time is distributed
    as the data itself. The start needs ``alpha < 1`` there.

    A prompt (:meth:`~dlmkit.samplers.Sampler.sample`) is placed right after
    the all-mask prior is drawn. Its positions are then not masked, so no
    step, the final one included, changes them; the model sees them as
    context from its first call, as training sees context positions (clean
    and attended). The number of model calls and the times are unchanged.

    The prediction is assumed to put no probability on the mask token at
    masked positions, as ``SUBSParameterization``'s does; the sampler does not
    check it. A prediction that does is drawn as given: a position that draws
    the mask stays masked (``docs/discrete-diffusion.md``, 3.5).

    ``top_p`` (``None`` or 1, the default: none) restricts the draws of the
    grid steps to the nucleus of each prediction, renormalised: the tokens
    are ordered by decreasing probability, and a token is kept when the
    probability of the tokens before it is at most ``top_p`` (the first is
    always kept; :func:`dlmkit.functional.remasking.top_p_filter`, the rule of
    ``BlockDiffusionSampler``). So the nucleus is the smallest set of
    leading tokens whose probability reaches ``top_p``; when that set's
    probability is exactly ``top_p``, the next token is kept too. The
    released code of ReMDM (Wang et al., 2025), in its masked-diffusion
    samplers, keeps instead the tokens whose cumulative probability
    including their own is at most ``top_p`` (at least one), a set that
    leaves out the token whose cumulative probability first exceeds
    ``top_p``. The filter is computed in ``sampling_dtype`` (in the
    prediction's dtype for ``None``), the order of tied tokens is that of
    ``torch.sort``, and a token of probability zero, the mask token under
    SUBS among them, is never drawn. The ``"argmax"`` call is not filtered:
    it takes the argmax of the unfiltered prediction over the tokens other
    than the mask (:func:`~dlmkit.functional.masked.argmax_unmask`). When the
    prediction gives the mask probability zero, that token is a mode and so
    in every nucleus, except that among tied modes it is the lowest id, which
    the nucleus may leave out; when the mask is more probable, it may be a
    token outside the nucleus. With ``top_p`` below 1 the output no longer
    follows the model's distribution, on purpose. With ``None`` or 1 nothing
    is filtered and the draws are those without the option.

    ``sampling_dtype``: with ``None`` (the default) the tokens are drawn with
    ``torch.multinomial`` on the probabilities in float32 and the reveals
    with float32 uniforms. With ``"float32"`` or ``"float64"`` (or the torch
    dtypes) the prediction is converted to that dtype as soon as the model
    returns it, the schedule's ``alpha`` is computed from the grid times
    converted to it, and every draw is made in it
    (:func:`~dlmkit.functional.masked.ancestral_step`); ``"argmax"`` takes
    its argmax in that dtype. Precision already lost inside
    ``model.predict`` is not recovered.

    Args:
        time_grid: A ``TimeGrid`` whose times are strictly decreasing and in
            ``(0, 1]``, except that the last may be ``0`` (with ``"reveal"``
            it does not enter the computation); the first is the time of the
            all-mask start.
        top_p: Nucleus filtering, in ``(0, 1]``; ``None`` or 1 for none. Kept
            as a float. The sampler's configuration leaves it out when it is
            ``None`` and holds it otherwise, ``1.0`` included (which filters
            nothing, as ``None``).
        sampling_dtype: ``None``, ``"float32"`` or ``"float64"``; kept as the
            name.
        final_step: ``"reveal"`` or ``"argmax"``.

    Raises:
        TypeError: If ``time_grid`` is not a ``TimeGrid``.
        ValueError: If its times break the rules above (checked here on the
            CPU, and again on the sampling device when sampling starts),
            ``final_step`` is ``"argmax"`` and the last time is not above 0,
            ``top_p`` is outside ``(0, 1]``, or an option is not one of the
            values above; when sampling
            starts, if the model's schedule has ``alpha = 1`` at the first
            time.
    """

    requires = (HasMaskingSchedule,)
    requires_prediction = ("log_probs",)
    supports_prompt = True
    supports_padding = True
    # Saved configurations keep their form: top_p is written only when set.
    _config_omitted_defaults = ("top_p",)

    def __init__(
        self,
        time_grid: TimeGrid,
        *,
        top_p: float | None = None,
        sampling_dtype: str | torch.dtype | None = None,
        final_step: Literal["reveal", "argmax"] = "reveal",
    ) -> None:
        self.time_grid = check_time_grid(time_grid)
        self.top_p = top_p_option(top_p)
        self.sampling_dtype = sampling_dtype_option(sampling_dtype)
        if final_step not in ("reveal", "argmax"):
            raise ValueError(
                f"final_step must be 'reveal' or 'argmax', got {final_step!r}"
            )
        self.final_step: Literal["reveal", "argmax"] = final_step
        _final_times(self.time_grid, final_step, torch.device("cpu"))

    def generate(
        self,
        model: SamplingModel,
        canvas: Canvas,
        *,
        generator: torch.Generator | None = None,
    ) -> SamplerOutput:
        process = cast(HasMaskingSchedule, model.process)
        batch_size, device = canvas.batch_size, canvas.device
        dtype = sampling_dtype(self.sampling_dtype)
        times, alphas = _ancestral_times(
            self.time_grid, self.final_step, process.schedule, dtype, device
        )
        x = model.process.sample_prior(
            (batch_size, canvas.seq_len), device=device, generator=generator
        )
        x = canvas.place(x)
        num_steps = len(times) - 1
        reveal_all = self.final_step == "reveal"
        for i in range(num_steps):
            state = DiffusionState(
                x=x,
                t=times[i].expand(batch_size),
                attention_mask=canvas.attention_mask,
            )
            log_probs = predicted(model.predict(state), "log_probs")
            unmask_prob = _ancestral_unmask_probability(
                alphas, i, num_steps, reveal_all, x
            )
            x = ancestral_step(
                _filtered(log_probs, x, process.mask_token_id, self.top_p, dtype),
                x,
                unmask_prob,
                process.mask_token_id,
                generator=generator,
                dtype=dtype,
            )
        if reveal_all:
            return SamplerOutput(tokens=x, nfe=num_steps)
        state = DiffusionState(
            x=x, t=times[-1].expand(batch_size), attention_mask=canvas.attention_mask
        )
        log_probs = predicted(model.predict(state), "log_probs")
        if dtype is not None:
            log_probs = log_probs.to(dtype)
        x = argmax_unmask(log_probs, x, process.mask_token_id)
        return SamplerOutput(tokens=x, nfe=num_steps + 1)

    def scheduler_bound(self, bound: SamplingModel) -> "MaskedAncestralScheduler":
        """The step form for ``bound`` (see :class:`MaskedAncestralScheduler`)."""
        self.check(bound)
        return MaskedAncestralScheduler(self, bound)


class MaskedAncestralScheduler(BoundScheduler):
    """The step form of :class:`MaskedAncestralSampler`.

    ``timesteps`` are the grid's times the model is called at: all but the
    last with ``"reveal"``, all with ``"argmax"`` (the last call is the
    argmax). ``set_timesteps(n)`` replaces the number of steps of a
    ``LinearTimeGrid``. ``step`` takes ``log_probs`` and counts its calls:
    the ``k``-th call after ``set_timesteps`` is step ``k``. It filters the
    prediction by the sampler's ``top_p`` as the loop does.
    """

    prediction = "log_probs"
    supports_prompt = True
    supports_padding = True

    def __init__(self, sampler: MaskedAncestralSampler, model: SamplingModel) -> None:
        super().__init__(sampler, model)
        self.time_grid = sampler.time_grid
        self.top_p = sampler.top_p
        self.dtype = sampler.sampling_dtype
        self.final_step = sampler.final_step
        self._alphas = torch.empty(0)
        self._num_steps = 0

    def set_timesteps(
        self,
        num_inference_steps: int | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        process = cast(HasMaskingSchedule, self.begin().process)
        self.schedule, self.mask_token_id = process.schedule, process.mask_token_id
        grid = grid_with_steps(self.time_grid, num_inference_steps)
        device = torch.device("cpu" if device is None else device)
        times, self._alphas = _ancestral_times(
            grid, self.final_step, self.schedule, sampling_dtype(self.dtype), device
        )
        self._num_steps = len(times) - 1
        self.timesteps = times[:-1] if self.final_step == "reveal" else times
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
        dtype = sampling_dtype(self.dtype)
        if i == self._num_steps:  # the argmax call of final_step "argmax"
            log_probs = model_output if dtype is None else model_output.to(dtype)
            x = argmax_unmask(log_probs, sample, self.mask_token_id)
            return step_output(x, return_dict)
        unmask_prob = _ancestral_unmask_probability(
            self._alphas, i, self._num_steps, self.final_step == "reveal", sample
        )
        x = ancestral_step(
            _filtered(model_output, sample, self.mask_token_id, self.top_p, dtype),
            sample,
            unmask_prob,
            self.mask_token_id,
            generator=generator,
            dtype=dtype,
        )
        return step_output(x, return_dict)


@register("confidence_unmasking")
class ConfidenceUnmaskingSampler(Sampler):
    """Reveal the positions the model is most confident about, a few per step.

    Follows the confidence-based iterative decoding of MaskGIT (Chang et al.,
    2022, "MaskGIT: Masked Generative Image Transformer") as adapted to masked
    diffusion language models by the low-confidence remasking of LLaDA (Nie et
    al., 2025, "Large Language Diffusion Models"): starting from all masks, each
    step predicts every masked position and reveals the most confident ones,
    spreading the reveals evenly over ``num_steps`` steps. Two choices differ
    from those papers, so that the sampler is exact where it can be:

    - The confidence of a position is the largest probability of its predicted
      distribution, not the probability of the token drawn, so the order does
      not depend on the drawn tokens.
    - The revealed token is drawn from the predicted distribution, not taken
      as its argmax.

    ``confidence`` chooses how positions are ranked
    (:func:`~dlmkit.functional.masked.confidence_unmask_step`): by their
    largest probability (``"max_probability"``, the default) or by the gap
    between their two largest probabilities (``"margin"``), the "top
    probability" and "top probability margin" orders of Kim et al. (2025),
    "Train for the Worst, Plan for the Best". The rule chooses positions
    only; the tokens are drawn the same way.

    With exact predictions and ``num_steps`` at least the number of positions
    to generate (one position per step) the output distribution is exact: it
    is an any-order autoregressive sampler whose order depends only on the
    tokens revealed so far.

    The model is evaluated at the time whose expected masked fraction is the
    state's fraction ``m`` of masked positions among the positions to
    generate: ``schedule.time_at_masked_fraction(m)``, so the model sees the
    time at which it was trained on targets masked as much (with a prompt,
    the prompt's positions are context and do not count). Steps that would
    reveal nothing are skipped, so ``nfe == min(num_steps, n)`` for ``n``
    positions to generate. A prompt must leave the same number of positions
    to generate in every sequence.

    A chosen position counts as revealed, so the prediction must put no
    probability on the mask token: :meth:`check` requires a parameterization
    that lists ``"zero_mask_probability"`` in its ``guarantees`` (such as
    ``SUBSParameterization``). It also evaluates the schedule's ``alpha`` on a
    grid of 1,025 times
    and rejects one that rises by more than ``1e-6`` anywhere.

    Args:
        num_steps: Number of steps, an integer of at least one.
        confidence: ``"max_probability"`` or ``"margin"``.

    Raises:
        TypeError: If ``num_steps`` is not an integer.
        ValueError: If ``num_steps`` is below one or ``confidence`` is not
            one of the two rules.
    """

    requires = (HasMaskingSchedule,)
    requires_prediction = ("log_probs",)
    supports_prompt = True
    supports_padding = True

    def __init__(
        self,
        num_steps: int,
        *,
        confidence: Literal["max_probability", "margin"] = "max_probability",
    ) -> None:
        self.num_steps = positive_int("num_steps", num_steps)
        if confidence not in CONFIDENCE_RULES:
            raise ValueError(
                f"confidence must be one of {CONFIDENCE_RULES}, got {confidence!r}"
            )
        self.confidence: Literal["max_probability", "margin"] = confidence

    def check(self, model: SamplingModel) -> None:
        """Check the declarations, then that ``alpha`` does not increase.

        Raises:
            IncompatibleComponentsError: If the model's components do not
                provide what this sampler requires, or the parameterization
                does not guarantee ``zero_mask_probability``.
            ValueError: If the schedule's ``alpha`` rises or is not finite on
                a grid over ``[0, 1]``.
        """
        super().check(model)
        if "zero_mask_probability" not in declared_guarantees(model.parameterization):
            raise IncompatibleComponentsError(
                f"{type(self).__name__} counts every chosen position as revealed, "
                "so it requires a parameterization that guarantees "
                f"zero_mask_probability, but {type(model.parameterization).__name__} "
                "does not declare it in `guarantees`"
            )
        _check_non_increasing(cast(HasMaskingSchedule, model.process).schedule)

    def check_canvas(self, model: SamplingModel, canvas: Canvas) -> None:
        """The base checks, then the same number of positions to generate in
        every row (the reveals and the model time are counted on them).

        Raises:
            ValueError: If the rows leave different numbers of free positions,
                or as :meth:`Sampler.check_canvas`.
            IncompatibleComponentsError: As :meth:`Sampler.check_canvas`.
        """
        super().check_canvas(model, canvas)
        canvas.num_free()

    def generate(
        self,
        model: SamplingModel,
        canvas: Canvas,
        *,
        generator: torch.Generator | None = None,
    ) -> SamplerOutput:
        process = cast(HasMaskingSchedule, model.process)
        batch_size, device = canvas.batch_size, canvas.device
        num_free = canvas.num_free()
        counts = reveal_counts(num_free, self.num_steps)
        x = model.process.sample_prior(
            (batch_size, canvas.seq_len), device=device, generator=generator
        )
        x = canvas.place(x)
        num_masked = num_free
        for count in counts:
            fraction = torch.full((batch_size,), num_masked / num_free, device=device)
            t = process.schedule.time_at_masked_fraction(fraction)
            state = DiffusionState(x=x, t=t, attention_mask=canvas.attention_mask)
            log_probs = predicted(model.predict(state), "log_probs")
            x = confidence_unmask_step(
                log_probs,
                x,
                count,
                process.mask_token_id,
                generator=generator,
                confidence=self.confidence,
            )
            num_masked -= count
        return SamplerOutput(tokens=x, nfe=len(counts))

    def scheduler_bound(self, bound: SamplingModel) -> "ConfidenceUnmaskingScheduler":
        """The step form for ``bound`` (see :class:`ConfidenceUnmaskingScheduler`)."""
        self.check(bound)
        return ConfidenceUnmaskingScheduler(self, bound)


class ConfidenceUnmaskingScheduler(BoundScheduler):
    """The step form of :class:`ConfidenceUnmaskingSampler`.

    Its steps depend on the number of positions to generate, which
    ``set_timesteps`` takes as ``num_positions``; ``timesteps`` are the model
    times of the planned masked fractions. The model time depends on the
    state, so the scheduler gives the model's state with ``model_state``.
    """

    prediction = "log_probs"
    supports_prompt = True
    supports_padding = True

    def __init__(
        self, sampler: ConfidenceUnmaskingSampler, model: SamplingModel
    ) -> None:
        super().__init__(sampler, model)
        self.num_steps = sampler.num_steps
        self.confidence = sampler.confidence
        self._counts: list[int] = []
        self._num_free = 0

    def set_timesteps(
        self,
        num_inference_steps: int | None = None,
        device: str | torch.device | None = None,
        *,
        num_positions: int | None = None,
    ) -> None:
        if num_positions is None:
            raise ValueError(
                "ConfidenceUnmaskingScheduler.set_timesteps needs num_positions, "
                "the number of positions to generate in each sequence"
            )
        process = cast(HasMaskingSchedule, self.begin().process)
        self.schedule, self.mask_token_id = process.schedule, process.mask_token_id
        steps = self.num_steps if num_inference_steps is None else num_inference_steps
        self._num_free = positive_int("num_positions", num_positions)
        self._counts = reveal_counts(self._num_free, positive_int("num_steps", steps))
        remaining = [
            self._num_free - sum(self._counts[:i]) for i in range(len(self._counts))
        ]
        fractions = torch.tensor(
            [masked / self._num_free for masked in remaining],
            device=torch.device("cpu" if device is None else device),
        )
        self.timesteps = self.schedule.time_at_masked_fraction(fractions)
        self._index = 0

    def model_state(
        self,
        sample: Tensor,
        timestep: Tensor,
        *,
        generator: torch.Generator | None = None,
        attention_mask: Tensor | None = None,
    ) -> DiffusionState:
        num_masked = self._num_free - sum(self._counts[: self._index])
        fraction = torch.full(
            (sample.shape[0],), num_masked / self._num_free, device=sample.device
        )
        return DiffusionState(
            x=sample,
            t=self.schedule.time_at_masked_fraction(fraction),
            attention_mask=attention_mask,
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
        count = self._counts[self._index]
        self._index += 1
        x = confidence_unmask_step(
            model_output,
            sample,
            count,
            self.mask_token_id,
            generator=generator,
            confidence=self.confidence,
        )
        return step_output(x, return_dict)
