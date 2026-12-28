"""The samplers of the discrete diffusion family (masked and uniform): the
generic ancestral sampler, and SEDD's analytic sampler of a log-score.

Both work on any model whose process satisfies ``HasInterpolatingMarginal``
(masked and uniform diffusion with ``LogLinearInterpolatingSchedule``). Under
absorbing diffusion both take a prompt: a position that is not masked is
carried over by every step, so the prompt's tokens are never changed.
"""

from typing import Literal, cast

import torch
from torch import Tensor

from dlmkit._family import (
    check_interpolating_components,
    check_log_score_components,
    check_prior_log_probs,
)
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional import sample_categorical, sample_exponential_race
from dlmkit.functional.interpolating import (
    _check_prediction_dtype,
    _support,
    analytic_score_log_probs,
    reverse_log_probs,
)
from dlmkit.protocols import HasInterpolatingMarginal, HasMaskingSchedule, satisfies
from dlmkit.registry import register
from dlmkit.samplers._options import (
    check_time_grid,
    grid_times,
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
from dlmkit.samplers.steps import BoundScheduler, StepOutput, step_output
from dlmkit.schedules.time_grids import TimeGrid
from dlmkit.types import DiffusionState


def _schedule_to_zero(
    process: HasInterpolatingMarginal, times: Tensor, *, keep_last: bool
) -> tuple[Tensor, Tensor]:
    """``alpha`` and ``1 - alpha`` in float64 at the grid times the steps go
    between, with the step to ``s = 0`` (``alpha_s = 1``, ``1 - alpha_s = 0``)
    at the end: it replaces the grid's last time, or follows it with
    ``keep_last``."""
    times64 = times.double()
    alpha = process.schedule.alpha(times64)
    one_minus_alpha = process.schedule.one_minus_alpha(times64)
    head = slice(None) if keep_last else slice(None, -1)
    alpha = torch.cat([alpha[head], alpha.new_ones(1)])
    one_minus_alpha = torch.cat([one_minus_alpha[head], alpha.new_zeros(1)])
    return alpha, one_minus_alpha


def _step_values(
    alpha: Tensor, one_minus_alpha: Tensor, i: int
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """``alpha_s``, ``1 - alpha_s``, ``alpha_t``, ``1 - alpha_t`` and
    ``alpha_s - alpha_t`` of step ``i`` (computed as a difference of ``1 -
    alpha``, which keeps the precision of close times)."""
    return (
        alpha[i + 1],
        one_minus_alpha[i + 1],
        alpha[i],
        one_minus_alpha[i],
        one_minus_alpha[i] - one_minus_alpha[i + 1],
    )


def _prior(
    consumer: object, process: HasInterpolatingMarginal, output: Tensor
) -> Tensor:
    """``log pi`` for a prediction or log-score ``output`` (its vocabulary and
    dtype), checked against the process."""
    dtype = torch.float64 if output.dtype == torch.float64 else torch.float32
    log_pi = process.prior_log_probs(
        output.shape[-1], dtype=dtype, device=output.device
    )
    check_prior_log_probs(
        consumer,
        process=process,
        log_pi=log_pi,
        vocab_size=output.shape[-1],
        dtype=dtype,
    )
    return log_pi


def _ancestral_draw(
    log_probs: Tensor,
    x: Tensor,
    values: tuple[Tensor, ...],
    log_pi: Tensor,
    dtype: torch.dtype | None,
    generator: torch.Generator | None,
) -> Tensor:
    """One step of the ancestral sampler: the posterior mixture, then a draw.

    With ``dtype`` ``None`` the mixture is computed in the dtype of
    ``log_probs`` and drawn with ``sample_categorical``; otherwise
    ``log_probs`` is already in ``dtype`` and the draw is an exponential race
    in it."""
    batch_size = x.shape[0]
    reverse = reverse_log_probs(
        log_probs,
        x,
        *(value.to(log_probs.dtype).expand(batch_size) for value in values),
        log_pi,
    )
    if dtype is None:
        return sample_categorical(reverse, generator=generator)
    return sample_exponential_race(reverse, generator=generator)


def _in_sampling_dtype(
    log_probs: Tensor,
    x: Tensor,
    process: HasInterpolatingMarginal,
    dtype: torch.dtype | None,
) -> Tensor:
    """The prediction in the sampling dtype ``dtype`` (unchanged for
    ``None`` or its own dtype).

    Before the conversion, the rows the step reads (every position under
    uniform diffusion, the masked positions under absorbing diffusion) are
    checked in the prediction's own dtype by the rules of
    ``reverse_log_probs`` (no NaN, the mask token's entry ``-inf``,
    ``|logsumexp| <= (V + 8) eps`` of that dtype), so that rounding to
    another dtype neither hides nor creates an error. The converted rows are
    then renormalized in ``dtype`` (their ``logsumexp`` subtracted where it
    is finite), as ``reverse_log_probs`` requires normalization to the
    precision of the dtype it computes in. Rows the step does not read are
    not checked; the step replaces them.

    Raises:
        ValueError: If the prediction is not float32 or float64 (the
            contract of ``reverse_log_probs``), or a row the step reads
            breaks those rules.
    """
    if dtype is None or log_probs.dtype == dtype:
        return log_probs
    mask_index = None
    used = torch.ones_like(x, dtype=torch.bool)
    if satisfies(process, HasMaskingSchedule):
        mask_index = process.mask_token_id
        used = x == mask_index
    _check_prediction_dtype("log_probs", log_probs)
    _support(log_probs, used, mask_index, x)
    converted = log_probs.to(dtype)
    total = converted.logsumexp(-1, keepdim=True)
    return torch.where(torch.isfinite(total), converted - total, converted)


FINAL_STEPS = ("to_zero", "stop", "denoise", "greedy")
"""The values of ``InterpolatingAncestralSampler``'s ``final_step``."""


def _ancestral_times(
    time_grid: TimeGrid, final_step: str, device: torch.device
) -> Tensor:
    """The grid's times on ``device``, checked; every final step but
    ``"to_zero"`` needs a last time above 0."""
    times = grid_times(time_grid, device, start_at_one=True)
    if final_step != "to_zero" and not bool(times[-1] > 0):
        raise ValueError(
            f"final_step {final_step!r} ends the chain at the grid's last time "
            f"t_end, which must be above 0; time_grid {type(time_grid).__name__} "
            f"ends at {times[-1].item()}"
        )
    return times


def _ancestral_schedule(
    process: HasInterpolatingMarginal, times: Tensor, final_step: str
) -> tuple[Tensor, Tensor, Tensor]:
    """The times the model is called at, and ``alpha`` and ``1 - alpha`` in
    float64 at the times the steps go between."""
    if final_step == "to_zero":
        alpha, one_minus_alpha = _schedule_to_zero(process, times, keep_last=False)
        return times[:-1], alpha, one_minus_alpha
    if final_step == "denoise":
        alpha, one_minus_alpha = _schedule_to_zero(process, times, keep_last=True)
        return times, alpha, one_minus_alpha
    times64 = times.double()
    alpha = process.schedule.alpha(times64)
    one_minus_alpha = process.schedule.one_minus_alpha(times64)
    # "stop" ends at t_end; "greedy" calls the model once more there.
    return (times[:-1] if final_step == "stop" else times), alpha, one_minus_alpha


def _greedy(logits: Tensor) -> Tensor:
    """The token with the largest logit at every position, the lowest id
    among equal values.

    Raises:
        ValueError: If a position's logits hold a NaN or ``+inf``, or no
            finite value.
    """
    bad = (torch.isnan(logits) | torch.isposinf(logits)).any(-1)
    empty = torch.isneginf(logits).all(-1)
    invalid = bad | empty
    if bool(invalid.any()):
        position = tuple(int(v) for v in invalid.nonzero()[0].tolist())
        reason = "hold NaN or +inf" if bool(bad[position]) else "have no finite value"
        raise ValueError(
            f"final_step 'greedy': the logits at position {position} {reason}"
        )
    best = logits.amax(dim=-1, keepdim=True)
    size = logits.shape[-1]
    index = torch.arange(size, device=logits.device)
    return torch.where(logits == best, index, size).amin(dim=-1)


@register("interpolating_ancestral")
class InterpolatingAncestralSampler(Sampler):
    """Ancestral sampling of masked or uniform diffusion over a time grid.

    The process's marginal is ``q(x_t = j | x_0 = v) = alpha_t delta(j, v) +
    (1 - alpha_t) pi_j``, with ``pi`` the point mass on the mask token
    (masked diffusion) or uniform over the ``V`` tokens (uniform diffusion).
    Starting from ``process.sample_prior`` at the first grid time ``t = 1``,
    each step from ``t`` to the next time ``s`` predicts the distribution
    ``p`` of the clean tokens and draws every position independently from
    the posterior mixture ``p(x_s = k | x_t) = sum_v p(v) q(x_s = k | x_t, x_0
    = v)`` (:func:`dlmkit.functional.interpolating.reverse_log_probs`; (A) of
    ``docs/discrete-diffusion.md``, 3.4).

    How the chain ends is the ``final_step`` option (``T`` is the number of
    grid steps, ``t_end`` the grid's last time):

    - ``"to_zero"`` (the default): the last step goes from the grid's
      second-to-last time to ``s = 0``, where ``alpha_0 = 1``: the output is
      clean data, ``nfe == T``, and ``t_end`` does not enter the computation.
    - ``"stop"`` (the sampler of UDLM, Schiff et al., 2025): every step goes
      to the next grid time and the output is the state at ``t_end > 0``;
      ``nfe == T``. The output is this sampler's chain state at ``t_end``,
      not a state at ``t = 0``, and it is not claimed to follow the forward
      process's marginal at ``t_end``: the chain starts from
      ``process.sample_prior``, which need not be that marginal at ``t = 1``
      when ``alpha(1) > 0``, and draws the positions of a step
      independently. A small ``t_end`` alone says nothing about how close
      the output is to the data for a given model.
    - ``"denoise"`` (the ancestral sampler of Duo, Sahoo et al., 2025): every
      step goes to the next grid time; the model is then called once more,
      at ``t_end > 0`` on the state there, and every position is drawn from
      the posterior mixture ``sum_v p(v) q(x_s = k | x_t, x_0 = v)`` from
      ``t = t_end`` to ``s = 0``, as in every other step. With ``alpha_0 = 1`` it
      reduces, under uniform diffusion, to a draw from the prediction ``p``
      at every position, and under absorbing diffusion to a draw from ``p``
      at a masked position, while an unmasked token (the prompt's included)
      is carried over; ``nfe == T + 1``.
    - ``"greedy"`` (Duo's greedy tail): as ``"denoise"``, but the last call's
      ``logits`` give the output: at every position the token with the
      largest logit, the lowest id among equal values (an entry ``-inf`` is
      never chosen; a NaN, a ``+inf`` or a position without a finite logit
      raises ``ValueError``); ``nfe == T + 1``. The sampler then also
      requires ``logits`` of the parameterization, and it has no step form.
      It never runs with a prompt: a prompt is taken under absorbing
      diffusion only, where ``"greedy"`` is refused.

    ``"stop"`` and ``"greedy"`` are refused under absorbing diffusion when
    sampling starts (``IncompatibleComponentsError``): the first may leave
    mask tokens in the output, the second may choose the mask token.

    The schedule quantities are computed in float64 from the grid times, with
    ``1 - alpha`` from ``schedule.one_minus_alpha`` and ``alpha_s - alpha_t``
    as ``one_minus_alpha(t) - one_minus_alpha(s)``, then rounded to the dtype
    the step is computed in (also with a ``sampling_dtype``: unlike
    ``MaskedAncestralSampler``, which converts the grid times to its
    sampling dtype and computes the schedule in it, the values here are
    always computed in float64 and then rounded). The model is called with
    the grid times
    themselves. ``log pi`` is computed once per call, at the first step, and
    checked against the process.

    ``sampling_dtype``: with ``None`` (the default) each step is computed in
    the dtype of the prediction and drawn with
    :func:`dlmkit.functional.sample_categorical` (``torch.multinomial`` on
    float32 probabilities). With ``"float32"`` or ``"float64"`` (or
    ``torch.float32`` / ``torch.float64``; kept as the name) the prediction
    is converted to that dtype as soon as the model returns it, the step is
    computed in it, and every position is drawn with
    :func:`~dlmkit.functional.sample_exponential_race` in it (one uniform of
    that dtype per entry). Before the conversion, the rows the step reads
    (every position under uniform diffusion, the masked ones under absorbing
    diffusion) are checked in the prediction's own dtype by the rules of
    ``reverse_log_probs`` (``ValueError``); after it, the rows are
    renormalized in the new dtype, whose precision ``reverse_log_probs``
    requires. Precision already lost inside ``model.predict`` is not
    recovered. ``"greedy"``'s last step draws nothing.

    Every draw comes from ``generator`` (the device's default generator
    without one), on the sampling device. On one device, the same generator
    state and the same predictions give the same tokens and leave the
    generator in the same state. The random streams, and so the tokens and
    the generator's state, are not specified to agree between devices.

    With exact predictions each step's per-position distribution is exact
    (the note, 3.4); positions that change in the same step are drawn
    independently. Under uniform diffusion with ``eps > 0`` the start from
    ``pi`` is off the law of ``x_1`` by at most ``L * eps`` in total
    variation. A prompt is taken under absorbing diffusion only.

    Besides the declarations, :meth:`check` rejects a schedule whose class
    overrides ``alpha``, ``alpha_prime`` or ``one_minus_alpha`` of
    ``LogLinearInterpolatingSchedule``, and, for masked diffusion, a
    parameterization that does not list ``"zero_mask_probability"`` in its
    ``guarantees``, and the final steps ``"stop"`` and ``"greedy"``.

    Args:
        time_grid: A ``TimeGrid`` whose times start at ``t = 1`` and are
            strictly decreasing and in ``(0, 1]``, except that the last may be
            ``0`` (with ``"to_zero"`` only). ``LinearTimeGrid(T, t_end=0)``
            gives ``1, (T - 1)/T, ..., 1/T, 0``.
        sampling_dtype: ``None``, ``"float32"`` or ``"float64"``.
        final_step: ``"to_zero"``, ``"stop"``, ``"denoise"`` or ``"greedy"``.

    Raises:
        TypeError: If ``time_grid`` is not a ``TimeGrid``.
        ValueError: If the grid's times break the rules above (checked here on
            the CPU, and again on the sampling device when sampling starts),
            ``final_step`` is not ``"to_zero"`` and the last time is not above
            0, or an option is not one of the values above; at the first step,
            if ``prior_log_probs`` does not match the process or the
            prediction breaks the rules of ``reverse_log_probs``; with
            ``"greedy"``, if the last call's logits at a position hold a NaN or
            ``+inf`` or no finite value.
    """

    requires = (HasInterpolatingMarginal,)
    requires_prediction: tuple[str, ...] = ("log_probs",)
    supports_prompt = True
    supports_padding = True
    _config_omitted_defaults = ("sampling_dtype", "final_step")

    def __init__(
        self,
        time_grid: TimeGrid,
        *,
        sampling_dtype: str | torch.dtype | None = None,
        final_step: Literal["to_zero", "stop", "denoise", "greedy"] = "to_zero",
    ) -> None:
        self.time_grid = check_time_grid(time_grid)
        self.sampling_dtype = sampling_dtype_option(sampling_dtype)
        if final_step not in FINAL_STEPS:
            raise ValueError(
                "final_step must be 'to_zero', 'stop', 'denoise' or 'greedy', "
                f"got {final_step!r}"
            )
        self.final_step: Literal["to_zero", "stop", "denoise", "greedy"] = final_step
        if final_step == "greedy":
            self.requires_prediction = ("log_probs", "logits")
        _ancestral_times(self.time_grid, final_step, torch.device("cpu"))

    def check(self, model: SamplingModel) -> None:
        """Check the declarations, then the family's other conditions, then
        that the final step fits the process.

        Raises:
            IncompatibleComponentsError: If the model's components do not
                provide what this sampler requires, the schedule's class
                overrides a method of ``LogLinearInterpolatingSchedule``, the
                process is masked and the parameterization does not guarantee
                a zero mask probability, or the process is masked and
                ``final_step`` is ``"stop"`` or ``"greedy"``.
        """
        super().check(model)
        check_interpolating_components(
            self, process=model.process, parameterization=model.parameterization
        )
        if self.final_step in ("stop", "greedy") and satisfies(
            model.process, HasMaskingSchedule
        ):
            effect = (
                "may leave mask tokens in the output"
                if self.final_step == "stop"
                else "may choose the mask token"
            )
            raise IncompatibleComponentsError(
                f"{type(self).__name__} with final_step {self.final_step!r} "
                f"{effect} under the absorbing process "
                f"{type(model.process).__name__}; use 'to_zero' or 'denoise'"
            )

    def generate(
        self,
        model: SamplingModel,
        canvas: Canvas,
        *,
        generator: torch.Generator | None = None,
    ) -> SamplerOutput:
        process = cast(HasInterpolatingMarginal, model.process)
        batch_size, device = canvas.batch_size, canvas.device
        times = _ancestral_times(self.time_grid, self.final_step, device)
        model_times, alpha, one_minus_alpha = _ancestral_schedule(
            process, times, self.final_step
        )
        x = model.process.sample_prior(
            (batch_size, canvas.seq_len), device=device, generator=generator
        )
        x = canvas.place(x)
        dtype = sampling_dtype(self.sampling_dtype)
        greedy = self.final_step == "greedy"
        log_pi: Tensor | None = None
        num_steps = len(model_times) - 1 if greedy else len(model_times)
        for i in range(len(model_times)):
            state = DiffusionState(
                x=x,
                t=model_times[i].expand(batch_size),
                attention_mask=canvas.attention_mask,
            )
            prediction = model.predict(state)
            if i == num_steps:
                x = canvas.place(_greedy(predicted(prediction, "logits")))
                break
            log_probs = _in_sampling_dtype(
                predicted(prediction, "log_probs"), x, process, dtype
            )
            if log_pi is None:
                log_pi = _prior(self, process, log_probs)
            values = _step_values(alpha, one_minus_alpha, i)
            x = _ancestral_draw(log_probs, x, values, log_pi, dtype, generator)
        return SamplerOutput(tokens=x, nfe=len(model_times))

    def scheduler_bound(
        self, bound: SamplingModel
    ) -> "InterpolatingAncestralScheduler":
        """The step form for ``bound`` (an
        :class:`InterpolatingAncestralScheduler`).

        Raises:
            IncompatibleComponentsError: As :meth:`check`.
            ValueError: With ``final_step="greedy"``, which has no step form:
                its last call reads ``logits`` and the others ``log_probs``,
                but a step form steps on one prediction field.
        """
        self.check(bound)
        if self.final_step == "greedy":
            raise ValueError(
                "InterpolatingAncestralSampler with final_step 'greedy' has no "
                "step form: its last call reads the prediction's logits and the "
                "others its log_probs, but a step form steps on one field; use "
                "sampler.sample(...)"
            )
        return InterpolatingAncestralScheduler(self, bound)


class InterpolatingAncestralScheduler(BoundScheduler):
    """The step form of :class:`InterpolatingAncestralSampler`, with its
    ``sampling_dtype`` and ``final_step`` (``"to_zero"``, ``"stop"`` or
    ``"denoise"``).

    ``timesteps`` are the grid times the model is called at: all but the last
    for ``"to_zero"`` and ``"stop"``, all for ``"denoise"``;
    ``set_timesteps(n)`` replaces the number of steps of a
    ``LinearTimeGrid``. ``step`` takes ``log_probs`` and counts its calls.
    """

    prediction = "log_probs"
    supports_prompt = True
    supports_padding = True

    def __init__(
        self, sampler: InterpolatingAncestralSampler, model: SamplingModel
    ) -> None:
        super().__init__(sampler, model)
        self.time_grid = sampler.time_grid
        self.dtype = sampler.sampling_dtype
        self.final_step = sampler.final_step
        self._alpha = self._one_minus_alpha = torch.empty(0)
        self._log_pi: Tensor | None = None

    def set_timesteps(
        self,
        num_inference_steps: int | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        self.process = self.begin().process
        grid = grid_with_steps(self.time_grid, num_inference_steps)
        device = torch.device("cpu" if device is None else device)
        times = _ancestral_times(grid, self.final_step, device)
        process = cast(HasInterpolatingMarginal, self.process)
        self.timesteps, self._alpha, self._one_minus_alpha = _ancestral_schedule(
            process, times, self.final_step
        )
        self._log_pi = None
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
        process = cast(HasInterpolatingMarginal, self.process)
        dtype = sampling_dtype(self.dtype)
        log_probs = _in_sampling_dtype(model_output, sample, process, dtype)
        if self._log_pi is None:
            self._log_pi = _prior(self, process, log_probs)
        values = _step_values(self._alpha, self._one_minus_alpha, i)
        x = _ancestral_draw(log_probs, sample, values, self._log_pi, dtype, generator)
        return step_output(x, return_dict)


def _analytic_schedule(
    consumer: object,
    process: HasInterpolatingMarginal,
    times: Tensor,
    denoise: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    """The times the model is called at, and ``alpha`` and ``1 - alpha`` of
    the steps, after checking that ``alpha_t`` is positive with a finite log
    at every time the model is called at."""
    alpha = process.schedule.alpha(times.double())
    used = alpha if denoise else alpha[:-1]
    bad = ~(used > 0) | ~torch.isfinite(used.log())
    if bool(bad.any()):
        i = int(bad.nonzero()[0, 0])
        raise ValueError(
            f"{type(consumer).__name__} needs alpha_t > 0 with a finite log at "
            "every grid time the model is called at, but the schedule of "
            f"{type(process).__name__} gives alpha({times.double()[i].item()}) = "
            f"{used[i].item()}; use an eps above 0 that float64 resolves"
        )
    alpha, one_minus_alpha = _schedule_to_zero(process, times, keep_last=denoise)
    return (times if denoise else times[:-1]), alpha, one_minus_alpha


def _analytic_draw(
    log_score: Tensor,
    x: Tensor,
    values: tuple[Tensor, ...],
    log_pi: Tensor,
    dtype: torch.dtype | None,
    generator: torch.Generator | None,
) -> Tensor:
    """One step of the analytic sampler: its closed form, then a draw."""
    batch_size = x.shape[0]
    log_probs = analytic_score_log_probs(
        log_score,
        x,
        *(value.expand(batch_size) for value in values),
        log_pi,
        dtype=dtype,
    )
    if dtype is None:
        return sample_categorical(log_probs, generator=generator)
    return sample_exponential_race(log_probs, generator=generator)


def _analytic_times(
    time_grid: TimeGrid, final_step: str, device: torch.device
) -> Tensor:
    times = grid_times(time_grid, device, start_at_one=True)
    if final_step == "denoise" and not bool(times[-1] > 0):
        raise ValueError(
            "final_step 'denoise' calls the model at the grid's last time "
            f"t_end, which must be above 0; time_grid "
            f"{type(time_grid).__name__} ends at {times[-1].item()}"
        )
    return times


@register("analytic_score")
class AnalyticScoreSampler(Sampler):
    """SEDD's analytic (Tweedie) sampling over a time grid, from a log-score.

    Starting from ``process.sample_prior`` at the first grid time ``t = 1``,
    each step from ``t`` to the next time ``s`` predicts the log-score and
    draws every position independently from
    :func:`~dlmkit.functional.interpolating.analytic_score_log_probs`: SEDD's
    eq. 19 (Algorithm 2) in the closed form of the family
    (``docs/discrete-diffusion.md``, 7.1). With the score derived from a
    prediction of ``x_0`` it is the posterior mixture that
    ``InterpolatingAncestralSampler`` draws from; with a score given directly
    it is an approximation, whose clipping at 0 is the reference's rule.

    How the sampler reaches ``t = 0`` is the ``final_step`` option:

    - ``"to_zero"`` (the default): the last grid step goes from the grid's
      second-to-last time to ``s = 0``; ``nfe`` is the number of steps.
    - ``"denoise"`` (the final step of the paper's reference implementation):
      every grid step goes to the next grid time, so the last one ends at
      ``t_end > 0``; the model is then called once more, at ``t_end``, and
      every position is drawn from the same closed form from ``t_end`` to ``s
      = 0``. ``nfe`` is the number of steps plus one.

    The step to ``s = 0`` leaves the mask state out under absorbing diffusion,
    so the output holds no mask token. The schedule quantities are computed in
    float64 from the grid times; each step is computed in float64 with
    autocast disabled. When sampling starts, before the model is called,
    ``alpha_t`` must be positive with a finite log at every grid time the
    model is called at (``ValueError`` otherwise). ``log pi`` is computed once
    per call, at the first step, and checked against the process.

    ``sampling_dtype``: with ``None`` (the default) the draws use
    :func:`dlmkit.functional.sample_categorical`. With ``"float32"`` or
    ``"float64"`` the log-score is converted to that dtype as soon as the
    model returns it, the step's arithmetic on the score runs in it, and every
    position is drawn with :func:`~dlmkit.functional.sample_exponential_race`
    in it.

    A prompt is taken under absorbing diffusion only: there a position that is
    not masked is carried over by every step, the final one included.

    Besides the declarations, :meth:`check` rejects a schedule whose class
    overrides ``alpha``, ``alpha_prime`` or ``one_minus_alpha`` of
    ``LogLinearInterpolatingSchedule``.

    Args:
        time_grid: A ``TimeGrid`` whose times start at ``t = 1`` and are
            strictly decreasing and in ``(0, 1]``, except that the last may be
            ``0`` (with ``"to_zero"`` it does not enter the computation).
        sampling_dtype: ``None``, ``"float32"`` or ``"float64"``; kept as the
            name.
        final_step: ``"to_zero"`` or ``"denoise"``.

    Raises:
        TypeError: If ``time_grid`` is not a ``TimeGrid``.
        ValueError: If the grid's times break the rules above, ``final_step``
            is ``"denoise"`` and the last time is not above 0, or an option is
            not one of the values above; when sampling starts, if the
            schedule's ``alpha_t`` is not positive at a time the model is
            called at; during sampling, if ``prior_log_probs`` does not match
            the process or the log-score breaks the rules of
            ``analytic_score_log_probs``.
    """

    requires = (HasInterpolatingMarginal,)
    requires_prediction = ("log_score",)
    supports_prompt = True
    supports_padding = True

    def __init__(
        self,
        time_grid: TimeGrid,
        *,
        sampling_dtype: str | torch.dtype | None = None,
        final_step: Literal["to_zero", "denoise"] = "to_zero",
    ) -> None:
        self.time_grid = check_time_grid(time_grid)
        self.sampling_dtype = sampling_dtype_option(sampling_dtype)
        if final_step not in ("to_zero", "denoise"):
            raise ValueError(
                f"final_step must be 'to_zero' or 'denoise', got {final_step!r}"
            )
        self.final_step: Literal["to_zero", "denoise"] = final_step
        _analytic_times(self.time_grid, final_step, torch.device("cpu"))

    def check(self, model: SamplingModel) -> None:
        """Check the declarations, then the schedule's class.

        Raises:
            IncompatibleComponentsError: If the model's components do not
                provide what this sampler requires, or the schedule's class
                overrides a method of ``LogLinearInterpolatingSchedule``.
        """
        super().check(model)
        check_log_score_components(self, process=model.process, objective=False)

    def generate(
        self,
        model: SamplingModel,
        canvas: Canvas,
        *,
        generator: torch.Generator | None = None,
    ) -> SamplerOutput:
        process = cast(HasInterpolatingMarginal, model.process)
        batch_size, device = canvas.batch_size, canvas.device
        times = _analytic_times(self.time_grid, self.final_step, device)
        model_times, alpha, one_minus_alpha = _analytic_schedule(
            self, process, times, self.final_step == "denoise"
        )
        x = model.process.sample_prior(
            (batch_size, canvas.seq_len), device=device, generator=generator
        )
        x = canvas.place(x)
        dtype = sampling_dtype(self.sampling_dtype)
        log_pi: Tensor | None = None
        for i in range(len(model_times)):
            state = DiffusionState(
                x=x,
                t=model_times[i].expand(batch_size),
                attention_mask=canvas.attention_mask,
            )
            log_score = predicted(model.predict(state), "log_score")
            if dtype is not None:
                log_score = log_score.to(dtype)
            if log_pi is None:
                log_pi = _prior(self, process, log_score)
            values = _step_values(alpha, one_minus_alpha, i)
            x = _analytic_draw(log_score, x, values, log_pi, dtype, generator)
        return SamplerOutput(tokens=x, nfe=len(model_times))

    def scheduler_bound(self, bound: SamplingModel) -> "AnalyticScoreScheduler":
        """The step form for ``bound`` (see :class:`AnalyticScoreScheduler`)."""
        self.check(bound)
        return AnalyticScoreScheduler(self, bound)


class AnalyticScoreScheduler(BoundScheduler):
    """The step form of :class:`AnalyticScoreSampler`.

    ``timesteps`` are the grid times the model is called at; ``step`` takes
    ``log_score`` and counts its calls.
    """

    prediction = "log_score"
    supports_prompt = True
    supports_padding = True

    def __init__(self, sampler: AnalyticScoreSampler, model: SamplingModel) -> None:
        super().__init__(sampler, model)
        self.time_grid = sampler.time_grid
        self.dtype = sampler.sampling_dtype
        self.final_step = sampler.final_step
        self._alpha = self._one_minus_alpha = torch.empty(0)
        self._log_pi: Tensor | None = None

    def set_timesteps(
        self,
        num_inference_steps: int | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        self.process = self.begin().process
        grid = grid_with_steps(self.time_grid, num_inference_steps)
        device = torch.device("cpu" if device is None else device)
        times = _analytic_times(grid, self.final_step, device)
        process = cast(HasInterpolatingMarginal, self.process)
        self.timesteps, self._alpha, self._one_minus_alpha = _analytic_schedule(
            self, process, times, self.final_step == "denoise"
        )
        self._log_pi = None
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
        process = cast(HasInterpolatingMarginal, self.process)
        dtype = sampling_dtype(self.dtype)
        log_score = model_output if dtype is None else model_output.to(dtype)
        if self._log_pi is None:
            self._log_pi = _prior(self, process, log_score)
        values = _step_values(self._alpha, self._one_minus_alpha, i)
        x = _analytic_draw(log_score, sample, values, self._log_pi, dtype, generator)
        return step_output(x, return_dict)
