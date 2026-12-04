"""The samplers of the discrete diffusion family (masked and uniform): the
generic ancestral sampler, and SEDD's analytic sampler of a log-score.

Both work on any model whose process satisfies ``HasInterpolatingMarginal``
(masked and uniform diffusion with ``LogLinearInterpolatingSchedule``). Under
absorbing diffusion both take a prompt: a position that is not masked is
carried over by every step, so the prompt's tokens are never changed.
"""

from typing import Any, Literal, cast

import torch
from torch import Tensor

from dlmkit._family import (
    check_interpolating_components,
    check_log_score_components,
    check_prior_log_probs,
)
from dlmkit.functional import sample_categorical, sample_exponential_race
from dlmkit.functional.interpolating import analytic_score_log_probs, reverse_log_probs
from dlmkit.processes.base import GenerativeProcess
from dlmkit.protocols import HasInterpolatingMarginal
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
    generator: torch.Generator | None,
) -> Tensor:
    """One step of the ancestral sampler: the posterior mixture, then a draw."""
    dtype, batch_size = log_probs.dtype, x.shape[0]
    reverse = reverse_log_probs(
        log_probs, x, *(value.to(dtype).expand(batch_size) for value in values), log_pi
    )
    return sample_categorical(reverse, generator=generator)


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

    The last step goes to ``s = 0``, where ``alpha_0 = 1``: the output is clean
    data and ``nfe == num_steps``; the grid's last time does not enter the
    computation.

    The schedule quantities are computed in float64 from the grid times, with
    ``1 - alpha`` from ``schedule.one_minus_alpha`` and ``alpha_s - alpha_t``
    as ``one_minus_alpha(t) - one_minus_alpha(s)``, then rounded to the dtype
    of the prediction. The model is called with the grid times themselves.
    ``log pi`` is computed once per call, at the first step, and checked
    against the process. The draws use
    :func:`dlmkit.functional.sample_categorical` (float32 probabilities).

    With exact predictions each step's per-position distribution is exact
    (the note, 3.4); positions that change in the same step are drawn
    independently. Under uniform diffusion with ``eps > 0`` the start from
    ``pi`` is off the law of ``x_1`` by at most ``L * eps`` in total
    variation. A prompt is taken under absorbing diffusion only.

    Besides the declarations, :meth:`check` rejects a schedule whose class
    overrides ``alpha``, ``alpha_prime`` or ``one_minus_alpha`` of
    ``LogLinearInterpolatingSchedule``, and, for masked diffusion, a
    parameterization that does not list ``"zero_mask_probability"`` in its
    ``guarantees``.

    Args:
        time_grid: A ``TimeGrid`` whose times start at ``t = 1`` and are
            strictly decreasing and in ``(0, 1]``, except that the last may be
            ``0``. ``LinearTimeGrid(T, t_end=0)`` gives ``1, (T - 1)/T, ...,
            1/T, 0``.

    Raises:
        TypeError: If ``time_grid`` is not a ``TimeGrid``.
        ValueError: If the grid's times break the rules above (checked here on
            the CPU, and again on the sampling device when sampling starts);
            at the first step, if ``prior_log_probs`` does not match the
            process or the prediction breaks the rules of
            ``reverse_log_probs``.
    """

    requires = (HasInterpolatingMarginal,)
    requires_prediction = ("log_probs",)
    supports_prompt = True

    def __init__(self, time_grid: TimeGrid) -> None:
        self.time_grid = check_time_grid(time_grid)
        grid_times(self.time_grid, torch.device("cpu"), start_at_one=True)

    def check(self, model: SamplingModel) -> None:
        """Check the declarations, then the family's other conditions.

        Raises:
            IncompatibleComponentsError: If the model's components do not
                provide what this sampler requires, the schedule's class
                overrides a method of ``LogLinearInterpolatingSchedule``, or the
                process is masked and the parameterization does not guarantee
                a zero mask probability.
        """
        super().check(model)
        check_interpolating_components(
            self, process=model.process, parameterization=model.parameterization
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
        times = grid_times(self.time_grid, device, start_at_one=True)
        alpha, one_minus_alpha = _schedule_to_zero(process, times, keep_last=False)
        x = model.process.sample_prior(
            (batch_size, canvas.seq_len), device=device, generator=generator
        )
        x = canvas.place(x)
        log_pi: Tensor | None = None
        num_steps = len(times) - 1
        for i in range(num_steps):
            state = DiffusionState(x=x, t=times[i].expand(batch_size))
            log_probs = predicted(model.predict(state), "log_probs")
            if log_pi is None:
                log_pi = _prior(self, process, log_probs)
            values = _step_values(alpha, one_minus_alpha, i)
            x = _ancestral_draw(log_probs, x, values, log_pi, generator)
        return SamplerOutput(tokens=x, nfe=num_steps)

    def scheduler(self, model: SamplingModel) -> "InterpolatingAncestralScheduler":
        """The step form for ``model`` (an
        :class:`InterpolatingAncestralScheduler`)."""
        self.check(model)
        return InterpolatingAncestralScheduler(
            process=model.process, time_grid=self.time_grid
        ).bind(model)


class InterpolatingAncestralScheduler(BoundScheduler):
    """The step form of :class:`InterpolatingAncestralSampler`.

    ``timesteps`` are the grid's times but the last; ``set_timesteps(n)``
    replaces the number of steps of a ``LinearTimeGrid``. ``step`` takes
    ``log_probs`` and counts its calls.
    """

    prediction = "log_probs"
    supports_prompt = True

    def __init__(self, *, process: GenerativeProcess, time_grid: TimeGrid) -> None:
        self.process = process
        self.time_grid = time_grid
        self.timesteps = torch.empty(0)
        self._alpha = self._one_minus_alpha = torch.empty(0)
        self._log_pi: Tensor | None = None
        self._index = 0

    def set_timesteps(
        self, num_inference_steps: int | None = None, device: Any = None
    ) -> None:
        grid = grid_with_steps(self.time_grid, num_inference_steps)
        device = torch.device("cpu" if device is None else device)
        times = grid_times(grid, device, start_at_one=True)
        process = cast(HasInterpolatingMarginal, self.process)
        self._alpha, self._one_minus_alpha = _schedule_to_zero(
            process, times, keep_last=False
        )
        self.timesteps = times[:-1]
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
        if self._log_pi is None:
            self._log_pi = _prior(self, process, model_output)
        values = _step_values(self._alpha, self._one_minus_alpha, i)
        x = _ancestral_draw(model_output, sample, values, self._log_pi, generator)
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
            state = DiffusionState(x=x, t=model_times[i].expand(batch_size))
            log_score = predicted(model.predict(state), "log_score")
            if dtype is not None:
                log_score = log_score.to(dtype)
            if log_pi is None:
                log_pi = _prior(self, process, log_score)
            values = _step_values(alpha, one_minus_alpha, i)
            x = _analytic_draw(log_score, x, values, log_pi, dtype, generator)
        return SamplerOutput(tokens=x, nfe=len(model_times))

    def scheduler(self, model: SamplingModel) -> "AnalyticScoreScheduler":
        """The step form for ``model`` (see :class:`AnalyticScoreScheduler`)."""
        self.check(model)
        return AnalyticScoreScheduler(
            process=model.process,
            time_grid=self.time_grid,
            sampling_dtype=self.sampling_dtype,
            final_step=self.final_step,
        ).bind(model)


class AnalyticScoreScheduler(BoundScheduler):
    """The step form of :class:`AnalyticScoreSampler`.

    ``timesteps`` are the grid times the model is called at; ``step`` takes
    ``log_score`` and counts its calls.
    """

    prediction = "log_score"
    supports_prompt = True

    def __init__(
        self,
        *,
        process: GenerativeProcess,
        time_grid: TimeGrid,
        sampling_dtype: str | None = None,
        final_step: str = "to_zero",
    ) -> None:
        self.process = process
        self.time_grid = time_grid
        self.dtype = sampling_dtype_option(sampling_dtype)
        self.final_step = final_step
        self.timesteps = torch.empty(0)
        self._alpha = self._one_minus_alpha = torch.empty(0)
        self._log_pi: Tensor | None = None
        self._index = 0

    def set_timesteps(
        self, num_inference_steps: int | None = None, device: Any = None
    ) -> None:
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
