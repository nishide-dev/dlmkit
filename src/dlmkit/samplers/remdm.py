"""The remasking sampler of masked diffusion (ReMDM).

Ancestral sampling of masked diffusion in which a decoded token may be
remasked, from the remasking posterior of Wang et al. (2025), "Remasking
Discrete Diffusion Models with Inference-Time Scaling"
(``docs/discrete-diffusion.md``, section 7.3).
"""

from dataclasses import dataclass
from typing import Literal, cast

import torch
from torch import Tensor

from dlmkit.functional.masked import (
    REMASKING_SCHEDULES,
    argmax_unmask,
    loop_alpha,
    remask_probability,
    remasking_step,
    remasking_unmask_probability,
)
from dlmkit.protocols import HasMaskingSchedule
from dlmkit.registry import register
from dlmkit.samplers._options import (
    check_time_grid,
    grid_with_steps,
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
from dlmkit.samplers.masked import (
    _check_non_increasing,
    _filtered,
    _final_times,
)
from dlmkit.samplers.steps import BoundScheduler, StepOutput, step_output
from dlmkit.schedules.interpolating import InterpolatingSchedule
from dlmkit.schedules.time_grids import TimeGrid
from dlmkit.types import DiffusionState


@dataclass(frozen=True)
class _Loop:
    """The loop strategy's settings."""

    t_on: float
    t_off: float
    alpha_on: float


def _loop_steps(times: Tensor, loop: _Loop, where: str) -> Tensor:
    """``[num_steps]`` bool: the steps whose two ends lie in ``[t_off, t_on]``
    (compared in the times' dtype), where ``alpha`` is held at ``alpha_on``.

    Raises:
        ValueError: If the grid does not start after ``t_on``, does not end
            before ``t_off``, or has no step inside the loop.
    """
    if not bool(times[0] > loop.t_on):
        raise ValueError(
            f"the loop needs the grid to start after t_on = {loop.t_on}, so that "
            f"its all-mask start comes before the loop; {where} starts at "
            f"{times[0].item()}"
        )
    if not bool(times[-1] < loop.t_off):
        raise ValueError(
            f"the loop needs the grid to end before t_off = {loop.t_off}, so that "
            f"the steps after the loop reveal the rest; {where} ends at "
            f"{times[-1].item()}"
        )
    inside = (times <= loop.t_on) & (times >= loop.t_off)
    steps = inside[:-1] & inside[1:]
    if not bool(steps.any()):
        raise ValueError(
            f"no step of {where} lies inside the loop [t_off, t_on] = "
            f"[{loop.t_off}, {loop.t_on}], so it would never remask; use a finer "
            "grid or a wider loop"
        )
    return steps


@dataclass(frozen=True)
class _Plan:
    """What every step of a run uses, computed before the first draw.

    ``alphas`` are ``alpha`` at the grid times and ``model_times`` the times
    the model is called at, one per grid time (the last is used only by
    ``"argmax"``); ``unmask`` and ``remask`` are the probabilities of each
    step, ``[num_steps]``."""

    alphas: Tensor
    model_times: Tensor
    unmask: Tensor
    remask: Tensor

    @property
    def num_steps(self) -> int:
        return self.unmask.shape[0]


def _plan(
    sampler: "ReMDMSampler",
    time_grid: TimeGrid,
    schedule: InterpolatingSchedule,
    device: torch.device,
) -> _Plan:
    """The run's plan on ``device``, checked."""
    dtype = sampling_dtype(sampler.sampling_dtype)
    name = f"time_grid {type(time_grid).__name__}"
    loop = sampler._loop
    times = _final_times(time_grid, sampler.final_step, device)
    exact = times if dtype is None else times.to(dtype)
    if loop is None:
        alphas = schedule.alpha(exact)
        model_times = times
        remasking = torch.ones(len(times) - 1, dtype=torch.bool, device=device)
    else:
        alpha_one = float(
            schedule.alpha(torch.ones((), dtype=exact.dtype, device=device))
        )
        alphas = loop_alpha(
            exact,
            t_on=loop.t_on,
            t_off=loop.t_off,
            alpha_on=loop.alpha_on,
            alpha_one=alpha_one,
        )
        remasking = _loop_steps(exact, loop, name)
        model_times = schedule.time_at_masked_fraction(1 - alphas).to(times.dtype)
    # One rule for the start and every later step: a step starts from a state
    # with masks, so alpha is below 1 at the start of every step (the last
    # grid time may have alpha = 1). It also keeps the reveal probability's
    # denominator 1 - alpha(t) away from 0.
    full = alphas[:-1] >= 1
    if bool(full.any()):
        i = int(full.nonzero()[0])
        raise ValueError(
            f"alpha must be below 1 at the start of every step, but it is "
            f"{alphas[i].item()} at grid time {times[i].item()} (in the sampling "
            "dtype): a step from alpha = 1 would start with nothing masked, and "
            "its reveal probability would be 0 / 0"
        )
    rise = alphas[1:] < alphas[:-1]
    if bool(rise.any()):
        i = int(rise.nonzero()[0])
        raise ValueError(
            f"alpha must not decrease along the grid, but it falls from "
            f"{alphas[i].item()} at grid time {times[i].item()} to "
            f"{alphas[i + 1].item()} at {times[i + 1].item()}"
        )
    alpha_t, alpha_s = alphas[:-1], alphas[1:]
    sigma = remask_probability(alpha_s, alpha_t, sampler.eta, sampler.sigma_schedule)
    sigma = torch.where(remasking, sigma, torch.zeros_like(sigma))
    unmask = remasking_unmask_probability(alpha_s, alpha_t, sigma)
    if sampler.final_step == "reveal":
        # The last step reveals every masked position and remasks nothing,
        # so no generated position ends masked.
        unmask = torch.cat([unmask[:-1], torch.ones_like(unmask[-1:])])
        sigma = torch.cat([sigma[:-1], torch.zeros_like(sigma[-1:])])
    if not bool(torch.isfinite(unmask).all() and torch.isfinite(sigma).all()):
        raise ValueError(
            "the planned reveal and remasking probabilities are not all finite; "
            "nothing was drawn"
        )
    return _Plan(alphas=alphas, model_times=model_times, unmask=unmask, remask=sigma)


def _step(
    plan: _Plan,
    i: int,
    log_probs: Tensor,
    x: Tensor,
    remaskable: Tensor | None,
    mask_token_id: int,
    top_p: float | None,
    dtype: torch.dtype | None,
    generator: torch.Generator | None,
) -> Tensor:
    """Step ``i`` of the plan on the prediction ``log_probs``."""
    batch_size = x.shape[0]
    return remasking_step(
        _filtered(log_probs, x, mask_token_id, top_p, dtype),
        x,
        plan.unmask[i].expand(batch_size),
        plan.remask[i].expand(batch_size),
        mask_token_id,
        remaskable=remaskable,
        generator=generator,
        dtype=dtype,
    )


@register("remdm")
class ReMDMSampler(Sampler):
    """Ancestral sampling of masked diffusion with remasking (ReMDM).

    Wang et al. (2025), "Remasking Discrete Diffusion Models with
    Inference-Time Scaling" (``docs/discrete-diffusion.md``, section 7.3).
    Each step from grid time ``t`` to the next time ``s`` predicts the clean
    tokens, reveals each masked position with probability ``(alpha(s) - (1 -
    sigma) alpha(t)) / (1 - alpha(t))``, drawing its token from the
    prediction, and remasks each decoded generated position with probability
    ``sigma`` (a decoded token is kept or remasked, never replaced; the
    functions are :func:`~dlmkit.functional.masked.remask_probability`,
    :func:`~dlmkit.functional.masked.remasking_unmask_probability` and
    :func:`~dlmkit.functional.masked.remasking_step`). ``sigma`` follows
    ``sigma_schedule``:

    - ``"max_capped"`` (the default): ``min(eta, (1 - alpha(s)) / alpha(t))``;
    - ``"rescaled"``: ``eta * sigma_max``, ``sigma_max = min(1, (1 - alpha(s))
      / alpha(t))`` (1 where ``alpha(t) = 0``), the largest ``sigma`` for which
      the step is a distribution.

    Without ``t_on``, ``t_off`` and ``alpha_on``, ``alpha`` is the model's
    schedule at the grid times, as in ``MaskedAncestralSampler``, and every
    step may remask. With them (all three or none), the loop strategy:
    ``alpha`` at a grid time is
    :func:`~dlmkit.functional.masked.loop_alpha` (from the schedule's
    ``alpha(1)`` at grid time 1 to ``alpha_on`` at ``t_on``, held at
    ``alpha_on`` down to ``t_off``, then to 1 at grid time 0), evaluated at
    both ends of each step; only the steps whose two ends lie in ``[t_off,
    t_on]`` (where ``alpha(s) = alpha(t) = alpha_on``) remask, and the others
    are ancestral steps between the loop's ``alpha`` values. The model is
    called at the schedule's time of each step's ``alpha``
    (``schedule.time_at_masked_fraction(1 - alpha)``). The grid must start
    after ``t_on``, end before ``t_off`` and have at least one step inside
    the loop.

    ``final_step`` resolves the end as in ``MaskedAncestralSampler``:

    - ``"reveal"`` (the default): the last grid step reveals every masked
      position with probability 1 and remasks nothing, so no generated
      position ends masked when the prediction puts no probability on the
      mask token (a position that draws the mask stays masked, see below).
      ``nfe == num_steps``.
    - ``"argmax"``: the last grid step is an ordinary step, which may remask;
      the model is then called once more, on that state, at the model time
      of the grid's last time (the grid time itself without the loop; with
      the loop, the schedule's time at ``loop_alpha`` of it), and every
      position still masked (left by the grid or remasked
      in its last step) takes the argmax of that prediction
      (:func:`~dlmkit.functional.masked.argmax_unmask`). ``nfe == num_steps
      + 1``. It needs a last grid time above 0.

    Every step is one model call on the current state: nothing is reused
    from an earlier call, also when a step changes nothing.

    With ``eta = 0`` and no loop, every draw, the tokens, ``nfe`` and the
    generator's state after the run are those of
    ``MaskedAncestralSampler(time_grid, top_p=..., sampling_dtype=...,
    final_step=...)`` bit for bit. With the loop and ``eta = 0``, the steps
    are ``MaskedAncestralSampler``'s steps between the loop's ``alpha``
    values instead of the schedule's: the steps inside the loop reveal and
    remask nothing, but each still costs a call and draws.

    What is not claimed: with exact predictions, ``"reveal"`` and no nucleus
    filtering (``top_p`` unset or 1) the output distribution is exact when
    the target factorizes over positions; otherwise no exactness is claimed
    (``"argmax"`` replaces the draw at the positions left masked with the
    mode, which is not a draw from the model's distribution). Positions
    that change in the same step are drawn independently, and with fixed
    ``eta`` the number of changes per step does not vanish as the grid is
    refined. One comparison with published numbers (ReMDM's Table 1 at
    ``T = 128``, ``eta = 0.04``, ``top_p = 0.9``) was registered and gave
    "not reproduced"; an exploratory follow-up of it is on the benchmarks
    page (``docs/concepts/evaluation/benchmarks.md``).

    A prompt is kept as in ``MaskedAncestralSampler``: its positions are
    decoded from the start and are never remasked, so no step changes them.
    The sampler has no end-of-sequence rule: a generated token can be
    remasked until the last step, so no generated position is committed
    before the run ends.

    ``top_p`` and ``sampling_dtype`` are those of ``MaskedAncestralSampler``
    (the nucleus restricts the draws of the grid steps, not the
    ``"argmax"`` call; the draws are made in ``sampling_dtype``).

    The prediction is assumed to put no probability on the mask token at
    masked positions, as ``SUBSParameterization``'s does; as in
    ``MaskedAncestralSampler``, this is not checked, and a position that
    draws the mask stays masked. The masked fraction after each step is
    ``1 - alpha(s)`` in expectation only under that assumption.

    Args:
        time_grid: A ``TimeGrid`` as for ``MaskedAncestralSampler``.
        eta: ``eta_cap`` or ``eta_rescale``, a number in ``[0, 1]``.
        sigma_schedule: ``"max_capped"`` or ``"rescaled"``.
        t_on: Grid time at which the loop starts, with ``t_off < t_on < 1``;
            ``None`` without the loop.
        t_off: Grid time at which the loop ends, above 0; ``None`` without
            the loop.
        alpha_on: ``alpha`` held during the loop, in ``(0, 1)``; it must be
            above the model's ``alpha(1)``. ``None`` without the loop.
        top_p: Nucleus filtering, in ``(0, 1]``; ``None`` or 1 for none.
        sampling_dtype: ``None``, ``"float32"`` or ``"float64"``.
        final_step: ``"reveal"`` or ``"argmax"``.

    Raises:
        TypeError: If ``time_grid`` is not a ``TimeGrid``.
        ValueError: If an option is outside the ranges above, only some of
            the loop's settings are given, the grid breaks
            ``MaskedAncestralSampler``'s rules, or, with the loop, the grid
            does not start after ``t_on``, end before ``t_off`` or have a
            step inside the loop (checked here on the CPU and again on the
            sampling device). When sampling starts, ``ValueError`` if the
            model's ``alpha`` decreases along the grid or is 1 at the start
            of a step (in the sampling dtype; at the first grid time, or in
            the loop when ``alpha_on`` rounds to 1), or, with the loop, if
            the schedule's ``alpha`` rises on ``[0, 1]`` or has ``alpha(1)``
            not below ``alpha_on``.
    """

    requires = (HasMaskingSchedule,)
    requires_prediction = ("log_probs",)
    supports_prompt = True
    supports_padding = True

    def __init__(
        self,
        time_grid: TimeGrid,
        *,
        eta: float,
        sigma_schedule: Literal["max_capped", "rescaled"] = "max_capped",
        t_on: float | None = None,
        t_off: float | None = None,
        alpha_on: float | None = None,
        top_p: float | None = None,
        sampling_dtype: str | torch.dtype | None = None,
        final_step: Literal["reveal", "argmax"] = "reveal",
    ) -> None:
        self.time_grid = check_time_grid(time_grid)
        if not 0 <= float(eta) <= 1:
            raise ValueError(f"eta must be in [0, 1], got {eta!r}")
        self.eta = float(eta)
        if sigma_schedule not in REMASKING_SCHEDULES:
            raise ValueError(
                f"sigma_schedule must be one of {REMASKING_SCHEDULES}, got "
                f"{sigma_schedule!r}"
            )
        self.sigma_schedule: Literal["max_capped", "rescaled"] = sigma_schedule
        settings = (t_on, t_off, alpha_on)
        if any(v is None for v in settings) and any(v is not None for v in settings):
            raise ValueError(
                "the loop needs t_on, t_off and alpha_on together, got "
                f"t_on={t_on!r}, t_off={t_off!r}, alpha_on={alpha_on!r}"
            )
        self.t_on = None if t_on is None else float(t_on)
        self.t_off = None if t_off is None else float(t_off)
        self.alpha_on = None if alpha_on is None else float(alpha_on)
        self._loop: _Loop | None = None
        if (
            self.t_on is not None
            and self.t_off is not None
            and self.alpha_on is not None
        ):
            if not 0 < self.t_off < self.t_on < 1:
                raise ValueError(
                    f"need 0 < t_off < t_on < 1, got t_on={t_on!r}, t_off={t_off!r}"
                )
            if not 0 < self.alpha_on < 1:
                raise ValueError(f"alpha_on must be in (0, 1), got {alpha_on!r}")
            self._loop = _Loop(self.t_on, self.t_off, self.alpha_on)
        self.top_p = top_p_option(top_p)
        self.sampling_dtype = sampling_dtype_option(sampling_dtype)
        if final_step not in ("reveal", "argmax"):
            raise ValueError(
                f"final_step must be 'reveal' or 'argmax', got {final_step!r}"
            )
        self.final_step: Literal["reveal", "argmax"] = final_step
        times = _final_times(self.time_grid, final_step, torch.device("cpu"))
        if self._loop is not None:
            _loop_steps(times, self._loop, f"time_grid {type(time_grid).__name__}")

    def check(self, model: SamplingModel) -> None:
        """Check the declarations, then, with the loop, the model's schedule.

        Raises:
            IncompatibleComponentsError: If the model's components do not
                provide what this sampler requires.
            ValueError: With the loop, if the schedule's ``alpha`` rises or
                is not finite on a grid over ``[0, 1]`` (the loop calls the
                model at the inverse of ``alpha``), or its ``alpha(1)`` is
                not below ``alpha_on``.
        """
        super().check(model)
        if self._loop is None:
            return
        schedule = cast(HasMaskingSchedule, model.process).schedule
        _check_non_increasing(schedule)
        tensors = [*schedule.parameters(), *schedule.buffers()]
        device = tensors[0].device if tensors else torch.device("cpu")
        alpha_one = float(schedule.alpha(torch.ones((), device=device)))
        if not alpha_one < self._loop.alpha_on:
            raise ValueError(
                f"alpha_on = {self._loop.alpha_on} must be above the schedule's "
                f"alpha(1) = {alpha_one}: the loop rises from alpha(1) to alpha_on"
            )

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
        plan = _plan(self, self.time_grid, process.schedule, device)
        x = model.process.sample_prior(
            (batch_size, canvas.seq_len), device=device, generator=generator
        )
        x = canvas.place(x)
        remaskable = None if canvas.prompt_mask is None else ~canvas.prompt_mask
        for i in range(plan.num_steps):
            state = DiffusionState(
                x=x,
                t=plan.model_times[i].expand(batch_size),
                attention_mask=canvas.attention_mask,
            )
            log_probs = predicted(model.predict(state), "log_probs")
            x = _step(
                plan,
                i,
                log_probs,
                x,
                remaskable,
                process.mask_token_id,
                self.top_p,
                dtype,
                generator,
            )
        if self.final_step == "reveal":
            return SamplerOutput(tokens=x, nfe=plan.num_steps)
        state = DiffusionState(
            x=x,
            t=plan.model_times[-1].expand(batch_size),
            attention_mask=canvas.attention_mask,
        )
        log_probs = predicted(model.predict(state), "log_probs")
        if dtype is not None:
            log_probs = log_probs.to(dtype)
        x = argmax_unmask(log_probs, x, process.mask_token_id)
        return SamplerOutput(tokens=x, nfe=plan.num_steps + 1)

    def scheduler(self, model: SamplingModel) -> "ReMDMScheduler":
        """The step form for ``model`` (see :class:`ReMDMScheduler`)."""
        self.check(model)
        return ReMDMScheduler(self, model)


class ReMDMScheduler(BoundScheduler):
    """The step form of :class:`ReMDMSampler`.

    ``timesteps`` are the model times of the calls: those of the grid steps,
    and with ``"argmax"`` the time of the last grid time (the argmax call).
    ``set_timesteps(n)`` replaces the number of steps of a ``LinearTimeGrid``
    (with the loop, the new grid must still satisfy the loop's rules). It
    takes the fixed positions (``fixed_positions``), which are never
    remasked; the generic loop and the Diffusers bridge pass them, and
    without them every decoded position may be remasked. With ``eta`` above
    0 it declares ``edits_decoded_positions = True`` (a step may remask a
    decoded token), which the Diffusers bridge refuses when it is built: its
    pipeline cannot tell an edit from a reveal. ``step`` takes
    ``log_probs`` and counts its calls: the ``k``-th call after
    ``set_timesteps`` is step ``k``.
    """

    prediction = "log_probs"
    supports_prompt = True
    supports_padding = True

    def __init__(self, sampler: ReMDMSampler, model: SamplingModel) -> None:
        super().__init__(sampler, model)
        self._sampler = sampler
        # A step may change a decoded token (remask it) when eta is above 0.
        self.edits_decoded_positions = sampler.eta > 0
        self._plan: _Plan | None = None
        self._remaskable: Tensor | None = None

    def set_timesteps(
        self,
        num_inference_steps: int | None = None,
        device: str | torch.device | None = None,
        *,
        fixed_positions: Tensor | None = None,
    ) -> None:
        process = cast(HasMaskingSchedule, self.begin().process)
        self.mask_token_id = process.mask_token_id
        grid = grid_with_steps(self._sampler.time_grid, num_inference_steps)
        device = torch.device("cpu" if device is None else device)
        self._plan = _plan(self._sampler, grid, process.schedule, device)
        times = self._plan.model_times
        self.timesteps = times[:-1] if self._sampler.final_step == "reveal" else times
        self._remaskable = None if fixed_positions is None else ~fixed_positions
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
        plan = self._plan
        if plan is None:
            raise ValueError("call set_timesteps before step")
        i = self._index
        self._index += 1
        dtype = sampling_dtype(self._sampler.sampling_dtype)
        if i == plan.num_steps:  # the argmax call of final_step "argmax"
            log_probs = model_output if dtype is None else model_output.to(dtype)
            return step_output(
                argmax_unmask(log_probs, sample, self.mask_token_id), return_dict
            )
        x = _step(
            plan,
            i,
            model_output,
            sample,
            self._remaskable,
            self.mask_token_id,
            self._sampler.top_p,
            dtype,
            generator,
        )
        return step_output(x, return_dict)
