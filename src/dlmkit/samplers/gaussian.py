"""Samplers of Gaussian embedding diffusion (such as Diffusion-LM): ancestral
sampling, and the probability-flow ODE with Euler or Heun steps.

Both work on any model whose process has a Gaussian schedule, whose
representation decodes a continuous state to tokens (``HasTokenDecoding``)
and whose parameterization provides ``x0``. They round the final state with
the model's representation, the one embedding table of the model.
"""

from typing import cast

import torch
from torch import Tensor

from dlmkit import _devices
from dlmkit.functional.gaussian import gaussian_posterior, velocity_from_x0
from dlmkit.protocols import (
    HasDifferentiableGaussianSchedule,
    HasGaussianSchedule,
    HasTokenDecoding,
)
from dlmkit.registry import register
from dlmkit.samplers._options import check_time_grid, grid_times, grid_with_steps
from dlmkit.samplers.base import (
    Canvas,
    Sampler,
    SamplerOutput,
    SamplingModel,
    predicted,
    representation_dim,
)
from dlmkit.samplers.steps import BoundScheduler, StepOutput, step_output
from dlmkit.schedules.gaussian import DifferentiableGaussianSchedule, GaussianSchedule
from dlmkit.schedules.time_grids import TimeGrid
from dlmkit.types import DiffusionState


def _posterior_step(
    x0: Tensor,
    x: Tensor,
    alphas: Tensor,
    sigmas: Tensor,
    times_dtype: torch.dtype,
    i: int,
    float64_posterior: bool,
    generator: torch.Generator | None,
) -> Tensor:
    """A draw from the Gaussian posterior ``q(x_s | x_t, x_0 = x0)`` of step
    ``i``, with the schedule values ``alphas``, ``sigmas`` ``[B, T + 1]``."""
    if float64_posterior:
        # The dtype that the float32 computation gives the state.
        state_dtype = torch.promote_types(
            torch.promote_types(x0.dtype, x.dtype), times_dtype
        )
        mean, std = gaussian_posterior(
            x0.double(),
            x.double(),
            alphas[:, i + 1],
            sigmas[:, i + 1],
            alphas[:, i],
            sigmas[:, i],
        )
        noise = torch.randn(
            x.shape, generator=generator, device=x.device, dtype=x.dtype
        )
        return (mean + std * noise).to(state_dtype)
    mean, std = gaussian_posterior(
        x0, x, alphas[:, i + 1], sigmas[:, i + 1], alphas[:, i], sigmas[:, i]
    )
    noise = torch.randn(x.shape, generator=generator, device=x.device, dtype=x.dtype)
    return mean + std * noise


def _posterior_schedule(
    schedule: GaussianSchedule, times: Tensor, float64_posterior: bool, batch_size: int
) -> tuple[Tensor, Tensor]:
    schedule_times = times.double() if float64_posterior else times
    return (
        schedule.alpha(schedule_times).expand(batch_size, -1),
        schedule.sigma(schedule_times).expand(batch_size, -1),
    )


@register("gaussian_ancestral")
class GaussianAncestralSampler(Sampler):
    """Ancestral (DDPM-style) sampling of Gaussian diffusion over a time grid.

    Starting from the process's prior at the first grid time, each step from
    ``t`` to the next time ``s`` predicts ``x_0`` and draws ``x_s ~ q(x_s |
    x_t, x_0 = prediction)``, the Gaussian posterior of the forward process
    (Ho et al., 2020, "Denoising Diffusion Probabilistic Models"; Li et al.,
    2022, "Diffusion-LM Improves Controllable Text Generation"). The last step
    goes to ``s = 0``, where that posterior is the prediction itself, so the
    final state is the last prediction and ``nfe == num_steps``; it is then
    rounded to the nearest token with ``model.representation.decode``. The
    grid's last time does not enter the computation: the final state is the
    prediction at the second-to-last time, so a grid ending at ``1e-3`` (the
    default of ``LinearTimeGrid``) computes exactly what one ending at ``0``
    with the same other times does, and on a grid whose second-to-last time
    does not approach 0 as the steps increase, the final prediction leaves a
    bias that more steps do not remove.

    With exact predictions of ``E[x_0 | x_t]`` the output distribution is not
    exact: each step replaces the true reverse kernel, a mixture of posteriors
    over the possible ``x_0``, by the single posterior at their mean.

    Precision: by default the schedule values and the posterior are computed
    in float32; the relative error of the posterior's standard deviation grows
    with the number of steps (4e-5 at 1,000 steps on the cosine schedule).
    ``float64_posterior=True`` computes them in float64 from the grid times
    and rounds each new state to the dtype the float32 computation would give
    it. It needs a device that supports float64.

    Args:
        time_grid: A ``TimeGrid`` whose times start at ``t = 1``, the time of
            the prior, and are strictly decreasing and in ``(0, 1]``, except
            that the last may be ``0``.
        float64_posterior: Compute the schedule values and the posterior in
            float64.

    Raises:
        TypeError: If ``time_grid`` is not a ``TimeGrid`` or
            ``float64_posterior`` is not a ``bool``.
        ValueError: If the grid's times break the rules above.
    """

    requires = (HasGaussianSchedule,)
    requires_representation = (HasTokenDecoding,)
    requires_prediction = ("x0",)

    def __init__(self, time_grid: TimeGrid, *, float64_posterior: bool = False) -> None:
        if not isinstance(float64_posterior, bool):
            raise TypeError(
                f"float64_posterior must be a bool, got {float64_posterior!r}"
            )
        self.time_grid = check_time_grid(time_grid)
        self.float64_posterior = float64_posterior
        grid_times(self.time_grid, torch.device("cpu"), start_at_one=True)

    def generate(
        self,
        model: SamplingModel,
        canvas: Canvas,
        *,
        generator: torch.Generator | None = None,
    ) -> SamplerOutput:
        process = cast(HasGaussianSchedule, model.process)
        representation = cast(HasTokenDecoding, model.representation)
        batch_size, device = canvas.batch_size, canvas.device
        times = grid_times(self.time_grid, device, start_at_one=True)
        alphas, sigmas = _posterior_schedule(
            process.schedule, times, self.float64_posterior, batch_size
        )
        x = model.process.sample_prior(
            (batch_size, canvas.seq_len, representation_dim(model)),
            device=device,
            generator=generator,
        )
        num_steps = len(times) - 1
        for i in range(num_steps):
            state = DiffusionState(x=x, t=times[i].expand(batch_size))
            x0 = predicted(model.predict(state), "x0")
            if i == num_steps - 1:
                x = x0
                break
            x = _posterior_step(
                x0, x, alphas, sigmas, times.dtype, i, self.float64_posterior, generator
            )
        return SamplerOutput(
            tokens=representation.decode(x), nfe=num_steps, final_state=x
        )

    def scheduler_bound(self, bound: SamplingModel) -> "GaussianAncestralScheduler":
        """The step form for ``bound`` (see :class:`GaussianAncestralScheduler`)."""
        self.check(bound)
        return GaussianAncestralScheduler(self, bound)


class GaussianAncestralScheduler(BoundScheduler):
    """The step form of :class:`GaussianAncestralSampler`.

    ``timesteps`` are the grid's times but the last; ``step`` takes ``x0``, and
    its last call returns the prediction itself, which ``decode`` rounds to
    tokens with the representation.
    """

    prediction = "x0"

    def __init__(self, sampler: GaussianAncestralSampler, model: SamplingModel) -> None:
        super().__init__(sampler, model)
        self.time_grid = sampler.time_grid
        self.float64_posterior = sampler.float64_posterior
        self._times = torch.empty(0)

    def set_timesteps(
        self,
        num_inference_steps: int | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        model = self.begin()
        self.schedule = cast(HasGaussianSchedule, model.process).schedule
        self.representation = cast(HasTokenDecoding, model.representation)
        grid = grid_with_steps(self.time_grid, num_inference_steps)
        device = torch.device("cpu" if device is None else device)
        times = grid_times(grid, device, start_at_one=True)
        self._times = times
        self.timesteps = times[:-1]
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
        if i == len(self._times) - 2:
            return step_output(model_output, return_dict)
        alphas, sigmas = _posterior_schedule(
            self.schedule, self._times, self.float64_posterior, sample.shape[0]
        )
        x = _posterior_step(
            model_output,
            sample,
            alphas,
            sigmas,
            self._times.dtype,
            i,
            self.float64_posterior,
            generator,
        )
        return step_output(x, return_dict)

    def decode(self, sample: Tensor) -> Tensor:
        """The tokens nearest to the final state."""
        return self.representation.decode(sample)


_METHODS = ("euler", "heun")
# How far the schedule's values at t = 1 may be from alpha = 0, sigma = 1. The
# sampler supports only schedules that end there; the process draws the prior
# sigma(1) N(0, I) itself, so a scale accepted within this tolerance is still
# drawn correctly. The cosine schedule's float64 alpha(1) is about 6.1e-17.
_PRIOR_TOLERANCE = 1e-6


def _schedule_values(
    schedule: DifferentiableGaussianSchedule, times: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """``alpha``, ``sigma``, ``alpha'``, ``sigma'`` at float64 ``times``, on the
    device where float64 is computed (the CPU for a device without float64)."""
    t = times.to(_devices.float64_device(times.device)).double()
    return (
        schedule.alpha(t),
        schedule.sigma(t),
        schedule.alpha_prime(t),
        schedule.sigma_prime(t),
    )


def _check_schedule(schedule: DifferentiableGaussianSchedule, times: Tensor) -> None:
    """Check the schedule at the times the sampler uses (all but the last).

    Raises:
        ValueError: If a value is not finite, ``sigma`` or ``D = alpha
            sigma' - alpha' sigma`` is not positive, or ``alpha`` is negative
            at one of these times, or ``alpha(1)`` is not 0 or ``sigma(1)``
            not 1 within the tolerance.
    """
    used = times[:-1]
    alpha, sigma, alpha_prime, sigma_prime = _schedule_values(schedule, used)
    name = type(schedule).__name__
    d = alpha * sigma_prime - alpha_prime * sigma
    checks = (
        ("alpha", alpha, torch.isfinite(alpha) & (alpha >= 0), "finite and >= 0"),
        ("sigma", sigma, torch.isfinite(sigma) & (sigma > 0), "finite and > 0"),
        ("alpha_prime", alpha_prime, torch.isfinite(alpha_prime), "finite"),
        ("sigma_prime", sigma_prime, torch.isfinite(sigma_prime), "finite"),
        (
            "alpha * sigma_prime - alpha_prime * sigma",
            d,
            torch.isfinite(d) & (d > 0),
            "finite and > 0",
        ),
    )
    for quantity, values, good, rule in checks:
        if not bool(good.all()):
            i = int((~good).nonzero()[0, 0])
            raise ValueError(
                f"{name}: {quantity} must be {rule} at the times the sampler uses, "
                f"got {values[i].item()} at t = {used[i].item()}"
            )
    one = torch.ones(
        1, dtype=torch.float64, device=_devices.float64_device(used.device)
    )
    alpha_1, sigma_1 = float(schedule.alpha(one)[0]), float(schedule.sigma(one)[0])
    if not (abs(alpha_1) <= _PRIOR_TOLERANCE and abs(sigma_1 - 1) <= _PRIOR_TOLERANCE):
        raise ValueError(
            f"{name}: the sampler supports only schedules with alpha(1) = 0 and "
            f"sigma(1) = 1 (within {_PRIOR_TOLERANCE}), got alpha(1) = {alpha_1}, "
            f"sigma(1) = {sigma_1}"
        )


class _Flow:
    """The probability-flow ODE on a grid: the velocity that a prediction of
    ``x_0`` implies, and the Euler and Heun updates, in float64 (on the CPU for
    a device without float64), the state rounded to its dtype after each
    update."""

    def __init__(self, schedule: DifferentiableGaussianSchedule, times: Tensor) -> None:
        self.times = times
        # The last time is never used, so the schedule is not evaluated there.
        self.values = _schedule_values(schedule, times[:-1])

    def velocity(self, x0: Tensor, x: Tensor, i: int) -> Tensor:
        work = _devices.float64_device(x.device)
        batch = x.shape[0]
        alpha, sigma, alpha_prime, sigma_prime = self.values
        return velocity_from_x0(
            x0.to(work).double(),
            x.to(work).double(),
            alpha[i].expand(batch),
            sigma[i].expand(batch),
            alpha_prime[i].expand(batch),
            sigma_prime[i].expand(batch),
        )

    def advance(self, x: Tensor, velocity: Tensor, i: int) -> Tensor:
        """``x + h velocity`` over interval ``i``, rounded to the dtype of ``x``."""
        work = _devices.float64_device(x.device)
        h = self.times[i + 1].to(work).double() - self.times[i].to(work).double()
        return (x.to(work).double() + h * velocity).to(x.dtype).to(x.device)


@register("gaussian_ode")
class GaussianODESampler(Sampler):
    """Deterministic sampling of the probability-flow ODE over a time grid.

    Starting from the process's prior at ``t = 1``, the sampler integrates
    ``dx/dt = u(x, t)``, the velocity ``(sigma' x - D x0) / sigma`` that the
    model's prediction of ``x_0`` implies (``velocity_from_x0``), backwards in
    time over the grid: with Euler steps or with Heun's second-order steps (an
    Euler prediction and a trapezoidal correction, the structure of Algorithm 1
    of Karras et al., 2022, "Elucidating the Design Space of Diffusion-Based
    Generative Models", applied in this library's time ``t``). With exact
    predictions of ``E[x_0 | x_t]`` this is the probability-flow ODE of the
    forward process (Song et al., 2021) and the flow of conditional flow
    matching on the Gaussian path (Lipman et al., 2023).

    The last interval is not integrated: the final state is the prediction of
    ``x_0`` at the last time used, and the grid's last time does not enter the
    computation (``nfe`` is the number of steps with Euler and ``2 * steps -
    1`` with Heun). The state is then rounded with
    ``model.representation.decode``. On a grid whose last time used does not
    approach 0 as the steps increase (the default ``t_end = 1e-3`` of
    ``LinearTimeGrid``), the final prediction leaves a bias that more steps do
    not remove.

    Precision: the schedule is evaluated in float64 at the grid times, and
    each step's arithmetic is float64 (on the CPU for a device without
    float64); the state is rounded to its dtype after every step.

    Checks when sampling starts, before the first model call: the components
    (``IncompatibleComponentsError``), the grid on the sampling device, and
    the schedule at every time used: finite values, ``sigma > 0``, ``D > 0``
    and ``alpha >= 0``, and ``|alpha(1)|``, ``|sigma(1) - 1|`` at most 1e-6
    (``ValueError``). The last check refuses ``LinearGaussianSchedule`` with
    a ``noise_scale`` outside that tolerance of 1, ELF's path
    (``noise_scale=2``) included, although the ODE itself holds for any
    scale; ``ELFSampler`` samples that
    path (``docs/continuous-diffusion.md``, 7.2).

    Args:
        time_grid: A ``TimeGrid`` whose times start at ``t = 1``, strictly
            decreasing in ``(0, 1]``, the last of which may be ``0``.
        method: ``"euler"`` or ``"heun"``.

    Raises:
        TypeError: If ``time_grid`` is not a ``TimeGrid`` or ``method`` is
            not a string.
        ValueError: If ``method`` is not one of the two, or the grid's times
            break the rules above.
    """

    requires = (HasDifferentiableGaussianSchedule,)
    requires_representation = (HasTokenDecoding,)
    requires_prediction = ("x0",)

    def __init__(self, time_grid: TimeGrid, *, method: str = "euler") -> None:
        if not isinstance(method, str):
            raise TypeError(f"method must be a string, got {method!r}")
        if method not in _METHODS:
            raise ValueError(f"method must be one of {_METHODS}, got {method!r}")
        self.time_grid = check_time_grid(time_grid)
        self.method = method
        grid_times(self.time_grid, torch.device("cpu"), start_at_one=True)

    def generate(
        self,
        model: SamplingModel,
        canvas: Canvas,
        *,
        generator: torch.Generator | None = None,
    ) -> SamplerOutput:
        schedule = cast(HasDifferentiableGaussianSchedule, model.process).schedule
        representation = cast(HasTokenDecoding, model.representation)
        batch_size, device = canvas.batch_size, canvas.device
        times = grid_times(self.time_grid, device, start_at_one=True)
        _check_schedule(schedule, times)
        x = model.process.sample_prior(
            (batch_size, canvas.seq_len, representation_dim(model)),
            device=device,
            generator=generator,
        )

        def predict_x0(x: Tensor, i: int) -> Tensor:
            state = DiffusionState(x=x, t=times[i].expand(batch_size))
            return predicted(model.predict(state), "x0")

        flow = _Flow(schedule, times)
        calls = 0
        last = len(times) - 2
        for i in range(last):
            v1 = flow.velocity(predict_x0(x, i), x, i)
            calls += 1
            if self.method == "euler":
                x = flow.advance(x, v1, i)
            else:
                x_star = flow.advance(x, v1, i)
                v2 = flow.velocity(predict_x0(x_star, i + 1), x_star, i + 1)
                calls += 1
                x = flow.advance(x, (v1 + v2) / 2, i)
        final = predict_x0(x, last)
        return SamplerOutput(
            tokens=representation.decode(final), nfe=calls + 1, final_state=final
        )

    def scheduler_bound(self, bound: SamplingModel) -> "GaussianODEScheduler":
        """The step form for ``bound`` (see :class:`GaussianODEScheduler`)."""
        self.check(bound)
        return GaussianODEScheduler(self, bound)


class GaussianODEScheduler(BoundScheduler):
    """The step form of :class:`GaussianODESampler`.

    Heun follows the pattern of Diffusers' second-order schedulers: the model
    is called twice per interval, ``timesteps`` lists each interval's two
    times, and the scheduler keeps the first velocity and the state before the
    interval between the two calls. The last call returns the prediction
    itself, which ``decode`` rounds to tokens.
    """

    prediction = "x0"

    def __init__(self, sampler: GaussianODESampler, model: SamplingModel) -> None:
        super().__init__(sampler, model)
        self.time_grid = sampler.time_grid
        self.method = sampler.method
        self.order = 2 if sampler.method == "heun" else 1
        self._plan: list[tuple[int, str]] = []
        self._before: Tensor | None = None
        self._first: Tensor | None = None

    def set_timesteps(
        self,
        num_inference_steps: int | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        model = self.begin()
        self.schedule = cast(HasDifferentiableGaussianSchedule, model.process).schedule
        self.representation = cast(HasTokenDecoding, model.representation)
        grid = grid_with_steps(self.time_grid, num_inference_steps)
        device = torch.device("cpu" if device is None else device)
        times = grid_times(grid, device, start_at_one=True)
        _check_schedule(self.schedule, times)
        self._flow = _Flow(self.schedule, times)
        last = len(times) - 2
        if self.method == "euler":
            plan = [(i, "euler") for i in range(last)]
        else:
            plan = [
                entry
                for i in range(last)
                for entry in ((i, "first"), (i + 1, "second"))
            ]
        self._plan = [*plan, (last, "final")]
        self.timesteps = torch.stack([times[i] for i, _ in self._plan])
        self._index = 0
        self._before = self._first = None

    def step(
        self,
        model_output: Tensor,
        timestep: Tensor,
        sample: Tensor,
        *,
        generator: torch.Generator | None = None,
        return_dict: bool = True,
    ) -> StepOutput | tuple[Tensor]:
        i, kind = self._plan[self._index]
        self._index += 1
        flow = self._flow
        if kind == "final":
            return step_output(model_output, return_dict)
        velocity = flow.velocity(model_output, sample, i)
        if kind == "euler":
            return step_output(flow.advance(sample, velocity, i), return_dict)
        if kind == "first":
            self._before, self._first = sample, velocity
            return step_output(flow.advance(sample, velocity, i), return_dict)
        before, first = self._before, self._first
        assert before is not None and first is not None  # set by the first call
        self._before = self._first = None
        return step_output(
            flow.advance(before, (first + velocity) / 2, i - 1), return_dict
        )

    def decode(self, sample: Tensor) -> Tensor:
        """The tokens nearest to the final state."""
        return self.representation.decode(sample)
