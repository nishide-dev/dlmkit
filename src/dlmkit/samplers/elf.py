"""The sampler of ELF (Embedded Language Flows; Hu et al., 2026).

It works on a model whose network reads ``ELFState`` states (``state_type``),
whose process is Gaussian with a ``LinearGaussianSchedule``, whose
representation satisfies ``HasUnembedding`` and whose parameterization is
``X0Parameterization``.
"""

import math
from typing import SupportsFloat, cast

import torch
from torch import Tensor

from dlmkit import _devices
from dlmkit._validation import nonnegative_finite, positive_int
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.gaussian import (
    elf_flow_step,
    elf_renoise,
    elf_renoise_time,
    elf_time_grid,
    elf_velocity,
)
from dlmkit.objectives.elf import ELFState
from dlmkit.parameterizations.x0 import X0Parameterization
from dlmkit.protocols import HasGaussianSchedule, HasUnembedding
from dlmkit.registry import register
from dlmkit.samplers.base import (
    Canvas,
    Sampler,
    SamplerOutput,
    SamplingModel,
    predicted,
    representation_dim,
)
from dlmkit.samplers.steps import BoundScheduler, StepOutput, step_output
from dlmkit.schedules.gaussian import LinearGaussianSchedule

# ELF's grid draws its own time tau = 1 - t from sigmoid(N(-1.5, 0.8^2)), the
# distribution of its training times; in this library's time that is
# sigmoid(N(1.5, 0.8^2)).
_GRID_LOCATION = 1.5
_GRID_SCALE = 0.8
# The lower clip of the velocity's denominator.
_MIN_TIME = 0.05


class _ELFFlow:
    """One call's arithmetic of ELF's sampler: the states the model is called
    on and the flow steps between them.

    Each interval from ``grid[i]`` to ``grid[i + 1]`` but the last first steps
    back toward noise (drawing a standard normal tensor of the state's shape),
    then follows the flow from the stepped-back state with the prediction. The
    arithmetic is float64 (on the CPU for a device without float64); the
    states are rounded to the dtype of the prior's draw.
    """

    def __init__(
        self,
        grid: Tensor,
        *,
        gamma: float,
        guidance_scale: float,
        noise_scale: float,
    ) -> None:
        self.grid = grid
        self.num_steps = len(grid) - 1
        self.gamma = gamma
        self.guidance_scale = guidance_scale
        self.noise_scale = noise_scale
        self.previous: Tensor | None = None
        self.back: tuple[Tensor, Tensor] | None = None

    def _state(self, x: Tensor, t: Tensor, decode: bool, condition: Tensor) -> ELFState:
        batch_size, device = x.shape[0], x.device
        return ELFState(
            x=x,
            t=t.to(device=device, dtype=torch.float32).expand(batch_size),
            decode=torch.full((batch_size,), decode, dtype=torch.bool, device=device),
            self_condition=condition,
            guidance_scale=torch.full(
                (batch_size,), self.guidance_scale, dtype=torch.float32, device=device
            ),
        )

    def flow_state(
        self, z: Tensor, i: int, generator: torch.Generator | None
    ) -> ELFState:
        """The state of interval ``i``'s model call (re-noising ``z`` first,
        except in the last interval)."""
        t, t_next = self.grid[i : i + 1], self.grid[i + 1 : i + 2]
        if i < self.num_steps - 1:
            device, dtype = z.device, z.dtype
            work = _devices.float64_device(device)
            noise = torch.randn(
                z.shape, generator=generator, device=device, dtype=dtype
            )
            alpha, t_back = elf_renoise_time(t, t_next, self.gamma)
            z_back = elf_renoise(
                z.to(work).double(),
                noise.to(work).double(),
                alpha.expand(z.shape[0]),
                self.noise_scale,
            ).to(device=device, dtype=dtype)
        else:
            t_back, z_back = t, z
        self.back = (z_back, t_back)
        condition = torch.zeros_like(z) if self.previous is None else self.previous
        return self._state(z_back, t_back, False, condition)

    def flow_step(self, x0: Tensor, z: Tensor, i: int) -> Tensor:
        """The state after interval ``i``, from the prediction at its call."""
        assert self.back is not None  # flow_state comes first
        z_back, t_back = self.back
        device, dtype = z.device, z.dtype
        work = _devices.float64_device(device)
        state = z_back.to(work).double()
        times = t_back.expand(z.shape[0])
        velocity = elf_velocity(x0.to(work).double(), state, times, min_time=_MIN_TIME)
        t_next = self.grid[i + 1 : i + 2].expand(z.shape[0])
        self.previous = x0
        return elf_flow_step(state, velocity, times, t_next).to(
            device=device, dtype=dtype
        )

    def decode_state(self, z: Tensor) -> ELFState:
        """The state of the final decoding call."""
        return self._state(z, self.grid[-1:], True, torch.zeros_like(z))


def _check_model(sampler: object, model: SamplingModel) -> None:
    """The checks that the declarations cannot express (see ``ELFSampler``)."""
    name = type(sampler).__name__
    network = getattr(model, "network", None)
    state_type = getattr(network, "state_type", None)
    if state_type is not ELFState:
        has = (
            "has no state_type"
            if state_type is None
            else f"has state_type {getattr(state_type, '__name__', state_type)}"
        )
        raise IncompatibleComponentsError(
            f"{name} requires a network with state_type ELFState, but "
            f"{type(network).__name__} {has}"
        )
    schedule = cast(HasGaussianSchedule, model.process).schedule
    # The class itself: a subclass may override the path or the prior.
    if type(schedule) is not LinearGaussianSchedule:
        raise IncompatibleComponentsError(
            f"{name} requires a LinearGaussianSchedule, but the process has "
            f"{type(schedule).__name__}"
        )
    # The class itself: the decoding call's output must reach the
    # unembedding unchanged, and another parameterization that provides x0
    # (VelocityParameterization) converts the output, and returns the state at t = 0.
    parameterization = model.parameterization
    if type(parameterization) is not X0Parameterization:
        raise IncompatibleComponentsError(
            f"{name} requires the parameterization X0Parameterization, which passes "
            "the network's output through in both modes, but the model has "
            f"{type(parameterization).__name__}"
        )


@register("elf")
class ELFSampler(Sampler):
    """ELF's stochastic sampler with a learned guidance scale.

    Each call draws a new time grid from ``generator``: ``1``, ``num_steps -
    1`` sorted times ``sigmoid(N(1.5, 0.8^2))`` (ELF's logit-normal grid in
    its own time ``1 - t``) and ``0``. Starting from the process's prior
    ``c N(0, I)`` at ``t = 1`` (with ``c`` the schedule's ``noise_scale``),
    every interval from ``t`` to ``t_next`` but the last first steps back
    toward noise and then follows the flow:

    - ``alpha = clip(1 - gamma (t - t_next), 0, 1)``, ``t_back = 1 - alpha (1
      - t)`` and ``z_back = alpha z + (1 - alpha) c eps`` with fresh standard
      normal ``eps`` (``elf_renoise_time``, ``elf_renoise``);
    - ``x0 = model.predict(...)`` at ``z_back`` and ``t_back``;
    - ``z <- z_back + (t_back - t_next) (x0 - z_back) / max(t_back, 0.05)``
      (``elf_velocity``, ``elf_flow_step``).

    The last interval is always the deterministic step (``alpha = 1``), and
    ``gamma = 0`` makes every interval one. This follows the publishers'
    sampling code; ELF's Algorithm 6 (in the paper) differs on three points:
    it re-noises with unscaled noise, does not clip the velocity's
    denominator, and applies the velocity to the state before re-noising
    (``docs/continuous-diffusion.md``, 8.4). The final state at ``t = 0`` is
    decoded with one more call in the decoding mode, and its output, the input
    of the representation's unembedding, is turned into tokens with
    ``model.representation.unembed``. ``nfe`` is ``num_steps + 1``.

    Each call passes an ``ELFState``: ``decode`` False in the steps and True
    in the decoding call; ``self_condition`` the previous step's prediction
    (zero in the first step and in the decoding call); ``guidance_scale`` the
    scale ``omega`` in every call. ELF learns the guidance in training, so the
    scale is an input of the network, and no second, unguided call is made.
    It is not interchangeable with ``LLaDASampler``'s ``cfg_scale``, which
    combines two predictions as ``u + (cfg_scale + 1)(c - u)`` (0 is no
    guidance there); here no formula is applied to the outputs, and the
    network gives the scale its learned meaning.

    Random draws, all from ``generator`` on the sampling device: the grid,
    then the prior, then one standard normal tensor of the state's shape
    before each interval but the last (also with ``gamma = 0``, where it does
    not enter, so the generator advances by the same draws whatever ``gamma``
    is).

    Checks when sampling starts, before the first model call
    (``IncompatibleComponentsError``): the declarations, a network whose
    ``state_type`` is ``ELFState`` itself, a schedule of the class
    ``LinearGaussianSchedule`` itself (the update assumes the straight path,
    which a subclass may change), and a parameterization of the class
    ``X0Parameterization`` itself.

    Args:
        num_steps: Number of intervals ``N``, at least 1.
        gamma: The rate ``gamma >= 0`` of stepping back toward noise; 0 is
            the deterministic sampler.
        guidance_scale: The guidance scale ``omega`` the network takes as an
            input, a real number finite in float32. Values outside the range
            the network was trained on (``[0.5, 5]`` for ELF) are accepted.

    Raises:
        TypeError: If ``num_steps`` is not an integer, or ``gamma`` or
            ``guidance_scale`` is not a real number.
        ValueError: If ``num_steps`` is below 1, ``gamma`` is negative or not
            finite, or ``guidance_scale`` is not finite in float32.
    """

    requires = (HasGaussianSchedule,)
    requires_representation = (HasUnembedding,)
    requires_prediction = ("x0",)
    # Every state it predicts on carries a self-conditioning input.
    requires_network = ("self_condition",)

    def __init__(self, num_steps: int, *, gamma: float, guidance_scale: float) -> None:
        self.num_steps = positive_int("num_steps", num_steps)
        if isinstance(gamma, bool) or not isinstance(gamma, SupportsFloat):
            raise TypeError(f"gamma must be a real number, got {gamma!r}")
        self.gamma = nonnegative_finite("gamma", gamma)
        if isinstance(guidance_scale, bool) or not isinstance(
            guidance_scale, SupportsFloat
        ):
            raise TypeError(
                f"guidance_scale must be a real number, got {guidance_scale!r}"
            )
        scale = float(guidance_scale)
        if not math.isfinite(scale):
            raise ValueError(f"guidance_scale must be finite, got {scale}")
        # The model receives the scale as a float32 tensor.
        if not math.isfinite(float(torch.tensor(scale, dtype=torch.float32))):
            raise ValueError(
                f"guidance_scale must be finite in float32, the dtype the model "
                f"receives it in, got {scale}"
            )
        self.guidance_scale = scale

    def check(self, model: SamplingModel) -> None:
        """Check the declarations, the network's state and the schedule.

        Raises:
            IncompatibleComponentsError: If a declaration is not met, the
                network's ``state_type`` is not ``ELFState``, the process's
                schedule is not of the class ``LinearGaussianSchedule``, or
                the parameterization is not of the class ``X0Parameterization``.
        """
        super().check(model)
        _check_model(self, model)

    def _flow(self, model: SamplingModel, grid: Tensor) -> _ELFFlow:
        schedule = cast(HasGaussianSchedule, model.process).schedule
        return _ELFFlow(
            grid,
            gamma=self.gamma,
            guidance_scale=self.guidance_scale,
            noise_scale=cast(LinearGaussianSchedule, schedule).noise_scale,
        )

    def generate(
        self,
        model: SamplingModel,
        canvas: Canvas,
        *,
        generator: torch.Generator | None = None,
    ) -> SamplerOutput:
        representation = cast(HasUnembedding, model.representation)
        device = canvas.device
        grid = elf_time_grid(
            self.num_steps,
            location=_GRID_LOCATION,
            scale=_GRID_SCALE,
            device=device,
            generator=generator,
        )
        z = model.process.sample_prior(
            (canvas.batch_size, canvas.seq_len, representation_dim(model)),
            device=device,
            generator=generator,
        )
        flow = self._flow(model, grid)
        for i in range(self.num_steps):
            x0 = predicted(model.predict(flow.flow_state(z, i, generator)), "x0")
            z = flow.flow_step(x0, z, i)
        y = predicted(model.predict(flow.decode_state(z)), "x0")
        return SamplerOutput(
            tokens=representation.unembed(y), nfe=self.num_steps + 1, final_state=y
        )

    def scheduler_bound(self, bound: SamplingModel) -> "ELFScheduler":
        """The step form for ``bound`` (see :class:`ELFScheduler`)."""
        self.check(bound)
        return ELFScheduler(self, bound)


class ELFScheduler(BoundScheduler):
    """The step form of :class:`ELFSampler`.

    It uses three of the protocol's extensions: ``set_timesteps`` draws the
    time grid from the generator; ``model_state`` re-noises the state before
    each call (drawing from the generator) and adds the inputs of an
    ``ELFState``; ``decode`` unembeds the final state. ``timesteps`` are the
    grid's times: one per interval and the last for the decoding call (the
    model is called at the re-noised times of the intervals).
    """

    prediction = "x0"
    requires_network = ("self_condition",)

    def __init__(self, sampler: ELFSampler, model: SamplingModel) -> None:
        super().__init__(sampler, model)
        self.num_steps = sampler.num_steps
        self.gamma = sampler.gamma
        self.guidance_scale = sampler.guidance_scale
        self._flow: _ELFFlow | None = None

    def set_timesteps(
        self,
        num_inference_steps: int | None = None,
        device: str | torch.device | None = None,
        *,
        generator: torch.Generator | None = None,
    ) -> None:
        model = self.begin()
        self.representation = cast(HasUnembedding, model.representation)
        schedule = cast(HasGaussianSchedule, model.process).schedule
        self.noise_scale = cast(LinearGaussianSchedule, schedule).noise_scale
        steps = self.num_steps if num_inference_steps is None else num_inference_steps
        grid = elf_time_grid(
            steps,
            location=_GRID_LOCATION,
            scale=_GRID_SCALE,
            device=torch.device("cpu" if device is None else device),
            generator=generator,
        )
        self._flow = _ELFFlow(
            grid,
            gamma=self.gamma,
            guidance_scale=self.guidance_scale,
            noise_scale=self.noise_scale,
        )
        self.timesteps = grid
        self._index = 0

    def _current(self) -> _ELFFlow:
        if self._flow is None:
            raise RuntimeError("call set_timesteps before stepping")
        return self._flow

    def model_state(
        self,
        sample: Tensor,
        timestep: Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> ELFState:
        flow = self._current()
        if self._index == flow.num_steps:
            return flow.decode_state(sample)
        return flow.flow_state(sample, self._index, generator)

    def step(
        self,
        model_output: Tensor,
        timestep: Tensor,
        sample: Tensor,
        *,
        generator: torch.Generator | None = None,
        return_dict: bool = True,
    ) -> StepOutput | tuple[Tensor]:
        flow = self._current()
        i = self._index
        self._index += 1
        if i == flow.num_steps:  # the decoding call: its output is unembedded
            return step_output(model_output, return_dict)
        return step_output(flow.flow_step(model_output, sample, i), return_dict)

    def decode(self, sample: Tensor) -> Tensor:
        """The tokens of the decoding call's output."""
        return self.representation.unembed(sample)
