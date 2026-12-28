"""The sampler of FLUNG (Abdessaied et al., 2026, "Towards Training Your
Language Flow Model from Scratch").

It works on a model whose process is Gaussian with a
``LinearGaussianSchedule``, whose representation embeds tokens
(``HasTokenEncoding``) and has a width (``HasTokenDecoding``), whose
parameterization provides ``log_probs`` and whose network declares
``"self_condition"``.
"""

import math
from typing import SupportsFloat, cast

import torch
from torch import Tensor

from dlmkit import _devices
from dlmkit._validation import nonnegative_finite
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.gaussian import (
    elf_renoise_time,
    expected_embedding,
    flung_backtrack,
)
from dlmkit.protocols import HasGaussianSchedule, HasTokenDecoding, HasTokenEncoding
from dlmkit.registry import register
from dlmkit.samplers._options import (
    check_time_grid,
    grid_times,
    grid_with_steps,
    nucleus,
)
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
from dlmkit.schedules.time_grids import TimeGrid
from dlmkit.types import DiffusionState


def _real(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, SupportsFloat):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    return float(value)


def _estimate_probabilities(
    log_probs: Tensor, temperature: float, top_p: float
) -> Tensor:
    """The probabilities the clean-state estimate is taken under (see
    ``FLUNGSampler``), in the dtype of ``log_probs``.

    Each row's maximum is subtracted before the division by the temperature
    (which leaves the distribution unchanged), so that the top token stays
    finite however small the temperature: a temperature that sends every
    other value to ``-inf`` gives a one-hot distribution, not NaN.
    """
    if temperature == 1.0 and top_p == 1.0:
        return log_probs.exp()
    scaled = log_probs
    if temperature != 1.0:
        scaled = (log_probs - log_probs.amax(dim=-1, keepdim=True)) / temperature
    if top_p < 1.0:
        scaled = nucleus(scaled, top_p)
    return scaled.softmax(dim=-1)


class _FLUNGFlow:
    """One call's arithmetic of FLUNG's sampler: the backtracked states the
    model is called on, the estimates and the arrivals.

    The time and state arithmetic is float64 (on the CPU for a device
    without float64); the states are rounded to the dtype of the prior's
    draw. The embedding table is read at most once, at the first estimate,
    and converted once to the dtype of the estimate.
    """

    def __init__(
        self,
        times: Tensor,
        representation: HasTokenEncoding,
        *,
        gamma: float,
        temperature: float,
        top_p: float,
        noise_scale: float,
    ) -> None:
        self.times = times
        self.num_steps = len(times) - 1
        self.representation = representation
        self.gamma = gamma
        self.temperature = temperature
        self.top_p = top_p
        self.noise_scale = noise_scale
        self.previous: Tensor | None = None
        self.table: Tensor | None = None

    def model_state(
        self, x: Tensor, i: int, generator: torch.Generator | None
    ) -> DiffusionState:
        """The state of step ``i``'s model call: ``x`` backtracked from
        ``times[i]`` (eq. 21), with the previous estimate (zeros in the first
        step) as the self-conditioning input."""
        device, dtype, batch = x.device, x.dtype, x.shape[0]
        noise = torch.randn(x.shape, generator=generator, device=device, dtype=dtype)
        work = _devices.float64_device(device)
        t = self.times[i : i + 1].to(work).double()
        t_next = self.times[i + 1 : i + 2].to(work).double()
        alpha, t_back = elf_renoise_time(t, t_next, self.gamma)
        x_back = flung_backtrack(
            x.to(work).double(),
            noise.to(work).double(),
            alpha.expand(batch),
            t.expand(batch),
            self.noise_scale,
        ).to(device=device, dtype=dtype)
        condition = torch.zeros_like(x) if self.previous is None else self.previous
        return DiffusionState(
            x=x_back,
            t=t_back.to(device=device, dtype=self.times.dtype).expand(batch),
            self_condition=condition,
        )

    def step(
        self, log_probs: Tensor, x: Tensor, i: int, generator: torch.Generator | None
    ) -> Tensor:
        """The state after step ``i`` from the prediction at its call; after
        the last step, the tokens (the prediction's argmax)."""
        if i == self.num_steps - 1:
            return log_probs.argmax(dim=-1)
        if log_probs.dtype not in (torch.float32, torch.float64):
            # A lower precision (bfloat16, float16) is promoted: the estimate
            # is computed in float32.
            log_probs = log_probs.float()
        probs = _estimate_probabilities(log_probs, self.temperature, self.top_p)
        if self.table is None:
            ids = torch.arange(log_probs.shape[-1], device=log_probs.device)
            table = self.representation.encode(ids[None])[0]
            self.table = table.to(probs.dtype)
        estimate = expected_embedding(probs, self.table)
        self.previous = estimate.to(x.dtype)
        device, dtype = x.device, x.dtype
        noise = torch.randn(x.shape, generator=generator, device=device, dtype=dtype)
        work = _devices.float64_device(device)
        t_next = self.times[i + 1].to(work).double()
        # Eq. 22: the path's state at t_next around the estimate, fresh noise.
        arrival = (1 - t_next) * estimate.to(work).double() + (
            self.noise_scale * t_next
        ) * noise.to(work).double()
        return arrival.to(device=device, dtype=dtype)


def _check_schedule(sampler: object, model: SamplingModel) -> None:
    schedule = cast(HasGaussianSchedule, model.process).schedule
    # The class itself: eq. 21 keeps the marginal of the straight path, which
    # a subclass may change.
    if type(schedule) is not LinearGaussianSchedule:
        raise IncompatibleComponentsError(
            f"{type(sampler).__name__} requires a LinearGaussianSchedule (its "
            "backtrack keeps the marginal of the straight path), but the process "
            f"has {type(schedule).__name__}"
        )


@register("flung")
class FLUNGSampler(Sampler):
    """FLUNG's stochastic sampler, without blocks, early stopping or guidance.

    Starting from the process's prior ``c N(0, I)`` at ``t = 1`` (``c`` the
    schedule's ``noise_scale``; the paper's path has ``c = 1``), each step
    from a grid time ``t`` to the next ``t'``:

    1. backtracks the state to ``t_s = 1 - a (1 - t)``, ``a = clip(1 -
       gamma (t - t'), 0, 1)``: ``x_ts = a x_t + c sqrt(t_s^2 - a^2 t^2) z``
       with fresh standard normal ``z`` (FLUNG eq. 21;
       :func:`~dlmkit.functional.gaussian.elf_renoise_time`,
       :func:`~dlmkit.functional.gaussian.flung_backtrack`), which keeps the
       path's marginal at ``t_s``;
    2. predicts at ``(x_ts, t_s)`` with ``model.predict``, the previous
       step's estimate as the self-conditioning input (zeros in the first
       step);
    3. estimates the clean state ``x0_hat = sum_v p(v) e(v)``
       (:func:`~dlmkit.functional.gaussian.expected_embedding`), with ``p``
       the prediction at ``temperature`` and ``top_p`` and ``e`` the
       representation's embeddings, read with ``encode`` on every token id;
    4. arrives at ``t'`` with fresh noise: ``x_t' = (1 - t') x0_hat + c t'
       eps'`` (FLUNG eq. 22).

    The estimate's probabilities: with ``temperature = 1`` and ``top_p =
    1``, the prediction's own, ``log_probs.exp()``, exactly (those of the
    training objective's estimate); otherwise ``softmax(nucleus(log_probs /
    temperature))``, the nucleus of ``top_p`` taken over the tempered
    distribution and skipped at ``top_p = 1``. Each row's maximum is
    subtracted before the division by the temperature, so the top token stays
    finite however small the temperature (the distribution is then one-hot,
    not NaN). The nucleus is that of
    :func:`~dlmkit.functional.remasking.top_p_filter`: the tokens ordered by
    decreasing probability (ties in ``torch.sort``'s order), each kept when
    the probability of the tokens before it is at most ``top_p``, the first
    always. A token whose preceding mass equals ``top_p`` exactly is kept,
    as in the publisher's released inference code, so the set can exceed
    the smallest one that reaches ``top_p`` by that token.

    The last step stops after the prediction: the tokens are its argmax.
    ``nfe`` is the number of steps. ``final_state`` is ``None``: the tokens
    are read from a prediction, not rounded from a state.

    From the paper (Appendix D): the backtrack of eq. 21 before each step,
    the prediction from ``(x_ts, t_s)``, the arrival of eq. 22 with fresh
    noise, and the last step decoding the estimate; its 1B and 8B models use
    ``gamma = 5``, temperature 0.3 and top-p 0.9 on a linear grid (its
    small-scale experiments use a 64-step Euler ODE at temperature 1.0 and
    top-p 0.9 instead). As the
    publisher's released inference code does: the temperature and top-p
    act on the probabilities of the clean-state estimate (the code divides
    the logits by the temperature, then keeps the nucleus); the previous
    estimate is the self-conditioning input, zeros in the first step; the
    backtrack precedes the last call too; the last step's tokens are the
    argmax of the prediction; and its default grid is linear from 1 to
    0.01. DLMKit's choices: the defaults ``gamma = 5`` (the paper's value)
    and ``temperature = top_p = 1`` (the estimate the objective trains the
    self-conditioning input with; the paper's evaluation values are
    arguments); the grid is the caller's ``TimeGrid``; the noise scale ``c``
    of the path; the ``z`` of the backtrack is drawn also when ``a = 1``
    (``gamma = 0``, where it does not enter). Not implemented: the
    publisher's block-by-block generation with a cache, its early stop, its
    self-conditioning guidance, and its deterministic step for a time at or
    below 0.001 (never reached on a grid that ends at 0.01).

    What the network must do with ``self_condition`` (declared, not
    checked), as for ``GaussianCrossEntropyObjective``: read it as an
    estimate of the clean state in the embedding space, with the state's
    shape, and treat an all-zero value as no estimate.

    Times: the model is called at the backtracked times ``t_s``, in ``[t,
    1]`` (so above 0 for every grid time but the last); the grid's last time
    ``t'`` enters only through the last step's backtrack share ``a``, and the
    model is never called at it. With ``gamma = 0``, ``a = 1`` and ``t_s =
    t`` exactly, and the sampler is the fresh-noise update alone.

    Precision: the times, the backtrack and the arrival are computed in
    float64 (on the CPU for a device without float64) and the state is
    rounded to its dtype after each; the estimate is computed in the dtype of
    the prediction's ``log_probs`` (in float32 when they are of a lower
    precision, such as bfloat16) and rounded to the state's dtype.

    Cost: the embedding table ``[V, D]`` is read at most once per call (not
    at all in a one-step run), converted once to the estimate's dtype (at ``V =
    151,936``, ``D = 768`` in float32, about 445 MiB); each step holds the
    probabilities ``[B, L, V]`` (about 0.58 MiB per position at that ``V`` in
    float32), and with ``top_p < 1`` also their sorted copy and int64 order.

    Random draws, all from ``generator`` on the sampling device: the prior,
    then in each step the backtrack's ``z`` and, in every step but the last,
    the arrival's ``eps'``, each a standard normal tensor of the state's
    shape and dtype.

    Checks when sampling starts, before the first model call
    (``IncompatibleComponentsError``): the declarations, and a schedule of
    the class ``LinearGaussianSchedule`` itself (eq. 21 keeps the marginal of
    the straight path, which a subclass may change).

    Args:
        time_grid: A ``TimeGrid`` whose times start at ``t = 1``, strictly
            decreasing in ``(0, 1]``, the last of which may be ``0``.
        gamma: The backtrack rate ``gamma >= 0``; 0 is no backtrack.
        temperature: The temperature of the estimate's probabilities, a
            positive finite real number.
        top_p: The nucleus mass of the estimate's probabilities, in ``(0,
            1]``; 1 keeps every token.

    Raises:
        TypeError: If ``time_grid`` is not a ``TimeGrid``, or ``gamma``,
            ``temperature`` or ``top_p`` is not a real number.
        ValueError: If the grid's times break the rules above, ``gamma`` is
            negative or not finite, ``temperature`` is not positive and
            finite, or ``top_p`` is not in ``(0, 1]``.
    """

    requires = (HasGaussianSchedule,)
    requires_representation = (HasTokenEncoding, HasTokenDecoding)
    requires_prediction = ("log_probs",)
    # Every state it predicts on carries a self-conditioning input.
    requires_network = ("self_condition",)

    def __init__(
        self,
        time_grid: TimeGrid,
        *,
        gamma: float = 5.0,
        temperature: float = 1.0,
        top_p: float = 1.0,
    ) -> None:
        self.time_grid = check_time_grid(time_grid)
        grid_times(self.time_grid, torch.device("cpu"), start_at_one=True)
        self.gamma = nonnegative_finite("gamma", _real("gamma", gamma))
        heat = _real("temperature", temperature)
        if not (math.isfinite(heat) and heat > 0):
            raise ValueError(f"temperature must be positive and finite, got {heat}")
        self.temperature = heat
        mass = _real("top_p", top_p)
        if not 0 < mass <= 1:
            raise ValueError(f"top_p must be in (0, 1], got {mass}")
        self.top_p = mass

    def check(self, model: SamplingModel) -> None:
        """Check the declarations and the schedule.

        Raises:
            IncompatibleComponentsError: If a declaration is not met or the
                process's schedule is not of the class
                ``LinearGaussianSchedule``.
        """
        super().check(model)
        _check_schedule(self, model)

    def _flow(self, model: SamplingModel, times: Tensor) -> _FLUNGFlow:
        schedule = cast(HasGaussianSchedule, model.process).schedule
        return _FLUNGFlow(
            times,
            cast(HasTokenEncoding, model.representation),
            gamma=self.gamma,
            temperature=self.temperature,
            top_p=self.top_p,
            noise_scale=cast(LinearGaussianSchedule, schedule).noise_scale,
        )

    def generate(
        self,
        model: SamplingModel,
        canvas: Canvas,
        *,
        generator: torch.Generator | None = None,
    ) -> SamplerOutput:
        device = canvas.device
        times = grid_times(self.time_grid, device, start_at_one=True)
        x = model.process.sample_prior(
            (canvas.batch_size, canvas.seq_len, representation_dim(model)),
            device=device,
            generator=generator,
        )
        flow = self._flow(model, times)
        for i in range(flow.num_steps):
            state = flow.model_state(x, i, generator)
            log_probs = predicted(model.predict(state), "log_probs")
            x = flow.step(log_probs, x, i, generator)
        return SamplerOutput(tokens=x, nfe=flow.num_steps)

    def scheduler_bound(self, bound: SamplingModel) -> "FLUNGScheduler":
        """The step form for ``bound`` (see :class:`FLUNGScheduler`)."""
        self.check(bound)
        return FLUNGScheduler(self, bound)


class FLUNGScheduler(BoundScheduler):
    """The step form of :class:`FLUNGSampler`.

    ``timesteps`` are the grid's times but the last, one per model call (the
    model is called at the backtracked times). ``model_state`` backtracks
    the state (drawing from the generator) and adds the self-conditioning
    input; ``step`` takes ``log_probs`` and returns the arrival, or after the
    last call the tokens, which the loop returns as they are.
    """

    prediction = "log_probs"
    requires_network = ("self_condition",)

    def __init__(self, sampler: FLUNGSampler, model: SamplingModel) -> None:
        super().__init__(sampler, model)
        self.time_grid = sampler.time_grid
        self.gamma = sampler.gamma
        self.temperature = sampler.temperature
        self.top_p = sampler.top_p
        self._flow: _FLUNGFlow | None = None

    def set_timesteps(
        self,
        num_inference_steps: int | None = None,
        device: str | torch.device | None = None,
    ) -> None:
        model = self.begin()
        grid = grid_with_steps(self.time_grid, num_inference_steps)
        device = torch.device("cpu" if device is None else device)
        times = grid_times(grid, device, start_at_one=True)
        self._flow = cast(FLUNGSampler, self.sampler)._flow(model, times)
        self.timesteps = times[:-1]
        self._index = 0

    def _current(self) -> _FLUNGFlow:
        if self._flow is None:
            raise RuntimeError("call set_timesteps before stepping")
        return self._flow

    def model_state(
        self,
        sample: Tensor,
        timestep: Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> DiffusionState:
        return self._current().model_state(sample, self._index, generator)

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
        return step_output(flow.step(model_output, sample, i, generator), return_dict)
