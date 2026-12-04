"""The one-step protocol, and the generic loop that drives any object of it.

The protocol follows the convention of Diffusers' schedulers, without
importing Diffusers: ``set_timesteps(num_inference_steps, device)`` prepares
``timesteps``, and ``step(model_output, timestep, sample, *, generator=None,
return_dict=True)`` returns an object whose ``prev_sample`` is the next state.
A researcher writes either a whole loop (a :class:`~dlmkit.samplers.Sampler`)
or only one step (an object of this protocol, driven by
:class:`StepSampler`).
"""

import inspect
from dataclasses import dataclass
from typing import Any, Protocol, Self

import torch
from torch import Tensor
from transformers.utils import ModelOutput

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.samplers.base import (
    SamplerOutput,
    SamplingModel,
    check_generator,
    check_length,
    check_prompt,
    make_canvas,
    predicted,
    representation_dim,
    sampling_device,
    sampling_mode,
)
from dlmkit.types import DiffusionState


@dataclass
class StepOutput(ModelOutput):
    """What ``step`` returns with ``return_dict=True``.

    Attributes:
        prev_sample: The state after the step (one step closer to the data).
    """

    prev_sample: Tensor | None = None


class StepScheduler(Protocol):
    """One step of a sampler, in the shape of a Diffusers scheduler.

    Required:

    - ``set_timesteps(num_inference_steps, device)``: prepare ``timesteps``
      (and any state of the steps) for one run; ``None`` keeps the scheduler's
      own number of steps.
    - ``timesteps``: the times the loop steps through, one per model call,
      non-increasing (``t = 1`` is noise, ``t = 0`` data; a second-order
      scheduler such as Heun's repeats a time).
    - ``step(model_output, timestep, sample, *, generator=None,
      return_dict=True)``: the next state from the model's output at
      ``timestep``; with ``return_dict`` an object with ``prev_sample``,
      otherwise the tuple ``(prev_sample,)``. Every random number comes from
      ``generator``. The built-in step forms count their calls instead of
      reading the step from ``timestep`` (a repeated or rounded time does not
      identify it), so a caller that drives ``step`` directly calls it once
      per entry of ``timesteps``, in that order, after ``set_timesteps``.

    Optional, read by :class:`StepSampler` when present (DLMKit's extensions;
    every built-in step form uses some of them):

    - ``prediction``: the field of the model's ``Prediction`` passed as
      ``model_output`` (``"log_probs"``, ``"log_score"`` or ``"x0"``); by
      default ``"log_probs"``.
    - ``set_timesteps(..., generator=...)``: a scheduler that draws its times
      takes the generator here (ELF).
    - ``set_timesteps(..., num_positions=...)``: a scheduler whose steps
      depend on the number of positions to generate takes it here
      (confidence unmasking).
    - ``model_state(sample, timestep, *, generator=None)``: the state the
      model is called on before the step; by default ``sample`` at
      ``timestep``. A scheduler whose model time depends on the state
      (confidence unmasking), or that changes the state before the call and
      gives the model more inputs (ELF), defines it.
    - ``decode(sample)``: the tokens of the final state of a continuous
      method; without it the final state is the tokens.
    - ``check(model)``: reject a model before any call. A scheduler that
      holds components of a model (a schedule, a mask id, a representation)
      checks here that it is given that model: the built-in step forms are
      bound to the model ``sampler.scheduler(model)`` built them for and
      refuse any other with ``ValueError``.
    - ``supports_prompt = True``: the scheduler keeps fixed positions. An
      object that does not declare it takes no prompt
      (``IncompatibleComponentsError``). The built-in step forms of
      absorbing diffusion declare it.

    State: a scheduler holds the state of one run (its step counter, and, for
    the built-in forms, Heun's first velocity or ELF's re-noised state), which
    ``set_timesteps`` resets entirely, also after a run that raised. One
    instance serves one sampling call at a time: two :class:`StepSampler`
    objects must not drive the same scheduler concurrently.

    The protocol is structural: an object satisfies it by having these
    members, without inheriting from anything.
    """

    timesteps: Tensor

    def set_timesteps(
        self, num_inference_steps: int | None = None, device: Any = None
    ) -> None: ...

    def step(
        self,
        model_output: Tensor,
        timestep: Tensor,
        sample: Tensor,
        *,
        generator: torch.Generator | None = None,
        return_dict: bool = True,
    ) -> Any: ...


class StepSampler:
    """The generic loop: drives any :class:`StepScheduler` with a model.

    ``sample`` has the call of every sampler. In this order it calls
    ``set_timesteps``; draws the prior from ``model.process.sample_prior`` with
    the generator (``[B, L]`` tokens, or ``[B, L, D]`` with the width of the
    model's representation) and puts the prompt's tokens in place; then for
    each time of ``timesteps`` it builds the model's state (``model_state``, or
    ``sample`` at that time), predicts with ``model.predict``, takes the
    ``prediction`` field, calls ``step``, and puts the prompt's tokens back
    in place (so a scheduler cannot change them). The number of model calls is
    the number of times. Last, ``decode`` (when present) turns the final state
    into tokens, with the prompt's tokens put in place once more. The loop
    runs under :func:`~dlmkit.samplers.sampling_mode`.

    Before any model call it checks the arguments and the generator as every
    sampler does, calls the scheduler's ``check(model)`` when it has one, and
    rejects (``IncompatibleComponentsError``) a model whose parameterization
    does not provide the scheduler's ``prediction``, and a prompt given to a
    scheduler that does not declare ``supports_prompt`` or on a process that
    is not absorbing.

    The scheduler is used, not copied: it holds the state of one run, so one
    ``StepSampler`` runs one call at a time, and two of them must not share a
    scheduler concurrently.

    Args:
        scheduler: An object of the protocol, such as the step form of a
            built-in sampler (``sampler.scheduler(model)``).
        num_inference_steps: Passed to ``set_timesteps``; ``None`` keeps the
            scheduler's own number.
    """

    def __init__(
        self, scheduler: StepScheduler, num_inference_steps: int | None = None
    ) -> None:
        self.scheduler = scheduler
        self.num_inference_steps = num_inference_steps

    def sample(
        self,
        model: SamplingModel,
        *,
        batch_size: int | None = None,
        seq_len: int | None = None,
        prompt_ids: Tensor | None = None,
        prompt_mask: Tensor | None = None,
        generator: torch.Generator | None = None,
        device: torch.device | str | None = None,
    ) -> SamplerOutput:
        """Generate sequences, with the arguments of
        :meth:`dlmkit.samplers.Sampler.sample`.

        A prompt needs a scheduler that declares ``supports_prompt`` and a
        process of absorbing diffusion; the loop puts its tokens back after
        every step and after decoding.
        """
        device = sampling_device(model, device)
        canvas = make_canvas(
            batch_size=batch_size,
            seq_len=seq_len,
            prompt_ids=prompt_ids,
            prompt_mask=prompt_mask,
            device=device,
        )
        check_length(model, canvas)
        check_generator(generator, device)
        scheduler = self.scheduler
        check = getattr(scheduler, "check", None)
        if callable(check):
            check(model)
        check_prompt(scheduler, model, canvas)
        field = getattr(scheduler, "prediction", "log_probs")
        provides = getattr(model.parameterization, "provides", ())
        if field not in provides:
            raise IncompatibleComponentsError(
                f"{type(scheduler).__name__} steps on the prediction's {field}, but "
                f"{type(model.parameterization).__name__} provides "
                f"{', '.join(provides) if provides else 'no field'}"
            )
        options: dict[str, Any] = {}
        accepted = inspect.signature(scheduler.set_timesteps).parameters
        if "generator" in accepted:
            options["generator"] = generator
        if "num_positions" in accepted:
            options["num_positions"] = canvas.num_free()
        with sampling_mode(model):
            scheduler.set_timesteps(self.num_inference_steps, device=device, **options)
            shape: tuple[int, ...] = (canvas.batch_size, canvas.seq_len)
            if model.representation is not None:
                shape = (*shape, representation_dim(model))
            x = model.process.sample_prior(shape, device=device, generator=generator)
            x = canvas.place(x)
            model_state = getattr(scheduler, "model_state", None)
            nfe = 0
            for timestep in scheduler.timesteps:
                if model_state is None:
                    state = DiffusionState(x=x, t=timestep.expand(canvas.batch_size))
                else:
                    state = model_state(x, timestep, generator=generator)
                output = predicted(model.predict(state), field)
                nfe += 1
                result = scheduler.step(output, timestep, x, generator=generator)
                # A scheduler that takes a prompt cannot change it.
                x = canvas.place(result.prev_sample)
            decode = getattr(scheduler, "decode", None)
            if decode is None:
                return SamplerOutput(tokens=x, nfe=nfe)
            return SamplerOutput(tokens=canvas.place(decode(x)), nfe=nfe, final_state=x)


class BoundScheduler:
    """The base of the built-in step forms: bound to the model they were
    built for (``sampler.scheduler(model)`` binds it), they refuse another
    model in :meth:`check`, which the generic loop calls before any model
    call, since they hold that model's components (schedule, mask id,
    representation)."""

    supports_prompt = False
    model: object | None = None

    def bind(self, model: object) -> Self:
        """Bind to ``model``; returns the scheduler itself."""
        self.model = model
        return self

    def check(self, model: object) -> None:
        """Refuse a model other than the one bound.

        Raises:
            ValueError: If ``model`` is not the bound model.
        """
        if self.model is not None and model is not self.model:
            raise ValueError(
                f"{type(self).__name__} was built for another model; build its "
                "step form for this one with sampler.scheduler(model)"
            )


def step_output(prev_sample: Tensor, return_dict: bool) -> StepOutput | tuple[Tensor]:
    """``step``'s return value: a :class:`StepOutput`, or ``(prev_sample,)``."""
    return StepOutput(prev_sample=prev_sample) if return_dict else (prev_sample,)
