"""The one-step protocol, and the generic loop that drives any object of it.

The protocol follows the convention of Diffusers' schedulers, without
importing Diffusers: ``set_timesteps(num_inference_steps, device)`` prepares
``timesteps``, and ``step(model_output, timestep, sample, *, generator=None,
return_dict=True)`` returns an object whose ``prev_sample`` is the next state.
A researcher writes either a whole loop (a :class:`~dlmkit.samplers.Sampler`)
or only one step (an object of this protocol, driven by
:class:`StepSampler`).
"""

import copy
import inspect
import weakref
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Protocol, Self, SupportsIndex, cast

import torch
from torch import Tensor, nn
from transformers.utils import ModelOutput

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.protocols import (
    check_capabilities,
    check_required_structure,
    requires_structure,
)
from dlmkit.samplers.base import (
    Canvas,
    SamplerOutput,
    SamplingModel,
    _check_end_of_sequence,
    _check_prefix_canvas,
    _pad_after,
    check_generator,
    check_length,
    check_padding,
    check_prompt,
    check_sampling_model,
    make_canvas,
    predicted,
    representation_dim,
    sampling_device,
    sampling_mode,
)
from dlmkit.types import DiffusionState

if TYPE_CHECKING:
    from dlmkit.methods.method import BoundMethod, DiffusionMethod
    from dlmkit.samplers.base import Sampler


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
      scheduler such as Heun's repeats a time). A scheduler that generates
      block by block (``BlockDiffusionScheduler``) has nominal entries that
      start again at each block, non-increasing only within a block; the
      loop iterates over the entries and does not rely on their order.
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
      (confidence unmasking, LLaDA).
    - ``set_timesteps(..., fixed_positions=...)``: a scheduler that tells
      fixed positions (prompt and padding) by position takes them here,
      ``[B, L]`` bool (LLaDA, Dream).
    - ``remaining_masks(sample)``: the number of mask tokens left at the
      generated positions of each sequence, which the loop reports as the
      output's ``num_masked`` (LLaDA, Dream).
    - ``fixed_by_position = True``: the scheduler never writes a fixed
      position, so padding may hold the mask token.
    - ``model_state(sample, timestep, *, generator=None)``: the state the
      model is called on before the step; by default ``sample`` at
      ``timestep``. A scheduler whose model time depends on the state
      (confidence unmasking), or that changes the state before the call and
      gives the model more inputs (ELF), defines it. With an
      ``attention_mask`` keyword it receives the padding mask (``None``
      without padding) and puts it on the state itself (LLaDA's guidance
      calls the model on a doubled batch); otherwise the loop sets it, and
      refuses (``ValueError``) a state whose batch and length are not the
      mask's. The loop calls it once per step, with its generator, before
      ``step``.
    - ``decode(sample)``: the tokens of the final state of a continuous
      method; without it the final state is the tokens.
    - ``check(model)``: reject a model before any call. A scheduler that
      holds components of a model (a schedule, a mask id, a representation)
      checks here that it is given that model: the built-in step forms are
      bound to the model and the method that ``sampler.scheduler(model,
      method=method)`` built them for and refuse any other with
      ``ValueError``.
    - ``diffusion_method``: the method the scheduler was built with, which
      ``StepSampler.sample(model)`` uses when it is given none; without it (or
      with ``None``) that call needs ``method=``. It is only read. The built-in
      step forms of ``sampler.scheduler(model, method=method)`` have it.
    - ``check_canvas(model, canvas)``: refuse a canvas the scheduler cannot
      fill, before any draw or model call (the generic loop passes its
      ``num_inference_steps`` when the method takes that keyword). The
      built-in step forms run their sampler's
      :meth:`~dlmkit.samplers.Sampler.check_canvas`.
    - ``supports_padding``: whether the loop takes padding with this
      scheduler; when the scheduler does not set it, the loop takes padding
      for a scheduler that declares ``supports_prompt`` (it keeps padding
      fixed and passes the mask to the model itself).
    - ``supports_prompt = True``: the scheduler keeps fixed positions. An
      object that does not declare it takes no prompt
      (``IncompatibleComponentsError``). The built-in step forms of
      absorbing diffusion declare it.
    - ``eos_token_id``, ``pad_token_id`` and ``row_ends(sample)``: the
      end-of-sequence rule (names as in transformers). ``eos_token_id`` is one
      id or a sequence of ids, or ``None`` (absent means ``None``): no rule. A
      non-``None`` ``eos_token_id`` is itself the declaration of the rule, so
      a scheduler that only stores such an id as metadata must name the
      attribute otherwise or set it to ``None``; a ``pad_token_id`` alone
      declares nothing. A scheduler whose ``eos_token_id`` is not ``None``
      must have a callable ``row_ends`` and a ``pad_token_id``;
      ``row_ends(sample)`` returns ``(ended, lengths)``, ``[B]`` bool and
      ``[B]`` long, where each row of the state ``sample`` ends (as
      :func:`dlmkit.functional.eos_end` computes it over the positions the
      scheduler will not change any more). The loop calls it once after every
      step (so the reading after the last step run, whether the loop exits
      early or not, is the final state's), and once on the initial state (the
      prior with the prompt) only when the plan has no step; it leaves the
      loop once every row has ended, and pads the output (not the running
      state) after each row's end with ``pad_token_id``. ``row_ends`` must
      only read: it must not change the state, the scheduler's run or anything
      else, and must not draw random numbers. Among the built-in step forms,
      ``BlockDiffusionScheduler`` has the rule when its sampler has
      ``eos_token_id``.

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
        self,
        num_inference_steps: int | None = None,
        device: str | torch.device | None = None,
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
    sampler does, calls the scheduler's ``check(model)`` when it has one,
    rejects (``IncompatibleComponentsError``) a model whose parameterization
    does not provide the scheduler's ``prediction``, and checks the canvas
    (:meth:`check_canvas`, which rejects a prompt given to a scheduler that
    does not declare ``supports_prompt`` or on a process that is not
    absorbing, and asks the scheduler's own ``check_canvas``).

    The scheduler is used, not copied: it holds the state of one run, so one
    ``StepSampler`` runs one call at a time, and two of them must not share a
    scheduler concurrently.

    Args:
        scheduler: An object of the protocol, such as the step form of a
            built-in sampler (``sampler.scheduler(model, method=method)``).
        num_inference_steps: Passed to ``set_timesteps``; ``None`` keeps the
            scheduler's own number.
    """

    def __init__(
        self, scheduler: StepScheduler, num_inference_steps: int | None = None
    ) -> None:
        self.scheduler = scheduler
        self.num_inference_steps = num_inference_steps

    @property
    def supports_prompt(self) -> bool:
        """Whether the loop takes a prompt: the scheduler's declaration
        (``supports_prompt``), so that the loop can be inspected like a
        sampler that owns its loop."""
        return bool(getattr(self.scheduler, "supports_prompt", False))

    @property
    def supports_padding(self) -> bool:
        """Whether the loop takes padding: the scheduler's declaration
        (``supports_padding``), or, for a scheduler that declares
        ``supports_prompt`` only, True, since the loop itself keeps padding
        fixed and passes the mask to the model."""
        declared = getattr(self.scheduler, "supports_padding", None)
        if declared is not None:
            return bool(declared)
        return self.supports_prompt

    @property
    def variable_length(self) -> bool:
        """Whether the loop ends rows at the end-of-sequence rule and
        returns ``lengths``: the scheduler's ``eos_token_id`` is not
        ``None``."""
        return getattr(self.scheduler, "eos_token_id", None) is not None

    @property
    def fixed_by_position(self) -> bool:
        """Whether the loop's scheduler tells fixed positions by position
        (``fixed_by_position``), so that padding may hold the mask token."""
        return bool(getattr(self.scheduler, "fixed_by_position", False))

    def check(self, model: SamplingModel) -> None:
        """Reject ``model`` before any call, as :meth:`sample` does: the
        scheduler's ``check(model)`` when it has one, then the prediction field
        the scheduler steps on, which the model's parameterization must
        provide, then the capabilities the scheduler requires of the model's
        network and process (``requires_network`` and ``requires_process``
        when it has them; :func:`dlmkit.protocols.check_capabilities`), and
        last that the model's objective does not require an attention
        structure the scheduler does not build
        (:func:`dlmkit.protocols.check_required_structure`), and that a
        scheduler that builds one has a ``model_state`` (the loop's default
        state has no structure). While sampling, the loop also refuses a
        state from ``model_state`` without a structure when the objective
        requires one, before predicting on it. Last, for a scheduler with
        the end-of-sequence rule (``eos_token_id`` not ``None``): a callable
        ``row_ends``, a ``pad_token_id``, and neither of the two ids the
        model's mask token.

        Raises:
            IncompatibleComponentsError: If the scheduler's check fails or the
                parameterization does not provide the field.
            ValueError: If the end-of-sequence settings are incomplete or
                name the mask token.
            TypeError: If an end-of-sequence id is not an integer.
        """
        scheduler = self.scheduler
        check = getattr(scheduler, "check", None)
        if callable(check):
            check(model)
        field = getattr(scheduler, "prediction", "log_probs")
        provides = getattr(model.parameterization, "provides", ())
        if field not in provides:
            raise IncompatibleComponentsError(
                f"{type(scheduler).__name__} steps on the prediction's {field}, but "
                f"{type(model.parameterization).__name__} provides "
                f"{', '.join(provides) if provides else 'no field'}"
            )
        check_capabilities(
            scheduler, network=getattr(model, "network", None), process=model.process
        )
        check_required_structure(scheduler, model)
        if (
            requires_structure(model)
            and getattr(scheduler, "model_state", None) is None
        ):
            raise IncompatibleComponentsError(
                f"{type(scheduler).__name__} declares 'attention_structure' but has "
                "no model_state, so the loop would predict on states without a "
                "structure; the model's objective requires one. Give the "
                "scheduler a model_state that builds structured states"
            )
        if self.variable_length and not callable(getattr(scheduler, "row_ends", None)):
            raise ValueError(
                f"{type(scheduler).__name__} sets eos_token_id but has no callable "
                "row_ends(sample); the loop reads where rows end from it"
            )
        _check_end_of_sequence(scheduler, model)

    def check_canvas(self, model: SamplingModel, canvas: Canvas) -> None:
        """Check that the loop can fill ``canvas`` for ``model``, without
        drawing a random number or calling the model (see
        :meth:`dlmkit.samplers.Sampler.check_canvas`): the length bound of the
        model's network, the prompt and its padding against the scheduler's
        declarations, the same number of free positions in every row when
        the scheduler's ``set_timesteps`` takes ``num_positions``, with the
        end-of-sequence rule a canvas whose generated positions all come
        after the fixed ones (the output is cut at each row's end), and last
        the scheduler's own ``check_canvas(model, canvas)`` when it has one
        (given the loop's ``num_inference_steps`` when it takes that keyword).
        :meth:`sample` calls it before any model call.

        Raises:
            ValueError: For a canvas the loop or its scheduler cannot fill.
            IncompatibleComponentsError: If the canvas has a prompt that the
                scheduler or the model's process cannot keep.
        """
        scheduler = self.scheduler
        check_length(model, canvas)
        check_prompt(scheduler, model, canvas)
        check_padding(self, canvas)
        if "num_positions" in inspect.signature(scheduler.set_timesteps).parameters:
            canvas.num_free()
        if self.variable_length:
            _check_prefix_canvas(self, canvas)
        check = getattr(scheduler, "check_canvas", None)
        if callable(check):
            options: dict[str, Any] = {}
            if "num_inference_steps" in inspect.signature(check).parameters:
                options["num_inference_steps"] = self.num_inference_steps
            check(model, canvas, **options)

    def sample(
        self,
        model: nn.Module,
        *,
        method: "DiffusionMethod | None" = None,
        batch_size: int | None = None,
        seq_len: int | None = None,
        prompt_ids: Tensor | None = None,
        prompt_mask: Tensor | None = None,
        attention_mask: Tensor | None = None,
        generator: torch.Generator | None = None,
        device: torch.device | str | None = None,
    ) -> SamplerOutput:
        """Generate sequences, with the arguments of
        :meth:`dlmkit.samplers.Sampler.sample`.

        When ``method`` is left out, it is the one the scheduler was built with
        (its ``diffusion_method``, which the built-in step forms of
        ``sampler.scheduler(model, method=...)`` have). A scheduler of one's own
        without one needs ``method=``: the default of the model's class is not
        used for it, since it may have been built with another method. A
        built-in step form of ``scheduler_bound(bound)`` is refused: it samples
        with :meth:`sample_bound`.

        A prompt needs a scheduler that declares ``supports_prompt`` and a
        process of absorbing diffusion; the loop puts its tokens back after
        every step and after decoding. With padding (``attention_mask``), the
        model's states carry the mask: the loop passes it to ``model_state``
        when that takes an ``attention_mask`` keyword, and otherwise sets it
        on the state.

        With the end-of-sequence rule (the scheduler's ``eos_token_id``),
        the loop calls ``row_ends`` once after each step (once the prompt is
        put back) and leaves the loop once every row has ended; the reading
        after the last step run gives the output's ``lengths``. With no step
        in the plan, it calls ``row_ends`` once on the initial state (the
        prior with the prompt). ``row_ends`` must only read the state and
        draw no random number, so that the run until the exit is the run
        without the rule. ``num_masked``
        (for a scheduler with ``remaining_masks``) counts the mask tokens at
        the generated positions before each row's end, on the state before
        padding (``None`` when the process has no mask token), and
        ``tokens`` is a copy of the final tokens with ``pad_token_id`` from
        each row's end on; the running state is never padded.

        Raises:
            TypeError: As :meth:`dlmkit.samplers.Sampler.sample`, or if
                ``method`` is left out and the scheduler has no
                ``diffusion_method``.
            ValueError: If the scheduler was built for another model or
                method, or is a built-in step form made by
                ``scheduler_bound(bound)``. Besides that and the checks of
                :meth:`dlmkit.samplers.Sampler.sample`, an incomplete
                end-of-sequence rule (see :meth:`check`), a canvas with a
                fixed position after a generated one under the rule, or a
                ``row_ends`` result that is not one bool and one integer
                per row within the canvas.
        """
        from dlmkit.methods._entry import bind_for, check_model

        check_model(model, entry="sample")
        if method is None:
            method = getattr(self.scheduler, "diffusion_method", None)
        if method is None:
            raise TypeError(
                "sample needs method=...: the scheduler, a "
                f"{type(self.scheduler).__name__}, has no diffusion_method, the "
                "method it was built with. Pass the method: sample(model, "
                "method=method)"
            )
        return self.sample_bound(
            bind_for(model, method, entry="sample"),
            batch_size=batch_size,
            seq_len=seq_len,
            prompt_ids=prompt_ids,
            prompt_mask=prompt_mask,
            attention_mask=attention_mask,
            generator=generator,
            device=device,
        )

    def sample_bound(
        self,
        bound: SamplingModel,
        *,
        batch_size: int | None = None,
        seq_len: int | None = None,
        prompt_ids: Tensor | None = None,
        prompt_mask: Tensor | None = None,
        attention_mask: Tensor | None = None,
        generator: torch.Generator | None = None,
        device: torch.device | str | None = None,
    ) -> SamplerOutput:
        """:meth:`sample` for extensions: it takes a model bound to its method,
        or a :class:`~dlmkit.samplers.SamplingModel` made by hand, and chooses
        no method (see :meth:`dlmkit.samplers.Sampler.sample_bound`). A
        built-in step form is then the one of ``sampler.scheduler_bound(bound)``
        for the same object, or of ``sampler.scheduler(model, method=method)``
        for the model and the method that are bound in it.
        """
        check_sampling_model(bound)
        device = sampling_device(bound, device)
        canvas = make_canvas(
            batch_size=batch_size,
            seq_len=seq_len,
            prompt_ids=prompt_ids,
            prompt_mask=prompt_mask,
            device=device,
            attention_mask=attention_mask,
        )
        check_generator(generator, device)
        scheduler = self.scheduler
        self.check(bound)
        self.check_canvas(bound, canvas)
        field = getattr(scheduler, "prediction", "log_probs")
        options: dict[str, Any] = {}
        accepted = inspect.signature(scheduler.set_timesteps).parameters
        if "generator" in accepted:
            options["generator"] = generator
        if "num_positions" in accepted:
            options["num_positions"] = canvas.num_free()
        if "fixed_positions" in accepted:
            options["fixed_positions"] = (
                torch.zeros(
                    canvas.batch_size, canvas.seq_len, dtype=torch.bool, device=device
                )
                if canvas.prompt_mask is None
                else canvas.prompt_mask
            )
        with sampling_mode(bound):
            scheduler.set_timesteps(self.num_inference_steps, device=device, **options)
            shape: tuple[int, ...] = (canvas.batch_size, canvas.seq_len)
            if bound.representation is not None:
                shape = (*shape, representation_dim(bound))
            x = bound.process.sample_prior(shape, device=device, generator=generator)
            x = canvas.place(x)
            model_state = getattr(scheduler, "model_state", None)
            mask_options: dict[str, Any] = {}
            if model_state is not None and (
                "attention_mask" in inspect.signature(model_state).parameters
            ):
                mask_options["attention_mask"] = canvas.attention_mask
            structured = requires_structure(bound)
            row_ends = (
                getattr(scheduler, "row_ends", None) if self.variable_length else None
            )
            # The rule's last reading, of the current state.
            ends: tuple[Tensor, Tensor] | None = None
            nfe = 0
            for timestep in scheduler.timesteps:
                if model_state is None:
                    state = DiffusionState(
                        x=x,
                        t=timestep.expand(canvas.batch_size),
                        attention_mask=canvas.attention_mask,
                    )
                else:
                    state = model_state(
                        x, timestep, generator=generator, **mask_options
                    )
                    if not mask_options and canvas.attention_mask is not None:
                        state = _with_mask(scheduler, state, canvas.attention_mask)
                if structured and state.attention_structure is None:
                    raise IncompatibleComponentsError(
                        f"{type(scheduler).__name__}.model_state returned a state "
                        "without an attention_structure, but the model's objective "
                        "requires one; the loop does not predict on it"
                    )
                output = predicted(bound.predict(state), field)
                nfe += 1
                result = scheduler.step(output, timestep, x, generator=generator)
                # A scheduler that takes a prompt cannot change it.
                x = canvas.place(result.prev_sample)
                if row_ends is not None:
                    ends = _row_ends(scheduler, row_ends, x, canvas)
                    if bool(ends[0].all()):
                        break
            decode = getattr(scheduler, "decode", None)
            if row_ends is None:
                # Without the rule: the members read and the calls made are
                # exactly those of the loop before variable-length output.
                if decode is None:
                    remaining = getattr(scheduler, "remaining_masks", None)
                    return SamplerOutput(
                        tokens=x,
                        nfe=nfe,
                        num_masked=None if remaining is None else remaining(x),
                    )
                return SamplerOutput(
                    tokens=canvas.place(decode(x)), nfe=nfe, final_state=x
                )
            remaining = getattr(scheduler, "remaining_masks", None)
            # The final state's ends: the last reading, or (after zero steps)
            # a reading of the prior with the prompt.
            _, lengths = ends or _row_ends(scheduler, row_ends, x, canvas)
            pad = getattr(scheduler, "pad_token_id", None)
            assert pad is not None  # checked by _check_end_of_sequence
            num_masked = None
            if remaining is not None:
                num_masked = _masks_before(bound, canvas, x, lengths)
            if decode is None:
                return SamplerOutput(
                    tokens=_pad_after(x, lengths, int(pad)),
                    nfe=nfe,
                    num_masked=num_masked,
                    lengths=lengths,
                )
            return SamplerOutput(
                tokens=_pad_after(canvas.place(decode(x)), lengths, int(pad)),
                nfe=nfe,
                final_state=x,
                num_masked=num_masked,
                lengths=lengths,
            )


def _row_ends(
    scheduler: object, row_ends: Any, sample: Tensor, canvas: Canvas
) -> tuple[Tensor, Tensor]:
    """The scheduler's ``row_ends(sample)``, checked: one bool and one
    integer per row, each end within the canvas."""
    ended, lengths = row_ends(sample)
    batch = canvas.batch_size
    if (
        not isinstance(ended, Tensor)
        or not isinstance(lengths, Tensor)
        or ended.dtype != torch.bool
        or lengths.is_floating_point()
        or lengths.dtype == torch.bool
        or tuple(ended.shape) != (batch,)
        or tuple(lengths.shape) != (batch,)
    ):
        raise ValueError(
            f"{type(scheduler).__name__}.row_ends must return a [B] bool tensor "
            f"and a [B] integer tensor, for B = {batch}"
        )
    if bool(((lengths < 0) | (lengths > canvas.seq_len)).any()):
        raise ValueError(
            f"{type(scheduler).__name__}.row_ends returned an end outside "
            f"[0, {canvas.seq_len}]"
        )
    return ended, lengths.to(torch.long)


def _masks_before(
    model: SamplingModel, canvas: Canvas, sample: Tensor, lengths: Tensor
) -> Tensor | None:
    """The mask tokens at the generated positions before each row's end;
    ``None`` when the model's process has no mask token."""
    mask = getattr(model.process, "mask_token_id", None)
    if mask is None:
        return None
    positions = torch.arange(canvas.seq_len, device=sample.device)[None, :]
    counted = (sample == mask) & (positions < lengths.to(sample.device)[:, None])
    if canvas.prompt_mask is not None:
        counted &= ~canvas.prompt_mask
    return counted.sum(-1)


def _with_mask(
    scheduler: object, state: DiffusionState, attention_mask: Tensor
) -> DiffusionState:
    """``state`` with the padding mask, whose shape must be the state's
    ``[B, L]`` (a scheduler whose ``model_state`` changes the state's shape
    must take the mask itself)."""
    if tuple(state.x.shape[:2]) != tuple(attention_mask.shape):
        raise ValueError(
            f"{type(scheduler).__name__}.model_state returned a state of shape "
            f"{tuple(state.x.shape[:2])}, which the padding mask "
            f"{tuple(attention_mask.shape)} does not fit; a scheduler whose "
            "model_state changes the state's shape must take an attention_mask "
            "keyword and put the mask on the state itself"
        )
    return replace(state, attention_mask=attention_mask)


class BoundScheduler:
    """The base of the built-in step forms.

    A step form is bound to what it was built for, and does not keep the model
    alive:

    - From ``sampler.scheduler(model, method=method)``: to the pair. It holds
      the model through a weak reference and the method through a strong one
      (a method written in the call, or the default of the model's class, has
      no other owner). It binds the two again whenever a run starts.
    - From ``sampler.scheduler_bound(bound)``: to that object, through a weak
      reference; the caller keeps the object.

    A copy (``copy.copy``, ``copy.deepcopy``) stays bound to the same objects.
    When built, a step form holds only the sampler's settings and these
    references, not the model's components. A successful ``set_timesteps``
    re-checks the sampler against the model's current components
    (:meth:`begin`) before it stores the components that run needs
    (depending on the step form: the schedule or values read from it, the
    mask id, the process, the representation); the next ``set_timesteps``
    reads them anew from the model. So a component swapped on the model
    between runs is used, or refused, in the next run. The components stored
    for a run are strong references: those with weights (a representation
    with a learned embedding table, for example) stay alive until the next
    ``set_timesteps`` replaces them or the step form is dropped, even if the
    model itself is gone.

    :meth:`check` refuses another model or method; the generic loop calls it
    before any model call. A bound step form cannot be pickled (it refers to
    its model by a weak reference); pickle the sampler, a registered component,
    and build the step form again.
    """

    supports_prompt = False

    def __init__(self, sampler: "Sampler", model: object) -> None:
        self.sampler = sampler
        self._model = weakref.ref(model)
        self._diffusion_method: DiffusionMethod | None = None
        self.timesteps = torch.empty(0)
        self._index = 0

    def hold(self, bound: "BoundMethod") -> None:
        """Be bound to the model and the method of ``bound``, in place of the
        object ``bound`` itself (``sampler.scheduler`` calls it)."""
        self._model = weakref.ref(bound.model)
        self._diffusion_method = bound.method

    @property
    def diffusion_method(self) -> "DiffusionMethod":
        """The method the step form was built with.

        Raises:
            ValueError: If it was built for a bound object
                (``sampler.scheduler_bound(bound)``).
        """
        if self._diffusion_method is None:
            raise ValueError(
                f"{type(self).__name__} was built with sampler.scheduler_bound(bound): "
                "sample with sample_bound(bound), or build it with "
                "sampler.scheduler(model, method=method)"
            )
        return self._diffusion_method

    def _referent(self) -> Any:
        """What the weak reference is to: the model of the pair, or the bound
        object."""
        model = self._model()
        if model is None:
            raise RuntimeError(
                f"the model {type(self).__name__} was built for no longer exists"
            )
        return model

    @property
    def model(self) -> Any:
        """The bound model that the sampler reads: the pair, bound anew at
        every access, or the object given to ``scheduler_bound``.

        Raises:
            RuntimeError: If it no longer exists.
            IncompatibleComponentsError: If the model and the method of the
                pair do not fit any more.
        """
        model = self._referent()
        method = self._diffusion_method
        return model if method is None else method.bind(model)

    def check(self, model: object) -> None:
        """Refuse a model other than the bound one (for a pair, an object that
        does not bind this model and this method), then run the sampler's
        checks on the model's current components.

        Raises:
            ValueError: If ``model`` is not the bound model, or binds another
                method.
            IncompatibleComponentsError: If the sampler's checks fail.
        """
        held = self._referent()
        method = self._diffusion_method
        given = model if method is None else getattr(model, "model", None)
        if given is not held:
            raise ValueError(
                f"{type(self).__name__} was built for another model; build its "
                "step form for this one with sampler.scheduler(model, "
                "method=method), or for a bound object with "
                "sampler.scheduler_bound(bound)"
            )
        if method is not None and getattr(model, "method", None) is not method:
            raise ValueError(
                f"{type(self).__name__} was built with another method; build its "
                "step form for this one with sampler.scheduler(model, "
                "method=method), or leave method out of sample to use the one it "
                "was built with"
            )
        self.sampler.check(cast(Any, model))

    def check_canvas(
        self,
        model: SamplingModel,
        canvas: Canvas,
        *,
        num_inference_steps: int | None = None,
    ) -> None:
        """The sampler's :meth:`~dlmkit.samplers.Sampler.check_canvas`, which
        the generic loop calls before any model call; a step form whose
        layout depends on the number of steps overrides it to use
        ``num_inference_steps`` (the generic loop's) when given."""
        self.sampler.check_canvas(model, canvas)

    def begin(self) -> Any:
        """Start a run: check the bound model and return it.

        ``set_timesteps`` calls it before it stores the components of the
        run.

        Raises:
            RuntimeError: If the bound model no longer exists.
            IncompatibleComponentsError: If the sampler's checks fail.
        """
        model = self.model
        self.check(model)
        return model

    def __copy__(self) -> Self:
        copied = object.__new__(type(self))
        copied.__dict__.update(self.__dict__)
        return copied

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        copied = object.__new__(type(self))
        memo[id(self)] = copied
        for name, value in self.__dict__.items():
            # Shared: the copy is bound to the same model and method.
            shared = name in ("_model", "_diffusion_method")
            copied.__dict__[name] = value if shared else copy.deepcopy(value, memo)
        return copied

    def __reduce_ex__(self, protocol: SupportsIndex) -> Any:
        raise TypeError(
            f"{type(self).__name__} cannot be pickled: it refers to its model by a "
            "weak reference; pickle the sampler and build the step form again "
            "with sampler.scheduler(model, method=method)"
        )


def step_output(prev_sample: Tensor, return_dict: bool) -> StepOutput | tuple[Tensor]:
    """``step``'s return value: a :class:`StepOutput`, or ``(prev_sample,)``."""
    return StepOutput(prev_sample=prev_sample) if return_dict else (prev_sample,)
