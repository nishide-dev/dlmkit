"""A DLMKit sampler that drives a built-in Diffusers scheduler.

Diffusers is imported when a sampler is built, not when this module is.
"""

import inspect
from typing import Any, cast

import torch
from torch import Tensor

from dlmkit._optional import import_optional
from dlmkit._validation import positive_int
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.processes.uniform import UniformDiffusion
from dlmkit.protocols import HasInterpolatingMarginal, HasMaskingSchedule, satisfies
from dlmkit.samplers.base import (
    Canvas,
    Sampler,
    SamplerOutput,
    SamplingModel,
    predicted,
)
from dlmkit.types import DiffusionState

_MASKED = ("BlockRefinementScheduler",)
_UNIFORM = ("DiscreteDDIMScheduler", "EntropyBoundScheduler")


def _kind(scheduler: object) -> str:
    """``"masked"`` or ``"uniform"``: the process the scheduler steps on.

    Raises:
        TypeError: If it is not one of the supported Diffusers schedulers.
    """
    diffusers = import_optional("diffusers")
    for name in _MASKED + _UNIFORM:
        if isinstance(scheduler, getattr(diffusers, name)):
            return "masked" if name in _MASKED else "uniform"
    raise TypeError(
        "DiffusersSchedulerSampler drives Diffusers' BlockRefinementScheduler "
        "(masked diffusion), DiscreteDDIMScheduler or EntropyBoundScheduler "
        f"(uniform diffusion), not {type(scheduler).__name__}"
    )


class DiffusersSchedulerSampler(Sampler):
    """Sample a DLMKit model with a built-in Diffusers text scheduler.

    The sampler owns the loop (one block over the whole canvas) and calls the
    scheduler's ``step`` with the model's ``log_probs`` (as logits: the
    schedulers normalise them), the step index and the state. Diffusers'
    schedulers give no time for the model, so the sampler chooses it:

    - ``BlockRefinementScheduler`` on masked diffusion (the scheduler's mask
      mode, with the process's mask token): the time at which the model's
      schedule expects the state's masked fraction, as confidence unmasking
      does. The loop stops when no mask is left (the scheduler may commit
      more positions than planned with its threshold), so ``nfe`` can be
      below the number of steps. Like ``LLaDA2Pipeline``, the sampler writes
      the scheduler's tokens only where ``transfer_index`` or
      ``editing_transfer_index`` is True.
    - ``DiscreteDDIMScheduler`` on uniform diffusion: the scheduler fixes
      ``alpha = i / n`` at step ``i`` of ``n``; the model is called at the
      time where its own schedule has that ``alpha``
      (``time_at_masked_fraction(1 - i / n)``). The two schedules meet only
      through this inverse; the scheduler's posterior is that of its own
      linear schedule.
    - ``EntropyBoundScheduler`` on uniform diffusion: the scheduler has no
      schedule; the model is called at the same times as for the DDIM
      scheduler (a choice of this sampler).

    The keyword arguments of ``step`` other than the model output, the step,
    the state and the generator (``temperature``, ``threshold``, ...) are
    ``step_options``, passed at every step. Every random number comes from
    the generator; it must be on the sampling device (Diffusers' discrete
    schedulers draw on the device of the state, as DLMKit does).

    Not supported: prompts, the corrector of ``DiscreteDDIMScheduler``
    (``step_correct`` needs another model call, which the scheduler cannot
    make; a scheduler configured with ``corrector_steps`` is refused), the
    uniform mode of ``BlockRefinementScheduler``, other
    schedulers. The scheduler is used, not copied: it holds the state of
    one run. It is kept as ``diffusers_scheduler``; the sampler has no step
    form of its own (``scheduler(model)`` is not defined): the Diffusers
    scheduler is the step.

    Args:
        scheduler: A ``BlockRefinementScheduler``, ``DiscreteDDIMScheduler``
            or ``EntropyBoundScheduler``.
        num_inference_steps: The number of steps (model calls at most).
        step_options: Keyword arguments of the scheduler's ``step``.

    Raises:
        TypeError: For another scheduler, or a ``step_options`` key that the
            scheduler's ``step`` does not take or that the sampler sets.
        ValueError: For a ``DiscreteDDIMScheduler`` configured with
            ``corrector_steps``, which the sampler would not run.
    """

    requires = (HasInterpolatingMarginal,)
    requires_prediction = ("log_probs",)

    def __init__(
        self,
        scheduler: Any,
        num_inference_steps: int,
        step_options: dict[str, Any] | None = None,
    ) -> None:
        self.kind = _kind(scheduler)
        corrector = getattr(scheduler.config, "corrector_steps", 0)
        if corrector:
            raise ValueError(
                f"{type(scheduler).__name__} is configured with corrector_steps="
                f"{corrector}, but DiffusersSchedulerSampler does not run the "
                "corrector (step_correct needs another model call per corrector "
                "step); configure corrector_steps=0"
            )
        self.diffusers_scheduler = scheduler
        self.num_inference_steps = positive_int(
            "num_inference_steps", num_inference_steps
        )
        options = dict(step_options or {})
        accepted = set(inspect.signature(scheduler.step).parameters)
        reserved = {"model_output", "timestep", "sample", "generator", "return_dict"}
        if self.kind == "masked":
            reserved.add("mask_token_id")
        refused = sorted(set(options) - (accepted - reserved))
        if refused:
            raise TypeError(
                f"{type(scheduler).__name__}.step does not take {refused} as a "
                "step option (the sampler sets the model output, the step, the "
                "state, the generator and the mask token)"
            )
        self.step_options = options

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}({type(self.diffusers_scheduler).__name__}("
            f"{dict(self.diffusers_scheduler.config)}), num_inference_steps="
            f"{self.num_inference_steps}, step_options={self.step_options})"
        )

    def check(self, model: SamplingModel) -> None:
        """Also check that the process is the scheduler's: absorbing
        diffusion for ``BlockRefinementScheduler``, uniform diffusion for the
        others.

        Raises:
            IncompatibleComponentsError: If it is not.
        """
        super().check(model)
        process = model.process
        name = type(self.diffusers_scheduler).__name__
        if self.kind == "masked" and not satisfies(process, HasMaskingSchedule):
            raise IncompatibleComponentsError(
                f"{name} steps on masked diffusion, but the model's process is "
                f"{type(process).__name__}"
            )
        if self.kind == "uniform" and not isinstance(process, UniformDiffusion):
            raise IncompatibleComponentsError(
                f"{name} steps on uniform diffusion, but the model's process is "
                f"{type(process).__name__}"
            )

    def generate(
        self,
        model: SamplingModel,
        canvas: Canvas,
        *,
        generator: torch.Generator | None = None,
    ) -> SamplerOutput:
        scheduler, steps = self.diffusers_scheduler, self.num_inference_steps
        process = model.process
        schedule = cast(HasInterpolatingMarginal, process).schedule
        batch, length, device = canvas.batch_size, canvas.seq_len, canvas.device
        if "block_length" in inspect.signature(scheduler.set_timesteps).parameters:
            scheduler.set_timesteps(steps, device=device, block_length=length)
        else:
            scheduler.set_timesteps(steps, device=device)
        x = process.sample_prior((batch, length), device=device, generator=generator)
        options = dict(self.step_options)
        mask_id: int | None = None
        if self.kind == "masked":
            mask_id = cast(HasMaskingSchedule, process).mask_token_id
            options["mask_token_id"] = mask_id
        nfe = 0
        for i in range(steps):
            if mask_id is not None:
                masked = x == mask_id
                if not bool(masked.any()):
                    break
                fraction = masked.to(torch.float32).mean(-1)
            else:
                fraction = torch.full((batch,), 1.0 - i / steps, device=device)
            time = schedule.time_at_masked_fraction(fraction)
            output = predicted(model.predict(DiffusionState(x=x, t=time)), "log_probs")
            nfe += 1
            result = scheduler.step(
                output.to(torch.float32),
                i,
                x,
                generator=generator,
                return_dict=True,
                **options,
            )
            x = _committed(result, x)
        return SamplerOutput(tokens=x, nfe=nfe)


def _committed(result: Any, x: Tensor) -> Tensor:
    """The state after a step: the scheduler's ``prev_sample``, written only
    where it reports a commit when it reports one (LLaDA2Pipeline's rule)."""
    transfer = getattr(result, "transfer_index", None)
    if transfer is None:
        return result.prev_sample
    editing = getattr(result, "editing_transfer_index", None)
    commit = transfer if editing is None else transfer | editing
    return torch.where(commit, result.prev_sample, x)
