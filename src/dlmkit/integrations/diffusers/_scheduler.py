"""A DLMKit step form as a Diffusers scheduler.

This module imports Diffusers when it is imported; its package imports it
only when one of its names is first used.
"""

import inspect
from dataclasses import dataclass
from typing import Any

from dlmkit._optional import import_optional

# Imported through import_optional first, so that a missing Diffusers names
# the extra to install.
import_optional("diffusers")

import torch  # noqa: E402
from diffusers import ConfigMixin, SchedulerMixin  # noqa: E402
from diffusers.utils import BaseOutput  # noqa: E402
from torch import Tensor  # noqa: E402

from dlmkit.samplers.steps import StepScheduler  # noqa: E402
from dlmkit.types import DiffusionState  # noqa: E402


@dataclass
class DLMKitSchedulerOutput(BaseOutput):
    """What :meth:`DLMKitScheduler.step` returns: the outputs that
    ``LLaDA2Pipeline`` reads.

    Attributes:
        prev_sample: The block after the step, ``[B, block_length]``.
        transfer_index: True where the step changed a token (the pipeline
            writes ``prev_sample`` only there).
        editing_transfer_index: All False: a DLMKit step form does not edit
            a committed token.
        sampled_tokens: ``prev_sample`` (the pipeline reads it only to stop
            at EOS, which this scheduler does not do, and to pass it to a
            callback).
        sampled_probs: ``None``; DLMKit step forms do not report the
            probabilities of the tokens they choose.
    """

    prev_sample: Tensor
    transfer_index: Tensor
    editing_transfer_index: Tensor
    sampled_tokens: Tensor
    sampled_probs: Tensor | None = None


# ty cannot resolve Diffusers' base classes, which Diffusers replaces by
# placeholders when torch is missing.
class DLMKitScheduler(SchedulerMixin, ConfigMixin):  # ty: ignore[unsupported-base]
    """A DLMKit step form (any :class:`~dlmkit.samplers.StepScheduler`) as a
    scheduler of ``LLaDA2Pipeline``.

    ``LLaDA2Pipeline`` (Diffusers 0.43) owns a block-wise loop over a canvas
    of mask tokens: for each block it calls the network on the prefix so
    far, then ``step(model_output=<the block's logits>, timestep=<the step
    index within the block, from 0>, sample=<the block's tokens>,
    mask_token_id=..., prompt_mask=<[block_length] bool>, generator=...,
    ...)``, writes ``prev_sample`` where ``transfer_index`` is True, and asks
    ``check_block_should_continue`` whether to step the block again. It reads
    ``config.block_length`` when the call gives none, and calls
    ``check_eos_finished``.

    This scheduler runs the wrapped step form once per block, as the generic
    loop :class:`~dlmkit.samplers.StepSampler` runs it once per canvas:

    - At the first step of a block it calls the step form's
      ``set_timesteps(num_inference_steps, device, ...)`` with the options
      the generic loop gives (``generator``, ``num_positions``: the block's
      positions outside the prompt; ``fixed_positions``: the prompt's
      positions of the block, per row), and checks that the step form's
      ``mask_token_id`` (when it has one) is the pipeline's.
    - The number of steps is the pipeline's: ``LLaDA2Pipeline`` (0.43) calls
      ``set_timesteps(min(num_inference_steps, gen_length // minimal_topk))``
      before any step, so with ``num_inference_steps > gen_length`` a block
      gets ``gen_length`` steps. A step form whose ``timesteps`` do not
      have that many entries after ``set_timesteps`` is refused
      (``ValueError``).
    - At each step it passes ``model_output`` as it comes (the network's
      ``logits``; with a DLMKit model, :class:`PipelineModel` returns the
      prediction field the step form steps on), the step form's own time
      (``timesteps[i]``) and the block, and reports the changed positions
      as ``transfer_index``. A step may change only the positions that hold
      the mask token and are not the prompt's (it reveals them); a step that
      changes any other position (a prompt token, or a token revealed
      earlier) is refused, since the pipeline cannot tell an edit from a
      reveal. A step form that declares ``edits_decoded_positions = True``
      (``ReMDMScheduler`` with ``eta`` above 0) is refused when this
      scheduler is built (``ValueError``).
    - It stops a block once every step of the step form has run, or once no
      mask is left (the pipeline calls the network once more in that case:
      the pipeline counts the masks before the call).
    - A step form with ``model_state`` has it called before each step, as
      the generic loop calls it, for what it prepares (the LLaDA step form
      finds the fixed positions there). The pipeline has already called the
      network on the block's tokens without a time, so the returned state
      must be what the network saw: the block's tokens, unchanged, as a
      plain ``DiffusionState`` without an attention mask or other model
      inputs. Any other state is refused (``ValueError``): a doubled batch
      (LLaDA's classifier-free guidance), changed token values, or added
      inputs (ELF's, an attention structure, position ids, a
      self-conditioning input, a target time, clean tokens, a log-SNR). A
      step form
      that declares ``"attention_structure"`` or ``"position_ids"`` in its
      ``model_state_fields`` (the fields its ``model_state`` sets; the
      block-diffusion step form) is refused when this scheduler is built;
      what a step form requires of the network (``requires_network``) is
      not read.

    The step form's own settings decide sampling. The pipeline's sampling
    and editing options (``temperature``, ``top_p``, ``top_k``,
    ``sampling_method``, ``threshold``, ``editing_threshold``,
    ``minimal_topk``, ``max_post_steps``) are accepted at their defaults,
    which then have no effect, and refused with any other value
    (``ValueError``). Stopping at EOS is refused: pass ``eos_early_stop=False``
    when the pipeline has an EOS token. A step form with the end-of-sequence
    rule (``eos_token_id`` not ``None``; ``StepSampler.variable_length``) is
    refused when this scheduler is built (``ValueError``): the pipeline owns
    the loop and would not read where rows end.

    With one block that covers the prompt and the generated positions
    (``block_length = prompt length + gen_length``), the pipeline calls the
    network on the whole canvas at every step, and the tokens are those of
    the generic loop with the same step form, generator and prompt, for a
    network that does not read the time.

    The configuration holds ``block_length`` and ``num_inference_steps``;
    the step form is not saved with it (it is not JSON). A pipeline saved
    with this scheduler cannot load it back: build it again.

    Args:
        scheduler: The step form, such as ``sampler.scheduler(model)`` or a
            researcher's own class. It must step on absorbing diffusion (the
            pipeline's process) and keep the positions that are not masks.
        block_length: The pipeline's default block length.
        num_inference_steps: The steps per block when ``set_timesteps`` is
            not called.
    """

    order = 1

    def __init__(
        self,
        scheduler: StepScheduler,
        block_length: int = 32,
        num_inference_steps: int = 32,
    ) -> None:
        # The configuration is registered by hand: Diffusers' decorator maps
        # positional arguments onto the wrong names when one is left out of
        # the configuration, and the step form is not JSON.
        if getattr(scheduler, "eos_token_id", None) is not None:
            raise ValueError(
                f"{type(scheduler).__name__} sets eos_token_id (the end-of-sequence "
                "rule of DLMKit's generic loop), which LLaDA2Pipeline does not "
                "read: the pipeline owns the loop. Use the step form with "
                "StepSampler, or one without eos_token_id"
            )
        if getattr(scheduler, "edits_decoded_positions", False) is True:
            raise ValueError(
                f"{type(scheduler).__name__} declares edits_decoded_positions: its "
                "steps may remask a decoded token, which LLaDA2Pipeline cannot "
                "tell from a reveal. Use the step form with DLMKit's generic loop "
                "(StepSampler), or one that does not remask"
            )
        emitted = getattr(scheduler, "model_state_fields", ())
        if isinstance(emitted, tuple) and (
            "attention_structure" in emitted or "position_ids" in emitted
        ):
            raise ValueError(
                f"{type(scheduler).__name__} gives the model states with an "
                "attention structure or position ids (its model_state_fields name "
                "them), which LLaDA2Pipeline cannot pass: it calls its network on "
                "the block with the tokens, the attention mask and its own "
                "positions. Use the step form with DLMKit's generic loop "
                "(StepSampler)"
            )
        self.register_to_config(
            block_length=block_length, num_inference_steps=num_inference_steps
        )
        self.scheduler = scheduler
        self.num_inference_steps = num_inference_steps
        self.timesteps = torch.arange(num_inference_steps)
        self._device: Any = None
        self._index = 0
        self._steps = 0

    def set_timesteps(
        self,
        num_inference_steps: int,
        device: str | torch.device | None = None,
        block_length: int | None = None,
    ) -> None:
        """Set the steps per block. ``timesteps`` are the step indices the
        pipeline passes; the step form's own times are set at the start of
        each block."""
        if num_inference_steps <= 0:
            raise ValueError(
                f"num_inference_steps must be positive, got {num_inference_steps}"
            )
        self.num_inference_steps = num_inference_steps
        self.timesteps = torch.arange(num_inference_steps, device=device)
        self._device = device

    def _begin_block(
        self,
        sample: Tensor,
        mask_token_id: int | None,
        prompt_mask: Tensor,
        generator: torch.Generator | None,
    ) -> None:
        inner = self.scheduler
        accepted = inspect.signature(inner.set_timesteps).parameters
        options: dict[str, Any] = {}
        if "generator" in accepted:
            options["generator"] = generator
        if "num_positions" in accepted:
            options["num_positions"] = int((~prompt_mask[0]).sum())
        if "fixed_positions" in accepted:
            options["fixed_positions"] = prompt_mask
        inner.set_timesteps(self.num_inference_steps, device=sample.device, **options)
        own = getattr(inner, "mask_token_id", None)
        if own is not None and mask_token_id is not None and own != mask_token_id:
            raise ValueError(
                f"the pipeline's mask token is {mask_token_id}, but "
                f"{type(inner).__name__} steps with the mask token {own}"
            )
        if len(inner.timesteps) != self.num_inference_steps:
            raise ValueError(
                f"{type(inner).__name__} has {len(inner.timesteps)} steps after "
                f"set_timesteps({self.num_inference_steps}); LLaDA2Pipeline runs "
                "min(num_inference_steps, gen_length // minimal_topk) steps per "
                "block, and the step form must take that number"
            )
        self._index = 0
        self._steps = len(inner.timesteps)

    def _prepare(
        self, sample: Tensor, time: Tensor, generator: torch.Generator | None
    ) -> None:
        """Call the step form's ``model_state``, if any, for what it prepares;
        refuse a state other than the one the pipeline's network saw."""
        model_state = getattr(self.scheduler, "model_state", None)
        if model_state is None:
            return
        options: dict[str, Any] = {}
        if "attention_mask" in inspect.signature(model_state).parameters:
            options["attention_mask"] = None
        state = model_state(sample, time, generator=generator, **options)
        if tuple(state.x.shape[:2]) != tuple(sample.shape):
            raise ValueError(
                f"{type(self.scheduler).__name__}.model_state calls the model on a "
                f"state of shape {tuple(state.x.shape[:2])}, not the block's "
                f"{tuple(sample.shape)} (classifier-free guidance doubles the "
                "batch); the pipeline calls its network once on the block"
            )
        name = type(self.scheduler).__name__
        if not torch.equal(state.x, sample):
            raise ValueError(
                f"{name}.model_state changes the token values the model sees, but "
                "LLaDA2Pipeline has already called its network on the block's own "
                "tokens; this step form cannot run in the pipeline"
            )
        extra = type(state) is not DiffusionState or any(
            value is not None
            for value in (
                state.attention_mask,
                state.total_noise,
                state.attention_structure,
                state.position_ids,
                state.self_condition,
                state.target_time,
                state.clean_tokens,
                state.log_snr,
            )
        )
        if extra:
            raise ValueError(
                f"{name}.model_state gives the model inputs ({type(state).__name__}"
                "; an attention mask, total noise, an attention structure, "
                "position ids, a self-conditioning input, a target time, clean "
                "tokens or a log-SNR) that LLaDA2Pipeline cannot pass: it calls its "
                "network with the tokens, the attention mask and the positions only"
            )

    def step(
        self,
        model_output: Tensor,
        timestep: int | Tensor,
        sample: Tensor,
        *,
        mask_token_id: int | None = None,
        prompt_mask: Tensor | None = None,
        generator: torch.Generator | None = None,
        return_dict: bool = True,
        **options: Any,
    ) -> DLMKitSchedulerOutput | tuple[Tensor, ...]:
        """One step of the wrapped step form on the block ``sample``.

        Args:
            model_output: The network's output for the block,
                ``[B, block_length, V]``, passed to the step form as it is.
            timestep: The step index within the block (0 starts a block).
            sample: The block's tokens, ``[B, block_length]``.
            mask_token_id: The pipeline's mask token.
            prompt_mask: ``[block_length]`` bool, True at prompt positions,
                which the step keeps.
            generator: Passed to the step form.
            return_dict: Return a :class:`DLMKitSchedulerOutput`, or the
                tuple of its fields.
            **options: The pipeline's sampling and editing options, accepted
                at the pipeline's defaults only.

        Raises:
            ValueError: For an option other than its default, a step that
                changes a position that was not a mask, or what the class
                lists.
        """
        _check_options(options)
        index = int(timestep)
        batch, length = sample.shape
        fixed = (
            torch.zeros(length, dtype=torch.bool, device=sample.device)
            if prompt_mask is None
            else prompt_mask.to(device=sample.device, dtype=torch.bool)
        )
        fixed = fixed.expand(batch, length)
        if index == 0:
            self._begin_block(sample, mask_token_id, fixed, generator)
        open_masks = (
            True if mask_token_id is None else bool((sample == mask_token_id).any())
        )
        if self._index < self._steps and open_masks:
            inner = self.scheduler
            time = inner.timesteps[self._index]
            self._prepare(sample, time, generator)
            self._index += 1
            result = inner.step(model_output, time, sample, generator=generator)
            prev = result[0] if isinstance(result, tuple) else result.prev_sample
            revealable = ~fixed
            if mask_token_id is not None:
                revealable = revealable & (sample == mask_token_id)
            if bool(((prev != sample) & ~revealable).any()):
                raise ValueError(
                    f"{type(inner).__name__}.step changed a position that was not "
                    "a mask (a prompt token or a token revealed earlier); in "
                    "LLaDA2Pipeline a step may only reveal masked positions"
                )
        else:
            prev = sample
        transfer = prev != sample
        output = DLMKitSchedulerOutput(
            prev_sample=prev,
            transfer_index=transfer,
            editing_transfer_index=torch.zeros_like(transfer),
            sampled_tokens=prev,
        )
        if not return_dict:
            return (
                output.prev_sample,
                output.transfer_index,
                output.editing_transfer_index,
                output.sampled_tokens,
            )
        return output

    def check_eos_finished(self, **ignored: Any) -> Tensor:
        """Refuse: LLaDA2Pipeline calls this only to stop at EOS, which a DLMKit
        step form does not do.

        Raises:
            ValueError: Always.
        """
        raise ValueError(
            "DLMKitScheduler does not stop at EOS: the step form's own settings "
            "decide sampling; call LLaDA2Pipeline with eos_early_stop=False"
        )

    def check_block_should_continue(
        self, step_idx: int, masks_remaining: bool, **options: Any
    ) -> bool:
        """Step the block again while masks were left before the last step
        and the step form has steps left.

        Raises:
            ValueError: If ``max_post_steps`` is not the pipeline's default.
        """
        _check_options({"max_post_steps": options.get("max_post_steps", _UNSET)})
        return bool(masks_remaining) and step_idx < self._steps


_UNSET = object()

_PIPELINE_OPTIONS = (
    "temperature",
    "top_p",
    "top_k",
    "sampling_method",
    "threshold",
    "editing_threshold",
    "minimal_topk",
    "max_post_steps",
)


def _pipeline_defaults() -> dict[str, Any]:
    """The defaults of ``LLaDA2Pipeline.__call__`` for its sampling and
    editing options."""
    pipeline = import_optional("diffusers.pipelines.llada2.pipeline_llada2")
    parameters = inspect.signature(pipeline.LLaDA2Pipeline.__call__).parameters
    return {
        name: parameters[name].default
        for name in _PIPELINE_OPTIONS
        if name in parameters
    }


def _check_options(options: dict[str, Any]) -> None:
    """Refuse a pipeline option that is not at the pipeline's default."""
    defaults = _pipeline_defaults()
    for name, value in options.items():
        if value is _UNSET:
            continue
        if name not in defaults:
            raise ValueError(
                f"DLMKitScheduler.step does not take {name!r}: the step form's own "
                "settings decide sampling"
            )
        if value != defaults[name]:
            raise ValueError(
                f"LLaDA2Pipeline was called with {name}={value!r}, but "
                "DLMKitScheduler cannot honour it: the step form's own settings "
                f"decide sampling; leave {name} at its default "
                f"({defaults[name]!r})"
            )
