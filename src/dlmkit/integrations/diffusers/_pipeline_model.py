"""A DLMKit model in the call shape of a Diffusers text pipeline's network.

This module does not import Diffusers: the call shape is a plain
``nn.Module``.
"""

from dataclasses import dataclass
from typing import Any, cast

import torch
from torch import Tensor, nn
from transformers.utils import ModelOutput

from dlmkit._devices import model_device
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.protocols import HasMaskingSchedule, check_required_structure, satisfies
from dlmkit.samplers.base import SamplingModel, predicted, sampling_mode
from dlmkit.types import DiffusionState


@dataclass
class PipelineModelOutput(ModelOutput):
    """What :class:`PipelineModel` returns.

    Attributes:
        logits: The field of the model's prediction that the wrapper was
            built for (``log_probs`` by default), ``[B, L, V]``.
    """

    logits: Tensor | None = None


class PipelineModel(nn.Module):
    """A composed model behind the network call of ``LLaDA2Pipeline``.

    ``LLaDA2Pipeline`` (Diffusers 0.43) calls its network as
    ``model(input_ids, attention_mask=..., position_ids=...)`` and reads
    ``.logits``; it reads the network's ``device`` too. It passes no time,
    starts from a canvas of mask tokens and steps block by block on the
    prefix generated so far. This wrapper gives a DLMKit model that call:
    it builds the state from ``input_ids`` and the attention mask, calls
    ``model.predict`` in eval mode without gradients, and returns the
    prediction's ``prediction`` field as ``logits``.

    The pipeline gives no time, so the wrapper accepts only models whose
    output does not depend on it: absorbing diffusion (the pipeline's
    process), a network that reads tokens and declares ``reads_time =
    False`` (the LLaDA and Dream ports, the DDiT without time conditioning
    as in the MDLM preset), no representation. The state's time is still
    set, to the time at which the model's schedule expects the masked
    fraction of the window's valid positions; the accepted models do not
    read it.

    ``DiffusionGemmaPipeline`` calls the internals of its own
    encoder-decoder network and starts from uniformly random tokens; no
    DLMKit model has that call, and this wrapper is not meant for it.

    Args:
        model: A composed model (``DiffusionLanguageModel`` or any model with
            ``process``, ``representation``, ``parameterization``,
            ``network`` and ``predict``).
        prediction: The prediction field returned as ``logits``: the field
            the pipeline's scheduler steps on (``"log_probs"`` for the
            built-in step forms of absorbing diffusion, ``"logits"`` for the
            LLaDA and Dream step forms).

    Raises:
        IncompatibleComponentsError: If the model's output depends on the
            time, its process is not absorbing diffusion, it has a
            representation, its parameterization does not provide the
            field, or its objective requires an attention structure, which
            the pipeline does not build
            (:func:`dlmkit.protocols.check_required_structure`).
    """

    def __init__(self, model: nn.Module, prediction: str = "log_probs") -> None:
        super().__init__()
        check_pipeline_model(model, prediction)
        self.model = model
        self.prediction = prediction

    @property
    def device(self) -> torch.device:
        """The model's device, or the device Accelerate's hooks run it on
        while they offload its first parameter (the pipeline reads it to
        choose its execution device)."""
        return model_device(self.model)

    @property
    def dtype(self) -> torch.dtype:
        """The dtype of the model's first parameter."""
        return next(self.model.parameters()).dtype

    def forward(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        position_ids: Tensor | None = None,
    ) -> PipelineModelOutput:
        """The prediction field for ``input_ids``.

        Args:
            input_ids: ``[B, L]`` tokens.
            attention_mask: ``[B, L]``, 1 (or True) at valid positions; a
                mask with every position valid is dropped, as the samplers
                drop it.
            position_ids: The positions ``0, ..., L - 1`` (DLMKit networks
                place tokens by their index), or ``None``.

        Raises:
            ValueError: If ``position_ids`` are not ``0, ..., L - 1`` in
                every row.
        """
        length = input_ids.shape[1]
        if position_ids is not None:
            expected = torch.arange(length, device=position_ids.device)
            if not bool((position_ids == expected).all()):
                raise ValueError(
                    "PipelineModel takes position_ids 0, ..., L - 1 only: DLMKit "
                    "networks place tokens by their index"
                )
        valid = None
        if attention_mask is not None:
            valid = attention_mask.to(torch.bool)
            if bool(valid.all()):
                valid = None
        model = cast(Any, self.model)
        process = cast(HasMaskingSchedule, model.process)
        masked = input_ids == process.mask_token_id
        if valid is None:
            fraction = masked.to(torch.float32).mean(-1)
        else:
            counted = (masked & valid).sum(-1).to(torch.float32)
            fraction = counted / valid.sum(-1).clamp(min=1).to(torch.float32)
        time = process.schedule.time_at_masked_fraction(fraction)
        state = DiffusionState(x=input_ids, t=time, attention_mask=valid)
        with sampling_mode(self.model):
            output = predicted(model.predict(state), self.prediction)
        return PipelineModelOutput(logits=output)


def check_pipeline_model(model: object, prediction: str) -> None:
    """Refuse a model that a pipeline passing no time cannot drive.

    Raises:
        IncompatibleComponentsError: See :class:`PipelineModel`.
    """
    sampling = cast(SamplingModel, model)
    name = type(model).__name__
    if not satisfies(sampling.process, HasMaskingSchedule):
        raise IncompatibleComponentsError(
            f"{name} has the process {type(sampling.process).__name__}; a Diffusers "
            "text pipeline of masked diffusion (LLaDA2Pipeline) needs absorbing "
            "diffusion (a process with a mask token)"
        )
    if sampling.representation is not None:
        raise IncompatibleComponentsError(
            f"{name} has a representation; the pipeline steps on tokens"
        )
    network = getattr(model, "network", None)
    if not getattr(network, "reads_tokens", True):
        raise IncompatibleComponentsError(
            f"the network of {name} reads continuous states; the pipeline steps "
            "on tokens"
        )
    if getattr(network, "reads_time", True):
        raise IncompatibleComponentsError(
            f"the network {type(network).__name__} reads the time "
            "(reads_time is not False), but a Diffusers text pipeline calls its "
            "network without one; only networks that ignore the time (the LLaDA "
            "and Dream ports, the DDiT without time conditioning) can be driven "
            "by it. Use a DLMKit sampler for this model"
        )
    provides = getattr(sampling.parameterization, "provides", ())
    if prediction not in provides:
        raise IncompatibleComponentsError(
            f"{type(sampling.parameterization).__name__} provides "
            f"{', '.join(provides) if provides else 'no field'}, not {prediction}"
        )
    check_required_structure("PipelineModel (the Diffusers pipeline's network)", model)
