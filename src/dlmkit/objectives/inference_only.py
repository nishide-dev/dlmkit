"""An objective for models that are built for inference only."""

import torch
from torch import Tensor

from dlmkit.objectives.base import DenoisingModel, Objective
from dlmkit.registry import register
from dlmkit.types import LossOutput


@register("inference_only")
class InferenceOnlyObjective(Objective):
    """The objective of a composed model built for inference only: it
    computes no loss.

    The composed model needs an objective. A model whose training is not
    implemented (a port of published weights whose method has no DLMKit
    objective, for instance one built without a representation) takes this
    one, so that it can be built, saved and read back from its saved
    configuration (``{"type": "inference_only"}``). It requires nothing of
    the process, the representation (none is accepted) or the
    parameterization, and has no arguments.

    Computing the loss raises ``ValueError``, as the losses of the other
    inference-only models do.
    """

    def forward(
        self,
        model: DenoisingModel,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        *,
        generator: torch.Generator | None = None,
        target_mask: Tensor | None = None,
    ) -> LossOutput:
        """Refused.

        Raises:
            ValueError: Always: the model is for inference only.
        """
        del model, input_ids, attention_mask, generator, target_mask
        raise ValueError(
            "this model is for inference only: its objective "
            "(InferenceOnlyObjective) computes no loss; build the model with "
            "another objective to train it"
        )
