"""An objective for models that are built for inference only."""

import torch
from torch import Tensor

from dlmkit.objectives.base import DenoisingModel, Objective
from dlmkit.registry import register
from dlmkit.types import LossOutput


@register("inference_only")
class InferenceOnlyObjective(Objective):
    """The objective of a method for inference only: it computes no loss.

    A method needs an objective. One whose training is not implemented (for a
    port of published weights whose training has no DLMKit objective) takes this
    one. It requires nothing of the process, the representation (none is
    accepted) or the parameterization, and has no arguments.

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
            ValueError: Always: the method is for inference only.
        """
        del model, input_ids, attention_mask, generator, target_mask
        raise ValueError(
            "this method is for inference only: its objective "
            "(InferenceOnlyObjective) computes no loss; to train, build the "
            "method with another objective (for FLUNG, "
            "flung_method(objective=flung_objective(...)), which binds an "
            "EmbeddingDiffusionModel)"
        )
