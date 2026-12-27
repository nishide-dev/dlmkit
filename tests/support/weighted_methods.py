"""Diffusion methods with trainable weights, their own or shared with the
model, for tests only: no component that DLMKit ships has any."""

import torch
from torch import Tensor, nn

from dlmkit.methods.method import DiffusionMethod
from dlmkit.methods.presets import mdlm_method
from dlmkit.models import TransformerModel
from dlmkit.parameterizations import SUBSParameterization
from dlmkit.processes.base import GenerativeProcess
from dlmkit.types import DiffusionState, Prediction
from tests.plain.baseline import inputs

ADAPTER = "parameterization.adapter"
"""The name in the method of its one module with weights."""
WEIGHTS = [f"{ADAPTER}.weight", f"{ADAPTER}.bias"]
"""The names in the method of its trainable parameters: a matrix (an
``nn.Linear`` weight, which Muon takes) and a vector."""


class AdaptedSUBS(SUBSParameterization):
    """SUBS on the logits plus a learned linear map of them."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        self.adapter = nn.Linear(inputs.VOCAB, inputs.VOCAB)
        generator = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for parameter in self.adapter.parameters():
                parameter.normal_(std=0.1, generator=generator)

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: GenerativeProcess
    ) -> Prediction:
        return super().forward(raw + self.adapter(raw), state, process=process)


class TiedSUBS(SUBSParameterization):
    """SUBS on the logits plus a map of them through a matrix that belongs to
    the model (the same tensor object, registered here too) and a learned
    bias of its own."""

    def __init__(self, table: nn.Parameter) -> None:
        super().__init__()
        self.table = table
        self.bias = nn.Parameter(torch.zeros(inputs.VOCAB))

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: GenerativeProcess
    ) -> Prediction:
        mixed = raw @ self.table @ self.table.mT
        return super().forward(raw + mixed + self.bias, state, process=process)


def tied_method(model: TransformerModel) -> DiffusionMethod:
    """MDLM with :class:`TiedSUBS` on the model's input embedding table. Not
    built with ``swap``, which copies the components, the table included."""
    preset = mdlm_method(mask_token_id=inputs.MASK)
    table = model.get_input_embeddings().get_parameter("weight")
    return DiffusionMethod(preset.process, TiedSUBS(table), preset.objective)


def weighted_method(seed: int) -> DiffusionMethod:
    """MDLM with :class:`AdaptedSUBS`, whose weights are drawn from ``seed``."""
    return mdlm_method(mask_token_id=inputs.MASK).swap(
        parameterization=AdaptedSUBS(seed)
    )
