"""A diffusion method with trainable weights of its own, for tests only: no
component that DLMKit ships has any."""

import torch
from torch import Tensor, nn

from dlmkit._methods.method import DiffusionMethod
from dlmkit._methods.presets import mdlm_method
from dlmkit.parameterizations import SUBSParameterization
from dlmkit.processes.base import GenerativeProcess
from dlmkit.types import DiffusionState, Prediction
from tests.plain.baseline import cases

ADAPTER = "parameterization.adapter"
"""The name in the method of its one module with weights."""
WEIGHTS = [f"{ADAPTER}.weight", f"{ADAPTER}.bias"]
"""The names in the method of its trainable parameters: a matrix (an
``nn.Linear`` weight, which Muon takes) and a vector."""


class AdaptedSUBS(SUBSParameterization):
    """SUBS on the logits plus a learned linear map of them."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        self.adapter = nn.Linear(cases.VOCAB, cases.VOCAB)
        generator = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for parameter in self.adapter.parameters():
                parameter.normal_(std=0.1, generator=generator)

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: GenerativeProcess
    ) -> Prediction:
        return super().forward(raw + self.adapter(raw), state, process=process)


def weighted_method(seed: int) -> DiffusionMethod:
    """MDLM with :class:`AdaptedSUBS`, whose weights are drawn from ``seed``."""
    return mdlm_method(mask_token_id=cases.MASK).swap(
        parameterization=AdaptedSUBS(seed)
    )
