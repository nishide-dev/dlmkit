"""Stand-ins for the parts of a model that this package does not define.

The components here (processes, schedules, parameterizations, objectives) are
used by a model that holds a network. The tests need such a model, so this
module provides small stand-ins: a network (a token or embedding
``Denoiser`` around a ``Backbone``), an embedding ``EmbeddingRepresentation``
and ``ComposedModel``, which composes them as a model does: it checks the
components with :func:`dlmkit.protocols.check_components` when it is built and
when a component is replaced, predicts through the parameterization, and
hands itself to the objective as the ``DenoisingModel``.
"""

import math
import operator
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.objectives.base import Objective
from dlmkit.objectives.mdlm import MDLMObjective
from dlmkit.parameterizations.base import Parameterization
from dlmkit.parameterizations.subs import SUBSParameterization
from dlmkit.processes.base import GenerativeProcess
from dlmkit.processes.masked import MaskedDiffusion
from dlmkit.protocols import check_components
from dlmkit.schedules.interpolating import (
    InterpolatingSchedule,
    LogLinearInterpolatingSchedule,
)
from dlmkit.schedules.time_samplers import UniformTimeSampler
from dlmkit.types import DiffusionState, LossOutput, Prediction


@dataclass
class Batch:
    """Clean token sequences: ``input_ids`` ``[B, L]`` and an optional mask."""

    input_ids: Tensor
    attention_mask: Tensor | None = None


class Denoiser(nn.Module, ABC):
    """A network: maps a state to the raw output the parameterization reads."""

    @abstractmethod
    def forward(self, state: DiffusionState) -> Tensor:
        """Return the raw output for ``state``."""


class Backbone(nn.Module):
    """A small time-conditioned transformer over hidden states ``[B, L, H]``.

    Learned positions (up to ``max_length``) and the time embedding are added
    to the input; each layer is a ``torch.nn.TransformerEncoderLayer`` that
    does not attend to invalid positions.
    """

    def __init__(
        self,
        hidden_size: int,
        num_layers: int = 1,
        num_heads: int = 1,
        dropout: float = 0.0,
        max_length: int = 64,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.time = nn.Linear(1, hidden_size)
        self.position = nn.Parameter(torch.randn(max_length, hidden_size))
        self.layers = nn.ModuleList(
            nn.TransformerEncoderLayer(
                hidden_size,
                num_heads,
                dim_feedforward=2 * hidden_size,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            )
            for _ in range(num_layers)
        )

    def forward(
        self, h: Tensor, t: Tensor, attention_mask: Tensor | None = None
    ) -> Tensor:
        h = h + self.position[: h.shape[1]] + self.time(t.to(h.dtype)[:, None])[:, None]
        padding = None if attention_mask is None else ~attention_mask
        for layer in self.layers:
            h = layer(h, src_key_padding_mask=padding)
        return h


class TokenDenoiser(Denoiser):
    """Embeds tokens, runs the backbone and returns logits ``[B, L, V]``.

    The output layer starts at zero, so a fresh network predicts uniformly;
    tests that need an informative prediction randomize the parameters.
    """

    def __init__(self, backbone: Backbone, vocab_size: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.vocab_size = operator.index(vocab_size)
        hidden_size = backbone.hidden_size
        self.embedding = nn.Embedding(self.vocab_size, hidden_size)
        self.head = nn.Linear(hidden_size, self.vocab_size)
        bound = 1 / math.sqrt(hidden_size)
        nn.init.uniform_(self.embedding.weight, -bound, bound)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, state: DiffusionState) -> Tensor:
        h = self.backbone(self.embedding(state.x), state.t, state.attention_mask)
        return self.head(h)


class EmbeddingDenoiser(Denoiser):
    """Maps a continuous state ``[B, L, D]`` to an output ``[B, L, D]``."""

    def __init__(self, backbone: Backbone, embedding_dim: int) -> None:
        super().__init__()
        self.backbone = backbone
        self.embedding_dim = operator.index(embedding_dim)
        self.in_proj = nn.Linear(self.embedding_dim, backbone.hidden_size)
        self.out_proj = nn.Linear(backbone.hidden_size, self.embedding_dim)

    def forward(self, state: DiffusionState) -> Tensor:
        h = self.backbone(self.in_proj(state.x), state.t, state.attention_mask)
        return self.out_proj(h)


class EmbeddingRepresentation(nn.Module):
    """Learned token embeddings, rescaled to norm ``sqrt(D)`` when
    ``normalize``; rounding by the nearest embedding."""

    def __init__(
        self, vocab_size: int, embedding_dim: int, normalize: bool = True
    ) -> None:
        super().__init__()
        self.embedding_dim = operator.index(embedding_dim)
        self.normalize = normalize
        self.embedding = nn.Embedding(operator.index(vocab_size), self.embedding_dim)

    def _table(self) -> Tensor:
        weight = self.embedding.weight
        if not self.normalize:
            return weight
        return math.sqrt(weight.shape[-1]) * F.normalize(weight, dim=-1)

    def encode(self, input_ids: Tensor) -> Tensor:
        return F.embedding(input_ids, self._table())

    def decode_logits(self, x: Tensor) -> Tensor:
        """``-||x - e_v||^2 / 2`` in float32, ``[B, L, D]`` -> ``[B, L, V]``."""
        x = x.float()
        table = self._table().float()
        return (
            x @ table.T
            - 0.5 * (x * x).sum(-1, keepdim=True)
            - 0.5 * (table * table).sum(-1)
        )

    def decode(self, x: Tensor) -> Tensor:
        return self.decode_logits(x).argmax(dim=-1)


_COMPONENTS = ("process", "parameterization", "objective", "representation")


class ComposedModel(nn.Module):
    """A process, a network, a parameterization, an objective and an optional
    representation, composed as a model composes them.

    The components are checked with :func:`check_components` when the model
    is built and when one of them is replaced (a rejected replacement leaves
    the model unchanged). ``predict`` applies the parameterization to the
    network's output and rejects a prediction without a field the
    parameterization declares in ``provides``.
    """

    process: GenerativeProcess
    denoiser: nn.Module
    parameterization: Parameterization
    objective: Objective
    representation: nn.Module | None

    def __init__(
        self,
        process: GenerativeProcess,
        denoiser: nn.Module,
        parameterization: Parameterization,
        objective: Objective,
        representation: nn.Module | None = None,
    ) -> None:
        super().__init__()
        check_components(
            process=process,
            parameterization=parameterization,
            objective=objective,
            representation=representation,
        )
        object.__setattr__(self, "_ready", False)
        self.process = process
        self.denoiser = denoiser
        self.parameterization = parameterization
        self.objective = objective
        self.representation = representation
        object.__setattr__(self, "_ready", True)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in _COMPONENTS and self.__dict__.get("_ready", False):
            parts = {part: getattr(self, part) for part in _COMPONENTS}
            parts[name] = value
            check_components(**parts)
        super().__setattr__(name, value)

    def predict(self, state: DiffusionState) -> Prediction:
        prediction = self.parameterization(
            self.denoiser(state), state, process=self.process
        )
        for field in self.parameterization.provides:
            if getattr(prediction, field) is None:
                raise IncompatibleComponentsError(
                    f"{type(self.parameterization).__name__} declares {field} in "
                    "`provides` but returned a prediction without it"
                )
        return prediction

    def compute_loss(
        self, batch: Batch, *, generator: torch.Generator | None = None
    ) -> LossOutput:
        return self.objective(
            self, batch.input_ids, batch.attention_mask, generator=generator
        )


def create_mdlm(
    *,
    backbone: Backbone,
    vocab_size: int,
    mask_token_id: int,
    schedule: InterpolatingSchedule | None = None,
    objective: Objective | None = None,
) -> ComposedModel:
    """MDLM's components around ``backbone``: absorbing diffusion, SUBS and
    the MDLM objective with stratified times (independent strata)."""
    return ComposedModel(
        process=MaskedDiffusion(
            LogLinearInterpolatingSchedule() if schedule is None else schedule,
            mask_token_id,
        ),
        denoiser=TokenDenoiser(backbone, vocab_size),
        parameterization=SUBSParameterization(),
        objective=(
            MDLMObjective(UniformTimeSampler(eps=1e-3, independent_strata=True))
            if objective is None
            else objective
        ),
    )
