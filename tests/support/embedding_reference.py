"""The two children of ``EmbeddingDiffusionModel`` (one of DLMKit's own
networks over continuous states, and an embedding table), built and held apart:
the reference of the model that holds them. The same method over both: a
comparison tells of what the model adds to its children (its declarations, its
call and its names), and not of the method or of the children."""

import copy
from typing import Any, ClassVar, cast

import torch
from torch import nn

from dlmkit.methods.method import BoundMethod
from dlmkit.models import (
    DDiTConfig,
    DDiTModel,
    EmbeddingRepresentation,
    TransformerModel,
)
from dlmkit.models.embedding.configuration_embedding_diffusion import (
    EmbeddingDiffusionConfig,
)
from dlmkit.models.embedding.modeling_embedding_diffusion import EmbeddingDiffusionModel
from dlmkit.types import DiffusionState


class Parts(nn.Module):
    """A network and an embedding table built from ``config``, with what a
    method reads of a model written out."""

    reads_tokens = False
    state_type = DiffusionState
    state_inputs: ClassVar[dict[str, str]] = {}

    def __init__(self, config: EmbeddingDiffusionConfig) -> None:
        super().__init__()
        config = copy.deepcopy(config)
        assert config.network is not None and config.representation is not None
        ddit = isinstance(config.network, DDiTConfig)
        build: Any = DDiTModel if ddit else TransformerModel
        self.network = build(config.network)
        self.representation = EmbeddingRepresentation(cast(Any, config.representation))
        self.token_representation = self.representation
        self.reads_time = self.network.reads_time
        self.config = config

    @property
    def capabilities(self) -> tuple[str, ...]:
        return self.network.capabilities

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.network(*args, **kwargs)


def over_parts(bound: BoundMethod) -> BoundMethod:
    """The method of ``bound`` over :class:`Parts` with a copy of the weights of
    the network of ``bound``, in its dtype and mode."""
    model = bound.network
    assert isinstance(model, EmbeddingDiffusionModel)
    parts = Parts(model.config).to(next(model.parameters()).dtype)
    weights = {name: p.detach().clone() for name, p in model.named_parameters()}
    parts.network.load_state_dict(
        {
            name.removeprefix("network."): value
            for name, value in weights.items()
            if name.startswith("network.")
        },
        strict=True,
    )
    with torch.no_grad():
        parts.representation.embedding.weight.copy_(
            weights["representation.embedding.weight"]
        )
    return bound.method.bind(parts).train(bound.training)
