"""The embedding representation: learnable token embeddings for Gaussian
embedding diffusion (Li et al., 2022, "Diffusion-LM")."""

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from dlmkit.models._layers import reset_module
from dlmkit.models._network import NetworkOutput
from dlmkit.models._saving import OwnNamesOnSave
from dlmkit.models.embedding.configuration_embedding import (
    EmbeddingRepresentationConfig,
)


class EmbeddingRepresentation(OwnNamesOnSave):
    """Map tokens to learnable embeddings and continuous states back to tokens.

    The one embedding table of a continuous diffusion model: the objective
    encodes the data and rounds predictions with it, and a sampler decodes
    with it. Rounding treats each embedding as the mean of a unit Gaussian:
    ``decode_logits(x)[v] = -||x - e_v||^2 / 2`` (in float32), so
    ``decode`` picks the nearest embedding. The table starts as
    ``nn.Embedding`` does, ``N(0, 1)``.
    """

    config_class = EmbeddingRepresentationConfig
    config: EmbeddingRepresentationConfig

    def __init__(self, config: EmbeddingRepresentationConfig) -> None:
        super().__init__(config)
        self.embedding_dim = config.embedding_dim
        self.vocab_size = config.vocab_size
        self.normalize = config.normalize
        self.embedding = nn.Embedding(config.vocab_size, config.embedding_dim)
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        reset_module(module)

    def get_input_embeddings(self) -> nn.Module:
        return self.embedding

    def resize_token_embeddings(self, *args: Any, **kwargs: Any) -> nn.Embedding:
        """Refused: the table's vocabulary is the one the composed model's
        process, network and rounding share, and changing it alone would
        leave them disagreeing.

        Raises:
            NotImplementedError: Always.
        """
        raise NotImplementedError(
            "EmbeddingRepresentation does not resize its table alone: its "
            "vocabulary is shared with the process and the network of the "
            "composed model; build the model from a configuration with the new "
            "vocabulary size"
        )

    def _normalized(self, rows: Tensor) -> Tensor:
        """``rows`` of the embedding as used: rescaled to norm ``sqrt(D)``
        when ``normalize``."""
        if not self.normalize:
            return rows
        return math.sqrt(rows.shape[-1]) * F.normalize(rows, dim=-1)

    def _table(self, device: torch.device) -> Tensor:
        """The embeddings in use, ``[V, D]``: the embedding module called on
        every token id, so that its hooks and adapters apply.

        The ids are made on ``device``, the device of the computation, not
        read from the weight, which an offloading hook may keep on the meta
        device until the module runs."""
        ids = torch.arange(self.vocab_size, device=device)
        return self._normalized(self.embedding(ids))

    def encode(self, input_ids: Tensor) -> Tensor:
        """Embed tokens, ``[B, L]`` long -> ``[B, L, D]``."""
        return self._normalized(self.embedding(input_ids))

    def decode_logits(self, x: Tensor) -> Tensor:
        """Rounding logits ``-||x - e_v||^2 / 2``, ``[B, L, D]`` -> ``[B, L, V]``,
        in float32."""
        x = x.float()
        table = self._table(x.device).float()
        return (
            x @ table.T
            - 0.5 * (x * x).sum(-1, keepdim=True)
            - 0.5 * (table * table).sum(-1)
        )

    def decode(self, x: Tensor) -> Tensor:
        """Round to the nearest embedding, ``[B, L, D]`` -> ``[B, L]`` long."""
        return self.decode_logits(x).argmax(dim=-1)

    def forward(self, input_ids: Tensor) -> NetworkOutput:
        """``encode`` as a model call: the embeddings as ``logits``."""
        return NetworkOutput(logits=self.encode(input_ids))
