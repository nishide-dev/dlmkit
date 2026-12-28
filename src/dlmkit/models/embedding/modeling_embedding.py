"""The embedding representation: learnable token embeddings for Gaussian
embedding diffusion (Li et al., 2022, "Diffusion-LM")."""

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import PreTrainedModel

from dlmkit.models._layers import reset_module
from dlmkit.models._network import DiffusionModelOutput, refuse_resizing
from dlmkit.models.embedding.configuration_embedding import (
    EmbeddingRepresentationConfig,
)


class EmbeddingRepresentation(PreTrainedModel):
    """Map tokens to learnable embeddings and continuous states back to tokens.

    The one embedding table of a continuous diffusion model: the objective
    encodes the data and rounds predictions with it, and a sampler decodes
    with it. Rounding treats each embedding as the mean of a unit Gaussian:
    ``decode_logits(x)[v] = -||x - e_v||^2 / 2`` (in float32), so
    ``decode`` picks the nearest embedding. The table starts as
    ``nn.Embedding`` does, ``N(0, 1)``, or, with ``unit_norm_init``, with
    those rows divided by their norms.

    With ``normalize`` (the default), each row is rescaled to the norm
    ``row_norm`` of the configuration (``sqrt(D)`` when it is ``None``)
    every time it is read (``torch.nn.functional.normalize``, which divides by
    ``max(||w_v||, eps)``): the learned rows are free, and every row whose
    learned norm exceeds that ``eps`` has the norm, in the precision of the
    embedding's dtype, after any optimiser step and after loading. A row at
    or below ``eps`` (a zero row, say) does not; the ``N(0, 1)``
    initialisation gives none. Since the ``N(0, 1)`` rows have uniformly
    distributed directions, the embeddings start uniformly on the sphere of
    that radius. With rows of one norm, the
    nearest embedding is also the one with the largest inner product.
    """

    config_class = EmbeddingRepresentationConfig
    config: EmbeddingRepresentationConfig
    # It has no attention. transformers checks an `attn_implementation` given
    # to a model on every nested PreTrainedModel, and without this refuses
    # "sdpa" for a model that holds the table.
    _supports_sdpa = True

    def __init__(self, config: EmbeddingRepresentationConfig) -> None:
        super().__init__(config)
        self.embedding_dim = config.embedding_dim
        self.vocab_size = config.vocab_size
        self.normalize = config.normalize
        self.row_norm = config.row_norm
        self.embedding = nn.Embedding(config.vocab_size, config.embedding_dim)
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        reset_module(module)
        if module is self.embedding and self.config.unit_norm_init:
            with torch.no_grad():
                weight = self.embedding.weight
                weight.copy_(F.normalize(weight, dim=-1))

    def get_input_embeddings(self) -> nn.Module:
        return self.embedding

    def resize_token_embeddings(self, *args: Any, **kwargs: Any) -> nn.Embedding:
        """Refused (:func:`~dlmkit.models._network.refuse_resizing`)."""
        refuse_resizing(self)

    def _row_scale(self) -> float:
        """The norm of the rows in use with ``normalize``: ``row_norm``, or
        ``sqrt(D)`` when it is ``None``."""
        return math.sqrt(self.embedding_dim) if self.row_norm is None else self.row_norm

    def _normalized(self, rows: Tensor) -> Tensor:
        """``rows`` of the embedding as used: rescaled to norm ``row_norm``
        (``sqrt(D)`` when it is ``None``) when ``normalize``."""
        if not self.normalize:
            return rows
        return self._row_scale() * F.normalize(rows, dim=-1)

    def _rows(self, device: torch.device) -> Tensor:
        """The learned rows, ``[V, D]``, before any rescaling: the embedding
        module called on every token id, so that its hooks and adapters
        apply.

        The ids are made on ``device``, the device of the computation, not
        read from the weight, which an offloading hook may keep on the meta
        device until the module runs."""
        return self.embedding(torch.arange(self.vocab_size, device=device))

    def _table(self, device: torch.device) -> Tensor:
        """The embeddings in use, ``[V, D]`` (the rows of :meth:`_rows`
        rescaled as used)."""
        return self._normalized(self._rows(device))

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

    def forward(self, input_ids: Tensor) -> DiffusionModelOutput:
        """``encode`` as a model call: the embeddings as ``logits``."""
        return DiffusionModelOutput(logits=self.encode(input_ids))
