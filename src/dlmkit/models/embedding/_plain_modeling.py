"""A plain model that holds an embedding table and a network over continuous
states (private): Gaussian embedding diffusion (Li et al., 2022,
"Diffusion-LM") and other methods whose clean states are the rows of a
learned table."""

from typing import Any

import torch
from torch import nn

from dlmkit.models._network import (
    DiffusionNetwork,
    NetworkOutput,
    SDPAAttention,
    refuse_output_replacement,
    refuse_resizing,
)
from dlmkit.models.ddit.configuration_ddit import DDiTConfig
from dlmkit.models.ddit.modeling_ddit import DDiTModel
from dlmkit.models.embedding._plain_configuration import EmbeddingDiffusionConfig
from dlmkit.models.embedding.modeling_embedding import EmbeddingRepresentation
from dlmkit.models.transformer.configuration_transformer import TransformerConfig
from dlmkit.models.transformer.modeling_transformer import TransformerModel

_NETWORKS: dict[type, type[TransformerModel] | type[DDiTModel]] = {
    TransformerConfig: TransformerModel,
    DDiTConfig: DDiTModel,
}


class EmbeddingDiffusionModel(SDPAAttention, DiffusionNetwork):
    """An embedding table and a network over continuous states, as one
    ``PreTrainedModel`` (:class:`EmbeddingDiffusionConfig`, ``model_type``
    ``"dlmkit_embedding_diffusion"``).

    Its two children are the composed model's: ``network``, DLMKit's
    :class:`~dlmkit.models.TransformerModel` or
    :class:`~dlmkit.models.DDiTModel` reading continuous states, and
    ``representation``, an :class:`~dlmkit.models.EmbeddingRepresentation`.
    So its parameters have the names of the composed model's
    (``network.*`` and ``representation.embedding.weight``): the weights of a
    composed model with the same network and representation load without a
    renaming, and ``save_pretrained`` writes the same names.

    The model is called as its network is: ``forward`` passes every argument
    to it and returns its output. It declares what the network declares
    (``capabilities``, ``reads_time``, ``embedding_dim`` and, for a network
    that returns logits, ``vocab_size``), and declares the table, as
    ``token_representation``: the representation itself, which a method
    bound to the model gives as its ``representation``. The objectives and
    samplers of the method encode, round and decode with it.

    Gradient checkpointing is not supported: neither network has checkpointed
    layers, and enabling it raises ``ValueError``. The model does not
    generate (it has no ``generate``): sampling is a sampler's.
    """

    config_class = EmbeddingDiffusionConfig
    config: EmbeddingDiffusionConfig
    supports_gradient_checkpointing = False
    reads_tokens = False

    network: TransformerModel | DDiTModel
    representation: EmbeddingRepresentation

    def __init__(self, config: EmbeddingDiffusionConfig) -> None:
        # The configuration may have been changed since it was built (by
        # from_pretrained's keyword arguments, among others): refuse a state
        # its arguments would be refused in.
        config.check()
        super().__init__(config)
        assert config.network is not None and config.representation is not None
        dtype = torch.get_default_dtype()
        network = _NETWORKS[type(config.network)]
        self.network = network._from_config(config.network, dtype=dtype)
        # One configuration object for the nested model and this one, so that
        # a change of either is saved (as in the composed model).
        config.network = self.network.config
        self.representation = EmbeddingRepresentation._from_config(
            config.representation, dtype=dtype
        )
        config.representation = self.representation.config
        self.reads_time = self.network.reads_time
        self.embedding_dim = self.network.embedding_dim
        if hasattr(self.network, "vocab_size"):
            self.vocab_size = self.network.vocab_size
        self.post_init()

    @property
    def capabilities(self) -> tuple[str, ...]:
        """The network's capabilities. Declared on this class with
        ``forward``, so a subclass that overrides ``forward`` has none unless
        it redeclares them."""
        return self.network.capabilities

    @property
    def token_representation(self) -> EmbeddingRepresentation:
        """The embedding table (the child ``representation``), which a method
        bound to the model gives as its ``representation``."""
        return self.representation

    def forward(self, *args: Any, **kwargs: Any) -> NetworkOutput:
        """The network's call (:class:`~dlmkit.models.DiffusionNetwork`):
        every argument is passed to ``network`` as given."""
        return self.network(*args, **kwargs)

    def get_input_embeddings(self) -> nn.Module:
        """The network's first layer, the projection of a continuous state
        (as in the composed model)."""
        return self.network.get_input_embeddings()

    def set_input_embeddings(self, value: nn.Module) -> None:
        """Refused (:func:`~dlmkit.models._network.refuse_resizing`)."""
        refuse_resizing(self)

    def get_output_embeddings(self) -> nn.Module | None:
        """The network's projection to the vocabulary, or ``None`` for one
        that returns continuous states."""
        return self.network.get_output_embeddings()

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        """Refused (:func:`~dlmkit.models._network.refuse_output_replacement`)."""
        refuse_output_replacement(self)

    def resize_token_embeddings(self, *args: Any, **kwargs: Any) -> nn.Embedding:
        """Refused (:func:`~dlmkit.models._network.refuse_resizing`)."""
        refuse_resizing(self)
