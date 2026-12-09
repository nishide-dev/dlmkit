"""The configuration of the embedding representation."""

from typing import Any

from transformers import PreTrainedConfig

from dlmkit._validation import check_vocab_size, positive_int
from dlmkit.models._config import refuse_tied_embeddings


class EmbeddingRepresentationConfig(PreTrainedConfig):
    """The configuration of :class:`~dlmkit.models.EmbeddingRepresentation`, the
    learnable token embedding of Gaussian embedding diffusion (Li et al.,
    2022, "Diffusion-LM").

    Args:
        vocab_size: Number of token ids ``V``.
        embedding_dim: Width ``D`` of the embeddings and of the continuous
            state.
        normalize: Use ``sqrt(D) * w_v / ||w_v||`` as the embedding of token
            ``v`` (every embedding has norm ``sqrt(D)``), rather than the
            learned row ``w_v`` itself.
        **kwargs: The arguments of ``PreTrainedConfig``. ``tie_word_embeddings``
            is False and cannot be set: the model has no output layer that
            shares the input embedding.

    Raises:
        TypeError: If a size is not an integer or ``normalize`` not a bool.
        ValueError: If ``vocab_size`` is below 2, ``embedding_dim`` below 1,
            or ``tie_word_embeddings`` is true.
    """

    model_type = "dlmkit_embedding_representation"

    def __init__(
        self,
        vocab_size: int = 50258,
        embedding_dim: int = 64,
        normalize: bool = True,
        **kwargs: Any,
    ) -> None:
        self.vocab_size = check_vocab_size(vocab_size)
        self.embedding_dim = positive_int("embedding_dim", embedding_dim)
        if not isinstance(normalize, bool):
            raise TypeError(f"normalize must be a bool, got {normalize!r}")
        self.normalize = normalize
        refuse_tied_embeddings("EmbeddingRepresentationConfig", kwargs)
        super().__init__(**kwargs)
