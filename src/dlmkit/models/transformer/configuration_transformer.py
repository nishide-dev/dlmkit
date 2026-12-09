"""The configuration of the Transformer network."""

from typing import Any, ClassVar

from transformers import PreTrainedConfig

from dlmkit.models._config import check_widths, refuse_tied_embeddings


class TransformerConfig(PreTrainedConfig):
    """The configuration of :class:`~dlmkit.models.TransformerModel`, DLMKit's
    own time-conditioned bidirectional Transformer.

    Args:
        vocab_size: Number of token ids, the mask token included; the network
            reads tokens and returns logits over them. Ignored (stored as
            ``None``) when ``embedding_dim`` is given.
        embedding_dim: Width ``D`` of a continuous state. When given, the
            network reads continuous states ``[B, L, D]`` and returns
            ``[B, L, D]``; otherwise it reads tokens.
        hidden_size: Width ``H``; divisible by ``num_heads``, with an even
            per-head dimension.
        num_layers: Number of blocks.
        num_heads: Number of attention heads.
        dropout: Dropout on the attention weights and on the residual
            branches, in ``[0, 1]``.
        **kwargs: The arguments of ``PreTrainedConfig``. ``tie_word_embeddings``
            is False and cannot be set: the network has no output layer that
            shares the input embedding.

    Raises:
        TypeError: If a width is not an integer.
        ValueError: If a width is below 1, ``hidden_size`` is not divisible by
            ``num_heads``, the per-head dimension is odd, ``dropout`` is
            outside ``[0, 1]``, or ``tie_word_embeddings`` is true.
    """

    model_type = "dlmkit_transformer"
    attribute_map: ClassVar[dict[str, str]] = {
        "num_hidden_layers": "num_layers",
        "num_attention_heads": "num_heads",
    }

    def __init__(
        self,
        vocab_size: int | None = 50258,
        embedding_dim: int | None = None,
        hidden_size: int = 768,
        num_layers: int = 12,
        num_heads: int = 12,
        dropout: float = 0.0,
        **kwargs: Any,
    ) -> None:
        widths = check_widths(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.vocab_size = widths.vocab_size
        self.embedding_dim = widths.embedding_dim
        self.hidden_size = widths.hidden_size
        self.num_layers = widths.num_layers
        self.num_heads = widths.num_heads
        self.dropout = widths.dropout
        refuse_tied_embeddings("TransformerConfig", kwargs)
        super().__init__(**kwargs)
