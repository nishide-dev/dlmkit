"""The configuration of the FLUNG 8B network."""

from typing import Any, ClassVar

from transformers import PreTrainedConfig

from dlmkit._validation import check_vocab_size, positive_int
from dlmkit.models._config import check_heads, refuse_tied_embeddings


class FLUNGConfig(PreTrainedConfig):
    """The configuration of :class:`~dlmkit.models.FLUNGModel`, the network
    of the published FLUNG 8B weights (Abdessaied et al., 2026,
    ``black-forest-labs/flung-8b``).

    The defaults are the published network's sizes. The network reads a
    continuous state of width ``hidden_size`` (its input is not projected,
    so the state's width is the hidden width, also available as
    ``embedding_dim``) and returns logits over ``vocab_size`` tokens. The
    numerical constants that the published network fixes (the 256 time
    features, the rotary base 10000, the epsilons of the norms) are not
    settings.

    Args:
        vocab_size: Number of tokens of the output logits.
        hidden_size: Width ``H`` of the state and of the hidden states;
            divisible by ``num_heads``, with an even per-head dimension.
        num_layers: Number of blocks.
        num_heads: Number of attention heads.
        intermediate_size: Width of the gated MLP (the published network
            takes 8/3 of the hidden size rounded up to a multiple of 64:
            9600 for 3584).
        **kwargs: The arguments of ``PreTrainedConfig``.
            ``tie_word_embeddings`` is False and cannot be set: the network
            has no input embedding to share with its output layer.

    Raises:
        TypeError: If a size is not an integer.
        ValueError: If a size is out of range, ``hidden_size`` is not
            divisible by ``num_heads``, the per-head dimension is odd, or
            ``tie_word_embeddings`` is true.
    """

    model_type = "dlmkit_flung"
    attribute_map: ClassVar[dict[str, str]] = {
        "num_hidden_layers": "num_layers",
        "num_attention_heads": "num_heads",
        "embedding_dim": "hidden_size",
    }

    def __init__(
        self,
        vocab_size: int = 151936,
        hidden_size: int = 3584,
        num_layers: int = 34,
        num_heads: int = 56,
        intermediate_size: int = 9600,
        **kwargs: Any,
    ) -> None:
        self.vocab_size = check_vocab_size(vocab_size)
        self.hidden_size = positive_int("hidden_size", hidden_size)
        self.num_layers = positive_int("num_layers", num_layers)
        self.num_heads = positive_int("num_heads", num_heads)
        check_heads(self.hidden_size, self.num_heads)
        self.intermediate_size = positive_int("intermediate_size", intermediate_size)
        refuse_tied_embeddings("FLUNGConfig", kwargs)
        super().__init__(**kwargs)
