"""The configurations of the ELF network and the ELF representation."""

from collections.abc import Mapping
from typing import Any, ClassVar

from transformers import PreTrainedConfig
from transformers.models.t5.configuration_t5 import T5Config

from dlmkit._validation import check_vocab_size, positive_int
from dlmkit.models._config import check_heads, refuse_tied_embeddings
from dlmkit.models.elf._frozen_encoder import (
    check_encoder_revision,
    check_random_encoder_flag,
    encoder_config,
    latent_scalars,
)


class ELFConfig(PreTrainedConfig):
    """The configuration of :class:`~dlmkit.models.ELFModel`, the network of
    Embedded Language Flows (Hu et al., 2026). The defaults are ELF-B's.

    Args:
        embedding_dim: Width ``D`` of the state (the encoder's width).
        hidden_size: Width ``H`` of the backbone; divisible by ``num_heads``,
            with an even per-head dimension.
        num_layers: Number of blocks.
        num_heads: Number of attention heads.
        max_position_embeddings: The longest text, in positions, that the
            rotation table covers. (Named as transformers' configurations
            name this bound: transformers 5.26 refuses to save a model
            configuration holding ``max_length``, which it reads as a
            generation parameter.)
        bottleneck_dim: Inner width of the input projection.
        **kwargs: The arguments of ``PreTrainedConfig``. ``tie_word_embeddings``
            is False and cannot be set: the model has no output layer that
            shares the input embedding.

    Raises:
        TypeError: If a width is not an integer.
        ValueError: If a width is below 1, ``hidden_size`` is not divisible by
            ``num_heads``, the per-head dimension is odd, or
            ``tie_word_embeddings`` is true.
    """

    model_type = "dlmkit_elf"
    attribute_map: ClassVar[dict[str, str]] = {
        "num_hidden_layers": "num_layers",
        "num_attention_heads": "num_heads",
    }

    def __init__(
        self,
        embedding_dim: int = 512,
        hidden_size: int = 768,
        num_layers: int = 12,
        num_heads: int = 12,
        max_position_embeddings: int = 1024,
        bottleneck_dim: int = 128,
        **kwargs: Any,
    ) -> None:
        self.embedding_dim = positive_int("embedding_dim", embedding_dim)
        self.hidden_size = positive_int("hidden_size", hidden_size)
        self.num_layers = positive_int("num_layers", num_layers)
        self.num_heads = positive_int("num_heads", num_heads)
        check_heads(self.hidden_size, self.num_heads)
        self.max_position_embeddings = positive_int(
            "max_position_embeddings", max_position_embeddings
        )
        self.bottleneck_dim = positive_int("bottleneck_dim", bottleneck_dim)
        refuse_tied_embeddings("ELFConfig", kwargs)
        super().__init__(**kwargs)


class ELFRepresentationConfig(PreTrainedConfig):
    """The configuration of :class:`~dlmkit.models.ELFRepresentation`: a frozen
    T5 encoder, a scalar normalisation and a learned unembedding.

    The encoder is either part of the model's weights (``encoder_source``
    ``None``: ``save_pretrained`` writes it and ``from_pretrained`` reads it)
    or referenced: ``encoder_source`` names the pretrained T5 (a Hub
    repository or a local directory) and ``encoder_revision`` its revision;
    then the encoder's weights are not saved, and ``from_pretrained`` of the
    composed model reads them from that source.

    Args:
        encoder: The T5 configuration of the encoder (a ``T5Config`` or the
            contents of its ``config.json``); T5-small's by default.
        vocab_size: Number of tokens of the unembedding (ELF-B: the 32,100
            tokens of the T5 tokenizer, fewer than the encoder's 32,128 rows).
        latent_mean: The scalar subtracted from the encoder's states.
        latent_std: The positive scalar the result is divided by.
        encoder_source: The pretrained encoder to read, or ``None``.
        encoder_revision: The revision of ``encoder_source`` (a commit hash
            pins the weights), or ``None`` for the default branch.
        allow_random_encoder: Let ``encode`` run while the encoder has random
            weights (for tests with a tiny random encoder). Otherwise a model
            built from the configuration refuses to encode until the
            encoder's weights are loaded.
        **kwargs: The arguments of ``PreTrainedConfig``. ``tie_word_embeddings``
            is False and cannot be set: the model has no output layer that
            shares the input embedding.

    Raises:
        TypeError: If ``vocab_size`` is not an integer or a scalar is not a
            real number.
        ValueError: If ``vocab_size`` is below 2, a scalar is not finite,
            ``latent_std`` is not positive, the encoder's configuration is not
            a T5 one, a revision is given without a source, or
            ``tie_word_embeddings`` is true.
    """

    model_type = "dlmkit_elf_representation"
    sub_configs = {"encoder": T5Config}  # noqa: RUF012 - read by transformers as given

    def __init__(
        self,
        encoder: T5Config | Mapping[str, Any] | None = None,
        vocab_size: int = 32100,
        latent_mean: float = 0.0,
        latent_std: float = 0.2,
        encoder_source: str | None = None,
        encoder_revision: str | None = None,
        allow_random_encoder: bool = False,
        **kwargs: Any,
    ) -> None:
        self.allow_random_encoder = check_random_encoder_flag(allow_random_encoder)
        encoder = encoder_config(encoder)
        check_encoder_revision(encoder_source, encoder_revision)
        self.encoder = encoder
        self.vocab_size = check_vocab_size(vocab_size)
        self.latent_mean, self.latent_std = latent_scalars(latent_mean, latent_std)
        self.encoder_source = encoder_source
        self.encoder_revision = encoder_revision
        refuse_tied_embeddings("ELFRepresentationConfig", kwargs)
        super().__init__(**kwargs)
