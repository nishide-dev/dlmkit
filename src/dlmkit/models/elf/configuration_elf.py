"""The configurations of the ELF network and the ELF representation."""

import math
from collections.abc import Mapping
from typing import Any, ClassVar, SupportsFloat

from transformers import PreTrainedConfig
from transformers.models.t5.configuration_t5 import T5Config

from dlmkit._validation import check_vocab_size, positive_int
from dlmkit.models._config import check_heads, refuse_tied_embeddings

T5_SMALL_SOURCE = "google-t5/t5-small"
"""The Hub repository of the T5-small encoder that ELF-B embeds text with."""

T5_SMALL_REVISION = "df1b051c49625cf57a3d0d8d3863ed4d13564fe4"
"""The revision of ``T5_SMALL_SOURCE`` that ELF-B was checked with."""

T5_SMALL_ENCODER: Mapping[str, Any] = {
    "vocab_size": 32128,
    "d_model": 512,
    "d_kv": 64,
    "d_ff": 2048,
    "num_layers": 6,
    "num_heads": 8,
    "relative_attention_num_buckets": 32,
    "dropout_rate": 0.1,
    "layer_norm_epsilon": 1e-6,
    "initializer_factor": 1.0,
    "is_encoder_decoder": True,
    "pad_token_id": 0,
    "eos_token_id": 1,
    "decoder_start_token_id": 0,
}
"""The structural fields of the configuration of ``T5_SMALL_SOURCE`` at
``T5_SMALL_REVISION``; the fields for generation and the list of
architectures are left out (the encoder does not read them)."""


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


def _finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, SupportsFloat):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def latent_scalars(mean: object, std: object) -> tuple[float, float]:
    """``latent_mean`` and ``latent_std`` as floats, checked.

    Raises:
        TypeError: If one is not a real number.
        ValueError: If one is not finite, or ``std`` is not positive.
    """
    scalars = _finite("latent_mean", mean), _finite("latent_std", std)
    if scalars[1] <= 0:
        raise ValueError(f"latent_std must be positive, got {std!r}")
    return scalars


def check_random_encoder_flag(value: object) -> bool:
    """``allow_random_encoder``, checked.

    Raises:
        TypeError: If it is not a bool.
    """
    if not isinstance(value, bool):
        raise TypeError(f"allow_random_encoder must be a bool, got {value!r}")
    return value


def check_encoder_revision(source: object, revision: object) -> None:
    """Check ``encoder_revision`` against ``encoder_source``.

    Raises:
        ValueError: If a revision is given without a source.
    """
    if revision is not None and source is None:
        raise ValueError("encoder_revision was given without encoder_source")


def encoder_config(encoder: T5Config | Mapping[str, Any] | None) -> T5Config:
    """The encoder's configuration: T5-small's for ``None``, the one given, or
    the one built from the contents of its ``config.json``.

    Raises:
        ValueError: If it is not a T5 configuration.
    """
    if encoder is None:
        return T5Config(**T5_SMALL_ENCODER)
    if isinstance(encoder, Mapping):
        fields = dict(encoder)
        model_type = fields.pop("model_type", "t5")
        if model_type != "t5":
            raise ValueError(
                f"the encoder must be a T5 configuration, got {model_type!r}"
            )
        return T5Config(**fields)
    if not isinstance(encoder, T5Config):
        raise ValueError(
            f"the encoder must be a T5 configuration, got {type(encoder).__name__}"
        )
    return encoder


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
