"""The configuration of the plain ELF model (private)."""

from collections.abc import Mapping
from typing import Any, ClassVar

from transformers import PreTrainedConfig
from transformers.models.t5.configuration_t5 import T5Config

from dlmkit._validation import check_vocab_size, positive_int
from dlmkit.models._config import check_heads
from dlmkit.models._published import check_published
from dlmkit.models.ddit._plain_configuration import TRANSFORMERS_FIELDS
from dlmkit.models.elf.configuration_elf import (
    check_encoder_revision,
    check_random_encoder_flag,
    encoder_config,
    latent_scalars,
)

_SIZES = (
    "hidden_size",
    "num_layers",
    "num_heads",
    "max_position_embeddings",
    "bottleneck_dim",
)

# Not stored: model_type is the class's, _name_or_path is set at loading.
_NOT_STORED = frozenset({"model_type", "_name_or_path"})

# Stored and not read: transformers' Trainer sets it on any configuration.
_IGNORED = frozenset({"use_cache"})


class ELFConfig(PreTrainedConfig):
    """The configuration of the plain ELF model
    (:class:`~dlmkit.models.elf._plain_modeling.ELF`): the network of Embedded
    Language Flows (Hu et al., 2026), its frozen T5 encoder and its
    unembedding, in one. The defaults are ELF-B's.

    The publisher's ``config.yml`` is a dump of the training settings without
    a ``model_type`` and without the network's sizes, so ``"elf"`` is DLMKit's
    name; ``dlmkit.models.elf._plain_conversion`` builds a configuration from
    the publisher's file. It is not the class of the same name in
    ``dlmkit.models``, which describes the network alone.

    The width of the states is the encoder's (``encoder.d_model``). Building
    a configuration and building a model from it make the same checks
    (:meth:`check`), since a configuration can be changed in between (an
    attribute set directly, or the keyword arguments of ``from_pretrained``,
    which transformers sets on the built configuration). ``encoder`` is also
    converted and checked whenever it is set, since transformers reads it
    before it builds the model.

    Args:
        vocab_size: Number of tokens of the unembedding (ELF-B: 32,100, fewer
            than the encoder's 32,128 rows).
        hidden_size: Width of the blocks; ``num_heads`` times an even number.
        num_layers: Number of blocks.
        num_heads: Number of attention heads.
        max_position_embeddings: The longest text, in positions (the
            publisher's ``max_length``, a name transformers refuses to save).
        bottleneck_dim: Inner width of the input projection.
        latent_mean: The scalar subtracted from the encoder's states.
        latent_std: The positive scalar the result is divided by.
        encoder: The T5 configuration of the encoder, or the contents of its
            ``config.json``; T5-small's by default.
        encoder_source: The pretrained encoder to read (a Hub repository or a
            local directory), whose weights are then not saved with the
            model; ``None`` when the encoder is part of the model's weights.
        encoder_revision: The revision of ``encoder_source``.
        allow_random_encoder: Let ``encode`` run while the encoder has random
            weights (for tests).
        **kwargs: The fields of transformers' own configuration, and
            ``use_cache``, which is kept and not read. Any other is refused.

    Raises:
        TypeError: If a size is not an integer, a scalar not a real number or
            ``allow_random_encoder`` not a bool.
        ValueError: If a value is out of range, the encoder's configuration is
            not a T5 one, a revision is given without a source,
            ``tie_word_embeddings`` is true, an argument is unknown, or a
            standard name (``num_hidden_layers``) and its field are both
            given with different values.
    """

    model_type = "elf"
    sub_configs = {"encoder": T5Config}  # noqa: RUF012 - read by transformers as given
    attribute_map: ClassVar[dict[str, str]] = {
        "num_hidden_layers": "num_layers",
        "num_attention_heads": "num_heads",
    }

    _defaults: ClassVar[dict[str, Any]] = {
        "vocab_size": 32100,
        "hidden_size": 768,
        "num_layers": 12,
        "num_heads": 12,
        "max_position_embeddings": 1024,
        "bottleneck_dim": 128,
        "latent_mean": 0.0,
        "latent_std": 0.2,
        "encoder": None,
        "encoder_source": None,
        "encoder_revision": None,
        "allow_random_encoder": False,
    }

    # Defined here: transformers generates one for a class without.
    def __init__(self, **kwargs: Any) -> None:
        arguments = dict(kwargs)
        for standard, field in self.attribute_map.items():
            if standard in arguments:
                value = arguments.pop(standard)
                if field in arguments and arguments[field] != value:
                    raise ValueError(
                        f"{standard} ({value!r}) and {field} "
                        f"({arguments[field]!r}) name the same field with "
                        "different values"
                    )
                arguments[field] = value
        values: dict[str, Any] = {
            **self._defaults,
            "tie_word_embeddings": False,
            **arguments,
        }
        passed: dict[str, Any] = {
            key: values.pop(key) for key in TRANSFORMERS_FIELDS & set(values)
        }
        values = self._checked(values)
        passed["tie_word_embeddings"] = values.pop("tie_word_embeddings")
        for key, value in values.items():
            if key not in _NOT_STORED:
                setattr(self, key, value)
        super().__init__(**passed)

    def __setattr__(self, key: str, value: Any) -> None:
        """Set an attribute; ``encoder`` becomes a ``T5Config``, as the
        argument does (``None`` is T5-small's), or is refused."""
        super().__setattr__(key, encoder_config(value) if key == "encoder" else value)

    def _checked(self, values: Mapping[str, Any]) -> dict[str, Any]:
        """The fields ``values`` (transformers' own left out) as the
        configuration stores them: integers as ``int``, the scalars as
        ``float``, the encoder as a ``T5Config``. Refused unless the model
        implements them."""
        check_published(
            values,
            frozenset(self._defaults),
            {"tie_word_embeddings": False},
            _NOT_STORED | _IGNORED,
        )
        sizes = {name: positive_int(name, values[name]) for name in _SIZES}
        check_heads(sizes["hidden_size"], sizes["num_heads"])
        mean, std = latent_scalars(values["latent_mean"], values["latent_std"])
        check_random_encoder_flag(values["allow_random_encoder"])
        encoder = encoder_config(values["encoder"])
        check_encoder_revision(values["encoder_source"], values["encoder_revision"])
        return {
            **values,
            **sizes,
            "vocab_size": check_vocab_size(values["vocab_size"]),
            "latent_mean": mean,
            "latent_std": std,
            "encoder": encoder,
        }

    def check(self) -> None:
        """Refuse the fields ``to_dict()`` exposes as the configuration's
        arguments would be refused, and store the others in the form in which
        the arguments are stored (a ``Decimal`` as a ``float``, say).

        Raises:
            TypeError: As the configuration's arguments.
            ValueError: As the configuration's arguments.
        """
        values = {
            key: value
            for key, value in self.to_dict().items()
            if key not in TRANSFORMERS_FIELDS
        }
        # The object itself: to_dict() has its contents.
        values["encoder"] = self.encoder
        checked = self._checked(values)
        for name in self._defaults:
            setattr(self, name, checked[name])
