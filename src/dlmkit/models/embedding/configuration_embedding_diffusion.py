"""The configuration of a plain model that holds an embedding table and a
network over continuous states (private)."""

import inspect
from collections.abc import Mapping
from typing import Any, ClassVar

from transformers import AutoConfig, PreTrainedConfig

from dlmkit.models._config import refuse_tied_embeddings
from dlmkit.models.ddit.configuration_ddit import DDiTConfig
from dlmkit.models.ddit.configuration_published_ddit import TRANSFORMERS_FIELDS
from dlmkit.models.embedding.configuration_embedding import (
    EmbeddingRepresentationConfig,
)
from dlmkit.models.transformer.configuration_transformer import TransformerConfig

NETWORK_CONFIGS: tuple[type[PreTrainedConfig], ...] = (TransformerConfig, DDiTConfig)
"""The configurations of the networks the model can hold: DLMKit's
Transformer and DDiT, each reading continuous states."""

# Kept and not read. transformers' Trainer sets use_cache on the configuration
# of any model it is given, so its checkpoints state it.
_IGNORED = frozenset({"use_cache"})

# Accepted with their own rules: the class's model_type (not stored) and the
# flag that the configuration refuses when true.
_OWN = frozenset({"model_type", "tie_word_embeddings"})

_HANDLED = TRANSFORMERS_FIELDS | _OWN | _IGNORED


def _nested(
    value: object, name: str, classes: tuple[type[PreTrainedConfig], ...]
) -> PreTrainedConfig | None:
    """A nested configuration from a configuration or its dict (with
    ``model_type``), of one of ``classes``."""
    if value is None or isinstance(value, PreTrainedConfig):
        return value
    if not isinstance(value, Mapping):
        raise TypeError(
            f"{name} must be a configuration or its dict, got {type(value).__name__}"
        )
    fields = dict(value)
    model_type = fields.pop("model_type", None)
    by_type = {each.model_type: each for each in classes}
    if model_type not in by_type:
        raise ValueError(
            f"the {name} configuration has model_type {model_type!r}; it must be "
            f"one of {sorted(by_type)}"
        )
    return _build(name, by_type[model_type], fields)


def _build(
    name: str, config_class: type[PreTrainedConfig], fields: dict[str, Any]
) -> PreTrainedConfig:
    """``config_class(**fields)``, with the child's name before the message
    of a refusal."""
    try:
        return config_class(**fields)
    except (TypeError, ValueError) as error:
        kind = TypeError if isinstance(error, TypeError) else ValueError
        raise kind(
            f"the {name} configuration ({config_class.__name__}): {error}"
        ) from error


def _check_values(config: PreTrainedConfig, name: str) -> None:
    """Refuse the current values of a nested configuration that its own
    constructor refuses, by building another one with them, and store the
    values as that constructor stores them (``output`` ``None`` resolved, a
    number as a float, ...)."""
    parameters = inspect.signature(type(config).__init__).parameters.values()
    names = [
        each.name
        for each in parameters
        if each.name != "self" and each.kind is not inspect.Parameter.VAR_KEYWORD
    ]
    # Checked by the constructors too, but one of their **kwargs.
    names.append("tie_word_embeddings")
    built = _build(name, type(config), {each: getattr(config, each) for each in names})
    for each in names:
        setattr(config, each, getattr(built, each))


def _unknown_fields(config: PreTrainedConfig) -> list[str]:
    """The fields of ``config.to_dict()`` that its class does not define: not
    in a new configuration of the class, nor among transformers' own."""
    known = set(type(config)().to_dict()) | _HANDLED | set(config.attribute_map)
    return sorted(set(config.to_dict()) - known)


class EmbeddingDiffusionConfig(PreTrainedConfig):
    """The configuration of
    :class:`~dlmkit.models.embedding.modeling_embedding_diffusion.EmbeddingDiffusionModel`
    (``model_type`` ``"dlmkit_embedding_diffusion"``): a network over
    continuous states and the embedding table whose rows are the clean
    states.

    It holds two nested configurations, saved in its ``config.json`` under
    their names::

        {
          "model_type": "dlmkit_embedding_diffusion",
          "network": {"model_type": "dlmkit_transformer", "embedding_dim": 8, ...},
          "representation": {"model_type": "dlmkit_embedding_representation", ...}
        }

    Args:
        network: The network's configuration, a
            :class:`~dlmkit.models.TransformerConfig` or a
            :class:`~dlmkit.models.DDiTConfig` that reads continuous states
            (``embedding_dim`` given), or its dict with ``model_type``.
        representation: The table's configuration, an
            :class:`~dlmkit.models.EmbeddingRepresentationConfig`, or its dict
            with ``model_type``.
        **kwargs: The fields of transformers' own configuration.
            ``tie_word_embeddings`` is False and cannot be set; ``use_cache``,
            which transformers' ``Trainer`` sets on the configuration of any
            model, is kept and not read.

    Refused (``ValueError``), as the other configurations under the
    publishers' names refuse what their networks do not implement:

    - any other argument;
    - a network of another class, or one that reads tokens;
    - a field of a nested configuration that its class does not define (the
      nested classes themselves keep any field given to them);
    - a value of a nested configuration that its own constructor refuses,
      with that constructor's error (``TypeError`` or ``ValueError``) and
      message, also when it was set after the nested configuration was built.
      Values that the constructor takes are stored as it stores them;
    - a network whose ``embedding_dim`` is not the table's, or whose logits
      (``output="logits"``) are over another number of tokens than the
      table's;
    - ``tie_word_embeddings`` true.

    Both nested configurations may be absent (``None``), as in the
    configuration transformers builds without arguments; a model refuses such
    a configuration. The checks run when the configuration is built and again
    when a model is built from it (:meth:`check`, which the model calls
    first), since a configuration can be changed in between: an attribute set
    directly, or the keyword arguments of ``from_pretrained``, which
    transformers sets on the built configuration without checking them.
    Nothing is checked for a configuration changed on a model already built.

    Raises:
        TypeError: If a nested configuration is neither a configuration nor a
            dict, or holds a value of a wrong type.
        ValueError: As listed above.
    """

    model_type = "dlmkit_embedding_diffusion"
    sub_configs: ClassVar[dict[str, Any]] = {
        "network": AutoConfig,
        "representation": EmbeddingRepresentationConfig,
    }

    def __init__(
        self,
        network: PreTrainedConfig | Mapping[str, Any] | None = None,
        representation: PreTrainedConfig | Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        unknown = sorted(set(kwargs) - _HANDLED)
        if unknown:
            raise ValueError(
                f"EmbeddingDiffusionConfig does not take {', '.join(unknown)}: "
                "an unknown field may change the model"
            )
        kwargs.pop("model_type", None)
        refuse_tied_embeddings("EmbeddingDiffusionConfig", kwargs)
        self.network = _nested(network, "network", NETWORK_CONFIGS)
        self.representation = _nested(
            representation, "representation", (EmbeddingRepresentationConfig,)
        )
        self._check_parts(require=False)
        for key in _IGNORED & set(kwargs):
            setattr(self, key, kwargs.pop(key))
        super().__init__(**kwargs)

    def check(self) -> None:
        """Refuse a configuration that its arguments would be refused in, and
        one without a network or a table.

        Raises:
            TypeError: If a nested configuration holds a value of a wrong type.
            ValueError: As the configuration's arguments, or if a nested
                configuration is absent.
        """
        if self.tie_word_embeddings:
            raise ValueError(
                "tie_word_embeddings is not supported for EmbeddingDiffusionConfig: "
                "the model has no output layer that can share the input embedding"
            )
        unknown = sorted(set(self.to_dict()) - _HANDLED - {"network", "representation"})
        if unknown:
            raise ValueError(
                f"EmbeddingDiffusionConfig does not take {', '.join(unknown)}: "
                "an unknown field may change the model"
            )
        self._check_parts(require=True)

    def _check_parts(self, *, require: bool) -> None:
        network, representation = self.network, self.representation
        for name, value, classes in (
            ("network", network, NETWORK_CONFIGS),
            ("representation", representation, (EmbeddingRepresentationConfig,)),
        ):
            if value is None:
                if require:
                    raise ValueError(f"EmbeddingDiffusionConfig has no {name}")
                continue
            if type(value) not in classes:
                raise ValueError(
                    f"the {name} must be a "
                    f"{' or a '.join(each.__name__ for each in classes)}, got "
                    f"{type(value).__name__}"
                )
            unknown = _unknown_fields(value)
            if unknown:
                raise ValueError(
                    f"the {name} configuration ({type(value).__name__}) does not "
                    f"define {', '.join(unknown)}"
                )
            _check_values(value, name)
        if network is not None and network.embedding_dim is None:
            raise ValueError(
                "the network must read continuous states: give its "
                "configuration embedding_dim"
            )
        if network is None or representation is None:
            return
        if network.embedding_dim != representation.embedding_dim:
            raise ValueError(
                f"the network has embedding_dim {network.embedding_dim} but the "
                f"representation has embedding_dim {representation.embedding_dim}; "
                "they must be equal"
            )
        if (
            network.output == "logits"
            and network.vocab_size != representation.vocab_size
        ):
            raise ValueError(
                f"the network returns logits over vocab_size {network.vocab_size} "
                f"but the representation has vocab_size {representation.vocab_size}; "
                "they must be equal"
            )
