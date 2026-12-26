"""The configurations of the published DDiT networks under the publishers'
field names (private): what they share, MDLM's, BD3-LM's and SEDD's."""

from typing import Any, ClassVar

from transformers import PreTrainedConfig

from dlmkit._validation import positive_int
from dlmkit.models._config import check_widths
from dlmkit.models._published import check_published
from dlmkit.models.llada._plain_configuration import (
    _ATTACHED_WHILE_LOADING,
    _LOADING_ARGUMENTS,
)

# Kept by transformers itself, whatever a publisher's file says of them.
_IDENTITY = frozenset({"architectures", "auto_map", "transformers_version"})

TRANSFORMERS_FIELDS = (
    frozenset(PreTrainedConfig().to_dict())
    | _LOADING_ARGUMENTS
    | _ATTACHED_WHILE_LOADING
    | _IDENTITY
) - {"model_type", "tie_word_embeddings"}
"""The fields of transformers' base configuration plus the loading fields, as
the plain LLaDA configuration lists them. They are handed to
``PreTrainedConfig`` (and not checked further). ``tie_word_embeddings`` is
not among them: it is checked."""

# Not stored: model_type is the class's, _name_or_path is set at loading.
_NOT_STORED = frozenset({"model_type", "_name_or_path"})

# Stored and not read. transformers' Trainer sets use_cache on the
# configuration of any model it is given, so its checkpoints state it; whether
# a call of these networks has a cache is the caller's.
_IGNORED = frozenset({"use_cache"})


class PublishedDDiTConfig(PreTrainedConfig):
    """The fields the published DDiT networks share, under the publishers'
    names, and how a configuration's arguments are accounted for. The class
    of a publisher's ``model_type`` subclasses it (with an ``__init__`` of
    its own: transformers generates one for a class without, which would not
    set the fields).

    The fields that give the network are stored under the publishers' names:
    ``vocab_size``, ``hidden_dim``, ``n_blocks``, ``n_heads``, ``cond_dim``,
    ``dropout`` and ``model_length`` (the context the network was trained
    on, which it does not enforce). transformers' standard names read and
    write them through ``attribute_map`` (``hidden_size``,
    ``num_hidden_layers``, ``num_attention_heads``,
    ``max_position_embeddings``); a standard name and its field given
    together with different values are refused. An absent field takes the
    value of the published OpenWebText models.

    A subclass declares its other fields: in ``_defaults``, those it reads,
    with the value an absent one takes; in ``_checked``, those with only one
    value the network implements. One of them is ``time_conditioning``
    (whether the network reads the time). It also declares
    ``rotary_frequencies``, the float32 expression of the rotary frequencies
    (:data:`~dlmkit.models.ddit.configuration_ddit.ROTARY_FREQUENCIES`). No
    published ``config.json`` states the expression, so it is the class's
    and not a field: it is not saved, and giving it is refused.

    The fields of transformers' own configuration
    (:data:`TRANSFORMERS_FIELDS`) go to ``PreTrainedConfig``. ``use_cache``,
    which transformers' ``Trainer`` sets on any model's configuration, is kept
    and not read. Any other argument is refused, since it may change the
    network.

    The checks run when a configuration is built and when a network is built
    from it (:meth:`check`, which the network calls first), since a
    configuration can be changed in between (an attribute set directly,
    ``update``, or the keyword arguments of ``from_pretrained``, which
    transformers sets on the built configuration). Nothing is checked for a
    configuration changed on a network already built.

    Raises:
        TypeError: If a size is not an integer.
        ValueError: If a checked field has another value, an argument is
            unknown, a size is out of range, ``hidden_dim`` is not
            ``n_heads`` times an even per-head dimension, ``dropout`` is
            outside ``[0, 1]``, or a standard name and its field are both
            given with different values.
    """

    attribute_map: ClassVar[dict[str, str]] = {
        "hidden_size": "hidden_dim",
        "num_hidden_layers": "n_blocks",
        "num_attention_heads": "n_heads",
        "max_position_embeddings": "model_length",
    }
    _defaults: ClassVar[dict[str, Any]] = {
        "vocab_size": 50258,
        "hidden_dim": 768,
        "n_blocks": 12,
        "n_heads": 12,
        "cond_dim": 128,
        "dropout": 0.1,
        "model_length": 1024,
    }
    _checked: ClassVar[dict[str, object]] = {"tie_word_embeddings": False}
    rotary_frequencies: ClassVar[str] = "negative_power"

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
        values = {**self._defaults, **self._checked, **arguments}
        passed: dict[str, Any] = {
            key: values.pop(key) for key in TRANSFORMERS_FIELDS & set(values)
        }
        self._check(values)
        passed["tie_word_embeddings"] = values.pop("tie_word_embeddings")
        for key, value in values.items():
            if key not in _NOT_STORED:
                setattr(self, key, value)
        super().__init__(**passed)

    def _check(self, values: dict[str, Any]) -> None:
        """Refuse the fields ``values`` (transformers' own left out) unless
        the network implements them."""
        check_published(
            values, frozenset(self._defaults), self._checked, _NOT_STORED | _IGNORED
        )
        check_widths(
            vocab_size=values["vocab_size"],
            embedding_dim=None,
            hidden_size=values["hidden_dim"],
            num_layers=values["n_blocks"],
            num_heads=values["n_heads"],
            dropout=values["dropout"],
        )
        positive_int("cond_dim", values["cond_dim"])
        positive_int("model_length", values["model_length"])

    def check(self) -> None:
        """Refuse the fields ``to_dict()`` exposes as the configuration's
        arguments would be refused.

        Raises:
            TypeError: If a size is not an integer.
            ValueError: As the configuration's arguments.
        """
        self._check(
            {
                key: value
                for key, value in self.to_dict().items()
                if key not in TRANSFORMERS_FIELDS
            }
        )


class MDLMConfig(PublishedDDiTConfig):
    """The configuration of MDLM's DDiT (Sahoo et al., 2024) under the
    publisher's field names (``model_type`` ``"mdlm"``), as in the
    ``config.json`` of ``kuleshov-group/mdlm-owt``. The defaults are that
    file's values.

    See :class:`PublishedDDiTConfig` for the fields and the checks. Beside
    them, ``time_conditioning`` must be False, the published value: which
    time a network published with it reads has not been established, so such
    a file is refused rather than run on a guess.

    The rotary frequencies are computed as ``10000^(-2j / d)`` in float32,
    the expression with which the published weights reproduce the recorded
    reference outputs. The file does not state it; the class fixes it.
    """

    model_type = "mdlm"
    _checked: ClassVar[dict[str, object]] = {
        **PublishedDDiTConfig._checked,
        "time_conditioning": False,
    }
    rotary_frequencies: ClassVar[str] = "negative_power"

    # transformers would generate an __init__ that does not set the fields.
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class BD3LMConfig(PublishedDDiTConfig):
    """The configuration of BD3-LM's DDiT (Arriola et al., 2025) under the
    publisher's field names (``model_type`` ``"bd3lm"``), as in the
    ``config.json`` of the ``kuleshov-group/bd3lm-owt-block_size*`` models.
    The defaults are the values of the block-size-4 model.

    See :class:`PublishedDDiTConfig` for the shared fields and checks. The
    others are:

    - ``block_size``: the positions per block the network was trained with.
      The network does not read it (a call's ``attention_mask`` gives the
      structure); a method and a sampler take it as an argument. It must
      divide ``model_length``;
    - ``cross_attn``: whether the training is the two-stream one; checked: True
      exactly when ``block_size`` is less than ``model_length``;
    - ``var_min``: whether the file stores the range of training times in the
      tensors ``sampling_eps_min`` and ``sampling_eps_max``;
    - ``sampling_eps_min`` and ``sampling_eps_max``: the range a new model
      starts with. For a model read from a file that stores its own, these
      fields are not that range (the published files keep 0.001 and 0.999
      here): read :meth:`~dlmkit.models.ddit._plain_modeling.BD3LM.time_range`;
    - ``attn_backend``: the attention kernel of the publisher's code. Kept and
      not read, whatever its value: the network runs SDPA;
    - ``adaln`` (True) and ``causal`` (False) must have the published values;
    - ``time_conditioning``: False in the published BD3-LM files. True is
      accepted only with one block (``block_size`` equal to ``model_length``,
      so ``cross_attn`` False), as in the ``config.json`` of
      ``kuleshov-group/sedd-noeos-owt``, a SEDD network published under this
      ``model_type``.

    The rotary frequencies are computed as ``1 / 10000^(2j / d)`` in float32,
    the publisher's expression; the class fixes it.

    Raises:
        ValueError: Also if ``block_size`` does not divide ``model_length``,
            ``cross_attn`` does not match it, ``time_conditioning`` is not a
            bool or is True with more than one block, or the range is not
            ``0 < sampling_eps_min <= sampling_eps_max <= 1``.
    """

    model_type = "bd3lm"
    _defaults: ClassVar[dict[str, Any]] = {
        **PublishedDDiTConfig._defaults,
        "block_size": 4,
        "cross_attn": True,
        "var_min": True,
        "sampling_eps_min": 1e-3,
        "sampling_eps_max": 0.999,
        "attn_backend": "flex",
        "time_conditioning": False,
    }
    _checked: ClassVar[dict[str, object]] = {
        **PublishedDDiTConfig._checked,
        "adaln": True,
        "causal": False,
    }
    rotary_frequencies: ClassVar[str] = "reciprocal"

    # transformers would generate an __init__ that does not set the fields.
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)

    def _check(self, values: dict[str, Any]) -> None:
        super()._check(values)
        block_size, length = values["block_size"], values["model_length"]
        positive_int("block_size", block_size)
        if length % block_size:
            raise ValueError(
                f"model_length {length} is not a whole number of blocks of "
                f"block_size {block_size}"
            )
        if values["cross_attn"] != (block_size < length):
            raise ValueError(
                f"cross_attn is {values['cross_attn']!r} with block_size "
                f"{block_size} and model_length {length}: it must be True for "
                "blocks smaller than model_length and False for one block"
            )
        conditioned = values["time_conditioning"]
        if not isinstance(conditioned, bool) or (conditioned and block_size < length):
            raise ValueError(
                f"time_conditioning is {conditioned!r} with block_size {block_size} "
                f"and model_length {length}: it must be False, or True with one "
                "block (block_size equal to model_length)"
            )
        low, high = values["sampling_eps_min"], values["sampling_eps_max"]
        if not 0 < low <= high <= 1:
            raise ValueError(
                "the range must satisfy 0 < sampling_eps_min <= sampling_eps_max "
                f"<= 1, got {low} and {high}"
            )


class SEDDConfig(PublishedDDiTConfig):
    """The configuration of SEDD's DDiT (Lou et al., 2024) in the layout of
    ``louaaron/sedd-small``. The defaults are that model's values.

    The publisher's ``config.json`` is a dump of the training settings
    without a ``model_type``, so ``"sedd"`` is DLMKit's name and the fields are
    those the published DDiT configurations share (see
    :class:`PublishedDDiTConfig`);
    ``dlmkit.models.ddit._plain_conversion`` builds one from the publisher's
    file. ``vocab_size`` counts the mask token of the absorbing process.
    ``time_conditioning`` must be True: the network reads the total noise.

    The rotary frequencies are computed as ``1 / 10000^(2j / d)`` in float32,
    the publisher's expression; the class fixes it. The composed preset
    (``sedd_config``) uses ``10000^(-2j / d)`` by default, so its outputs can
    differ from this network's in the last bits.
    """

    model_type = "sedd"
    _checked: ClassVar[dict[str, object]] = {
        **PublishedDDiTConfig._checked,
        "time_conditioning": True,
    }
    rotary_frequencies: ClassVar[str] = "reciprocal"

    # transformers would generate an __init__ that does not set the fields.
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
