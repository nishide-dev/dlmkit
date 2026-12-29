"""The configuration of Nemotron-Labs-Sigma under the publisher's
``model_type`` and field names, and that of the network's computation, which
is built from it (private)."""

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import fields
from typing import Any

from transformers import PreTrainedConfig
from transformers.models.ministral3.configuration_ministral3 import Ministral3Config

from dlmkit._validation import positive_int
from dlmkit.models._config import (
    check_published,
    refuse_causal,
    refuse_tied_embeddings,
)
from dlmkit.models.llada.configuration_llada import (
    _ATTACHED_WHILE_LOADING,
    _LOADING_ARGUMENTS,
)

ORIGINAL_MAX_POSITIONS = 16384
"""The context of the published backbone's YaRN
(``original_max_position_embeddings``)."""


def published_rope(max_position_embeddings: int) -> dict[str, Any]:
    """The rotary embedding of the published networks for a context of
    ``max_position_embeddings`` positions: YaRN over 16384 original positions,
    with the scaling factor ``max_position_embeddings / 16384`` (0.25 for the
    Base models' 4096 positions, 0.5 for the Instruct models' 8192), the
    factor the published network computes from the two lengths in place of
    the nominal ``factor`` of its configuration (16)."""
    return {
        "rope_type": "yarn",
        "rope_theta": 1_000_000.0,
        "factor": max_position_embeddings / ORIGINAL_MAX_POSITIONS,
        "original_max_position_embeddings": ORIGINAL_MAX_POSITIONS,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
        "llama_4_scaling_beta": 0.1,
    }


def _check_rope(rope: object, max_position_embeddings: int) -> None:
    """Refuse a rotary embedding that the published network does not compute:
    a context longer than the original one
    (``original_max_position_embeddings``), above which the two query
    scalings can differ; another kind than YaRN, a scaling factor other than
    the ratio of the two context lengths, an explicit ``attention_factor``,
    ``truncate`` false, or ``mscale`` and ``mscale_all_dim`` that differ (the
    published network scales the cosines and sines by their ratio at the
    nominal factor 16, and transformers' YaRN at the ratio factor; they
    agree, at 1, only when the two are equal)."""
    if not isinstance(rope, Mapping):
        raise ValueError("NemotronLabsSigmaConfig needs rope_parameters as a mapping")
    kind = rope.get("rope_type", rope.get("type"))
    if kind != "yarn":
        raise ValueError(
            f"NemotronLabsSigmaConfig implements the published YaRN rotary embedding "
            f"only; got rope_type {kind!r}"
        )
    original = rope.get("original_max_position_embeddings")
    if not isinstance(original, int) or original <= 0:
        raise ValueError(
            "NemotronLabsSigmaConfig needs a positive integer "
            f"original_max_position_embeddings in rope_parameters, got {original!r}"
        )
    if max_position_embeddings > original:
        raise ValueError(
            f"NemotronLabsSigmaConfig takes max_position_embeddings up to "
            f"original_max_position_embeddings ({original}), got "
            f"{max_position_embeddings}: beyond it the published network scales "
            "each query by its slot in the cache and Ministral 3 by its position "
            "id, which can differ"
        )
    factor = rope.get("factor")
    expected = max_position_embeddings / original
    if (
        isinstance(factor, bool)
        or not isinstance(factor, (int, float))
        or (float(factor) != expected)
    ):
        raise ValueError(
            "the published network scales its YaRN frequencies by "
            "max_position_embeddings / original_max_position_embeddings "
            f"({max_position_embeddings} / {original} = {expected}); "
            f"rope_parameters has factor {factor!r}"
        )
    if rope.get("attention_factor") is not None:
        raise ValueError(
            "NemotronLabsSigmaConfig does not take an attention_factor: the published "
            "network derives it from mscale and mscale_all_dim"
        )
    if rope.get("truncate", True) is not True:
        raise ValueError(
            "NemotronLabsSigmaConfig takes truncate true only (the published one)"
        )
    if rope.get("mscale") != rope.get("mscale_all_dim"):
        raise ValueError(
            "NemotronLabsSigmaConfig takes mscale equal to mscale_all_dim only, the "
            "published values, under which the published network and "
            "transformers' YaRN both scale the cosines and sines by 1; got "
            f"{rope.get('mscale')!r} and {rope.get('mscale_all_dim')!r}"
        )
    if rope.get("llama_4_scaling_beta") is None:
        raise ValueError(
            "NemotronLabsSigmaConfig needs llama_4_scaling_beta in rope_parameters "
            "(the published network's query scaling)"
        )


NATIVE_FAMILIES = ("phased_dmd",)
"""The distilled checkpoints' families whose generation the checkpoint fixes."""


def _check_generation(
    native_family: object, native_nfe: object, sampling_gamma_bounds: object
) -> tuple[str | None, int | None, list[float] | None]:
    """The checkpoint's generation settings, validated: a family of
    :data:`NATIVE_FAMILIES` with its positive number of steps, or neither;
    and the grid's ends as a pair of finite reals, the clean one first and
    below the noisy one, or None."""
    family = (
        native_family
        if isinstance(native_family, str) and native_family in NATIVE_FAMILIES
        else None
    )
    if native_family is not None and family is None:
        raise ValueError(
            "NemotronLabsSigmaConfig takes native_family None or "
            f"{' or '.join(map(repr, NATIVE_FAMILIES))}, got {native_family!r}"
        )
    if family is None:
        if native_nfe is not None:
            raise ValueError(
                "NemotronLabsSigmaConfig takes native_nfe only with native_family, got "
                f"native_nfe {native_nfe!r} without it"
            )
        steps = None
    else:
        if native_nfe is None:
            raise ValueError(
                f"NemotronLabsSigmaConfig needs native_nfe with native_family "
                f"{native_family!r}: the number of steps its generation is "
                "trained for"
            )
        steps = positive_int("native_nfe", native_nfe)
    if sampling_gamma_bounds is None:
        return family, steps, None
    if isinstance(sampling_gamma_bounds, (str, bytes)) or not isinstance(
        sampling_gamma_bounds, Sequence
    ):
        raise TypeError(
            "NemotronLabsSigmaConfig takes sampling_gamma_bounds as a pair (clean end, "
            f"noisy end) or None, got {sampling_gamma_bounds!r}"
        )
    ends = list(sampling_gamma_bounds)
    if (
        len(ends) != 2
        or any(
            isinstance(end, bool) or not isinstance(end, (int, float)) for end in ends
        )
        or not all(math.isfinite(end) for end in ends)
        or not ends[0] < ends[1]
    ):
        raise ValueError(
            "NemotronLabsSigmaConfig takes sampling_gamma_bounds as two finite reals "
            f"with the clean end below the noisy one, got {sampling_gamma_bounds!r}"
        )
    return family, steps, [float(end) for end in ends]


class NemotronSigmaNetworkConfig(Ministral3Config):
    """The configuration of the computation of the Nemotron-Labs-Sigma
    networks: a ``Ministral3Config`` for the backbone, run bidirectionally,
    with the width ``embed_dim`` of the continuous state and the generation
    settings that a checkpoint keeps (``native_family``, ``native_nfe``,
    ``sampling_gamma_bounds``). The defaults are the published 8B Base
    network's.

    Not registered with ``AutoConfig``:
    :class:`~dlmkit.models.NemotronLabsSigmaConfig` builds it from the
    publisher's fields, and the messages name that class.

    Raises:
        TypeError: If ``embed_dim`` or ``native_nfe`` is not an integer, or
            ``sampling_gamma_bounds`` is not a pair.
        ValueError: If ``embed_dim`` is not positive, the generation settings
            are refused (:func:`_check_generation`), ``is_causal`` or
            ``tie_word_embeddings`` is true, or the rotary embedding is not
            the published network's (:func:`_check_rope`).
    """

    model_type = "dlmkit_nemotron_sigma"

    vocab_size: int = 131072
    hidden_size: int = 4096
    intermediate_size: int = 14336
    num_hidden_layers: int = 34
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    max_position_embeddings: int = 4096
    rms_norm_eps: float = 1e-5
    use_cache: bool = False
    pad_token_id: int | None = None
    bos_token_id: int | None = 1
    eos_token_id: int | list[int] | None = 2
    embed_dim: int = 16
    is_causal: bool = False
    native_family: str | None = None
    native_nfe: int | None = None
    sampling_gamma_bounds: list[float] | None = None

    def __post_init__(self, **kwargs: Any) -> None:
        refuse_causal("NemotronLabsSigmaConfig", self.is_causal)
        refuse_tied_embeddings(
            "NemotronLabsSigmaConfig", {"tie_word_embeddings": self.tie_word_embeddings}
        )
        self.embed_dim = positive_int("embed_dim", self.embed_dim)
        self.native_family, self.native_nfe, self.sampling_gamma_bounds = (
            _check_generation(
                self.native_family, self.native_nfe, self.sampling_gamma_bounds
            )
        )
        if self.rope_parameters is None:
            self.rope_parameters = published_rope(self.max_position_embeddings)
        _check_rope(self.rope_parameters, self.max_position_embeddings)
        super().__post_init__(**kwargs)


_PUBLISHED_ROPE: dict[str, object] = {
    "beta_fast": 32.0,
    "beta_slow": 1.0,
    "factor": 16.0,
    "llama_4_scaling_beta": 0.1,
    "mscale": 1.0,
    "mscale_all_dim": 1.0,
    "original_max_position_embeddings": ORIGINAL_MAX_POSITIONS,
    "rope_theta": 1000000.0,
    "rope_type": "yarn",
    "type": "yarn",
}

_READ = frozenset(
    {
        "vocab_size",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "max_position_embeddings",
        "rms_norm_eps",
        "embed_dim",
        "pad_token_id",
        "bos_token_id",
        "eos_token_id",
        # The distilled checkpoints' generation settings, which the network's
        # configuration keeps for the generation (checked below).
        "native_family",
        "native_nfe",
        "sampling_gamma_bounds",
    }
)
_REFUSED: dict[str, object] = {
    # The network the port implements: its activation, the self-conditioning
    # projection, the time conditioning and the output prior.
    "hidden_act": "silu",
    "replaid_selfcond": True,
    "replaid_disable_output_prior": False,
    "replaid_disable_time_conditioning": False,
    "tie_word_embeddings": False,
    # The rotary embedding: YaRN with the published parameters (its factor
    # replaced by the ratio of the two context lengths, as the publisher's
    # network computes it).
    "rope_parameters": _PUBLISHED_ROPE,
    "rope_scaling": _PUBLISHED_ROPE,
    "rope_theta": 1000000.0,
    # The learned schedule's degree (the shape of the ignored increments).
    "schedule_degree": 32,
    # The publisher's block length (the default of the distilled
    # checkpoints' generation).
    "block_size": 32,
}
# Fields of the distilled checkpoints, accepted at their published values.
# The first three set the publisher's generation and are kept in the
# network's configuration; the last two are not read.
_DISTILLED: dict[str, tuple[object, ...]] = {
    "native_family": ("phased_dmd",),
    "native_nfe": (2, 4, 8, 16),
    "include_ar_head": (True, False),
    "phased_dmd_training_config": (None,),
    "sampling_gamma_bounds": (None, [-3.0, 6.0]),
}
_IGNORED = frozenset(
    {
        # Not part of the network.
        "_name_or_path",
        "architectures",
        "auto_map",
        "model_type",
        "transformers_version",
        # The distributed precision; the dtype is chosen at loading.
        "dtype",
        "torch_dtype",
        # The publisher's clean positions read the backbone's token
        # embedding whatever its value (a setting of training).
        "replaid_clean_ar_embedding",
        # The initialisation of new weights, which loaded weights replace.
        "initializer_range",
        # Read separately (it must be present).
        "schedule_parameterization",
        # The autoregressive head (ignored) and a record of training.
        "include_ar_head",
        "phased_dmd_training_config",
    }
)

_PUBLISHER_FIELDS = _READ | set(_REFUSED) | _IGNORED

# Every field that transformers handles itself. The publisher's files have
# several of them (torch_dtype, architectures, auto_map).
_HANDLED_BY_TRANSFORMERS = (
    frozenset(PreTrainedConfig().to_dict())
    | _LOADING_ARGUMENTS
    | _ATTACHED_WHILE_LOADING
    | {"architectures", "transformers_version", "auto_map"}
)

TRANSFORMERS_FIELDS = _HANDLED_BY_TRANSFORMERS - _PUBLISHER_FIELDS
"""The fields of transformers' base configuration plus the loading fields, as
LLaDA's configuration lists them, but for the publisher's fields among
them, which are left to their rules. They are handed to ``PreTrainedConfig``
(and not checked further)."""

# Not stored: model_type is the class's, _name_or_path is set at loading, and
# the two older names of the rotary settings, checked to be the same values,
# are in rope_parameters.
_NOT_STORED = frozenset({"model_type", "_name_or_path", "rope_scaling", "rope_theta"})

# The values a field that is absent takes: the conversion's.
_DEFAULTS: dict[str, Any] = {
    **{
        field.name: field.default
        for field in fields(NemotronSigmaNetworkConfig)
        if field.name in _READ
    },
    **{key: value for key, value in _REFUSED.items() if key not in _NOT_STORED},
}
_PARAMETERIZATION = "projected_bernstein"

# None in the configuration of a checkpoint that is not distilled, whose
# published file lacks them; the conversion takes them absent, not null.
_ABSENT_WHEN_NONE = ("native_family", "native_nfe")


def network_fields(config: Mapping[str, Any]) -> dict[str, Any]:
    """The arguments of the configuration of the computation
    (:class:`NemotronSigmaNetworkConfig`, which checks the sizes and the
    generation settings) of a published Nemotron-Labs-Sigma ``config.json``
    (read as a dict).

    Every field is accounted for:

    - read (an absent field takes the publisher's default, the 8B Base
      value): ``vocab_size``, ``hidden_size``, ``intermediate_size``,
      ``num_hidden_layers``, ``num_attention_heads``,
      ``num_key_value_heads``, ``head_dim``, ``max_position_embeddings``
      (at most 16384, under which the query scaling of the published
      network and of transformers' Ministral 3 are both 1), ``rms_norm_eps``,
      ``embed_dim``, ``pad_token_id``, ``bos_token_id``, ``eos_token_id``;
      the rotary embedding is :func:`published_rope` of
      ``max_position_embeddings`` (YaRN with the factor
      ``max_position_embeddings / 16384``, as the publisher's network
      computes it in place of the nominal factor 16);
    - checked, and refused unless at the published value: ``hidden_act``
      ("silu"), ``replaid_selfcond`` (True), ``replaid_disable_output_prior``
      and ``replaid_disable_time_conditioning`` (False),
      ``tie_word_embeddings`` (False), ``rope_parameters`` and
      ``rope_scaling`` (the published YaRN parameters), ``rope_theta``
      (1,000,000), ``schedule_degree`` (32), ``block_size`` (32), and
      ``schedule_parameterization``, which must be present and
      "projected_bernstein" (the publisher's default when it is absent,
      "legacy", stores the ends of the noise level otherwise);
    - accepted at the values of the published distilled checkpoints and kept
      in the configuration, where the generation reads them (they do not
      change the network): ``native_family`` ("phased_dmd"), ``native_nfe``
      (2, 4, 8 or 16), ``sampling_gamma_bounds`` (null or ``[-3, 6]``);
    - accepted at those values and not read: ``include_ar_head`` (the
      autoregressive head is ignored), ``phased_dmd_training_config``
      (null);
    - ignored: ``_name_or_path``, ``architectures``, ``auto_map``,
      ``model_type``, ``transformers_version`` (not part of the network),
      ``dtype``, ``torch_dtype`` (the dtype is chosen at loading),
      ``replaid_clean_ar_embedding`` (a setting of training; the publisher's
      network reads the clean positions with the backbone's token embedding
      whatever its value) and ``initializer_range`` (the initialisation of
      new weights).

    Any other field is refused, since it may change the network.

    Raises:
        ValueError: If a checked field has another value, a field is
            unknown, ``schedule_parameterization`` is absent, or
            ``max_position_embeddings`` exceeds 16384.
    """
    check_published(config, _READ, _REFUSED, _IGNORED)
    parameterization = config.get("schedule_parameterization")
    if parameterization != "projected_bernstein":
        raise ValueError(
            "the published configuration has schedule_parameterization = "
            f"{parameterization!r}; the port implements only "
            "'projected_bernstein' (the ends of the noise level stored as one "
            "pair, gamma_bounds.endpoint_values)"
        )
    for key, accepted in _DISTILLED.items():
        if key in config and config[key] not in accepted:
            raise ValueError(
                f"the published configuration has {key} = {config[key]!r}; the "
                f"port accepts only {' or '.join(map(repr, accepted))}"
            )
    defaults = NemotronSigmaNetworkConfig()
    positions = config.get("max_position_embeddings", 4096)
    if positions > ORIGINAL_MAX_POSITIONS:
        raise ValueError(
            f"the published configuration has max_position_embeddings = "
            f"{positions!r}; the port implements at most {ORIGINAL_MAX_POSITIONS} "
            "(beyond it, the published network scales the queries by the "
            "position in its cache, and transformers' by the position id)"
        )
    return dict(
        vocab_size=config.get("vocab_size", defaults.vocab_size),
        hidden_size=config.get("hidden_size", defaults.hidden_size),
        intermediate_size=config.get("intermediate_size", defaults.intermediate_size),
        num_hidden_layers=config.get("num_hidden_layers", defaults.num_hidden_layers),
        num_attention_heads=config.get(
            "num_attention_heads", defaults.num_attention_heads
        ),
        num_key_value_heads=config.get(
            "num_key_value_heads", defaults.num_key_value_heads
        ),
        head_dim=config.get("head_dim", defaults.head_dim),
        max_position_embeddings=positions,
        rms_norm_eps=config.get("rms_norm_eps", defaults.rms_norm_eps),
        embed_dim=config.get("embed_dim", defaults.embed_dim),
        rope_parameters=published_rope(positions),
        pad_token_id=config.get("pad_token_id"),
        bos_token_id=config.get("bos_token_id", 1),
        eos_token_id=config.get("eos_token_id", 2),
        native_family=config.get("native_family"),
        native_nfe=config.get("native_nfe"),
        sampling_gamma_bounds=config.get("sampling_gamma_bounds"),
    )


def _converted(values: Mapping[str, Any]) -> NemotronSigmaNetworkConfig:
    """The conversion of a published configuration, on ``values`` without
    transformers' own fields."""
    return NemotronSigmaNetworkConfig(
        **network_fields(
            {
                key: value
                for key, value in values.items()
                if key not in TRANSFORMERS_FIELDS
                and not (key in _ABSENT_WHEN_NONE and value is None)
            }
        )
    )


class NemotronLabsSigmaConfig(PreTrainedConfig):
    """The configuration of the Nemotron-Labs-Sigma network under the
    publisher's field names (``model_type`` ``"nemotron_labs_sigma"``), as in
    the ``config.json`` of ``nvidia/Nemotron-Labs-Sigma-*``.

    The fields are stored under the publisher's names, so the saved
    ``config.json`` has them. The rotary settings are the publisher's too:
    ``rope_parameters`` holds the nominal ``factor`` 16, in whose place the
    network computes with ``max_position_embeddings /
    original_max_position_embeddings``. The configuration of that computation
    is a separate object (:meth:`network_config`), so a save keeps the file's
    value. ``rope_scaling`` and ``rope_theta``, which the published files give
    beside ``rope_parameters`` with the same values, are checked and saved
    once, in ``rope_parameters``.

    A field that is absent takes the published 8B Base model's value, as in
    the conversion of a published configuration
    (:func:`network_fields`). ``schedule_parameterization``
    must be present in a serialised form (a ``config.json`` or a
    ``to_dict()``, which have a ``model_type``), as for that conversion; built
    in code, it takes the published value.

    The arguments are accounted for as that conversion accounts for the
    fields of a published ``config.json``:

    - the publisher's fields are read, checked (and refused unless at the
      published values), or ignored as irrelevant to the network, by that
      conversion itself, with its errors; the checked and ignored ones are
      kept as given, but for those transformers handles itself
      (``torch_dtype`` is read as ``dtype`` and saved under that name);
    - ``native_family`` and ``native_nfe`` may be None, the values of a
      checkpoint that is not distilled: the published files lack the fields
      then, and a save of this class writes them as null;
    - the fields of transformers' own configuration
      (:data:`TRANSFORMERS_FIELDS`) go to ``PreTrainedConfig``;
    - any other argument is refused, since it may change the network.

    An ignored field has no effect here: ``initializer_range`` does not choose
    the initialisation of new weights, and ``include_ar_head`` true is kept
    although the model does not hold that head.

    The checks run when a configuration is built and when a network is built
    from it (which calls :meth:`network_config` first), since a configuration
    can be changed in between (an attribute set directly, ``update``, or the
    keyword arguments of ``from_pretrained``, which transformers sets on the
    built configuration). The fields of the computation are not checked again
    when they are changed on a network already built, and the change does not
    reach the network, which is not rebuilt. The generation's fields
    (``native_family``, ``native_nfe``, ``sampling_gamma_bounds``) are read when
    a sampler is chosen or runs, so a change of them takes effect;
    ``default_sampler()`` of the model, and so its ``generate``, checks their
    form first, but not that ``native_nfe`` is a published number of steps.
    Nothing is checked for a changed configuration saved without building a
    network; such a save is refused when it is read if its fields are.

    transformers' logger may say that the nominal factor 16 "does not match
    the ratio implicitly set by other parameters" and is the one used, and
    that the computation's factor is below 1. Both are expected; the network
    uses the ratio.

    Raises:
        TypeError: If ``embed_dim`` or ``native_nfe`` is not an integer.
        ValueError: If a checked field has another value, an argument is
            unknown, ``schedule_parameterization`` is absent from a serialised
            form, or ``max_position_embeddings`` exceeds 16384. transformers'
            checks of the sizes raise errors of their own.
    """

    model_type = "nemotron_labs_sigma"
    ignore_keys_at_rope_validation = {"llama_4_scaling_beta"}  # noqa: RUF012 - transformers reads it as a class attribute

    def __init__(self, **kwargs: Any) -> None:
        values = copy.deepcopy(_DEFAULTS)
        if "model_type" not in kwargs:
            values["schedule_parameterization"] = _PARAMETERIZATION
        # Copied, since transformers completes the rotary settings in place.
        values.update(copy.deepcopy(kwargs))
        _converted(values)
        passed = {
            key: values.pop(key) for key in _HANDLED_BY_TRANSFORMERS & set(values)
        }
        for key, value in values.items():
            if key not in _NOT_STORED:
                setattr(self, key, value)
        super().__init__(**passed)

    def network_config(self) -> NemotronSigmaNetworkConfig:
        """The configuration of the computation, a new object: the sizes, with
        the rotary factor the network computes with.

        It refuses the fields ``to_dict()`` exposes as the configuration's
        arguments would be refused: a checked field at another value, an
        unknown field, or a size out of range.

        Raises:
            TypeError: As the configuration's arguments.
            ValueError: As the configuration's arguments.
        """
        return _converted(self.to_dict())
