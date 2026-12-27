"""The configuration of the computation of the Nemotron-Labs-Sigma networks
(private): its class, the published rotary embedding and the checks of the
fields."""

import math
from collections.abc import Mapping, Sequence
from typing import Any

from transformers.models.ministral3.configuration_ministral3 import Ministral3Config

from dlmkit._validation import positive_int
from dlmkit.models._config import refuse_causal, refuse_tied_embeddings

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
        raise ValueError("NemotronSigmaConfig needs rope_parameters as a mapping")
    kind = rope.get("rope_type", rope.get("type"))
    if kind != "yarn":
        raise ValueError(
            f"NemotronSigmaConfig implements the published YaRN rotary embedding "
            f"only; got rope_type {kind!r}"
        )
    original = rope.get("original_max_position_embeddings")
    if not isinstance(original, int) or original <= 0:
        raise ValueError(
            "NemotronSigmaConfig needs a positive integer "
            f"original_max_position_embeddings in rope_parameters, got {original!r}"
        )
    if max_position_embeddings > original:
        raise ValueError(
            f"NemotronSigmaConfig takes max_position_embeddings up to "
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
            "NemotronSigmaConfig does not take an attention_factor: the published "
            "network derives it from mscale and mscale_all_dim"
        )
    if rope.get("truncate", True) is not True:
        raise ValueError(
            "NemotronSigmaConfig takes truncate true only (the published one)"
        )
    if rope.get("mscale") != rope.get("mscale_all_dim"):
        raise ValueError(
            "NemotronSigmaConfig takes mscale equal to mscale_all_dim only, the "
            "published values, under which the published network and "
            "transformers' YaRN both scale the cosines and sines by 1; got "
            f"{rope.get('mscale')!r} and {rope.get('mscale_all_dim')!r}"
        )
    if rope.get("llama_4_scaling_beta") is None:
        raise ValueError(
            "NemotronSigmaConfig needs llama_4_scaling_beta in rope_parameters "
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
            "NemotronSigmaConfig takes native_family None or "
            f"{' or '.join(map(repr, NATIVE_FAMILIES))}, got {native_family!r}"
        )
    if family is None:
        if native_nfe is not None:
            raise ValueError(
                "NemotronSigmaConfig takes native_nfe only with native_family, got "
                f"native_nfe {native_nfe!r} without it"
            )
        steps = None
    else:
        if native_nfe is None:
            raise ValueError(
                f"NemotronSigmaConfig needs native_nfe with native_family "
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
            "NemotronSigmaConfig takes sampling_gamma_bounds as a pair (clean end, "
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
            "NemotronSigmaConfig takes sampling_gamma_bounds as two finite reals "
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

    Not registered with ``AutoConfig``: the publisher-named model builds it
    from its own configuration, and
    :class:`~dlmkit.models.NemotronSigmaConfig`, the registered class of this
    ``model_type``, derives from it. The messages name that class.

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
        refuse_causal("NemotronSigmaConfig", self.is_causal)
        refuse_tied_embeddings(
            "NemotronSigmaConfig", {"tie_word_embeddings": self.tie_word_embeddings}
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
