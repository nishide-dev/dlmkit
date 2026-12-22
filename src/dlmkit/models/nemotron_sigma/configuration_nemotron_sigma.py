"""The configuration of the Nemotron-Labs-Sigma network."""

from collections.abc import Mapping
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


class NemotronSigmaConfig(Ministral3Config):
    """The configuration of :class:`~dlmkit.models.NemotronSigmaModel`, the
    network of the published Nemotron-Labs-Sigma weights (NVIDIA, 2026,
    "Large Language Continuous Diffusion Models", arXiv:2610.02665;
    ``nvidia/Nemotron-Labs-Sigma-*``).

    A ``Ministral3Config`` for the backbone (the published backbone is a
    Ministral 3 network run bidirectionally) with the width of the continuous
    token embedding. The defaults are the published 8B Base network
    (``nvidia/Nemotron-Labs-Sigma-8B``): 131,072 tokens, width 4096, MLP
    width 14336, 34 layers, 32 heads, 8 key-value heads of 128, 4096
    positions, an embedding width of 16. ``DiffusionLanguageModel.from_pretrained``
    builds this configuration from a published ``config.json``.

    Fields beyond ``Ministral3Config``:

    - ``embed_dim``: the width ``E`` of the continuous state (the published
      16).

    Fixed by the published network:

    - ``rope_parameters``: YaRN over 16384 original positions, with the
      scaling factor ``max_position_embeddings / 16384``
      (:func:`published_rope`, the default for the configuration's
      ``max_position_embeddings``); another kind, another factor, an
      ``attention_factor``, ``truncate`` false, or ``mscale`` different from
      ``mscale_all_dim`` is refused, and so is a ``max_position_embeddings``
      above ``original_max_position_embeddings`` (beyond the original
      context the published network scales each query by its slot in the
      cache, Ministral 3 by its position id). Each time such a configuration is
      built or loaded, transformers' logger (``transformers.modeling_rope_utils``,
      not Python's ``warnings``) prints "`rope_parameters`'s factor field
      must be a float or int >= 1, got 0.25" (0.5 for the Instruct models),
      as for the Nemotron-Labs-Diffusion Base models. The message is
      expected: the factor is the published network's, and the rotary
      frequencies computed with it are the publisher's.
    - ``is_causal`` is False: the backbone's attention is bidirectional
      unless the call's mask says otherwise. True is refused at
      construction (one set afterwards is not checked).
    - ``tie_word_embeddings`` is False and cannot be set: the published
      network's output layer is its own.

    ``pad_token_id`` defaults to None and ``eos_token_id`` to 2, as in the
    published configurations (``Ministral3Config``'s default padding, 11,
    is the Instruct models' end-of-turn token).

    Raises:
        TypeError: If ``embed_dim`` is not an integer.
        ValueError: If ``embed_dim`` is not positive, ``is_causal`` or
            ``tie_word_embeddings`` is true, or the rotary embedding is not
            the published network's.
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

    def __post_init__(self, **kwargs: Any) -> None:
        refuse_causal("NemotronSigmaConfig", self.is_causal)
        refuse_tied_embeddings(
            "NemotronSigmaConfig", {"tie_word_embeddings": self.tie_word_embeddings}
        )
        self.embed_dim = positive_int("embed_dim", self.embed_dim)
        if self.rope_parameters is None:
            self.rope_parameters = published_rope(self.max_position_embeddings)
        _check_rope(self.rope_parameters, self.max_position_embeddings)
        super().__post_init__(**kwargs)
