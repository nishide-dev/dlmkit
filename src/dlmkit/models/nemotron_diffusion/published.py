"""The published Nemotron-Labs-Diffusion format:
``nvidia/Nemotron-Labs-Diffusion-{3B,8B,14B}`` (Instruct) and their ``-Base``
models, read into :class:`~dlmkit.models.NemotronDiffusionModel` (the
diffusion mode's bidirectional network). The autoregressive mode of the same
weights is transformers' ``Ministral3ForCausalLM``
(:func:`dlmkit.models.load_published_causal_lm`), whose
configuration :func:`nemotron_diffusion_causal_lm_config` gives."""

from collections.abc import Mapping
from typing import Any

from transformers import Ministral3Config

from dlmkit.models._published import KnownCheckpoint, PublishedFormat, check_published
from dlmkit.models.nemotron_diffusion.configuration_nemotron_diffusion import (
    NemotronDiffusionConfig,
)
from dlmkit.models.presets import nemotron_diffusion_config

NEMOTRON_DIFFUSION_KEY_MAPPING: dict[str, str] = {
    r"^encoder\.": "model.",
    r"^diffusion_head\.": "lm_head.",
}
"""The names of the published Nemotron-Labs-Diffusion checkpoints (as
regular expressions) and their names in
:class:`~dlmkit.models.NemotronDiffusionModel`, which are also those of
transformers' ``Ministral3ForCausalLM``: the backbone ``encoder`` becomes
``model`` and the output layer ``diffusion_head`` becomes ``lm_head``; the
names inside the backbone are transformers' Ministral3 names already."""

_NEMOTRON_DIFFUSION_READ = frozenset(
    {
        "vocab_size",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "hidden_act",
        "max_position_embeddings",
        "rms_norm_eps",
        "rope_parameters",
        "attention_dropout",
        "initializer_range",
        "mask_token_id",
        "pad_token_id",
        "bos_token_id",
        "eos_token_id",
    }
)
_NEMOTRON_DIFFUSION_REFUSED: dict[str, object] = {
    # The other paradigms change the network call: "block_diff" attends with
    # the two-stream block mask of training, "autoregressive" causally.
    "dlm_paradigm": "bidirectional",
    "attention_bias": False,
    "mlp_bias": False,
    "sliding_window": None,
    "tie_word_embeddings": False,
}
_NEMOTRON_DIFFUSION_IGNORED = frozenset(
    {
        # Not part of the network.
        "_name_or_path",
        "architectures",
        "auto_map",
        "model_type",
        "transformers_version",
        # The distributed precision; the dtype is chosen at loading.
        "torch_dtype",
        # The attention implementation is chosen at loading.
        "attn_implementation",
        # The port runs without a cache (a training and denoising network).
        "use_cache",
        # The publishers' training (loss weights, the block length of the
        # block-diffusion training, per-rank mask ratios); the block length
        # of their decoding is an argument of their routine.
        "ar_loss_weight",
        "dlm_loss_weight",
        "block_size",
        "dp_varying_mask_ratio",
    }
)


def nemotron_diffusion_config_from_published(
    config: Mapping[str, Any],
) -> NemotronDiffusionConfig:
    """The :class:`~dlmkit.models.NemotronDiffusionConfig` of a published
    Nemotron-Labs-Diffusion ``config.json`` (read as a dict).

    Every field is accounted for:

    - read: ``vocab_size``, ``hidden_size``, ``intermediate_size``,
      ``num_hidden_layers``, ``num_attention_heads``,
      ``num_key_value_heads``, ``head_dim``, ``hidden_act``,
      ``max_position_embeddings``, ``rms_norm_eps``, ``rope_parameters``
      (YaRN and the Llama 4 query scaling, implemented by transformers'
      Ministral3), ``attention_dropout``, ``initializer_range``,
      ``mask_token_id``, ``pad_token_id`` (None when absent, as in the
      published files), ``bos_token_id``, ``eos_token_id``;
    - checked, and refused unless at the published value:
      ``dlm_paradigm`` ("bidirectional"; "block_diff" attends with the
      two-stream mask of training and "autoregressive" causally),
      ``attention_bias``, ``mlp_bias``, ``tie_word_embeddings`` (False),
      ``sliding_window`` (None);
    - ignored, as irrelevant to the network: ``_name_or_path``,
      ``architectures``, ``auto_map``, ``model_type``,
      ``transformers_version`` (not part of the network), ``torch_dtype``
      (the dtype is chosen at loading), ``attn_implementation`` (chosen at
      loading), ``use_cache`` (the port runs without a cache),
      ``ar_loss_weight``, ``dlm_loss_weight``, ``block_size``,
      ``dp_varying_mask_ratio`` (the publishers' training, and the block
      length their decoding routine takes as an argument).

    Any other field is refused, since it may change the network.

    Raises:
        ValueError: If a checked field has another value, or a field is
            unknown.
    """
    check_published(
        config,
        _NEMOTRON_DIFFUSION_READ,
        _NEMOTRON_DIFFUSION_REFUSED,
        _NEMOTRON_DIFFUSION_IGNORED,
    )
    return NemotronDiffusionConfig(
        vocab_size=config["vocab_size"],
        hidden_size=config["hidden_size"],
        intermediate_size=config["intermediate_size"],
        num_hidden_layers=config["num_hidden_layers"],
        num_attention_heads=config["num_attention_heads"],
        num_key_value_heads=config["num_key_value_heads"],
        head_dim=config["head_dim"],
        hidden_act=config["hidden_act"],
        max_position_embeddings=config["max_position_embeddings"],
        rms_norm_eps=config["rms_norm_eps"],
        rope_parameters=dict(config["rope_parameters"]),
        attention_dropout=config.get("attention_dropout", 0.0),
        initializer_range=config.get("initializer_range", 0.02),
        mask_token_id=config["mask_token_id"],
        pad_token_id=config.get("pad_token_id"),
        bos_token_id=config.get("bos_token_id"),
        eos_token_id=config.get("eos_token_id"),
    )


# The fields of the port's configuration that transformers' Ministral3Config
# has; everything else (is_causal, mask_token_id) stays with the port.
_MINISTRAL3_FIELDS = (
    "vocab_size",
    "hidden_size",
    "intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "head_dim",
    "hidden_act",
    "max_position_embeddings",
    "initializer_range",
    "rms_norm_eps",
    "pad_token_id",
    "bos_token_id",
    "eos_token_id",
    "tie_word_embeddings",
    "sliding_window",
    "attention_dropout",
)


def nemotron_diffusion_causal_lm_config(
    network: NemotronDiffusionConfig,
) -> Ministral3Config:
    """transformers' ``Ministral3Config`` of the same network with causal
    attention: the publishers' autoregressive mode, run by
    ``Ministral3ForCausalLM`` on the same weights.

    The fields are the port's, but for ``is_causal`` (transformers' default,
    causal) and ``mask_token_id`` (not a field of Ministral3).
    """
    return Ministral3Config(
        **{key: getattr(network, key) for key in _MINISTRAL3_FIELDS},
        rope_parameters=dict(network.rope_parameters or {}),
    )


def _checkpoint(
    size: str, kind: str, revision: str, *, validated: bool = False
) -> KnownCheckpoint:
    # The Instruct repositories carry no suffix on the Hub.
    suffix = "-Base" if kind == "base" else ""
    return KnownCheckpoint(
        f"nemotron-labs-diffusion-{size.lower()}-{kind}",
        f"nvidia/Nemotron-Labs-Diffusion-{size}{suffix}",
        revision,
        "nemotron_diffusion",
        validated,
    )


FORMAT = PublishedFormat(
    name="nemotron_diffusion",
    model_types=("nemotron_labs_diffusion",),
    architectures=("NemotronLabsDiffusionModel",),
    network_config=nemotron_diffusion_config_from_published,
    key_mapping=NEMOTRON_DIFFUSION_KEY_MAPPING,
    presets={"nemotron_diffusion": nemotron_diffusion_config},
    tokenizer_class="PreTrainedTokenizerFast",
    checkpoints=(
        _checkpoint("3B", "base", "4bd78816ba988ca8b71b8f432b00b682572b236c"),
        _checkpoint("3B", "instruct", "0d51902da1f8869f83413ce642fab402fa5641e0"),
        _checkpoint("8B", "base", "59ff0ffee284112fc6ccf37493ced41a11031434"),
        _checkpoint(
            "8B", "instruct", "16c67f0560b912e93e0cabb6e0c4f5c3086d95fc", validated=True
        ),
        _checkpoint("14B", "base", "ca30a6db6274c0b01d4eb21e6f1cb28222ea0c63"),
        _checkpoint("14B", "instruct", "f8c3e2c078e193599b8882d965b1001c456ba738"),
    ),
)
