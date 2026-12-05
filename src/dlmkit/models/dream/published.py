"""The published Dream format: ``Dream-org/Dream-v0-Base-7B`` and
``Dream-org/Dream-v0-Instruct-7B``, and ``apple/DiffuCoder-7B-Base``,
``-Instruct`` and ``-cpGRPO``, which ship Dream's network code and
configuration unchanged, read into :class:`~dlmkit.models.DreamModel`.

The two families' ``config.json`` differ only in fields that do not concern the
network, so they are one format with two presets: ``"dream"`` (the default)
and ``"diffucoder"`` (Dream's model with the default sampler of DiffuCoder's
generation routine). A DiffuCoder checkpoint outside its known repositories is
read with ``preset="diffucoder"``."""

from collections.abc import Mapping
from typing import Any

from dlmkit.models._published import KnownCheckpoint, PublishedFormat, check_published
from dlmkit.models.dream.configuration_dream import DreamConfig
from dlmkit.models.presets import diffucoder_config, dream_config

DREAM_KEY_MAPPING: dict[str, str] = {}
"""The renaming of the published Dream checkpoint: none."""

_DREAM_READ = frozenset(
    {
        "vocab_size",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "hidden_act",
        "max_position_embeddings",
        "max_window_layers",
        "rms_norm_eps",
        "rope_theta",
        "attention_dropout",
        "initializer_range",
        "mask_token_id",
        "pad_token_id",
        "bos_token_id",
        "eos_token_id",
    }
)
_DREAM_REFUSED: dict[str, object] = {
    "use_sliding_window": False,
    "rope_scaling": None,
    "use_mrope": False,
    "tie_word_embeddings": False,
}
_DREAM_IGNORED = frozenset(
    {
        # Not part of the network.
        "_name_or_path",
        "architectures",
        "auto_map",
        "model_type",
        "transformers_version",
        # The distributed precision; the dtype is chosen at loading.
        "torch_dtype",
        # The port runs without a cache (a training and denoising network).
        "use_cache",
        # Without effect when use_sliding_window is off, which is required.
        "sliding_window",
    }
)


def dream_config_from_published(config: Mapping[str, Any]) -> DreamConfig:
    """The :class:`~dlmkit.models.DreamConfig` of a published Dream
    ``config.json`` (read as a dict).

    Every field is accounted for:

    - read: ``vocab_size``, ``hidden_size``, ``intermediate_size``,
      ``num_hidden_layers``, ``num_attention_heads``,
      ``num_key_value_heads``, ``hidden_act``, ``max_position_embeddings``,
      ``max_window_layers``, ``rms_norm_eps``, ``rope_theta``,
      ``attention_dropout`` (implemented by transformers' Qwen2),
      ``initializer_range``, ``mask_token_id``, ``pad_token_id``,
      ``bos_token_id``, ``eos_token_id``;
    - checked, and refused unless at the published Dream-7B value:
      ``use_sliding_window``, ``use_mrope``, ``tie_word_embeddings`` (False),
      ``rope_scaling`` (None);
    - ignored, as irrelevant to the network: ``_name_or_path``,
      ``architectures``, ``auto_map``, ``model_type``,
      ``transformers_version`` (not part of the network), ``torch_dtype``
      (the dtype is chosen at loading), ``use_cache`` (the port runs without
      a cache), ``sliding_window`` (without effect when
      ``use_sliding_window`` is off).

    Any other field is refused, since it may change the network.

    Raises:
        ValueError: If a checked field has another value, or a field is
            unknown.
    """
    check_published(config, _DREAM_READ, _DREAM_REFUSED, _DREAM_IGNORED)
    return DreamConfig(
        vocab_size=config["vocab_size"],
        hidden_size=config["hidden_size"],
        intermediate_size=config["intermediate_size"],
        num_hidden_layers=config["num_hidden_layers"],
        num_attention_heads=config["num_attention_heads"],
        num_key_value_heads=config["num_key_value_heads"],
        hidden_act=config["hidden_act"],
        max_position_embeddings=config["max_position_embeddings"],
        max_window_layers=config.get("max_window_layers", 28),
        rms_norm_eps=config["rms_norm_eps"],
        rope_parameters={"rope_type": "default", "rope_theta": config["rope_theta"]},
        attention_dropout=config.get("attention_dropout", 0.0),
        initializer_range=config.get("initializer_range", 0.02),
        mask_token_id=config["mask_token_id"],
        pad_token_id=config.get("pad_token_id"),
        bos_token_id=config.get("bos_token_id"),
        eos_token_id=config.get("eos_token_id"),
    )


FORMAT = PublishedFormat(
    name="dream",
    model_types=("Dream",),
    architectures=("DreamModel",),
    network_config=dream_config_from_published,
    key_mapping=DREAM_KEY_MAPPING,
    presets={"dream": dream_config, "diffucoder": diffucoder_config},
    tokenizer_class="Qwen2Tokenizer",
    checkpoints=(
        KnownCheckpoint(
            "dream-v0-base-7b",
            "Dream-org/Dream-v0-Base-7B",
            "6572adb5535263e4d1a337b56942ba48b6dee2a9",
            "dream",
            validated=True,
        ),
        KnownCheckpoint(
            "dream-v0-instruct-7b",
            "Dream-org/Dream-v0-Instruct-7B",
            "05334cb9faaf763692dcf9d8737c642be2b2a6ae",
            "dream",
            validated=True,
        ),
        # Dream's network code and configuration, other weights, and a copy
        # of Dream's routine that ends its time grid at 1e-12 (the preset's
        # sampler).
        KnownCheckpoint(
            "diffucoder-7b-base",
            "apple/DiffuCoder-7B-Base",
            "a2c33054cbe99b9ab7af074f09b1d13943157ff1",
            "diffucoder",
            validated=False,
        ),
        KnownCheckpoint(
            "diffucoder-7b-instruct",
            "apple/DiffuCoder-7B-Instruct",
            "4fdd4580064ca5d11808069ce78f88d068753c96",
            "diffucoder",
            validated=False,
        ),
        KnownCheckpoint(
            "diffucoder-7b-cpgrpo",
            "apple/DiffuCoder-7B-cpGRPO",
            "98bc42bfd871eeec92fd0a8439ab34f75b405204",
            "diffucoder",
            validated=True,
        ),
    ),
)
