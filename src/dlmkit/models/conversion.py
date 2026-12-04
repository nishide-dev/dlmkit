"""Reading weights saved under other names: the earlier implementation's state
dicts, the published checkpoints of the validated methods, and the published
models that DLMKit ports (LLaDA, Dream, Nemotron-Labs-Diffusion).

All are converted on load into DLMKit's names, so a model saved afterwards
with ``save_pretrained`` holds DLMKit's names and is read back with
``from_pretrained`` alone. Nothing here runs code from a checkpoint:
safetensors files are read with safetensors, pickle-based files with
``torch.load(weights_only=True)``, which rebuilds only tensors and plain
containers, and a published ``config.json`` is read as JSON (its ``auto_map``
is never followed). Only the ports download, and only when no local
directory is given.
"""

import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast, overload

import torch
from safetensors.torch import load_file
from torch import Tensor
from transformers import Ministral3Config, Ministral3ForCausalLM, PreTrainedConfig

from dlmkit.models.diffusion_language_model import (
    DiffusionLanguageModel,
    DiffusionLanguageModelConfig,
)
from dlmkit.models.dream.configuration_dream import DreamConfig
from dlmkit.models.elf.modeling_elf import ELFRepresentation
from dlmkit.models.llada.configuration_llada import LLaDAConfig
from dlmkit.models.nemotron_diffusion.configuration_nemotron_diffusion import (
    NemotronDiffusionConfig,
)

_LEGACY_PREFIXES = {"denoiser.": "network.", "representation.": "representation."}


def convert_legacy_state_dict(state_dict: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """The state dict of an earlier-implementation model (DLMKit v0.5.0) under
    the names of :class:`~dlmkit.models.DiffusionLanguageModel`.

    The networks keep the earlier modules' names, so only the prefixes
    change: ``denoiser.`` becomes ``network.``, and ``representation.`` stays.
    The values are the same tensor objects.

    Raises:
        ValueError: If a name has neither prefix.
    """
    converted: dict[str, Tensor] = {}
    for name, tensor in state_dict.items():
        for old, new in _LEGACY_PREFIXES.items():
            if name.startswith(old):
                converted[new + name.removeprefix(old)] = tensor
                break
        else:
            raise ValueError(f"{name!r} is not a name of the earlier implementation")
    return converted


# --- the published checkpoints -------------------------------------------------

_ROTARY_BASE = 10_000.0
_ROTARY_TOLERANCE = 2.0**-20
"""Relative tolerance of the published rotary frequencies (computed by the
publishers in float32) against ``1 / 10000^(2j / d)``."""


def _check_rotary(name: str, values: Tensor, head_dim: int) -> None:
    exponents = torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim
    expected = 1.0 / _ROTARY_BASE**exponents
    if values.shape != expected.shape:
        raise ValueError(
            f"{name} has shape {tuple(values.shape)}, expected {(head_dim // 2,)}"
        )
    relative = ((values.double() - expected).abs() / expected).max().item()
    if not relative <= _ROTARY_TOLERANCE:
        raise ValueError(
            f"{name} deviates from 1 / 10000^(2j / {head_dim}) by {relative} "
            f"(relative), more than {_ROTARY_TOLERANCE}; the network computes the "
            "rotation from that formula"
        )


def _ddit_key(prefix: str) -> Callable[[str], str | None]:
    """The renaming of a published DDiT checkpoint whose keys start with
    ``prefix`` (``"backbone."`` for MDLM's layout, ``""`` for SEDD's)."""

    def rename(key: str) -> str | None:
        if not key.startswith(prefix):
            raise ValueError(f"{key!r} is not a key of the DDiT checkpoint")
        rest = key.removeprefix(prefix)
        if rest == "rotary_emb.inv_freq":
            return None
        if rest == "vocab_embed.embedding":
            return "network.embedding.weight"
        if rest.startswith("output_layer.linear."):
            return "network.head." + rest.removeprefix("output_layer.linear.")
        return "network.backbone." + rest

    return rename


# The ELF network's tensors whose names differ from the publishers'
# checkpoint, as (name here) -> (name there), in the same layout.
_ELF_RENAMED = {
    "backbone.time_tokens": "t_emb_tokens",
    "backbone.guidance_tokens": "self_cond_cfg_tokens",
    "backbone.mode_tokens": "mode_tokens",
    "backbone.time_embedder.mlp.0.weight": "t_embedder.mlp_0.weight",
    "backbone.time_embedder.mlp.0.bias": "t_embedder.mlp_0.bias",
    "backbone.time_embedder.mlp.2.weight": "t_embedder.mlp_2.weight",
    "backbone.time_embedder.mlp.2.bias": "t_embedder.mlp_2.bias",
    "backbone.guidance_embedder.mlp.0.weight": "self_cond_cfg_embedder.mlp_0.weight",
    "backbone.guidance_embedder.mlp.0.bias": "self_cond_cfg_embedder.mlp_0.bias",
    "backbone.guidance_embedder.mlp.2.weight": "self_cond_cfg_embedder.mlp_2.weight",
    "backbone.guidance_embedder.mlp.2.bias": "self_cond_cfg_embedder.mlp_2.bias",
    "final_layer.norm.weight": "final_layer.norm_final.weight",
    "decode_proj.bias": "proj_bias",
}
# Matrices that the checkpoint stores (in, out) and nn.Linear holds (out, in).
_ELF_TRANSPOSED = {
    "network.decode_proj.weight": "proj_kernel",
    "representation.unembedding.weight": "unembed_kernel",
}
_ELF_BLOCK = re.compile(r"blocks\.(0|[1-9][0-9]*)\.(.+)")
# The publishers' checkpoint holds the training state besides the moving
# average of the weights, which their evaluation uses and which is read.
_ELF_AVERAGE = "ema_params1"


def _elf_key(key: str) -> tuple[str, bool]:
    """The name here of a key of the ELF checkpoint, and whether it is stored
    transposed."""
    for name, stored in _ELF_TRANSPOSED.items():
        if key == stored:
            return name, True
    if key == "unembed_bias":
        return "representation.unembedding.bias", False
    for name, stored in _ELF_RENAMED.items():
        if key == stored:
            return "network." + name, False
    if _ELF_BLOCK.fullmatch(key):
        return "network.backbone." + key, False
    return "network." + key, False


@dataclass(frozen=True)
class _Published:
    filename: str
    config: Callable[[], DiffusionLanguageModelConfig]
    convert: Callable[[dict[str, Any], DiffusionLanguageModelConfig], dict[str, Tensor]]


def _read(path: Path) -> dict[str, Any]:
    if path.suffix == ".safetensors":
        return dict(load_file(path))
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(loaded, Mapping):
        raise ValueError(f"{path} does not hold a mapping of tensors")
    return dict(loaded)


def _convert_ddit(
    prefix: str, scalars: tuple[str, ...] = ()
) -> Callable[[dict[str, Any], DiffusionLanguageModelConfig], dict[str, Tensor]]:
    rename = _ddit_key(prefix)

    def convert(
        source: dict[str, Any], config: DiffusionLanguageModelConfig
    ) -> dict[str, Tensor]:
        network = config.network
        assert network is not None
        head_dim = network.hidden_size // network.num_heads
        converted: dict[str, Tensor] = {}
        for key, tensor in source.items():
            if key in scalars:
                continue
            target = rename(key)
            if target is None:
                _check_rotary(key, tensor, head_dim)
                continue
            converted[target] = tensor
        return converted

    return convert


def _convert_elf(
    source: dict[str, Any], config: DiffusionLanguageModelConfig
) -> dict[str, Tensor]:
    del config
    weights = source.get(_ELF_AVERAGE)
    if not isinstance(weights, Mapping):
        raise ValueError(
            f"the ELF checkpoint has no {_ELF_AVERAGE} (the moving average)"
        )
    converted: dict[str, Tensor] = {}
    for key, tensor in weights.items():
        name, transposed = _elf_key(key)
        converted[name] = tensor.t() if transposed else tensor
    return converted


def _mdlm() -> DiffusionLanguageModelConfig:
    from dlmkit.models.presets import mdlm_config

    return mdlm_config()


def _sedd() -> DiffusionLanguageModelConfig:
    from dlmkit.models.presets import sedd_config

    return sedd_config()


def _elf() -> DiffusionLanguageModelConfig:
    from dlmkit.models.presets import elf_config

    return elf_config()


PUBLISHED: dict[str, _Published] = {
    "mdlm-owt": _Published("model.safetensors", _mdlm, _convert_ddit("backbone.")),
    "sedd-small": _Published("pytorch_model.bin", _sedd, _convert_ddit("")),
    "sedd-noeos-owt": _Published(
        "model.safetensors",
        _sedd,
        _convert_ddit("backbone.", ("sampling_eps_min", "sampling_eps_max")),
    ),
    "elf-b": _Published("checkpoint_95085", _elf, _convert_elf),
}
"""The published checkpoints :func:`load_published` reads, by name."""


# --- the published models that DLMKit ports -------------------------------------

_LLADA_BLOCK = r"^model\.transformer\.blocks\.(\d+)\."
# The parts of a published LLaDA block and their names in the port's block.
_LLADA_BLOCK_PARTS = {
    "q_proj": "self_attn.q_proj",
    "k_proj": "self_attn.k_proj",
    "v_proj": "self_attn.v_proj",
    "attn_out": "self_attn.o_proj",
    "attn_norm": "input_layernorm",
    "ff_norm": "post_attention_layernorm",
    "ff_proj": "mlp.gate_proj",
    "up_proj": "mlp.up_proj",
    "ff_out": "mlp.down_proj",
}
LLADA_KEY_MAPPING: dict[str, str] = {
    r"^model\.transformer\.wte\.": "model.embed_tokens.",
    r"^model\.transformer\.ln_f\.": "model.norm.",
    r"^model\.transformer\.ff_out\.": "lm_head.",
    **{
        _LLADA_BLOCK + part + r"\.": r"model.layers.\1." + target + "."
        for part, target in _LLADA_BLOCK_PARTS.items()
    },
}
"""The names of the published LLaDA checkpoint (as regular expressions) and
their names in :class:`~dlmkit.models.LLaDAModel`, for
``from_pretrained(..., key_mapping=...)``. The published Dream checkpoint has
the names of :class:`~dlmkit.models.DreamModel` and needs none."""

DREAM_KEY_MAPPING: dict[str, str] = {}
"""The renaming of the published Dream checkpoint: none."""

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


def _check_published(
    config: Mapping[str, Any],
    read: frozenset[str],
    refused: Mapping[str, object],
    ignored: frozenset[str],
) -> None:
    """Refuse a published configuration with a field that is neither read,
    nor at the value the port implements, nor known to be irrelevant."""
    for key, expected in refused.items():
        value = config.get(key, expected)
        if value != expected:
            raise ValueError(
                f"the published configuration has {key} = {value!r}; the port "
                f"implements only {expected!r}"
            )
    unknown = sorted(set(config) - read - set(refused) - ignored)
    if unknown:
        raise ValueError(
            f"the published configuration has fields the port does not know: "
            f"{unknown}; they may change the network"
        )


_LLADA_READ = frozenset(
    {
        "d_model",
        "embedding_size",
        "vocab_size",
        "mlp_hidden_size",
        "mlp_ratio",
        "n_layers",
        "n_heads",
        "n_kv_heads",
        "rms_norm_eps",
        "rope_theta",
        "max_sequence_length",
        "mask_token_id",
        "rope_full_precision",
        "init_std",
        "pad_token_id",
        "eos_token_id",
    }
)
_LLADA_REFUSED: dict[str, object] = {
    "activation_type": "silu",
    "alibi": False,
    "attention_layer_norm": False,
    "block_type": "llama",
    "block_group_size": 1,
    "include_bias": False,
    "include_qkv_bias": False,
    "input_emb_norm": False,
    "layer_norm_type": "rms",
    "layer_norm_with_affine": True,
    "bias_for_layer_norm": False,
    "multi_query_attention": None,
    "rope": True,
    "scale_logits": False,
    "weight_tying": False,
    "attention_dropout": 0.0,
    "residual_dropout": 0.0,
    "embedding_dropout": 0.0,
    "clip_qkv": None,
    # Also where the publishers' network builds its rotary table: on the
    # CPU for "meta", which the port reproduces.
    "init_device": "meta",
}
_LLADA_IGNORED = frozenset(
    {
        # Not part of the network.
        "_name_or_path",
        "architectures",
        "auto_map",
        "model_type",
        "transformers_version",
        # Without effect when ALiBi or the attention normalisation is off,
        # which the refused fields require.
        "alibi_bias_max",
        "attention_layer_norm_with_affine",
        # Initialisation of fresh weights, irrelevant to loaded ones
        # (init_std is read as initializer_range).
        "init_cutoff_factor",
        "init_fn",
        # The publishers' training precision; the dtype is chosen at loading.
        "precision",
        # A kernel library of the publishers' network, not its function.
        "flash_attention",
        # The publishers' network has no cache either.
        "use_cache",
    }
)


def llada_config_from_published(config: Mapping[str, Any]) -> LLaDAConfig:
    """The :class:`~dlmkit.models.LLaDAConfig` of a published LLaDA
    ``config.json`` (read as a dict).

    Every field is accounted for:

    - read: ``d_model``, ``embedding_size`` (else ``vocab_size``),
      ``mlp_hidden_size`` (else ``mlp_ratio`` times ``d_model``),
      ``n_layers``, ``n_heads``, ``n_kv_heads``, ``rms_norm_eps``,
      ``rope_theta``, ``max_sequence_length``, ``mask_token_id``,
      ``rope_full_precision``, ``init_std``, ``pad_token_id``,
      ``eos_token_id``;
    - checked, and refused unless at the value of the published LLaDA-8B
      models, which the port implements: ``activation_type`` ("silu"),
      ``alibi``, ``attention_layer_norm``, ``include_bias``,
      ``include_qkv_bias``, ``input_emb_norm``, ``bias_for_layer_norm``,
      ``scale_logits``, ``weight_tying`` (False), ``block_type`` ("llama"),
      ``block_group_size`` (1), ``layer_norm_type`` ("rms"),
      ``layer_norm_with_affine``, ``rope`` (True), ``multi_query_attention``,
      ``clip_qkv`` (None), ``init_device`` ("meta", which also makes the
      publishers' network build its rotary table on the CPU, as the port
      does), and the dropout rates ``attention_dropout``,
      ``residual_dropout``, ``embedding_dropout`` (0.0; the port has no
      dropout);
    - ignored, as irrelevant to the network: ``_name_or_path``,
      ``architectures``, ``auto_map``, ``model_type``,
      ``transformers_version`` (not part of the network), ``alibi_bias_max``
      and ``attention_layer_norm_with_affine`` (without effect when ALiBi and
      the attention normalisation are off), ``init_cutoff_factor``,
      ``init_fn`` (initialisation of fresh weights),
      ``precision`` (the training precision; the dtype is chosen at
      loading), ``flash_attention`` (a kernel library of the publishers'
      network), ``use_cache`` (neither network has a cache).

    Any other field is refused, since it may change the network.

    Raises:
        ValueError: If a checked field has another value, or a field is
            unknown.
    """
    _check_published(config, _LLADA_READ, _LLADA_REFUSED, _LLADA_IGNORED)
    d_model = config["d_model"]
    intermediate = config.get("mlp_hidden_size") or config["mlp_ratio"] * d_model
    return LLaDAConfig(
        vocab_size=config.get("embedding_size") or config["vocab_size"],
        hidden_size=d_model,
        intermediate_size=intermediate,
        num_hidden_layers=config["n_layers"],
        num_attention_heads=config["n_heads"],
        num_key_value_heads=config.get("n_kv_heads"),
        rms_norm_eps=config["rms_norm_eps"],
        rope_theta=config["rope_theta"],
        max_position_embeddings=config["max_sequence_length"],
        mask_token_id=config["mask_token_id"],
        rope_full_precision=config.get("rope_full_precision", True),
        initializer_range=config.get("init_std", 0.02),
        pad_token_id=config.get("pad_token_id"),
        eos_token_id=config.get("eos_token_id"),
    )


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
    _check_published(config, _DREAM_READ, _DREAM_REFUSED, _DREAM_IGNORED)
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
    _check_published(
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


def _nemotron_diffusion_causal_lm_config(
    published: Mapping[str, Any],
) -> PreTrainedConfig:
    return nemotron_diffusion_causal_lm_config(
        nemotron_diffusion_config_from_published(published)
    )


@dataclass(frozen=True)
class PublishedPort:
    """A published model that :func:`load_published` reads into a port.

    Attributes:
        repository: Its Hub repository.
        revision: The revision whose files were read when the port was
            written; :func:`load_published` downloads it when no local
            directory is given.
        network_config: The network configuration of a published
            ``config.json``.
        preset: The composed model's configuration of a network
            configuration.
        key_mapping: The published names (regular expressions) and the
            network's names.
        tokenizer_class: The transformers tokenizer class that reads the
            published tokenizer without the publishers' code.
        causal_lm_config: For a model whose weights also run causally (an
            autoregressive mode), transformers' configuration of that model
            from a published ``config.json``
            (:func:`load_published_causal_lm`); None otherwise.
    """

    repository: str
    revision: str
    network_config: Callable[[Mapping[str, Any]], PreTrainedConfig]
    preset: Callable[..., DiffusionLanguageModelConfig]
    key_mapping: Mapping[str, str]
    tokenizer_class: str
    causal_lm_config: Callable[[Mapping[str, Any]], PreTrainedConfig] | None = None


def _llada_preset(network: PreTrainedConfig) -> DiffusionLanguageModelConfig:
    from dlmkit.models.presets import llada_config

    assert isinstance(network, LLaDAConfig)
    return llada_config(network=network)


def _dream_preset(network: PreTrainedConfig) -> DiffusionLanguageModelConfig:
    from dlmkit.models.presets import dream_config

    assert isinstance(network, DreamConfig)
    return dream_config(network=network)


def _diffucoder_preset(network: PreTrainedConfig) -> DiffusionLanguageModelConfig:
    from dlmkit.models.presets import diffucoder_config

    assert isinstance(network, DreamConfig)
    return diffucoder_config(network=network)


def _nemotron_diffusion_preset(
    network: PreTrainedConfig,
) -> DiffusionLanguageModelConfig:
    from dlmkit.models.presets import nemotron_diffusion_config

    assert isinstance(network, NemotronDiffusionConfig)
    return nemotron_diffusion_config(network=network)


def _llada(repository: str, revision: str) -> PublishedPort:
    return PublishedPort(
        repository,
        revision,
        llada_config_from_published,
        _llada_preset,
        LLADA_KEY_MAPPING,
        "PreTrainedTokenizerFast",
    )


def _dream(
    repository: str,
    revision: str,
    preset: Callable[..., DiffusionLanguageModelConfig] = _dream_preset,
) -> PublishedPort:
    return PublishedPort(
        repository,
        revision,
        dream_config_from_published,
        preset,
        DREAM_KEY_MAPPING,
        "Qwen2Tokenizer",
    )


def _nemotron_diffusion(size: str, revision: str) -> PublishedPort:
    return PublishedPort(
        f"nvidia/Nemotron-Labs-Diffusion-{size}",
        revision,
        nemotron_diffusion_config_from_published,
        _nemotron_diffusion_preset,
        NEMOTRON_DIFFUSION_KEY_MAPPING,
        "PreTrainedTokenizerFast",
        _nemotron_diffusion_causal_lm_config,
    )


PORTS: dict[str, PublishedPort] = {
    "llada-8b-base": _llada(
        "GSAI-ML/LLaDA-8B-Base", "0f2787f2d87eac5eed8a087d5ecd24277e6255b2"
    ),
    "llada-8b-instruct": _llada(
        "GSAI-ML/LLaDA-8B-Instruct", "08b83a6feb34df1a6011b80c3c00c7563e963b07"
    ),
    # LLaDA-8B-Instruct's network code and configuration, other weights.
    "llada-1.5": _llada(
        "GSAI-ML/LLaDA-1.5", "84346fd91ba60252d260022201ad6fc5a3468fb2"
    ),
    "dream-v0-base-7b": _dream(
        "Dream-org/Dream-v0-Base-7B", "6572adb5535263e4d1a337b56942ba48b6dee2a9"
    ),
    "dream-v0-instruct-7b": _dream(
        "Dream-org/Dream-v0-Instruct-7B", "05334cb9faaf763692dcf9d8737c642be2b2a6ae"
    ),
    # Dream's network code and configuration, other weights, and a copy of
    # Dream's routine that ends its time grid at 1e-12 (the preset's sampler).
    "diffucoder-7b-base": _dream(
        "apple/DiffuCoder-7B-Base",
        "a2c33054cbe99b9ab7af074f09b1d13943157ff1",
        _diffucoder_preset,
    ),
    "diffucoder-7b-instruct": _dream(
        "apple/DiffuCoder-7B-Instruct",
        "4fdd4580064ca5d11808069ce78f88d068753c96",
        _diffucoder_preset,
    ),
    "diffucoder-7b-cpgrpo": _dream(
        "apple/DiffuCoder-7B-cpGRPO",
        "98bc42bfd871eeec92fd0a8439ab34f75b405204",
        _diffucoder_preset,
    ),
    # The Instruct repositories carry no suffix on the Hub.
    "nemotron-labs-diffusion-3b-base": _nemotron_diffusion(
        "3B-Base", "4bd78816ba988ca8b71b8f432b00b682572b236c"
    ),
    "nemotron-labs-diffusion-3b-instruct": _nemotron_diffusion(
        "3B", "0d51902da1f8869f83413ce642fab402fa5641e0"
    ),
    "nemotron-labs-diffusion-8b-base": _nemotron_diffusion(
        "8B-Base", "59ff0ffee284112fc6ccf37493ced41a11031434"
    ),
    "nemotron-labs-diffusion-8b-instruct": _nemotron_diffusion(
        "8B", "16c67f0560b912e93e0cabb6e0c4f5c3086d95fc"
    ),
    "nemotron-labs-diffusion-14b-base": _nemotron_diffusion(
        "14B-Base", "ca30a6db6274c0b01d4eb21e6f1cb28222ea0c63"
    ),
    "nemotron-labs-diffusion-14b-instruct": _nemotron_diffusion(
        "14B", "f8c3e2c078e193599b8882d965b1001c456ba738"
    ),
}
"""The published models :func:`load_published` reads into DLMKit's ports, by
name."""

# The network's top-level modules in both ports, under the composed model.
_NETWORK_PREFIX = {r"^model\.": "network.model.", r"^lm_head\.": "network.lm_head."}

# Options of from_pretrained that concern where the files come from; they
# are used for the published config.json too.
_FILE_OPTIONS = (
    "revision",
    "cache_dir",
    "token",
    "local_files_only",
    "proxies",
    "force_download",
    "subfolder",
)


def _published_config(
    name: str, weights: str | os.PathLike[str] | None, options: dict[str, Any]
) -> tuple[str, dict[str, Any]]:
    """Where the files of a port come from, and its published config.json."""
    spec = PORTS[name]
    if weights is None:
        source = spec.repository
        options.setdefault("revision", spec.revision)
    else:
        source = os.fspath(weights)
    file_options = {key: options[key] for key in _FILE_OPTIONS if key in options}
    published, _ = PreTrainedConfig.get_config_dict(source, **file_options)
    options.setdefault("use_safetensors", True)
    return source, published


def _check_loading_info(source: str, name: str, info: Mapping[str, Any]) -> None:
    problems = {
        kind: sorted(info.get(kind) or ())
        for kind in ("missing_keys", "unexpected_keys", "mismatched_keys")
    }
    if any(problems.values()):
        raise ValueError(
            f"{source} does not fit {name}: "
            + ", ".join(f"{kind} {keys}" for kind, keys in problems.items())
        )


def _load_port(
    name: str, weights: str | os.PathLike[str] | None, options: dict[str, Any]
) -> tuple[DiffusionLanguageModel, dict[str, Any]]:
    spec = PORTS[name]
    source, published = _published_config(name, weights, options)
    config = spec.preset(spec.network_config(published))
    # transformers applies the renamings in turn: the network's names first,
    # then the composed model's prefix.
    key_mapping = {**spec.key_mapping, **_NETWORK_PREFIX}
    model, info = DiffusionLanguageModel.from_pretrained(
        source,
        config=config,
        key_mapping=key_mapping,
        output_loading_info=True,
        **options,
    )
    _check_loading_info(source, name, info)
    return model, info


@overload
def load_published_causal_lm(
    name: str,
    weights: str | os.PathLike[str] | None = None,
    *,
    output_loading_info: Literal[False] = False,
    **options: Any,
) -> Ministral3ForCausalLM: ...


@overload
def load_published_causal_lm(
    name: str,
    weights: str | os.PathLike[str] | None = None,
    *,
    output_loading_info: Literal[True],
    **options: Any,
) -> tuple[Ministral3ForCausalLM, dict[str, Any]]: ...


def load_published_causal_lm(
    name: str,
    weights: str | os.PathLike[str] | None = None,
    *,
    output_loading_info: bool = False,
    **options: Any,
) -> Ministral3ForCausalLM | tuple[Ministral3ForCausalLM, dict[str, Any]]:
    """Read the weights of a published model that also runs causally into
    transformers' causal language model: the autoregressive mode of the
    Nemotron-Labs-Diffusion ports, transformers' ``Ministral3ForCausalLM``.

    The same published files as :func:`load_published` (the pinned revision
    of ``PORTS[name].repository``, or ``weights``) are read with the same
    renaming; the configuration is transformers' ``Ministral3Config`` of the
    network (:func:`nemotron_diffusion_causal_lm_config`), with causal
    attention. The model is transformers' own, so its ``generate`` (with its
    cache) works as for any causal language model; DLMKit adds nothing to
    it. ``options`` go to ``from_pretrained`` (``dtype``, ``device_map``,
    ``revision``, ...); the model is returned in eval mode. Every parameter
    receives exactly one tensor, as in :func:`load_published`.

    transformers records the renaming, and its ``save_pretrained`` writes the
    published names by default; pass ``save_original_format=False`` to save
    under ``Ministral3ForCausalLM``'s names.

    Raises:
        KeyError: If ``name`` is not a port with a causal mode.
        ValueError: If the checkpoint does not fit (missing, unexpected or
            misshapen tensors) or its configuration is refused.
    """
    spec = PORTS.get(name)
    if spec is None or spec.causal_lm_config is None:
        causal = [n for n, s in PORTS.items() if s.causal_lm_config is not None]
        raise KeyError(
            f"{name!r} is not a port with a causal mode; known: {', '.join(causal)}"
        )
    source, published = _published_config(name, weights, options)
    # With output_loading_info, transformers returns (model, info); its
    # annotation names the model alone.
    model, info = cast(
        tuple[Ministral3ForCausalLM, dict[str, Any]],
        Ministral3ForCausalLM.from_pretrained(
            source,
            config=spec.causal_lm_config(published),
            key_mapping=dict(spec.key_mapping),
            output_loading_info=True,
            **options,
        ),
    )
    _check_loading_info(source, name, info)
    model.eval()
    return (model, info) if output_loading_info else model


@overload
def load_published(
    name: str,
    weights: str | os.PathLike[str] | None = None,
    *,
    encoder: str | os.PathLike[str] | None = None,
    output_loading_info: Literal[False] = False,
    **options: Any,
) -> DiffusionLanguageModel: ...


@overload
def load_published(
    name: str,
    weights: str | os.PathLike[str] | None = None,
    *,
    encoder: str | os.PathLike[str] | None = None,
    output_loading_info: Literal[True],
    **options: Any,
) -> tuple[DiffusionLanguageModel, dict[str, Any]]: ...


def load_published(
    name: str,
    weights: str | os.PathLike[str] | None = None,
    *,
    encoder: str | os.PathLike[str] | None = None,
    output_loading_info: bool = False,
    **options: Any,
) -> DiffusionLanguageModel | tuple[DiffusionLanguageModel, dict[str, Any]]:
    """Read a published checkpoint into a DLMKit model.

    The names fall into two groups with different contracts:

    - **Checkpoints of the earlier implementation's validated methods**
      (``"mdlm-owt"``, ``"sedd-small"``, ``"sedd-noeos-owt"``, ``"elf-b"``):
      ``weights`` names a local checkpoint file or directory, no
      loading options are taken (``"elf-b"`` takes those of its T5
      encoder), and the model is returned on the CPU in float32.
    - **Ports of published models** (:data:`PORTS`: ``"llada-8b-base"``,
      ``"llada-8b-instruct"``, ``"llada-1.5"``, ``"dream-v0-base-7b"``,
      ``"dream-v0-instruct-7b"``, ``"diffucoder-7b-base"``,
      ``"diffucoder-7b-instruct"``, ``"diffucoder-7b-cpgrpo"``,
      ``"nemotron-labs-diffusion-<size>-<kind>"``
      for the sizes 3b, 8b, 14b and the kinds base, instruct): the files come
      from the Hub (at the
      pinned revision) or from ``weights``, and ``options`` are transformers'
      loading options (``dtype``, ``device_map``, ``quantization_config``,
      ``revision``, ``token``, ...), passed to ``from_pretrained``.

    The model is built from the method's preset (:mod:`dlmkit.models.presets`)
    and the checkpoint's tensors are renamed into it: every parameter of the
    model (a referenced encoder aside) receives exactly one tensor of its
    shape, and every tensor of the checkpoint is used or dropped by the rule
    below. ``save_pretrained`` then writes DLMKit's names, and the saved
    model is read back with ``DiffusionLanguageModel.from_pretrained`` alone.

    **Validated methods** (the earlier implementation's outputs are
    reproduced; ``weights`` is required; the model is returned in eval mode on
    the CPU in float32):

    - ``"mdlm-owt"``: ``model.safetensors`` of ``kuleshov-group/mdlm-owt``
      (``mdlm_config()``).
    - ``"sedd-small"``: ``pytorch_model.bin`` of ``louaaron/sedd-small``
      (``sedd_config()``; read with ``torch.load(weights_only=True)``).
    - ``"sedd-noeos-owt"``: ``model.safetensors`` of
      ``kuleshov-group/sedd-noeos-owt`` (``sedd_config()``; its two scalar
      buffers ``sampling_eps_min`` and ``sampling_eps_max``, which nothing
      reads, are dropped).
    - ``"elf-b"``: ``checkpoint_95085`` of
      ``embedded-language-flows/ELF-B-owt-torch`` (``elf_config()``; the moving
      average ``ema_params1`` is read, the training state ignored; read with
      ``torch.load(weights_only=True)``). The T5-small encoder is referenced
      by ``google-t5/t5-small`` at its pinned revision and read from
      ``encoder`` when given (a local copy), otherwise from that source.

    The rotary frequencies the DDiT checkpoints store are checked against
    their formula and dropped (the network computes them).

    **Ports of published models** (:data:`PORTS`; the publishers' logits are
    reproduced, see ``docs/validation.md``): the published repository's
    ``config.json`` is read as JSON and converted into the port's network
    configuration (options the port does not support are refused), the
    preset (:func:`~dlmkit.models.llada_config`,
    :func:`~dlmkit.models.dream_config`,
    :func:`~dlmkit.models.diffucoder_config`,
    :func:`~dlmkit.models.nemotron_diffusion_config`) is built around it, and the
    safetensors are read by ``DiffusionLanguageModel.from_pretrained`` with the
    port's renaming (``key_mapping``); the publishers' code is never run and
    nothing is read with pickle. ``options`` go to ``from_pretrained``:
    ``dtype`` (``"auto"`` keeps each checkpoint's stored precision, bfloat16
    for every port but DiffuCoder-7B-Base, which is stored in float16;
    ``torch.bfloat16`` converts to bfloat16, the precision the publishers'
    networks run in; transformers' default is float32), ``device_map``, ``quantization_config``,
    ``revision``, ``token``, ``cache_dir``, ``local_files_only``, ... The
    model is returned in eval mode.

    - ``"llada-8b-base"``, ``"llada-8b-instruct"``, ``"llada-1.5"``:
      ``GSAI-ML/LLaDA-8B-Base``, ``GSAI-ML/LLaDA-8B-Instruct`` and
      ``GSAI-ML/LLaDA-1.5`` (:class:`~dlmkit.models.LLaDAModel`).
    - ``"dream-v0-base-7b"``, ``"dream-v0-instruct-7b"``:
      ``Dream-org/Dream-v0-Base-7B`` and ``Dream-org/Dream-v0-Instruct-7B``
      (:class:`~dlmkit.models.DreamModel`).
    - ``"diffucoder-7b-base"``, ``"diffucoder-7b-instruct"``,
      ``"diffucoder-7b-cpgrpo"``: ``apple/DiffuCoder-7B-Base``,
      ``-Instruct`` and ``-cpGRPO`` (:class:`~dlmkit.models.DreamModel`, with
      :func:`~dlmkit.models.diffucoder_config`, whose default sampler is that
      of DiffuCoder's routine). The publishers' outputs are reproduced for
      cpGRPO; Base and Instruct, whose network code and configuration are the
      same, were not downloaded (``docs/validation.md``). Their weights are
      licensed for non-commercial research only.
    - ``"nemotron-labs-diffusion-{3b,8b,14b}-{base,instruct}"``:
      ``nvidia/Nemotron-Labs-Diffusion-{3B,8B,14B}`` (Instruct) and
      ``nvidia/Nemotron-Labs-Diffusion-{3B,8B,14B}-Base``
      (:class:`~dlmkit.models.NemotronDiffusionModel`, the diffusion mode's
      bidirectional network; :func:`load_published_causal_lm` reads the
      autoregressive mode). The publishers' logits are reproduced for the 8B
      Instruct model; the other sizes are unverified (``docs/validation.md``).
      The preset names no default sampler: the publishers' block decoding is
      not reproduced.

    Without ``weights`` the files are downloaded from the repository at the
    revision the port was checked against (``PORTS[name].revision``) unless
    ``revision`` is given. Read the tokenizer with the class in
    ``PORTS[name].tokenizer_class`` (``PreTrainedTokenizerFast`` for LLaDA and
    Nemotron-Labs-Diffusion, ``Qwen2Tokenizer`` for Dream), whose
    ``apply_chat_template`` applies the published chat template;
    ``AutoTokenizer`` would ask to run the publishers' code.

    Args:
        name: One of the names above.
        weights: For the validated methods, the checkpoint file, or the
            directory that holds it under its published file name (a Hub
            snapshot, for instance: ``huggingface_hub.snapshot_download(
            repository, revision=...)``). For the ports, a local directory
            with the published files, a Hub repository, or ``None`` for the
            published repository.
        encoder: For ``"elf-b"``, where to read the T5 encoder from instead
            of its configured source.
        output_loading_info: For the ports, return ``(model, info)`` as
            transformers' ``from_pretrained`` does (``info`` has the keys
            ``missing_keys``, ``unexpected_keys``, ``mismatched_keys`` and
            ``error_msgs``; the first three are empty, since anything else
            is refused). Refused for the other names.
        **options: For ``"elf-b"``, passed to ``T5EncoderModel.from_pretrained``
            (``local_files_only``, ...); for the ports, passed to
            ``DiffusionLanguageModel.from_pretrained``; refused for the others.

    Returns:
        The model, or for a port with ``output_loading_info=True`` the model
        and its loading information.

    Raises:
        KeyError: If ``name`` is not known.
        TypeError: If ``weights`` is missing for a validated method, or
            options (``output_loading_info`` included) are given where none
            are read.
        ValueError: If the checkpoint's names, shapes or rotary frequencies do
            not fit the model (missing or unexpected tensors included), or a
            published configuration sets an option a port does not support.
    """
    if name in PORTS:
        if encoder is not None:
            raise TypeError(f"{name} has no encoder")
        model, info = _load_port(name, weights, options)
        return (model, info) if output_loading_info else model
    if output_loading_info:
        raise TypeError(
            f"{name} takes no option output_loading_info: it is not read with "
            "from_pretrained (only the ports are)"
        )
    if name not in PUBLISHED:
        raise KeyError(
            f"no published checkpoint {name!r}; known: "
            f"{', '.join([*PUBLISHED, *PORTS])}"
        )
    if weights is None:
        raise TypeError(f"{name} needs weights: the checkpoint file or its directory")
    if options and name != "elf-b":
        raise TypeError(f"{name} takes no options; got {', '.join(sorted(options))}")
    spec = PUBLISHED[name]
    path = Path(weights)
    if path.is_dir():
        path = path / spec.filename
    config = spec.config()
    model = DiffusionLanguageModel(config)
    converted = spec.convert(_read(path), config)
    expected = set(model.state_dict()) - set(model._keys_to_ignore_on_save or ())
    missing = sorted(expected - set(converted))
    unexpected = sorted(set(converted) - expected)
    if missing or unexpected:
        raise ValueError(
            f"{path} does not fit {name}: missing {missing}, unexpected {unexpected}"
        )
    shapes = model.state_dict()
    for key, tensor in converted.items():
        if tuple(tensor.shape) != tuple(shapes[key].shape):
            raise ValueError(
                f"{path}: {key} has shape {tuple(tensor.shape)}, the model's is "
                f"{tuple(shapes[key].shape)}"
            )
    model.load_state_dict(converted, strict=False)
    if name == "elf-b":
        representation = model.representation
        assert isinstance(representation, ELFRepresentation)
        if encoder is None:
            representation.load_referenced_weights(**options)
        else:
            representation.load_encoder(os.fspath(encoder), **options)
    model.eval()
    return model
