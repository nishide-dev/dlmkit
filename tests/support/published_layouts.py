"""Tiny checkpoints in the published layouts of LLaDA, Dream and
Nemotron-Labs-Diffusion, with random weights."""

import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file
from torch import Tensor
from transformers import PreTrainedModel

from dlmkit.models.dream.configuration_dream import DreamConfig
from dlmkit.models.dream.modeling_dream import DreamModel
from dlmkit.models.llada.configuration_llada import LLaDAConfig
from dlmkit.models.llada.modeling_llada import LLaDAModelLM
from dlmkit.models.nemotron_diffusion.configuration_nemotron_diffusion import (
    NemotronLabsDiffusionConfig,
)
from dlmkit.models.nemotron_diffusion.modeling_nemotron_diffusion import (
    NemotronLabsDiffusionModel,
)

VOCAB = 64
MASK = 63
"""The mask token of LLaDA and Dream here."""
NEMOTRON_MASK = 60

# The published config.json of LLaDA-8B (Base and Instruct have the same) and
# of Dream-7B (likewise, but for Instruct's _name_or_path).
LLADA_8B_PUBLISHED: dict[str, Any] = {
    "activation_type": "silu",
    "alibi": False,
    "alibi_bias_max": 8.0,
    "architectures": ["LLaDAModelLM"],
    "attention_dropout": 0.0,
    "attention_layer_norm": False,
    "attention_layer_norm_with_affine": True,
    "auto_map": {
        "AutoConfig": "configuration_llada.LLaDAConfig",
        "AutoModelForCausalLM": "modeling_llada.LLaDAModelLM",
        "AutoModel": "modeling_llada.LLaDAModelLM",
    },
    "bias_for_layer_norm": False,
    "block_group_size": 1,
    "block_type": "llama",
    "d_model": 4096,
    "embedding_dropout": 0.0,
    "embedding_size": 126464,
    "eos_token_id": 126081,
    "flash_attention": False,
    "include_bias": False,
    "include_qkv_bias": False,
    "init_cutoff_factor": None,
    "init_device": "meta",
    "init_fn": "mitchell",
    "init_std": 0.02,
    "input_emb_norm": False,
    "layer_norm_type": "rms",
    "layer_norm_with_affine": True,
    "mask_token_id": 126336,
    "max_sequence_length": 4096,
    "mlp_hidden_size": 12288,
    "mlp_ratio": 4,
    "model_type": "llada",
    "multi_query_attention": None,
    "n_heads": 32,
    "n_kv_heads": 32,
    "n_layers": 32,
    "pad_token_id": 126081,
    "precision": "amp_bf16",
    "residual_dropout": 0.0,
    "rms_norm_eps": 1e-05,
    "rope": True,
    "rope_full_precision": True,
    "rope_theta": 500000.0,
    "scale_logits": False,
    "transformers_version": "4.46.3",
    "use_cache": False,
    "vocab_size": 126464,
    "weight_tying": False,
}


DREAM_7B_PUBLISHED: dict[str, Any] = {
    "architectures": ["DreamModel"],
    "attention_dropout": 0.0,
    "auto_map": {
        "AutoConfig": "configuration_dream.DreamConfig",
        "AutoModel": "modeling_dream.DreamModel",
    },
    "bos_token_id": 151643,
    "eos_token_id": 151643,
    "hidden_act": "silu",
    "hidden_size": 3584,
    "initializer_range": 0.02,
    "intermediate_size": 18944,
    "mask_token_id": 151666,
    "max_position_embeddings": 131072,
    "max_window_layers": 28,
    "model_type": "Dream",
    "num_attention_heads": 28,
    "num_hidden_layers": 28,
    "num_key_value_heads": 4,
    "pad_token_id": 151643,
    "rms_norm_eps": 1e-06,
    "rope_scaling": None,
    "rope_theta": 1000000.0,
    "sliding_window": None,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.46.2",
    "use_cache": True,
    "use_mrope": False,
    "use_sliding_window": False,
    "vocab_size": 152064,
}


def tiny_llada_published() -> dict[str, Any]:
    return {
        **LLADA_8B_PUBLISHED,
        "d_model": 32,
        "embedding_size": VOCAB,
        "vocab_size": VOCAB,
        "mask_token_id": MASK,
        "eos_token_id": 0,
        "pad_token_id": 0,
        "max_sequence_length": 32,
        "mlp_hidden_size": 48,
        "n_heads": 4,
        "n_kv_heads": 4,
        "n_layers": 2,
    }


def tiny_dream_published() -> dict[str, Any]:
    return {
        **DREAM_7B_PUBLISHED,
        "hidden_size": 32,
        "intermediate_size": 48,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_hidden_layers": 2,
        "vocab_size": VOCAB,
        "mask_token_id": MASK,
        "bos_token_id": 0,
        "eos_token_id": 0,
        "pad_token_id": 0,
    }


# The published config.json of nvidia/Nemotron-Labs-Diffusion-8B (Instruct).
NEMOTRON_8B_PUBLISHED: dict[str, Any] = {
    "ar_loss_weight": 1.0,
    "architectures": ["NemotronLabsDiffusionModel"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "attn_implementation": "sdpa",
    "auto_map": {
        "AutoConfig": (
            "configuration_nemotron_labs_diffusion.NemotronLabsDiffusionConfig"
        ),
        "AutoModel": "modeling_nemotron_labs_diffusion.NemotronLabsDiffusionModel",
    },
    "block_size": 32,
    "bos_token_id": 1,
    "dlm_loss_weight": None,
    "dlm_paradigm": "bidirectional",
    "dp_varying_mask_ratio": False,
    "eos_token_id": 11,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 4096,
    "initializer_range": 0.02,
    "intermediate_size": 14336,
    "mask_token_id": 100,
    "max_position_embeddings": 262144,
    "mlp_bias": False,
    "model_type": "nemotron_labs_diffusion",
    "num_attention_heads": 32,
    "num_hidden_layers": 34,
    "num_key_value_heads": 8,
    "rms_norm_eps": 1e-05,
    "rope_parameters": {
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "factor": 16.0,
        "llama_4_scaling_beta": 0.1,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
        "original_max_position_embeddings": 16384,
        "rope_theta": 1000000.0,
        "rope_type": "yarn",
    },
    "sliding_window": None,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "transformers_version": "5.0.0",
    "use_cache": False,
    "vocab_size": 131072,
}


def tiny_nemotron_published(**fields: Any) -> dict[str, Any]:
    return {
        **NEMOTRON_8B_PUBLISHED,
        "hidden_size": 32,
        "intermediate_size": 48,
        "head_dim": 8,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_hidden_layers": 2,
        "vocab_size": VOCAB,
        "mask_token_id": NEMOTRON_MASK,
        "bos_token_id": 1,
        "eos_token_id": 2,
        **fields,
    }


_FAMILIES: dict[str, tuple[Any, Any, Any]] = {
    "llada": (tiny_llada_published, LLaDAConfig, LLaDAModelLM),
    "dream": (tiny_dream_published, DreamConfig, DreamModel),
    "nemotron": (
        tiny_nemotron_published,
        NemotronLabsDiffusionConfig,
        NemotronLabsDiffusionModel,
    ),
}


def tiny_model(family: str, seed: int = 0, **options: Any) -> PreTrainedModel:
    """A tiny random model of ``"llada"``, ``"dream"`` or ``"nemotron"``, in
    eval mode; ``options`` replace fields of its published configuration."""
    published, config, model = _FAMILIES[family]
    torch.manual_seed(seed)
    return model(config(**(published() | options))).eval()


def write_published(
    directory: Path, family: str, seed: int = 1, **options: Any
) -> tuple[dict[str, Tensor], PreTrainedModel]:
    """A checkpoint in the published layout (config.json and safetensors): its
    tensors, and the model that holds them."""
    model = tiny_model(family, seed, **options)
    state = {name: value.clone() for name, value in model.state_dict().items()}
    directory.mkdir(parents=True, exist_ok=True)
    published = _FAMILIES[family][0]() | options
    (directory / "config.json").write_text(json.dumps(published))
    save_file(state, directory / "model.safetensors")
    return state, model


def layer_keys(backbone: str, layers: int, *, biases: bool) -> set[str]:
    """The state dict names of a transformers backbone of ``layers`` layers
    held as ``backbone``: the embedding, the last norm and the layers', with the
    biases of the queries, keys and values if ``biases``."""
    keys = {f"{backbone}.embed_tokens.weight", f"{backbone}.norm.weight"}
    for i in range(layers):
        prefix = f"{backbone}.layers.{i}."
        keys |= {
            f"{prefix}input_layernorm.weight",
            f"{prefix}post_attention_layernorm.weight",
            *(
                f"{prefix}mlp.{name}.weight"
                for name in ("down_proj", "gate_proj", "up_proj")
            ),
            *(f"{prefix}self_attn.{p}_proj.weight" for p in "qkvo"),
        }
        if biases:
            keys |= {f"{prefix}self_attn.{p}_proj.bias" for p in "qkv"}
    return keys
