"""Small checkpoints in the published layouts of UDLM and Duo, with seeded
random weights, and the network of the composed preset with the same weights.

The ``config.json`` of each file is the published one at its pinned revision,
at small sizes. ``duo-distilled`` has ``duo``'s layout and configuration
(``_name_or_path`` apart) and other weights: here, another seed.
"""

import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file
from torch import Tensor
from transformers import PreTrainedModel

from dlmkit.models import (
    DDiTModel,
    DiffusionLanguageModel,
    duo_config,
    udlm_config,
)
from dlmkit.models.ddit._plain_udlm_duo import DUO, UDLM
from tests.plain.ddit_layouts import files

FREQUENCIES = "backbone.rotary_emb.inv_freq"
HEAD_DIM = files.WIDTH // files.HEADS

_COMMON: dict[str, Any] = {
    "cond_dim": 128,
    "dropout": 0.1,
    "hidden_dim": 768,
    "n_blocks": 12,
    "n_heads": 12,
    "return_dict": False,
    "torch_dtype": "float32",
    "transformers_version": "4.38.2",
}
_DUO: dict[str, Any] = {
    "_name_or_path": "s-sahoo/duo",
    "architectures": ["DUO"],
    "auto_map": {
        "AutoConfig": "config.DUOConfig",
        "AutoModelForMaskedLM": "model.DUO",
    },
    "causal": False,
    "model_length": 1024,
    "model_type": "DUO",
    "var_min": True,
    "vocab_size": 50258,
    **_COMMON,
}
PUBLISHED: dict[str, dict[str, Any]] = {
    "udlm-lm1b": {
        "_name_or_path": "kuleshov-group/udlm-lm1b",
        "architectures": ["UDLM"],
        "auto_map": {
            "AutoConfig": "configuration_udlm.UDLMConfig",
            "AutoModelForMaskedLM": "modeling_udlm.UDLM",
        },
        "cfg": False,
        "cfg_num_classes": -1,
        "model_length": 128,
        "model_type": "udlm",
        "time_conditioning": True,
        "vocab_size": 30522,
        **_COMMON,
    },
    "duo": _DUO,
    "duo-distilled": _DUO | {"_name_or_path": "s-sahoo/duo-distilled"},
}
"""The published ``config.json`` files: ``kuleshov-group/udlm-lm1b`` at
revision ``00dfee2a0578719ea93739884173d4393906a8fd``, ``s-sahoo/duo`` at
``ef8ad7a25a4bf9624306230913dd7ae5cb2a00bd`` and ``s-sahoo/duo-distilled`` at
``08ee71faabfc0e2eaaa6cb1833ed3a486931ef2b``."""

CLASSES: dict[str, type[PreTrainedModel]] = {
    "udlm-lm1b": UDLM,
    "duo": DUO,
    "duo-distilled": DUO,
}
# UDLM's vocabulary is another one than Duo's.
VOCAB = {
    "udlm-lm1b": files.VOCAB - 4,
    "duo": files.VOCAB,
    "duo-distilled": files.VOCAB,
}
_PRESETS = {"udlm-lm1b": udlm_config, "duo": duo_config, "duo-distilled": duo_config}
_SEEDS = {"udlm-lm1b": 1, "duo": 1, "duo-distilled": 2}


def small_config(name: str) -> dict[str, Any]:
    """The published ``config.json`` at small sizes."""
    return PUBLISHED[name] | files.SIZES | {"vocab_size": VOCAB[name]}


def composed_network(name: str, **options: Any) -> DDiTModel:
    """The network of the preset's composed model at the same sizes, with
    seeded random weights, in eval mode; ``options`` replace the preset's
    network options."""
    sizes: dict[str, Any] = {
        "vocab_size": VOCAB[name],
        "hidden_size": files.WIDTH,
        "num_layers": files.BLOCKS,
        "num_heads": files.HEADS,
        "cond_dim": files.COND,
    }
    network = DiffusionLanguageModel(_PRESETS[name](**(sizes | options))).network
    assert isinstance(network, DDiTModel)
    generator = torch.Generator().manual_seed(_SEEDS[name])
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.normal_(0, 0.2, generator=generator)
    return network.eval()


def write(directory: Path, name: str) -> tuple[dict[str, Tensor], DDiTModel]:
    """Write the small checkpoint; its tensors and the composed network."""
    network = composed_network(name)
    tensors = files.published_tensors(network, "backbone.", clipping=False)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(small_config(name)))
    rewrite(directory, tensors)
    return tensors, network


def rewrite(directory: Path, tensors: dict[str, Tensor]) -> None:
    """Replace the weights file of ``directory``."""
    save_file(tensors, directory / "model.safetensors", metadata={"format": "pt"})


def read(directory: Path) -> dict[str, Tensor]:
    return load_file(directory / "model.safetensors")
