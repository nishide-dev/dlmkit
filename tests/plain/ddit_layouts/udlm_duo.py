"""The network of the composed preset of UDLM and Duo with the weights of the
small checkpoints of ``tests/support/udlm_duo_checkpoint.py``."""

import json
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from dlmkit.models import (
    DDiTModel,
    DiffusionLanguageModel,
    duo_config,
    udlm_config,
)
from tests.plain.ddit_layouts import files
from tests.support.udlm_duo_checkpoint import (  # noqa: F401 - re-exported
    _SEEDS,
    CLASSES,
    FREQUENCIES,
    HEAD_DIM,
    PUBLISHED,
    VOCAB,
    read,
    rewrite,
    small_config,
)

_PRESETS = {"udlm-lm1b": udlm_config, "duo": duo_config, "duo-distilled": duo_config}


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
