"""Small checkpoints in the published layouts of the DDiT family, with seeded
random weights, and today's network (``DDiTModel``) with the same weights.

The names of the ``mdlm-owt``, ``udlm-lm1b``, ``duo`` and four BD3-LM files
come from their safetensors headers. So do those of ``sedd-noeos-owt`` (with
the prefix and the two scalars); those of ``sedd-small`` (without the prefix)
come from the names and shapes in its pickle, listed without unpickling it.
The two SEDD entries below are read by trial classes; ``sedd.py`` writes the
files that the classes in use read. The ``config.json`` of MDLM and BD3-LM
has the published fields at small widths. The other files here have no
``config.json`` that these tests read: theirs is written with a trial
``model_type``.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file
from torch import Tensor

from dlmkit.models import DDiTConfig, DDiTModel

# Heads as wide as the published ones (64): the two float32 expressions of the
# rotary frequencies round differently at some of the 32 values.
VOCAB, WIDTH, HEADS, BLOCKS, COND, LENGTH = 23, 128, 2, 2, 8, 16
STORED_RANGE = (0.45, 0.95)

SIZES: dict[str, Any] = {
    "vocab_size": VOCAB,
    "hidden_dim": WIDTH,
    "n_blocks": BLOCKS,
    "n_heads": HEADS,
    "cond_dim": COND,
    "dropout": 0.1,
    "model_length": LENGTH,
}


def _published_config(name: str, class_name: str, **fields: Any) -> dict[str, Any]:
    return {
        "architectures": [class_name],
        "auto_map": {
            "AutoConfig": f"configuration_{name}.{class_name}Config",
            "AutoModelForMaskedLM": f"modeling_{name}.{class_name}",
        },
        "model_type": name,
        "return_dict": False,
        "torch_dtype": "float32",
        "time_conditioning": False,
        **SIZES,
        **fields,
    }


def _trial_config(model_type: str, **fields: Any) -> dict[str, Any]:
    return {"model_type": f"dlmkit_trial_{model_type}", **SIZES, **fields}


@dataclass(frozen=True)
class Layout:
    """One published layout: its ``config.json``, the prefix of its names,
    whether it stores the two scalars, and the settings of today's network."""

    config: dict[str, Any]
    prefix: str = "backbone."
    clipping: bool = False
    time_conditioning: bool = False
    rotary_frequencies: str = "negative_power"


LAYOUTS: dict[str, Layout] = {
    "mdlm": Layout(_published_config("mdlm", "MDLM", transformers_version="4.38.2")),
    "bd3lm": Layout(
        _published_config(
            "bd3lm",
            "BD3LM",
            transformers_version="4.49.0",
            adaln=True,
            attn_backend="flex",
            block_size=4,
            causal=False,
            cross_attn=True,
            sampling_eps_max=0.999,
            sampling_eps_min=0.001,
            var_min=True,
        ),
        clipping=True,
        rotary_frequencies="reciprocal",
    ),
    "sedd_small": Layout(
        _trial_config("ddit", time_conditioning=True),
        prefix="",
        time_conditioning=True,
    ),
    "sedd_noeos": Layout(
        _trial_config("prefixed_ddit", time_conditioning=True, stores_clipping=True),
        clipping=True,
        time_conditioning=True,
    ),
    # UDLM and Duo: the same names, another vocabulary.
    "udlm": Layout(
        _trial_config(
            "prefixed_ddit",
            time_conditioning=True,
            rotary_frequencies="reciprocal",
            vocab_size=VOCAB - 4,
        ),
        time_conditioning=True,
        rotary_frequencies="reciprocal",
    ),
    "duo": Layout(
        _trial_config(
            "prefixed_ddit", time_conditioning=True, rotary_frequencies="reciprocal"
        ),
        time_conditioning=True,
        rotary_frequencies="reciprocal",
    ),
}


def published_name(name: str, prefix: str = "backbone.") -> str:
    """The published name of a tensor of today's ``DDiTModel``."""
    if name == "embedding.weight":
        return f"{prefix}vocab_embed.embedding"
    if name.startswith("head."):
        return f"{prefix}output_layer.linear.{name.removeprefix('head.')}"
    return prefix + name.removeprefix("backbone.")


def stored_frequencies(head_dim: int = WIDTH // HEADS) -> Tensor:
    """What the published files store: the reciprocal expression in float32."""
    exponents = torch.arange(0, head_dim, 2).float() / head_dim
    return 1.0 / (10_000.0**exponents)


def todays_network(
    vocab_size: int = VOCAB,
    *,
    time_conditioning: bool = False,
    rotary_frequencies: str = "negative_power",
) -> DDiTModel:
    """Today's network with seeded random weights, in eval mode."""
    network = DDiTModel(
        DDiTConfig(
            vocab_size=vocab_size,
            hidden_size=WIDTH,
            num_layers=BLOCKS,
            num_heads=HEADS,
            cond_dim=COND,
            dropout=0.1,
            time_conditioning=time_conditioning,
            rotary_frequencies=rotary_frequencies,
        )
    ).eval()
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.normal_(0, 0.2, generator=generator)
    return network


def published_tensors(
    network: DDiTModel, prefix: str, *, clipping: bool
) -> dict[str, Tensor]:
    """The network's tensors as a published file holds them."""
    tensors = {
        published_name(name, prefix): value.clone()
        for name, value in network.state_dict().items()
    }
    tensors[f"{prefix}rotary_emb.inv_freq"] = stored_frequencies()
    if clipping:
        tensors["sampling_eps_min"] = torch.tensor(STORED_RANGE[0])
        tensors["sampling_eps_max"] = torch.tensor(STORED_RANGE[1])
    return tensors


def write(
    directory: Path, layout: str, **config: Any
) -> tuple[dict[str, Tensor], DDiTModel]:
    """Write a checkpoint in ``layout``, with ``config`` replacing fields of
    its ``config.json`` (``time_conditioning`` and ``rotary_frequencies``
    apply to today's network too); its tensors and today's network."""
    spec = LAYOUTS[layout]
    fields = spec.config | config
    network = todays_network(
        fields["vocab_size"],
        time_conditioning=config.get("time_conditioning", spec.time_conditioning),
        rotary_frequencies=config.get("rotary_frequencies", spec.rotary_frequencies),
    )
    tensors = published_tensors(network, spec.prefix, clipping=spec.clipping)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(fields))
    save_file(tensors, directory / "model.safetensors", metadata={"format": "pt"})
    return tensors, network
