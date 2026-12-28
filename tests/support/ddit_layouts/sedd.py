"""Small checkpoints in the two published layouts of SEDD, with seeded random
weights, and test-only classes with the other rotary expression.

- ``louaaron/sedd-small``: the parameter names without a prefix in
  ``pytorch_model.bin``, and a dump of the training settings as
  ``config.json`` (its published values below, at small sizes);
- ``kuleshov-group/sedd-noeos-owt``: BD3-LM's layout and ``model_type``, with
  ``time_conditioning`` true and one block.
"""

import copy
import json
from pathlib import Path
from typing import Any, ClassVar

import torch
from torch import Tensor

from dlmkit.models import DDiTModel
from dlmkit.models.ddit.configuration_published_ddit import BD3LMConfig, SEDDConfig
from dlmkit.models.ddit.modeling_published_ddit import BD3LM, SEDD
from tests.support.ddit_layouts import files

FREQUENCIES = "rotary_emb.inv_freq"
HEAD_DIM = files.WIDTH // files.HEADS

PUBLISHED: dict[str, Any] = {
    "ngpus": 8,
    "tokens": 50257,
    "training": {
        "batch_size": 512,
        "accum": 1,
        "n_iters": 1300001,
        "snapshot_freq": 50000,
        "log_freq": 50,
        "eval_freq": 100,
        "snapshot_freq_for_preemption": 10000,
        "weight": "standard",
        "snapshot_sampling": True,
        "ema": 0.9999,
    },
    "data": {"train": "openwebtext", "valid": "wikitext103", "cache_dir": "data"},
    "graph": {"type": "absorb", "file": "data", "report_all": False},
    "noise": {"type": "loglinear", "sigma_min": 0.0001, "sigma_max": 20},
    "sampling": {"predictor": "euler", "steps": 128, "noise_removal": True},
    "eval": {"batch_size": 512, "perplexity": True, "perplexity_batch_size": 32},
    "optim": {
        "weight_decay": 0,
        "optimizer": "AdamW",
        "lr": 0.0003,
        "beta1": 0.9,
        "beta2": 0.999,
        "eps": 1e-08,
        "warmup": 2500,
        "grad_clip": 1.0,
    },
    "model": {
        "name": "small",
        "type": "ddit",
        "hidden_size": 768,
        "cond_dim": 128,
        "length": 1024,
        "n_blocks": 12,
        "n_heads": 12,
        "scale_by_sigma": True,
        "dropout": 0.1,
    },
    "work_dir": "absorb_small",
}
"""The ``config.json`` of ``louaaron/sedd-small`` at revision
``bf0d9f70a1617e52b452d181f6734cd7ecffc20b``."""

NOEOS: dict[str, Any] = {
    "time_conditioning": True,
    "block_size": files.LENGTH,
    "cross_attn": False,
    "attn_backend": "sdpa",
}
"""The fields in which ``sedd-noeos-owt`` differs from the block-size-4 BD3-LM
file, with one block over the small context."""


def changed(name: str, value: object) -> dict[str, Any]:
    """The published settings with the field ``name`` (``"model.dropout"``)
    set to ``value``."""
    config = copy.deepcopy(PUBLISHED)
    *section, field = name.split(".")
    target = config[section[0]] if section else config
    target[field] = value
    return config


def small_settings() -> dict[str, Any]:
    """The published settings at the sizes of the small files."""
    config = copy.deepcopy(PUBLISHED)
    config["tokens"] = files.VOCAB - 1
    config["model"] |= {
        "hidden_size": files.WIDTH,
        "cond_dim": files.COND,
        "length": files.LENGTH,
        "n_blocks": files.BLOCKS,
        "n_heads": files.HEADS,
    }
    return config


def write_small(directory: Path) -> tuple[dict[str, Tensor], DDiTModel]:
    """Write a checkpoint in the layout of ``sedd-small``; its tensors, and
    today's network with the same weights and the publisher's rotary
    expression."""
    network = files.todays_network(
        time_conditioning=True, rotary_frequencies="reciprocal"
    )
    tensors = files.published_tensors(network, "", clipping=False)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(json.dumps(small_settings()))
    torch.save(tensors, directory / "pytorch_model.bin")
    return tensors, network


def write_noeos(directory: Path, **config: Any) -> tuple[dict[str, Tensor], DDiTModel]:
    """The same for the layout of ``sedd-noeos-owt``."""
    return files.write(directory, "bd3lm", **(NOEOS | config))


class NegativePowerSEDDConfig(SEDDConfig):
    """Test only: the expression the recorded outputs were made with."""

    rotary_frequencies: ClassVar[str] = "negative_power"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class NegativePowerSEDD(SEDD):
    config_class = NegativePowerSEDDConfig


class NegativePowerBD3LMConfig(BD3LMConfig):
    """Test only, as :class:`NegativePowerSEDDConfig`."""

    rotary_frequencies: ClassVar[str] = "negative_power"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class NegativePowerBD3LM(BD3LM):
    config_class = NegativePowerBD3LMConfig
