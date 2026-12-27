"""The composed form of the tiny MDLM of
``tests/support/evaluated_training.py``."""

import torch

from dlmkit.models import DiffusionLanguageModel, mdlm_config
from tests.support.evaluated_training import (  # noqa: F401 - re-exported
    VOCAB,
    GlobalRandomTask,
    NonFiniteTask,
    all_tasks,
    builtin_tasks,
    sampler,
    sequences,
)


def tiny_mdlm(dropout: float = 0.1, seed: int = 0) -> DiffusionLanguageModel:
    """A tiny MDLM with dropout, built from a fixed seed."""
    torch.manual_seed(seed)
    config = mdlm_config(
        vocab_size=VOCAB,
        hidden_size=32,
        num_layers=2,
        num_heads=2,
        cond_dim=16,
        dropout=dropout,
    )
    return DiffusionLanguageModel(config)
