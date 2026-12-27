"""Builders shared by the tests of evaluation during training: a tiny MDLM,
the built-in tasks on a few sequences, a sampler, and user tasks that break
or test the supported-task contract."""

import math
import random
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch

from dlmkit.evaluation import (
    HeldOutBatchOneLoss,
    MaskedLikelihoodBound,
    ModelScoringTask,
    Task,
    TaskScores,
    UnconditionalGeneration,
)
from dlmkit.methods import mdlm_method
from dlmkit.methods.method import BoundMethod
from dlmkit.models.ddit.configuration_published_ddit import MDLMConfig
from dlmkit.models.ddit.modeling_published_ddit import MDLM
from dlmkit.samplers import MaskedAncestralSampler
from dlmkit.schedules import LinearTimeGrid

VOCAB = 64


def tiny_mdlm(dropout: float = 0.1, seed: int = 0) -> BoundMethod:
    """A tiny MDLM with dropout, built from a fixed seed."""
    torch.manual_seed(seed)
    model = MDLM(
        MDLMConfig(
            vocab_size=VOCAB,
            hidden_dim=32,
            n_blocks=2,
            n_heads=2,
            cond_dim=16,
            dropout=dropout,
        )
    )
    return mdlm_method(mask_token_id=VOCAB - 1).bind(model)


def sequences(count: int = 16, length: int = 12) -> torch.Tensor:
    """Distinct token sequences below the mask token."""
    start = torch.arange(count)[:, None] * 7
    return (start + torch.arange(length)) % 60


class GlobalRandomTask(ModelScoringTask):
    """A user task that, against the contract, draws from torch's default
    generator, Python's ``random`` and NumPy's global state, besides the
    generator it is given."""

    name = "global_random_task"

    def __init__(self, count: int = 3) -> None:
        self.count = count
        self.drawn: list[tuple[float, float, float]] = []

    def examples(self) -> Sequence[Mapping[str, Any]]:
        return [{"index": i} for i in range(self.count)]

    def score_with_model(
        self,
        model: Any,
        examples: Sequence[Mapping[str, Any]],
        *,
        generator: torch.Generator,
    ) -> TaskScores:
        self.drawn.append(
            (
                float(torch.rand(())),
                random.random(),
                float(np.random.rand()),
            )
        )
        values = torch.rand(len(examples), generator=generator)
        return TaskScores(per_example=[{"value": float(v)} for v in values])

    def aggregate(self, scores: Sequence[TaskScores]) -> dict[str, float]:
        values = [row["value"] for s in scores for row in s.per_example]
        return {"value_mean": sum(values) / len(values)}

    def config(self) -> dict[str, Any]:
        return {"count": self.count}


class NonFiniteTask(ModelScoringTask):
    """A task whose metrics are infinite and NaN."""

    name = "non_finite_task"

    def examples(self) -> Sequence[Mapping[str, Any]]:
        return [{"index": 0}]

    def score_with_model(
        self,
        model: Any,
        examples: Sequence[Mapping[str, Any]],
        *,
        generator: torch.Generator,
    ) -> TaskScores:
        return TaskScores(per_example=[{"inf": math.inf, "nan": math.nan}])

    def aggregate(self, scores: Sequence[TaskScores]) -> dict[str, float]:
        return {"inf": math.inf, "nan": math.nan}


def builtin_tasks() -> dict[str, Task]:
    """The three built-in kinds that the tests evaluate during training."""
    ids = sequences(6, 12).tolist()
    return {
        "heldout": HeldOutBatchOneLoss(ids, num_replicates=2),
        "bound": MaskedLikelihoodBound(ids, num_time_samples=2, num_replicates=2),
        "uncond": UnconditionalGeneration(num_samples=4, seq_len=12),
    }


def all_tasks() -> dict[str, Task]:
    """The built-in tasks and a task that draws from the global generators."""
    return {**builtin_tasks(), "user": GlobalRandomTask()}


def sampler() -> MaskedAncestralSampler:
    return MaskedAncestralSampler(LinearTimeGrid(num_steps=4))
