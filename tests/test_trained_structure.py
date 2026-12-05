"""A model trained under an attention structure (an objective that requires
``"attention_structure"`` of the network) is refused by the consumers that
predict on states without one: the likelihood bound (directly, through its
task and the runner), every sampler's check and the generic loop. A consumer
that declares the structure itself is accepted, and so is the same network
once the objective no longer requires one."""

from typing import Any

import pytest
import torch

from dlmkit.evaluation import (
    MaskedLikelihoodBound,
    check_masked_bound,
    evaluate,
    masked_diffusion_nelbo,
)
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models import DiffusionLanguageModel, bd3lm_config
from dlmkit.objectives import MDLMObjective
from dlmkit.protocols import check_trained_structure
from dlmkit.samplers import (
    ConfidenceUnmaskingSampler,
    MaskedAncestralSampler,
    StepSampler,
)
from dlmkit.schedules import LinearTimeGrid, UniformTimeSampler

V = 16


def _block_model() -> DiffusionLanguageModel:
    config = bd3lm_config(
        block_size=2,
        vocab_size=V,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        cond_dim=8,
        dropout=0.0,
    )
    return DiffusionLanguageModel(config).eval()


IDS = torch.tensor([[1, 2, 3, 4]])


def test_the_likelihood_bound_refuses_a_block_model() -> None:
    model = _block_model()
    with pytest.raises(IncompatibleComponentsError, match="attention_structure"):
        check_masked_bound(model)
    with pytest.raises(IncompatibleComponentsError, match="BlockDiffusionObjective"):
        masked_diffusion_nelbo(
            model,
            IDS,
            num_time_samples=2,
            num_replicates=1,
            generator=torch.Generator().manual_seed(1),
        )


def test_the_likelihood_task_refuses_a_block_model() -> None:
    task = MaskedLikelihoodBound([[1, 2, 3, 4]], num_time_samples=2, num_replicates=1)
    with pytest.raises(IncompatibleComponentsError, match="attention_structure"):
        evaluate(_block_model(), task, generator=torch.Generator().manual_seed(1))


def _samplers() -> list[Any]:
    return [
        MaskedAncestralSampler(LinearTimeGrid(4)),
        ConfidenceUnmaskingSampler(num_steps=4),
    ]


@pytest.mark.parametrize("index", range(2))
def test_samplers_refuse_a_block_model(index: int) -> None:
    model = _block_model()
    sampler = _samplers()[index]
    with pytest.raises(IncompatibleComponentsError, match="attention_structure"):
        sampler.check(model)
    with pytest.raises(IncompatibleComponentsError, match="attention_structure"):
        sampler.sample(
            model, batch_size=1, seq_len=4, generator=torch.Generator().manual_seed(0)
        )


def test_the_generic_loop_refuses_a_block_model() -> None:
    model = _block_model()
    # Building the step form checks the model already.
    with pytest.raises(IncompatibleComponentsError, match="attention_structure"):
        loop = StepSampler(MaskedAncestralSampler(LinearTimeGrid(4)).scheduler(model))
        loop.sample(
            model, batch_size=1, seq_len=4, generator=torch.Generator().manual_seed(0)
        )


class _PlainScheduler:
    """A step-form scheduler without a check of its own."""


def test_a_scheduler_without_a_check_is_refused_by_the_loop() -> None:
    model = _block_model()
    with pytest.raises(IncompatibleComponentsError, match="_PlainScheduler"):
        check_trained_structure(_PlainScheduler(), model)


class _StructuredConsumer:
    requires_network = ("attention_structure",)


def test_a_consumer_that_builds_the_structure_is_accepted() -> None:
    check_trained_structure(_StructuredConsumer(), _block_model())


def test_the_same_network_without_a_structured_objective_is_accepted() -> None:
    model = _block_model()
    model.swap(objective=MDLMObjective(UniformTimeSampler()))
    check_masked_bound(model)
    MaskedAncestralSampler(LinearTimeGrid(4)).check(model)


def test_a_model_without_an_objective_requires_nothing() -> None:
    check_trained_structure("a consumer", object())


def test_the_message_says_what_to_do() -> None:
    with pytest.raises(IncompatibleComponentsError) as caught:
        check_trained_structure("the masked-diffusion likelihood bound", _block_model())
    message = str(caught.value)
    assert "the masked-diffusion likelihood bound" in message
    assert "requires_network" in message and "swap" in message
