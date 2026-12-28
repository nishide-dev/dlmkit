"""A model whose current objective requires an attention structure of the
network (it reads the predictions under that structure) is refused by the
consumers that predict on states without one: the likelihood bound (directly,
through its task and the runner), every sampler's check and the generic loop,
which also refuses a scheduler that declares the structure but would hand
``predict`` a state without one. A consumer that declares the structure itself
is accepted, and so is the same network once the objective (swapped) no
longer requires one."""

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from dlmkit.evaluation import (
    MaskedLikelihoodBound,
    check_masked_bound,
    evaluate_bound,
    masked_diffusion_nelbo,
)
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods import BoundMethod, bd3lm_method
from dlmkit.models import BD3LM, BD3LMConfig
from dlmkit.objectives import MDLMObjective
from dlmkit.protocols import check_required_structure
from dlmkit.samplers import (
    ConfidenceUnmaskingSampler,
    MaskedAncestralSampler,
    StepSampler,
)
from dlmkit.schedules import LinearTimeGrid, UniformTimeSampler
from dlmkit.types import DiffusionState

V = 16


def _block_model() -> BoundMethod:
    config = BD3LMConfig(
        block_size=2,
        vocab_size=V,
        hidden_dim=16,
        n_blocks=1,
        n_heads=2,
        cond_dim=8,
        dropout=0.0,
    )
    method = bd3lm_method(mask_token_id=V - 1, block_size=2, time_range=None)
    return method.bind(BD3LM(config)).eval()


def _with_mdlm_objective(model: BoundMethod) -> BoundMethod:
    """The same network bound to the method with MDLM's objective."""
    objective = MDLMObjective(UniformTimeSampler())
    return model.method.swap(objective=objective).bind(model.model)


IDS = torch.tensor([[1, 2, 3, 4]])


def test_the_likelihood_bound_refuses_a_block_model() -> None:
    model = _block_model()
    with pytest.raises(IncompatibleComponentsError, match="attention_structure"):
        check_masked_bound(model.model, method=model.method)
    with pytest.raises(IncompatibleComponentsError, match="BlockDiffusionObjective"):
        masked_diffusion_nelbo(
            model.model,
            IDS,
            method=model.method,
            num_time_samples=2,
            num_replicates=1,
            generator=torch.Generator().manual_seed(1),
        )


def test_the_likelihood_task_refuses_a_block_model() -> None:
    task = MaskedLikelihoodBound([[1, 2, 3, 4]], num_time_samples=2, num_replicates=1)
    with pytest.raises(IncompatibleComponentsError, match="attention_structure"):
        evaluate_bound(_block_model(), task, generator=torch.Generator().manual_seed(1))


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
        sampler.sample_bound(
            model, batch_size=1, seq_len=4, generator=torch.Generator().manual_seed(0)
        )


def test_the_generic_loop_refuses_a_block_model() -> None:
    model = _block_model()
    # Building the step form checks the model already.
    with pytest.raises(IncompatibleComponentsError, match="attention_structure"):
        loop = StepSampler(
            MaskedAncestralSampler(LinearTimeGrid(4)).scheduler_bound(model)
        )
        loop.sample_bound(
            model, batch_size=1, seq_len=4, generator=torch.Generator().manual_seed(0)
        )


class _PlainScheduler:
    """A step-form scheduler without a check of its own."""


def test_a_scheduler_without_a_check_is_refused_by_the_loop() -> None:
    model = _block_model()
    with pytest.raises(IncompatibleComponentsError, match="_PlainScheduler"):
        check_required_structure(_PlainScheduler(), model)


class _StructuredConsumer:
    requires_network = ("attention_structure",)


def test_a_consumer_that_builds_the_structure_is_accepted() -> None:
    check_required_structure(_StructuredConsumer(), _block_model())


def test_the_same_network_without_a_structured_objective_is_accepted() -> None:
    model = _with_mdlm_objective(_block_model())
    check_masked_bound(model.model, method=model.method)
    MaskedAncestralSampler(LinearTimeGrid(4)).check(model)


def test_a_model_without_an_objective_requires_nothing() -> None:
    check_required_structure("a consumer", object())


def test_the_message_says_what_to_do() -> None:
    with pytest.raises(IncompatibleComponentsError) as caught:
        check_required_structure(
            "the masked-diffusion likelihood bound", _block_model()
        )
    message = str(caught.value)
    assert "the masked-diffusion likelihood bound" in message
    assert "requires_network" in message and "swap" in message


class _StructuredScheduler:
    """Declares the structure; ``model_state`` returns ``structured`` states
    or plain ones."""

    requires_network = ("attention_structure",)

    def __init__(self, structured: bool) -> None:
        self.structured = structured
        self.timesteps = torch.tensor([1.0, 0.5])

    def set_timesteps(self, num_inference_steps: Any = None, device: Any = None):
        pass

    def model_state(
        self, sample: torch.Tensor, timestep: torch.Tensor, *, generator: Any = None
    ) -> DiffusionState:
        length = sample.shape[1]
        structure = torch.ones(1, 1, length, length, dtype=torch.bool)
        return DiffusionState(
            x=sample,
            t=timestep.expand(sample.shape[0]),
            attention_structure=structure if self.structured else None,
        )

    def step(self, model_output: Any, timestep: Any, sample: Any, *, generator=None):
        return SimpleNamespace(prev_sample=sample)


class _StructuredSchedulerWithoutState(_StructuredScheduler):
    model_state = None


def test_the_loop_refuses_a_declared_structure_without_a_state_builder() -> None:
    loop = StepSampler(_StructuredSchedulerWithoutState(True))  # ty: ignore[invalid-argument-type] - a minimal scheduler
    with pytest.raises(IncompatibleComponentsError, match="model_state"):
        loop.check(_block_model())


def test_the_loop_refuses_a_plain_state_from_a_declared_structure() -> None:
    loop = StepSampler(_StructuredScheduler(False))  # ty: ignore[invalid-argument-type] - a minimal scheduler
    with pytest.raises(IncompatibleComponentsError, match="_StructuredScheduler"):
        loop.sample_bound(
            _block_model(),
            batch_size=1,
            seq_len=4,
            generator=torch.Generator().manual_seed(0),
        )


def test_the_loop_predicts_on_the_states_a_declared_structure_builds() -> None:
    loop = StepSampler(_StructuredScheduler(True))  # ty: ignore[invalid-argument-type] - a minimal scheduler
    out = loop.sample_bound(
        _block_model(), batch_size=1, seq_len=4, generator=torch.Generator()
    )
    assert out.nfe == 2


def test_the_check_follows_the_current_objective() -> None:
    # What is inspected is the objective the model is bound to now, not how
    # its weights were trained: after a swap the check follows the new one.
    model = _block_model()
    sampler = MaskedAncestralSampler(LinearTimeGrid(4))
    with pytest.raises(IncompatibleComponentsError, match="attention_structure"):
        sampler.check(model)
    sampler.check(_with_mdlm_objective(model))
