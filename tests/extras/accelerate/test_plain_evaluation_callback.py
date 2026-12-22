"""A method given to ``EvaluationTrainerCallback`` through its private
attribute reaches the evaluation: the callback evaluates the model that
``Trainer`` hands it bound to that method, and without a method it evaluates
the model as before.

The callback's hooks are called directly, as ``Trainer`` calls them, with a
plain Transformer (a ``Trainer`` cannot train a plain model with a method
without its subclass)."""

from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import TrainerControl, TrainerState, TrainingArguments

from dlmkit._methods.presets import mdlm_method
from dlmkit.evaluation import evaluate
from dlmkit.training import EvaluationTrainerCallback, derive_seed
from tests.plain.baseline import cases
from tests.support.bound_methods import network

pytestmark = pytest.mark.filterwarnings("error")


def arguments(tmp_path: Path) -> TrainingArguments:
    return TrainingArguments(
        output_dir=str(tmp_path / "out"),
        use_cpu=True,
        report_to=[],
        max_steps=3,
        disable_tqdm=True,
    )


def callback(**options: Any) -> EvaluationTrainerCallback:
    return EvaluationTrainerCallback(
        cases.training_tasks(),
        name="plain",
        every_n_steps=3,
        seed=5,
        sampler=cases.ancestral_sampler(),
        batch_size=2,
        **options,
    )


def run(callback: EvaluationTrainerCallback, model: Any, tmp_path: Path) -> None:
    args = arguments(tmp_path)
    state = TrainerState()
    control = TrainerControl()
    callback.on_train_begin(args, state, control, model=model)
    state.global_step = 3
    callback.on_step_end(args, state, control, model=model, optimizer=None)


def test_a_method_on_the_callback_evaluates_the_bound_model(tmp_path: Path) -> None:
    model = network(dropout=0.3).train()
    method = mdlm_method(mask_token_id=cases.MASK)
    evaluation = callback()
    assert evaluation._method is None
    evaluation._method = method
    run(evaluation, model, tmp_path)
    assert evaluation.latest_step == 3
    assert model.training and all(m.training for m in model.modules())
    bound = method.bind(model).eval()
    tasks = cases.training_tasks()
    assert set(evaluation.latest) == set(tasks)
    for label, result in evaluation.latest.items():
        identity = result.conditions["model"]
        assert identity["class"].endswith(".TransformerModel"), identity["class"]
        generator = torch.Generator().manual_seed(derive_seed("evaluation", 5, label))
        sampler = cases.ancestral_sampler() if label == "uncond" else None
        with torch.no_grad():
            expected = evaluate(
                bound, tasks[label], generator=generator, sampler=sampler, batch_size=2
            )
        assert result.metrics == expected.metrics and result.metrics, label
        assert result.per_example == expected.per_example, label
    bound.train()


def test_without_a_method_the_callback_evaluates_the_model_as_given(
    tmp_path: Path,
) -> None:
    composed = cases.transformer_mdlm(seed=3)
    evaluation = callback()
    run(evaluation, composed, tmp_path)
    for result in evaluation.latest.values():
        assert result.conditions["model"]["class"].endswith(".DiffusionLanguageModel")
