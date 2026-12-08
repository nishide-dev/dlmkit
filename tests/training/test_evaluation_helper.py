"""The part shared by the evaluation callbacks (no Lightning): what it
restores after the tasks ran, the tripwire on what the tasks must not change
(with what it cannot see and what it refuses wrongly), the records on disk,
and the checks of its arguments."""

import json
import math
import random
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch import Tensor, nn

from dlmkit.evaluation import (
    HeldOutBatchOneLoss,
    ModelScoringTask,
    TaskScores,
    UnconditionalGeneration,
    evaluate,
)
from dlmkit.exceptions import EvaluationContractError
from dlmkit.models import DiffusionLanguageModel
from dlmkit.training import EMATrainerCallback, derive_seed
from dlmkit.training._evaluation import (
    ScheduledEvaluation,
    check_unique,
    isolated,
    prepare_records,
    recorded_settings,
    write_record,
)
from tests.support.training_evaluation import (
    GlobalRandomTask,
    NonFiniteTask,
    all_tasks,
    builtin_tasks,
    sampler,
    sequences,
    tiny_mdlm,
)


class CallTask(ModelScoringTask):
    """A task that runs ``action(model)`` once per batch, for the tests of
    what the helper restores and what it refuses."""

    name = "call_task"

    def __init__(self, action: Any) -> None:
        self.action = action

    def examples(self) -> Sequence[Mapping[str, Any]]:
        return [{"index": 0}]

    def score_with_model(
        self,
        model: Any,
        examples: Sequence[Mapping[str, Any]],
        *,
        generator: torch.Generator,
    ) -> TaskScores:
        self.action(model)
        return TaskScores(per_example=[{"value": 0.0}])


def _trained() -> tuple[DiffusionLanguageModel, torch.optim.Optimizer]:
    """A tiny MDLM after one AdamW step, so that the optimizer has state and
    every parameter a gradient."""
    model = tiny_mdlm()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    model.train()
    loss = model(
        input_ids=sequences(4), generator=torch.Generator().manual_seed(0)
    ).loss
    loss.backward()
    optimizer.step()
    return model, optimizer


def _evaluation(tasks: Mapping[str, Any], **options: Any) -> ScheduledEvaluation:
    arguments: dict[str, Any] = {"name": "run", "every_n_steps": 2, "seed": 5}
    arguments.update(options)
    return ScheduledEvaluation(tasks, **arguments)


_TRAINING = {
    "framework": "test",
    "framework_version": None,
    "weights": "training",
    "ema_decay": None,
    "precision": "32",
}


# --- what the helper restores -------------------------------------------------


def test_the_global_generators_are_restored_and_the_tasks_draw_from_them() -> None:
    model, optimizer = _trained()
    task = GlobalRandomTask()
    torch.manual_seed(1)
    random.seed(1)
    np.random.seed(1)
    evaluation = _evaluation({"user": task})

    evaluation.run(model, 2, optimizers=[optimizer], training=_TRAINING)

    # After the evaluation, the generators continue from where they were: the
    # next numbers are those that the task drew first.
    assert task.drawn
    torch_value, python_value, numpy_value = task.drawn[0]
    assert float(torch.rand(())) == torch_value
    assert random.random() == python_value
    assert float(np.random.rand()) == numpy_value


def test_modes_are_written_back_without_calling_an_overridden_train() -> None:
    class KeepsEval(nn.Module):
        """A part that keeps itself in eval mode by overriding train()."""

        def __init__(self) -> None:
            super().__init__()
            self.calls = 0
            self.linear = nn.Linear(2, 2)

        def train(self, mode: bool = True) -> "KeepsEval":
            self.calls += 1
            return super().train(False)

    model = tiny_mdlm()
    model.train()
    frozen = KeepsEval()
    model.frozen = frozen
    frozen.eval()
    modes = {name: m.training for name, m in model.named_modules()}
    assert not all(modes.values()) and any(modes.values())
    seen: dict[str, Any] = {}

    def look(m: nn.Module) -> None:
        seen["modes"] = {name: x.training for name, x in m.named_modules()}
        seen["grad"] = torch.is_grad_enabled()
        seen["autocast"] = torch.is_autocast_enabled("cpu")
        seen["calls"] = frozen.calls

    with torch.autocast("cpu", dtype=torch.bfloat16):
        _evaluation({"look": CallTask(look)}).run(
            model, 2, optimizers=[], training=_TRAINING
        )
        assert torch.is_autocast_enabled("cpu")

    # Inside: every module in eval mode, no gradients, no autocast.
    assert not any(seen["modes"].values())
    assert seen["grad"] is False
    assert seen["autocast"] is False
    # After: the modes as they were, written back without calling train().
    assert {name: m.training for name, m in model.named_modules()} == modes
    assert frozen.calls == seen["calls"]
    assert torch.is_grad_enabled()


def test_an_exception_propagates_with_generators_modes_and_ema_restored() -> None:
    model, optimizer = _trained()
    model.train()
    ema = EMATrainerCallback(decay=0.5)
    ema.average = {k: v.float() * 0 for k, v in model.state_dict().items()}
    weights = {k: v.clone() for k, v in model.state_dict().items()}

    def fail(m: nn.Module) -> None:
        torch.rand(3)
        random.random()
        np.random.rand()
        raise RuntimeError("task failed")

    torch_state = torch.random.get_rng_state()
    python_state = random.getstate()
    numpy_state = np.random.get_state(legacy=False)["state"]["key"].copy()
    with pytest.raises(RuntimeError, match="task failed"), ema.ema_weights(model):
        _evaluation({"fail": CallTask(fail)}).run(
            model, 2, optimizers=[optimizer], training=_TRAINING
        )

    assert all(torch.equal(v, weights[k]) for k, v in model.state_dict().items())
    assert torch.equal(torch.random.get_rng_state(), torch_state)
    assert random.getstate() == python_state
    assert np.array_equal(
        np.random.get_state(legacy=False)["state"]["key"], numpy_state
    )
    assert all(m.training for m in model.modules())


def test_an_evaluation_with_the_helper_equals_an_offline_evaluate() -> None:
    model, optimizer = _trained()
    model.train()
    tasks = builtin_tasks()
    evaluation = _evaluation(tasks, sampler=sampler(), batch_size=4)

    evaluation.run(model, 4, optimizers=[optimizer], training=_TRAINING)

    model.eval()
    for label, task in tasks.items():
        generator = torch.Generator().manual_seed(derive_seed("evaluation", 5, label))
        offline = evaluate(
            model,
            task,
            generator=generator,
            sampler=sampler() if label == "uncond" else None,
            batch_size=4,
        )
        result = evaluation.latest[label]
        assert result.metrics == offline.metrics, label
        assert result.per_example == offline.per_example, label


# --- the tripwire ---------------------------------------------------------------


def _first(model: nn.Module) -> Tensor:
    return next(model.parameters())


def _add_hook(m: nn.Module) -> None:
    m.register_forward_hook(lambda *args: None)


def _set_dtype(m: nn.Module) -> None:
    torch.set_default_dtype(torch.float64)


def _set_precision(m: nn.Module) -> None:
    torch.set_float32_matmul_precision("medium")


def _replace_grad(m: nn.Module) -> None:
    p = _first(m)
    assert p.grad is not None
    p.grad = p.grad.clone()


def _write_grad(m: nn.Module) -> None:
    p = _first(m)
    assert p.grad is not None
    p.grad.zero_()


def _toggle_requires_grad(m: nn.Module) -> None:
    _first(m).requires_grad_(False)


def _write_parameter(m: nn.Module) -> None:
    _first(m).add_(1.0)


def _replace_parameter(m: nn.Module) -> None:
    linear = next(x for x in m.modules() if isinstance(x, nn.Linear))
    linear.weight = nn.Parameter(linear.weight.detach().clone())


TRACKED = {
    "parameter written in place": (_write_parameter, "parameters:"),
    "parameter replaced": (_replace_parameter, "parameters:"),
    "requires_grad toggled": (_toggle_requires_grad, "parameters:"),
    "gradient written in place": (_write_grad, "parameters:"),
    "gradient replaced": (_replace_grad, "parameters:"),
    "forward hook left behind": (_add_hook, "hooks:"),
    "default dtype changed": (_set_dtype, "globals:default_dtype"),
    "matmul precision changed": (_set_precision, "globals:float32_matmul_precision"),
}


@pytest.mark.parametrize("case", list(TRACKED))
def test_the_tripwire_refuses_tracked_writes_and_replacements(case: str) -> None:
    action, part = TRACKED[case]
    model, optimizer = _trained()
    dtype = torch.get_default_dtype()
    precision = torch.get_float32_matmul_precision()
    try:
        with pytest.raises(EvaluationContractError, match=re.escape(part)):
            _evaluation({"bad": CallTask(action)}).run(
                model, 2, optimizers=[optimizer], training=_TRAINING
            )
    finally:
        torch.set_default_dtype(dtype)
        torch.set_float32_matmul_precision(precision)


def test_the_tripwire_refuses_a_write_to_the_optimizer_state() -> None:
    model, optimizer = _trained()

    def write(m: nn.Module) -> None:
        state = optimizer.state[_first(m)]
        state["exp_avg"].mul_(2.0)

    with pytest.raises(EvaluationContractError, match="optimizer"):
        _evaluation({"bad": CallTask(write)}).run(
            model, 2, optimizers=[optimizer], training=_TRAINING
        )


class _WithBuffer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(2, 2)
        self.cache: Tensor
        self.register_buffer("cache", torch.zeros(3), persistent=False)


@pytest.mark.parametrize("replace", [False, True])
def test_the_tripwire_refuses_a_buffer_written_or_replaced(replace: bool) -> None:
    model = _WithBuffer()

    def write(m: nn.Module) -> None:
        if replace:
            m.cache = torch.ones(3)
        else:
            m.get_buffer("cache").add_(1.0)

    with pytest.raises(EvaluationContractError, match="buffers:cache"):
        _evaluation({"bad": CallTask(write)}).run(
            model, 2, optimizers=[], training=_TRAINING
        )


def test_the_tripwire_accepts_a_task_that_keeps_the_contract() -> None:
    model, optimizer = _trained()
    weights = {k: v.clone() for k, v in model.state_dict().items()}
    evaluation = _evaluation(all_tasks(), sampler=sampler(), batch_size=4)

    evaluation.run(model, 2, optimizers=[optimizer], training=_TRAINING)

    assert all(torch.equal(v, weights[k]) for k, v in model.state_dict().items())


def test_the_tripwire_refuses_an_in_place_operation_that_keeps_the_values() -> None:
    # A false refusal, documented: an in-place operation advances the
    # tensor's version counter even when it leaves every value as it was.
    model, optimizer = _trained()

    def identity(m: nn.Module) -> None:
        _first(m).mul_(1.0)

    with pytest.raises(EvaluationContractError, match="parameters:"):
        _evaluation({"same": CallTask(identity)}).run(
            model, 2, optimizers=[optimizer], training=_TRAINING
        )


def _write_through_data(m: nn.Module) -> None:
    _first(m).data.add_(1.0)


def _swap_hooks(m: nn.Module) -> None:
    hooks = m._forward_hooks
    for key in list(hooks):
        hooks[key] = lambda *args: None


def _change_learning_rate(m: nn.Module, optimizer: torch.optim.Optimizer) -> None:
    optimizer.param_groups[0]["lr"] = 123.0


def _set_attribute(m: nn.Module) -> None:
    m.__dict__["cached_value"] = 1


def test_the_tripwire_does_not_see_untracked_changes() -> None:
    # Documented limits: writes through .data, hooks replaced by as many
    # others, the optimizer's scalar settings and Python attributes are not
    # tracked, so these changes pass the tripwire (and change the training).
    model, optimizer = _trained()
    model.register_forward_hook(lambda *args: None)
    before = _first(model).clone()
    lr = optimizer.param_groups[0]["lr"]

    def act(m: nn.Module) -> None:
        _write_through_data(m)
        _swap_hooks(m)
        _change_learning_rate(m, optimizer)
        _set_attribute(m)

    _evaluation({"untracked": CallTask(act)}).run(
        model, 2, optimizers=[optimizer], training=_TRAINING
    )

    assert not torch.equal(_first(model), before)
    assert optimizer.param_groups[0]["lr"] != lr
    assert model.__dict__["cached_value"] == 1


def test_the_tripwire_does_not_run_when_a_task_raises() -> None:
    model, optimizer = _trained()

    def change_then_fail(m: nn.Module) -> None:
        _write_parameter(m)
        raise KeyError("first failure")

    with pytest.raises(KeyError, match="first failure"):
        _evaluation({"bad": CallTask(change_then_fail)}).run(
            model, 2, optimizers=[optimizer], training=_TRAINING
        )


def test_isolated_restores_without_a_task() -> None:
    model = tiny_mdlm()
    model.train()
    state = torch.random.get_rng_state()
    with isolated(model):
        assert not model.training
        torch.rand(4)
    assert model.training
    assert torch.equal(torch.random.get_rng_state(), state)


# --- the ported networks --------------------------------------------------------


def _ports() -> dict[str, Any]:
    from dlmkit.models import (
        DiffusionLanguageModel,
        dream_config,
        llada_config,
        nemotron_diffusion_config,
    )
    from tests.models.ports.test_nemotron_diffusion import _config as nemotron
    from tests.models.ports.test_ports import _dream, _llada

    return {
        "llada": lambda: DiffusionLanguageModel(llada_config(network=_llada())),
        "dream": lambda: DiffusionLanguageModel(dream_config(network=_dream())),
        "nemotron": lambda: DiffusionLanguageModel(
            nemotron_diffusion_config(network=nemotron())
        ),
    }


@pytest.mark.parametrize("port", ["llada", "dream", "nemotron"])
def test_the_ported_networks_pass_the_tripwire(port: str) -> None:
    torch.manual_seed(0)
    model = _ports()[port]()
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ids = torch.randint(0, 60, (2, 8), generator=torch.Generator().manual_seed(0))
    model(input_ids=ids, generator=torch.Generator().manual_seed(1)).loss.backward()
    optimizer.step()
    weights = {k: v.clone() for k, v in model.state_dict().items()}
    tasks = {
        "heldout": HeldOutBatchOneLoss(ids.tolist(), num_replicates=1),
        "uncond": UnconditionalGeneration(num_samples=2, seq_len=8),
    }
    evaluation = _evaluation(tasks, sampler=sampler())

    evaluation.run(model, 2, optimizers=[optimizer], training=_TRAINING)

    assert all(torch.equal(v, weights[k]) for k, v in model.state_dict().items())
    assert all(m.training for m in model.modules())


# --- records ----------------------------------------------------------------------


def _record(directory: Path, label: str, step: int) -> Path:
    path = directory / label / f"step-{step:09d}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{}")
    return path


def test_a_fresh_run_fails_on_existing_records(tmp_path: Path) -> None:
    path = _record(tmp_path, "bound", 4)
    with pytest.raises(FileExistsError) as raised:
        prepare_records(tmp_path, 0)
    message = str(raised.value)
    assert str(path) in message
    assert "another output_dir" in message
    assert path.exists()


def test_a_fresh_run_fails_on_a_record_of_step_zero(tmp_path: Path) -> None:
    path = _record(tmp_path, "bound", 0)
    with pytest.raises(FileExistsError, match=re.escape(str(path))):
        prepare_records(tmp_path, 0)


def test_a_resumed_run_fails_on_records_later_than_its_step(tmp_path: Path) -> None:
    kept = [_record(tmp_path, "bound", 2), _record(tmp_path, "bound", 4)]
    later = [_record(tmp_path, "bound", 6), _record(tmp_path, "heldout", 8)]
    with pytest.raises(FileExistsError) as raised:
        prepare_records(tmp_path, 4)
    message = str(raised.value)
    assert all(str(p) in message for p in later)
    assert not any(str(p) in message for p in kept)
    assert "move" in message
    # Nothing is moved or removed.
    assert all(p.exists() for p in kept + later)
    # Once the later records are gone, the run resumes.
    for p in later:
        p.unlink()
    prepare_records(tmp_path, 4)


def test_preparing_removes_only_this_names_stale_temporaries(tmp_path: Path) -> None:
    own = tmp_path / "run"
    other = tmp_path / "other"
    stale = own / "bound" / ".step-000000002.json.0123abcd.tmp"
    foreign = other / "bound" / ".step-000000002.json.0123abcd.tmp"
    unrelated = own / "bound" / "notes.txt"
    for path in (stale, foreign, unrelated):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("partial")
    prepare_records(own, 0)
    assert not stale.exists()
    assert foreign.exists()
    assert unrelated.exists()


def test_a_record_is_published_without_overwriting(tmp_path: Path) -> None:
    path = tmp_path / "bound" / "step-000000002.json"
    write_record(path, '{"a": 1}')
    assert json.loads(path.read_text()) == {"a": 1}
    with pytest.raises(FileExistsError):
        write_record(path, '{"a": 2}')
    assert json.loads(path.read_text()) == {"a": 1}
    # No temporary file is left, after success or failure.
    assert sorted(p.name for p in path.parent.iterdir()) == [path.name]


def test_the_run_writes_one_record_per_label_and_keeps_the_latest(
    tmp_path: Path,
) -> None:
    model, optimizer = _trained()
    evaluation = _evaluation(
        {"value": GlobalRandomTask(), "nonfinite": NonFiniteTask()},
        output_dir=tmp_path,
    )
    evaluation.start(0)
    metrics = evaluation.run(model, 2, optimizers=[optimizer], training=_TRAINING)
    evaluation.run(model, 4, optimizers=[optimizer], training=_TRAINING)

    assert set(metrics) == {
        "eval/value/value_mean",
        "eval/nonfinite/inf",
        "eval/nonfinite/nan",
    }
    assert metrics["eval/nonfinite/inf"] == math.inf
    assert math.isnan(metrics["eval/nonfinite/nan"])
    files = sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*"))
    assert files == [
        "run",
        "run/nonfinite",
        "run/nonfinite/step-000000002.json",
        "run/nonfinite/step-000000004.json",
        "run/value",
        "run/value/step-000000002.json",
        "run/value/step-000000004.json",
    ]
    record = json.loads((tmp_path / "run/nonfinite/step-000000004.json").read_text())
    assert record["metrics"] == {"inf": "inf", "nan": "nan"}
    training = record["conditions"]["training"]
    assert training["name"] == "run"
    assert training["label"] == "nonfinite"
    assert training["global_step"] == 4
    assert training["every_n_steps"] == 2
    assert training["seed"] == 5
    assert training["task_seed"] == derive_seed("evaluation", 5, "nonfinite")
    assert training["autocast"] is False
    assert training["model_mode"] == "eval"
    assert "final" not in training
    assert isinstance(training["seconds"], float)
    # Only the latest result of each label is kept in memory.
    assert evaluation.latest_step == 4
    assert set(evaluation.latest) == {"value", "nonfinite"}
    assert evaluation.latest["value"].conditions["training"]["global_step"] == 4


def test_a_second_record_of_a_step_fails(tmp_path: Path) -> None:
    model, optimizer = _trained()
    evaluation = _evaluation({"value": GlobalRandomTask()}, output_dir=tmp_path)
    evaluation.start(0)
    evaluation.run(model, 2, optimizers=[optimizer], training=_TRAINING)
    with pytest.raises(FileExistsError):
        evaluation.run(model, 2, optimizers=[optimizer], training=_TRAINING)


def test_the_settings_of_the_latest_records_at_or_before_a_step(
    tmp_path: Path,
) -> None:
    model, optimizer = _trained()
    evaluation = _evaluation(
        {"value": GlobalRandomTask(), "other": GlobalRandomTask()},
        output_dir=tmp_path,
    )
    directory = tmp_path / "run"
    assert recorded_settings(directory, 4) is None
    evaluation.start(0)
    for step in (2, 4, 6):
        evaluation.run(model, step, optimizers=[optimizer], training=_TRAINING)
    expected = {
        "name": "run",
        "every_n_steps": 2,
        "seed": 5,
        "labels": ["other", "value"],
    }
    # The records of step 4 (later ones are ignored), or of step 2 before it.
    assert recorded_settings(directory, 5) == expected
    assert recorded_settings(directory, 3) == expected
    assert recorded_settings(directory, 1) is None
    evaluation.check_settings(expected, source="the records")
    with pytest.raises(ValueError, match=r"from the records whose seed differ"):
        evaluation.check_settings({**expected, "seed": 6}, source="the records")


# --- the schedule and the arguments -------------------------------------------------


def test_the_schedule() -> None:
    evaluation = _evaluation({"value": GlobalRandomTask()}, every_n_steps=3)
    due = [s for s in range(1, 11) if evaluation.is_due(s, max_steps=10)]
    assert due == [3, 6, 9, 10]
    assert [s for s in range(1, 11) if evaluation.is_due(s, max_steps=None)] == [
        3,
        6,
        9,
    ]
    no_final = _evaluation(
        {"value": GlobalRandomTask()}, every_n_steps=3, evaluate_final_step=False
    )
    assert [s for s in range(1, 11) if no_final.is_due(s, max_steps=10)] == [3, 6, 9]
    assert not evaluation.is_due(0, max_steps=10)


@pytest.mark.parametrize(
    ("options", "error", "match"),
    [
        ({"every_n_steps": 0}, ValueError, "every_n_steps"),
        ({"every_n_steps": True}, ValueError, "every_n_steps"),
        ({"every_n_steps": 1.5}, ValueError, "every_n_steps"),
        ({"batch_size": 0}, ValueError, "batch_size"),
        ({"seed": "5"}, TypeError, "seed"),
        ({"seed": None}, TypeError, "seed"),
        ({"name": ""}, ValueError, "name"),
        ({"name": "a/b"}, ValueError, "name"),
        ({"name": ".."}, ValueError, "name"),
        ({"sampler": sampler()}, ValueError, "no task generates"),
        ({"pad_token_id": 0}, ValueError, "no task generates"),
    ],
)
def test_invalid_arguments_are_refused(
    options: dict[str, Any], error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        _evaluation({"value": GlobalRandomTask()}, **options)


def test_invalid_tasks_are_refused() -> None:
    with pytest.raises(ValueError, match="at least one task"):
        _evaluation({})
    with pytest.raises(ValueError, match="label"):
        _evaluation({"a b": GlobalRandomTask()})
    with pytest.raises(ValueError, match="label"):
        _evaluation({".": GlobalRandomTask()})
    with pytest.raises(TypeError, match="neither"):
        _evaluation({"value": object()})
    with pytest.raises(ValueError, match="needs a sampler"):
        _evaluation({"uncond": UnconditionalGeneration(num_samples=2, seq_len=8)})


def test_names_and_labels_are_unique_across_evaluations() -> None:
    first = _evaluation({"value": GlobalRandomTask()}, name="a")
    same_name = _evaluation({"other": GlobalRandomTask()}, name="a")
    same_label = _evaluation({"value": GlobalRandomTask()}, name="b")
    distinct = _evaluation({"other": GlobalRandomTask()}, name="b")
    check_unique([first, distinct])
    with pytest.raises(ValueError, match="name 'a'"):
        check_unique([first, same_name])
    with pytest.raises(ValueError, match="label 'value'"):
        check_unique([first, same_label])
