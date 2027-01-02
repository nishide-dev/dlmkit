"""The training problems that experiments/rl_countdown/ takes from a file, and
its training and resuming with a LoRA adapter on a tiny random LLaDA. CPU
only; nothing published is read."""

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("accelerate")
pytest.importorskip("datasets")

import pyarrow
import pyarrow.parquet
import torch
from datasets import Dataset
from safetensors.torch import load_file
from transformers import TrainerCallback

from tests.support import rollouts
from tests.support.comparisons import assert_same

SCRIPT = Path(__file__).resolve().parents[3] / "experiments/rl_countdown/run.py"
TINY: dict[str, Any] = {
    "use_cpu": True,
    "bf16": False,
    "max_completion_length": 32,
    "disable_tqdm": True,
}


@pytest.fixture(scope="module")
def run() -> Any:
    spec = importlib.util.spec_from_file_location("rl_countdown_run_peft", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_training_rows(run: Any, tmp_path: Path) -> None:
    problems: list[dict[str, Any]] = [
        {"target": i, "nums": [i, i + 1, i + 2] + [1] * (i % 2)} for i in range(1, 41)
    ]
    path = tmp_path / "train.parquet"
    pyarrow.parquet.write_table(pyarrow.Table.from_pylist(problems), path)
    three = [row for row in problems if len(row["nums"]) == 3]
    expected = Dataset.from_list(three).shuffle(seed=42).to_list()[:15]
    tested = expected[3]
    rows, counts = run.tasks.training_rows(
        path,
        count_of_numbers=3,
        shuffle_seed=42,
        held_out=5,
        excluded={run.tasks.problem_key(tested["nums"][::-1], tested["target"])},
    )
    assert rows.to_list() == expected[:3] + expected[4:]
    assert counts == {
        "file": 40,
        "with_count_of_numbers": 20,
        "without_held_out": 15,
        "in_the_test_file": 1,
        "used": 14,
    }


def _build(run: Any, directory: Path, completions: Path) -> Any:
    rows = Dataset.from_list(
        [{"target": i, "nums": [i, i + 1, i + 2]} for i in range(1, 17)]
    )
    return run.build_trainer(
        rollouts.model(max_sequence_length=256),
        rollouts.tokenizer(),
        run.tasks.prompts(rows),
        rollouts=2,
        save_rollouts=1,
        output=directory,
        completions=completions,
        **TINY,
    )


class _Stop(TrainerCallback):
    """An error at the beginning of one optimizer step."""

    def __init__(self, step: int, error: BaseException) -> None:
        self.step = step
        self.error = error

    def on_step_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if state.global_step == self.step:
            raise self.error


def _attempt(run: Any, directory: Path, stop: _Stop | None = None) -> None:
    def build(completions: Path) -> Any:
        trainer = _build(run, directory, completions)
        if stop is not None:
            trainer.add_callback(stop)
        return trainer

    run.attempt(directory, build, {"commit": "c"})


def _lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


@pytest.fixture(scope="module")
def whole(run: Any, tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("rl") / "whole"
    _attempt(run, directory)
    return directory


def test_a_whole_run(run: Any, whole: Path) -> None:
    record = run.read(whole / "training.json")
    assert (record["steps"], record["attempts"], record["commit"]) == (24, 1, "c")
    assert run.read(whole / "attempt-1.json") == {
        "commit": "c",
        "resumed_from": None,
        "ended": "complete",
    }
    # Two rollouts of eight micro-batches of six completions of one problem.
    lines = [json.loads(line) for line in _lines(whole / "completions-1.jsonl")]
    assert len(lines) == 96
    assert set(lines[0]) == {"numbers", "target", "reward", "tokens", "text"}
    problems = [line["target"] for line in lines]
    assert problems == [value for value in problems[::6] for _ in range(6)]
    assert len(set(problems)) == 16
    assert record["adapter"] == run.hashes(whole / "checkpoint-24")
    assert "adapter_model.safetensors" in record["adapter"]
    with pytest.raises(SystemExit, match="complete"):
        _attempt(run, whole)


@pytest.mark.parametrize("step", [5, 17])
def test_a_stopped_run_continues_from_its_last_checkpoint(
    run: Any, tmp_path: Path, whole: Path, step: int
) -> None:
    """Stopped in the first rollout, the run starts again; stopped in the
    second, it makes the second again. The adapter is that of a run that was
    not stopped."""
    directory = tmp_path / "stopped"
    with pytest.raises(OSError, match="stop"):
        _attempt(run, directory, _Stop(step, OSError("stop")))
    _attempt(run, directory)
    resumed = None if step < 12 else "checkpoint-12"
    assert [run.read(path) for path in run.attempts(directory)] == [
        {"commit": "c", "resumed_from": None, "ended": "OSError"},
        {"commit": "c", "resumed_from": resumed, "ended": "complete"},
    ]
    expected = _lines(whole / "completions-1.jsonl")[0 if step < 12 else 48 :]
    assert _lines(directory / "completions-2.jsonl") == expected
    last = "checkpoint-24/adapter_model.safetensors"
    values = load_file(whole / last)
    given = load_file(directory / last)
    assert values.keys() == given.keys()
    for name, value in values.items():
        assert_same(given[name], value, name)


def test_a_run_stopped_after_its_last_checkpoint_is_finished(
    run: Any, tmp_path: Path, whole: Path
) -> None:
    class End(TrainerCallback):
        def on_train_end(self, args: Any, state: Any, control: Any, **k: Any) -> None:
            raise OSError("stop")

    directory = tmp_path / "stopped"

    def build(completions: Path) -> Any:
        trainer = _build(run, directory, completions)
        trainer.add_callback(End())
        return trainer

    with pytest.raises(OSError, match="stop"):
        run.attempt(directory, build, {"commit": "c"})
    _attempt(run, directory)
    record = run.read(directory / "training.json")
    assert (record["steps"], record["attempts"]) == (24, 2)
    name = "adapter_model.safetensors"
    assert record["adapter"][name] == run.read(whole / "training.json")["adapter"][name]
    assert not (directory / "completions-2.jsonl").exists()


def test_an_unfinished_checkpoint_is_not_used(run: Any, tmp_path: Path) -> None:
    for name in ("checkpoint-96", "checkpoint-48", "checkpoint-144"):
        (tmp_path / name).mkdir()
    assert run.last_checkpoint(tmp_path) is None
    for name in ("checkpoint-96", "checkpoint-48"):
        (tmp_path / name / "trainer_state.json").write_text("{}")
    assert run.last_checkpoint(tmp_path) == tmp_path / "checkpoint-96"


def test_a_run_is_not_continued_after_a_loss_that_is_not_finite_or_elsewhere(
    run: Any, tmp_path: Path
) -> None:
    directory = tmp_path / "failed"
    with pytest.raises(FloatingPointError):
        _attempt(run, directory, _Stop(3, FloatingPointError("nan")))
    assert run.read(directory / "attempt-1.json")["ended"] == run.NOT_FINITE
    with pytest.raises(SystemExit, match="not finite"):
        _attempt(run, directory)
    other = tmp_path / "other"
    run.write(
        other / "attempt-1.json", {"commit": "d", "resumed_from": None, "ended": None}
    )
    with pytest.raises(SystemExit, match="another commit"):
        _attempt(run, other)


class _Replaced(TrainerCallback):
    """A layer computed by something else from one optimizer step on."""

    def on_step_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
        if state.global_step == 23:
            layer = next(
                m
                for m in kwargs["model"].modules()
                if isinstance(m, torch.nn.Embedding)
            )
            own = layer.forward

            def forward(x: torch.Tensor) -> torch.Tensor:
                return own(x)

            forward.__module__ = "hub_kernel.layers"
            layer.forward = forward


def test_a_replaced_layer_at_the_last_step_leaves_nothing_to_finish_from(
    run: Any, tmp_path: Path
) -> None:
    directory = tmp_path / "replaced"

    def build(completions: Path) -> Any:
        trainer = _build(run, directory, completions)
        trainer.add_callback(_Replaced())
        return trainer

    for _ in range(2):
        with pytest.raises(ValueError, match="computed by hub_kernel"):
            run.attempt(directory, build, {"commit": "c"})
        assert run.last_checkpoint(directory) == directory / "checkpoint-12"
        assert not (directory / "checkpoint-24").exists()
        assert not (directory / "training.json").exists()


def test_two_starts_without_a_new_checkpoint_end_the_run(
    run: Any, tmp_path: Path
) -> None:
    directory = tmp_path / "stuck"
    with pytest.raises(OSError, match="stop"):
        _attempt(run, directory, _Stop(5, OSError("stop")))
    # This start writes checkpoint-12, so that the count begins again.
    for _ in range(3):
        with pytest.raises(OSError, match="stop"):
            _attempt(run, directory, _Stop(14, OSError("stop")))
    with pytest.raises(SystemExit, match="not completed"):
        _attempt(run, directory)
    assert run.read(directory / "not-completed.json") == {
        "commit": "c",
        "last_checkpoint": "checkpoint-12",
    }
    assert len(run.attempts(directory)) == 4
    with pytest.raises(SystemExit, match="not completed"):
        _attempt(run, directory)


@pytest.mark.parametrize("number", [1, 2])
def test_a_stop_while_the_end_is_recorded_is_finished_by_the_next_call(
    run: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, number: int
) -> None:
    """Stopped at either of the two last writes, the run ends in records that
    are accepted as those of one completed run."""
    config = {**run.CONFIG["training"], "rollouts": 2, "save_rollouts": 1}
    monkeypatch.setitem(run.CONFIG, "training", config)
    header = {
        "pilot": False,
        "commit": "c",
        "config_sha256": run.sha256(SCRIPT.with_name("config.json")),
        "environment": run.required_environment(),
        "rows": {"used": 16},
    }
    write = run.write

    directory = tmp_path / "stopped"

    def build(completions: Path) -> Any:
        return _build(run, directory, completions)

    ends: list[str] = []

    def stopping(path: Path, record: Any, *, new: bool = True) -> None:
        last = path.name == "training.json" or record.get("ended") == run.COMPLETE
        ends.extend([path.name] if last else [])
        if last and len(ends) == number:
            raise KeyboardInterrupt
        write(path, record, new=new)

    with monkeypatch.context() as patch:
        patch.setattr(run, "write", stopping)
        with pytest.raises(KeyboardInterrupt):
            run.attempt(directory, build, header)
    assert len(ends) == number
    with pytest.raises(SystemExit, match="another commit"):
        run.attempt(directory, build, {**header, "commit": "d"})
    run.attempt(directory, build, header)
    record = run.training_record(directory)
    assert record["steps"] == 24
    assert run.completed_training(directory, header)[1] == record["adapter"]
    with pytest.raises(SystemExit, match="complete"):
        run.attempt(directory, build, header)
