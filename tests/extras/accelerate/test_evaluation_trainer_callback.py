"""EvaluationTrainerCallback: evaluation on a schedule during a run of
transformers' ``Trainer``.

Its presence leaves the training as it is; its numbers are those of an
offline ``evaluate`` on the same weights with the same seed; a resumed run
evaluates the steps of an uninterrupted one, once each, and refuses records
that a resumed run would contradict; ``Trainer`` saves a step's checkpoint
after the step's evaluation; the metrics go to ``state.log_history``, not to
``on_log``; and it refuses what it does not support (several processes, a
resumed run with an EMA, an EMA callback after it, duplicate names and
labels).
"""

import contextlib
import gc
import json
import math
import os
import random
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import transformers
from torch import Tensor
from torch.utils.data import Dataset
from transformers import (
    Trainer,
    TrainerCallback,
    TrainerControl,
    TrainerState,
    TrainingArguments,
)

from dlmkit.evaluation import (
    GenerationTask,
    ModelScoringTask,
    Task,
    TaskScores,
    evaluate,
)
from dlmkit.models import DiffusionLanguageModel
from dlmkit.training import (
    DiffusionLanguageModelCollator,
    EMATrainerCallback,
    EvaluationTrainerCallback,
    StepSeedCallback,
    derive_seed,
)
from dlmkit.training._trainer import _RUNS
from tests.support.training_evaluation import (
    NonFiniteTask,
    all_tasks,
    builtin_tasks,
    sampler,
    sequences,
    tiny_mdlm,
)

State = dict[str, Tensor]
SCRIPT = Path(__file__).with_name("evaluation_trainer_distributed_script.py")
TIMING = {"train_runtime", "train_samples_per_second", "train_steps_per_second"}
"""The entries of log_history that measure wall time."""


class Sequences(Dataset[dict[str, list[int]]]):
    """``count`` distinct sequences of twelve tokens."""

    def __init__(self, count: int) -> None:
        self.rows = sequences(count).tolist()

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return {"input_ids": self.rows[index]}

    def __len__(self) -> int:
        return len(self.rows)


class Snapshot(TrainerCallback):
    """Placed before the evaluation callback (after an EMA callback): keeps
    the weights that it evaluates at every optimizer step (the average with
    an EMA callback)."""

    def __init__(self, ema: EMATrainerCallback | None) -> None:
        self.ema = ema
        self.states: dict[int, State] = {}

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        model: torch.nn.Module | None = None,
        **kwargs: Any,
    ) -> None:
        assert model is not None
        if self.ema is None:
            self.states[state.global_step] = _clone(model)
        else:
            with self.ema.ema_weights(model):
                self.states[state.global_step] = _clone(model)


class Crash(TrainerCallback):
    """Raises at the end of optimizer step ``step``: placed after the
    evaluation callbacks, after the records of the step and before
    ``Trainer`` saves it."""

    def __init__(self, step: int) -> None:
        self.step = step

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        if state.global_step == self.step:
            raise RuntimeError(f"simulated crash at step {self.step}")


def _clone(model: torch.nn.Module | None) -> State:
    assert model is not None
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _equal(a: Mapping[str, Tensor], b: Mapping[str, Tensor]) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def _same_optimizer(a: dict[str, Any], b: dict[str, Any]) -> bool:
    if a["param_groups"] != b["param_groups"] or a["state"].keys() != b["state"].keys():
        return False
    return all(_equal(a["state"][k], b["state"][k]) for k in a["state"])


def _trainer(
    root: Path,
    callbacks: Sequence[TrainerCallback],
    model: DiffusionLanguageModel | None = None,
    *,
    count: int = 16,
    **options: Any,
) -> Trainer:
    values: dict[str, Any] = {
        "output_dir": str(root / "out"),
        "per_device_train_batch_size": 2,
        "learning_rate": 1e-2,
        "seed": 0,
        "use_cpu": True,
        "report_to": [],
        "save_strategy": "no",
        "logging_strategy": "steps",
        "logging_steps": 1,
        "disable_tqdm": True,
        "dataloader_num_workers": 0,
        **options,
    }
    return Trainer(
        model=tiny_mdlm(dropout=0.1) if model is None else model,
        args=TrainingArguments(**values),
        train_dataset=Sequences(count),
        data_collator=DiffusionLanguageModelCollator(pad_token_id=0),
        callbacks=list(callbacks),
    )


def _records(directory: Path) -> dict[tuple[int, str], dict[str, Any]]:
    """The records under ``directory`` (``<label>/step-<n>.json``), by step
    and label."""
    out = {}
    for path in directory.glob("*/step-*.json"):
        step = int(path.stem.removeprefix("step-"))
        out[(step, path.parent.name)] = json.loads(path.read_text())
    return out


def _evaluated(directory: Path) -> list[int]:
    return sorted({step for step, _ in _records(directory)})


def _evaluation_entries(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e for e in history if any(k.startswith("eval/") for k in e)]


def _training_entries(history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {k: v for k, v in e.items() if k not in TIMING}
        for e in history
        if not any(k.startswith("eval/") for k in e)
    ]


def _without_seconds(record: dict[str, Any]) -> dict[str, Any]:
    record["conditions"]["training"].pop("seconds")
    return record


def _without_seconds_and_config(record: dict[str, Any]) -> dict[str, Any]:
    record["conditions"]["model"].pop("config_sha256")
    return _without_seconds(record)


# --- 1. the training is the same with and without the callback -------------------


def _train_with(
    root: Path, *, with_evaluation: bool, step_seed: bool
) -> dict[str, Any]:
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)
    ema = EMATrainerCallback(decay=0.9)
    callbacks: list[TrainerCallback] = [StepSeedCallback()] if step_seed else []
    callbacks.append(ema)
    if with_evaluation:
        callbacks.append(
            EvaluationTrainerCallback(
                all_tasks(),
                name="run",
                every_n_steps=2,
                seed=5,
                sampler=sampler(),
                batch_size=4,
                ema=ema,
                output_dir=root / "records",
            )
        )
    trainer = _trainer(root, callbacks, max_steps=7, gradient_accumulation_steps=2)
    trainer.train()
    assert ema.average is not None
    assert trainer.optimizer is not None
    return {
        "weights": _clone(trainer.model),
        "ema": {k: v.clone() for k, v in ema.average.items()},
        "optimizer": trainer.optimizer.state_dict(),
        "torch": torch.random.get_rng_state(),
        "python": random.getstate(),
        "numpy": np.random.get_state(legacy=False)["state"]["key"].copy(),
        "training": _training_entries(trainer.state.log_history),
        "evaluation": [
            e["step"] for e in _evaluation_entries(trainer.state.log_history)
        ],
        "epoch": trainer.state.epoch,
    }


@pytest.mark.parametrize("step_seed", [True, False])
def test_the_callback_leaves_the_training_as_it_is(
    tmp_path: Path, step_seed: bool
) -> None:
    off = _train_with(tmp_path / "off", with_evaluation=False, step_seed=step_seed)
    on = _train_with(tmp_path / "on", with_evaluation=True, step_seed=step_seed)

    # Two epochs of four steps (the sampler drew two orders), two micro-batches
    # per step, dropout, an EMA and a task that draws from the global
    # generators.
    assert on["epoch"] == 1.75
    assert _evaluated(tmp_path / "on" / "records" / "run") == [2, 4, 6, 7]
    assert on["evaluation"] == [2, 4, 6, 7]
    assert off["evaluation"] == []
    assert _equal(off["weights"], on["weights"])
    assert _equal(off["ema"], on["ema"])
    assert _same_optimizer(off["optimizer"], on["optimizer"])
    assert torch.equal(off["torch"], on["torch"])
    assert off["python"] == on["python"]
    assert np.array_equal(off["numpy"], on["numpy"])
    assert len(off["training"]) == 8  # seven steps and the summary
    assert off["training"] == on["training"]


# --- 2. the numbers equal an offline evaluation -----------------------------------


def _offline(state: State, task: Task, label: str, seed: int) -> dict[str, Any]:
    model = tiny_mdlm(dropout=0.1)
    model.load_state_dict(state)
    model.eval()
    generator = torch.Generator().manual_seed(derive_seed("evaluation", seed, label))
    result = evaluate(
        model,
        task,
        generator=generator,
        sampler=sampler() if isinstance(task, GenerationTask) else None,
        batch_size=4,
    )
    return result.to_dict()


@pytest.mark.parametrize("with_ema", [True, False])
def test_the_numbers_equal_an_offline_evaluation(
    tmp_path: Path, with_ema: bool
) -> None:
    ema = EMATrainerCallback(decay=0.9) if with_ema else None
    snapshot = Snapshot(ema)
    tasks = all_tasks()
    evaluation = EvaluationTrainerCallback(
        tasks,
        name="run",
        every_n_steps=2,
        seed=5,
        sampler=sampler(),
        batch_size=4,
        ema=ema,
        output_dir=tmp_path / "records",
    )
    callbacks = [c for c in (StepSeedCallback(), ema, snapshot, evaluation) if c]
    _trainer(tmp_path, callbacks, max_steps=5, gradient_accumulation_steps=2).train()

    records = _records(tmp_path / "records" / "run")
    assert sorted(records) == [(s, label) for s in (2, 4, 5) for label in sorted(tasks)]
    for (step, label), record in records.items():
        offline = _offline(snapshot.states[step], tasks[label], label, 5)
        assert record["metrics"] == offline["metrics"], (step, label)
        assert record["per_example"] == offline["per_example"], (step, label)
        training = record["conditions"]["training"]
        assert training["weights"] == ("ema" if with_ema else "training")
        assert training["ema_decay"] == (0.9 if with_ema else None)
        assert training["precision"] == "fp32"
        assert training["autocast"] is False
        assert training["model_mode"] == "eval"
    # Only the latest result of each label is kept in memory.
    assert evaluation.latest_step == 5
    assert sorted(evaluation.latest) == sorted(tasks)


# --- 3. save and resume ------------------------------------------------------------


def _train_resumable(
    root: Path,
    *,
    resume: str | bool | None = None,
    crash: int | None = None,
    seed_b: int = 6,
    labels_b: tuple[str, ...] = ("bound_b",),
    step_seed: bool = True,
    max_steps: int = 7,
) -> tuple[Trainer, EvaluationTrainerCallback, EvaluationTrainerCallback]:
    first = EvaluationTrainerCallback(
        all_tasks(),
        name="a",
        every_n_steps=2,
        seed=5,
        sampler=sampler(),
        batch_size=4,
        output_dir=root / "records",
    )
    second = EvaluationTrainerCallback(
        {label: builtin_tasks()["bound"] for label in labels_b},
        name="b",
        every_n_steps=3,
        seed=seed_b,
        output_dir=root / "records",
    )
    callbacks: list[TrainerCallback] = [StepSeedCallback()] if step_seed else []
    callbacks += [first, second]
    if crash is not None:
        callbacks.append(Crash(crash))
    trainer = _trainer(
        root,
        callbacks,
        max_steps=max_steps,
        gradient_accumulation_steps=2,
        save_strategy="steps",
        save_steps=2,
    )
    trainer.train(resume_from_checkpoint=resume)
    return trainer, first, second


@pytest.mark.parametrize("step_seed", [True, False])
def test_a_resumed_run_evaluates_the_steps_of_an_uninterrupted_one(
    tmp_path: Path, step_seed: bool
) -> None:
    whole = tmp_path / "whole"
    whole_trainer, _, _ = _train_resumable(whole, step_seed=step_seed)

    broken = tmp_path / "broken"
    with pytest.raises(RuntimeError, match="simulated crash at step 6"):
        _train_resumable(broken, crash=6, step_seed=step_seed)
    # The crash came after the records of step 6, before its checkpoint.
    assert _evaluated(broken / "records" / "a") == [2, 4, 6]
    assert _evaluated(broken / "records" / "b") == [3, 6]
    assert sorted(p.name for p in (broken / "out").iterdir()) == [
        "checkpoint-2",
        "checkpoint-4",
    ]

    # The ordinary resume (the latest checkpoint in Trainer's output
    # directory, everything left in place): the records later than step 4
    # stop it, named; nothing is moved.
    later = sorted(
        str(p)
        for p in (broken / "records").glob("*/*/step-*.json")
        if int(p.stem.removeprefix("step-")) > 4
    )
    assert len(later) == 5
    with pytest.raises(FileExistsError) as raised:
        _train_resumable(broken, resume=True, step_seed=step_seed)
    # The first callback to begin names its own.
    assert all(path in str(raised.value) for path in later if "/records/a/" in path)
    assert len(list((broken / "records").glob("*/*/step-*.json"))) == 12 + 2

    # Moved aside by the user, the run resumes and evaluates steps 6 and 7.
    aside = tmp_path / "aside"
    aside.mkdir()
    for index, path in enumerate(later):
        shutil.move(path, aside / f"{index}.json")
    trainer, _, _ = _train_resumable(broken, resume=True, step_seed=step_seed)

    assert _equal(_clone(trainer.model), _clone(whole_trainer.model))
    for name in ("a", "b"):
        expected = _records(whole / "records" / name)
        actual = _records(broken / "records" / name)
        assert sorted(actual) == sorted(expected), name
        for key, record in expected.items():
            assert _without_seconds_and_config(actual[key]) == (
                _without_seconds_and_config(record)
            ), key
    # The configuration's hash can differ: it is the hash of the live
    # configuration, and save_pretrained (which Trainer calls when it saves)
    # can fill fields of it. Here the tiny model is built anew, so each
    # attempt's records before its first save have the hash of the unsaved
    # configuration: the resumed attempt first saves at step 6, after
    # evaluating it, as the uninterrupted run had not saved before step 2.
    hashes = {
        run: {
            key: r["conditions"]["model"]["config_sha256"]
            for key, r in _records(run / "records" / "a").items()
        }
        for run in (whole, broken)
    }
    assert hashes[broken][(6, "heldout")] == hashes[whole][(2, "heldout")]
    assert hashes[broken][(6, "heldout")] != hashes[whole][(6, "heldout")]
    assert hashes[broken][(7, "heldout")] == hashes[whole][(7, "heldout")]
    # log_history comes back from the checkpoint with the entries of steps
    # 2, 3 and 4; the resumed run adds those of 6 and 7 (one per callback).
    entries = _evaluation_entries(trainer.state.log_history)
    assert [e["step"] for e in entries] == [2, 3, 4, 6, 6, 7, 7]
    assert entries == _evaluation_entries(whole_trainer.state.log_history)


def test_a_resumed_run_with_other_settings_is_refused(tmp_path: Path) -> None:
    _train_resumable(tmp_path, max_steps=4)
    checkpoint = str(tmp_path / "out" / "checkpoint-4")
    with pytest.raises(ValueError, match=r"'b' .*seed"):
        _train_resumable(tmp_path, resume=checkpoint, seed_b=7)
    with pytest.raises(ValueError, match=r"'b' .*labels"):
        _train_resumable(tmp_path, resume=checkpoint, labels_b=("bound_b", "extra"))
    # Without a record at or before the checkpoint's step, nothing is checked.
    for path in (tmp_path / "records" / "b").glob("*/step-*.json"):
        path.unlink()
    _train_resumable(tmp_path, resume=checkpoint, seed_b=7)
    assert _evaluated(tmp_path / "records" / "b") == [6, 7]


def test_a_checkpoint_saved_without_the_callback_resumes(tmp_path: Path) -> None:
    _trainer(tmp_path, [], max_steps=2, save_strategy="steps", save_steps=2).train()
    evaluation = EvaluationTrainerCallback(
        {"bound": builtin_tasks()["bound"]},
        name="late",
        every_n_steps=2,
        seed=0,
        output_dir=tmp_path / "records",
    )
    _trainer(tmp_path, [evaluation], max_steps=4).train(
        resume_from_checkpoint=str(tmp_path / "out" / "checkpoint-2")
    )
    assert _evaluated(tmp_path / "records" / "late") == [4]


class SaveOrder(TrainerCallback):
    """Listed before the evaluation callback: at the end of each step, whether
    the step's checkpoint exists yet; when it is saved, whether the step's
    record exists and is in the checkpoint's log_history."""

    def __init__(self, records: Path, output: Path) -> None:
        self.records = records
        self.output = output
        self.at_step_end: dict[int, bool] = {}
        self.at_save: dict[int, tuple[bool, bool]] = {}

    def on_step_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        step = state.global_step
        self.at_step_end[step] = (self.output / f"checkpoint-{step}").exists()

    def on_save(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        step = state.global_step
        record = self.records / "bound" / f"step-{step:09d}.json"
        saved = json.loads(
            (self.output / f"checkpoint-{step}" / "trainer_state.json").read_text()
        )
        logged = any(
            e.get("step") == step and "eval/bound/nelbo" in e
            for e in saved["log_history"]
        )
        self.at_save[step] = (record.exists(), logged)


@pytest.mark.parametrize("accumulate", [1, 2])
def test_trainer_saves_a_step_after_its_evaluation(
    tmp_path: Path, accumulate: int
) -> None:
    order = SaveOrder(tmp_path / "records" / "run", tmp_path / "out")
    evaluation = EvaluationTrainerCallback(
        {"bound": builtin_tasks()["bound"]},
        name="run",
        every_n_steps=2,
        seed=0,
        output_dir=tmp_path / "records",
    )
    _trainer(
        tmp_path,
        [order, evaluation],
        max_steps=5,
        gradient_accumulation_steps=accumulate,
        save_strategy="steps",
        save_steps=2,
    ).train()
    # Saved at steps 2, 4 and 5 (the last), each after every callback's
    # on_step_end of that step, so after the evaluation of the step even
    # though the callback that sees it is listed first.
    assert order.at_step_end == {1: False, 2: False, 3: False, 4: False, 5: False}
    assert order.at_save == {2: (True, True), 4: (True, True), 5: (True, True)}


def test_a_fresh_run_refuses_existing_records(tmp_path: Path) -> None:
    def train() -> None:
        evaluation = EvaluationTrainerCallback(
            {"bound": builtin_tasks()["bound"]},
            name="run",
            every_n_steps=1,
            seed=0,
            output_dir=tmp_path / "records",
        )
        _trainer(tmp_path, [evaluation], max_steps=1).train()

    train()
    with pytest.raises(FileExistsError, match=r"step-000000001\.json"):
        train()


# --- 4. refused: an EMA with a resumed run, an EMA after the callback --------------


def test_a_resumed_run_with_an_ema_is_refused(tmp_path: Path) -> None:
    _trainer(tmp_path, [], max_steps=2, save_strategy="steps", save_steps=2).train()
    checkpoint = str(tmp_path / "out" / "checkpoint-2")

    def resume(order: str) -> None:
        ema = EMATrainerCallback(decay=0.9)
        evaluation = EvaluationTrainerCallback(
            {"bound": builtin_tasks()["bound"]},
            name="run",
            every_n_steps=1,
            seed=0,
            ema=ema,
        )
        callbacks = (
            [evaluation, ema] if order == "evaluation first" else [ema, evaluation]
        )
        _trainer(tmp_path, callbacks, max_steps=3).train(
            resume_from_checkpoint=checkpoint
        )

    # Whichever begins first refuses.
    with pytest.raises(ValueError, match=r"EvaluationTrainerCallback.*average"):
        resume("evaluation first")
    with pytest.raises(ValueError, match="moving average is not saved"):
        resume("ema first")


def _ema_evaluation(ema: EMATrainerCallback) -> EvaluationTrainerCallback:
    return EvaluationTrainerCallback(
        {"bound": builtin_tasks()["bound"]},
        name="run",
        every_n_steps=1,
        seed=0,
        batch_size=4,
        ema=ema,
    )


def test_an_ema_callback_after_the_evaluation_callback_is_refused(
    tmp_path: Path,
) -> None:
    ema = EMATrainerCallback(decay=0.9)
    evaluation = _ema_evaluation(ema)
    trainer = _trainer(tmp_path, [evaluation, ema], max_steps=1)
    with pytest.raises(
        ValueError, match="not among the trainer's callbacks, or it comes after"
    ):
        trainer.train()
    # Refused when training begins, before any step.
    assert trainer.state.global_step == 0
    assert evaluation.latest_step is None


def test_an_ema_callback_not_among_the_callbacks_is_refused(tmp_path: Path) -> None:
    with pytest.raises(
        ValueError, match="not among the trainer's callbacks, or it comes after"
    ):
        _trainer(tmp_path, [_ema_evaluation(EMATrainerCallback())], max_steps=1).train()


def test_an_ema_started_in_an_earlier_run_is_refused(tmp_path: Path) -> None:
    # An average from a one-step run, at the same step number as the next
    # one-step run, which does not register it.
    ema = EMATrainerCallback(decay=0.9)
    _trainer(tmp_path, [ema], max_steps=1).train()
    assert ema.average is not None
    evaluation = _ema_evaluation(ema)
    trainer = _trainer(tmp_path, [evaluation], max_steps=1)
    with pytest.raises(
        ValueError, match="not among the trainer's callbacks, or it comes after"
    ):
        trainer.train()
    assert trainer.state.global_step == 0
    assert evaluation.latest_step is None
    # Registered after the callback in a later run, it is refused too.
    with pytest.raises(
        ValueError, match="not among the trainer's callbacks, or it comes after"
    ):
        _trainer(tmp_path, [_ema_evaluation(ema), ema], max_steps=1).train()


class TrainAnother(TrainerCallback):
    """At the start of step ``step``, trains a second Trainer with ``ema``,
    which takes the average over for that run."""

    def __init__(self, root: Path, ema: EMATrainerCallback, step: int) -> None:
        self.root = root
        self.ema = ema
        self.step = step

    def on_step_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        if state.global_step == self.step - 1:
            _trainer(self.root, [self.ema], max_steps=1).train()


def test_an_average_taken_over_by_another_run_is_refused(tmp_path: Path) -> None:
    ema = EMATrainerCallback(decay=0.9)
    evaluation = EvaluationTrainerCallback(
        {"bound": builtin_tasks()["bound"]},
        name="run",
        every_n_steps=2,
        seed=0,
        ema=ema,
        output_dir=tmp_path / "records",
    )
    other = TrainAnother(tmp_path / "other", ema, step=2)
    trainer = _trainer(tmp_path, [ema, other, evaluation], max_steps=3)
    with pytest.raises(ValueError, match="another run"):
        trainer.train()
    # Refused at the evaluation of step 2, before anything was recorded.
    assert trainer.state.global_step == 2
    assert evaluation.latest_step is None
    assert list((tmp_path / "records").glob("*/*/step-*.json")) == []


def test_an_ema_listed_first_is_evaluated_in_every_run(tmp_path: Path) -> None:
    ema = EMATrainerCallback(decay=0.9)
    snapshot = Snapshot(ema)
    evaluation = _ema_evaluation(ema)
    trainer = _trainer(tmp_path, [ema, snapshot, evaluation], max_steps=1)
    # The same Trainer trained twice: each train is a new run, from step 0.
    for _ in range(2):
        trainer.train()
        assert evaluation.latest_step == 1
        offline = _offline(snapshot.states[1], builtin_tasks()["bound"], "bound", 0)
        assert evaluation.latest["bound"].metrics == offline["metrics"]
        assert ema.average is not None


# --- 5. the schedule and the log ---------------------------------------------------


def _steps_evaluated(
    tmp_path: Path, *, evaluate_final_step: bool = True, **options: Any
) -> list[int]:
    evaluation = EvaluationTrainerCallback(
        {"bound": builtin_tasks()["bound"]},
        name="run",
        every_n_steps=3,
        seed=0,
        evaluate_final_step=evaluate_final_step,
        output_dir=tmp_path / "records",
    )
    trainer = _trainer(tmp_path, [evaluation], count=10, **options)
    trainer.train()
    steps = [e["step"] for e in _evaluation_entries(trainer.state.log_history)]
    assert steps == _evaluated(tmp_path / "records" / "run")
    return steps


def test_the_last_step_is_evaluated_when_max_steps_is_reached(tmp_path: Path) -> None:
    assert _steps_evaluated(tmp_path, max_steps=7) == [3, 6, 7]


def test_a_last_step_on_the_schedule_is_evaluated_once(tmp_path: Path) -> None:
    # Step 6 is both scheduled and the last: one record, no second write.
    assert _steps_evaluated(tmp_path, max_steps=6) == [3, 6]
    assert len(list((tmp_path / "records" / "run").glob("*/step-000000006.json"))) == 1


def test_the_last_step_is_not_evaluated_when_asked_not_to(tmp_path: Path) -> None:
    steps = _steps_evaluated(tmp_path, max_steps=7, evaluate_final_step=False)
    assert steps == [3, 6]


def test_a_run_bounded_by_epochs_is_not_evaluated_at_its_end(tmp_path: Path) -> None:
    # Five batches per epoch, two epochs: ten steps; only the scheduled ones.
    assert _steps_evaluated(tmp_path, num_train_epochs=2) == [3, 6, 9]


class LogsSeen(TrainerCallback):
    """Every dictionary that ``on_log`` receives (what ``report_to``
    integrations receive)."""

    def __init__(self) -> None:
        self.logs: list[dict[str, float]] = []

    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs: dict[str, float] | None = None,
        **kwargs: Any,
    ) -> None:
        assert logs is not None
        self.logs.append(dict(logs))


def test_the_metrics_go_to_log_history_and_checkpoints_not_to_on_log(
    tmp_path: Path,
) -> None:
    tasks = {"bound": builtin_tasks()["bound"], "nonfinite": NonFiniteTask()}
    evaluation = EvaluationTrainerCallback(
        tasks, name="run", every_n_steps=2, seed=0, output_dir=tmp_path / "records"
    )
    seen = LogsSeen()
    trainer = _trainer(
        tmp_path,
        [evaluation, seen],
        count=10,
        max_steps=5,
        logging_steps=4,
        save_strategy="steps",
        save_steps=4,
    )
    trainer.train()

    entries = _evaluation_entries(trainer.state.log_history)
    assert [e["step"] for e in entries] == [2, 4, 5]
    names = {
        f"eval/{label}/{metric}"
        for label, result in evaluation.latest.items()
        for metric in result.metrics
    }
    assert {"eval/bound/nelbo", "eval/nonfinite/inf", "eval/nonfinite/nan"} <= names
    assert all(set(e) == names | {"step"} for e in entries)
    assert all(e["eval/nonfinite/inf"] == math.inf for e in entries)
    assert all(math.isnan(e["eval/nonfinite/nan"]) for e in entries)
    # on_log (and so report_to) receives Trainer's own logs only.
    assert seen.logs
    assert not any(k.startswith("eval/") for logs in seen.logs for k in logs)
    # The checkpoint of step 4 keeps the entries of steps 2 and 4, the
    # non-finite values as JSON's Infinity and NaN.
    text = (tmp_path / "out" / "checkpoint-4" / "trainer_state.json").read_text()
    assert '"eval/nonfinite/inf": Infinity' in text
    assert '"eval/nonfinite/nan": NaN' in text
    saved = _evaluation_entries(json.loads(text)["log_history"])
    assert [e["step"] for e in saved] == [2, 4]
    record = _records(tmp_path / "records" / "run")[(4, "nonfinite")]
    assert record["metrics"] == {"inf": "inf", "nan": "nan"}
    assert record["conditions"]["training"]["framework"] == "transformers"
    assert record["conditions"]["training"]["framework_version"] == (
        transformers.__version__
    )


class Losses(TrainerCallback):
    """Keeps, for every training forward, the optimizer updates its weights
    had and its loss (through a forward hook, which leaves forward's
    signature as Trainer reads it)."""

    def __init__(self, model: torch.nn.Module) -> None:
        self.updates = 0
        self.seen: list[tuple[int, float]] = []
        model.register_forward_hook(self._hook)

    def _hook(self, module: torch.nn.Module, inputs: Any, output: Any) -> None:
        # The evaluation's forwards run in eval mode.
        if module.training:
            self.seen.append((self.updates, float(output.loss.detach())))

    def on_step_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs: Any,
    ) -> None:
        self.updates = state.global_step


@pytest.mark.parametrize("accumulate", [1, 2])
def test_a_logged_step_refers_to_the_weights_after_that_many_updates(
    tmp_path: Path, accumulate: int
) -> None:
    model = tiny_mdlm(dropout=0.0)
    losses = Losses(model)
    snapshot = Snapshot(None)
    task = builtin_tasks()["bound"]
    evaluation = EvaluationTrainerCallback(
        {"bound": task}, name="run", every_n_steps=1, seed=0, batch_size=4
    )
    trainer = _trainer(
        tmp_path,
        [StepSeedCallback(), losses, snapshot, evaluation],
        model,
        max_steps=3,
        gradient_accumulation_steps=accumulate,
    )
    trainer.train()

    history = trainer.state.log_history
    train = {e["step"]: e["loss"] for e in history if "loss" in e}
    evaluated = {e["step"]: e["eval/bound/nelbo"] for e in _evaluation_entries(history)}
    # Training entries and evaluation entries both at steps 1, 2, 3; at each
    # step the evaluation entry comes first.
    assert sorted(train) == sorted(evaluated) == [1, 2, 3]
    order = [
        ("eval" if "eval/bound/nelbo" in e else "loss", e["step"]) for e in history
    ]
    assert order[:6] == [(kind, s) for s in (1, 2, 3) for kind in ("eval", "loss")]
    # The training entry at step k: the mean loss of the micro-batches of the
    # k-th update, computed with the weights after k - 1 updates.
    for step, value in train.items():
        micro = [loss for updates, loss in losses.seen if updates == step - 1]
        assert len(micro) == accumulate
        assert value == pytest.approx(sum(micro) / accumulate, rel=1e-6), step
    # The evaluation entry at step k: the weights after k updates.
    for step, value in evaluated.items():
        offline = _offline(snapshot.states[step], task, "bound", 0)
        assert value == offline["metrics"]["nelbo"], step


# --- 6. several processes ------------------------------------------------------------


def _kill_group(group: int) -> None:
    # The group may have ended in the meantime.
    with contextlib.suppress(ProcessLookupError):
        os.killpg(group, signal.SIGKILL)


def _group_alive(group: int) -> bool:
    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        return False
    return True


@pytest.mark.ddp
def test_every_process_of_a_distributed_run_refuses(tmp_path: Path) -> None:
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    for name in ("MASTER_ADDR", "MASTER_PORT", "LOCAL_RANK", "RANK", "WORLD_SIZE"):
        environment.pop(name, None)
    # torch's launcher starts two processes on a free port; in a session of
    # their own, all are killed together if the run hangs or fails. The
    # refusal takes about ten seconds on an idle machine; two minutes leave
    # room for a loaded one.
    launcher = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node",
            "2",
            str(SCRIPT),
            str(tmp_path),
        ],
        env=environment,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    group = launcher.pid
    try:
        try:
            _, stderr = launcher.communicate(timeout=120)
        except subprocess.TimeoutExpired:
            _kill_group(group)
            launcher.communicate()
            pytest.fail("the distributed run did not end within 120 seconds")
        deadline = time.monotonic() + 10
        while _group_alive(group) and time.monotonic() < deadline:
            time.sleep(0.1)
    finally:
        _kill_group(group)
    assert launcher.returncode != 0, stderr[-4000:]
    for rank in (0, 1):
        path = tmp_path / f"refused-rank{rank}.txt"
        assert path.exists(), f"rank {rank} did not refuse: {stderr[-4000:]}"
        assert "world size 2" in path.read_text(), path


# --- 7. precision --------------------------------------------------------------------


def test_bf16_evaluates_the_float32_parameters_without_autocast(tmp_path: Path) -> None:
    snapshot = Snapshot(None)
    tasks = builtin_tasks()
    evaluation = EvaluationTrainerCallback(
        tasks,
        name="run",
        every_n_steps=2,
        seed=3,
        sampler=sampler(),
        batch_size=4,
        output_dir=tmp_path / "records",
    )
    _trainer(tmp_path, [snapshot, evaluation], max_steps=2, bf16=True).train()

    records = _records(tmp_path / "records" / "run")
    assert sorted(records) == [(2, label) for label in sorted(tasks)]
    for (step, label), record in records.items():
        offline = _offline(snapshot.states[step], tasks[label], label, 3)
        assert record["metrics"] == offline["metrics"], label
        assert record["per_example"] == offline["per_example"], label
        conditions = record["conditions"]
        assert conditions["training"]["precision"] == "bf16"
        assert conditions["training"]["autocast"] is False
        assert set(conditions["model"]["parameter_dtypes"]) == {"float32"}


class Unwrap(TrainerCallback):
    """Listed before the evaluation callback: removes one of the attributes
    through which accelerate wraps the model's forward in autocast."""

    def __init__(self, attribute: str) -> None:
        self.attribute = attribute

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        model: torch.nn.Module | None = None,
        **kwargs: Any,
    ) -> None:
        assert model is not None
        del model.__dict__[self.attribute]


@pytest.mark.parametrize("attribute", ["forward", "_original_forward"])
def test_mixed_precision_without_accelerates_wrapper_is_refused(
    tmp_path: Path, attribute: str
) -> None:
    evaluation = EvaluationTrainerCallback(
        {"bound": builtin_tasks()["bound"]}, name="run", every_n_steps=1, seed=0
    )
    trainer = _trainer(
        tmp_path, [Unwrap(attribute), evaluation], max_steps=1, bf16=True
    )
    with pytest.raises(ValueError, match=r"_original_forward.*accelerate 1\.16\.0"):
        trainer.train()
    assert trainer.state.global_step == 0


class Raising(ModelScoringTask):
    """A task that runs the model and then raises."""

    name = "raising_task"

    def examples(self) -> list[dict[str, Any]]:
        return [{"index": 0}]

    def score_with_model(
        self, model: Any, examples: Any, *, generator: torch.Generator
    ) -> TaskScores:
        model(input_ids=sequences(1), generator=generator)
        raise RuntimeError("the task failed")


class Wrapper(TrainerCallback):
    """Keeps the forward that accelerate installed when training began."""

    def __init__(self) -> None:
        self.forward: Any = None

    def on_train_begin(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        model: torch.nn.Module | None = None,
        **kwargs: Any,
    ) -> None:
        assert model is not None
        self.forward = model.__dict__["forward"]


def test_accelerates_wrapper_is_restored_when_a_task_raises(tmp_path: Path) -> None:
    wrapper = Wrapper()
    evaluation = EvaluationTrainerCallback(
        {"raising": Raising()}, name="run", every_n_steps=1, seed=0
    )
    model = tiny_mdlm(dropout=0.1)
    trainer = _trainer(tmp_path, [wrapper, evaluation], model, max_steps=1, bf16=True)
    with pytest.raises(RuntimeError, match="the task failed"):
        trainer.train()
    assert wrapper.forward is not None
    assert model.__dict__["forward"] is wrapper.forward
    assert "_original_forward" in model.__dict__


# --- 8. arguments and settings that are refused --------------------------------------


def _callback(**options: Any) -> EvaluationTrainerCallback:
    arguments: dict[str, Any] = {
        "tasks": {"bound": builtin_tasks()["bound"]},
        "name": "run",
        "every_n_steps": 1,
        "seed": 0,
    }
    arguments.update(options)
    return EvaluationTrainerCallback(**arguments)


def test_two_callbacks_with_one_name_or_one_label_are_refused(tmp_path: Path) -> None:
    other = {"other": builtin_tasks()["bound"]}
    with pytest.raises(ValueError, match="name 'run'"):
        _trainer(tmp_path, [_callback(), _callback(tasks=other)], max_steps=1).train()
    with pytest.raises(ValueError, match="label 'bound'"):
        _trainer(tmp_path, [_callback(), _callback(name="other")], max_steps=1).train()
    # Distinct names and labels, and one callback in two runs, are accepted.
    callback = _callback()
    _trainer(
        tmp_path, [callback, _callback(name="b", tasks=other)], max_steps=1
    ).train()
    _trainer(tmp_path, [callback], max_steps=1).train()
    assert callback.latest_step == 1


def test_arguments_are_checked_when_the_callback_is_built() -> None:
    with pytest.raises(ValueError, match="every_n_steps"):
        _callback(every_n_steps=0)
    with pytest.raises(ValueError, match="at least one task"):
        _callback(tasks={})
    with pytest.raises(ValueError, match="needs a sampler"):
        _callback(tasks={"uncond": builtin_tasks()["uncond"]})
    with pytest.raises(ValueError, match="no task generates"):
        _callback(sampler=sampler())
    with pytest.raises(TypeError, match="EMATrainerCallback"):
        _callback(ema=object())
    assert _callback(name="x").name == "x"


def test_a_runs_entry_is_removed_when_its_state_is_collected(tmp_path: Path) -> None:
    def runs() -> int:
        return len(_RUNS)

    before = runs()
    trainer = _trainer(tmp_path, [_callback()], max_steps=1)
    trainer.train()
    assert runs() == before + 1
    del trainer
    gc.collect()
    assert runs() == before
    # Also after a run that raised (a shared label).
    trainer = _trainer(tmp_path, [_callback(), _callback(name="b")], max_steps=1)
    with pytest.raises(ValueError, match="label 'bound'"):
        trainer.train()
    del trainer
    gc.collect()
    assert runs() == before
