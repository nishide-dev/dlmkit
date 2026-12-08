"""EvaluationCallback: evaluation on a schedule during a Lightning fit.

Its presence leaves the training as it is; its numbers are those of an
offline ``evaluate`` on the same weights with the same seed; a resumed run
evaluates the steps of an uninterrupted one, once each, and refuses records
that a resumed run would contradict; it writes to the loggers at every
evaluation, not to ``callback_metrics``; and it refuses what it does not
support (distributed strategies, manual optimization, an EMA callback after
it, duplicate names and labels).
"""

import contextlib
import csv
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import time
import warnings
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any

import lightning as L
import numpy as np
import pytest
import torch
import torch.distributed.distributed_c10d as c10d
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch.strategies import SingleDeviceStrategy
from torch import Tensor

from dlmkit.evaluation import GenerationTask, Task, evaluate
from dlmkit.training import (
    DiffusionLanguageModule,
    EMACallback,
    EvaluationCallback,
    derive_seed,
)
from tests.support.training_evaluation import (
    NonFiniteTask,
    all_tasks,
    builtin_tasks,
    sampler,
    sequences,
    tiny_mdlm,
)

State = dict[str, Tensor]
SCRIPT = Path(__file__).with_name("evaluation_ddp_script.py")


class ShuffledLoader:
    """Batches of ``input_ids`` in an order drawn from torch's default
    generator at every epoch (as a shuffled ``DataLoader`` draws it, without
    the workers Lightning warns about)."""

    def __init__(self, data: Tensor, batch_size: int = 2) -> None:
        self.data = data
        self.batch_size = batch_size

    def __iter__(self) -> Iterator[dict[str, Tensor]]:
        order = torch.randperm(len(self.data))
        for start in range(0, len(order), self.batch_size):
            yield {"input_ids": self.data[order[start : start + self.batch_size]]}

    def __len__(self) -> int:
        return -(-len(self.data) // self.batch_size)


class ResumableLoader:
    """A sized iterable of batches that keeps its position in its state."""

    def __init__(self, batches: list[dict[str, Tensor]]) -> None:
        self.batches = batches
        self.position = 0

    def __iter__(self) -> Iterator[dict[str, Tensor]]:
        while self.position < len(self.batches):
            self.position += 1
            yield self.batches[self.position - 1]
        self.position = 0

    def __len__(self) -> int:
        return len(self.batches)

    def state_dict(self) -> dict[str, int]:
        return {"position": self.position}

    def load_state_dict(self, state: dict[str, int]) -> None:
        self.position = state["position"]


class Snapshot(L.Callback):
    """Placed before the evaluation callback: keeps the weights that it
    evaluates at every optimizer step (the average with an EMA callback)."""

    def __init__(self, ema: EMACallback | None) -> None:
        self.ema = ema
        self.states: dict[int, State] = {}
        self._before = 0

    def on_train_batch_start(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        batch: Any,
        batch_idx: int,
    ) -> None:
        self._before = trainer.global_step

    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        if trainer.global_step == self._before:
            return
        model = pl_module.get_submodule("model")
        if self.ema is None:
            state = _clone(model)
        else:
            with self.ema.ema_weights(pl_module):
                state = _clone(model)
        self.states[trainer.global_step] = state


class Save(L.Callback):
    """Saves a checkpoint ``step-<n>.ckpt`` in ``directory`` at every
    ``every``-th optimizer step, at the end of its batch (as ModelCheckpoint
    does, without a state of its own that a resumed run would need)."""

    def __init__(self, directory: Path, every: int) -> None:
        self.directory = directory
        self.every = every
        self._before = 0

    def on_train_batch_start(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        batch: Any,
        batch_idx: int,
    ) -> None:
        self._before = trainer.global_step

    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        step = trainer.global_step
        if step > self._before and step % self.every == 0:
            trainer.save_checkpoint(self.directory / f"step-{step}.ckpt")


class Crash(L.Callback):
    """Raises at the end of the batch that reaches ``step``: after the
    evaluation callbacks before it, before Save saves."""

    def __init__(self, step: int) -> None:
        self.step = step

    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        if trainer.global_step == self.step:
            raise RuntimeError(f"simulated crash at step {self.step}")


def _validation() -> ShuffledLoader:
    """A validation loader, which Lightning wants with a module that
    validates (the tests that skip validation set limit_val_batches=0)."""
    return ShuffledLoader(sequences(2))


def _clone(model: torch.nn.Module) -> State:
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def _equal(a: Mapping[str, Tensor], b: Mapping[str, Tensor]) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def _same_optimizer(a: dict[str, Any], b: dict[str, Any]) -> bool:
    if a["param_groups"] != b["param_groups"] or a["state"].keys() != b["state"].keys():
        return False
    return all(_equal(a["state"][k], b["state"][k]) for k in a["state"])


def _trainer(root: Path, **options: Any) -> L.Trainer:
    arguments: dict[str, Any] = {
        "accelerator": "cpu",
        "devices": 1,
        "default_root_dir": root,
        "logger": False,
        "enable_checkpointing": False,
        "enable_progress_bar": False,
        "enable_model_summary": False,
        "num_sanity_val_steps": 0,
        "limit_val_batches": 0,
        "log_every_n_steps": 1,
    }
    arguments.update(options)
    return L.Trainer(**arguments)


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


def _csv_rows(root: Path) -> list[dict[str, str]]:
    path = next(root.glob("log/*/metrics.csv"))
    with path.open() as file:
        return list(csv.DictReader(file))


# --- 1. the training is the same with and without the callback -------------------


def _fit_shuffled(root: Path, *, with_evaluation: bool) -> dict[str, Any]:
    random.seed(123)
    np.random.seed(123)
    torch.manual_seed(123)
    ema = EMACallback(decay=0.9)
    callbacks: list[L.Callback] = [ema]
    if with_evaluation:
        callbacks.append(
            EvaluationCallback(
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
    trainer = _trainer(
        root,
        max_steps=7,
        accumulate_grad_batches=2,
        callbacks=callbacks,
        logger=CSVLogger(root, name="log"),
        limit_val_batches=1,
    )
    module = DiffusionLanguageModule(tiny_mdlm(dropout=0.1), seed=0, learning_rate=1e-2)
    trainer.fit(module, ShuffledLoader(sequences(16)), ShuffledLoader(sequences(4)))
    assert ema._ema is not None
    return {
        "weights": _clone(module.model),
        "ema": {k: v.clone() for k, v in ema._ema.items()},
        "optimizer": trainer.optimizers[0].state_dict(),
        "torch": torch.random.get_rng_state(),
        "python": random.getstate(),
        "numpy": np.random.get_state(legacy=False)["state"]["key"].copy(),
        "train_loss": [
            (row["step"], row["train/loss"])
            for row in _csv_rows(root)
            if row.get("train/loss")
        ],
        "epochs": trainer.current_epoch,
    }


def test_the_callback_leaves_the_training_as_it_is(tmp_path: Path) -> None:
    off = _fit_shuffled(tmp_path / "off", with_evaluation=False)
    on = _fit_shuffled(tmp_path / "on", with_evaluation=True)

    # Two epochs (the loader drew two orders), validation, accumulation,
    # dropout, an EMA and a task that draws from the global generators.
    assert on["epochs"] == 2
    assert _evaluated(tmp_path / "on" / "records" / "run") == [2, 4, 6, 7]
    assert _equal(off["weights"], on["weights"])
    assert _equal(off["ema"], on["ema"])
    assert _same_optimizer(off["optimizer"], on["optimizer"])
    assert torch.equal(off["torch"], on["torch"])
    assert off["python"] == on["python"]
    assert np.array_equal(off["numpy"], on["numpy"])
    assert off["train_loss"] and off["train_loss"] == on["train_loss"]


# --- 2. the numbers equal an offline evaluation -----------------------------------


def _offline(
    state: State, task: Task, label: str, seed: int, precision: str = "32-true"
) -> dict[str, Any]:
    model = tiny_mdlm(dropout=0.1)
    if precision == "bf16-true":
        model = model.to(torch.bfloat16)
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
    ema = EMACallback(decay=0.9) if with_ema else None
    snapshot = Snapshot(ema)
    tasks = all_tasks()
    evaluation = EvaluationCallback(
        tasks,
        name="run",
        every_n_steps=2,
        seed=5,
        sampler=sampler(),
        batch_size=4,
        ema=ema,
        output_dir=tmp_path / "records",
    )
    callbacks = [c for c in (ema, snapshot, evaluation) if c is not None]
    module = DiffusionLanguageModule(tiny_mdlm(dropout=0.1), seed=0, learning_rate=1e-2)
    _trainer(tmp_path, max_steps=5, accumulate_grad_batches=2, callbacks=callbacks).fit(
        module, ShuffledLoader(sequences(16)), _validation()
    )

    records = _records(tmp_path / "records" / "run")
    assert sorted(records) == [(s, label) for s in (2, 4, 5) for label in sorted(tasks)]
    for (step, label), record in records.items():
        offline = _offline(snapshot.states[step], tasks[label], label, 5)
        assert record["metrics"] == offline["metrics"], (step, label)
        assert record["per_example"] == offline["per_example"], (step, label)
        training = record["conditions"]["training"]
        assert training["weights"] == ("ema" if with_ema else "training")
        assert training["ema_decay"] == (0.9 if with_ema else None)
    # Only the latest result of each label is kept in memory.
    assert evaluation.latest_step == 5
    assert sorted(evaluation.latest) == sorted(tasks)


# --- 3. save and resume ------------------------------------------------------------


def _fit_resumable(
    root: Path,
    *,
    checkpoint: Path | None = None,
    crash: int | None = None,
    seed_b: int = 6,
) -> tuple[
    DiffusionLanguageModule, EMACallback, EvaluationCallback, EvaluationCallback
]:
    ema = EMACallback(decay=0.9)
    first = EvaluationCallback(
        all_tasks(),
        name="a",
        every_n_steps=2,
        seed=5,
        sampler=sampler(),
        batch_size=4,
        ema=ema,
        output_dir=root / "records",
    )
    second = EvaluationCallback(
        {"bound_b": builtin_tasks()["bound"]},
        name="b",
        every_n_steps=3,
        seed=seed_b,
        output_dir=root / "records",
    )
    callbacks: list[L.Callback] = [ema, first, second]
    if crash is not None:
        callbacks.append(Crash(crash))
    callbacks.append(Save(root / "ck", 2))
    trainer = _trainer(
        root,
        max_steps=7,
        accumulate_grad_batches=2,
        callbacks=callbacks,
    )
    data = sequences(16)
    batches = [{"input_ids": data[2 * i : 2 * i + 2]} for i in range(8)]
    module = DiffusionLanguageModule(
        tiny_mdlm(dropout=0.1), seed=11, learning_rate=1e-2
    )
    trainer.fit(module, ResumableLoader(batches), _validation(), ckpt_path=checkpoint)
    return module, ema, first, second


def _without_seconds(record: dict[str, Any]) -> dict[str, Any]:
    record["conditions"]["training"].pop("seconds")
    return record


def test_a_resumed_run_evaluates_the_steps_of_an_uninterrupted_one(
    tmp_path: Path,
) -> None:
    whole = tmp_path / "whole"
    whole_module, whole_ema, _, _ = _fit_resumable(whole)

    broken = tmp_path / "broken"
    with pytest.raises(RuntimeError, match="simulated crash at step 6"):
        _fit_resumable(broken, crash=6)
    # The crash came after the records of step 6, before its checkpoint.
    assert _evaluated(broken / "records" / "a") == [2, 4, 6]
    assert _evaluated(broken / "records" / "b") == [3, 6]
    assert sorted(p.name for p in (broken / "ck").iterdir()) == [
        "step-2.ckpt",
        "step-4.ckpt",
    ]
    checkpoint = broken / "ck" / "step-4.ckpt"
    saved = torch.load(checkpoint, weights_only=False)["callbacks"]
    states = {k: v for k, v in saved.items() if k.startswith("EvaluationCallback")}
    assert states == {
        "EvaluationCallback{'name': 'a'}": {
            "version": 1,
            "name": "a",
            "every_n_steps": 2,
            "seed": 5,
            "labels": ["bound", "heldout", "uncond", "user"],
        },
        "EvaluationCallback{'name': 'b'}": {
            "version": 1,
            "name": "b",
            "every_n_steps": 3,
            "seed": 6,
            "labels": ["bound_b"],
        },
    }

    # Records later than the checkpoint's step stop the resumed run, naming
    # them; nothing is moved.
    later = sorted(
        str(p)
        for p in (broken / "records").glob("*/*/step-*.json")
        if int(p.stem.removeprefix("step-")) > 4
    )
    assert len(later) == 5
    with pytest.raises(FileExistsError) as raised:
        _fit_resumable(broken, checkpoint=checkpoint)
    # The first callback to start names its own.
    assert all(path in str(raised.value) for path in later if "/records/a/" in path)
    assert len(list((broken / "records").glob("*/*/step-*.json"))) == 12 + 2

    # Moved aside by the user, the run resumes and evaluates steps 6 and 7.
    aside = tmp_path / "aside"
    aside.mkdir()
    for index, path in enumerate(later):
        shutil.move(path, aside / f"{index}.json")
    module, ema, _, _ = _fit_resumable(broken, checkpoint=checkpoint)

    assert _equal(_clone(module.model), _clone(whole_module.model))
    assert whole_ema._ema is not None and ema._ema is not None
    assert _equal(ema._ema, whole_ema._ema)
    for name in ("a", "b"):
        expected = _records(whole / "records" / name)
        actual = _records(broken / "records" / name)
        assert sorted(actual) == sorted(expected), name
        for key, record in expected.items():
            assert _without_seconds(actual[key]) == _without_seconds(record), key


def test_a_resumed_run_with_other_settings_is_refused(tmp_path: Path) -> None:
    _fit_resumable(tmp_path / "first", crash=None)
    checkpoint = tmp_path / "first" / "ck" / "step-4.ckpt"
    with pytest.raises(ValueError, match="seed"):
        _fit_resumable(tmp_path / "second", checkpoint=checkpoint, seed_b=7)


def test_a_checkpoint_without_the_callbacks_state_resumes(tmp_path: Path) -> None:
    data = sequences(16)
    batches = [{"input_ids": data[2 * i : 2 * i + 2]} for i in range(8)]
    _trainer(
        tmp_path,
        max_steps=2,
        callbacks=[Save(tmp_path / "ck", 2)],
    ).fit(
        DiffusionLanguageModule(tiny_mdlm(), seed=0),
        ResumableLoader(batches),
        _validation(),
    )
    checkpoint = next((tmp_path / "ck").glob("*.ckpt"))
    evaluation = EvaluationCallback(
        {"bound": builtin_tasks()["bound"]},
        name="late",
        every_n_steps=2,
        seed=0,
        output_dir=tmp_path / "records",
    )
    _trainer(tmp_path, max_steps=4, callbacks=[evaluation], limit_val_batches=0).fit(
        DiffusionLanguageModule(tiny_mdlm(), seed=0),
        ResumableLoader(batches),
        _validation(),
        ckpt_path=checkpoint,
    )
    assert _evaluated(tmp_path / "records" / "late") == [4]


def _batches() -> list[dict[str, Tensor]]:
    data = sequences(16)
    return [{"input_ids": data[2 * i : 2 * i + 2]} for i in range(8)]


def _fit_with_model_checkpoint(
    root: Path, max_steps: int, checkpoint: Path | None = None
) -> None:
    evaluation = EvaluationCallback(
        {"bound": builtin_tasks()["bound"]},
        name="run",
        every_n_steps=2,
        seed=0,
        output_dir=root / "records",
    )
    # Listed first on purpose: Lightning moves ModelCheckpoint after the
    # other callbacks, so it saves a step after that step's evaluation.
    saver = ModelCheckpoint(dirpath=root / "ck", every_n_train_steps=2, save_top_k=-1)
    _trainer(
        root,
        max_steps=max_steps,
        enable_checkpointing=True,
        callbacks=[saver, evaluation],
    ).fit(
        DiffusionLanguageModule(tiny_mdlm(), seed=0),
        ResumableLoader(_batches()),
        _validation(),
        ckpt_path=checkpoint,
    )


def test_a_run_resumed_from_model_checkpoint_continues_the_records(
    tmp_path: Path,
) -> None:
    _fit_with_model_checkpoint(tmp_path / "whole", 6)
    root = tmp_path / "parts"
    _fit_with_model_checkpoint(root, 4)
    # The checkpoint of step 4 was saved after the evaluation of step 4.
    assert _evaluated(root / "records" / "run") == [2, 4]
    checkpoint = root / "ck" / "epoch=0-step=4.ckpt"
    state = torch.load(checkpoint, weights_only=False)["callbacks"]
    assert state["EvaluationCallback{'name': 'run'}"] == {
        "version": 1,
        "name": "run",
        "every_n_steps": 2,
        "seed": 0,
        "labels": ["bound"],
    }

    # The ordinary resume: the same ModelCheckpoint, its directory as the
    # first run left it. Lightning warns that the directory is not empty;
    # that is the only warning (pytest.warns re-emits any other, which the
    # outer block would record).
    with (
        warnings.catch_warnings(record=True) as escaped,
        pytest.warns(UserWarning, match=r"exists and is not empty") as seen,
    ):
        _fit_with_model_checkpoint(root, 6, checkpoint)
    assert [str(w.message) for w in seen if "not empty" in str(w.message)] == [
        f"Checkpoint directory {root / 'ck'} exists and is not empty."
    ]
    assert escaped == []

    expected = _records(tmp_path / "whole" / "records" / "run")
    actual = _records(root / "records" / "run")
    assert sorted(actual) == sorted(expected) == [(s, "bound") for s in (2, 4, 6)]
    for key, record in expected.items():
        assert _without_seconds(actual[key]) == _without_seconds(record), key


def test_a_checkpoint_saved_before_the_evaluation_resumes_without_its_record(
    tmp_path: Path,
) -> None:
    # The documented limit: a callback listed before the evaluation callback
    # saves step 4 and the run stops before step 4 is evaluated. The resumed
    # run starts after step 4, so step 4 has no record, and nothing reports it.
    def fit(callbacks: list[L.Callback], checkpoint: Path | None = None) -> None:
        evaluation = EvaluationCallback(
            {"bound": builtin_tasks()["bound"]},
            name="run",
            every_n_steps=2,
            seed=0,
            output_dir=tmp_path / "records",
        )
        _trainer(tmp_path, max_steps=6, callbacks=[*callbacks, evaluation]).fit(
            DiffusionLanguageModule(tiny_mdlm(), seed=0),
            ResumableLoader(_batches()),
            _validation(),
            ckpt_path=checkpoint,
        )

    with pytest.raises(RuntimeError, match="simulated crash at step 4"):
        fit([Save(tmp_path / "ck", 2), Crash(4)])
    assert _evaluated(tmp_path / "records" / "run") == [2]
    fit([], tmp_path / "ck" / "step-4.ckpt")
    assert _evaluated(tmp_path / "records" / "run") == [2, 6]


def test_a_fresh_run_refuses_existing_records(tmp_path: Path) -> None:
    def fit() -> None:
        evaluation = EvaluationCallback(
            {"bound": builtin_tasks()["bound"]},
            name="run",
            every_n_steps=1,
            seed=0,
            output_dir=tmp_path / "records",
        )
        _trainer(tmp_path, max_steps=1, callbacks=[evaluation]).fit(
            DiffusionLanguageModule(tiny_mdlm(), seed=0),
            ShuffledLoader(sequences(4)),
            _validation(),
        )

    fit()
    with pytest.raises(FileExistsError, match=r"step-000000001\.json"):
        fit()


# --- 4. the last step ----------------------------------------------------------------


def _steps_evaluated(
    tmp_path: Path, *, evaluate_final_step: bool = True, **options: Any
) -> list[int]:
    evaluation = EvaluationCallback(
        {"bound": builtin_tasks()["bound"]},
        name="run",
        every_n_steps=3,
        seed=0,
        evaluate_final_step=evaluate_final_step,
        output_dir=tmp_path / "records",
    )
    _trainer(tmp_path, callbacks=[evaluation], limit_val_batches=0, **options).fit(
        DiffusionLanguageModule(tiny_mdlm(), seed=0),
        ShuffledLoader(sequences(10)),
        _validation(),
    )
    return _evaluated(tmp_path / "records" / "run")


def test_the_last_step_is_evaluated_when_max_steps_is_reached(tmp_path: Path) -> None:
    assert _steps_evaluated(tmp_path, max_steps=7) == [3, 6, 7]


def test_a_last_step_on_the_schedule_is_evaluated_once(tmp_path: Path) -> None:
    # Step 6 is both scheduled and the last: one record, no second write.
    assert _steps_evaluated(tmp_path, max_steps=6) == [3, 6]
    assert len(list((tmp_path / "records" / "run").glob("*/step-000000006.json"))) == 1


def test_the_last_step_is_not_evaluated_when_asked_not_to(tmp_path: Path) -> None:
    steps = _steps_evaluated(tmp_path, max_steps=7, evaluate_final_step=False)
    assert steps == [3, 6]


def test_a_fit_bounded_by_epochs_is_not_evaluated_at_its_end(tmp_path: Path) -> None:
    # Five batches per epoch, two epochs: ten steps; only the scheduled ones.
    assert _steps_evaluated(tmp_path, max_epochs=2) == [3, 6, 9]


# --- 5. logging ----------------------------------------------------------------------


def test_every_evaluation_is_written_to_the_loggers_not_to_callback_metrics(
    tmp_path: Path,
) -> None:
    tasks = {"bound": builtin_tasks()["bound"], "nonfinite": NonFiniteTask()}
    evaluation = EvaluationCallback(
        tasks,
        name="run",
        every_n_steps=2,
        seed=0,
        output_dir=tmp_path / "records",
    )
    trainer = _trainer(
        tmp_path,
        max_steps=5,
        callbacks=[evaluation],
        logger=CSVLogger(tmp_path, name="log"),
        log_every_n_steps=4,
        limit_val_batches=0,
    )
    trainer.fit(
        DiffusionLanguageModule(tiny_mdlm(), seed=0),
        ShuffledLoader(sequences(10)),
        _validation(),
    )

    rows = [row for row in _csv_rows(tmp_path) if row.get("eval/bound/nelbo")]
    assert [int(row["step"]) for row in rows] == [2, 4, 5]
    assert all(row["eval/nonfinite/inf"] == "inf" for row in rows)
    assert all(row["eval/nonfinite/nan"] == "nan" for row in rows)
    assert not any(name.startswith("eval/") for name in trainer.callback_metrics)
    record = _records(tmp_path / "records" / "run")[(4, "nonfinite")]
    assert record["metrics"] == {"inf": "inf", "nan": "nan"}
    assert record["conditions"]["training"]["framework"] == "lightning"
    assert record["conditions"]["training"]["framework_version"] == L.__version__


class LossesSeen(DiffusionLanguageModule):
    """Keeps, for every training batch, the optimizer updates its weights
    had and its loss."""

    def __init__(self) -> None:
        super().__init__(tiny_mdlm(), seed=0)
        self.seen: list[tuple[int, float]] = []

    def training_step(self, batch: Any, batch_idx: int) -> Tensor:
        loss = super().training_step(batch, batch_idx)
        self.seen.append((self.global_step, float(loss.detach())))
        return loss


@pytest.mark.parametrize("accumulate", [1, 2])
def test_a_logged_step_refers_to_the_weights_after_that_many_updates(
    tmp_path: Path, accumulate: int
) -> None:
    module = LossesSeen()
    snapshot = Snapshot(None)
    task = builtin_tasks()["bound"]
    evaluation = EvaluationCallback(
        {"bound": task}, name="run", every_n_steps=1, seed=0, batch_size=4
    )
    _trainer(
        tmp_path,
        max_steps=3,
        accumulate_grad_batches=accumulate,
        callbacks=[snapshot, evaluation],
        logger=CSVLogger(tmp_path, name="log"),
    ).fit(module, ResumableLoader(_batches()), _validation())

    rows = _csv_rows(tmp_path)
    train = {int(r["step"]): float(r["train/loss"]) for r in rows if r["train/loss"]}
    evaluated = {
        int(r["step"]): float(r["eval/bound/nelbo"])
        for r in rows
        if r.get("eval/bound/nelbo")
    }
    # Training rows at steps 0, 1, 2; evaluation rows at steps 1, 2, 3.
    assert sorted(train) == [0, 1, 2]
    assert sorted(evaluated) == [1, 2, 3]
    # The training row at step k: the loss of the last micro-batch computed
    # with the weights after k updates (before the k + 1-th).
    last = {updates: loss for updates, loss in module.seen}
    assert train == last
    # The evaluation row at step k: the weights after k updates.
    for step, value in evaluated.items():
        offline = _offline(snapshot.states[step], task, "bound", 0)
        assert value == offline["metrics"]["nelbo"], step


# --- 6. distributed and other strategies -------------------------------------------


def _one(**trainer_options: Any) -> Callable[[Path], None]:
    def fit(root: Path) -> None:
        evaluation = EvaluationCallback(
            {"bound": builtin_tasks()["bound"]}, name="run", every_n_steps=1, seed=0
        )
        trainer = _trainer(
            root,
            max_steps=1,
            callbacks=[evaluation],
            limit_val_batches=0,
            **trainer_options,
        )
        module = DiffusionLanguageModule(tiny_mdlm(), seed=0)
        trainer.fit(module, ShuffledLoader(sequences(4)), _validation())

    return fit


def test_a_single_process_on_one_device_is_accepted(tmp_path: Path) -> None:
    _one(strategy="auto")(tmp_path)


def test_ddp_with_one_device_is_refused(tmp_path: Path) -> None:
    # The strategy starts a process group in this process before the callback
    # refuses; it is destroyed so that later tests do not run as distributed.
    try:
        with pytest.raises(ValueError, match="DDPStrategy"):
            _one(strategy="ddp")(tmp_path)
    finally:
        if c10d.is_initialized():
            c10d.destroy_process_group()
    assert not c10d.is_initialized()


def test_another_single_device_strategy_is_refused(tmp_path: Path) -> None:
    class OtherStrategy(SingleDeviceStrategy):
        pass

    strategy = OtherStrategy(device=torch.device("cpu"))
    with pytest.raises(ValueError, match="OtherStrategy"):
        _one(strategy=strategy)(tmp_path)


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
def test_every_process_of_a_ddp_fit_refuses(tmp_path: Path) -> None:
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    for name in ("MASTER_ADDR", "MASTER_PORT", "LOCAL_RANK", "NODE_RANK"):
        environment.pop(name, None)
    # The launcher starts the second process itself: in a session of their
    # own, both are killed together if the run hangs or fails. The refusal
    # takes about ten seconds on an idle machine; two minutes leave room for
    # a loaded one.
    launcher = subprocess.Popen(
        [sys.executable, str(SCRIPT), str(tmp_path)],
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
            pytest.fail("the DDP run did not end within 120 seconds")
        # The second process may end just after the launcher: give it a few
        # seconds, not minutes.
        deadline = time.monotonic() + 10
        while _group_alive(group) and time.monotonic() < deadline:
            time.sleep(0.1)
    finally:
        _kill_group(group)
    assert launcher.returncode != 0, stderr[-4000:]
    for rank in (0, 1):
        path = tmp_path / f"refused-rank{rank}.txt"
        assert path.exists(), f"rank {rank} did not refuse: {stderr[-4000:]}"
        assert "DDPStrategy with world size 2" in path.read_text(), path


# --- 7. precision --------------------------------------------------------------------


@pytest.mark.parametrize("precision", ["bf16-mixed", "bf16-true"])
def test_bf16_numbers_equal_an_offline_evaluation_in_the_stored_dtype(
    tmp_path: Path, precision: str
) -> None:
    snapshot = Snapshot(None)
    tasks = builtin_tasks()
    evaluation = EvaluationCallback(
        tasks,
        name="run",
        every_n_steps=2,
        seed=3,
        sampler=sampler(),
        batch_size=4,
        output_dir=tmp_path / "records",
    )
    _trainer(
        tmp_path,
        max_steps=2,
        precision=precision,
        callbacks=[snapshot, evaluation],
        limit_val_batches=0,
    ).fit(
        DiffusionLanguageModule(tiny_mdlm(), seed=0),
        ShuffledLoader(sequences(8)),
        _validation(),
    )

    dtype = "bfloat16" if precision == "bf16-true" else "float32"
    records = _records(tmp_path / "records" / "run")
    assert sorted(records) == [(2, label) for label in sorted(tasks)]
    for (step, label), record in records.items():
        offline = _offline(snapshot.states[step], tasks[label], label, 3, precision)
        assert record["metrics"] == offline["metrics"], label
        assert record["per_example"] == offline["per_example"], label
        conditions = record["conditions"]
        assert conditions["training"]["precision"] == precision
        assert conditions["training"]["autocast"] is False
        assert set(conditions["model"]["parameter_dtypes"]) == {dtype}


# --- 8. arguments and settings that are refused --------------------------------------


def _fit_with(
    root: Path, callbacks: list[L.Callback], module: L.LightningModule | None = None
) -> None:
    if module is None:
        module = DiffusionLanguageModule(tiny_mdlm(), seed=0)
    # Lightning warns about a validation loader for a module without
    # validation_step.
    validation = _validation() if isinstance(module, DiffusionLanguageModule) else None
    _trainer(root, max_steps=1, callbacks=callbacks).fit(
        module, ShuffledLoader(sequences(4)), validation
    )


def _callback(**options: Any) -> EvaluationCallback:
    arguments: dict[str, Any] = {
        "tasks": {"bound": builtin_tasks()["bound"]},
        "name": "run",
        "every_n_steps": 1,
        "seed": 0,
    }
    arguments.update(options)
    return EvaluationCallback(**arguments)


def test_an_ema_callback_after_the_evaluation_callback_is_refused(
    tmp_path: Path,
) -> None:
    ema = EMACallback(decay=0.9)
    with pytest.raises(ValueError, match="before"):
        _fit_with(tmp_path, [_callback(ema=ema), ema])
    with pytest.raises(ValueError, match="not among"):
        _fit_with(tmp_path, [_callback(ema=EMACallback(decay=0.9))])


def test_two_callbacks_with_one_name_or_one_label_are_refused(tmp_path: Path) -> None:
    # Lightning itself refuses two callbacks with one state key, when the
    # trainer is built.
    with pytest.raises(RuntimeError, match="state_key"):
        _fit_with(
            tmp_path,
            [_callback(), _callback(tasks={"other": builtin_tasks()["bound"]})],
        )
    with pytest.raises(ValueError, match="label 'bound'"):
        _fit_with(tmp_path, [_callback(), _callback(name="other")])


def test_manual_optimization_is_refused(tmp_path: Path) -> None:
    class Manual(DiffusionLanguageModule):
        def __init__(self) -> None:
            super().__init__(tiny_mdlm(), seed=0)
            self.automatic_optimization = False

    with pytest.raises(ValueError, match="automatic optimization"):
        _fit_with(tmp_path, [_callback()], Manual())


def test_a_module_other_than_diffusion_language_module_is_refused(
    tmp_path: Path,
) -> None:
    class Other(L.LightningModule):
        def __init__(self) -> None:
            super().__init__()
            self.layer = torch.nn.Linear(2, 2)

        def training_step(self, batch: Any, i: int) -> Tensor:
            return self.layer(torch.ones(2)).sum()

        def configure_optimizers(self) -> torch.optim.Optimizer:
            return torch.optim.SGD(self.parameters(), lr=0.1)

    with pytest.raises(TypeError, match="DiffusionLanguageModule"):
        _fit_with(tmp_path, [_callback()], Other())


def test_arguments_are_checked_when_the_callback_is_built() -> None:
    with pytest.raises(ValueError, match="every_n_steps"):
        _callback(every_n_steps=0)
    with pytest.raises(ValueError, match="at least one task"):
        _callback(tasks={})
    with pytest.raises(ValueError, match="needs a sampler"):
        _callback(tasks={"uncond": builtin_tasks()["uncond"]})
    with pytest.raises(ValueError, match="no task generates"):
        _callback(sampler=sampler())
    with pytest.raises(TypeError, match="EMACallback"):
        _callback(ema=object())


def test_a_state_of_another_version_is_refused() -> None:
    callback = _callback()
    state = callback.state_dict()
    assert state["version"] == 1
    callback.load_state_dict(state)
    for version in (2, None, True, 1.0, "1"):
        with pytest.raises(ValueError, match="version"):
            callback.load_state_dict({**state, "version": version})
    without = {k: v for k, v in state.items() if k != "version"}
    with pytest.raises(ValueError, match="in version None"):
        callback.load_state_dict(without)


def test_the_state_key_is_the_name() -> None:
    assert _callback(name="x").state_key == "EvaluationCallback{'name': 'x'}"
