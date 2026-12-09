"""The validation-training experiment's Lightning script reads its training
and validation histories from Lightning's CSV logger and learning-rate
monitor: the rows hold the metrics the trainer computed, at the global steps
where they were computed. A tiny model on the CPU stands in for the text8
model."""

import importlib
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import lightning as L
import pytest
import torch
from lightning.pytorch.callbacks import LearningRateMonitor
from lightning.pytorch.loggers import CSVLogger

from dlmkit.models import DiffusionLanguageModel, mdlm_config
from dlmkit.training import DiffusionLanguageModule, EMACallback

EXPERIMENT = Path(__file__).resolve().parents[3] / "experiments" / "validation_training"


@pytest.fixture
def script(monkeypatch: pytest.MonkeyPatch) -> Iterator[ModuleType]:
    # The script imports its neighbour as ``common``.
    monkeypatch.syspath_prepend(str(EXPERIMENT))
    try:
        yield importlib.import_module("train_lightning")
    finally:
        sys.modules.pop("train_lightning", None)
        sys.modules.pop("common", None)


class Reference(L.Callback):
    """What the trainer computed: the learning rate each step used, the
    training metrics every ``every`` steps and each validation's metrics,
    by global step."""

    def __init__(self, every: int) -> None:
        self.every = every
        self.lr: dict[int, float] = {}
        self.train: dict[int, dict[str, float]] = {}
        self.validation: dict[int, dict[str, float]] = {}

    def on_train_batch_start(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        batch: Any,
        batch_idx: int,
    ) -> None:
        lr = trainer.optimizers[0].param_groups[0]["lr"]
        self.lr[trainer.global_step + 1] = lr

    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        if trainer.global_step % self.every == 0:
            metrics = trainer.callback_metrics
            self.train[trainer.global_step] = {
                name: float(metrics[name])
                for name in ("train/loss", "train/diffusion_loss_bits")
            }

    def on_validation_end(
        self, trainer: L.Trainer, pl_module: L.LightningModule
    ) -> None:
        self.validation[trainer.global_step] = {
            name: float(value)
            for name, value in trainer.callback_metrics.items()
            if name.startswith("val/")
        }


def test_the_histories_hold_what_the_trainer_computed(
    tmp_path: Path, script: ModuleType
) -> None:
    torch.manual_seed(0)
    model = DiffusionLanguageModel(
        mdlm_config(
            vocab_size=28, hidden_size=32, num_layers=1, num_heads=2, cond_dim=16
        )
    )
    rows = torch.randint(
        0, 27, (40, 8), dtype=torch.uint8, generator=torch.Generator().manual_seed(1)
    )
    common = sys.modules["common"]
    logger = CSVLogger(tmp_path, name="csv")
    reference = Reference(every=3)
    trainer = L.Trainer(
        accelerator="cpu",
        devices=1,
        max_steps=12,
        val_check_interval=4,
        check_val_every_n_epoch=None,
        num_sanity_val_steps=0,
        log_every_n_steps=3,
        enable_progress_bar=False,
        enable_model_summary=False,
        enable_checkpointing=False,
        logger=logger,
        callbacks=[
            EMACallback(decay=0.9),
            LearningRateMonitor(logging_interval="step"),
            reference,
        ],
    )
    trainer.fit(
        DiffusionLanguageModule(model, seed=0, warmup_steps=5),
        common.train_batches(rows, 4, 0),
        common.OrderedBatches(rows[:8], 4, torch.device("cpu")),
    )

    train, validation = script.histories(logger)
    assert [row["step"] for row in train] == [3, 6, 9, 12]
    for row in train:
        step = row["step"]
        assert row == {"step": step, "lr": reference.lr[step], **reference.train[step]}
    assert [row["step"] for row in validation] == [4, 8, 12]
    for row in validation:
        assert row == {"step": row["step"], **reference.validation[row["step"]]}


def test_a_run_shorter_than_both_intervals_has_empty_histories(
    tmp_path: Path, script: ModuleType
) -> None:
    # Nothing is logged before the first logging and validation steps, and
    # Lightning then writes no metrics file at all. An epoch has 50 batches,
    # as many as the logging interval (Lightning warns about fewer).
    torch.manual_seed(0)
    model = DiffusionLanguageModel(
        mdlm_config(
            vocab_size=28, hidden_size=32, num_layers=1, num_heads=2, cond_dim=16
        )
    )
    rows = torch.randint(
        0, 27, (200, 8), dtype=torch.uint8, generator=torch.Generator().manual_seed(1)
    )
    common = sys.modules["common"]
    logger = CSVLogger(tmp_path, name="csv")
    trainer = L.Trainer(
        accelerator="cpu",
        devices=1,
        max_steps=2,
        val_check_interval=1000,
        check_val_every_n_epoch=None,
        num_sanity_val_steps=0,
        log_every_n_steps=50,
        enable_progress_bar=False,
        enable_model_summary=False,
        enable_checkpointing=False,
        logger=logger,
        callbacks=[LearningRateMonitor(logging_interval="step")],
    )
    trainer.fit(
        DiffusionLanguageModule(model, seed=0),
        common.train_batches(rows, 4, 0),
        common.OrderedBatches(rows[:8], 4, torch.device("cpu")),
    )
    assert not (Path(logger.log_dir) / "metrics.csv").exists()
    assert script.histories(logger) == ([], [])
