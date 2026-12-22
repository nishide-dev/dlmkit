"""What ``DiffusionLanguageModule`` saves stays what it saved before the two
Lightning modules came to share their base: the entries of a checkpoint, the
names of the module's state (the model's under ``model.``, nothing else), no
hyperparameters, and the settings it keeps as attributes.

A regression test: it holds for the module as it was and must keep holding.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import lightning as L
import torch

from dlmkit.training import DiffusionLanguageModule, EMACallback
from tests.plain.baseline import cases, record

ENTRIES = [
    "epoch",
    "global_step",
    "pytorch-lightning_version",
    "state_dict",
    "loops",
    "callbacks",
    "optimizer_states",
    "lr_schedulers",
    "ema_state_dict",
]
"""The entries of a full checkpoint of the module trained with a warmup and
``EMACallback``, in their order."""

SETTINGS: dict[str, Any] = {
    "seed": 61,
    "val_seed": 4,
    "learning_rate": 1e-2,
    "weight_decay": 0.0,
    "betas": (0.8, 0.9),
    "eps": 1e-6,
    "warmup_steps": 2,
    "warmup_offset": 1,
    "optimizer": "muon",
    "max_grad_norm": 1.0,
}


def test_a_checkpoint_holds_the_entries_and_names_of_before(
    tmp_path: Path,
    make_trainer: Callable[..., L.Trainer],
    make_loader: Callable[..., Any],
) -> None:
    model = cases.transformer_mdlm(seed=3, dropout=0.1)
    module = DiffusionLanguageModule(model, seed=61, learning_rate=1e-2, warmup_steps=2)
    assert list(module.state_dict()) == [f"model.{k}" for k in model.state_dict()]
    trainer = make_trainer(
        max_steps=2, limit_val_batches=0, callbacks=[EMACallback(decay=0.5)]
    )
    batches = cases.batches()
    trainer.fit(module, make_loader(batches), make_loader(batches[:1]))
    path = tmp_path / "module.ckpt"
    trainer.save_checkpoint(path)
    checkpoint = torch.load(path, weights_only=True)
    assert list(checkpoint) == ENTRIES
    assert "hyper_parameters" not in checkpoint
    assert dict(module.hparams) == {}
    state = model.state_dict()
    assert list(checkpoint["state_dict"]) == [f"model.{k}" for k in state]
    for name, value in state.items():
        assert torch.equal(checkpoint["state_dict"][f"model.{name}"], value), name
    assert list(checkpoint["ema_state_dict"]) == list(state)
    (group,) = checkpoint["optimizer_states"][0]["param_groups"]
    assert group["lr"] == 1e-2 and group["initial_lr"] == 1e-2


def test_the_settings_are_kept_as_attributes_as_before() -> None:
    model = record.frozen_embedding(cases.transformer_mdlm(seed=3))
    module = DiffusionLanguageModule(model, **SETTINGS)
    for name, value in SETTINGS.items():
        assert getattr(module, name) == value, name
    assert module.model is model
    assert module._swapped_out_weights is None
    assert module._evaluation_method() is None
    assert dict(module.hparams) == {}
