"""What ``DiffusionLanguageModule`` saves stays what it saved before the two
Lightning modules came to share their base: the entries of a checkpoint, the
names of the module's state (the model's under ``model.``, nothing else), no
hyperparameters, and the settings it keeps as attributes.

A regression test: it holds for the module as it was and must keep holding.
"""

from collections.abc import Callable, Mapping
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


# --- subclasses of the composed module ---------------------------------------------

ASSIGNMENT_ORDER = [
    "_swapped_out_weights",
    "model",
    "seed",
    "val_seed",
    "learning_rate",
    "weight_decay",
    "betas",
    "eps",
    "warmup_steps",
    "warmup_offset",
    "optimizer",
    "max_grad_norm",
]
"""The order in which the module's constructor sets its attributes, read from
its source before the two Lightning modules shared their code: the base sets
``_swapped_out_weights``, then the constructor sets ``model`` and the
settings."""


class RecordsAssignments(DiffusionLanguageModule):
    """Records the names it is given in ``__setattr__``."""

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ASSIGNMENT_ORDER:
            self.__dict__.setdefault("assigned", []).append(name)
        super().__setattr__(name, value)


def test_a_subclass_sees_the_attributes_set_in_the_order_of_before() -> None:
    module = RecordsAssignments(cases.transformer_mdlm(seed=3), **SETTINGS)
    assert module.__dict__["assigned"] == ASSIGNMENT_ORDER


class HasHelpersOfItsOwn(DiffusionLanguageModule):
    """A subclass with private helpers of its own, under names that the
    module does not use for its steps; they must play no part in training
    or validation."""

    def _validation_step(self, batch: Any) -> None:
        raise AssertionError("not a step of the module")

    def _training_output(self, batch: Any) -> None:
        raise AssertionError("not a step of the module")

    def _validation_output(self, batch: Any) -> None:
        raise AssertionError("not a step of the module")


def _trained(
    cls: type[DiffusionLanguageModule],
    make_trainer: Callable[..., L.Trainer],
    make_loader: Callable[..., Any],
) -> tuple[dict[str, torch.Tensor], list[Mapping[str, float]]]:
    model = cases.transformer_mdlm(seed=3, dropout=0.1)
    module = cls(model, seed=61, learning_rate=1e-2)
    batches = cases.batches()
    make_trainer(max_steps=2, limit_val_batches=0).fit(
        module, make_loader(batches), make_loader(batches[:1])
    )
    metrics = make_trainer().validate(module, make_loader(batches), verbose=False)
    return record.state_dict(model), metrics


def test_a_subclass_with_helpers_of_its_own_trains_and_validates_as_the_module(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    weights, metrics = _trained(DiffusionLanguageModule, make_trainer, make_loader)
    own_weights, own_metrics = _trained(HasHelpersOfItsOwn, make_trainer, make_loader)
    assert own_metrics == metrics
    assert own_weights.keys() == weights.keys()
    for name, value in weights.items():
        assert torch.equal(own_weights[name], value), name
