"""What ``DiffusionLanguageModule`` saves stays what it saved before the two
Lightning modules came to share their base: the entries of a checkpoint, the
names of the module's state (the model's under ``model.``, nothing else), no
hyperparameters, and the settings it keeps as attributes.

A regression test: it holds for the module as it was and must keep holding.
"""

import hashlib
import inspect
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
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


# --- the composed module's own code ------------------------------------------------

SOURCE_SHA256 = {
    "__init__": "b8fe8d1ee1b906d0ed2421c73fbb5646d43537bad89f426b1a2f603fa475e770",
    "on_fit_start": "1832b4b100bff740586751da93772d6eb54a4d0f7a9caedb99f41ba756bd6615",
    "training_step": "e1ed51b9231877c74d38c900b654f4cd655185cdfbd1978f7c44d69d169d9097",
    "validation_step": (
        "1956040742fd01e50139d1c8b8c59644d3d1a5f1c406f310961f31248dfdacb3"
    ),
    "_seeded": "84c3e8173bdbe8ef40e51bf3db955ee9d4fe03e5bdc2b34497e2c73c679ad1fe",
    "_step": "9305a2212b5c48773c06b60c1a68581574c1a091f7290d9e4678f47f1eb16f68",
    "configure_optimizers": (
        "89e26b41da06207431f3324ad8999a28db5d5be2bf47b5b9b591342ba40fe4fe"
    ),
}
"""The SHA-256 of the source text (``inspect.getsource``, of the function a
``contextmanager`` wraps) of the constructor and the six step methods of
``DiffusionLanguageModule``, as they were before the module for plain models
was added beside it. That module has its own copy of the steps, so this one
must not change. To regenerate after a deliberate change, print
``hashlib.sha256(inspect.getsource(f).encode()).hexdigest()`` for each
``f = DiffusionLanguageModule.__dict__[name]`` (``f.__wrapped__`` when it
has one)."""


def test_the_composed_modules_own_code_is_unchanged() -> None:
    found = {}
    for name in SOURCE_SHA256:
        function = DiffusionLanguageModule.__dict__[name]
        function = getattr(function, "__wrapped__", function)
        assert function.__qualname__ == f"DiffusionLanguageModule.{name}"
        source = inspect.getsource(function)
        found[name] = hashlib.sha256(source.encode()).hexdigest()
    assert found == SOURCE_SHA256


class SwapsTheStepOnEntry(DiffusionLanguageModule):
    """A ``_seeded`` that replaces ``self._step`` when it is entered: the
    step looked up inside the seeded context is the replacement."""

    calls: list[str]

    @contextmanager
    def _seeded(
        self, batch: Mapping[str, Any], parts: tuple[int | str, ...]
    ) -> Generator[torch.Generator]:
        with super()._seeded(batch, parts) as generator:
            original = self._step

            def step(*args: Any) -> torch.Tensor:
                self.calls.append(args[1])
                return original(*args)

            self.__dict__["_step"] = step
            try:
                yield generator
            finally:
                del self.__dict__["_step"]


def test_a_seeded_context_that_swaps_the_step_affects_that_step(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    module = SwapsTheStepOnEntry(cases.transformer_mdlm(seed=3), seed=1)
    module.calls = []
    batches = cases.batches()
    make_trainer(max_steps=2, limit_val_batches=0).fit(
        module, make_loader(batches), make_loader(batches[:1])
    )
    make_trainer().validate(module, make_loader(batches[:1]), verbose=False)
    assert module.calls == ["train", "train", "val"]


class SeededTouched(Exception):
    pass


class _Untouchable:
    """A descriptor that raises when it is read."""

    def __get__(self, instance: Any, owner: Any) -> Any:
        if instance is None:
            return self
        raise SeededTouched


class NeverSeeded(DiffusionLanguageModule):
    _seeded = _Untouchable()


def test_without_seeds_the_seeded_context_is_never_looked_up(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    model = cases.transformer_mdlm(seed=3)
    module = NeverSeeded(model, seed=None, val_seed=None)
    batches = cases.batches()
    make_trainer(max_steps=2, limit_val_batches=0).fit(
        module, make_loader(batches), make_loader(batches[:1])
    )
    metrics = make_trainer().validate(module, make_loader(batches[:1]), verbose=False)
    assert "val/loss" in metrics[0]
