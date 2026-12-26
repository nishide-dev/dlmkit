"""The Lightning module that trains a plain model with a diffusion method
(``DiffusionModule``) trains as the module of the composed model
(``DiffusionLanguageModule``) does, for the Transformer with MDLM and for
LLaDA, Dream, Nemotron-Labs-Diffusion, MDLM and BD3-LM with their methods
(BD3-LM on examples of whole blocks, ``block_examples``), and for SEDD
(absorbing and uniform), UDLM, Gaussian embedding diffusion (both methods),
``flung_config``'s flow and ELF, with the pairs, the examples, the tasks and the
samplers of ``tests/support/score_and_embedding_families.py`` (with AdamW, not
with Muon).

The references, and which of them are independent of the code the two
modules share:

- the composed module in the same process, with the same weights, seeds and
  batches (the procedure that recorded the baseline, run on this branch):
  the loss of every step, the final weights by mapped name, the average of
  ``EMACallback``, every field of the records of ``EvaluationCallback`` but
  the identity fields that differ by construction, the validation metrics,
  Muon's groups and settings, and a resumed run. Both modules run the same
  steps, optimizers and callbacks, so this comparison does not catch a
  regression of what they share;
- the baseline recorded at the pinned commit (``tests/plain/baseline``,
  cases ``lightning``, ``lightning_muon``, ``llada_lightning``,
  ``llada_lightning_muon``, and Muon's groups and steps in ``muon`` and
  ``llada_muon``), compared only where the environment is the recorded one
  (else skipped as not run): independent of the shared code. It has no
  training case of the other families, whose training is compared with the
  composed module's only;
- for the identity fields of the evaluation records, direct computations
  (the class, configuration and weights hashes of the network);
- for a resumed run, the uninterrupted one and the composed module's;
- for two processes under DDP (``ddp``), each process's own gradient,
  computed here from the weights it had before the step, and the composed
  module's run.

What a checkpoint of the module holds about the method is stated and
tested: the method's own tensors under ``method.`` (none for the presets),
nothing else (no hyperparameters).
"""

import importlib.util
import os
import sys
from collections.abc import Callable
from functools import cache, partial
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

import lightning as L
import pytest
import torch
from torch import Tensor, nn
from transformers import PreTrainedModel

from dlmkit._methods.method import DiffusionMethod
from dlmkit._methods.presets import llada_method, mdlm_method
from dlmkit.data import ShuffledBatches
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models import DiffusionLanguageModel
from dlmkit.samplers import Sampler
from dlmkit.training import (
    DiffusionLanguageModule,
    EMACallback,
    EvaluationCallback,
    Muon,
    muon_param_groups,
)
from dlmkit.training._lightning import DiffusionModule, _SeededModule
from dlmkit.training._seeds import seeded_step
from tests.evaluation import test_plain_evaluation as plain_evaluation
from tests.plain import test_dream_method as dream
from tests.plain import test_llada_method as llada
from tests.plain import test_mdlm_method as published_mdlm
from tests.plain import test_nemotron_method as nemotron
from tests.plain import test_transformer_mdlm as mdlm
from tests.plain.baseline import cases, record
from tests.support import published_families as families
from tests.support import score_and_embedding_families as scored
from tests.support.bits import same_values
from tests.support.bound_methods import TableSchedule, network, table_of
from tests.support.copies import on_copies
from tests.support.sessions import run_sessions

Names = Callable[[str], str]
OptimizerName = Literal["adamw", "muon"]


@pytest.fixture(autouse=True)
def _whole_blocks(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    families.give_bd3lm_whole_blocks(request, monkeypatch)
    scored.give_a_test_its_inputs(request, monkeypatch)


# --- the models -------------------------------------------------------------------


def models(
    kind: str, *, seed: int, frozen: bool = False
) -> tuple[DiffusionLanguageModel, PreTrainedModel, DiffusionMethod, Names]:
    """The composed model of the kind (as the baseline's cases build it),
    the plain network with the same weights, its method, and the composed
    module's name of each of the network's tensors. ``frozen`` freezes the
    input embedding table of both (Muon refuses a trainable one)."""
    names: Names
    if kind == "transformer":
        composed, bound = mdlm.pair(seed=seed, dropout=0.1)

        def names(name: str) -> str:
            return f"network.{name}"

    elif kind == "llada":
        composed, bound = llada.pair(seed=seed)

        def names(name: str) -> str:
            return f"network.{llada.port_name(name)}"

    elif kind == "dream":
        composed, bound = dream.pair(seed=seed)

        # Both networks have transformers' Qwen2 names.
        def names(name: str) -> str:
            return f"network.{name}"

    elif kind == "nemotron":
        composed, bound = nemotron.pair(seed=seed)

        def names(name: str) -> str:
            return f"network.{nemotron.port_name(name)}"

    elif kind in ("mdlm", "bd3lm"):
        build = published_mdlm.pair if kind == "mdlm" else families.bd3lm_pair
        composed, bound = build(seed=seed, dropout=0.1)

        def names(name: str) -> str:
            return f"network.{families.ddit_network_name(name)}"

    elif kind in scored.FAMILIES:
        family = scored.FAMILIES[kind]
        composed, bound = family.pair(seed=seed, dropout=0.1)
        names = family.composed_name
    else:
        raise ValueError(kind)
    plain = bound.network
    assert isinstance(plain, PreTrainedModel)
    # No configuration object is shared: a network may write to its own. The
    # plain embedding model's is another class, which holds the network's.
    theirs = composed.get_submodule("network").config
    assert plain.config is not theirs
    if kind in ("gaussian", "gaussian_velocity", "embedding_flow"):
        assert plain.get_submodule("network").config is not theirs
    if frozen:
        record.frozen_embedding(composed)
        table_parameter(plain).requires_grad_(False)
    return composed, plain, bound.method, names


def table_parameter(plain: nn.Module) -> nn.Parameter:
    """The one parameter of the input embedding (a DDiT's is not called
    ``weight``)."""
    assert isinstance(plain, PreTrainedModel)
    (table,) = plain.get_input_embeddings().parameters()
    return table


def renamed(weights: dict[str, Tensor], names: Names) -> dict[str, Tensor]:
    """The weights under the composed module's names, without the tensors
    that the DDiT family only stores."""
    return {names(name): v for name, v in families.ddit_shared(weights).items()}


# --- the procedure of the recorded Lightning cases, with the plain module ----------


class Losses(L.Callback):
    """The loss of every training step, as the step returned it."""

    def __init__(self) -> None:
        self.losses: list[Tensor] = []

    def on_train_batch_end(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        outputs: Any,
        batch: Any,
        batch_idx: int,
    ) -> None:
        self.losses.append(outputs["loss"].detach().clone())


def plain_lightning(
    work: Path,
    plain: nn.Module,
    method: DiffusionMethod,
    names: Names,
    optimizer: OptimizerName,
    *,
    callbacks: bool,
    sampler: Sampler,
) -> record.Outputs:
    """``record._lightning`` with ``DiffusionModule``: the same callbacks,
    seeds, trainer and batches, and the same outputs under the composed
    module's names. The identity of each evaluation record is checked here
    against direct computations on the average it evaluated."""
    outputs = record.Outputs()
    ema = EMACallback(decay=0.5)
    evaluation = EvaluationCallback(
        cases.training_tasks(),
        name="baseline",
        every_n_steps=record.TRAINING_STEPS,
        seed=60,
        sampler=sampler,
        ema=ema,
        weights_sha256=True,
    )
    module = DiffusionModule(
        plain,
        method,
        seed=61,
        learning_rate=1e-2,
        optimizer=optimizer,
    )
    losses = Losses()
    trainer = L.Trainer(
        accelerator="cpu",
        devices=1,
        max_steps=record.TRAINING_STEPS,
        default_root_dir=work,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        limit_val_batches=0,
        callbacks=[ema, evaluation, losses] if callbacks else [losses],
    )
    batches = cases.batches()
    trainer.fit(
        module,
        record._Loader([batches[i % 2] for i in range(record.TRAINING_STEPS)]),
        record._Loader(batches[:1]),
    )
    outputs.tensors["losses"] = torch.stack(losses.losses)
    record.add_weights(outputs, "weights", renamed(record.state_dict(plain), names))
    outputs.values["global_step"] = trainer.global_step
    if callbacks:
        with ema.ema_weights(module):
            record.add_weights(outputs, "ema", renamed(record.state_dict(plain), names))
            bound = method.bind(plain)
            for result in evaluation.latest.values():
                plain_evaluation.assert_bound_identity(
                    result.conditions["model"], bound, None, hashed=True
                )
        outputs.values["evaluation_step"] = evaluation.latest_step
        outputs.values["evaluation"] = record.evaluation_values(evaluation.latest)
        families.without_stored_buffers(
            plain_evaluation.models_in(outputs.values["evaluation"]), plain
        )
    return record.finish(outputs)


def assert_same_outputs(
    actual: record.Outputs, tensors: dict[str, Tensor], values: dict[str, Any]
) -> None:
    """Every tensor bit for bit, and every value (floats by their bit
    patterns); in evaluation records, all fields but the identity fields that
    differ by construction (checked on their own) and the bound record's
    method field."""
    assert sorted(actual.tensors) == sorted(tensors)
    for key, value in actual.tensors.items():
        mdlm.assert_same(value, tensors[key], key)
    assert len(plain_evaluation.models_in(actual.values)) == len(
        plain_evaluation.models_in(values)
    )
    assert same_values(
        plain_evaluation.without_identities(actual.values, bound=True),
        plain_evaluation.without_identities(values, bound=False),
    )


LIGHTNING_CASES: dict[str, tuple[str, OptimizerName, bool]] = {
    "lightning": ("transformer", "adamw", True),
    "lightning_muon": ("transformer", "muon", True),
    "llada_lightning": ("llada", "adamw", False),
    "llada_lightning_muon": ("llada", "muon", False),
}
"""The recorded Lightning cases: the kind, the optimizer, and whether the
callbacks run (the Transformer's cases only)."""
UNRECORDED_CASES: dict[str, tuple[str, OptimizerName, bool]] = {
    f"{kind}_lightning{suffix}": (kind, optimizer, kind == "mdlm")
    for kind in ("dream", "nemotron", "mdlm", "bd3lm")
    for suffix, optimizer in (("", "adamw"), ("_muon", "muon"))
}
UNRECORDED_CASES |= {
    f"{kind}_lightning": (kind, "adamw", True) for kind in scored.TRAINED
}
"""The same procedure on the models whose training the baseline does not
hold: compared with the composed module only."""
COMPOSED_CASES = LIGHTNING_CASES | UNRECORDED_CASES
KINDS = ["transformer", "llada", "dream", "nemotron", "mdlm", "bd3lm"]
TRAINED_KINDS = [*KINDS, *scored.TRAINED]
"""Every kind trained; Muon is compared for :data:`KINDS` only."""
SEEDS = {"transformer": 3, **dict.fromkeys(TRAINED_KINDS[1:], 6)}
"""The weights' seed of each kind (in the recorded Lightning cases, for the
kinds that have one)."""


def run_case(case: str, work: Path) -> tuple[record.Outputs, nn.Module]:
    kind, optimizer, callbacks = COMPOSED_CASES[case]
    _, plain, method, names = models(kind, seed=SEEDS[kind], frozen=optimizer == "muon")
    start = record.state_dict(plain)
    outputs = plain_lightning(
        work,
        plain,
        method,
        names,
        optimizer,
        callbacks=callbacks,
        sampler=scored.plain_sampler(kind),
    )
    moved = [
        k for k, v in record.state_dict(plain).items() if not torch.equal(v, start[k])
    ]
    assert moved, "the training did not move the weights"
    return outputs, plain


@pytest.mark.parametrize("case", list(COMPOSED_CASES))
def test_the_plain_module_trains_as_the_composed_module(
    case: str, tmp_path: Path
) -> None:
    kind, optimizer, callbacks = COMPOSED_CASES[case]
    with record.one_thread():
        composed, _, _, _ = models(kind, seed=SEEDS[kind], frozen=optimizer == "muon")
        expected = record.finish(
            record._lightning(
                tmp_path / "composed",
                composed,
                optimizer,
                callbacks=callbacks,
            )
        )
        actual, _ = run_case(case, tmp_path / "plain")
    assert_same_outputs(actual, expected.tensors, expected.values)
    if callbacks:
        # The average is not the final weights: it was compared on its own.
        assert any(
            not torch.equal(actual.tensors[f"ema/{k}"], actual.tensors[f"weights/{k}"])
            for k in (key.removeprefix("weights/") for key in actual.tensors)
            if f"ema/{k}" in actual.tensors
        )


# --- the baseline recorded at the pinned commit -------------------------------------


def recorded(case: str) -> tuple[dict[str, Tensor], dict[str, Any]]:
    """The recorded tensors and values of a case; skipped (not run) where the
    environment differs from the recorded one."""
    part = mdlm._holder(case)
    with record.one_thread():
        here = record.environment()
    environment = mdlm._file(part)["provenance"]["environment"]
    differences = [
        f"{name}: recorded {environment.get(name)!r}, here {here.get(name)!r}"
        for name in sorted(set(environment) | set(here))
        if environment.get(name) != here.get(name)
    ]
    if differences:
        pytest.skip(
            "not run: the environment differs from the recorded one ("
            + "; ".join(differences)
            + ")"
        )
    entry = mdlm._file(part)["cases"][case]
    stored = mdlm._tensors(part)
    return {key: stored[f"{case}/{key}"] for key in entry["tensors"]}, entry["values"]


@pytest.mark.recorded_environment
@pytest.mark.parametrize("case", list(LIGHTNING_CASES))
def test_the_plain_module_matches_the_baseline(case: str, tmp_path: Path) -> None:
    tensors, values = recorded(case)
    with record.one_thread():
        actual, _ = run_case(case, tmp_path)
    assert_same_outputs(actual, tensors, values)


def plain_muon(
    plain: nn.Module, method: DiffusionMethod, names: Names
) -> record.Outputs:
    """``record._muon`` on the plain network, its loss through the method:
    Muon's groups by name, and three steps of Muon."""
    outputs = record.Outputs()
    by_id = {id(parameter): names(name) for name, parameter in plain.named_parameters()}
    groups = muon_param_groups(plain)
    outputs.values["groups"] = [
        {
            **{key: value for key, value in group.items() if key != "params"},
            "params": [by_id[id(parameter)] for parameter in group["params"]],
        }
        for group in groups
    ]
    optimizer = Muon(groups, lr=0.02)
    plain.train()
    method.train()
    torch.manual_seed(50)
    losses = []
    for step in range(record.TRAINING_STEPS):
        optimizer.zero_grad(set_to_none=True)
        batch = cases.batches()[step % 2]
        loss = method.loss(plain, batch, generator=record.seeded(51 + step)).loss
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())
    outputs.tensors["losses"] = torch.stack(losses)
    record.add_weights(outputs, "weights", renamed(record.state_dict(plain), names))
    return record.finish(outputs)


@pytest.mark.recorded_environment
@pytest.mark.parametrize(
    ("case", "kind"), [("muon", "transformer"), ("llada_muon", "llada")]
)
def test_the_plain_muon_groups_and_steps_match_the_baseline(
    case: str, kind: str
) -> None:
    tensors, values = recorded(case)
    with record.one_thread():
        _, plain, method, names = models(kind, seed=2, frozen=True)
        actual = plain_muon(plain, method, names)
    assert_same_outputs(actual, tensors, values)


# --- Muon's groups and settings ----------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_the_muon_groups_and_settings_are_the_composed_modules(kind: str) -> None:
    composed, plain, method, names = models(kind, seed=2, frozen=True)
    options: dict[str, Any] = {
        "optimizer": "muon",
        "learning_rate": 0.02,
        "betas": (0.8, 0.95),
        "eps": 1e-6,
        "max_grad_norm": 0.5,
    }
    theirs = DiffusionLanguageModule(composed, **options).configure_optimizers()
    mine = DiffusionModule(plain, method, **options).configure_optimizers()
    assert isinstance(theirs, Muon) and isinstance(mine, Muon)
    composed_names = {id(p): name for name, p in composed.named_parameters()}
    plain_names = {id(p): names(name) for name, p in plain.named_parameters()}
    assert [g["rule"] for g in mine.param_groups] == ["muon", "adam"]
    assert len(mine.param_groups) == len(theirs.param_groups)
    for group, reference in zip(mine.param_groups, theirs.param_groups, strict=True):
        settings = {k: v for k, v in group.items() if k != "params"}
        assert settings == {k: v for k, v in reference.items() if k != "params"}
        assert settings["lr"] == 0.02 and settings["max_grad_norm"] == 0.5
        if group["rule"] == "adam":
            assert settings["betas"] == (0.8, 0.95) and settings["eps"] == 1e-6
        assert [plain_names[id(p)] for p in group["params"]] == [
            composed_names[id(p)] for p in reference["params"]
        ]
    # The frozen embedding table is in neither.
    table = table_parameter(plain)
    assert all(p is not table for g in mine.param_groups for p in g["params"])


# --- validation ---------------------------------------------------------------------


def _validated(
    trainer: L.Trainer,
    module: L.LightningModule,
    make_loader: Callable[..., Any],
    batches: list[Any],
) -> Any:
    return trainer.validate(module, make_loader(batches), verbose=False)


@pytest.mark.parametrize("kind", TRAINED_KINDS)
def test_the_validation_metrics_are_the_composed_modules(
    kind: str,
    make_trainer: Callable[..., L.Trainer],
    make_loader: Callable[..., Any],
) -> None:
    composed, plain, method, _ = models(kind, seed=SEEDS[kind])
    theirs, mine = on_copies(
        cases.batches(),
        *(
            partial(_validated, make_trainer(), module, make_loader)
            for module in (
                DiffusionLanguageModule(composed, val_seed=9),
                DiffusionModule(plain, method, val_seed=9),
            )
        ),
    )
    assert same_values(mine, theirs), (mine, theirs)
    assert "val/loss" in mine[0]


# --- resuming and what a checkpoint holds -------------------------------------------


def fit_shuffled(
    module: L.LightningModule,
    make_trainer: Callable[..., L.Trainer],
    make_loader: Callable[..., Any],
    max_steps: int,
    ckpt_path: Path | None = None,
    losses: Losses | None = None,
) -> L.Trainer:
    """Fit on the examples in batches of two (four batches an epoch) from a
    loader that keeps its position in the checkpoint."""
    trainer = make_trainer(
        max_steps=max_steps,
        limit_val_batches=0,
        callbacks=[] if losses is None else [losses],
    )
    loader = ShuffledBatches(cases.examples(), 2, seed=5, collate_fn=cases.collator())
    trainer.fit(module, loader, make_loader(cases.batches()[:1]), ckpt_path=ckpt_path)
    return trainer


@pytest.mark.parametrize("kind", TRAINED_KINDS)
def test_a_resumed_run_gives_the_weights_of_an_uninterrupted_one(
    kind: str,
    tmp_path: Path,
    make_trainer: Callable[..., L.Trainer],
    make_loader: Callable[..., Any],
) -> None:
    # Two steps, saved mid-epoch, resumed to four; with a warmup, so that the
    # scheduler's state matters, and the Transformer with dropout, so that
    # the default generator's seeding does.
    def module(entry: str) -> tuple[L.LightningModule, nn.Module, Names]:
        composed, plain, method, names = models(kind, seed=SEEDS[kind])
        options: dict[str, Any] = {"seed": 11, "learning_rate": 1e-2, "warmup_steps": 3}
        if entry == "composed":
            return DiffusionLanguageModule(composed, **options), composed, names
        return DiffusionModule(plain, method, **options), plain, names

    straight, straight_model, names = module("plain")
    straight_losses, resumed_losses = Losses(), Losses()
    uninterrupted = fit_shuffled(
        straight, make_trainer, make_loader, 4, losses=straight_losses
    )
    first, first_model, _ = module("plain")
    path = tmp_path / "step-2.ckpt"
    fit_shuffled(first, make_trainer, make_loader, 2).save_checkpoint(path)
    resumed, resumed_model, _ = module("plain")
    trainer = fit_shuffled(
        resumed, make_trainer, make_loader, 4, ckpt_path=path, losses=resumed_losses
    )
    assert trainer.global_step == 4
    # The resumed run takes the last two steps, with their losses, and ends
    # with the same state of the optimizer.
    assert len(straight_losses.losses) == 4
    assert same_values(resumed_losses.losses, straight_losses.losses[2:])
    states = [t.optimizers[0].state_dict() for t in (trainer, uninterrupted)]
    assert states[1]["state"]
    assert same_values(*states)
    # Each run had a model, and a configuration, of its own.
    configs = [m.config for m in (straight_model, first_model, resumed_model)]
    assert len({id(config) for config in configs}) == 3
    expected = record.state_dict(straight_model)
    actual = record.state_dict(resumed_model)
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        mdlm.assert_same(actual[name], value, name)
    # And the composed module's uninterrupted run.
    composed_module, composed_model, _ = module("composed")
    fit_shuffled(composed_module, make_trainer, make_loader, 4)
    reference = record.state_dict(composed_model)
    assert renamed(expected, names).keys() == reference.keys()
    for name, value in renamed(expected, names).items():
        mdlm.assert_same(value, reference[name], name)


def test_a_checkpoint_holds_the_models_and_the_methods_tensors_only(
    tmp_path: Path,
    make_trainer: Callable[..., L.Trainer],
    make_loader: Callable[..., Any],
) -> None:
    # The presets hold no tensor: their modules' state is the model's alone.
    assert mdlm_method(mask_token_id=cases.MASK).state_dict() == {}
    assert llada_method(mask_token_id=cases.MASK).state_dict() == {}
    preset = DiffusionModule(network(), mdlm_method(mask_token_id=cases.MASK))
    assert list(preset.state_dict()) == [
        f"model.{k}" for k in preset.model.state_dict()
    ]
    # A method with a buffer: it is saved under method., and restored.
    plain = network(dropout=0.0)
    method = mdlm_method(mask_token_id=cases.MASK, schedule=TableSchedule())
    module = DiffusionModule(plain, method, seed=1, learning_rate=1e-2)
    keys = [f"model.{k}" for k in plain.state_dict()] + [
        "method.process.schedule.table"
    ]
    assert list(module.state_dict()) == keys
    ema = EMACallback(decay=0.5)
    trainer = make_trainer(max_steps=2, limit_val_batches=0, callbacks=[ema])
    batches = cases.batches()
    trainer.fit(module, make_loader(batches), make_loader(batches[:1]))
    path = tmp_path / "plain.ckpt"
    trainer.save_checkpoint(path)
    checkpoint = torch.load(path, weights_only=True)
    assert "hyper_parameters" not in checkpoint
    assert dict(module.hparams) == {}
    assert list(checkpoint["state_dict"]) == keys
    for name, value in module.state_dict().items():
        mdlm.assert_same(checkpoint["state_dict"][name], value, name)
    # The average is of the model alone.
    assert list(checkpoint["ema_state_dict"]) == list(plain.state_dict())

    other = mdlm_method(mask_token_id=cases.MASK, schedule=TableSchedule())
    table_of(other).fill_(2.0)
    resumed = DiffusionModule(network(dropout=0.0), other, seed=1, learning_rate=1e-2)
    make_trainer(max_steps=3, limit_val_batches=0).fit(
        resumed, make_loader(batches), make_loader(batches[:1]), ckpt_path=path
    )
    mdlm.assert_same(table_of(other), torch.ones(3), "table")


def _saved(
    tmp_path: Path,
    make_trainer: Callable[..., L.Trainer],
    make_loader: Callable[..., Any],
    method: DiffusionMethod,
) -> tuple[Path, dict[str, Tensor]]:
    """Train a module two steps with non-default settings and save it."""
    plain = network(dropout=0.0)
    module = DiffusionModule(plain, method, seed=5, learning_rate=1e-2, warmup_steps=2)
    batches = cases.batches()
    trainer = make_trainer(max_steps=2, limit_val_batches=0)
    trainer.fit(module, make_loader(batches), make_loader(batches[:1]))
    path = tmp_path / "saved.ckpt"
    trainer.save_checkpoint(path)
    return path, module.state_dict()


def test_loading_from_a_checkpoint_needs_the_model_and_the_method(
    tmp_path: Path,
    make_trainer: Callable[..., L.Trainer],
    make_loader: Callable[..., Any],
) -> None:
    path, saved = _saved(
        tmp_path, make_trainer, make_loader, mdlm_method(mask_token_id=cases.MASK)
    )
    # No hyperparameters are saved: the constructor's arguments are missing.
    with pytest.raises(
        TypeError,
        match=r"missing 2 required positional arguments: 'model' and 'method'",
    ):
        DiffusionModule.load_from_checkpoint(path)
    loaded = DiffusionModule.load_from_checkpoint(
        path, model=network(dropout=0.0), method=mdlm_method(mask_token_id=cases.MASK)
    )
    assert loaded.state_dict().keys() == saved.keys()
    for name, value in saved.items():
        mdlm.assert_same(loaded.state_dict()[name], value, name)
    # The settings are the defaults unless they are passed again.
    assert (loaded.seed, loaded.learning_rate, loaded.warmup_steps) == (0, 3e-4, 0)
    again = DiffusionModule.load_from_checkpoint(
        path,
        model=network(dropout=0.0),
        method=mdlm_method(mask_token_id=cases.MASK),
        seed=5,
        learning_rate=1e-2,
        warmup_steps=2,
    )
    assert (again.seed, again.learning_rate, again.warmup_steps) == (5, 1e-2, 2)


def test_loading_is_strict_about_the_methods_tensors(
    tmp_path: Path,
    make_trainer: Callable[..., L.Trainer],
    make_loader: Callable[..., Any],
) -> None:
    with_buffer = tmp_path / "with"
    with_buffer.mkdir()
    path, _ = _saved(
        with_buffer,
        make_trainer,
        make_loader,
        mdlm_method(mask_token_id=cases.MASK, schedule=TableSchedule()),
    )
    with pytest.raises(
        RuntimeError, match=r"Unexpected key\(s\).*method\.process\.schedule\.table"
    ):
        DiffusionModule.load_from_checkpoint(
            path,
            model=network(dropout=0.0),
            method=mdlm_method(mask_token_id=cases.MASK),
        )
    without_buffer = tmp_path / "without"
    without_buffer.mkdir()
    path, _ = _saved(
        without_buffer, make_trainer, make_loader, mdlm_method(mask_token_id=cases.MASK)
    )
    with pytest.raises(
        RuntimeError, match=r"Missing key\(s\).*method\.process\.schedule\.table"
    ):
        DiffusionModule.load_from_checkpoint(
            path,
            model=network(dropout=0.0),
            method=mdlm_method(mask_token_id=cases.MASK, schedule=TableSchedule()),
        )


# --- the module's contract -----------------------------------------------------------


def test_the_module_holds_the_model_and_the_method_and_evaluates_with_it() -> None:
    plain = network()
    method = mdlm_method(mask_token_id=cases.MASK)
    module = DiffusionModule(plain, method)
    assert isinstance(module, _SeededModule)
    assert module.model is plain and module.method is method
    assert module._evaluation_method() is method
    assert module._swapped_out_weights is None
    assert dict(module.hparams) == {}


def test_a_frozen_parameter_of_the_method_is_held_and_not_trained() -> None:
    # The trainable ones are trained: test_plain_weighted_method.py.
    method = mdlm_method(mask_token_id=cases.MASK)
    method.objective.register_parameter("scale", nn.Parameter(torch.ones(())))
    method.objective.get_parameter("scale").requires_grad_(False)
    frozen = id(method.objective.get_parameter("scale"))
    for optimizer_name in ("adamw", "muon"):
        plain = network()
        plain.get_input_embeddings().weight.requires_grad_(False)
        module = DiffusionModule(plain, method, optimizer=optimizer_name)
        optimizer = module.configure_optimizers()
        assert isinstance(optimizer, torch.optim.Optimizer)
        trained = {id(p) for group in optimizer.param_groups for p in group["params"]}
        assert trained == {id(p) for p in plain.parameters() if p.requires_grad}
        assert frozen not in trained


def test_what_is_not_a_method_is_refused() -> None:
    with pytest.raises(TypeError, match="DiffusionMethod"):
        # Deliberately not a method: the refusal is what is tested.
        DiffusionModule(network(), object())  # ty: ignore[invalid-argument-type]


def test_a_model_that_does_not_fit_the_method_is_refused_at_construction() -> None:
    method = mdlm_method(mask_token_id=cases.VOCAB + 3)
    with pytest.raises(IncompatibleComponentsError, match="mask_token_id"):
        DiffusionModule(network(), method)


INVALID_SETTINGS: list[dict[str, Any]] = [
    {"optimizer": "sgd"},
    {"optimizer": "muon", "weight_decay": 0.1},
    {"max_grad_norm": 1.0},
    {"optimizer": "muon", "max_grad_norm": 0.0},
    {"warmup_steps": -1},
    {"warmup_offset": 1},
    {"warmup_steps": 2, "warmup_offset": True},
    {"betas": (0.9, 1.0)},
    {"eps": 0.0},
    {"seed": 1.5},
    {"val_seed": True},
]


def _refusal(build: Callable[[], Any]) -> tuple[type[BaseException], str]:
    with pytest.raises((TypeError, ValueError)) as caught:
        build()
    return caught.type, str(caught.value)


@pytest.mark.parametrize("options", INVALID_SETTINGS)
def test_invalid_settings_are_refused_as_the_composed_module_refuses_them(
    options: dict[str, Any],
) -> None:
    method = mdlm_method(mask_token_id=cases.MASK)
    theirs = _refusal(
        lambda: DiffusionLanguageModule(cases.transformer_mdlm(), **options)
    )
    mine = _refusal(lambda: DiffusionModule(network(), method, **options))
    assert mine == theirs


# --- two processes under DDP ----------------------------------------------------------

SCRIPT = Path(__file__).with_name("plain_ddp_script.py")
ROOT = Path(__file__).resolve().parents[3]
DDP_SEED = 61
DDP_STEPS = 3
SELF_CONDITIONED = {"embedding_flow": 2, "elf": 3}
"""The kinds whose loss calls the network for an estimate first when a row is
drawn to read it as its self-conditioning input, and the calls such a loss
makes in all (ELF makes two estimates, the second reading the first)."""


DDP_SECONDS = 600.0
"""The wall-clock bound of the two runs of a DDP test together."""


def _run_ddp(kind: str, output: Path) -> dict[str, list[dict[str, Any]]]:
    """Run the script for both entries at once, on the CPU only, within
    :data:`DDP_SECONDS` for both together; the saved records of each entry's
    two processes.

    The runs go through :func:`tests.support.sessions.run_sessions`: each in
    a session of its own, its output in files; whatever is still running in
    either run's process group is sent SIGTERM, then SIGKILL if it outlives
    that, before this returns or raises. The waits add up to about
    ``DDP_SECONDS`` and three times that module's ``STOP_SECONDS``; the
    cleanup is bounded, not a guarantee that every process stopped."""
    # One thread, as where the test computes each process's gradients again.
    environment = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    for name in ("MASTER_ADDR", "MASTER_PORT", "LOCAL_RANK", "NODE_RANK", "WORLD_SIZE"):
        environment.pop(name, None)
    entries = ("plain", "composed")
    for entry in entries:
        (output / entry).mkdir()
    ended = run_sessions(
        {
            entry: [sys.executable, str(SCRIPT), str(output / entry), kind, entry]
            for entry in entries
        },
        output=output,
        seconds=DDP_SECONDS,
        env=environment,
        cwd=ROOT,
    )
    records = {}
    for entry in entries:
        assert ended[entry].returncode == 0, ended[entry].stderr[-4000:]
        records[entry] = [
            torch.load(output / entry / f"rank{rank}.pt", weights_only=True)
            for rank in (0, 1)
        ]
    return records


@cache
def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("plain_ddp_script", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _local_gradients(
    kind: str, weights: dict[str, Tensor], step: int, rank: int
) -> dict[str, Tensor]:
    """The gradient of one process's loss alone at a step, from the weights
    it had before that step and the seeds the module derives for it."""
    script = _script()
    _, plain, method = script.build(kind)
    plain.load_state_dict(weights, strict=True)
    plain.train()
    method.train()
    parts = ("train", DDP_SEED, step, rank, 0)
    with seeded_step(parts, torch.device("cpu")) as generator:
        loss = method.loss(plain, script.batch(step), generator=generator).loss
    loss.backward()
    return {n: p.grad for n, p in plain.named_parameters() if p.grad is not None}


def _check_is_causal(saved: dict[str, Any]) -> None:
    """Nemotron-Labs-Diffusion sets its configuration's ``is_causal`` while a
    call with a causal structure runs. The training calls have no structure,
    so none of them did; the bound prediction with a causal structure,
    through a DDP wrapper in both processes at once, did, is the bare
    network's, and left the flag as it was."""
    assert saved["wrapped"]["is_causal"] == [False] * DDP_STEPS
    causal = saved["bound"]["causal"]
    assert causal["during"] == [True] and causal["after"] is False
    mdlm.assert_same(causal["through"], causal["bare"], "causal prediction")
    # The structure changes the prediction of the same tokens and times.
    assert not torch.equal(causal["bare"], saved["bound"]["bare"]["log_probs"])


@pytest.mark.ddp
@pytest.mark.parametrize("kind", [*KINDS, *scored.DDP])
def test_ddp_synchronises_the_gradients_and_trains_as_the_composed_module(
    kind: str, tmp_path: Path
) -> None:
    records = _run_ddp(kind, tmp_path)
    plain, composed = records["plain"], records["composed"]
    _, _, _, names = models(kind, seed=SEEDS[kind])

    for rank in (0, 1):
        # Every step went through Lightning's DDP wrapper of the module, and
        # the network was called inside it.
        for entry in (plain, composed):
            wrapped = entry[rank]["wrapped"]
            assert wrapped["ddp"] and wrapped["holds_the_module"], wrapped
            assert wrapped["wrapper"] == DDP_STEPS, wrapped
            assert wrapped["network"] == wrapped["network_inside"], wrapped
            if kind in SELF_CONDITIONED:
                most = SELF_CONDITIONED[kind] * DDP_STEPS
                assert DDP_STEPS < wrapped["network"] <= most, wrapped
            else:
                assert wrapped["network"] == DDP_STEPS, wrapped
        assert (
            plain[rank]["wrapped"]["network"] == (composed[rank]["wrapped"]["network"])
        )
        # A bound DDP-wrapped network: the declarations from inside, the call
        # through the wrapper, the bare network's prediction.
        bound = plain[rank]["bound"]
        assert bound["model_is_the_wrapper"] and bound["network_is_the_inner_model"]
        assert bound["calls"]["wrapper"] == bound["calls"]["network"] == 1
        assert bound["calls"]["network_inside"] == 1
        assert bound["through"].keys() == bound["bare"].keys() and bound["bare"]
        for field, value in bound["bare"].items():
            mdlm.assert_same(bound["through"][field], value, field)
            mdlm.assert_same(plain[0]["bound"]["through"][field], value, field)
        if kind == "nemotron":
            _check_is_causal(plain[rank])

    # DDP halves each process's gradient and then adds the two. The other
    # order, the half of the sum, gives back a subnormal that halving takes to
    # zero, and overflows for large values. The two operations on the same numbers
    # give the same bits, so the comparisons of the mean below are exact.
    first, second = (torch.tensor(given) for given in _script().GIVEN)
    halves = first / 2 + second / 2
    assert halves.tolist() == [0.0, first[1].item(), 1.5]
    assert ((first + second) / 2).tolist() == [2.0**-149, float("inf"), 1.5]
    for rank in (0, 1):
        mdlm.assert_same(plain[rank]["averaged"], halves, "DDP's average")

    for step in range(DDP_STEPS):
        steps = [plain[rank]["steps"][step] for rank in (0, 1)]
        # The processes drew different numbers: their losses differ.
        assert not torch.equal(steps[0]["loss"], steps[1]["loss"]), step
        # Each process had the same weights before the step.
        for name, value in steps[0]["weights"].items():
            mdlm.assert_same(steps[1]["weights"][name], value, name)
        with record.one_thread():
            local = [
                _local_gradients(kind, steps[0]["weights"], step, rank)
                for rank in (0, 1)
            ]
        grads = steps[0]["grads"]
        assert grads.keys() == steps[1]["grads"].keys() == local[0].keys()
        differ = False
        for name, grad in grads.items():
            # The same in both processes, and exactly the halves of each one's
            # own added: the operations of DDP, in its order.
            mdlm.assert_same(steps[1]["grads"][name], grad, f"{step}/{name}")
            mean = local[0][name] / 2 + local[1][name] / 2
            mdlm.assert_same(grad, mean, f"{step}/{name}: mean")
            differ = differ or not torch.equal(local[0][name], local[1][name])
        assert differ, step
        # As the composed module's run, in each process.
        for rank in (0, 1):
            theirs = composed[rank]["steps"][step]
            mdlm.assert_same(steps[rank]["loss"], theirs["loss"], f"{step}/loss")
            mine = renamed(steps[rank]["grads"], names)
            assert mine.keys() == theirs["grads"].keys()
            for name, grad in mine.items():
                mdlm.assert_same(grad, theirs["grads"][name], f"{step}/{name}")

    for rank in (0, 1):
        mine = renamed(plain[rank]["weights"], names)
        theirs = composed[rank]["weights"]
        assert mine.keys() == theirs.keys()
        for name, value in mine.items():
            mdlm.assert_same(value, theirs[name], name)
            mdlm.assert_same(value, renamed(plain[0]["weights"], names)[name], name)
