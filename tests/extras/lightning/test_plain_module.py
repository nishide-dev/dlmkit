"""``DiffusionModule``, the Lightning module that trains a model with a diffusion
method.

Its training of the Transformer with MDLM and of LLaDA, with AdamW and with
Muon, is compared with the recorded baseline in
``tests/plain/test_weighted_baseline.py``. Here:

- for every kind of :data:`TRAINED_KINDS`: training moves the weights, the
  validation loss is the method's own on the same batch and seed, a resumed
  run gives the weights of an uninterrupted one, and (but
  ``gaussian_velocity``) two processes under DDP train with the mean of each
  process's own gradient, computed here from the weights it had before the
  step;
- the identity in the records of ``EvaluationCallback`` is that of the average
  it evaluated;
- on a tiny MDLM and a tiny ELF: training lowers the loss, the per-step seeds
  make runs reproducible, seeded validation, the optimizers and the warmup,
  bf16 parameters, prompt-completion batches;
- what a checkpoint holds about the method: its own tensors under ``method.``
  (none for the presets), nothing else (no hyperparameters).
"""

import importlib.util
import os
import shutil
import sys
from collections.abc import Callable
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any

import lightning as L
import pytest
import torch
from lightning.pytorch.callbacks import ModelCheckpoint
from torch import Tensor, nn
from transformers import PreTrainedModel

from dlmkit.data import ShuffledBatches
from dlmkit.evaluation._records import weights_sha256
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods import (
    BoundMethod,
    DiffusionMethod,
    elf_method,
    llada_method,
    mdlm_method,
)
from dlmkit.models import ELF, MDLM
from dlmkit.models.elf._plain_configuration import ELFConfig
from dlmkit.objectives import MDLMObjective
from dlmkit.training import (
    DiffusionCollator,
    DiffusionModule,
    EMACallback,
    Muon,
    derive_seed,
)
from dlmkit.training._lightning import _SeededModule
from dlmkit.training._seeds import seeded_step
from dlmkit.types import LossOutput
from tests.plain.baseline import inputs, procedures, weighted
from tests.support import bound_families as families
from tests.support.bits import same_values
from tests.support.bound_methods import TableSchedule, network, table_of
from tests.support.comparisons import assert_same
from tests.support.evaluated_training import tiny_mdlm
from tests.support.sessions import run_sessions


@pytest.fixture(autouse=True)
def _its_inputs(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    families.give_a_test_its_inputs(request, monkeypatch)


# --- the models -------------------------------------------------------------------

KINDS = ["transformer", "llada", "dream", "nemotron", "mdlm", "bd3lm"]
SCORED_KINDS = ["sedd", "sedd_uniform", "udlm", "gaussian", "embedding_flow", "elf"]
TRAINED_KINDS = [*KINDS, *SCORED_KINDS, "gaussian_velocity"]
"""Every kind trained, by its name in ``bound_families``; Muon is checked for
:data:`KINDS` only, and ``gaussian_velocity`` is not run under DDP."""
SEEDS = {"transformer": 3, **dict.fromkeys(TRAINED_KINDS[1:], 6)}
"""The weights' seed of each kind."""


def model_of(kind: str) -> BoundMethod:
    return families.bound(kind, SEEDS[kind], dropout=0.1)


def table_parameter(model: nn.Module) -> nn.Parameter:
    """The one parameter of the input embedding (a DDiT's is not called
    ``weight``)."""
    assert isinstance(model, PreTrainedModel)
    (table,) = model.get_input_embeddings().parameters()
    return table


# --- training ----------------------------------------------------------------------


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


@pytest.mark.parametrize("kind", TRAINED_KINDS)
def test_training_moves_the_weights_and_the_average_is_evaluated(
    kind: str, tmp_path: Path
) -> None:
    bound = model_of(kind)
    start = procedures.state_dict(bound)
    callbacks = kind != "bd3lm"
    with procedures.one_thread():
        outputs = weighted._lightning(tmp_path, bound, "adamw", callbacks=callbacks)
    assert outputs.values["global_step"] == procedures.TRAINING_STEPS
    assert bool(torch.isfinite(outputs.tensors["losses"]).all())
    final = procedures.state_dict(bound)
    assert any(not torch.equal(v, start[k]) for k, v in final.items()), (
        "the training did not move the weights"
    )
    # BD3-LM's objective needs a structure that the bound among the tasks of the
    # callbacks does not build.
    if not callbacks:
        return
    average = {
        key.removeprefix("ema/"): value
        for key, value in outputs.tensors.items()
        if key.startswith("ema/")
    }
    assert average.keys() == final.keys()
    assert any(not torch.equal(v, final[k]) for k, v in average.items())
    # The records name the model inside the bound one, with the average's hash.
    bound.load_state_dict(average)
    hashed = weights_sha256(bound.network)
    cls = type(bound.network)
    records = outputs.values["evaluation"]
    assert set(records) == set(inputs.training_tasks())
    for label, result in records.items():
        identity = result["conditions"]["model"]
        assert identity["class"] == f"{cls.__module__}.{cls.__qualname__}", label
        assert identity["weights_sha256"] == hashed, label
        assert identity["method"]["time_input"] == bound.method.time_input, label


# --- Muon's groups and settings ----------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_the_muon_groups_and_settings(kind: str) -> None:
    bound = families.bound(kind, 2, dropout=0.1)
    table = table_parameter(bound.network)
    table.requires_grad_(False)  # Muon refuses a trainable table
    optimizer = DiffusionModule(
        bound.network,
        bound.method,
        optimizer="muon",
        learning_rate=0.02,
        betas=(0.8, 0.95),
        eps=1e-6,
        max_grad_norm=0.5,
    ).configure_optimizers()
    assert isinstance(optimizer, Muon)
    matrices, rest = optimizer.param_groups
    assert (matrices["rule"], rest["rule"]) == ("muon", "adam")
    for group in optimizer.param_groups:
        assert group["lr"] == 0.02 and group["max_grad_norm"] == 0.5
    assert rest["betas"] == (0.8, 0.95) and rest["eps"] == 1e-6
    # Every trainable parameter once; the frozen embedding table in neither.
    taken = [id(p) for group in optimizer.param_groups for p in group["params"]]
    trainable = [id(p) for p in bound.network.parameters() if p.requires_grad]
    assert sorted(taken) == sorted(trainable)
    assert id(table) not in taken


# --- validation ---------------------------------------------------------------------


@pytest.mark.parametrize("kind", TRAINED_KINDS)
def test_the_validation_metrics_are_the_methods_loss(
    kind: str,
    make_trainer: Callable[..., L.Trainer],
    make_loader: Callable[..., Any],
) -> None:
    bound, own = model_of(kind), model_of(kind).eval()
    (validated,) = make_trainer().validate(
        DiffusionModule(bound.network, bound.method, val_seed=9),
        make_loader(inputs.batches()[:1]),
        verbose=False,
    )
    parts = ("val", 9, 0, 0, 0)
    with torch.no_grad(), seeded_step(parts, torch.device("cpu")) as generator:
        expected = own(**inputs.batches()[0], generator=generator)
    assert expected.loss is not None
    assert same_values(validated["val/loss"], expected.loss.item())
    for name, value in (expected.metrics or {}).items():
        assert same_values(validated[f"val/{name}"], float(value)), name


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
    loader = ShuffledBatches(inputs.examples(), 2, seed=5, collate_fn=inputs.collator())
    trainer.fit(module, loader, make_loader(inputs.batches()[:1]), ckpt_path=ckpt_path)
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
    def module() -> tuple[DiffusionModule, PreTrainedModel]:
        bound = model_of(kind)
        made = DiffusionModule(
            bound.network, bound.method, seed=11, learning_rate=1e-2, warmup_steps=3
        )
        assert isinstance(bound.network, PreTrainedModel)
        return made, bound.network

    straight, straight_model = module()
    straight_losses, resumed_losses = Losses(), Losses()
    uninterrupted = fit_shuffled(
        straight, make_trainer, make_loader, 4, losses=straight_losses
    )
    first, first_model = module()
    path = tmp_path / "step-2.ckpt"
    fit_shuffled(first, make_trainer, make_loader, 2).save_checkpoint(path)
    resumed, resumed_model = module()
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
    expected = procedures.state_dict(straight_model)
    actual = procedures.state_dict(resumed_model)
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        assert_same(actual[name], value, name)


def test_a_checkpoint_holds_the_models_and_the_methods_tensors_only(
    tmp_path: Path,
    make_trainer: Callable[..., L.Trainer],
    make_loader: Callable[..., Any],
) -> None:
    # The presets hold no tensor: their modules' state is the model's alone.
    assert mdlm_method(mask_token_id=inputs.MASK).state_dict() == {}
    assert llada_method(mask_token_id=inputs.MASK).state_dict() == {}
    preset = DiffusionModule(network(), mdlm_method(mask_token_id=inputs.MASK))
    assert list(preset.state_dict()) == [
        f"model.{k}" for k in preset.model.state_dict()
    ]
    # A method with a buffer: it is saved under method., and restored.
    plain = network(dropout=0.0)
    method = mdlm_method(mask_token_id=inputs.MASK, schedule=TableSchedule())
    module = DiffusionModule(plain, method, seed=1, learning_rate=1e-2)
    keys = [f"model.{k}" for k in plain.state_dict()] + [
        "method.process.schedule.table"
    ]
    assert list(module.state_dict()) == keys
    ema = EMACallback(decay=0.5)
    trainer = make_trainer(max_steps=2, limit_val_batches=0, callbacks=[ema])
    batches = inputs.batches()
    trainer.fit(module, make_loader(batches), make_loader(batches[:1]))
    path = tmp_path / "plain.ckpt"
    trainer.save_checkpoint(path)
    checkpoint = torch.load(path, weights_only=True)
    assert list(checkpoint) == [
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
    assert "hyper_parameters" not in checkpoint
    assert dict(module.hparams) == {}
    assert list(checkpoint["state_dict"]) == keys
    for name, value in module.state_dict().items():
        assert_same(checkpoint["state_dict"][name], value, name)
    # The average is of the model alone.
    assert list(checkpoint["ema_state_dict"]) == list(plain.state_dict())

    other = mdlm_method(mask_token_id=inputs.MASK, schedule=TableSchedule())
    table_of(other).fill_(2.0)
    resumed = DiffusionModule(network(dropout=0.0), other, seed=1, learning_rate=1e-2)
    make_trainer(max_steps=3, limit_val_batches=0).fit(
        resumed, make_loader(batches), make_loader(batches[:1]), ckpt_path=path
    )
    assert_same(table_of(other), torch.ones(3), "table")


def _saved(
    tmp_path: Path,
    make_trainer: Callable[..., L.Trainer],
    make_loader: Callable[..., Any],
    method: DiffusionMethod,
) -> tuple[Path, dict[str, Tensor]]:
    """Train a module two steps with non-default settings and save it."""
    plain = network(dropout=0.0)
    module = DiffusionModule(plain, method, seed=5, learning_rate=1e-2, warmup_steps=2)
    batches = inputs.batches()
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
        tmp_path, make_trainer, make_loader, mdlm_method(mask_token_id=inputs.MASK)
    )
    # No hyperparameters are saved: the constructor's arguments are missing.
    with pytest.raises(
        TypeError,
        match=r"missing 2 required positional arguments: 'model' and 'method'",
    ):
        DiffusionModule.load_from_checkpoint(path)
    loaded = DiffusionModule.load_from_checkpoint(
        path, model=network(dropout=0.0), method=mdlm_method(mask_token_id=inputs.MASK)
    )
    assert loaded.state_dict().keys() == saved.keys()
    for name, value in saved.items():
        assert_same(loaded.state_dict()[name], value, name)
    # The settings are the defaults unless they are passed again.
    assert (loaded.seed, loaded.learning_rate, loaded.warmup_steps) == (0, 3e-4, 0)
    again = DiffusionModule.load_from_checkpoint(
        path,
        model=network(dropout=0.0),
        method=mdlm_method(mask_token_id=inputs.MASK),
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
        mdlm_method(mask_token_id=inputs.MASK, schedule=TableSchedule()),
    )
    with pytest.raises(
        RuntimeError, match=r"Unexpected key\(s\).*method\.process\.schedule\.table"
    ):
        DiffusionModule.load_from_checkpoint(
            path,
            model=network(dropout=0.0),
            method=mdlm_method(mask_token_id=inputs.MASK),
        )
    without_buffer = tmp_path / "without"
    without_buffer.mkdir()
    path, _ = _saved(
        without_buffer,
        make_trainer,
        make_loader,
        mdlm_method(mask_token_id=inputs.MASK),
    )
    with pytest.raises(
        RuntimeError, match=r"Missing key\(s\).*method\.process\.schedule\.table"
    ):
        DiffusionModule.load_from_checkpoint(
            path,
            model=network(dropout=0.0),
            method=mdlm_method(mask_token_id=inputs.MASK, schedule=TableSchedule()),
        )


# --- the module's contract -----------------------------------------------------------


def test_the_module_holds_the_model_and_the_method_and_evaluates_with_it() -> None:
    plain = network()
    method = mdlm_method(mask_token_id=inputs.MASK)
    module = DiffusionModule(plain, method)
    assert isinstance(module, _SeededModule)
    assert module.model is plain and module.method is method
    assert module._evaluation_method() is method
    assert module._swapped_out_weights is None
    assert dict(module.hparams) == {}


def test_a_frozen_parameter_of_the_method_is_held_and_not_trained() -> None:
    # The trainable ones are trained: test_plain_weighted_method.py.
    method = mdlm_method(mask_token_id=inputs.MASK)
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


def test_the_settings_are_kept_as_attributes() -> None:
    settings: dict[str, Any] = {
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
    module = DiffusionModule(
        network(), mdlm_method(mask_token_id=inputs.MASK), **settings
    )
    assert {name: getattr(module, name) for name in settings} == settings


def test_what_is_not_a_method_is_refused() -> None:
    with pytest.raises(TypeError, match="DiffusionMethod"):
        # Deliberately not a method: the refusal is what is tested.
        DiffusionModule(network(), object())  # ty: ignore[invalid-argument-type]


def test_a_model_that_does_not_fit_the_method_is_refused_at_construction() -> None:
    method = mdlm_method(mask_token_id=inputs.VOCAB + 3)
    with pytest.raises(IncompatibleComponentsError, match="mask_token_id"):
        DiffusionModule(network(), method)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"optimizer": "sgd"}, "optimizer must be"),
        ({"optimizer": "muon", "weight_decay": 0.1}, "weight_decay must be 0"),
        ({"max_grad_norm": 1.0}, "only with optimizer='muon'"),
        ({"optimizer": "muon", "max_grad_norm": 0.0}, "finite and positive"),
        ({"warmup_steps": -1}, "non-negative"),
        ({"warmup_offset": 1}, "without warmup"),
        ({"betas": (0.9, 1.0)}, "betas"),
        ({"eps": 0.0}, "eps"),
    ],
)
def test_invalid_settings_are_rejected(options: dict[str, Any], message: str) -> None:
    method = mdlm_method(mask_token_id=inputs.MASK)
    with pytest.raises(ValueError, match=message):
        DiffusionModule(network(), method, **options)


@pytest.mark.parametrize(
    "options",
    [{"warmup_steps": 2, "warmup_offset": True}, {"seed": 1.5}, {"val_seed": True}],
)
def test_seeds_and_the_warmup_offset_must_be_integers(options: dict[str, Any]) -> None:
    method = mdlm_method(mask_token_id=inputs.MASK)
    with pytest.raises(TypeError, match=f"^{list(options)[-1]} must be an integer"):
        DiffusionModule(network(), method, **options)


# --- a tiny MDLM and a tiny ELF ------------------------------------------------------

VOCAB = 64  # the mask token is 63


def _network_of(bound: BoundMethod) -> PreTrainedModel:
    assert isinstance(bound.network, PreTrainedModel)
    return bound.network


def _elf() -> BoundMethod:
    torch.manual_seed(0)
    config = ELFConfig(
        encoder={
            "model_type": "t5",
            "vocab_size": VOCAB,
            "d_model": 16,
            "d_kv": 4,
            "d_ff": 32,
            "num_layers": 2,
            "num_heads": 4,
            "dropout_rate": 0.0,
        },
        allow_random_encoder=True,
        vocab_size=60,
        hidden_size=32,
        num_layers=2,
        num_heads=2,
        max_position_embeddings=16,
        bottleneck_dim=4,
    )
    return elf_method().bind(ELF(config))


def _rows(count: int = 8, length: int = 12) -> Tensor:
    """Learnable data: each row counts up from its own start, modulo 60 (the
    ELF model's vocabulary; the MDLM mask token is 63)."""
    start = torch.arange(count)[:, None] * 7
    return (start + torch.arange(length)) % 60


def _batches(num: int = 4) -> list[dict[str, Tensor]]:
    ids = _rows()
    return [{"input_ids": ids[(i % 2) * 4 : (i % 2) * 4 + 4]} for i in range(num)]


def _module(bound: BoundMethod, **options: Any) -> DiffusionModule:
    return DiffusionModule(bound.network, bound.method, **options)


def _state(model: torch.nn.Module) -> dict[str, Tensor]:
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


def _same(a: dict[str, Tensor], b: dict[str, Tensor]) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def mean_loss(model: BoundMethod, ids: Tensor) -> float:
    model.eval()
    with torch.no_grad():
        losses = [
            model(input_ids=ids, generator=torch.Generator().manual_seed(k)).loss
            for k in range(8)
        ]
    return float(torch.stack([loss for loss in losses if loss is not None]).mean())


def test_training_lowers_the_loss(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    model = tiny_mdlm(dropout=0.0)
    before = mean_loss(model, _rows())
    trainer = make_trainer(max_steps=60)
    trainer.fit(
        _module(model, learning_rate=3e-3),
        make_loader(_batches(60)),
        make_loader(_batches(1)),
    )
    after = mean_loss(model, _rows())
    assert trainer.global_step == 60
    assert after < before - 0.5, (before, after)


def _fit(
    make_trainer: Callable[..., L.Trainer],
    make_loader: Callable[..., Any],
    *,
    seed: int,
    steps: int = 3,
    validate_every: int | None = None,
    **trainer_options: Any,
) -> dict[str, Tensor]:
    # Dropout on, so that the default generators matter too.
    model = tiny_mdlm(dropout=0.1)
    options: dict[str, Any] = {"max_steps": steps, **trainer_options}
    if validate_every is None:
        options["limit_val_batches"] = 0
    else:
        options.update(val_check_interval=validate_every, check_val_every_n_epoch=None)
    make_trainer(**options).fit(
        _module(model, seed=seed, learning_rate=1e-2),
        make_loader(_batches(steps * 2)),
        make_loader(_batches(2)),
    )
    return _state(model)


def test_two_runs_with_one_seed_give_identical_weights(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    first = _fit(make_trainer, make_loader, seed=3)
    second = _fit(make_trainer, make_loader, seed=3)
    other = _fit(make_trainer, make_loader, seed=4)
    assert _same(first, second)
    assert not _same(first, other)


def test_training_draws_do_not_depend_on_validation(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    without = _fit(make_trainer, make_loader, seed=3, steps=4)
    with_validation = _fit(make_trainer, make_loader, seed=3, steps=4, validate_every=1)
    assert _same(without, with_validation)


class _Recording(MDLMObjective):
    """MDLM's objective, recording each generator it is called with,
    and the first number drawn from the default generator."""

    def __init__(self) -> None:
        super().__init__()
        self.generators: list[torch.Generator | None] = []
        self.default_draws: list[float] = []

    def forward(self, model: Any, *args: Any, **kwargs: Any) -> LossOutput:
        self.generators.append(kwargs["generator"])
        self.default_draws.append(float(torch.rand(())))
        return super().forward(model, *args, **kwargs)


def _recorded(recording: _Recording) -> BoundMethod:
    network = tiny_mdlm(dropout=0.0).network
    return mdlm_method(mask_token_id=VOCAB - 1, objective=recording).bind(network)


def test_each_step_draws_from_the_seeds_of_its_step_and_micro_batch(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    recording = _Recording()
    module = _module(_recorded(recording), seed=5)
    before = torch.random.get_rng_state()
    make_trainer(max_steps=2, accumulate_grad_batches=2, limit_val_batches=0).fit(
        module,
        make_loader(_batches(4)),
        make_loader(_batches(1)),
    )
    # The steps restored the default generator: the fit left it as it was
    # (the batches come from a plain iterable, which draws nothing).
    assert torch.equal(torch.random.get_rng_state(), before)
    parts = [(step, micro) for step in range(2) for micro in range(2)]
    seeds = [g.initial_seed() for g in recording.generators if g is not None]
    assert seeds == [
        derive_seed("train", 5, step, 0, micro, "generator") for step, micro in parts
    ]
    # The default generators are seeded from the same parts in another stream
    # and restored after each step.
    expected = []
    for step, micro in parts:
        torch.manual_seed(derive_seed("train", 5, step, 0, micro, "default"))
        expected.append(float(torch.rand(())))
    assert recording.default_draws == expected


def test_without_a_seed_the_steps_draw_from_the_default_generators(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    recording = _Recording()
    make_trainer(max_steps=1, limit_val_batches=0).fit(
        _module(_recorded(recording), seed=None),
        make_loader(_batches(1)),
        make_loader(_batches(1)),
    )
    assert recording.generators == [None]


def test_the_rank_is_part_of_the_seed() -> None:
    assert derive_seed("train", 0, 0, 0, 0) != derive_seed("train", 0, 0, 1, 0)
    assert derive_seed("train", 1, 0, 0, 0) != derive_seed("train", 0, 1, 0, 0)
    with pytest.raises(TypeError, match="int or str"):
        derive_seed("train", True)


def test_seeded_validation_is_a_function_of_the_weights(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    module = _module(tiny_mdlm(dropout=0.0), val_seed=1)
    trainer = make_trainer()
    first = trainer.validate(module, make_loader(_batches(2)), verbose=False)
    second = trainer.validate(module, make_loader(_batches(2)), verbose=False)
    other = make_trainer().validate(
        _module(tiny_mdlm(dropout=0.0), val_seed=2),
        make_loader(_batches(2)),
        verbose=False,
    )
    assert first == second
    assert first[0]["val/loss"] != other[0]["val/loss"]


def test_fit_puts_a_loaded_model_in_training_mode(
    tmp_path: Path,
    make_trainer: Callable[..., L.Trainer],
    make_loader: Callable[..., Any],
) -> None:
    bound = tiny_mdlm(dropout=0.1)
    _network_of(bound).save_pretrained(tmp_path / "model")
    model = MDLM.from_pretrained(tmp_path / "model")
    assert not model.training
    make_trainer(max_steps=1, limit_val_batches=0).fit(
        DiffusionModule(model, bound.method),
        make_loader(_batches(1)),
        make_loader(_batches(1)),
    )
    assert all(module.training for module in model.modules())
    assert all(module.training for module in bound.method.modules())


def test_metrics_are_logged(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    trainer = make_trainer(max_steps=1, limit_val_batches=0)
    trainer.fit(
        _module(tiny_mdlm(dropout=0.0)),
        make_loader(_batches(1)),
        make_loader(_batches(1)),
    )
    assert "train/loss" in trainer.logged_metrics
    assert len(trainer.logged_metrics) > 1


def test_a_configuration_that_returns_tuples_still_trains(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    # A saved configuration may hold return_dict=False, which
    # transformers' models honour; the module reads the output's
    # fields whatever it says.
    model = tiny_mdlm(dropout=0.0)
    _network_of(model).config.return_dict = False
    trainer = make_trainer(max_steps=2)
    trainer.fit(
        _module(model),
        make_loader(_batches(2)),
        make_loader(_batches(1)),
    )
    assert trainer.global_step == 2
    assert "train/loss" in trainer.logged_metrics
    assert "val/loss" in trainer.logged_metrics


def test_a_batch_must_be_a_mapping() -> None:
    module = _module(tiny_mdlm(dropout=0.0))
    with pytest.raises(TypeError, match="mapping"):
        module._step(_rows(), "train", None)  # ty: ignore[invalid-argument-type]


class _LearningRates(L.Callback):
    def __init__(self) -> None:
        self.rates: list[list[float]] = []

    def on_train_batch_start(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        batch: Any,
        batch_idx: int,
    ) -> None:
        optimizer = trainer.optimizers[0]
        self.rates.append([group["lr"] for group in optimizer.param_groups])


@pytest.mark.parametrize(("offset", "first"), [(0, 0.0), (1, 0.25)])
def test_warmup(
    make_trainer: Callable[..., L.Trainer],
    make_loader: Callable[..., Any],
    offset: int,
    first: float,
) -> None:
    rates = _LearningRates()
    make_trainer(max_steps=6, limit_val_batches=0, callbacks=[rates]).fit(
        _module(
            tiny_mdlm(dropout=0.0),
            learning_rate=1.0,
            warmup_steps=4,
            warmup_offset=offset,
        ),
        make_loader(_batches(6)),
        make_loader(_batches(1)),
    )
    expected = [min(1.0, (k + offset) / 4) for k in range(6)]
    assert [r[0] for r in rates.rates] == pytest.approx(expected)
    assert rates.rates[0][0] == first


def test_adamw_trains_only_the_trainable_parameters() -> None:
    model = tiny_mdlm(dropout=0.0)
    _network_of(model).get_input_embeddings().requires_grad_(False)
    optimizer = _module(model, weight_decay=0.1).configure_optimizers()
    assert isinstance(optimizer, torch.optim.AdamW)
    (group,) = optimizer.param_groups
    trainable = [p for p in model.parameters() if p.requires_grad]
    assert len(group["params"]) == len(trainable) < len(list(model.parameters()))
    assert group["weight_decay"] == 0.1


def test_muon_trains_the_elf_preset(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    # ELF's preset trains with Muon on the Linear weights and Adam on the rest,
    # clipped inside the optimizer; the frozen encoder is left out.
    model = _elf()
    module = _module(model, optimizer="muon", learning_rate=1e-3, max_grad_norm=1.0)
    optimizer = module.configure_optimizers()
    assert isinstance(optimizer, Muon)
    rules = {group["rule"] for group in optimizer.param_groups}
    assert rules == {"muon", "adam"}
    in_optimizer = {id(p) for g in optimizer.param_groups for p in g["params"]}
    encoder = model.network.get_submodule("encoder")
    assert in_optimizer.isdisjoint(id(p) for p in encoder.parameters())

    frozen = _state(encoder)
    trained = _state(model.network)
    make_trainer(max_steps=2, limit_val_batches=0).fit(
        module, make_loader(_batches(2)), make_loader(_batches(1))
    )
    assert _same(frozen, _state(encoder))
    assert not _same(trained, _state(model.network))
    # The encoder's modules are the only ones left in eval mode.
    eval_modules = [m for m in model.modules() if not m.training]
    assert eval_modules == list(encoder.modules())


def test_muon_refuses_the_trainers_clipping(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    module = _module(_elf(), optimizer="muon")
    with pytest.raises(ValueError, match="gradient_clip_val"):
        make_trainer(max_steps=1, gradient_clip_val=1.0, limit_val_batches=0).fit(
            module, make_loader(_batches(1)), make_loader(_batches(1))
        )


@pytest.mark.parametrize("name", ["mdlm", "elf"])
def test_a_bf16_step_without_autocast(
    name: str,
    make_trainer: Callable[..., L.Trainer],
    make_loader: Callable[..., Any],
) -> None:
    model = tiny_mdlm(dropout=0.0) if name == "mdlm" else _elf()
    options: dict[str, Any] = (
        {} if name == "mdlm" else {"optimizer": "muon", "max_grad_norm": 1.0}
    )
    module = _module(model, learning_rate=1e-3, **options)
    before = _state(model.network)
    trainer = make_trainer(max_steps=2, precision="bf16-true", limit_val_batches=0)
    trainer.fit(module, make_loader(_batches(2)), make_loader(_batches(1)))
    after = _state(model.network)
    assert {p.dtype for p in model.parameters()} == {torch.bfloat16}
    assert bool(torch.isfinite(trainer.logged_metrics["train/loss"]))
    assert not _same({k: v.to(torch.bfloat16) for k, v in before.items()}, after)


def test_prompt_completion_batches_keep_the_prompt_clean(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    collate = DiffusionCollator(pad_token_id=0)
    examples = [
        {"prompt_ids": [5, 6, 7], "completion_ids": [8, 9, 10, 11]},
        {"prompt_ids": [1, 2], "completion_ids": [3]},
    ]
    batch = collate(examples)
    model = tiny_mdlm(dropout=0.0)
    seen: list[Tensor] = []
    predict = BoundMethod.predict

    def recording(bound: BoundMethod, state: Any) -> Any:
        seen.append(state.x)
        return predict(bound, state)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(BoundMethod, "predict", recording)
        make_trainer(max_steps=3, limit_val_batches=0).fit(
            _module(model),
            make_loader([batch] * 3),
            make_loader([batch]),
        )
    assert len(seen) == 3
    context = (batch["labels"] == -100) & batch["attention_mask"].bool()
    target = (batch["labels"] != -100) & batch["attention_mask"].bool()
    mask_token = 63
    for x in seen:
        # The context reaches the network clean; the targets are noised.
        assert torch.equal(x[context], batch["input_ids"][context])
    assert any(bool((x[target] == mask_token).any()) for x in seen)


def test_a_seeded_step_restores_the_default_generator() -> None:
    before = torch.random.get_rng_state()
    with seeded_step(("train", 0, 0, 0, 0), torch.device("cpu")) as generator:
        inside = float(torch.rand(()))
        drawn = float(torch.rand((), generator=generator))
    assert torch.equal(torch.random.get_rng_state(), before)
    torch.manual_seed(derive_seed("train", 0, 0, 0, 0, "default"))
    assert inside == float(torch.rand(()))
    expected = torch.Generator().manual_seed(
        derive_seed("train", 0, 0, 0, 0, "generator")
    )
    assert drawn == float(torch.rand((), generator=expected))


def test_a_seeded_step_restores_the_default_generator_when_it_raises() -> None:
    before = torch.random.get_rng_state()
    with (
        pytest.raises(RuntimeError, match="inside"),
        seeded_step(("train", 0, 0, 0, 0), torch.device("cpu")),
    ):
        torch.rand(3)
        raise RuntimeError("inside")
    assert torch.equal(torch.random.get_rng_state(), before)


def _input_ids(rows: list[Tensor]) -> dict[str, Tensor]:
    return {"input_ids": torch.stack(rows)}


class _Batches(L.Callback):
    """Records the rows of every training batch, by global step and
    micro-batch."""

    def __init__(self) -> None:
        self.read: list[tuple[int, list[list[int]]]] = []

    def on_train_batch_start(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        batch: Any,
        batch_idx: int,
    ) -> None:
        self.read.append((trainer.global_step, batch["input_ids"].tolist()))


def _fit_shuffled(
    root: Path,
    make_trainer: Callable[..., L.Trainer],
    make_loader: Callable[..., Any],
    max_steps: int,
    ckpt_path: Path | None = None,
    **options: Any,
) -> tuple[L.Trainer, _Batches]:
    # Dropout on and two batches per optimizer step; ShuffledBatches keeps
    # its position in its state, which Lightning saves in the checkpoint.
    # Ten rows in batches of two give five batches per epoch, and Lightning
    # steps on the last batch of an epoch alone: steps 1-3 read epoch 0,
    # steps 4-6 epoch 1, and the order changes every epoch.
    ids = torch.randint(0, 60, (10, 12), generator=torch.Generator().manual_seed(3))
    recorder = _Batches()
    trainer = make_trainer(
        max_steps=max_steps,
        accumulate_grad_batches=2,
        limit_val_batches=0,
        default_root_dir=root,
        callbacks=[recorder, *options.pop("callbacks", [])],
        **options,
    )
    module = _module(
        tiny_mdlm(dropout=0.1), seed=11, learning_rate=1e-2, warmup_steps=3
    )
    loader = ShuffledBatches(ids, 2, seed=5, collate_fn=_input_ids)
    trainer.fit(module, loader, make_loader(_batches(1)), ckpt_path=ckpt_path)
    return trainer, recorder


def _after(recorder: _Batches, step: int) -> list[tuple[int, list[list[int]]]]:
    return [(g, rows) for g, rows in recorder.read if g >= step]


@pytest.mark.parametrize(
    "stop",
    [
        pytest.param(1, id="mid-epoch"),
        pytest.param(3, id="end-of-epoch"),
        pytest.param(4, id="mid-second-epoch"),
    ],
)
def test_a_resumed_run_gives_the_batches_and_weights_of_an_uninterrupted_one(
    tmp_path: Path,
    make_trainer: Callable[..., L.Trainer],
    make_loader: Callable[..., Any],
    stop: int,
) -> None:
    # The run is interrupted after optimizer step ``stop`` and resumed from
    # two kinds of checkpoint: the one Lightning's ModelCheckpoint saved
    # during the uninterrupted run, and one saved after ``fit`` stopped at
    # ``max_steps``. A resumed run has the ModelCheckpoint of the run that
    # saved its checkpoint, as Lightning asks, with its directory emptied
    # (Lightning warns about a directory that is not empty).
    def fit(saves: str, max_steps: int, checkpoint: Path | None = None) -> Any:
        directory = tmp_path / saves
        if checkpoint is not None:
            shutil.rmtree(directory)
        saver = ModelCheckpoint(dirpath=directory, every_n_train_steps=1, save_top_k=-1)
        return _fit_shuffled(
            tmp_path / "root",
            make_trainer,
            make_loader,
            max_steps,
            checkpoint,
            callbacks=[saver],
            enable_checkpointing=True,
        )

    uninterrupted, read = fit("uninterrupted", 8)
    (during_fit,) = (tmp_path / "uninterrupted").glob(f"*-step={stop}.ckpt")
    during_fit = during_fit.rename(tmp_path / "during-fit.ckpt")
    first, _ = fit("first", stop)
    after_fit = tmp_path / "after-fit.ckpt"
    first.save_checkpoint(after_fit)
    expected = _state(uninterrupted.lightning_module.get_submodule("model"))
    for saves, checkpoint in (("uninterrupted", during_fit), ("first", after_fit)):
        resumed, resumed_read = fit(saves, 8, checkpoint)
        assert resumed.global_step == uninterrupted.global_step == 8
        assert resumed_read.read == _after(read, stop)
        assert _same(_state(resumed.lightning_module.get_submodule("model")), expected)


class _Gradients(L.Callback):
    def __init__(self) -> None:
        self.grads: dict[str, Tensor] = {}

    def on_before_optimizer_step(
        self, trainer: L.Trainer, pl_module: L.LightningModule, optimizer: Any
    ) -> None:
        model = pl_module.get_submodule("model")
        self.grads = {
            n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None
        }


def test_accumulated_micro_batches_average_their_means(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    # Each forward returns the mean over its batch's target tokens; gradient
    # accumulation averages those means, whatever the numbers of target tokens
    # (here 2 and 24). It is not one mean over all the target tokens of the
    # optimizer step: changing that is a decision, and this test then changes.
    ids = _rows(4, 12)
    few = {"input_ids": ids[:2], "labels": ids[:2].clone()}
    few["labels"][:, 1:] = -100  # one target token per row
    many = {"input_ids": ids[2:], "labels": ids[2:].clone()}  # 12 per row
    gradients = _Gradients()
    make_trainer(
        max_steps=1,
        accumulate_grad_batches=2,
        limit_val_batches=0,
        callbacks=[gradients],
    ).fit(
        _module(tiny_mdlm(dropout=0.0), seed=2),
        make_loader([few, many]),
        make_loader([few]),
    )

    local = []
    for micro, batch in enumerate((few, many)):
        model = tiny_mdlm(dropout=0.0).train()
        with seeded_step(("train", 2, 0, 0, micro), torch.device("cpu")) as g:
            model(**batch, generator=g).loss.backward()
        local.append(
            {
                n: p.grad
                for n, p in model.network.named_parameters()
                if p.grad is not None
            }
        )
    weighted_differs = False
    for name, grad in gradients.grads.items():
        mean_of_means = (local[0][name] + local[1][name]) / 2
        torch.testing.assert_close(grad, mean_of_means, rtol=1e-5, atol=1e-7)
        per_token = (2 * local[0][name] + 24 * local[1][name]) / 26
        weighted_differs |= not torch.allclose(grad, per_token, rtol=1e-3, atol=1e-6)
    assert weighted_differs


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
"""The wall-clock bound of the run of a DDP test."""


def _run_ddp(kind: str, output: Path) -> list[dict[str, Any]]:
    """Run the script on the CPU only, within :data:`DDP_SECONDS`; the saved
    records of its two processes.

    The run goes through :func:`tests.support.sessions.run_sessions`: in a
    session of its own, its output in files; whatever is still running in its
    process group is sent SIGTERM, then SIGKILL if it outlives that, before
    this returns or raises. The cleanup is bounded, not a guarantee that every
    process stopped."""
    # One thread, as where the test computes each process's gradients again.
    environment = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    for name in ("MASTER_ADDR", "MASTER_PORT", "LOCAL_RANK", "NODE_RANK", "WORLD_SIZE"):
        environment.pop(name, None)
    ended = run_sessions(
        {"ddp": [sys.executable, str(SCRIPT), str(output), kind]},
        output=output,
        seconds=DDP_SECONDS,
        env=environment,
        cwd=ROOT,
    )["ddp"]
    assert ended.returncode == 0, ended.stderr[-4000:]
    return [torch.load(output / f"rank{rank}.pt", weights_only=True) for rank in (0, 1)]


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
    bound = script.build(kind)
    plain, method = bound.network, bound.method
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
    assert_same(causal["through"], causal["bare"], "causal prediction")
    # The structure changes the prediction of the same tokens and times.
    assert not torch.equal(causal["bare"], saved["bound"]["bare"]["log_probs"])


@pytest.mark.ddp
@pytest.mark.parametrize("kind", [*KINDS, *SCORED_KINDS])
def test_ddp_synchronises_the_gradients(kind: str, tmp_path: Path) -> None:
    plain = _run_ddp(kind, tmp_path)

    for rank in (0, 1):
        # Every step went through Lightning's DDP wrapper of the module, and
        # the network was called inside it.
        wrapped = plain[rank]["wrapped"]
        assert wrapped["ddp"] and wrapped["holds_the_module"], wrapped
        assert wrapped["wrapper"] == DDP_STEPS, wrapped
        assert wrapped["network"] == wrapped["network_inside"], wrapped
        if kind in SELF_CONDITIONED:
            most = SELF_CONDITIONED[kind] * DDP_STEPS
            assert DDP_STEPS < wrapped["network"] <= most, wrapped
        else:
            assert wrapped["network"] == DDP_STEPS, wrapped
        # A bound DDP-wrapped network: the declarations from inside, the call
        # through the wrapper, the bare network's prediction.
        bound = plain[rank]["bound"]
        assert bound["model_is_the_wrapper"] and bound["network_is_the_inner_model"]
        assert bound["calls"]["wrapper"] == bound["calls"]["network"] == 1
        assert bound["calls"]["network_inside"] == 1
        assert bound["through"].keys() == bound["bare"].keys() and bound["bare"]
        for field, value in bound["bare"].items():
            assert_same(bound["through"][field], value, field)
            assert_same(plain[0]["bound"]["through"][field], value, field)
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
        assert_same(plain[rank]["averaged"], halves, "DDP's average")

    for step in range(DDP_STEPS):
        steps = [plain[rank]["steps"][step] for rank in (0, 1)]
        # The processes drew different numbers: their losses differ.
        assert not torch.equal(steps[0]["loss"], steps[1]["loss"]), step
        # Each process had the same weights before the step.
        for name, value in steps[0]["weights"].items():
            assert_same(steps[1]["weights"][name], value, name)
        with procedures.one_thread():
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
            assert_same(steps[1]["grads"][name], grad, f"{step}/{name}")
            mean = local[0][name] / 2 + local[1][name] / 2
            assert_same(grad, mean, f"{step}/{name}: mean")
            differ = differ or not torch.equal(local[0][name], local[1][name])
        assert differ, step

    assert plain[0]["weights"].keys() == plain[1]["weights"].keys()
    for name, value in plain[0]["weights"].items():
        assert_same(plain[1]["weights"][name], value, name)
