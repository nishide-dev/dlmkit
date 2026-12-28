"""``DiffusionModule`` trains a method whose components have weights of their
own, or shared with the model, with components that exist only in the tests
(MDLM on the small Transformer, its logits passed through a learned map).

The references: for two processes under DDP, the mean of each process's own
gradient, computed here; for a resumed run, the uninterrupted one. All on the
CPU, in float32.
"""

import importlib.util
import os
import sys
from collections.abc import Callable
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

import lightning as L
import pytest
import torch
from safetensors.torch import load_file
from torch import Tensor, nn

from dlmkit.data import ShuffledBatches
from dlmkit.evaluation import evaluate_bound
from dlmkit.methods.method import DiffusionMethod
from dlmkit.methods.presets import mdlm_method
from dlmkit.models import TransformerModel
from dlmkit.training import (
    EMACallback,
    EvaluationCallback,
    Muon,
    derive_seed,
    muon_param_groups,
)
from dlmkit.training._lightning import DiffusionModule, _SeededModule
from dlmkit.training._seeds import seeded_step
from tests.baseline import inputs
from tests.support.bits import assert_same_bits, same_values
from tests.support.bound_methods import network
from tests.support.sessions import run_sessions
from tests.support.weighted_methods import (
    WEIGHTS,
    TiedSUBS,
    tied_method,
    weighted_method,
)

SCRIPT = Path(__file__).with_name("weighted_method_ddp_script.py")
ROOT = Path(__file__).resolve().parents[3]
DDP_SECONDS = 600.0
"""The wall-clock bound of the DDP run."""
RTOL, ATOL = 1e-5, 1e-7
"""The tolerance of a synchronised gradient against the mean of the local ones."""
IN_THE_MODULE = [f"method.{name}" for name in WEIGHTS]
"""The method's weights as the module (so a checkpoint) names them."""


def method_weights(method: DiffusionMethod) -> dict[str, Tensor]:
    return {name: method.get_parameter(name).detach().clone() for name in WEIGHTS}


def prediction(model: nn.Module, method: DiffusionMethod) -> Tensor:
    """The log-probabilities of a fixed masked state, in eval mode."""
    state = inputs.masked_state(inputs.tokens(2, 6, seed=1), seed=2)
    bound = method.bind(model.eval()).eval()
    with torch.no_grad():
        log_probs = bound.predict(state).log_probs
    assert log_probs is not None
    return log_probs


# --- the optimizer ------------------------------------------------------------------


def test_adamw_takes_the_models_and_the_methods_trainable_parameters() -> None:
    model, method = network(), weighted_method(1)
    method.get_parameter(WEIGHTS[1]).requires_grad_(False)
    optimizer = DiffusionModule(model, method).configure_optimizers()
    assert isinstance(optimizer, torch.optim.AdamW)
    (group,) = optimizer.param_groups
    expected = [*model.parameters(), method.get_parameter(WEIGHTS[0])]
    assert [id(p) for p in group["params"]] == [id(p) for p in expected]


def test_muon_takes_the_methods_parameters_by_its_rules() -> None:
    model, method = network(), weighted_method(1)
    model.get_input_embeddings().requires_grad_(False)
    optimizer = DiffusionModule(model, method, optimizer="muon").configure_optimizers()
    assert isinstance(optimizer, Muon)
    rules = {id(p): g["rule"] for g in optimizer.param_groups for p in g["params"]}
    assert rules[id(method.get_parameter(WEIGHTS[0]))] == "muon"
    assert rules[id(method.get_parameter(WEIGHTS[1]))] == "adam"
    both = (*model.parameters(), *method.parameters())
    assert rules.keys() == {id(p) for p in both if p.requires_grad}


def test_a_method_without_weights_leaves_the_optimizers_the_models_alone() -> None:
    def ids(groups: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{**g, "params": [id(p) for p in g["params"]]} for g in groups]

    settings: dict[str, Any] = {"learning_rate": 0.02, "betas": (0.8, 0.95)}
    model, method = network(), mdlm_method(mask_token_id=inputs.MASK)
    own = DiffusionModule(model, method, **settings).configure_optimizers()
    alone = torch.optim.AdamW(
        list(model.parameters()), lr=0.02, betas=(0.8, 0.95), weight_decay=0.0
    )
    assert isinstance(own, torch.optim.AdamW)
    assert ids(own.param_groups) == ids(alone.param_groups)

    model.get_input_embeddings().requires_grad_(False)
    own = DiffusionModule(
        model, method, optimizer="muon", **settings
    ).configure_optimizers()
    muon = Muon(muon_param_groups(model), lr=0.02, betas=(0.8, 0.95))
    assert isinstance(own, Muon)
    assert ids(own.param_groups) == ids(muon.param_groups)


# --- resuming -----------------------------------------------------------------------


class Losses(L.Callback):
    """The loss of every training step."""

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


@pytest.mark.parametrize("optimizer", ["adamw", "muon"])
def test_a_resumed_run_equals_the_uninterrupted_one(
    optimizer: Literal["adamw", "muon"],
    tmp_path: Path,
    make_trainer: Callable[..., L.Trainer],
    make_loader: Callable[..., Any],
) -> None:
    def run(
        method_seed: int, steps: int, path: Path | None = None
    ) -> tuple[DiffusionModule, L.Trainer, list[Tensor]]:
        model = network()
        if optimizer == "muon":
            # Muon refuses a trainable embedding table.
            model.get_input_embeddings().requires_grad_(False)
        module = DiffusionModule(
            model,
            weighted_method(method_seed),
            seed=11,
            learning_rate=1e-2,
            warmup_steps=3,
            optimizer=optimizer,
        )
        losses = Losses()
        trainer = make_trainer(max_steps=steps, limit_val_batches=0, callbacks=[losses])
        # Four batches an epoch, from a loader that keeps its position in the
        # checkpoint: step two is in the middle of the epoch.
        trainer.fit(
            module,
            ShuffledBatches(inputs.examples(), 2, seed=5, collate_fn=inputs.collator()),
            make_loader(inputs.batches()[:1]),
            ckpt_path=path,
        )
        return module, trainer, losses.losses

    straight, straight_trainer, straight_losses = run(1, 4)
    first, first_trainer, _ = run(1, 2)
    path = tmp_path / "step-2.ckpt"
    first_trainer.save_checkpoint(path)

    saved = torch.load(path, weights_only=True)["state_dict"]
    halfway = method_weights(first.method)
    built = method_weights(weighted_method(1))
    for name, value in halfway.items():
        assert torch.equal(saved[f"method.{name}"], value), name
        assert not torch.equal(value, built[name]), name

    # Built with other weights, so only the checkpoint gives it the run's.
    resumed, resumed_trainer, resumed_losses = run(2, 4, path)
    assert resumed_trainer.global_step == 4
    assert len(straight_losses) == 4
    assert same_values(resumed_losses, straight_losses[2:])
    expected = straight.state_dict()
    assert set(IN_THE_MODULE) <= expected.keys()
    assert same_values(dict(resumed.state_dict()), dict(expected))
    for name, value in method_weights(straight.method).items():
        assert not torch.equal(value, halfway[name]), name

    # The optimizer holds a state for each of the method's weights, and the
    # whole state is the uninterrupted run's.
    optimizers = [t.optimizers[0] for t in (resumed_trainer, straight_trainer)]
    for module, own in zip((resumed, straight), optimizers, strict=True):
        for name in WEIGHTS:
            assert own.state[module.method.get_parameter(name)], name
    assert same_values(*[own.state_dict() for own in optimizers])

    assert_same_bits(
        prediction(resumed.model, resumed.method),
        prediction(straight.model, straight.method),
        "prediction",
    )


# --- two processes under DDP --------------------------------------------------------


@cache
def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location(SCRIPT.stem, SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _local_gradients(
    weights: dict[str, Tensor], step: int, rank: int
) -> dict[str, Tensor]:
    """The gradients of one process's loss alone at a step, by the module's
    names, from the weights it had before that step and the seeds the module
    derives for it."""
    script = _script()
    model, method = network(), weighted_method(0)
    both = nn.ModuleDict({"model": model, "method": method})
    both.load_state_dict(weights, strict=True)
    both.train()
    parts = ("train", script.SEED, step, rank, 0)
    with seeded_step(parts, torch.device("cpu")) as generator:
        method.loss(model, script.batch(step), generator=generator).loss.backward()
    return {n: p.grad for n, p in both.named_parameters() if p.grad is not None}


@pytest.mark.ddp
def test_ddp_keeps_the_methods_weights_in_sync(tmp_path: Path) -> None:
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    for name in ("MASTER_ADDR", "MASTER_PORT", "LOCAL_RANK", "NODE_RANK", "WORLD_SIZE"):
        environment.pop(name, None)
    ended = run_sessions(
        {"ddp": [sys.executable, str(SCRIPT), str(tmp_path)]},
        output=tmp_path,
        seconds=DDP_SECONDS,
        env=environment,
        cwd=ROOT,
    )["ddp"]
    assert ended.returncode == 0, ended.stderr[-4000:]
    ranks = [
        torch.load(tmp_path / f"rank{rank}.pt", weights_only=True) for rank in (0, 1)
    ]

    # Built with different weights, both start from the first process's.
    for name in WEIGHTS:
        assert not torch.equal(ranks[0]["built"][name], ranks[1]["built"][name]), name
        for rank in ranks:
            start = rank["steps"][0]["weights"][f"method.{name}"]
            assert torch.equal(start, ranks[0]["built"][name]), name

    assert len(ranks[0]["steps"]) == len(ranks[1]["steps"]) == _script().STEPS
    for step in range(_script().STEPS):
        here, there = (rank["steps"][step] for rank in ranks)
        # The processes drew different numbers, from the same weights.
        assert not torch.equal(here["loss"], there["loss"]), step
        assert same_values(here["weights"], there["weights"]), step
        local = [_local_gradients(here["weights"], step, rank) for rank in (0, 1)]
        assert set(IN_THE_MODULE) <= here["grads"].keys()
        assert here["grads"].keys() == there["grads"].keys() == local[0].keys()
        for name, grad in here["grads"].items():
            # The same in both processes, the mean of each one's own.
            assert_same_bits(there["grads"][name], grad, f"{step}/{name}")
            mean = (local[0][name] + local[1][name]) / 2
            torch.testing.assert_close(grad, mean, rtol=RTOL, atol=ATOL)
            # Neither process's own gradient would pass for the mean: each is
            # far outside the tolerance somewhere.
            for rank in (0, 1):
                distance = (local[rank][name] - mean).abs() / (RTOL * mean.abs() + ATOL)
                assert distance.max() > 100, f"{step}/{name}/{rank}"

    assert same_values(ranks[0]["weights"], ranks[1]["weights"])
    for name in IN_THE_MODULE:
        last = ranks[0]["steps"][-1]["weights"][name]
        assert not torch.equal(ranks[0]["weights"][name], last), name


# --- what holds the method's weights, and what does not -------------------------------


def _trained(
    make_trainer: Callable[..., L.Trainer],
    make_loader: Callable[..., Any],
    callbacks: list[L.Callback],
) -> tuple[DiffusionModule, L.Trainer]:
    module = DiffusionModule(network(), weighted_method(1), seed=3, learning_rate=1e-2)
    batches = inputs.batches()
    trainer = make_trainer(max_steps=2, limit_val_batches=0, callbacks=callbacks)
    trainer.fit(module, make_loader(batches), make_loader(batches[:1]))
    return module, trainer


def test_the_saved_model_leaves_the_methods_weights_out_and_a_checkpoint_has_them(
    tmp_path: Path,
    make_trainer: Callable[..., L.Trainer],
    make_loader: Callable[..., Any],
) -> None:
    module, trainer = _trained(make_trainer, make_loader, [])
    model = module.model
    assert isinstance(model, TransformerModel)
    trained = prediction(model, module.method)

    model.save_pretrained(tmp_path / "model")
    assert load_file(tmp_path / "model" / "model.safetensors").keys() == set(
        model.state_dict()
    )
    read = TransformerModel.from_pretrained(tmp_path / "model")
    # The trained method gives the trained prediction; one built again does not.
    assert torch.equal(prediction(read, module.method), trained)
    assert not torch.equal(prediction(read, weighted_method(1)), trained)

    path = tmp_path / "module.ckpt"
    trainer.save_checkpoint(path)
    loaded = DiffusionModule.load_from_checkpoint(
        path, model=network(), method=weighted_method(2)
    )
    assert torch.equal(prediction(loaded.model, loaded.method), trained)


class ValidationState(L.Callback):
    """What a validation during ``fit`` runs on, and the loss it logs."""

    def __init__(self) -> None:
        self.weights: dict[str, Tensor] = {}
        self.loss: Tensor | None = None

    def on_validation_batch_start(
        self,
        trainer: L.Trainer,
        pl_module: L.LightningModule,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        self.weights = {n: v.clone() for n, v in pl_module.state_dict().items()}

    def on_validation_end(
        self, trainer: L.Trainer, pl_module: L.LightningModule
    ) -> None:
        self.loss = trainer.callback_metrics["val/loss"].clone()


def test_the_average_is_validated_and_evaluated_with_the_training_method(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    ema = EMACallback(decay=0.5)
    evaluation = EvaluationCallback(
        inputs.training_tasks(),
        name="weighted",
        every_n_steps=2,
        seed=60,
        sampler=inputs.ancestral_sampler(),
        ema=ema,
    )
    seen = ValidationState()
    module = DiffusionModule(network(), weighted_method(1), seed=3, learning_rate=1e-2)
    batches = inputs.batches()
    # Two steps, evaluated and then validated after the second.
    make_trainer(max_steps=2, callbacks=[ema, evaluation, seen]).fit(
        module, make_loader(batches), make_loader(batches[:1])
    )
    weights = method_weights(module.method)
    built = method_weights(weighted_method(1))
    assert not any(torch.equal(weights[name], built[name]) for name in WEIGHTS)

    # The averaged model, in a model of its own, with the trained method.
    model = network()
    with ema.ema_weights(module):
        average = {n: v.clone() for n, v in module.model.state_dict().items()}
        assert same_values(method_weights(module.method), weights)
    trained = module.model.state_dict()
    assert any(not torch.equal(value, trained[n]) for n, value in average.items())
    model.load_state_dict(average)
    model.eval()
    module.method.eval()

    assert same_values(
        seen.weights,
        {f"model.{name}": value for name, value in average.items()}
        | {f"method.{name}": value for name, value in weights.items()},
    )
    parts = ("val", 0, 0, 0, 0)
    with torch.no_grad(), seeded_step(parts, torch.device("cpu")) as generator:
        loss = module.method.loss(model, batches[0], generator=generator).loss
    assert seen.loss is not None
    assert_same_bits(seen.loss, loss, "validation loss")

    assert evaluation.latest_step == 2
    bound: Any = module.method.bind(model)
    for label, task in inputs.training_tasks().items():
        generator = torch.Generator().manual_seed(derive_seed("evaluation", 60, label))
        sampler = inputs.ancestral_sampler() if label == "uncond" else None
        expected = evaluate_bound(bound, task, generator=generator, sampler=sampler)
        assert same_values(evaluation.latest[label].metrics, expected.metrics), label


# --- a parameter that the method shares with the model --------------------------------

SHARED = "parameterization.table"
OWN = "parameterization.bias"


def tied_module() -> tuple[DiffusionModule, nn.Parameter]:
    """A module whose method shares the model's embedding table, and the
    table."""
    model = network()
    module = DiffusionModule(model, tied_method(model), seed=3, learning_rate=1e-2)
    table = model.get_input_embeddings().weight
    assert module.method.get_parameter(SHARED) is table
    return module, table


def table_name(module: DiffusionModule) -> str:
    """The shared table's name in the model."""
    table = module.method.get_parameter(SHARED)
    (name,) = [n for n, p in module.model.named_parameters() if p is table]
    return name


def test_adamw_takes_a_shared_parameter_once() -> None:
    module, _ = tied_module()
    optimizer = module.configure_optimizers()
    assert isinstance(optimizer, torch.optim.AdamW)
    (group,) = optimizer.param_groups
    expected = [*module.model.parameters(), module.method.get_parameter(OWN)]
    assert [id(p) for p in group["params"]] == [id(p) for p in expected]


def test_a_shared_parameter_is_trained_saved_and_averaged_as_the_models(
    tmp_path: Path,
    make_trainer: Callable[..., L.Trainer],
    make_loader: Callable[..., Any],
) -> None:
    module, table = tied_module()
    start = table.detach().clone()
    model, method = module.model, module.method
    assert isinstance(model, TransformerModel)
    ema = EMACallback(decay=0.5)
    trainer = make_trainer(max_steps=2, limit_val_batches=0, callbacks=[ema])
    batches = inputs.batches()
    trainer.fit(module, make_loader(batches), make_loader(batches[:1]))
    # Still one tensor, trained.
    assert method.get_parameter(SHARED) is table
    assert model.get_input_embeddings().weight is table
    assert not torch.equal(table, start)

    # The saved model has the shared weight, and not the method's own.
    model.save_pretrained(tmp_path / "model")
    saved = load_file(tmp_path / "model" / "model.safetensors")
    assert saved.keys() == set(model.state_dict())
    assert_same_bits(saved[table_name(module)], table.detach(), "saved table")

    # The average is swapped into the shared weight, so the method uses it
    # too, and the training weight comes back; the method's own stays.
    trained, own = table.detach().clone(), method.get_parameter(OWN).detach().clone()
    average = trainer_average(ema)[table_name(module)]
    with ema.ema_weights(module):
        assert_same_bits(method.get_parameter(SHARED).detach(), average, "average")
        assert not torch.equal(average, trained)
        assert_same_bits(method.get_parameter(OWN).detach(), own, "own")
    assert_same_bits(method.get_parameter(SHARED).detach(), trained, "restored")


def trainer_average(ema: EMACallback) -> dict[str, Tensor]:
    assert ema._ema is not None
    return ema._ema


@pytest.mark.parametrize("weights_only", [False, True])
def test_a_checkpoint_saved_during_the_swap_has_the_shared_training_weight(
    weights_only: bool,
    tmp_path: Path,
    make_trainer: Callable[..., L.Trainer],
    make_loader: Callable[..., Any],
) -> None:
    module, table = tied_module()
    ema = EMACallback(decay=0.5)
    trainer = make_trainer(max_steps=2, limit_val_batches=0, callbacks=[ema])
    batches = inputs.batches()
    trainer.fit(module, make_loader(batches), make_loader(batches[:1]))
    expected = {name: value.clone() for name, value in module.state_dict().items()}
    path = tmp_path / "swapped.ckpt"
    with ema.ema_weights(module):
        assert not torch.equal(table, expected[f"method.{SHARED}"])
        trainer.save_checkpoint(path, weights_only=weights_only)
    saved = torch.load(path, weights_only=True)["state_dict"]
    assert same_values(dict(saved), expected)
    model = network()
    loaded = DiffusionModule.load_from_checkpoint(
        path, model=model, method=tied_method(model)
    )
    assert same_values(dict(loaded.state_dict()), expected)


def _checkpoint_during_the_swap(
    module: DiffusionModule,
    directory: Path,
    make_trainer: Callable[..., L.Trainer],
    make_loader: Callable[..., Any],
    before: Callable[[], None] = lambda: None,
    during: Callable[[], None] = lambda: None,
) -> dict[str, Tensor]:
    """Train ``module`` two steps, run ``before``, and save full and
    weights-only checkpoints while the average is swapped in (after
    ``during``); the full one's tensors.

    Each is saved a second time without the module's own hook (with the
    base's, which writes the model's training weights only), and the two files
    must have the same bytes."""
    ema = EMACallback(decay=0.5)
    trainer = make_trainer(max_steps=2, limit_val_batches=0, callbacks=[ema])
    batches = inputs.batches()
    trainer.fit(module, make_loader(batches), make_loader(batches[:1]))
    before()
    with ema.ema_weights(module):
        during()
        for weights_only in (False, True):
            paths = [
                directory / which / f"{weights_only}.ckpt" for which in ("with", "base")
            ]
            trainer.save_checkpoint(paths[0], weights_only=weights_only)
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(
                    DiffusionModule,
                    "on_save_checkpoint",
                    _SeededModule.on_save_checkpoint,
                )
                trainer.save_checkpoint(paths[1], weights_only=weights_only)
            assert paths[0].read_bytes() == paths[1].read_bytes()
    return torch.load(directory / "with" / "False.ckpt", weights_only=True)[
        "state_dict"
    ]


@pytest.mark.parametrize("weighted", [False, True])
def test_the_hook_leaves_a_checkpoint_without_sharing_as_it_was(
    weighted: bool,
    tmp_path: Path,
    make_trainer: Callable[..., L.Trainer],
    make_loader: Callable[..., Any],
) -> None:
    method = weighted_method(1) if weighted else mdlm_method(mask_token_id=inputs.MASK)
    assert bool(list(method.parameters())) is weighted
    module = DiffusionModule(network(), method, seed=3, learning_rate=1e-2)
    saved = _checkpoint_during_the_swap(module, tmp_path, make_trainer, make_loader)
    # The training weights, which the module has again after the swap.
    assert same_values(dict(saved), dict(module.state_dict()))


def test_the_hook_leaves_an_equal_parameter_that_is_not_shared_as_it_was(
    tmp_path: Path,
    make_trainer: Callable[..., L.Trainer],
    make_loader: Callable[..., Any],
) -> None:
    model = network()
    table = model.get_input_embeddings().get_parameter("weight")
    own = nn.Parameter(table.detach().clone())
    preset = mdlm_method(mask_token_id=inputs.MASK)
    method = DiffusionMethod(preset.process, TiedSUBS(own), preset.objective)
    module = DiffusionModule(model, method, seed=3, learning_rate=1e-2)

    def equal() -> None:
        with torch.no_grad():
            own.copy_(table)

    # Equal to the average that the model holds when the checkpoint is saved.
    saved = _checkpoint_during_the_swap(
        module, tmp_path, make_trainer, make_loader, during=equal
    )
    assert_same_bits(saved[f"method.{SHARED}"], own.detach(), "the method's own")
    name = f"model.{next(n for n, p in model.named_parameters() if p is table)}"
    assert_same_bits(saved[name], table.detach(), "the model's")
    assert not torch.equal(saved[name], saved[f"method.{SHARED}"])


@pytest.mark.parametrize("changed", [False, True])
def test_the_hook_leaves_a_shared_buffer_as_it_was(
    changed: bool,
    tmp_path: Path,
    make_trainer: Callable[..., L.Trainer],
    make_loader: Callable[..., Any],
) -> None:
    model, method = network(), weighted_method(1)
    buffer = torch.ones(3)
    model.register_buffer("both", buffer)
    method.parameterization.register_buffer("both", buffer)
    module = DiffusionModule(model, method, seed=3, learning_rate=1e-2)

    def change() -> None:
        if changed:
            buffer.fill_(2.0)

    saved = _checkpoint_during_the_swap(
        module, tmp_path, make_trainer, make_loader, before=change
    )
    # The swap writes the average's copy, taken at the last step, into every
    # buffer of the model. It is another value only for a buffer changed since.
    assert torch.equal(saved["model.both"], torch.full((3,), 2.0 if changed else 1.0))
    assert torch.equal(saved["method.parameterization.both"], torch.ones(3))
    assert torch.equal(buffer, saved["model.both"])
