"""``DiffusionModule`` trains a method whose components have weights of their
own, with a component that exists only in the tests (MDLM on the small
Transformer, its logits passed through a learned linear map).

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

from dlmkit._methods.method import DiffusionMethod
from dlmkit.data import ShuffledBatches
from dlmkit.models import TransformerModel
from dlmkit.training import EMACallback, Muon
from dlmkit.training._lightning import DiffusionModule
from dlmkit.training._seeds import seeded_step
from tests.plain.baseline import cases
from tests.support.bits import same_values
from tests.support.bound_methods import network
from tests.support.sessions import run_sessions
from tests.support.weighted_methods import WEIGHTS, weighted_method

SCRIPT = Path(__file__).with_name("weighted_method_ddp_script.py")
ROOT = Path(__file__).resolve().parents[3]
DDP_SECONDS = 600.0
"""The wall-clock bound of the DDP run."""
IN_THE_MODULE = [f"method.{name}" for name in WEIGHTS]
"""The method's weights as the module (so a checkpoint) names them."""


def method_weights(method: DiffusionMethod) -> dict[str, Tensor]:
    return {name: method.get_parameter(name).detach().clone() for name in WEIGHTS}


def prediction(model: nn.Module, method: DiffusionMethod) -> Tensor:
    """The log-probabilities of a fixed masked state, in eval mode."""
    state = cases.masked_state(cases.tokens(2, 6, seed=1), seed=2)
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
            ShuffledBatches(cases.examples(), 2, seed=5, collate_fn=cases.collator()),
            make_loader(cases.batches()[:1]),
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

    assert torch.equal(
        prediction(resumed.model, resumed.method),
        prediction(straight.model, straight.method),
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
            assert torch.equal(there["grads"][name], grad), f"{step}/{name}"
            mean = (local[0][name] + local[1][name]) / 2
            torch.testing.assert_close(grad, mean, rtol=1e-5, atol=1e-7)
        for name in IN_THE_MODULE:
            # Without synchronisation, the two would differ.
            assert not torch.allclose(
                local[0][name], local[1][name], rtol=1e-5, atol=1e-7
            ), f"{step}/{name}"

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
    batches = cases.batches()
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


def test_the_moving_average_leaves_the_methods_weights_out(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    ema = EMACallback(decay=0.5)
    module, _ = _trained(make_trainer, make_loader, [ema])
    model, method = module.model, module.method
    weights = method_weights(method)
    trained = {name: value.clone() for name, value in model.state_dict().items()}
    with ema.ema_weights(module):
        assert any(
            not torch.equal(value, trained[name])
            for name, value in model.state_dict().items()
        )
        assert same_values(method_weights(method), weights)
