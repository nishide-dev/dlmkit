"""The type checks of the Lightning callbacks accept the seeded module that
both training modules share, and a method on the module reaches the
evaluation callback.

``EMACallback`` and ``EvaluationCallback`` take any subclass of the private
base ``_SeededModule``: here a small one that trains a plain Transformer with
an MDLM method (a stand-in for the module that holds a plain model and a
method), which hands the method to the evaluation through the base's private
hook. An unrelated ``LightningModule`` is refused with the error text of
before, and ``DiffusionLanguageModule`` is a ``_SeededModule`` whose hook
gives no method, whatever children a subclass registers.
"""

from collections.abc import Callable, Mapping
from typing import Any

import lightning as L
import pytest
import torch
from torch import Tensor

from dlmkit._methods.method import DiffusionMethod
from dlmkit._methods.presets import mdlm_method
from dlmkit.evaluation import evaluate
from dlmkit.training import (
    DiffusionLanguageModule,
    EMACallback,
    EvaluationCallback,
    derive_seed,
)
from dlmkit.training._lightning import _SeededModule
from tests.plain.baseline import cases
from tests.support.bound_methods import network


class PlainModule(_SeededModule):
    """Trains ``model`` with ``method.loss``: a small stand-in for a module
    that holds a plain model and a method."""

    def __init__(self, model: torch.nn.Module, method: DiffusionMethod) -> None:
        super().__init__()
        self.model = model
        self.method = method

    def training_step(self, batch: Mapping[str, Any], batch_idx: int) -> Tensor:
        generator = torch.Generator().manual_seed(batch_idx)
        return self.method.loss(self.model, batch, generator=generator).loss

    def configure_optimizers(self) -> torch.optim.Optimizer:
        return torch.optim.AdamW(self.model.parameters(), lr=1e-2)

    def _evaluation_method(self) -> DiffusionMethod | None:
        return self.method


class Unrelated(L.LightningModule):
    pass


def plain_module() -> PlainModule:
    return PlainModule(network(dropout=0.0), mdlm_method(mask_token_id=cases.MASK))


def test_the_composed_module_is_a_seeded_module() -> None:
    assert issubclass(DiffusionLanguageModule, _SeededModule)
    assert issubclass(_SeededModule, L.LightningModule)


def test_the_ema_callback_takes_a_seeded_module(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    module = plain_module()
    ema = EMACallback(decay=0.5)
    start = {k: v.clone() for k, v in module.model.state_dict().items()}
    trainer = make_trainer(max_steps=2, callbacks=[ema])
    trainer.fit(module, train_dataloaders=make_loader(cases.batches()[:2]))
    assert ema._ema is not None
    # The average is of the model alone (the method holds no tensor).
    assert ema._ema.keys() == module.model.state_dict().keys()
    final = module.model.state_dict()
    moved = [k for k in final if not torch.equal(final[k], start[k])]
    assert moved, "the training did not move the weights"
    for name in moved:
        assert not torch.equal(ema._ema[name], final[name]), name
    with ema.ema_weights(module):
        for name, value in module.model.state_dict().items():
            assert torch.equal(value, ema._ema[name].to(value.dtype)), name
    for name, value in module.model.state_dict().items():
        assert torch.equal(value, final[name]), name


def test_the_evaluation_callback_evaluates_the_model_bound_to_the_modules_method(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    module = plain_module()
    tasks = cases.training_tasks()
    callback = EvaluationCallback(
        tasks,
        name="plain",
        every_n_steps=2,
        seed=5,
        sampler=cases.ancestral_sampler(),
        batch_size=2,
    )
    trainer = make_trainer(max_steps=2, callbacks=[callback])
    trainer.fit(module, train_dataloaders=make_loader(cases.batches()[:2]))
    assert callback.latest_step == 2
    bound = module.method.bind(module.model).eval()
    for label, result in callback.latest.items():
        model = result.conditions["model"]
        assert model["class"].endswith(".TransformerModel"), model["class"]
        task = tasks[label]
        sampler = cases.ancestral_sampler() if label == "uncond" else None
        generator = torch.Generator().manual_seed(derive_seed("evaluation", 5, label))
        with torch.no_grad():
            expected = evaluate(
                bound, task, generator=generator, sampler=sampler, batch_size=2
            )
        assert result.metrics == expected.metrics, label
        assert result.per_example == expected.per_example, label
        assert model["components"] == expected.conditions["model"]["components"]


def test_both_callbacks_refuse_an_unrelated_module_as_before(
    make_trainer: Callable[..., L.Trainer],
) -> None:
    ema = EMACallback()
    with pytest.raises(
        TypeError,
        match=r"^EMACallback requires a DiffusionLanguageModule, got Unrelated$",
    ):
        ema.on_train_batch_start(make_trainer(), Unrelated(), {}, 0)
    callback = EvaluationCallback(
        cases.training_tasks(),
        name="plain",
        every_n_steps=1,
        seed=0,
        sampler=cases.ancestral_sampler(),
    )
    with pytest.raises(
        TypeError,
        match=r"^EvaluationCallback requires a DiffusionLanguageModule, got Unrelated$",
    ):
        callback.setup(make_trainer(), Unrelated(), "fit")


def test_the_evaluation_callback_sees_the_average_through_the_bound_model(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    module = plain_module()
    tasks = cases.training_tasks()
    ema = EMACallback(decay=0.5)
    callback = EvaluationCallback(
        tasks,
        name="plain",
        every_n_steps=2,
        seed=5,
        sampler=cases.ancestral_sampler(),
        batch_size=2,
        ema=ema,
    )
    trainer = make_trainer(max_steps=2, callbacks=[ema, callback])
    trainer.fit(module, train_dataloaders=make_loader(cases.batches()[:2]))
    assert callback.latest_step == 2

    def evaluated() -> dict[str, Any]:
        bound = module.method.bind(module.model).eval()
        out = {}
        for label, task in tasks.items():
            sampler = cases.ancestral_sampler() if label == "uncond" else None
            seed = derive_seed("evaluation", 5, label)
            with torch.no_grad():
                out[label] = evaluate(
                    bound,
                    task,
                    generator=torch.Generator().manual_seed(seed),
                    sampler=sampler,
                    batch_size=2,
                ).metrics
        return out

    with ema.ema_weights(module):
        averaged = evaluated()
    training = evaluated()
    recorded = {label: result.metrics for label, result in callback.latest.items()}
    assert recorded == averaged
    assert recorded["bound"] != training["bound"], "the average was not evaluated"
    for result in callback.latest.values():
        assert result.conditions["training"]["weights"] == "ema"


class ComposedWithAMethodChild(DiffusionLanguageModule):
    """A subclass of the composed module that registers a diffusion method
    as a child named ``method`` for its own purposes."""

    def __init__(self, model: torch.nn.Module) -> None:
        super().__init__(model)
        self.method = mdlm_method(mask_token_id=cases.MASK)


def test_a_composed_module_with_a_method_child_is_evaluated_as_before(
    make_trainer: Callable[..., L.Trainer], make_loader: Callable[..., Any]
) -> None:
    composed = cases.transformer_mdlm(seed=3)
    module = ComposedWithAMethodChild(composed)
    assert module._evaluation_method() is None
    tasks = cases.training_tasks()
    callback = EvaluationCallback(
        tasks,
        name="composed",
        every_n_steps=2,
        seed=5,
        sampler=cases.ancestral_sampler(),
        batch_size=2,
    )
    trainer = make_trainer(max_steps=2, callbacks=[callback])
    # A validation loader, since the composed module defines a validation step.
    trainer.fit(
        module,
        train_dataloaders=make_loader(cases.batches()[:2]),
        val_dataloaders=make_loader(cases.batches()[:1]),
    )
    assert callback.latest_step == 2
    composed.eval()
    for label, result in callback.latest.items():
        identity = result.conditions["model"]
        assert identity["class"].endswith(".DiffusionLanguageModel"), identity
        assert "method" not in identity
        sampler = cases.ancestral_sampler() if label == "uncond" else None
        seed = derive_seed("evaluation", 5, label)
        with torch.no_grad():
            expected = evaluate(
                composed,
                tasks[label],
                generator=torch.Generator().manual_seed(seed),
                sampler=sampler,
                batch_size=2,
            )
        assert result.metrics == expected.metrics, label
        assert result.per_example == expected.per_example, label
