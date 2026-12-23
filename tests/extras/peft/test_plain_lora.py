"""LoRA through the PEFT API on a plain model trained with a diffusion
method: DLMKit's Transformer with ``mdlm_method`` and the publisher-named
LLaDA with ``llada_method``, with ``LoraConfig(r=4, lora_alpha=8,
lora_dropout=0.0)`` on ``qkv`` and ``attn_out`` (Transformer), ``q_proj``,
``v_proj`` and ``attn_out`` (LLaDA).

Training, three steps with each entrance (``DiffusionModule`` with
Lightning, ``DiffusionTrainer`` with transformers' ``Trainer``), one CPU
process, float32:

- only the adapters have gradients, and the base weights are bit for bit
  those before training;
- at the first step every ``lora_B`` has a non-zero gradient, and after
  three steps every adapted layer has ``lora_A`` or ``lora_B`` changed;
- the adapters after three steps are bit for bit those of the composed
  model trained with PEFT through the same entrance's composed counterpart
  (``DiffusionLanguageModule``, ``Trainer``), with the same weights, initial
  adapters (copied by name), batches and seeds.

Reloading, for both models: the base model saved with ``save_pretrained``
and the adapters with ``PeftModel.save_pretrained`` (seeded random adapters,
and adapters trained for three steps with ``DiffusionTrainer``), read back
with ``PeftModel.from_pretrained(AutoModel.from_pretrained(...), ...)``,
give the same adapters and, in eval mode, every field of the bound
prediction bit for bit, each call given its own copy of the state;
LLaDA's adapters are saved under the publishers' names.

Warnings are errors in every test but those that run Lightning (see
``ERRORS``). The module needs Lightning and Accelerate, so all of it,
reloading included, is skipped where either is missing.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("lightning")
pytest.importorskip("accelerate")

import lightning as L
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from safetensors.torch import load_file
from torch import Tensor, nn
from transformers import AutoModel, PreTrainedModel, Trainer, TrainerCallback

from dlmkit._methods.method import DiffusionMethod
from dlmkit.models import DiffusionLanguageModel
from dlmkit.models._plain_registry import register_plain_models
from dlmkit.models.llada._plain_modeling import LLaDAModelLM
from dlmkit.training import DiffusionLanguageModule, StepSeedCallback
from dlmkit.training._lightning import DiffusionModule
from dlmkit.training._plain_trainer import DiffusionTrainer
from dlmkit.types import DiffusionState
from tests.extras.accelerate.test_plain_trainer import record_arguments
from tests.plain import test_llada_method as llada
from tests.plain import test_transformer_mdlm as mdlm
from tests.plain.baseline import cases, record

Register = Callable[[Callable[[], object]], None]
Weights = dict[str, Tensor]

TARGETS = {
    "transformer": ["qkv", "attn_out"],
    "llada": ["q_proj", "v_proj", "attn_out"],
}
"""The adapted layers of each plain model."""

COMPOSED_TARGETS = {
    "transformer": ["qkv", "attn_out"],
    "llada": ["q_proj", "v_proj", "o_proj"],
}
"""The same layers in the composed models (the port names LLaDA's output
projection ``o_proj``)."""

PEFT_PREFIX = "base_model.model."


def lora(targets: list[str]) -> LoraConfig:
    return LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=targets)


def composed_name(kind: str) -> Callable[[str], str]:
    """The composed PEFT model's name of a plain PEFT model's tensor."""

    def name(plain: str) -> str:
        inner = plain.removeprefix(PEFT_PREFIX)
        if kind == "llada":
            inner = llada.port_name(inner)
        return f"{PEFT_PREFIX}network.{inner}"

    return name


def pair(kind: str) -> tuple[DiffusionLanguageModel, PreTrainedModel, DiffusionMethod]:
    """The composed model and the plain model with the same weights (those
    of the plain trainer's tests), and the plain model's method."""
    if kind == "transformer":
        composed, bound = mdlm.pair(seed=4, dropout=0.1)
    else:
        composed, bound = llada.pair(seed=7)
    network = bound.network
    assert isinstance(network, PreTrainedModel)
    return composed, network, bound.method


def adapters(model: nn.Module) -> Weights:
    return {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if "lora_" in name
    }


def base_weights(model: nn.Module) -> Weights:
    return {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if "lora_" not in name
    }


def adapted_pair(kind: str) -> tuple[PeftModel, PeftModel, DiffusionMethod]:
    """Both models with adapters; the composed one's initial adapters are
    the plain one's, copied by name."""
    composed, plain, method = pair(kind)
    plain_peft = get_peft_model(plain, lora(TARGETS[kind]))
    composed_peft = get_peft_model(composed, lora(COMPOSED_TARGETS[kind]))
    assert isinstance(plain_peft, PeftModel) and isinstance(composed_peft, PeftModel)
    initial = adapters(plain_peft)
    rename = composed_name(kind)
    targets = dict(composed_peft.named_parameters())
    assert sorted(rename(name) for name in initial) == sorted(
        name for name in targets if "lora_" in name
    )
    with torch.no_grad():
        for name, value in initial.items():
            targets[rename(name)].copy_(value)
    return plain_peft, composed_peft, method


# --- training -----------------------------------------------------------------------


class LightningGradients(L.Callback):
    """The gradients of the first optimizer step."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.first: dict[str, Tensor | None] | None = None

    def on_before_optimizer_step(
        self, trainer: L.Trainer, pl_module: L.LightningModule, optimizer: Any
    ) -> None:
        if self.first is None:
            self.first = gradients(self.model)


class TrainerGradients(TrainerCallback):
    """The gradients of the first optimizer step."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.first: dict[str, Tensor | None] | None = None

    def on_pre_optimizer_step(
        self, args: Any, state: Any, control: Any, **_: Any
    ) -> None:
        if self.first is None:
            self.first = gradients(self.model)


def gradients(model: nn.Module) -> dict[str, Tensor | None]:
    return {
        name: None if p.grad is None else p.grad.detach().clone()
        for name, p in model.named_parameters()
    }


def lightning_fit(work: Path, module: L.LightningModule, callback: L.Callback) -> None:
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
        callbacks=[callback],
    )
    batches = cases.batches()
    trainer.fit(
        module,
        record._Loader([batches[i % 2] for i in range(record.TRAINING_STEPS)]),
        record._Loader(batches[:1]),
    )
    assert trainer.global_step == record.TRAINING_STEPS


def lightning_run(
    work: Path, plain: PeftModel, composed: PeftModel, method: DiffusionMethod
) -> dict[str, Tensor | None]:
    """Three AdamW steps of each module; the plain run's first gradients."""
    first = LightningGradients(plain)
    lightning_fit(
        work / "plain",
        DiffusionModule(plain, method, seed=61, learning_rate=1e-2),
        first,
    )
    lightning_fit(
        work / "composed",
        DiffusionLanguageModule(composed, seed=61, learning_rate=1e-2),
        LightningGradients(composed),
    )
    assert first.first is not None
    return first.first


def trainer_run(
    work: Path, plain: PeftModel, composed: PeftModel, method: DiffusionMethod
) -> dict[str, Tensor | None]:
    """Three steps of ``record._trainer``'s procedure with each trainer; the
    plain run's first gradients."""
    first = TrainerGradients(plain)
    # Each trainer is built just before it trains: building one seeds
    # torch's generators, from which the data order is drawn.
    builds: list[Callable[[], Trainer]] = [
        lambda: DiffusionTrainer(
            plain,
            method,
            record_arguments(work / "plain", 1),
            train_dataset=record._Examples(cases.examples()),
            data_collator=cases.collator(),
            callbacks=[StepSeedCallback(), first],
        ),
        lambda: Trainer(
            model=composed,
            args=record_arguments(work / "composed", 1),
            train_dataset=record._Examples(cases.examples()),
            data_collator=cases.collator(),
            callbacks=[StepSeedCallback()],
        ),
    ]
    for build in builds:
        run = build()
        run.train()
        assert run.state.global_step == record.TRAINING_STEPS
    assert first.first is not None
    return first.first


ENTRANCES = {"lightning": lightning_run, "trainer": trainer_run}

ERRORS = pytest.mark.filterwarnings("error")
"""Warnings as errors, for the tests that do not run Lightning: a mark on a
Lightning test would replace the root configuration's ignores of Lightning's
machine-dependent hints (the SLURM hint where ``srun`` is installed)."""


@pytest.mark.parametrize(
    "entrance", ["lightning", pytest.param("trainer", marks=ERRORS)]
)
@pytest.mark.parametrize("kind", sorted(TARGETS))
def test_lora_trains_the_adapters_as_on_the_composed_model(
    kind: str, entrance: str, tmp_path: Path
) -> None:
    plain, composed, method = adapted_pair(kind)
    initial, base = adapters(plain), base_weights(plain)
    with record.one_thread():
        first = ENTRANCES[entrance](tmp_path, plain, composed, method)

    # (a) Only the adapters are trainable, and only they have gradients.
    trainable = {n for n, p in plain.named_parameters() if p.requires_grad}
    assert trainable == set(initial)
    assert {name for name, grad in first.items() if grad is not None} == trainable

    # (b) The base weights are unchanged.
    assert base_weights(plain).keys() == base.keys()
    for name, value in base_weights(plain).items():
        mdlm.assert_same(value, base[name], name)

    # (c) Every lora_B has a gradient at the first step; after three steps,
    # every adapted layer has moved.
    lora_b = [name for name in initial if ".lora_B." in name]
    assert len(lora_b) == len(TARGETS[kind]) * 2  # two blocks
    for name in lora_b:
        grad = first[name]
        assert grad is not None and bool(grad.ne(0).any()), name
    trained = adapters(plain)
    layers = {name.split(".lora_")[0] for name in initial}
    for layer in layers:
        moved = [
            name
            for name in initial
            if name.startswith(f"{layer}.lora_")
            and not torch.equal(trained[name], initial[name])
        ]
        assert moved, f"{layer}: neither lora_A nor lora_B changed"

    # (d) The adapters are the composed model's, bit for bit.
    rename = composed_name(kind)
    theirs = adapters(composed)
    for name, value in trained.items():
        mdlm.assert_same(value, theirs[rename(name)], name)


# --- saving and reloading -----------------------------------------------------------


def reload_states(kind: str) -> dict[str, DiffusionState]:
    return mdlm.states() if kind == "transformer" else llada.states()


def published_adapter_names(layers: int) -> set[str]:
    return {
        f"base_model.model.model.transformer.blocks.{i}.{layer}.lora_{part}.weight"
        for i in range(layers)
        for layer in TARGETS["llada"]
        for part in "AB"
    }


def train_alone(work: Path, model: PeftModel, method: DiffusionMethod) -> None:
    """Three steps of ``record._trainer``'s procedure with
    ``DiffusionTrainer`` on the plain model alone."""
    with record.one_thread():
        run = DiffusionTrainer(
            model,
            method,
            record_arguments(work, 1),
            train_dataset=record._Examples(cases.examples()),
            data_collator=cases.collator(),
            callbacks=[StepSeedCallback()],
        )
        run.train()
    assert run.state.global_step == record.TRAINING_STEPS


def set_adapters(
    how: str, work: Path, model: PeftModel, method: DiffusionMethod
) -> None:
    """Give the adapters values that change the prediction (``lora_B``
    starts at zero): seeded random values, or three training steps."""
    if how == "trained":
        initial = adapters(model)
        train_alone(work, model, method)
        assert all(
            not torch.equal(value, initial[name])
            for name, value in adapters(model).items()
            if ".lora_B." in name
        )
        return
    generator = torch.Generator().manual_seed(8)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_" in name:
                parameter.copy_(0.2 * torch.randn(parameter.shape, generator=generator))


@ERRORS
@pytest.mark.parametrize("how", ["random", "trained"])
@pytest.mark.parametrize("kind", sorted(TARGETS))
def test_saved_adapters_reload_to_the_same_predictions(
    kind: str, how: str, tmp_path: Path, plain_auto: Register
) -> None:
    if kind == "llada":
        plain_auto(register_plain_models)
    _, model, method = pair(kind)
    model.save_pretrained(tmp_path / "base")
    peft_model = get_peft_model(model, lora(TARGETS[kind]))
    assert isinstance(peft_model, PeftModel)
    set_adapters(how, tmp_path / "training", peft_model, method)
    peft_model.eval()
    peft_model.save_pretrained(str(tmp_path / "adapter"))
    saved = load_file(tmp_path / "adapter" / "adapter_model.safetensors")
    if kind == "llada":
        assert set(saved) == published_adapter_names(2)

    reloaded = PeftModel.from_pretrained(
        AutoModel.from_pretrained(tmp_path / "base"), tmp_path / "adapter"
    ).eval()
    inner = reloaded.get_base_model()
    assert type(inner) is type(model)
    if kind == "llada":
        assert isinstance(inner, LLaDAModelLM)
    expected = adapters(peft_model)
    assert sorted(adapters(reloaded)) == sorted(expected)
    for name, value in adapters(reloaded).items():
        mdlm.assert_same(value, expected[name], name)

    bound, before = method.bind(reloaded), method.bind(peft_model)
    base = method.bind(AutoModel.from_pretrained(tmp_path / "base").eval())
    # Each call is given its own copy of the state.
    copies = zip(
        reload_states(kind).items(),
        reload_states(kind).values(),
        reload_states(kind).values(),
        strict=True,
    )
    for (name, state), again, once_more in copies:
        with torch.no_grad():
            actual, wanted = bound.predict(state), before.predict(again)
            without = base.predict(once_more)
        for field in mdlm.FIELDS:
            mdlm.assert_same(
                getattr(actual, field), getattr(wanted, field), f"{name}: {field}"
            )
        assert wanted.log_probs is not None and without.log_probs is not None
        assert not torch.equal(wanted.log_probs, without.log_probs), name
