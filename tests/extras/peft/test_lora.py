"""LoRA through the PEFT API on a model trained with a diffusion
method: DLMKit's Transformer with ``mdlm_method`` and the publisher-named
LLaDA, Dream, Nemotron-Labs-Diffusion, MDLM, BD3-LM, SEDD (absorbing and
uniform), UDLM and ELF with their methods, with
``LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0)`` on ``qkv`` and
``attn_out`` (Transformer), ``q_proj``, ``v_proj`` and ``attn_out`` (LLaDA),
``q_proj``, ``v_proj`` and ``o_proj`` (Dream, Nemotron-Labs-Diffusion),
``attn_qkv`` and ``attn_out`` (MDLM, BD3-LM, SEDD, UDLM) or
``attn.qkv`` and ``attn.proj`` (ELF). BD3-LM trains on examples of
whole blocks (``block_examples``).

Training, three steps with each entrance (``DiffusionModule`` with
Lightning, ``DiffusionTrainer`` with transformers' ``Trainer``), one CPU
process, float32:

- only the adapters have gradients, and the base weights are bit for bit
  those before training;
- at the first step every ``lora_B`` has a non-zero gradient, and after
  three steps every adapted layer has ``lora_A`` or ``lora_B`` changed.

Reloading, for every model: the base model saved with ``save_pretrained``
and the adapters with ``PeftModel.save_pretrained`` (seeded random adapters,
and adapters trained for three steps with ``DiffusionTrainer``), read back
with ``PeftModel.from_pretrained(type(model).from_pretrained(...), ...)``,
give the same adapters and, in eval mode, every field of the bound
prediction bit for bit, each call given its own copy of the state;
the adapters of the publisher-named models are saved under the publishers'
names.

Merging, for every model but ELF and those of the DDiT family (the merged
networks of MDLM, SEDD and UDLM are compared in
``test_ddit_adapters.py``) and both kinds of adapters: in eval mode, after
``merge_and_unload()`` the model is the base model again (its class, no PEFT
module) and the method binds it; every adapted weight is within the empirical
``WEIGHT_RTOL`` of ``W + scaling * (B @ A)`` computed in the test, and every
other tensor is unchanged; every field of the prediction and the loss under a
seeded generator are within the empirical ``MERGE_RTOL`` of the adapted model's
(a global check per output), with the same non-finite entries, and the adapters
move each field of the prediction and each loss by more than ten times that. The
adapters' initial values are drawn from the seeded CPU default generator. The
merged model saved with ``save_pretrained`` reads back with
``from_pretrained`` of its class with no missing, unexpected or mismatched key, and
its weights and prediction are bit for bit the merged model's.

Warnings are errors in every test but those that run Lightning (see
``ERRORS``). The module needs Lightning and Accelerate, so all of it,
reloading included, is skipped where either is missing.
"""

import copy
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("lightning")
pytest.importorskip("accelerate")

import lightning as L
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from peft.tuners.lora import Linear as LoraLinear
from safetensors.torch import load_file
from torch import Tensor, nn
from transformers import PreTrainedModel, TrainerCallback

from dlmkit.methods.method import DiffusionMethod
from dlmkit.models.ddit.configuration_published_ddit import MDLMConfig
from dlmkit.models.ddit.modeling_published_ddit import BD3LM, MDLM, SEDD
from dlmkit.models.ddit.modeling_udlm_duo import UDLM
from dlmkit.models.dream.modeling_dream import DreamModel
from dlmkit.models.elf.modeling_elf import ELF
from dlmkit.models.llada.modeling_llada import LLaDAModelLM
from dlmkit.models.nemotron_diffusion.modeling_nemotron_diffusion import (
    NemotronLabsDiffusionModel,
)
from dlmkit.training import StepSeedCallback
from dlmkit.training._diffusion_trainer import DiffusionTrainer
from dlmkit.training._lightning import DiffusionModule
from tests.baseline import inputs, procedures
from tests.extras.accelerate.test_trainer import record_arguments
from tests.support import bound_families as families
from tests.support.comparisons import FIELDS, assert_same, assert_same_prediction

Weights = dict[str, Tensor]

TARGETS = {
    "transformer": ["qkv", "attn_out"],
    "llada": ["q_proj", "v_proj", "attn_out"],
    "dream": ["q_proj", "v_proj", "o_proj"],
    "nemotron": ["q_proj", "v_proj", "o_proj"],
    "mdlm": ["attn_qkv", "attn_out"],
    "bd3lm": ["attn_qkv", "attn_out"],
    **{kind: ["attn_qkv", "attn_out"] for kind in ("sedd", "sedd_uniform", "udlm")},
    "elf": ["attn.qkv", "attn.proj"],
}
"""The adapted layers of each model, by its name in ``bound_families``."""

MERGED = ["dream", "llada", "nemotron", "transformer"]
"""The models of the merging tests, for which their thresholds were
measured."""

PEFT_PREFIX = "base_model.model."


@pytest.fixture(autouse=True)
def _its_inputs(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    families.give_a_test_its_inputs(request, monkeypatch)


def lora(targets: list[str]) -> LoraConfig:
    return LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=targets)


def model_of(kind: str) -> tuple[PreTrainedModel, DiffusionMethod]:
    """The model with the weights of the trainer's tests, and its method."""
    bound = families.bound(kind, 4 if kind == "transformer" else 7, dropout=0.1)
    network = bound.network
    assert isinstance(network, PreTrainedModel)
    return network, bound.method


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
        max_steps=procedures.TRAINING_STEPS,
        default_root_dir=work,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        num_sanity_val_steps=0,
        limit_val_batches=0,
        callbacks=[callback],
    )
    batches = inputs.batches()
    trainer.fit(
        module,
        procedures._Loader([batches[i % 2] for i in range(procedures.TRAINING_STEPS)]),
        procedures._Loader(batches[:1]),
    )
    assert trainer.global_step == procedures.TRAINING_STEPS


def lightning_run(
    work: Path, model: PeftModel, method: DiffusionMethod
) -> dict[str, Tensor | None]:
    """Three AdamW steps of ``DiffusionModule``; the first gradients."""
    first = LightningGradients(model)
    module = DiffusionModule(model, method, seed=61, learning_rate=1e-2)
    lightning_fit(work, module, first)
    assert first.first is not None
    return first.first


def trainer_run(
    work: Path, model: PeftModel, method: DiffusionMethod
) -> dict[str, Tensor | None]:
    """Three steps of ``DiffusionTrainer``; the first gradients."""
    first = TrainerGradients(model)
    run = DiffusionTrainer(
        model,
        method,
        record_arguments(work, 1),
        train_dataset=procedures._Examples(inputs.examples()),
        data_collator=inputs.collator(),
        callbacks=[StepSeedCallback(), first],
    )
    run.train()
    assert run.state.global_step == procedures.TRAINING_STEPS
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
def test_lora_trains_the_adapters_only(
    kind: str, entrance: str, tmp_path: Path
) -> None:
    network, method = model_of(kind)
    peft_model = get_peft_model(network, lora(TARGETS[kind]))
    assert isinstance(peft_model, PeftModel)
    initial, base = adapters(peft_model), base_weights(peft_model)
    with procedures.one_thread():
        first = ENTRANCES[entrance](tmp_path, peft_model, method)

    # (a) Only the adapters are trainable, and only they have gradients.
    trainable = {n for n, p in peft_model.named_parameters() if p.requires_grad}
    assert trainable == set(initial)
    assert {name for name, grad in first.items() if grad is not None} == trainable

    # (b) The base weights are unchanged.
    assert base_weights(peft_model).keys() == base.keys()
    for name, value in base_weights(peft_model).items():
        assert_same(value, base[name], name)

    # (c) Every lora_B has a gradient at the first step; after three steps,
    # every adapted layer has moved.
    lora_b = [name for name in initial if ".lora_B." in name]
    assert len(lora_b) == len(TARGETS[kind]) * 2  # two blocks
    for name in lora_b:
        grad = first[name]
        assert grad is not None and bool(grad.ne(0).any()), name
    trained = adapters(peft_model)
    layers = {name.split(".lora_")[0] for name in initial}
    for layer in layers:
        moved = [
            name
            for name in initial
            if name.startswith(f"{layer}.lora_")
            and not torch.equal(trained[name], initial[name])
        ]
        assert moved, f"{layer}: neither lora_A nor lora_B changed"


@ERRORS
@pytest.mark.parametrize("target", ["q_proj", "v_proj", "o_proj", "diffusion_head"])
def test_an_adapter_on_a_published_module_of_nemotron_takes_effect(target: str) -> None:
    """The network call reaches the backbone and the output layer through
    methods; they give the modules PEFT replaced, under the publishers'
    names: an adapter on one kind of layer changes the prediction in every
    state (a causal structure among them) and receives a gradient."""
    model, method = model_of("nemotron")
    base = predictions("nemotron", copy.deepcopy(model).eval(), method)
    peft_model = get_peft_model(model, lora([target]))
    assert isinstance(peft_model, PeftModel)
    layers = [
        name.removeprefix(PEFT_PREFIX)
        for name, module in peft_model.named_modules()
        if isinstance(module, LoraLinear)
    ]
    assert layers == (
        [target]
        if target == "diffusion_head"
        else [f"encoder.layers.{i}.self_attn.{target}" for i in range(2)]
    )
    generator = torch.Generator().manual_seed(8)
    with torch.no_grad():
        for name, parameter in peft_model.named_parameters():
            if "lora_" in name:
                parameter.copy_(0.2 * torch.randn(parameter.shape, generator=generator))
    for name, prediction in predictions("nemotron", peft_model.eval(), method).items():
        assert_moved(prediction.log_probs, base[name].log_probs, name)
    peft_model.train()
    batch = inputs.batches()[0]
    method.loss(
        peft_model, batch, generator=torch.Generator().manual_seed(3)
    ).loss.backward()
    for name, gradient in gradients(peft_model).items():
        assert (gradient is not None) == ("lora_" in name), name
        assert gradient is None or bool(gradient.ne(0).any()), name


@pytest.mark.parametrize("target", [["attn_qkv"], ["attn_qkv", "attn_out"]])
def test_explicit_target_modules_name_the_networks_layers(target: list[str]) -> None:
    torch.manual_seed(0)
    network = MDLM(
        MDLMConfig(vocab_size=16, hidden_dim=16, n_blocks=1, n_heads=2, cond_dim=8)
    )
    peft_model = get_peft_model(network, LoraConfig(r=2, target_modules=target))
    wrapped = {
        name.rsplit(".", 1)[-1]
        for name, module in peft_model.named_modules()
        if hasattr(module, "lora_A")
    }
    assert wrapped == set(target)


# --- saving and reloading -----------------------------------------------------------


PUBLISHED: dict[str, tuple[type[PreTrainedModel], str]] = {
    "llada": (LLaDAModelLM, "model.transformer.blocks.{}"),
    "dream": (DreamModel, "model.layers.{}.self_attn"),
    "nemotron": (NemotronLabsDiffusionModel, "encoder.layers.{}.self_attn"),
    "mdlm": (MDLM, "backbone.blocks.{}"),
    "bd3lm": (BD3LM, "backbone.blocks.{}"),
    "sedd": (SEDD, "blocks.{}"),
    "sedd_uniform": (SEDD, "blocks.{}"),
    "udlm": (UDLM, "backbone.blocks.{}"),
    "elf": (ELF, "blocks.{}"),
}
"""The publisher-named models: the class, and the publishers' name of the
module that holds block ``{}``'s adapted layers."""


def published_adapter_names(kind: str, layers: int) -> set[str]:
    block = PUBLISHED[kind][1]
    return {
        f"base_model.model.{block.format(i)}.{layer}.lora_{part}.weight"
        for i in range(layers)
        for layer in TARGETS[kind]
        for part in "AB"
    }


def train_alone(work: Path, model: PeftModel, method: DiffusionMethod) -> None:
    """Three steps of ``DiffusionTrainer``."""
    with procedures.one_thread():
        run = DiffusionTrainer(
            model,
            method,
            record_arguments(work, 1),
            train_dataset=procedures._Examples(inputs.examples()),
            data_collator=inputs.collator(),
            callbacks=[StepSeedCallback()],
        )
        run.train()
    assert run.state.global_step == procedures.TRAINING_STEPS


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
    kind: str, how: str, tmp_path: Path
) -> None:
    model, method = model_of(kind)
    model.save_pretrained(tmp_path / "base")
    peft_model = get_peft_model(model, lora(TARGETS[kind]))
    assert isinstance(peft_model, PeftModel)
    set_adapters(how, tmp_path / "training", peft_model, method)
    peft_model.eval()
    peft_model.save_pretrained(str(tmp_path / "adapter"))
    saved = load_file(tmp_path / "adapter" / "adapter_model.safetensors")
    if kind in PUBLISHED:
        assert set(saved) == published_adapter_names(kind, 2)

    reloaded = PeftModel.from_pretrained(
        type(model).from_pretrained(tmp_path / "base"), tmp_path / "adapter"
    ).eval()
    inner = reloaded.get_base_model()
    assert type(inner) is type(model)
    if kind in PUBLISHED:
        assert isinstance(inner, PUBLISHED[kind][0])
    expected = adapters(peft_model)
    assert sorted(adapters(reloaded)) == sorted(expected)
    for name, value in adapters(reloaded).items():
        assert_same(value, expected[name], name)

    base = type(model).from_pretrained(tmp_path / "base").eval()
    bound, before, unadapted = (
        copy.deepcopy(method).bind(each) for each in (reloaded, peft_model, base)
    )
    # Each call is given its own copy of the state.
    copies = zip(
        families.FAMILIES[kind].states().items(),
        families.FAMILIES[kind].states().values(),
        families.FAMILIES[kind].states().values(),
        strict=True,
    )
    for (name, state), again, once_more in copies:
        with torch.no_grad():
            actual, wanted = bound.predict(state), before.predict(again)
            without = unadapted.predict(once_more)
        for field in FIELDS:
            assert_same(
                getattr(actual, field), getattr(wanted, field), f"{name}: {field}"
            )
        field = next(f for f in FIELDS if getattr(wanted, f) is not None)
        assert not torch.equal(getattr(wanted, field), getattr(without, field)), name


# --- merging ------------------------------------------------------------------------


MERGE_RTOL = 16 * torch.finfo(torch.float32).eps
"""An empirical regression threshold, not a derived error bound, for the
difference between the merged and the adapted model's outputs in these
small CPU float32 inputs. It is a global check per output: the largest
absolute difference of the finite entries of a prediction field must not
exceed ``MERGE_RTOL`` times that field's largest finite magnitude in the
adapted model (for the loss, times the loss itself). It does not bound the
relative error of each entry.

Merging adds ``scaling * (B @ A)`` into each adapted weight, where the
adapted model adds ``scaling * B(A(x))`` to ``W x``: the same sum in another
order, which is why the outputs differ at all (no output was equal). How
far that rounding travels through the layers, the normalisation and the
log-softmax is not derived; the threshold rests on measurements made by
the author with uncommitted scripts, at the locked versions (torch 2.15.0,
transformers 5.26.0, peft 0.22.0) and at the declared lower bounds (torch
2.7.0, transformers 5.24.0, peft 0.22.0). First, both models with the
adapters trained for three steps and six seeded random ones, the reloading
tests' states and six more masked states, and the losses of both batches
under three generator seeds: the largest difference, in units of ``eps``
times the magnitude above, was 2.80 (LLaDA's logits; its log-probabilities
1.05, its losses 1.61; the Transformer's log-probabilities 2.12, its losses
1.83). Second, 100 initial adapters for each model and each kind of
adapters (the states here, the loss under this file's generator seed): 3.31
for a prediction field (LLaDA, random adapters) and 1.63 for a loss, these
two maxima the same in both environments (some smaller values differed in
the last digits); the non-finite entries were the same. 16
``eps`` leaves a margin of more than four times over 3.31.

Dream and Nemotron-Labs-Diffusion were added later under the same threshold.
At the locked versions only, with this file's fixture and 99 other initial
adapters for each kind (the random ones with other values each time), the
largest difference was 5.08 for a prediction field (Dream, random adapters;
Nemotron-Labs-Diffusion's 3.67) and 2.12 for a loss
(Nemotron-Labs-Diffusion, random adapters), a margin of about three times.
This is no evidence for other models, inputs, CPUs or matrix-product
kernels."""

EFFECT_FACTOR = 10
"""An empirical sanity check of the fixtures: in each prediction field of
each state and in each loss, some finite entry of the adapted model must
differ from the base model's by more than ``EFFECT_FACTOR`` times the
threshold above, so that the comparison after merging could see the
adapters. It does not show that every entry or every adapter contributes.

For the predictions it held with a wide margin for every initial value of
the adapters that was sampled. Over the 100 initial adapters of the second
measurement above, for the Transformer and LLaDA with each kind of adapters,
in both environments, the smallest difference was 43,600 ``eps`` (LLaDA,
trained adapters), 2,700 times the threshold; over those of Dream and
Nemotron-Labs-Diffusion, at the locked versions, it was 33,806 ``eps``
(Nemotron-Labs-Diffusion, trained adapters), 2,100 times the threshold.

For the losses it is a property of this file's seeded fixture
(``ADAPTER_SEED``, the training set-up of ``set_adapters``), not of adapters
in general. A loss is a mean over the masked positions, in which the
adapters' changes can cancel: with unseeded initial values, the change of
the first batch's loss for LLaDA with trained adapters went down to 29.5
``eps`` times the loss, below the required 160, for 3 of 100 initial
adapters, and the test failed now and then. With the seeded fixture the
smallest change of a loss is 789 ``eps`` times the loss (LLaDA, trained
adapters; 4.9 times the required 160), the same in every run measured, in
both environments. Dream's and Nemotron-Labs-Diffusion's smallest changes
with this fixture, at the locked versions, are 16,918 (random adapters) and
12,577 (trained adapters) ``eps`` times the loss; with other
initial values Nemotron-Labs-Diffusion's went down to 62.6, below the
required 160, so for it too this is a property of the fixture. Changing
``ADAPTER_SEED`` or the training set-up requires
measuring this again."""


def finite_max(tensor: Tensor) -> float:
    finite = tensor[torch.isfinite(tensor)]
    assert finite.numel() > 0
    return finite.abs().max().item()


def assert_same_non_finite(actual: Tensor, expected: Tensor, what: str) -> None:
    for kind in (torch.isnan, torch.isposinf, torch.isneginf):
        assert torch.equal(kind(actual), kind(expected)), what


def assert_within_merge_threshold(actual: Tensor, expected: Tensor, what: str) -> None:
    """Same non-finite entries; the largest absolute difference of the
    finite entries within ``MERGE_RTOL`` times the largest finite magnitude
    of ``expected``."""
    assert actual.dtype == expected.dtype and actual.shape == expected.shape, what
    assert_same_non_finite(actual, expected, what)
    finite = torch.isfinite(expected)
    threshold = MERGE_RTOL * finite_max(expected)
    difference = (actual[finite] - expected[finite]).abs().max().item()
    assert difference <= threshold, f"{what}: {difference} > {threshold}"


WEIGHT_RTOL = 4 * torch.finfo(torch.float32).eps
"""An empirical threshold for each merged weight against the merge computed
in float64 from the tensors before merging (``expected_merges``): the
largest absolute difference must not exceed ``WEIGHT_RTOL`` times the
largest magnitude of the float64 weight. PEFT computes the merge in float32
(a matrix product, a scaling and a sum, each rounded), so equality is not
expected, and the rounding of a matrix product depends on its kernel. In the
author's measurement with an uncommitted script (both models, the adapters
trained for three steps and six seeded random ones, every adapted weight)
the largest difference was 0.89 ``eps`` times that magnitude (the
Transformer's ``qkv``; LLaDA's 0.85), the same at the locked versions and at
the declared lower bounds above, and no weight was equal; over the 100
initial adapters for each model and each kind of adapters it was 1.19 (the
Transformer, random adapters), and 1.18 for Nemotron-Labs-Diffusion and 1.02
for Dream over their 100 (random adapters, the locked versions). 4 ``eps``
leaves a margin of more than three times over 1.19. This is no evidence for other
models or kernels."""


def assert_within_weight_threshold(actual: Tensor, expected: Tensor, what: str) -> None:
    """``actual`` (float32) is within ``WEIGHT_RTOL`` times the largest
    magnitude of ``expected`` (float64) at every entry."""
    assert actual.dtype == torch.float32 and actual.shape == expected.shape, what
    threshold = WEIGHT_RTOL * expected.abs().max().item()
    difference = (actual.double() - expected).abs().max().item()
    assert difference <= threshold, f"{what}: {difference} > {threshold}"


def assert_moved(adapted: Tensor, base: Tensor, what: str) -> None:
    """Some finite entry of ``adapted`` differs from ``base`` by more than
    ``EFFECT_FACTOR`` times the threshold of the comparison after merging."""
    finite = torch.isfinite(adapted) & torch.isfinite(base)
    moved = (adapted[finite] - base[finite]).abs().max().item()
    assert moved > EFFECT_FACTOR * MERGE_RTOL * finite_max(adapted), what


ADAPTER_SEED = 0
"""The seed of the adapters' initial values in the merging tests."""


def seeded_peft_model(model: PreTrainedModel, kind: str) -> PeftModel:
    """``get_peft_model`` with torch's CPU default generator seeded with
    ``ADAPTER_SEED``. Only the CPU default generator is seeded, and its
    state is saved before and restored afterwards; no accelerator generator
    is touched. PEFT draws the adapters' initial values from that generator
    on the CPU, so without the seed the adapters, and the effect of three
    training steps, depend on what ran before in the process."""
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(ADAPTER_SEED)
        peft_model = get_peft_model(model, lora(TARGETS[kind]))
    assert isinstance(peft_model, PeftModel)
    return peft_model


def predictions(kind: str, model: nn.Module, method: DiffusionMethod) -> dict[str, Any]:
    """The bound prediction of every state, each call given its own copy, by a
    copy of the method."""
    bound = copy.deepcopy(method).bind(model)
    with torch.no_grad():
        return {
            name: bound.predict(families.FAMILIES[kind].states()[name])
            for name in families.FAMILIES[kind].states()
        }


def losses(model: nn.Module, method: DiffusionMethod) -> list[Tensor]:
    """The loss of each batch under a seeded generator, by a copy of the
    method."""
    method = copy.deepcopy(method)
    with torch.no_grad():
        return [
            method.loss(model, batch, generator=torch.Generator().manual_seed(3)).loss
            for batch in inputs.batches()
        ]


def expected_merges(model: PeftModel) -> dict[str, Tensor]:
    """The merged weight of every adapted layer, by the merged model's name,
    computed in float64 from the tensors before merging as PEFT defines the
    merge of a LoRA linear layer: ``W + scaling * (B @ A)``, transposed when
    the layer stores its weight as ``(in, out)`` (``fan_in_fan_out``).
    Transformer's ``qkv`` is one linear layer whose weight stacks the three
    projections, so its adapter acts on the stacked weight as a whole."""
    merges = {}
    for name, module in model.named_modules():
        if not isinstance(module, LoraLinear):
            continue
        (adapter,) = module.active_adapters
        delta = (
            module.lora_B[adapter].weight.double()
            @ module.lora_A[adapter].weight.double()
        )
        if module.fan_in_fan_out:
            delta = delta.T
        base = module.get_base_layer().weight.double()
        merges[f"{name.removeprefix(PEFT_PREFIX)}.weight"] = (
            base + module.scaling[adapter] * delta
        )
    return merges


@ERRORS
@pytest.mark.parametrize("how", ["random", "trained"])
@pytest.mark.parametrize("kind", MERGED)
def test_merged_adapters_match_the_adapted_model_within_thresholds(
    kind: str, how: str, tmp_path: Path
) -> None:
    model, method = model_of(kind)
    base = copy.deepcopy(model).eval()
    peft_model = seeded_peft_model(model, kind)
    set_adapters(how, tmp_path / "training", peft_model, method)
    peft_model.eval()
    adapted, adapted_losses = (
        predictions(kind, peft_model, method),
        losses(peft_model, method),
    )
    without, base_losses = predictions(kind, base, method), losses(base, method)
    merges = expected_merges(peft_model)
    # Every target of every block (two blocks) is adapted.
    config = peft_model.peft_config["default"]
    assert isinstance(config, LoraConfig) and config.target_modules is not None
    targets = config.target_modules
    assert len(merges) == len(targets) * 2
    assert {name.split(".")[-2] for name in merges} == set(targets)

    # The adapters change every field of the prediction and the losses.
    for name, prediction in adapted.items():
        for field in FIELDS:
            value = getattr(prediction, field)
            if value is not None:
                assert_moved(value, getattr(without[name], field), f"{name}: {field}")
    for index, (value, plain) in enumerate(
        zip(adapted_losses, base_losses, strict=True)
    ):
        assert_moved(value, plain, f"loss {index}")

    merged = peft_model.merge_and_unload()
    assert type(merged) is type(base)
    if kind in PUBLISHED:
        assert isinstance(merged, PUBLISHED[kind][0])
    assert not [
        name
        for name, module in merged.named_modules()
        if type(module).__module__.split(".")[0] == "peft"
    ]
    assert sorted(merged.state_dict()) == sorted(base.state_dict())
    merged.eval()

    # Each adapted weight is the merge computed above, within the weights'
    # threshold; every other tensor is the base model's, exactly.
    for name, value in merged.state_dict().items():
        if name in merges:
            assert_within_weight_threshold(value, merges[name], name)
        else:
            assert_same(value, base.state_dict()[name], name)
    assert method.bind(merged).network is merged

    after = predictions(kind, merged, method)
    for name, prediction in adapted.items():
        for field in FIELDS:
            expected, actual = getattr(prediction, field), getattr(after[name], field)
            if expected is None:
                assert actual is None, f"{name}: {field}"
                continue
            assert actual is not None, f"{name}: {field}"
            assert_within_merge_threshold(actual, expected, f"{name}: {field}")
    for index, (value, expected) in enumerate(
        zip(losses(merged, method), adapted_losses, strict=True)
    ):
        assert_within_merge_threshold(value, expected, f"loss {index}")

    # The merged model saves and reads back.
    assert isinstance(merged, PreTrainedModel)
    merged.save_pretrained(tmp_path / "merged")
    reloaded, info = type(merged).from_pretrained(
        tmp_path / "merged", output_loading_info=True
    )
    for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        assert not info[key], (key, info[key])
    assert type(reloaded) is type(merged)
    reloaded.eval()
    weights = merged.state_dict()
    assert sorted(reloaded.state_dict()) == sorted(weights)
    for name, value in reloaded.state_dict().items():
        assert_same(value, weights[name], name)
    again = predictions(kind, reloaded, method)
    for name, prediction in predictions(kind, merged, method).items():
        assert_same_prediction(again[name], prediction)
