"""``DiffusionTrainer``, transformers' ``Trainer`` for a plain model and a
diffusion method, trains as ``Trainer`` trains the composed model with the
same weights (the Transformer with MDLM, and the publisher-named LLaDA, Dream,
Nemotron-Labs-Diffusion, MDLM and BD3-LM with their methods; and SEDD,
absorbing and uniform, UDLM, Gaussian embedding diffusion,
``flung_config``'s flow and ELF, from
``tests/support/score_and_embedding_families.py``), against two references:

- the composed model's ``Trainer`` run in the same process, as the baseline's
  ``record.py`` runs it (``StepSeedCallback``, the collator, three optimizer
  steps, without and with gradient accumulation of two; for the Transformer
  MDLM and the families from SEDD on also ``EMATrainerCallback`` and
  ``EvaluationTrainerCallback``; SEDD and UDLM without gradient clipping, see
  ``OTHER_ORDER``): the loss of every training forward call, the final weights
  (by the mapped name), the moving average, and every field of the evaluation
  records but the identity fields that differ by construction;
- the baseline recorded at the pinned commit (``tests/plain/baseline``,
  cases ``trainer``, ``trainer_accumulation``, ``llada_trainer``,
  ``llada_trainer_accumulation`` and ``collator``), the same values, bit for
  bit, compared only where the environment is the recorded one (else
  skipped as not run). It has no training case of the other families: these
  are compared with the composed model's ``Trainer`` only. The identity fields
  of the plain run's evaluation records are computed here directly.

Both runs go through ``Trainer``'s loop and the same prediction and loss
functions, so the same-process comparison does not catch a regression of
that shared code; the baseline does. The other tests check what is
``DiffusionTrainer``'s own: the recorded batches reaching the method (the
Transformer and LLaDA, from the rows of one ``datasets.Dataset`` of mixed
forms and from a list; and, for the composed model's ``Trainer`` too, one such
dataset against a list for each mix of forms), the columns it keeps (run, with
a ``datasets.Dataset`` and a list), mixed precision against the composed
model's ``Trainer`` (``bf16`` on the CPU, the same two models), ``evaluate``
and ``predict`` against a direct call of ``method.loss``, the checkpoints and
resuming, the handing of the method to the evaluation callbacks and their
ownership, the refusals, and (in two processes, on the CPU) that the loss
goes through the DDP wrapper.

BD3-LM trains on examples of whole blocks (``block_examples``), on both sides.
"""

import copy
import gc
import importlib.util
import os
import sys
import warnings
import weakref
from collections.abc import Callable
from functools import partial
from pathlib import Path
from types import ModuleType
from typing import Any, NamedTuple

import pytest
import torch
from safetensors.torch import load_file
from torch import Tensor, nn
from transformers import PreTrainedModel, Trainer, TrainingArguments

from dlmkit._methods.method import DiffusionMethod
from dlmkit._methods.presets import mdlm_method
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models import DiffusionLanguageModel, TransformerModel
from dlmkit.samplers import Sampler
from dlmkit.training import (
    DiffusionLanguageModelCollator,
    EMATrainerCallback,
    EvaluationTrainerCallback,
    StepSeedCallback,
)
from dlmkit.training._plain_trainer import DiffusionTrainer
from dlmkit.types import LossOutput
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
from tests.support.sessions import Ended, run_sessions
from tests.support.weighted_methods import WEIGHTS, weighted_method

pytestmark = pytest.mark.filterwarnings("error")

SCRIPT = Path(__file__).with_name("plain_trainer_ddp_script.py")


@pytest.fixture(autouse=True)
def _whole_blocks(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    families.give_bd3lm_whole_blocks(request, monkeypatch)
    scored.give_a_test_its_inputs(request, monkeypatch)


# --- the plain models with their methods, and the composed names ------------------


def transformer(
    seed: int = 4, dropout: float = 0.1
) -> tuple[nn.Module, DiffusionMethod]:
    """The plain Transformer with the weights of the baseline's composed
    model of that seed, and ``mdlm_method``."""
    _, bound = mdlm.pair(seed=seed, dropout=dropout)
    return bound.network, bound.method


def plain_llada(seed: int = 7) -> tuple[nn.Module, DiffusionMethod]:
    """The publisher-named LLaDA with the weights of the baseline's composed
    LLaDA of that seed, and ``llada_method``."""
    _, bound = llada.pair(seed=seed)
    return bound.network, bound.method


def plain_dream(seed: int = 7) -> tuple[nn.Module, DiffusionMethod]:
    """The publisher-named Dream with the weights of the baseline's composed
    Dream of that seed, and ``dream_method``."""
    _, bound = dream.pair(seed=seed)
    return bound.network, bound.method


def plain_nemotron(seed: int = 7) -> tuple[nn.Module, DiffusionMethod]:
    """The publisher-named Nemotron-Labs-Diffusion with the weights of the
    baseline's composed one of that seed, and ``nemotron_diffusion_method``."""
    _, bound = nemotron.pair(seed=seed)
    return bound.network, bound.method


def plain_mdlm(seed: int = 7) -> tuple[nn.Module, DiffusionMethod]:
    """The publisher-named MDLM with the weights of the composed MDLM over the
    DDiT of that seed, and ``mdlm_method``."""
    _, bound = published_mdlm.pair(seed=seed, dropout=0.1)
    return bound.network, bound.method


def plain_bd3lm(seed: int = 7) -> tuple[nn.Module, DiffusionMethod]:
    """The publisher-named BD3-LM with the weights of the composed one of that
    seed, and ``bd3lm_method`` with the block length and the range of times
    read from the model."""
    _, bound = families.bd3lm_pair(seed=seed, dropout=0.1)
    return bound.network, bound.method


def plain_scored(kind: str) -> tuple[nn.Module, DiffusionMethod]:
    """The plain model of a family of ``score_and_embedding_families`` with
    the weights of its composed model, and its method."""
    _, bound = scored.FAMILIES[kind].pair(seed=7, dropout=0.1)
    return bound.network, bound.method


def composed_scored(kind: str) -> DiffusionLanguageModel:
    return scored.FAMILIES[kind].pair(seed=7, dropout=0.1)[0]


def transformer_name(name: str) -> str:
    return f"network.{name}"


def llada_name(name: str) -> str:
    return f"network.{llada.port_name(name)}"


def dream_name(name: str) -> str:
    return f"network.{name}"


def nemotron_name(name: str) -> str:
    return f"network.{nemotron.port_name(name)}"


def ddit_name(name: str) -> str:
    return f"network.{families.ddit_network_name(name)}"


MODELS: dict[str, Callable[[], tuple[nn.Module, DiffusionMethod]]] = {
    "transformer": transformer,
    "llada": plain_llada,
    "dream": plain_dream,
    "nemotron": plain_nemotron,
    "mdlm": plain_mdlm,
    "bd3lm": plain_bd3lm,
    **{kind: partial(plain_scored, kind) for kind in scored.TRAINED},
}

COMPOSED: dict[str, Callable[[], DiffusionLanguageModel]] = {
    "transformer": lambda: cases.transformer_mdlm(seed=4, dropout=0.1),
    "llada": lambda: cases.llada(seed=7),
    "dream": lambda: cases.dream(seed=7),
    "nemotron": lambda: cases.nemotron(seed=7),
    "mdlm": lambda: published_mdlm.pair(seed=7, dropout=0.1)[0],
    "bd3lm": lambda: families.bd3lm_pair(seed=7, dropout=0.1)[0],
    **{kind: partial(composed_scored, kind) for kind in scored.TRAINED},
}
"""The composed model with each plain model's weights."""

TWO_MODELS = ("llada", "transformer")
"""The models of the mixed-precision comparison."""

BATCH_MODELS = (*TWO_MODELS, "mdlm")
"""The models of the recorded batches."""


class Case(NamedTuple):
    """A recorded ``Trainer`` case of ``record.py`` and its plain run."""

    plain: Callable[[], tuple[nn.Module, DiffusionMethod]]
    name: Callable[[str], str]
    accumulation: int
    callbacks: bool
    sampler: Callable[[], Sampler] = cases.ancestral_sampler
    """The sampler of the plain run's evaluation callback."""
    clipped: bool = True
    """Whether the gradients are clipped, as ``Trainer`` does by default."""


CASES = {
    "trainer": Case(transformer, transformer_name, accumulation=1, callbacks=True),
    "trainer_accumulation": Case(
        transformer, transformer_name, accumulation=2, callbacks=False
    ),
    "llada_trainer": Case(plain_llada, llada_name, accumulation=1, callbacks=False),
    "llada_trainer_accumulation": Case(
        plain_llada, llada_name, accumulation=2, callbacks=False
    ),
}


class Unrecorded(NamedTuple):
    """A case of the same procedure that the baseline does not hold: the
    composed model and the plain run."""

    composed: Callable[[], DiffusionLanguageModel]
    case: Case


UNRECORDED = {
    f"{kind}_trainer{suffix}": Unrecorded(
        COMPOSED[kind],
        Case(MODELS[kind], name, accumulation, callbacks=kind == "mdlm" and not suffix),
    )
    for kind, name in (
        ("dream", dream_name),
        ("nemotron", nemotron_name),
        ("mdlm", ddit_name),
        ("bd3lm", ddit_name),
    )
    for suffix, accumulation in (("", 1), ("_accumulation", 2))
}
OTHER_ORDER = ("sedd", "sedd_uniform", "udlm")
"""The kinds compared without clipping. Clipping divides by the norm of all
gradients, summed in the order of the parameters, and the plain model's order
(the publisher's) is not the composed one's. From equal gradients the norm
can so differ in its last bit, and every weight after it: it does for UDLM."""
UNRECORDED |= {
    f"{kind}_trainer{suffix}": Unrecorded(
        COMPOSED[kind],
        Case(
            MODELS[kind],
            scored.FAMILIES[kind].composed_name,
            accumulation,
            callbacks=not suffix,
            sampler=scored.FAMILIES[kind].sampler,
            clipped=kind not in OTHER_ORDER,
        ),
    )
    for kind in scored.TRAINED
    for suffix, accumulation in (("", 1), ("_accumulation", 2))
}


# --- the procedure of record._trainer, with DiffusionTrainer ----------------------


def record_arguments(
    work: Path, accumulation: int, **options: Any
) -> TrainingArguments:
    """The arguments of ``record._trainer``."""
    values: dict[str, Any] = {
        "output_dir": str(work),
        "max_steps": record.TRAINING_STEPS,
        "per_device_train_batch_size": 4,
        "gradient_accumulation_steps": accumulation,
        "learning_rate": 1e-2,
        "seed": 71,
        "use_cpu": True,
        "report_to": [],
        "save_strategy": "no",
        "logging_strategy": "no",
        "disable_tqdm": True,
        "dataloader_num_workers": 0,
        "remove_unused_columns": False,
        **options,
    }
    return TrainingArguments(**values)


UNCLIPPED = {"max_grad_norm": 0.0}


def plain_run(work: Path, case: Case) -> record.Outputs:
    """``record._trainer`` with ``DiffusionTrainer`` on the plain model: the
    loss of every training call of the objective, the final weights and the
    average under the composed names, and the evaluation records, whose
    identity is checked here against direct computations."""
    model, method = case.plain()
    outputs = record.Outputs()
    ema = EMATrainerCallback(decay=0.5)
    evaluation = EvaluationTrainerCallback(
        cases.training_tasks(),
        name="baseline",
        every_n_steps=record.TRAINING_STEPS,
        seed=70,
        sampler=case.sampler(),
        ema=ema,
        weights_sha256=True,
    )
    # The objective's output is the loss the composed model's forward returns.
    losses = record.TrainingLosses(method.objective)
    run = DiffusionTrainer(
        model,
        method,
        record_arguments(
            work, case.accumulation, **({} if case.clipped else UNCLIPPED)
        ),
        train_dataset=record._Examples(cases.examples()),
        data_collator=cases.collator(),
        callbacks=[StepSeedCallback(), ema, evaluation]
        if case.callbacks
        else [StepSeedCallback()],
    )
    run.train()
    outputs.tensors["losses"] = losses.remove()
    assert len(outputs.tensors["losses"]) == record.TRAINING_STEPS * case.accumulation
    for name, value in families.ddit_shared(model.state_dict()).items():
        outputs.tensors[f"weights/{case.name(name)}"] = value.detach().clone()
    outputs.values["global_step"] = run.state.global_step
    if case.callbacks:
        assert ema.average is not None
        for name, value in families.ddit_shared(ema.average).items():
            outputs.tensors[f"ema/{case.name(name)}"] = value.detach().clone()
        outputs.values["evaluation_step"] = evaluation.latest_step
        outputs.values["evaluation"] = record.evaluation_values(evaluation.latest)
        identities = plain_evaluation.models_in(outputs.values["evaluation"])
        assert len(identities) == len(cases.training_tasks())
        # The average was evaluated: its weights give the identity's hash.
        with ema.ema_weights(model):
            for identity in identities:
                plain_evaluation.assert_bound_identity(
                    identity, method.bind(model), None, hashed=True
                )
        families.without_stored_buffers(identities, model)
    return record.finish(outputs)


def assert_same_outputs(actual: record.Outputs, expected: record.Outputs) -> None:
    """Every tensor bit for bit and every value exactly (floats by their bit
    patterns); the evaluation records (the plain run's are bound) without the
    identity fields."""
    assert sorted(actual.tensors) == sorted(expected.tensors)
    for key, value in expected.tensors.items():
        mdlm.assert_same(actual.tensors[key], value, key)
    mine, theirs = dict(actual.values), dict(expected.values)
    if "evaluation" in theirs:
        assert same_values(
            plain_evaluation.without_identities(mine.pop("evaluation"), bound=True),
            plain_evaluation.without_identities(theirs.pop("evaluation"), bound=False),
        )
    assert same_values(mine, theirs)


def baseline(case: str) -> record.Outputs:
    """The recorded outputs of ``case``; skipped where the environment is
    not the recorded one."""
    part = mdlm._holder(case)
    with record.one_thread():
        here = record.environment()
    recorded = mdlm._file(part)["provenance"]["environment"]
    differences = [
        f"{name}: recorded {recorded.get(name)!r}, here {here.get(name)!r}"
        for name in sorted(set(recorded) | set(here))
        if recorded.get(name) != here.get(name)
    ]
    if differences:
        pytest.skip(
            "not run: the environment differs from the recorded one ("
            + "; ".join(differences)
            + ")"
        )
    entry = mdlm._file(part)["cases"][case]
    tensors = mdlm._tensors(part)
    return record.Outputs(
        tensors={key: tensors[f"{case}/{key}"] for key in entry["tensors"]},
        values=copy.deepcopy(entry["values"]),
    )


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_plain_trainer_matches_the_composed_trainer(
    case: str, tmp_path: Path
) -> None:
    composed = record.run(case, tmp_path / "composed")
    with record.one_thread():
        plain = plain_run(tmp_path / "plain", CASES[case])
    assert_same_outputs(plain, composed)


@pytest.mark.parametrize("case", sorted(UNRECORDED))
def test_the_plain_trainer_matches_the_composed_trainer_without_a_record(
    case: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    build, plain_case = UNRECORDED[case]
    if not plain_case.clipped:
        # record._trainer imports the class when it runs.
        monkeypatch.setattr(
            sys.modules["transformers"],
            "TrainingArguments",
            partial(TrainingArguments, **UNCLIPPED),
        )
    with record.one_thread():
        model = build()
        start = record.state_dict(model)
        composed = record.finish(
            record._trainer(
                tmp_path / "composed",
                model,
                accumulation=plain_case.accumulation,
                callbacks=plain_case.callbacks,
            )
        )
        plain = plain_run(tmp_path / "plain", plain_case)
    assert_same_outputs(plain, composed)
    assert any(
        not torch.equal(value, plain.tensors[f"weights/{name}"])
        for name, value in start.items()
    ), "the training did not move the weights"


@pytest.mark.recorded_environment
@pytest.mark.parametrize("case", sorted(CASES))
def test_the_plain_trainer_matches_the_baseline(case: str, tmp_path: Path) -> None:
    expected = baseline(case)
    with record.one_thread():
        plain = plain_run(tmp_path, CASES[case])
    assert_same_outputs(plain, expected)


# --- mixed precision --------------------------------------------------------------


class LowPrecisionLoss:
    """A forward hook of an objective: the loss passes through a matrix
    product, which autocast runs in its lower precision, and whether autocast
    is on at each call is recorded."""

    def __init__(self, objective: nn.Module) -> None:
        self.autocast: list[bool] = []
        self.handle = objective.register_forward_hook(self)

    def __call__(self, module: nn.Module, args: Any, output: Any) -> LossOutput:
        self.autocast.append(torch.is_autocast_enabled("cpu"))
        loss = (output.loss.reshape(1, 1) @ torch.ones(1, 1)).reshape(())
        return LossOutput(loss=loss, metrics=output.metrics)


def mixed_precision_run(kind: str, plain: bool, work: Path) -> dict[str, Any]:
    """Three steps with ``bf16=True`` on the CPU, then ``evaluate`` and
    ``predict``, with the composed model's ``Trainer`` or with
    ``DiffusionTrainer`` on the plain model with the same weights."""
    composed, bound = (
        mdlm.pair(seed=4, dropout=0.1) if kind == "transformer" else llada.pair(seed=7)
    )
    model, objective = (
        (bound.network, bound.method.objective)
        if plain
        else (composed, composed.objective)
    )
    precision = LowPrecisionLoss(objective)
    losses = record.TrainingLosses(objective)
    arguments = record_arguments(work, 1, bf16=True)
    options: dict[str, Any] = {
        "train_dataset": record._Examples(cases.examples()),
        "data_collator": cases.collator(),
        "callbacks": [StepSeedCallback()],
    }
    trainer = (
        DiffusionTrainer(model, bound.method, arguments, **options)
        if plain
        else Trainer(model=model, args=arguments, **options)
    )
    # The dtype of every loss that Trainer receives.
    dtypes: list[torch.dtype] = []
    compute_loss = trainer.compute_loss

    def recording(*args: Any, **kwargs: Any) -> Any:
        loss = compute_loss(*args, **kwargs)
        dtypes.append((loss[0] if isinstance(loss, tuple) else loss).dtype)
        return loss

    trainer.compute_loss = recording
    trainer.train()
    rows = record._Examples(cases.examples()[:4])
    evaluated = trainer.evaluate(rows)["eval_loss"]
    predicted = trainer.predict(rows).metrics
    assert predicted is not None
    name = transformer_name if kind == "transformer" else llada_name
    weights = {
        (name(key) if plain else key): value.detach().clone()
        for key, value in model.state_dict().items()
    }
    return {
        "losses": losses.remove(),
        "evaluate": evaluated,
        "predict": predicted["test_loss"],
        "weights": weights,
        "autocast": precision.autocast,
        "dtypes": dtypes,
    }


@pytest.mark.parametrize("kind", TWO_MODELS)
def test_mixed_precision_is_the_composed_trainers(kind: str, tmp_path: Path) -> None:
    # Accelerate runs the model's forward under autocast and converts its
    # outputs to float32: the composed model's forward holds the objective,
    # so the method's loss must run under the same autocast, and be
    # converted the same way, in training, evaluation and prediction.
    with record.one_thread():
        composed = mixed_precision_run(kind, False, tmp_path / "composed")
        plain = mixed_precision_run(kind, True, tmp_path / "plain")
    # The matrix product rounded the training losses to bfloat16: a loss
    # computed outside autocast would be float32 and differ.
    assert composed["losses"].dtype == torch.bfloat16
    mdlm.assert_same(plain["losses"], composed["losses"], "losses")
    assert same_values(plain["evaluate"], composed["evaluate"])
    assert same_values(plain["predict"], composed["predict"])
    assert sorted(plain["weights"]) == sorted(composed["weights"])
    for key, value in composed["weights"].items():
        mdlm.assert_same(plain["weights"][key], value, key)
    # Every call of the objective, three training steps, one evaluation and
    # one prediction, ran under autocast.
    assert composed["autocast"] == [True] * 5
    assert plain["autocast"] == [True] * 5
    # Accelerate converted the composed model's loss to float32; the
    # method's is converted the same way.
    assert composed["dtypes"] == plain["dtypes"] == [torch.float32] * 5


# --- the batches and the columns --------------------------------------------------


class Recording(DiffusionTrainer):
    """Keeps a copy of every batch that reaches ``compute_loss``, and the
    state of torch's CPU generator the loss starts from."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.batches: list[dict[str, Tensor]] = []
        self.generator_states: list[Tensor] = []

    def compute_loss(self, model: nn.Module, inputs: Any, *args: Any, **kwargs: Any):
        self.batches.append({k: v.detach().clone() for k, v in inputs.items()})
        self.generator_states.append(torch.get_rng_state())
        return super().compute_loss(model, inputs, *args, **kwargs)


def recorded_dataset(rows: list[dict[str, list[int]]]) -> Any:
    """The examples, in their order, as the rows of one ``datasets.Dataset``.
    Arrow gives every row every column, ``None`` where the example has none,
    and the collator reads a key given as ``None`` as an absent key."""
    datasets = pytest.importorskip("datasets")
    names = sorted({name for row in rows for name in row})
    dataset = datasets.Dataset.from_dict(
        {name: [row.get(name) for row in rows] for name in names}
    )
    stored = [dataset[i] for i in range(len(rows))]
    assert all(set(row) == set(names) for row in stored)
    assert [{k: v for k, v in row.items() if v is not None} for row in stored] == rows
    return dataset


@pytest.mark.recorded_environment
@pytest.mark.parametrize(
    ("kind", "form"),
    [(kind, form) for kind in BATCH_MODELS for form in ("dataset", "list")],
    ids=[f"{kind}-{form}" for kind in BATCH_MODELS for form in ("dataset", "list")],
)
def test_the_batches_reach_the_method_as_recorded(
    kind: str, form: str, tmp_path: Path
) -> None:
    # The examples of every form, in their order (sequential sampling), in
    # two batches of four: the batches the method receives are the
    # collator's recorded ones, labels included.
    expected = baseline("collator")
    rows = cases.examples()
    model, method = MODELS[kind]()
    trainer = Recording(
        model,
        method,
        record_arguments(
            tmp_path, 1, max_steps=2, train_sampling_strategy="sequential"
        ),
        train_dataset=recorded_dataset(rows) if form == "dataset" else rows,
        data_collator=cases.collator(),
    )
    trainer.train()
    assert len(trainer.batches) == 2
    for index, batch in enumerate(trainer.batches):
        prefix = f"batch/{index}/"
        recorded = {
            key.removeprefix(prefix): value
            for key, value in expected.tensors.items()
            if key.startswith(prefix)
        }
        assert (
            sorted(batch)
            == sorted(recorded)
            == [
                "attention_mask",
                "input_ids",
                "labels",
            ]
        )
        for key, value in recorded.items():
            mdlm.assert_same(batch[key], value, key)


class RecordingComposed(Trainer):
    """``Trainer`` of the composed model, keeping a copy of every batch that
    reaches ``compute_loss``."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.batches: list[dict[str, Tensor]] = []

    def compute_loss(self, model: nn.Module, inputs: Any, *args: Any, **kwargs: Any):
        self.batches.append({k: v.detach().clone() for k, v in inputs.items()})
        return super().compute_loss(model, inputs, *args, **kwargs)


MIXED_FORMS = {
    # Indices into the baseline's examples: plain sequences 0, 1, 4, 6, 7;
    # labels with context 2; prompt and completion 3, 5.
    "ids+labelled": [0, 2, 1, 4],
    "ids+prompt": [0, 3, 1, 5],
    "labelled+prompt": [2, 3, 2, 5],
    "ids+labelled+prompt": list(range(8)),
}


@pytest.mark.parametrize("trainer_kind", ["composed", "plain"])
@pytest.mark.parametrize("mix", sorted(MIXED_FORMS))
def test_one_dataset_of_mixed_forms_trains_as_the_list(
    trainer_kind: str, mix: str, tmp_path: Path
) -> None:
    # One datasets.Dataset holding examples of several forms (None in the
    # columns an example lacks) gives the loss the batches that the same
    # examples give as a list, for the composed model's Trainer and for
    # DiffusionTrainer.
    examples = cases.examples()
    rows = [examples[i] for i in MIXED_FORMS[mix]]
    received = {}
    for data in ("dataset", "list"):
        arguments = record_arguments(
            tmp_path / data,
            1,
            max_steps=len(rows) // 4,
            train_sampling_strategy="sequential",
        )
        dataset = recorded_dataset(rows) if data == "dataset" else rows
        if trainer_kind == "composed":
            trainer: RecordingComposed | Recording = RecordingComposed(
                model=mdlm.pair(seed=4, dropout=0.1)[0],
                args=arguments,
                train_dataset=dataset,
                data_collator=cases.collator(),
            )
        else:
            trainer = Recording(
                *transformer(),
                arguments,
                train_dataset=dataset,
                data_collator=cases.collator(),
            )
        trainer.train()
        received[data] = trainer.batches
    expected = [cases.collator()(rows[i : i + 4]) for i in range(0, len(rows), 4)]
    for data, batches in received.items():
        assert len(batches) == len(expected), data
        for index, (batch, wanted) in enumerate(zip(batches, expected, strict=True)):
            assert sorted(batch) == sorted(wanted), (data, index)
            for key, value in wanted.items():
                mdlm.assert_same(batch[key], value, f"{data}/{index}/{key}")


class KeyRecorder(DiffusionLanguageModelCollator):
    """The collator, recording the keys of every example it receives."""

    def __init__(self) -> None:
        super().__init__(pad_token_id=cases.PAD)
        self.keys: list[list[str]] = []

    def __call__(self, examples: Any) -> dict[str, Tensor]:
        self.keys.extend(sorted(example) for example in examples)
        return super().__call__(examples)


def column_rows() -> list[dict[str, Any]]:
    """Examples with explicit labels (context positions of -100), a text
    column and a ``label`` column."""
    return [
        {
            "input_ids": [3 + i, 4, 5, 6 + i, 7, 8],
            "labels": [-100, -100, 5, 6 + i, 7, 8],
            "text": f"row {i}",
            "label": i % 2,
        }
        for i in range(8)
    ]


def column_data(form: str) -> Any:
    if form == "dataset":
        datasets = pytest.importorskip("datasets")
        return datasets.Dataset.from_list(column_rows())
    return column_rows()


def collated_keys(trainer: Trainer) -> list[list[str]]:
    collator = trainer.data_collator
    assert isinstance(collator, KeyRecorder)
    next(iter(trainer.get_train_dataloader()))
    return collator.keys


@pytest.mark.parametrize("form", ["dataset", "list"])
def test_the_columns_kept_are_the_composed_trainers(form: str, tmp_path: Path) -> None:
    # With the default remove_unused_columns, Trainer drops the columns that
    # the model's forward does not name: for a datasets.Dataset from the
    # dataset, for another dataset in a wrapper of the collator. The plain
    # model's forward does not name labels, so Trainer alone would drop the
    # labels and train every position as a target; DiffusionTrainer keeps
    # the columns that the composed model's Trainer keeps.
    model, method = transformer()
    composed, _ = mdlm.pair(seed=4, dropout=0.1)
    arguments = record_arguments(tmp_path, 1, remove_unused_columns=True)
    kept = {
        "composed": Trainer(
            model=composed,
            args=arguments,
            train_dataset=column_data(form),
            data_collator=KeyRecorder(),
        ),
        "plain": DiffusionTrainer(
            model,
            method,
            arguments,
            train_dataset=column_data(form),
            data_collator=KeyRecorder(),
        ),
        "trainer alone": Trainer(
            model=transformer()[0],
            args=arguments,
            train_dataset=column_data(form),
            data_collator=KeyRecorder(),
        ),
    }
    # accelerate's loader reads one batch ahead: each read one or two.
    keys = {name: collated_keys(trainer) for name, trainer in kept.items()}
    assert all(len(seen) in (4, 8) for seen in keys.values()), keys
    assert {tuple(k) for k in keys["plain"]} == {("input_ids", "label", "labels")}
    assert {tuple(k) for k in keys["composed"]} == {("input_ids", "label", "labels")}
    assert {tuple(k) for k in keys["trainer alone"]} == {("input_ids", "label")}


@pytest.mark.parametrize("form", ["dataset", "list"])
def test_the_labels_of_a_column_reach_the_method(form: str, tmp_path: Path) -> None:
    model, method = transformer()
    trainer = Recording(
        model,
        method,
        record_arguments(
            tmp_path,
            1,
            max_steps=1,
            remove_unused_columns=True,
            train_sampling_strategy="sequential",
        ),
        train_dataset=column_data(form),
        data_collator=cases.collator(),
    )
    trainer.train()
    (batch,) = trainer.batches
    rows = column_rows()[:4]
    expected = cases.collator()(
        [{"input_ids": r["input_ids"], "labels": r["labels"]} for r in rows]
    )
    assert sorted(batch) == sorted(expected)
    for key, value in expected.items():
        mdlm.assert_same(batch[key], value, key)
    assert bool((batch["labels"][:, :2] == -100).all())


# --- evaluate and predict ---------------------------------------------------------


def eval_arguments(work: Path) -> TrainingArguments:
    return TrainingArguments(
        output_dir=str(work),
        per_device_eval_batch_size=4,
        use_cpu=True,
        report_to=[],
        disable_tqdm=True,
        dataloader_num_workers=0,
        remove_unused_columns=False,
    )


@pytest.mark.parametrize("kind", sorted(MODELS))
def test_evaluate_and_predict_give_the_loss_of_the_method(
    kind: str, tmp_path: Path
) -> None:
    model, method = MODELS[kind]()
    rows = cases.examples()[:4]
    # The reference's own model, method and batch, made before the trainer
    # runs, which could change those it is given.
    own_model, own_method = copy.deepcopy(model), copy.deepcopy(method)
    own_batch = cases.collator()(cases.examples()[:4])
    trainer = Recording(
        model,
        method,
        eval_arguments(tmp_path),
        eval_dataset=rows,
        data_collator=cases.collator(),
    )
    torch.manual_seed(21)
    metrics = trainer.evaluate()
    torch.manual_seed(21)
    predicted = trainer.predict(record._Examples(rows))
    assert not model.training and not method.training
    # Both calls computed the loss of the collated batch, from the same
    # generator state (the data loader draws its seed from the default
    # generator first).
    assert len(trainer.batches) == 2
    for seen in trainer.batches:
        assert sorted(seen) == sorted(own_batch)
        for key, value in own_batch.items():
            mdlm.assert_same(seen[key], value, key)
    mdlm.assert_same(*trainer.generator_states, "generator state")
    # That batch and state, through the method directly, in eval mode.
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.set_rng_state(trainer.generator_states[0])
        own_method.eval()
        expected = own_method.loss(own_model.eval(), own_batch).loss
    assert same_values(metrics["eval_loss"], expected.item())
    assert predicted.predictions is None and predicted.label_ids is None
    assert predicted.metrics is not None
    assert same_values(predicted.metrics["test_loss"], expected.item())
    # The composed model's Trainer with the same weights gives the same loss.
    composed = COMPOSED[kind]()
    # Seeded after construction, as above: Trainer seeds the generators
    # with its arguments' seed when it is built.
    reference = Trainer(
        model=composed,
        args=eval_arguments(tmp_path),
        eval_dataset=cases.examples()[:4],
        data_collator=cases.collator(),
    )
    torch.manual_seed(21)
    assert same_values(metrics["eval_loss"], reference.evaluate()["eval_loss"])


def test_the_method_follows_the_models_mode(tmp_path: Path) -> None:
    model, method = transformer()
    method.eval()
    modes: list[tuple[bool, bool]] = []
    hook = method.objective.register_forward_pre_hook(
        lambda module, args: modes.append((args[0].model.training, module.training))
    )
    trainer = DiffusionTrainer(
        model,
        method,
        record_arguments(tmp_path, 1, max_steps=1),
        train_dataset=cases.examples(),
        eval_dataset=cases.examples()[:4],
        data_collator=cases.collator(),
    )
    trainer.train()
    trainer.evaluate()
    hook.remove()
    assert modes == [(True, True), (False, False)]


# --- the loss scaling of gradient accumulation ------------------------------------


class KeywordTransformer(TransformerModel):
    """A plain Transformer whose ``forward`` takes ``**kwargs``: Trainer
    would count the target tokens for it and not divide the loss."""

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return super().forward(*args, **kwargs)


def test_the_loss_is_divided_by_the_accumulation_steps_whatever_forward_takes(
    tmp_path: Path,
) -> None:
    weights = []
    for cls in (TransformerModel, KeywordTransformer):
        _, method = transformer()
        model = cls(cases.transformer_network(0.1))
        model.load_state_dict(transformer()[0].state_dict())
        trainer = DiffusionTrainer(
            model,
            method,
            record_arguments(tmp_path / cls.__name__, 2),
            train_dataset=cases.examples(),
            data_collator=cases.collator(),
            callbacks=[StepSeedCallback()],
        )
        assert not trainer.model_accepts_loss_kwargs
        trainer.train()
        weights.append(model.state_dict())
    assert weights[0].keys() == weights[1].keys()
    for name, value in weights[0].items():
        mdlm.assert_same(weights[1][name], value, name)


# --- saving and resuming ----------------------------------------------------------


def resume_arguments(work: Path, max_steps: int) -> TrainingArguments:
    # A constant learning rate: a run of two steps has the schedule of the
    # first two steps of a run of four.
    return record_arguments(
        work,
        1,
        max_steps=max_steps,
        lr_scheduler_type="constant",
        save_strategy="steps",
        save_steps=2,
    )


def resume_run(
    kind: str,
    work: Path,
    max_steps: int,
    checkpoint: str | None = None,
    model: nn.Module | None = None,
    seen: dict[str, Any] | None = None,
) -> nn.Module:
    """Train to ``max_steps``; ``seen`` is given the loss of every step taken
    and the state of the optimizer at the end."""
    # A new model (with a configuration of its own) and a new method for
    # every run: a resumed run is given the method again, as it is given the
    # model.
    built, method = MODELS[kind]()
    model = built if model is None else model
    trainer = DiffusionTrainer(
        model,
        method,
        resume_arguments(work, max_steps),
        train_dataset=record._Examples(cases.examples()),
        data_collator=cases.collator(),
        callbacks=[StepSeedCallback()],
    )
    losses = record.TrainingLosses(method.objective)
    # Resuming, transformers' Trainer also reads the checkpoint's config.json
    # as a bare PreTrainedConfig, which warns of a deprecated field in it.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        trainer.train(resume_from_checkpoint=checkpoint)
    assert [str(warning.message) for warning in caught] == []
    taken = losses.remove()
    if seen is not None:
        assert trainer.optimizer is not None
        seen["losses"] = taken
        seen["optimizer"] = trainer.optimizer.state_dict()
    return model


CHECKPOINT_FILES = {
    "config.json",
    "model.safetensors",
    "optimizer.pt",
    "rng_state.pth",
    "scheduler.pt",
    "trainer_state.json",
    "training_args.bin",
}


@pytest.mark.parametrize("kind", sorted(MODELS))
def test_a_resumed_run_gives_the_weights_of_an_uninterrupted_one(
    kind: str, tmp_path: Path
) -> None:
    straight: dict[str, Any] = {}
    after: dict[str, Any] = {}
    uninterrupted = resume_run(kind, tmp_path / "straight", 4, seen=straight)
    halfway = resume_run(kind, tmp_path / "first", 2)
    checkpoint = tmp_path / "first" / "checkpoint-2"
    resumed = resume_run(kind, tmp_path / "first", 4, str(checkpoint), seen=after)
    # The resumed run takes the last two steps, with their losses, and ends
    # with the same state of the optimizer.
    assert len(straight["losses"]) == 4
    mdlm.assert_same(after["losses"], straight["losses"][2:], "losses")
    assert straight["optimizer"]["state"]
    assert same_values(after["optimizer"], straight["optimizer"])
    expected = uninterrupted.state_dict()
    assert resumed.state_dict().keys() == expected.keys()
    for name, value in expected.items():
        mdlm.assert_same(resumed.state_dict()[name], value, name)
    # The checkpoint holds the plain model and Trainer's own files, nothing
    # of the method: the saved weights are the model's, under its names.
    # transformers saves a generation configuration for a model that inherits
    # its GenerationMixin, here the plain Nemotron-Labs-Diffusion only.
    generation = {"generation_config.json"} if kind == "nemotron" else set()
    assert {p.name for p in checkpoint.iterdir()} == CHECKPOINT_FILES | generation
    saved = load_file(checkpoint / "model.safetensors")
    state = halfway.state_dict()
    assert set(saved) <= set(state)
    for name, value in saved.items():
        mdlm.assert_same(value, state[name], name)
    assert isinstance(halfway, PreTrainedModel)
    reloaded = type(halfway).from_pretrained(checkpoint)
    for name, value in reloaded.state_dict().items():
        mdlm.assert_same(value, state[name], name)
    for path in checkpoint.glob("*.json"):
        text = path.read_text()
        assert "MDLMObjective" not in text and "MaskedDiffusion" not in text, path


@pytest.mark.parametrize(
    "kind", ["dream", "nemotron", "mdlm", "bd3lm", *scored.TRAINED]
)
def test_a_run_resumed_on_the_model_read_from_the_checkpoint_is_the_same(
    kind: str, tmp_path: Path
) -> None:
    # The model of the resumed run is read from the checkpoint, so its
    # configuration comes from the file alone, not from the first run's
    # object, to which Dream's network writes when it is built.
    uninterrupted = resume_run(kind, tmp_path / "straight", 4)
    halfway = resume_run(kind, tmp_path / "first", 2)
    assert isinstance(halfway, PreTrainedModel)
    checkpoint = tmp_path / "first" / "checkpoint-2"
    read = type(halfway).from_pretrained(checkpoint)
    assert read.config is not halfway.config
    resumed = resume_run(kind, tmp_path / "first", 4, str(checkpoint), model=read)
    assert resumed is read
    expected = uninterrupted.state_dict()
    assert resumed.state_dict().keys() == expected.keys()
    for name, value in expected.items():
        mdlm.assert_same(resumed.state_dict()[name], value, name)


# --- clipping -----------------------------------------------------------------------


PUBLISHED_ORDER: dict[str, tuple[Callable[..., Any], Callable[[str], str]]] = {
    "mdlm": (published_mdlm.pair, ddit_name),
    "bd3lm": (families.bd3lm_pair, ddit_name),
    **{
        kind: (scored.FAMILIES[kind].pair, scored.FAMILIES[kind].composed_name)
        for kind in ("sedd", "udlm", "duo")
    },
}


@pytest.mark.parametrize("kind", sorted(PUBLISHED_ORDER))
def test_equal_gradients_clip_to_other_bits_in_the_published_order(kind: str) -> None:
    """Why ``OTHER_ORDER`` is compared without clipping: the plain model holds
    the composed model's parameters in another order, and
    ``clip_grad_norm_``, which ``Trainer`` calls, sums the squares of the
    gradients' norms in that order. For some of 50 seeded draws of equal
    gradients the two norms, and gradients clipped by them, differ in bits;
    no norm by more than a few units in the last place."""
    make, rename = PUBLISHED_ORDER[kind]
    composed, bound = make(seed=7)
    theirs = {n: p for n, p in composed.named_parameters() if p.requires_grad}
    mine = {rename(n): p for n, p in bound.network.named_parameters()}
    assert mine.keys() == theirs.keys() and list(mine) != list(theirs)
    generator = torch.Generator().manual_seed(12)
    norms_differ = gradients_differ = 0
    for _ in range(50):
        for name, parameter in theirs.items():
            gradient = torch.randn(parameter.shape, generator=generator)
            parameter.grad, mine[name].grad = gradient.clone(), gradient.clone()
        norm, expected = (
            torch.nn.utils.clip_grad_norm_(list(side.values()), 1.0)
            for side in (mine, theirs)
        )
        assert expected > 1.0
        torch.testing.assert_close(
            norm, expected, rtol=8 * torch.finfo(torch.float32).eps, atol=0.0
        )
        norms_differ += not same_values(norm, expected)
        gradients_differ += any(
            not same_values(mine[n].grad, p.grad) for n, p in theirs.items()
        )
    assert norms_differ and gradients_differ


# --- the method of the evaluation callbacks ---------------------------------------


def evaluation_callback(every_n_steps: int = 3) -> EvaluationTrainerCallback:
    return EvaluationTrainerCallback(
        cases.training_tasks(),
        name="plain",
        every_n_steps=every_n_steps,
        seed=5,
        sampler=cases.ancestral_sampler(),
        batch_size=2,
    )


def trainer_of(method: DiffusionMethod, work: Path, **options: Any) -> DiffusionTrainer:
    return DiffusionTrainer(
        transformer()[0],
        method,
        record_arguments(work, 1, max_steps=1),
        train_dataset=cases.examples(),
        data_collator=cases.collator(),
        **options,
    )


def test_a_callback_given_at_construction_receives_the_method(tmp_path: Path) -> None:
    method = mdlm_method(mask_token_id=cases.MASK)
    callbacks = [evaluation_callback(), evaluation_callback()]
    trainer = trainer_of(method, tmp_path, callbacks=callbacks)
    assert trainer.method is method
    assert all(callback._method is method for callback in callbacks)


def test_a_callback_added_later_receives_the_method(tmp_path: Path) -> None:
    method = mdlm_method(mask_token_id=cases.MASK)
    trainer = trainer_of(method, tmp_path)
    callback = evaluation_callback()
    trainer.add_callback(callback)
    assert callback._method is method
    assert callback in trainer.callback_handler.callbacks


@pytest.mark.parametrize("same", [True, False], ids=["same method", "another method"])
def test_a_callback_of_another_trainer_is_refused(same: bool, tmp_path: Path) -> None:
    # A callback belongs to one live trainer at a time, whatever the method
    # of the other trainer: refused at construction, when added and when
    # training begins, and left as it was.
    first = mdlm_method(mask_token_id=cases.MASK)
    second = first if same else mdlm_method(mask_token_id=cases.MASK)
    callback = evaluation_callback()
    owner = trainer_of(first, tmp_path / "a", callbacks=[callback])
    with pytest.raises(ValueError, match="another DiffusionTrainer"):
        trainer_of(second, tmp_path / "b", callbacks=[callback])
    other = trainer_of(second, tmp_path / "c")
    with pytest.raises(ValueError, match="another DiffusionTrainer"):
        other.add_callback(callback)
    assert callback not in other.callback_handler.callbacks
    other.callback_handler.callbacks.append(callback)
    with pytest.raises(ValueError, match="another DiffusionTrainer"):
        other.train()
    assert other.state.global_step == 0
    assert callback._method is first
    assert callback in owner.callback_handler.callbacks


def test_removing_a_callback_from_a_trainer_that_does_not_own_it_changes_nothing(
    tmp_path: Path,
) -> None:
    method = mdlm_method(mask_token_id=cases.MASK)
    callback = evaluation_callback()
    owner = trainer_of(method, tmp_path / "a", callbacks=[callback])
    other = trainer_of(method, tmp_path / "b")
    for remove in (other.remove_callback, other.pop_callback):
        other.callback_handler.callbacks.append(callback)
        remove(callback)
        assert callback not in other.callback_handler.callbacks
        assert callback._method is method
    # The owner still owns it: another trainer still cannot take it.
    with pytest.raises(ValueError, match="another DiffusionTrainer"):
        other.add_callback(callback)
    assert callback in owner.callback_handler.callbacks


def test_a_callback_is_free_once_its_trainer_is_collected(tmp_path: Path) -> None:
    first = mdlm_method(mask_token_id=cases.MASK)
    callback = evaluation_callback()
    owner = trainer_of(first, tmp_path / "a", callbacks=[callback])
    # The callback does not keep its trainer alive.
    alive = weakref.ref(owner)
    del owner
    gc.collect()
    assert alive() is None
    assert callback._method is None
    second = mdlm_method(mask_token_id=cases.MASK)
    other = trainer_of(second, tmp_path / "b", callbacks=[callback])
    assert callback._method is second
    assert callback in other.callback_handler.callbacks


@pytest.mark.parametrize("how", ["remove", "remove by class", "pop"])
def test_a_removed_callback_gives_the_method_back(how: str, tmp_path: Path) -> None:
    first = mdlm_method(mask_token_id=cases.MASK)
    callback = evaluation_callback()
    trainer = trainer_of(first, tmp_path / "a", callbacks=[callback])
    if how == "remove":
        trainer.remove_callback(callback)
    elif how == "remove by class":
        trainer.remove_callback(EvaluationTrainerCallback)
    else:
        assert trainer.pop_callback(callback) is callback
    assert callback not in trainer.callback_handler.callbacks
    assert callback._method is None
    second = mdlm_method(mask_token_id=cases.MASK)
    # Kept alive: a collected trainer no longer owns its callbacks.
    other = trainer_of(second, tmp_path / "b")
    other.add_callback(callback)
    assert callback._method is second


def test_a_callback_added_to_the_handler_is_given_the_method_when_training_begins(
    tmp_path: Path,
) -> None:
    # Added around the trainer's own methods, the callback still evaluates
    # the model bound to the trainer's method.
    method = mdlm_method(mask_token_id=cases.MASK)
    trainer = trainer_of(method, tmp_path)
    callback = evaluation_callback(every_n_steps=1)
    trainer.callback_handler.callbacks.append(callback)
    assert callback._method is None
    trainer.train()
    assert callback._method is method
    assert callback.latest_step == 1
    for result in callback.latest.values():
        identity = result.conditions["model"]
        assert identity["class"].endswith(".TransformerModel")
        assert identity["method"]["time_input"] == method.time_input


# --- refusals ---------------------------------------------------------------------


def test_a_method_with_trained_parameters_is_refused(tmp_path: Path) -> None:
    method = mdlm_method(mask_token_id=cases.MASK)
    method.objective.register_parameter("scale", nn.Parameter(torch.ones(())))
    with pytest.raises(ValueError, match=r"objective\.scale"):
        trainer_of(method, tmp_path)
    # A frozen tensor is not trained, and Trainer's optimizer would not see
    # it either.
    method.objective.get_parameter("scale").requires_grad_(False)
    trainer_of(method, tmp_path)


def test_a_component_with_weights_is_refused_for_what_the_optimizer_leaves_out(
    tmp_path: Path,
) -> None:
    # The Lightning module trains this method; Trainer's optimizer would leave
    # its weights as they are.
    with pytest.raises(ValueError) as refused:
        trainer_of(weighted_method(1), tmp_path)
    assert str(refused.value) == (
        "the method has parameters that require a gradient "
        f"({', '.join(WEIGHTS)}); Trainer's optimizer trains the model's "
        "parameters only, so a method with trained parameters is not "
        "supported: freeze them (requires_grad_(False))"
    )


def test_what_is_not_a_method_is_refused(tmp_path: Path) -> None:
    model, _ = transformer()
    with pytest.raises(TypeError, match="DiffusionMethod"):
        DiffusionTrainer(model, nn.Identity(), record_arguments(tmp_path, 1))  # ty: ignore[invalid-argument-type]  # the refusal under test


def test_a_model_that_does_not_fit_the_method_is_refused_at_construction(
    tmp_path: Path,
) -> None:
    model, _ = transformer()
    method = mdlm_method(mask_token_id=cases.VOCAB + 3)
    with pytest.raises(IncompatibleComponentsError, match="mask_token_id"):
        DiffusionTrainer(model, method, record_arguments(tmp_path, 1))


def test_a_loss_function_and_label_smoothing_are_refused(tmp_path: Path) -> None:
    model, method = transformer()
    with pytest.raises(ValueError, match="compute_loss_func"):
        DiffusionTrainer(
            model,
            method,
            record_arguments(tmp_path, 1),
            compute_loss_func=lambda outputs, labels, num_items_in_batch: outputs,
        )
    with pytest.raises(ValueError, match="label_smoothing_factor"):
        DiffusionTrainer(
            model, method, record_arguments(tmp_path, 1, label_smoothing_factor=0.1)
        )


def test_data_parallel_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # More than one visible GPU in one process, where Trainer can wrap the
    # model in DataParallel: the method's loss would then be one mean over
    # the gathered batch, not one per replica. Refused conservatively.
    model, method = transformer()
    arguments = record_arguments(tmp_path, 1)
    assert arguments.n_gpu <= 1
    monkeypatch.setattr(arguments, "_n_gpu", 2)
    callback = evaluation_callback()
    with pytest.raises(ValueError, match=r"DataParallel.*torchrun"):
        DiffusionTrainer(model, method, arguments, callbacks=[callback])
    assert callback._method is None


def test_compiling_is_refused(tmp_path: Path) -> None:
    # A compiled model's wrapper hides the declarations the method reads.
    model, method = transformer()
    with pytest.raises(ValueError, match="torch_compile"):
        DiffusionTrainer(
            model, method, record_arguments(tmp_path, 1, torch_compile=True)
        )


def test_compute_metrics_is_refused(tmp_path: Path) -> None:
    # Evaluation gives the loss only; the metrics come from the evaluation
    # callback.
    model, method = transformer()
    with pytest.raises(ValueError, match=r"compute_metrics.*EvaluationTrainerCallback"):
        DiffusionTrainer(
            model,
            method,
            record_arguments(tmp_path, 1),
            compute_metrics=lambda prediction: {},
        )


# --- two processes: DDP on the CPU ------------------------------------------------


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("plain_trainer_ddp_script", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _launch(kind: str, output: Path, timeout: float, *options: str) -> Ended:
    """Run the script in two processes on the CPU."""
    environment = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    for name in ("MASTER_ADDR", "MASTER_PORT", "LOCAL_RANK", "RANK", "WORLD_SIZE"):
        environment.pop(name, None)
    # torch's launcher starts two processes on a free port, in a session of
    # their own: whatever is still running in it is stopped (SIGTERM, then SIGKILL
    # if it outlives that) whatever happens: bounded, not guaranteed (see
    # tests/support/sessions.py).
    command = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node",
        "2",
        str(SCRIPT),
        kind,
        str(output),
        *options,
    ]
    return run_sessions(
        {"launcher": command}, output=output, seconds=timeout, env=environment
    )["launcher"]


def _local_gradients(
    script: ModuleType, kind: str, step: dict[str, Any]
) -> dict[str, Tensor]:
    """One process's loss alone, without DDP: the model with the step's
    weights, the step's batch and generator state, through the method."""
    model = script.build(kind)
    model.load_state_dict(step["weights"])
    model.train()
    with torch.random.fork_rng(devices=[]):
        torch.set_rng_state(step["rng_state"])
        loss = script.method(kind).loss(model, step["inputs"]).loss
    loss.backward()
    return {n: p.grad for n, p in model.named_parameters() if p.grad is not None}


SELF_CONDITIONED = {"embedding_flow": 2, "elf": 3}
"""The kinds whose loss calls the model for an estimate first when a row is
drawn to read it as its self-conditioning input, and the calls such a loss
makes in all (ELF makes two estimates, the second reading the first)."""


@pytest.mark.ddp
def test_ddp_with_the_default_arguments_stops_on_elf(tmp_path: Path) -> None:
    """A known limitation: by default ``Trainer`` has DDP look for the
    parameters that the output of ``forward`` does not depend on, and ELF's
    unembedding, which the loss applies to that output, is taken for one. The
    run stops at the first backward pass; it does not train wrongly."""
    result = _launch("elf", tmp_path, 300)
    assert result.returncode != 0
    error = "RuntimeError: Expected to mark a variable ready only once"
    assert error in result.stderr
    assert "unembed_bias has been marked as ready twice" in result.stderr
    assert not list(tmp_path.glob("rank*.pt"))


@pytest.mark.ddp
@pytest.mark.parametrize("kind", sorted({*MODELS} - {"gaussian_velocity"}))
def test_ddp_synchronises_the_gradients_of_the_loss_through_the_wrapper(
    kind: str, tmp_path: Path
) -> None:
    # Bounded: two processes import the libraries and train three steps of
    # a tiny model; five minutes leave room for a loaded machine.
    options = ["--all-used"] if kind == "elf" else []
    result = _launch(kind, tmp_path, 300, *options)
    assert result.returncode == 0, result.stderr[-4000:]
    script = _script()
    runs = [torch.load(tmp_path / f"rank{rank}.pt") for rank in (0, 1)]
    for run in runs:
        assert run["world_size"] == 2
        assert len(run["steps"]) == script.STEPS
        # Every loss was computed on the DDP wrapper and called it.
        assert {step["class"] for step in run["steps"]} == {"DistributedDataParallel"}
        if kind in SELF_CONDITIONED:
            most = SELF_CONDITIONED[kind] * script.STEPS
            assert script.STEPS < run["wrapper_calls"] <= most
        else:
            assert run["wrapper_calls"] == script.STEPS
    with record.one_thread():
        for index in range(script.STEPS):
            steps = [run["steps"][index] for run in runs]
            # The processes read different batches and draw differently.
            assert not torch.equal(
                steps[0]["inputs"]["input_ids"], steps[1]["inputs"]["input_ids"]
            )
            assert not torch.equal(steps[0]["rng_state"], steps[1]["rng_state"])
            local = [_local_gradients(script, kind, step) for step in steps]
            synced = [step["gradients"] for step in steps]
            assert synced[0].keys() == synced[1].keys() == local[0].keys()
            differ = False
            for name in synced[0]:
                mdlm.assert_same(synced[0][name], synced[1][name], f"{index}/{name}")
                # DDP's operations in its order (halved, then added), which
                # the Lightning DDP test checks on values that tell it from
                # the half of the sum.
                mean = local[0][name] / 2 + local[1][name] / 2
                mdlm.assert_same(synced[0][name], mean, f"{index}/{name}: mean")
                differ |= not torch.equal(local[0][name], local[1][name])
            assert differ, index
    for name, value in runs[0]["final"].items():
        mdlm.assert_same(value, runs[1]["final"][name], name)
