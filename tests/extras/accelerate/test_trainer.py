"""``DiffusionTrainer``, transformers' ``Trainer`` for a model and a diffusion
method.

Its training of the Transformer with MDLM and of LLaDA, without and with
gradient accumulation, is compared with the recorded baseline in
``tests/plain/test_weighted_baseline.py``. Here, for every kind of
:data:`MODELS`: training moves the weights and the evaluation records name the
average that was evaluated; ``evaluate`` and ``predict`` give the loss of a
direct call of ``method.loss``; resuming gives the weights of an uninterrupted
run; and (but ``gaussian_velocity``) in two processes, on the CPU, the loss
goes through the DDP wrapper. Also the recorded batches reaching the method
(from the rows of one ``datasets.Dataset`` of mixed forms and from a list), the
columns it keeps, mixed precision (``bf16`` on the CPU), the checkpoints, the
handing of the method to the evaluation callbacks and their ownership, resuming
a model that was read with ``key_mapping``, and the refusals.

BD3-LM trains on examples of whole blocks (``bound_families.block_examples``).
"""

import copy
import gc
import importlib.util
import logging
import os
import re
import sys
import warnings
import weakref
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from transformers import PreTrainedModel, Trainer, TrainingArguments

from dlmkit.evaluation._records import weights_sha256
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods import BoundMethod, DiffusionMethod, mdlm_method
from dlmkit.models import TransformerModel
from dlmkit.training import (
    DiffusionCollator,
    EvaluationTrainerCallback,
    StepSeedCallback,
)
from dlmkit.training._diffusion_trainer import DiffusionTrainer
from dlmkit.types import LossOutput
from tests.plain import test_weighted_baseline as recorded_baseline
from tests.plain.baseline import inputs, procedures, weighted
from tests.support import bound_families as families
from tests.support.bits import same_values
from tests.support.comparisons import assert_same
from tests.support.sessions import Ended, run_sessions
from tests.support.weighted_methods import WEIGHTS, weighted_method

pytestmark = pytest.mark.filterwarnings("error")

SCRIPT = Path(__file__).with_name("plain_trainer_ddp_script.py")


@pytest.fixture(autouse=True)
def _its_inputs(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    families.give_a_test_its_inputs(request, monkeypatch)


# --- the models with their methods ------------------------------------------------

MODELS = (
    "transformer",
    "llada",
    "dream",
    "nemotron",
    "mdlm",
    "bd3lm",
    "sedd",
    "sedd_uniform",
    "udlm",
    "gaussian",
    "gaussian_velocity",
    "embedding_flow",
    "elf",
)
"""Every kind trained, by its name in ``bound_families``."""

TWO_MODELS = ("llada", "transformer")
"""The models of the mixed-precision test."""

BATCH_MODELS = (*TWO_MODELS, "mdlm")
"""The models of the recorded batches."""


def model_of(kind: str) -> BoundMethod:
    return families.bound(kind, 4 if kind == "transformer" else 7, dropout=0.1)


def transformer() -> tuple[nn.Module, DiffusionMethod]:
    bound = model_of("transformer")
    return bound.network, bound.method


# --- training ----------------------------------------------------------------------


def record_arguments(
    work: Path, accumulation: int, **options: Any
) -> TrainingArguments:
    """The arguments of ``weighted._trainer``."""
    values: dict[str, Any] = {
        "output_dir": str(work),
        "max_steps": procedures.TRAINING_STEPS,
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


@pytest.mark.parametrize("accumulation", [1, 2])
@pytest.mark.parametrize("kind", MODELS)
def test_training_moves_the_weights_and_the_average_is_evaluated(
    kind: str, accumulation: int, tmp_path: Path
) -> None:
    bound = model_of(kind)
    start = procedures.state_dict(bound)
    # BD3-LM's objective needs a structure that the bound among the tasks of the
    # callbacks does not build.
    callbacks = accumulation == 1 and kind != "bd3lm"
    with procedures.one_thread():
        outputs = weighted._trainer(
            tmp_path, bound, accumulation=accumulation, callbacks=callbacks
        )
    assert outputs.values["global_step"] == procedures.TRAINING_STEPS
    losses = outputs.tensors["losses"]
    assert len(losses) == procedures.TRAINING_STEPS * accumulation
    assert bool(torch.isfinite(losses).all())
    final = procedures.state_dict(bound)
    assert any(not torch.equal(v, start[k]) for k, v in final.items()), (
        "the training did not move the weights"
    )
    if not callbacks:
        return
    average = {
        key.removeprefix("ema/"): value
        for key, value in outputs.tensors.items()
        if key.startswith("ema/")
    }
    assert average.keys() == final.keys()
    assert any(not torch.equal(v, final[k]) for k, v in average.items())
    # The average was evaluated: its weights give the identity's hash.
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


@pytest.mark.parametrize("kind", TWO_MODELS)
def test_mixed_precision_covers_the_methods_loss(kind: str, tmp_path: Path) -> None:
    """Three steps with ``bf16=True`` on the CPU, then ``evaluate`` and
    ``predict``. Accelerate runs a model's forward under autocast and converts
    its outputs to float32; the method's loss is computed outside that forward,
    and must run under the same autocast and be converted the same way."""
    bound = model_of(kind)
    objective = bound.method.objective
    precision = LowPrecisionLoss(objective)
    losses = procedures.TrainingLosses(objective)
    trainer = DiffusionTrainer(
        bound.network,
        bound.method,
        record_arguments(tmp_path, 1, bf16=True),
        train_dataset=procedures._Examples(inputs.examples()),
        data_collator=inputs.collator(),
        callbacks=[StepSeedCallback()],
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
    rows = procedures._Examples(inputs.examples()[:4])
    trainer.evaluate(rows)
    trainer.predict(rows)
    # The matrix product rounded the training losses to bfloat16: a loss
    # computed outside autocast would be float32.
    assert losses.remove().dtype == torch.bfloat16
    # Every call of the objective, three training steps, one evaluation and
    # one prediction, ran under autocast.
    assert precision.autocast == [True] * 5
    # And each loss was converted to float32.
    assert dtypes == [torch.float32] * 5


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


def recorded_batches() -> dict[str, Tensor]:
    """The recorded outputs of the collator; skipped where the environment is
    not the recorded one."""
    expected, environment = recorded_baseline._recorded(
        recorded_baseline.MANIFEST, "collator"
    )
    with procedures.one_thread():
        here = procedures.environment()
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
    return expected.tensors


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
    expected = recorded_batches()
    rows = inputs.examples()
    bound = model_of(kind)
    trainer = Recording(
        bound.network,
        bound.method,
        record_arguments(
            tmp_path, 1, max_steps=2, train_sampling_strategy="sequential"
        ),
        train_dataset=recorded_dataset(rows) if form == "dataset" else rows,
        data_collator=inputs.collator(),
    )
    trainer.train()
    assert len(trainer.batches) == 2
    for index, batch in enumerate(trainer.batches):
        prefix = f"batch/{index}/"
        recorded = {
            key.removeprefix(prefix): value
            for key, value in expected.items()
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
            assert_same(batch[key], value, key)


MIXED_FORMS = {
    # Indices into the baseline's examples: plain sequences 0, 1, 4, 6, 7;
    # labels with context 2; prompt and completion 3, 5.
    "ids+labelled": [0, 2, 1, 4],
    "ids+prompt": [0, 3, 1, 5],
    "labelled+prompt": [2, 3, 2, 5],
    "ids+labelled+prompt": list(range(8)),
}


@pytest.mark.parametrize("mix", sorted(MIXED_FORMS))
def test_one_dataset_of_mixed_forms_trains_as_the_list(
    mix: str, tmp_path: Path
) -> None:
    # One datasets.Dataset holding examples of several forms (None in the
    # columns an example lacks) gives the loss the batches that the same
    # examples give as a list.
    examples = inputs.examples()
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
        trainer = Recording(
            *transformer(),
            arguments,
            train_dataset=dataset,
            data_collator=inputs.collator(),
        )
        trainer.train()
        received[data] = trainer.batches
    expected = [inputs.collator()(rows[i : i + 4]) for i in range(0, len(rows), 4)]
    for data, batches in received.items():
        assert len(batches) == len(expected), data
        for index, (batch, wanted) in enumerate(zip(batches, expected, strict=True)):
            assert sorted(batch) == sorted(wanted), (data, index)
            for key, value in wanted.items():
                assert_same(batch[key], value, f"{data}/{index}/{key}")


class KeyRecorder(DiffusionCollator):
    """The collator, recording the keys of every example it receives."""

    def __init__(self) -> None:
        super().__init__(pad_token_id=inputs.PAD)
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
def test_the_labels_column_is_kept(form: str, tmp_path: Path) -> None:
    # With the default remove_unused_columns, Trainer drops the columns that
    # the model's forward does not name: for a datasets.Dataset from the
    # dataset, for another dataset in a wrapper of the collator. The model's
    # forward does not name labels, so Trainer alone would drop the
    # labels and train every position as a target; DiffusionTrainer keeps
    # them.
    model, method = transformer()
    arguments = record_arguments(tmp_path, 1, remove_unused_columns=True)
    kept = {
        "method": DiffusionTrainer(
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
    assert {tuple(k) for k in keys["method"]} == {("input_ids", "label", "labels")}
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
        data_collator=inputs.collator(),
    )
    trainer.train()
    (batch,) = trainer.batches
    rows = column_rows()[:4]
    expected = inputs.collator()(
        [{"input_ids": r["input_ids"], "labels": r["labels"]} for r in rows]
    )
    assert sorted(batch) == sorted(expected)
    for key, value in expected.items():
        assert_same(batch[key], value, key)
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
    bound = model_of(kind)
    model, method = bound.network, bound.method
    rows = inputs.examples()[:4]
    # The reference's own model, method and batch, made before the trainer
    # runs, which could change those it is given.
    own_model, own_method = copy.deepcopy(model), copy.deepcopy(method)
    own_batch = inputs.collator()(inputs.examples()[:4])
    trainer = Recording(
        model,
        method,
        eval_arguments(tmp_path),
        eval_dataset=rows,
        data_collator=inputs.collator(),
    )
    torch.manual_seed(21)
    metrics = trainer.evaluate()
    torch.manual_seed(21)
    predicted = trainer.predict(procedures._Examples(rows))
    assert not model.training and not method.training
    # Both calls computed the loss of the collated batch, from the same
    # generator state (the data loader draws its seed from the default
    # generator first).
    assert len(trainer.batches) == 2
    for seen in trainer.batches:
        assert sorted(seen) == sorted(own_batch)
        for key, value in own_batch.items():
            assert_same(seen[key], value, key)
    assert_same(*trainer.generator_states, "generator state")
    # That batch and state, through the method directly, in eval mode.
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.set_rng_state(trainer.generator_states[0])
        own_method.eval()
        expected = own_method.loss(own_model.eval(), own_batch).loss
    assert same_values(metrics["eval_loss"], expected.item())
    assert predicted.predictions is None and predicted.label_ids is None
    assert predicted.metrics is not None
    assert same_values(predicted.metrics["test_loss"], expected.item())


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
        train_dataset=inputs.examples(),
        eval_dataset=inputs.examples()[:4],
        data_collator=inputs.collator(),
    )
    trainer.train()
    trainer.evaluate()
    hook.remove()
    assert modes == [(True, True), (False, False)]


# --- the loss scaling of gradient accumulation ------------------------------------


class KeywordTransformer(TransformerModel):
    """A Transformer whose ``forward`` takes ``**kwargs``: Trainer
    would count the target tokens for it and not divide the loss."""

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return super().forward(*args, **kwargs)


def test_the_loss_is_divided_by_the_accumulation_steps_whatever_forward_takes(
    tmp_path: Path,
) -> None:
    weights = []
    for cls in (TransformerModel, KeywordTransformer):
        _, method = transformer()
        model = cls(inputs.transformer_network(0.1))
        model.load_state_dict(transformer()[0].state_dict())
        trainer = DiffusionTrainer(
            model,
            method,
            record_arguments(tmp_path / cls.__name__, 2),
            train_dataset=inputs.examples(),
            data_collator=inputs.collator(),
            callbacks=[StepSeedCallback()],
        )
        assert not trainer.model_accepts_loss_kwargs
        trainer.train()
        weights.append(model.state_dict())
    assert weights[0].keys() == weights[1].keys()
    for name, value in weights[0].items():
        assert_same(weights[1][name], value, name)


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
    bound = model_of(kind)
    method = bound.method
    model = bound.network if model is None else model
    trainer = DiffusionTrainer(
        model,
        method,
        resume_arguments(work, max_steps),
        train_dataset=procedures._Examples(inputs.examples()),
        data_collator=inputs.collator(),
        callbacks=[StepSeedCallback()],
    )
    losses = procedures.TrainingLosses(method.objective)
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


# --- resuming after a load with key_mapping ----------------------------------------

OUTPUT_LAYER = {
    "llada": "model.transformer.ff_out.",
    "nemotron": "diffusion_head.",
}
"""The prefix of the output layer's names, by kind."""

SOURCE_PREFIX = "lm_head."
"""The output layer's prefix in the source files of these tests."""


class _Messages(logging.Handler):
    """Keeps the messages of the logger it is added to."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.messages.append(record.getMessage())


def network_of(kind: str) -> PreTrainedModel:
    network = model_of(kind).network
    assert isinstance(network, PreTrainedModel)
    return network


def source_files(kind: str, directory: Path) -> Path:
    """A saved model whose output layer has another name in the file, so that
    ``key_mapping`` renames that layer only."""
    network_of(kind).save_pretrained(directory)
    file = directory / "model.safetensors"
    renamed = {
        name.replace(OUTPUT_LAYER[kind], SOURCE_PREFIX): value
        for name, value in load_file(file).items()
    }
    save_file(renamed, file, metadata={"format": "pt"})
    return directory


def read_with_mapping(kind: str, directory: Path) -> Any:
    model_class: Any = type(network_of(kind))
    model, info = model_class.from_pretrained(
        directory,
        key_mapping={rf"^{re.escape(SOURCE_PREFIX)}": OUTPUT_LAYER[kind]},
        output_loading_info=True,
    )
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    return model


def weights(model: nn.Module) -> dict[str, Tensor]:
    return {name: value.clone() for name, value in model.state_dict().items()}


def assert_same_weights(actual: dict[str, Tensor], expected: dict[str, Tensor]) -> None:
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        assert_same(actual[name], value, name)


def resumed_at_the_end(
    kind: str, work: Path, model: nn.Module
) -> tuple[dict[str, Tensor], list[str]]:
    """The weights after resuming ``model`` from the checkpoint of the last
    step (so no step follows), and what ``Trainer`` logged."""
    trainer = DiffusionTrainer(
        model,
        model_of(kind).method,
        resume_arguments(work, 2),
        train_dataset=inputs.examples(),
        data_collator=inputs.collator(),
        callbacks=[StepSeedCallback()],
    )
    handler = _Messages()
    logger = logging.getLogger("transformers.trainer")
    logger.addHandler(handler)
    try:
        trainer.train(resume_from_checkpoint=str(work / "checkpoint-2"))
    finally:
        logger.removeHandler(handler)
    return weights(model), handler.messages


def names_warnings(messages: list[str]) -> list[str]:
    return [
        text for text in messages if "missing keys" in text or "unexpected keys" in text
    ]


@pytest.mark.parametrize("kind", list(OUTPUT_LAYER))
def test_resuming_after_a_key_mapping_does_not_read_the_renamed_tensors(
    kind: str, tmp_path: Path
) -> None:
    """transformers' behaviour, which the documentation warns of: the
    checkpoint has the source's names, and ``Trainer`` reads it without the
    mapping."""
    source = source_files(kind, tmp_path / "source")
    model = read_with_mapping(kind, source)
    start = weights(model)
    work = tmp_path / "run"
    resume_run(kind, work, 2, model=model)
    trained = weights(model)
    renamed = f"{OUTPUT_LAYER[kind]}weight"
    assert not torch.equal(trained[renamed], start[renamed])

    resumed, messages = resumed_at_the_end(kind, work, read_with_mapping(kind, source))
    assert not torch.equal(resumed[renamed], trained[renamed]), (
        "transformers' Trainer now restores the tensors that key_mapping "
        "renamed: remove the warnings about it from the guide "
        "docs/guides/from-causal-lm.md and from docs/concepts/internals.md"
    )
    assert torch.equal(resumed[renamed], start[renamed])
    # The tensors the mapping did not rename are the checkpoint's.
    for name in trained.keys() - {renamed}:
        assert torch.equal(resumed[name], trained[name]), name
    missing, unexpected = names_warnings(messages)
    assert "missing keys" in missing
    assert renamed in missing
    assert "unexpected keys" in unexpected
    assert f"{SOURCE_PREFIX}weight" in unexpected

    # Read with the mapping again, the checkpoint gives the trained weights,
    # and resuming leaves them; the warnings are still logged.
    recovered = read_with_mapping(kind, work / "checkpoint-2")
    assert_same_weights(weights(recovered), trained)
    resumed, messages = resumed_at_the_end(kind, work, recovered)
    assert_same_weights(resumed, trained)
    assert len(names_warnings(messages)) == 2


@pytest.mark.parametrize("kind", list(OUTPUT_LAYER))
def test_a_model_saved_once_under_its_own_names_resumes_with_the_trained_weights(
    kind: str, tmp_path: Path
) -> None:
    converted = tmp_path / "converted"
    read = read_with_mapping(kind, source_files(kind, tmp_path / "source"))
    read.save_pretrained(converted, save_original_format=False)
    model_class = type(network_of(kind))
    model: Any = model_class.from_pretrained(converted)
    assert_same_weights(weights(model), weights(read))
    start = weights(model)
    work = tmp_path / "run"
    resume_run(kind, work, 2, model=model)
    trained = weights(model)
    renamed = f"{OUTPUT_LAYER[kind]}weight"
    assert not torch.equal(trained[renamed], start[renamed])

    again: Any = model_class.from_pretrained(converted)
    resumed, messages = resumed_at_the_end(kind, work, again)
    assert_same_weights(resumed, trained)
    assert names_warnings(messages) == []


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
    assert_same(after["losses"], straight["losses"][2:], "losses")
    assert straight["optimizer"]["state"]
    assert same_values(after["optimizer"], straight["optimizer"])
    expected = uninterrupted.state_dict()
    assert resumed.state_dict().keys() == expected.keys()
    for name, value in expected.items():
        assert_same(resumed.state_dict()[name], value, name)
    # The checkpoint holds the model and Trainer's own files, nothing
    # of the method: the saved weights are the model's, under its names.
    # transformers saves a generation configuration for a model that inherits
    # its GenerationMixin, here Nemotron-Labs-Diffusion only.
    generation = {"generation_config.json"} if kind == "nemotron" else set()
    assert {p.name for p in checkpoint.iterdir()} == CHECKPOINT_FILES | generation
    saved = load_file(checkpoint / "model.safetensors")
    state = halfway.state_dict()
    assert set(saved) <= set(state)
    for name, value in saved.items():
        assert_same(value, state[name], name)
    assert isinstance(halfway, PreTrainedModel)
    reloaded = type(halfway).from_pretrained(checkpoint)
    for name, value in reloaded.state_dict().items():
        assert_same(value, state[name], name)
    for path in checkpoint.glob("*.json"):
        text = path.read_text()
        assert "MDLMObjective" not in text and "MaskedDiffusion" not in text, path


@pytest.mark.parametrize("kind", [kind for kind in MODELS if kind not in TWO_MODELS])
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
        assert_same(resumed.state_dict()[name], value, name)


# --- the method of the evaluation callbacks ---------------------------------------


def evaluation_callback(every_n_steps: int = 3) -> EvaluationTrainerCallback:
    return EvaluationTrainerCallback(
        inputs.training_tasks(),
        name="plain",
        every_n_steps=every_n_steps,
        seed=5,
        sampler=inputs.ancestral_sampler(),
        batch_size=2,
    )


def trainer_of(method: DiffusionMethod, work: Path, **options: Any) -> DiffusionTrainer:
    return DiffusionTrainer(
        transformer()[0],
        method,
        record_arguments(work, 1, max_steps=1),
        train_dataset=inputs.examples(),
        data_collator=inputs.collator(),
        **options,
    )


def test_a_callback_given_at_construction_receives_the_method(tmp_path: Path) -> None:
    method = mdlm_method(mask_token_id=inputs.MASK)
    callbacks = [evaluation_callback(), evaluation_callback()]
    trainer = trainer_of(method, tmp_path, callbacks=callbacks)
    assert trainer.method is method
    assert all(callback._method is method for callback in callbacks)


def test_a_callback_added_later_receives_the_method(tmp_path: Path) -> None:
    method = mdlm_method(mask_token_id=inputs.MASK)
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
    first = mdlm_method(mask_token_id=inputs.MASK)
    second = first if same else mdlm_method(mask_token_id=inputs.MASK)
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
    method = mdlm_method(mask_token_id=inputs.MASK)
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
    first = mdlm_method(mask_token_id=inputs.MASK)
    callback = evaluation_callback()
    owner = trainer_of(first, tmp_path / "a", callbacks=[callback])
    # The callback does not keep its trainer alive.
    alive = weakref.ref(owner)
    del owner
    gc.collect()
    assert alive() is None
    assert callback._method is None
    second = mdlm_method(mask_token_id=inputs.MASK)
    other = trainer_of(second, tmp_path / "b", callbacks=[callback])
    assert callback._method is second
    assert callback in other.callback_handler.callbacks


@pytest.mark.parametrize("how", ["remove", "remove by class", "pop"])
def test_a_removed_callback_gives_the_method_back(how: str, tmp_path: Path) -> None:
    first = mdlm_method(mask_token_id=inputs.MASK)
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
    second = mdlm_method(mask_token_id=inputs.MASK)
    # Kept alive: a collected trainer no longer owns its callbacks.
    other = trainer_of(second, tmp_path / "b")
    other.add_callback(callback)
    assert callback._method is second


def test_a_callback_added_to_the_handler_is_given_the_method_when_training_begins(
    tmp_path: Path,
) -> None:
    # Added around the trainer's own methods, the callback still evaluates
    # the model bound to the trainer's method.
    method = mdlm_method(mask_token_id=inputs.MASK)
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
    method = mdlm_method(mask_token_id=inputs.MASK)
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
    method = mdlm_method(mask_token_id=inputs.VOCAB + 3)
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
    with procedures.one_thread():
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
                assert_same(synced[0][name], synced[1][name], f"{index}/{name}")
                # DDP's operations in its order (halved, then added), which
                # the Lightning DDP test checks on values that tell it from
                # the half of the sum.
                mean = local[0][name] / 2 + local[1][name] / 2
                assert_same(synced[0][name], mean, f"{index}/{name}: mean")
                differ |= not torch.equal(local[0][name], local[1][name])
            assert differ, index
    for name, value in runs[0]["final"].items():
        assert_same(value, runs[1]["final"][name], name)
