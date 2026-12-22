"""Evaluation of a plain model bound to a diffusion method: the runner, the
sweep and the scheduled evaluation of the training callbacks take the bound
object and give the composed model's records.

Three references:

- the composed model in the same process with the same weights (the
  Transformer with MDLM, and LLaDA): every field of every record but the
  three identity fields that differ by construction (``class``,
  ``config_sha256``, ``weights_sha256`` of ``conditions["model"]``), and
  every per-example value;
- the baseline recorded at the pinned commit (``tests/plain/baseline``,
  cases ``evaluation`` and ``llada_evaluation``), the same fields, compared
  only where the environment is the recorded one (else skipped as not run);
- for the three identity fields, direct computations: the class name of the
  model inside, the SHA-256 of its configuration's JSON, and the hash of its
  state dict written here from the documented format, with every tensor's
  own hash equal to the composed network's under the mapped name.

The composed model and the bound object run the same evaluation code, so
the same-process comparison does not catch a regression of that code; the
baseline does.
"""

import copy
import hashlib
import json
from collections.abc import Callable
from typing import Any, cast

import pytest
import torch
from torch import Tensor, nn
from transformers import PreTrainedModel

from dlmkit._methods.method import BoundMethod
from dlmkit._methods.presets import mdlm_method
from dlmkit.evaluation import (
    EvaluationResult,
    GenerationTask,
    ModelScoringTask,
    SamplerSweep,
    evaluate,
    make_task,
    registered_tasks,
    sweep_samplers,
    task_class,
)
from dlmkit.evaluation._runner import model_identity
from dlmkit.models import DiffusionLanguageModel, TransformerModel
from dlmkit.samplers import MaskedAncestralSampler
from dlmkit.schedules import LinearTimeGrid
from dlmkit.training._evaluation import ScheduledEvaluation
from tests.plain import test_llada_method as llada
from tests.plain import test_transformer_mdlm as mdlm
from tests.plain.baseline import cases, record
from tests.support.task_registry import restored_task_registry

pytestmark = pytest.mark.filterwarnings("error")

IDENTITY = ("class", "config_sha256", "weights_sha256")
"""The fields of ``conditions["model"]`` that differ by construction between
the composed model and the bound plain model; checked on their own."""


def without_identity(record_: dict[str, Any]) -> dict[str, Any]:
    """An evaluation record (``to_dict``) without the identity fields that
    differ by construction."""
    out = copy.deepcopy(record_)
    model = out["conditions"]["model"]
    for name in IDENTITY:
        assert name in model, name
        del model[name]
    return out


def without_identities(values: Any) -> Any:
    """Every evaluation record inside a recorded value (a record is a mapping
    with ``conditions``), without the identity fields."""
    if isinstance(values, dict):
        if "conditions" in values and "per_example" in values:
            return without_identity(values)
        return {key: without_identities(value) for key, value in values.items()}
    if isinstance(values, list):
        return [without_identities(value) for value in values]
    return values


def models_in(values: Any) -> list[dict[str, Any]]:
    """The ``conditions["model"]`` of every record inside a recorded value."""
    if isinstance(values, dict):
        if "conditions" in values and "per_example" in values:
            return [values["conditions"]["model"]]
        return [m for value in values.values() for m in models_in(value)]
    if isinstance(values, list):
        return [m for value in values for m in models_in(value)]
    return []


# --- the identity, from direct computations ----------------------------------------


def state_dict_sha256(model: nn.Module) -> str:
    """The documented hash of a state dict, written here: for each entry in
    sorted order of the names, the name, a zero byte, the dtype and the
    shape as text, a zero byte, and the tensor's raw bytes."""
    digest = hashlib.sha256()
    state = model.state_dict()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode() + b"\0")
        digest.update(f"{tensor.dtype}{tuple(tensor.shape)}".encode() + b"\0")
        digest.update(bytes(tensor.reshape(-1).view(torch.uint8).tolist()))
    return digest.hexdigest()


def tensor_hashes(state: dict[str, Tensor]) -> dict[str, str]:
    return {
        name: hashlib.sha256(
            bytes(
                value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).tolist()
            )
        ).hexdigest()
        for name, value in state.items()
    }


def assert_identity_of_the_model_inside(
    identity: dict[str, Any],
    inner: nn.Module,
    composed: DiffusionLanguageModel,
    composed_name: Callable[[str], str] = lambda name: name,
) -> None:
    """The three identity fields name the model inside, computed here
    directly (the weights' hash when the record has one), and its tensors
    are the composed network's, one by one under the mapped names."""
    cls = type(inner)
    assert identity["class"] == f"{cls.__module__}.{cls.__qualname__}"
    assert isinstance(inner, PreTrainedModel)
    text = inner.config.to_json_string(use_diff=False)
    assert identity["config_sha256"] == hashlib.sha256(text.encode()).hexdigest()
    if identity.get("weights_sha256") is not None:
        assert identity["weights_sha256"] == state_dict_sha256(inner)
    network = composed.network.state_dict()
    mine = tensor_hashes(inner.state_dict())
    theirs = tensor_hashes(network)
    assert {composed_name(name): value for name, value in mine.items()} == theirs


# --- the procedures of the recorded cases -------------------------------------------


def evaluations(model: Any) -> dict[str, EvaluationResult]:
    """``evaluate`` on every task of the baseline's evaluation case, as the
    case runs it; the user tasks registered inside a restored registry."""
    results = {}
    with restored_task_registry():
        cases.register_user_tasks()
        for index, (label, task) in enumerate(cases.evaluation_tasks().items()):
            generation = isinstance(task, GenerationTask)
            results[label] = evaluate(
                model,
                task,
                generator=record.seeded(80 + index),
                sampler=cases.ancestral_sampler() if generation else None,
                batch_size=2,
                keep_tokens=generation,
                weights_sha256=True,
            )
    return results


def sweep(model: Any) -> SamplerSweep:
    """``sweep_samplers`` over two step counts, as the baseline's case runs
    it."""
    return sweep_samplers(
        model,
        cases.evaluation_tasks()["uncond"],
        {
            "steps=3": MaskedAncestralSampler(LinearTimeGrid(num_steps=3)),
            "steps=6": cases.ancestral_sampler(),
        },
        seed=90,
        batch_size=2,
        keep_tokens=True,
    )


def prompted(model: Any) -> EvaluationResult:
    """LLaDA's prompted task, as the baseline's case runs it."""
    return evaluate(
        model,
        cases.llada_prompted_task(),
        generator=record.seeded(95),
        sampler=cases.llada_prompted_sampler(),
        batch_size=2,
        keep_tokens=True,
        weights_sha256=True,
    )


def mdlm_pair() -> tuple[DiffusionLanguageModel, BoundMethod]:
    return mdlm.pair(seed=5)


def llada_pair() -> tuple[DiffusionLanguageModel, BoundMethod]:
    return llada.pair(seed=8)


# --- the composed model in the same process -----------------------------------------


def test_every_task_gives_the_composed_models_record() -> None:
    composed, bound = mdlm_pair()
    expected = evaluations(composed)
    actual = evaluations(bound)
    assert list(actual) == list(expected)
    kinds = set()
    for label, result in actual.items():
        theirs = expected[label]
        kinds.add(type(cases.evaluation_tasks()[label]).__name__)
        assert result.per_example == theirs.per_example and result.per_example, label
        assert result.metrics == theirs.metrics and result.metrics, label
        assert without_identity(result.to_dict()) == without_identity(
            theirs.to_dict()
        ), label
        assert_identity_of_the_model_inside(
            result.conditions["model"], bound.network, composed
        )
    assert kinds == {
        "MaskedLikelihoodBound",
        "HeldOutBatchOneLoss",
        "UnconditionalGeneration",
        "PromptedCopy",
        "TokenLoss",
    }


def test_a_sweep_gives_the_composed_models_records() -> None:
    composed, bound = mdlm_pair()
    expected = sweep(composed).to_dict()
    actual = sweep(bound).to_dict()
    assert len(actual["results"]) == 2
    assert without_identities(actual) == without_identities(expected)
    for identity in models_in(actual):
        assert_identity_of_the_model_inside(identity, bound.network, composed)


def test_the_prompted_llada_task_gives_the_composed_models_record() -> None:
    composed, bound = llada_pair()
    expected = prompted(composed).to_dict()
    actual = prompted(bound).to_dict()
    assert actual["tokens"] and actual["per_example"]
    assert without_identity(actual) == without_identity(expected)
    assert_identity_of_the_model_inside(
        actual["conditions"]["model"], bound.network, composed, llada.port_name
    )


def test_the_identity_names_the_model_inside_its_wrappers() -> None:
    composed, bound = mdlm_pair()
    inner = cast(TransformerModel, bound.network)
    wrapped = mdlm_method(mask_token_id=cases.MASK).bind(nn.DataParallel(inner))
    for model in (bound, wrapped):
        identity = model_identity(model, hash_weights=True)
        assert_identity_of_the_model_inside(identity, inner, composed)
        # The other fields are the composed model's: the method's components
        # and the tensors of everything that ran.
        expected = model_identity(composed, hash_weights=True)
        for name in IDENTITY:
            del identity[name], expected[name]
        assert identity == expected


def test_the_identity_of_other_models_is_unchanged() -> None:
    composed, bound = mdlm_pair()
    identity = model_identity(composed, hash_weights=True)
    cls = type(composed)
    assert identity["class"] == f"{cls.__module__}.{cls.__qualname__}"
    assert identity["weights_sha256"] == state_dict_sha256(composed)
    network = bound.network
    identity = model_identity(network, hash_weights=True)
    assert identity["weights_sha256"] == state_dict_sha256(network)
    assert identity["components"] == {
        "process": None,
        "parameterization": None,
        "objective": None,
    }


# --- the extension surface: user tasks and the result types -------------------------


def test_registered_user_tasks_evaluate_the_bound_model_as_the_composed_one() -> None:
    composed, bound = mdlm_pair()
    with restored_task_registry():
        cases.register_user_tasks()
        assert set(cases.USER_TASKS) <= set(registered_tasks())
        sequences = cases.evaluation_sequences()
        arguments = {
            "plain_baseline_prompted_copy": {
                "prompts": [[3, 4], [5, 6, 7]],
                "seq_len": 10,
            },
            "plain_baseline_token_loss": {"sequences": sequences[:2]},
        }
        for name, cls in cases.USER_TASKS.items():
            assert task_class(name) is cls
            results = []
            for model in (composed, bound):
                task = make_task(name, **arguments[name])
                assert type(task) is cls and task.name == name
                generation = isinstance(task, GenerationTask)
                assert generation or isinstance(task, ModelScoringTask)
                results.append(
                    evaluate(
                        model,
                        task,
                        generator=torch.Generator().manual_seed(7),
                        sampler=cases.ancestral_sampler() if generation else None,
                        batch_size=2,
                        keep_tokens=generation,
                    )
                )
            theirs, mine = results
            assert type(mine) is type(theirs) is EvaluationResult
            assert mine.task == name
            assert mine.metrics == theirs.metrics and mine.metrics
            assert mine.per_example == theirs.per_example
            assert without_identity(mine.to_dict()) == without_identity(
                theirs.to_dict()
            )


def test_the_result_types_read_back_from_json() -> None:
    _, bound = mdlm_pair()
    results = evaluations(bound)
    for result in results.values():
        text = result.to_json()
        loaded = json.loads(text)
        assert loaded == result.to_dict()
        again = EvaluationResult(**loaded)
        assert again.to_dict() == result.to_dict()
        assert again.to_json() == text
    swept = sweep(bound)
    text = swept.to_json()
    loaded = json.loads(text)
    assert loaded == swept.to_dict()
    again = SamplerSweep(
        task=loaded["task"],
        seed=loaded["seed"],
        results={k: EvaluationResult(**v) for k, v in loaded["results"].items()},
    )
    assert again.to_json() == text


# --- the scheduled evaluation of the training callbacks -----------------------------


def scheduled(**options: Any) -> ScheduledEvaluation:
    tasks = cases.training_tasks()
    return ScheduledEvaluation(
        tasks,
        name="plain",
        every_n_steps=1,
        seed=3,
        sampler=cases.ancestral_sampler(),
        batch_size=2,
        weights_sha256=True,
        **options,
    )


def test_a_scheduled_evaluation_with_a_method_evaluates_the_bound_model() -> None:
    composed, bound = mdlm_pair()
    model, method = bound.model, bound.method
    composed.train()
    model.train()
    method.train()
    theirs = scheduled()
    expected = theirs.run(composed, 4, optimizers=[], training={"framework": "x"})
    mine = scheduled()
    metrics = mine.run(
        model, 4, optimizers=[], training={"framework": "x"}, method=method
    )
    assert metrics == expected and metrics
    assert set(mine.latest) == set(theirs.latest) == set(cases.training_tasks())
    for label, result in mine.latest.items():
        record_ = result.to_dict()
        other = theirs.latest[label].to_dict()
        for value in (record_, other):
            value["conditions"]["training"].pop("seconds")
        assert without_identity(record_) == without_identity(other), label
        assert_identity_of_the_model_inside(
            record_["conditions"]["model"], model, composed
        )
    # The modes of the model and of the method are restored.
    assert all(m.training for m in model.modules())
    assert all(m.training for m in method.modules())


def test_a_scheduled_evaluation_writes_the_bound_records(tmp_path: Any) -> None:
    _, bound = mdlm_pair()
    evaluation = scheduled(output_dir=tmp_path)
    evaluation.start(0)
    evaluation.run(bound.model, 2, optimizers=[], training={}, method=bound.method)
    for label, result in evaluation.latest.items():
        path = tmp_path / "plain" / label / f"step-{2:09d}.json"
        assert json.loads(path.read_text()) == result.to_dict()
        assert result.conditions["model"]["class"].endswith(".TransformerModel")


def test_a_scheduled_evaluation_refuses_what_is_not_a_method() -> None:
    _, bound = mdlm_pair()
    evaluation = scheduled()
    with pytest.raises(TypeError, match="method must be a DiffusionMethod"):
        evaluation.run(
            bound.model,
            1,
            optimizers=[],
            training={},
            method=cast(Any, bound),
        )
    assert evaluation.latest == {} and evaluation.latest_step is None


# --- the baseline recorded at the pinned commit -------------------------------------


def _compare_records_with_baseline(case: str, values: dict[str, Any]) -> None:
    """``values`` (the case's values computed here) against the recorded
    ones, as JSON values, without the identity fields; skipped where the
    environment differs from the recorded one."""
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
    assert entry["tensors"] == []
    # The recorded identities are the composed model's: the fields kept are
    # compared with them, the three others with the model inside.
    assert len(models_in(entry["values"])) == len(models_in(values)) > 0
    computed = record.finish(record.Outputs(values=values)).values
    assert without_identities(computed) == without_identities(entry["values"])


def test_the_bound_evaluation_matches_the_baseline() -> None:
    # The procedure of record.evaluation, with the bound object.
    with record.one_thread():
        composed, bound = mdlm_pair()
        values = {
            "evaluate": record.evaluation_values(evaluations(bound)),
        }
        swept = sweep(bound)
        values["sweep"] = {
            "task": swept.task,
            "seed": swept.seed,
            "results": record.evaluation_values(swept.results),
        }
    for identity in models_in(values):
        assert_identity_of_the_model_inside(identity, bound.network, composed)
    _compare_records_with_baseline("evaluation", values)


def test_the_bound_llada_evaluation_matches_the_baseline() -> None:
    # The procedure of record.llada_evaluation, with the bound object.
    with record.one_thread():
        composed, bound = llada_pair()
        values = {"evaluate": record.evaluation_values({"prompted": prompted(bound)})}
    for identity in models_in(values):
        assert_identity_of_the_model_inside(
            identity, bound.network, composed, llada.port_name
        )
    _compare_records_with_baseline("llada_evaluation", values)
