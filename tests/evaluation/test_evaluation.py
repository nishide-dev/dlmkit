"""Evaluation of a model bound to a diffusion method: the runner, the sweep
and the scheduled evaluation of the training callbacks.

Two references:

- the evaluation records of an earlier commit (:data:`RECORDS`, two files in
  ``tests/baseline`` that nothing makes again): every field of every record
  but the three that name another model there (``class``, ``config_sha256``,
  ``weights_sha256`` of ``conditions["model"]``), and every per-example
  value; compared only where the environment is the recorded one (else
  skipped as not run);
- for the model's identity, the bound object itself: the hash of its state
  dict (written here from the documented format), the numbers of elements by
  dtype and the class names are computed here; the configurations of the model
  and of the components are written by the same functions as the record's, so
  they show what the record carries and not that it is written correctly.

Of the other families no evaluation record is compared with a reference. Their
tests establish that the tasks run, that the results are not empty, that the
identity fields describe the bound object and, except for the scoring tasks of
Dream and Nemotron-Labs-Diffusion, that another weight seed gives another
output, which is not a correctness reference. ``test_weighted_baseline.py`` in
``tests/baseline`` compares with records what each family has a case for:
predictions and samples, and for some a loss or a likelihood bound.
DiffusionGemma, FLUNG and Nemotron-Labs-Sigma have no loss and run the
prompted task only.
"""

import copy
import hashlib
import json
import math
from collections.abc import Iterable
from typing import Any, cast

import pytest
import torch
from torch import Tensor, nn
from transformers import PreTrainedConfig

from dlmkit.evaluation import (
    CountdownPrompted,
    EvaluationResult,
    GenerationTask,
    HeldOutBatchOneLoss,
    MaskedLikelihoodBound,
    ModelScoringTask,
    SamplerSweep,
    TaskScores,
    UnconditionalGeneration,
    evaluate_bound,
    make_task,
    registered_tasks,
    sweep_samplers,
    task_class,
)
from dlmkit.evaluation._runner import model_identity
from dlmkit.exceptions import EvaluationContractError
from dlmkit.methods.method import BoundMethod, DiffusionMethod
from dlmkit.methods.presets import mdlm_method
from dlmkit.models import TransformerModel
from dlmkit.registry import to_config
from dlmkit.samplers import (
    DiffusionGemmaSampler,
    DreamSampler,
    FLUNGBlockSampler,
    MaskedAncestralSampler,
    NemotronDiffusionSampler,
    NemotronSigmaSampler,
)
from dlmkit.schedules import LinearTimeGrid
from dlmkit.training._evaluation import ScheduledEvaluation
from dlmkit.training._seeds import derive_seed
from tests.baseline import inputs, procedures
from tests.support.bits import same_values
from tests.support.bound_families import FAMILIES
from tests.support.bound_families import bound as bound_family
from tests.support.bound_methods import TableSchedule
from tests.support.task_registry import restored_task_registry

pytestmark = pytest.mark.filterwarnings("error")

IDENTITY = ("class", "config_sha256", "weights_sha256")
"""The fields of ``conditions["model"]`` that differ by construction between
the recorded model and the one evaluated here; checked on their own."""

BOUND_ONLY = "method"
"""The field of ``conditions["model"]`` that only a bound object's record has
(the method's ``time_input`` and the hash of its own state): the recorded
ones, which are not of bound objects, have no counterpart. It is checked on
its own (:func:`assert_bound_identity`) and then removed from the bound
records before they are compared."""


def without_identity(record_: dict[str, Any], *, bound: bool) -> dict[str, Any]:
    """An evaluation record (``to_dict``) without the identity fields that
    differ by construction; a bound record (``bound``) must have the field
    of its method and loses it, any other record must not have it."""
    out = copy.deepcopy(record_)
    model = out["conditions"]["model"]
    for name in IDENTITY:
        assert name in model, name
        del model[name]
    if bound:
        del model[BOUND_ONLY]
    else:
        assert BOUND_ONLY not in model
    return out


def is_record(value: Any) -> bool:
    return isinstance(value, dict) and "conditions" in value and "per_example" in value


def without_identities(values: Any, *, bound: bool) -> Any:
    """Every evaluation record inside a recorded value, as
    :func:`without_identity` gives it."""
    if is_record(values):
        return without_identity(values, bound=bound)
    if isinstance(values, dict):
        return {k: without_identities(v, bound=bound) for k, v in values.items()}
    if isinstance(values, list):
        return [without_identities(value, bound=bound) for value in values]
    return values


def models_in(values: Any) -> list[dict[str, Any]]:
    """The ``conditions["model"]`` of every record inside a recorded value."""
    if is_record(values):
        return [values["conditions"]["model"]]
    if isinstance(values, dict):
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


def elements_by_dtype(tensors: Iterable[Tensor]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for tensor in tensors:
        name = str(tensor.dtype).removeprefix("torch.")
        counts[name] = counts.get(name, 0) + tensor.numel()
    return counts


def method_identity(method: DiffusionMethod, *, hashed: bool) -> dict[str, Any]:
    """The method's part of a bound identity, computed here: its
    ``time_input``, and the hash of its own state dict when the weights are
    hashed and it has state (else ``None``)."""
    has_state = bool(method.state_dict())
    return {
        "time_input": method.time_input,
        "state_sha256": state_dict_sha256(method) if hashed and has_state else None,
    }


def assert_bound_identity(
    identity: dict[str, Any],
    bound: BoundMethod,
    *,
    hashed: bool,
) -> None:
    """The identity fields describe the bound object: the class, the
    configuration and the weights (``None`` unless ``hashed``) are those of
    the model inside, the method's field holds its ``time_input`` and state
    hash, the components have the method's classes, and the parameters and
    buffers are counted. The hashes of tensors and the counts are computed
    here. The hash of the configuration is of the text that the configuration
    itself writes, as in the record: a wrong text would not be seen."""
    inner = bound.network
    cls = type(inner)
    assert identity["class"] == f"{cls.__module__}.{cls.__qualname__}"
    config = inner.config
    assert isinstance(config, PreTrainedConfig)
    text = config.to_json_string(use_diff=False)
    assert identity["config_sha256"] == hashlib.sha256(text.encode()).hexdigest()
    if hashed:
        assert identity["weights_sha256"] == state_dict_sha256(inner)
    else:
        assert identity["weights_sha256"] is None
    assert identity[BOUND_ONLY] == method_identity(bound.method, hashed=hashed)
    for name in ("process", "parameterization", "objective"):
        part = getattr(bound.method, name)
        described = identity["components"][name]
        cls = type(part)
        assert described["class"] == f"{cls.__module__}.{cls.__qualname__}"
    parameters = elements_by_dtype(bound.parameters())
    assert identity["parameter_dtypes"] == parameters
    assert identity["num_parameters"] == sum(parameters.values())
    assert identity["buffer_dtypes"] == elements_by_dtype(bound.buffers())


def assert_recorded_model(identity: dict[str, Any], bound: BoundMethod) -> None:
    """:func:`assert_bound_identity` with the weights hashed, and that the
    record carries each component's serialisation (every one is registered).
    The record writes it with ``to_config`` too, so this does not show that
    the serialisation is right: ``tests/test_registry.py`` tests
    ``to_config``."""
    assert_bound_identity(identity, bound, hashed=True)
    for name in ("process", "parameterization", "objective"):
        config = json.loads(json.dumps(to_config(getattr(bound.method, name))))
        assert same_values(identity["components"][name]["config"], config), name


# --- the procedures of the recorded cases -------------------------------------------


def evaluations(model: Any) -> dict[str, EvaluationResult]:
    """``evaluate`` on every task of the baseline's evaluation case, as the
    case runs it; the user tasks registered inside a restored registry."""
    results = {}
    with restored_task_registry():
        inputs.register_user_tasks()
        for index, (label, task) in enumerate(inputs.evaluation_tasks().items()):
            generation = isinstance(task, GenerationTask)
            results[label] = evaluate_bound(
                model,
                task,
                generator=procedures.seeded(80 + index),
                sampler=inputs.ancestral_sampler() if generation else None,
                batch_size=2,
                keep_tokens=generation,
                weights_sha256=True,
            )
    return results


def sweep(model: Any) -> SamplerSweep:
    """``sweep_samplers`` over two step counts, as the baseline's case runs
    it."""
    return sweep_samplers(
        model.model,
        inputs.evaluation_tasks()["uncond"],
        {
            "steps=3": MaskedAncestralSampler(LinearTimeGrid(num_steps=3)),
            "steps=6": inputs.ancestral_sampler(),
        },
        method=model.method,
        seed=90,
        batch_size=2,
        keep_tokens=True,
    )


def prompted(model: Any) -> EvaluationResult:
    """LLaDA's prompted task, as the baseline's case runs it."""
    return evaluate_bound(
        model,
        inputs.llada_prompted_task(),
        generator=procedures.seeded(95),
        sampler=inputs.llada_prompted_sampler(),
        batch_size=2,
        keep_tokens=True,
        weights_sha256=True,
    )


def mdlm(seed: int = 5) -> BoundMethod:
    return bound_family("transformer", seed)


# --- the masked models on every task ------------------------------------------------


@pytest.mark.parametrize("family", ["transformer", "mdlm"])
def test_every_task_records_the_bound_model(family: str) -> None:
    """The likelihood bound, the held-out loss, generation without and with
    prompts, and a user's loss task. The Transformer's values are the
    baseline's (below)."""
    bound = bound_family(family, 5)
    actual = evaluations(bound)
    tasks = inputs.evaluation_tasks()
    assert list(actual) == list(tasks)
    assert {type(task).__name__ for task in tasks.values()} == {
        "MaskedLikelihoodBound",
        "HeldOutBatchOneLoss",
        "UnconditionalGeneration",
        "PromptedCopy",
        "TokenLoss",
    }
    others = evaluations(bound_family(family, 6))
    for label, result in actual.items():
        assert result.per_example and result.metrics, label
        assert_recorded_model(result.conditions["model"], bound)
        # The record is the weights': another model's differs.
        field = "per_example" if result.tokens is None else "tokens"
        assert getattr(others[label], field) != getattr(result, field), label


def return_dict_pair() -> tuple[BoundMethod, BoundMethod]:
    """Two bound MDLMs, the first with ``return_dict=False`` in its
    configuration and the second with ``True``. They are built apart from
    different seeds, and the second is given a copy of the first's weights."""
    tuples, objects = mdlm(5), mdlm(6)
    assert not same_values(tuples.state_dict(), objects.state_dict())
    objects.load_state_dict(tuples.state_dict(), strict=True)
    assert same_values(tuples.state_dict(), objects.state_dict())
    assert not {id(p) for p in tuples.parameters()} & {
        id(p) for p in objects.parameters()
    }
    tuples.config.return_dict = False
    objects.config.return_dict = True
    assert (tuples.config.return_dict, objects.config.return_dict) == (False, True)
    return tuples, objects


def test_the_held_out_loss_does_not_depend_on_return_dict() -> None:
    """``score_with_model`` directly, on a whole sequence and on one with
    context: the bound model always returns the objective's output object and
    takes no ``return_dict``."""
    rows = []
    for model in return_dict_pair():
        before = model.config.return_dict
        task = HeldOutBatchOneLoss(
            [[1, 2, 3, 4], [5, 6, 7, 8, 9]],
            target_masks=[[True] * 4, [False, False, True, True, True]],
            num_replicates=2,
        )
        scores = task.score_with_model(
            model, task.examples(), generator=procedures.seeded(7)
        )
        rows.append(scores.per_example)
        assert model.config.return_dict is before
    assert [row["context_tokens"] for row in rows[1]] == [0.0, 2.0]
    assert all(math.isfinite(row["batch_one_loss"]) for row in rows[1])
    assert same_values(rows[0], rows[1])


def assert_same_but_for_the_config_hash(
    actual: EvaluationResult, expected: EvaluationResult
) -> None:
    """The per-example values, the metrics and the records are the same,
    except the hash of the configuration, which holds ``return_dict``."""
    assert actual.metrics
    assert actual.per_example
    assert same_values(actual.metrics, expected.metrics)
    assert same_values(actual.per_example, expected.per_example)
    records = [copy.deepcopy(result.to_dict()) for result in (actual, expected)]
    hashes = [r["conditions"]["model"].pop("config_sha256") for r in records]
    assert hashes[0] != hashes[1]
    assert same_values(records[0], records[1])


def test_the_held_out_record_does_not_depend_on_return_dict() -> None:
    tuples, objects = (
        evaluate_bound(
            model,
            inputs.evaluation_tasks()["heldout"],
            generator=procedures.seeded(81),
            batch_size=2,
            weights_sha256=True,
        )
        for model in return_dict_pair()
    )
    assert_same_but_for_the_config_hash(tuples, objects)


def test_no_bound_record_depends_on_return_dict() -> None:
    """Every task of the baseline's evaluation case, a user's loss task that
    reads ``.loss`` included."""
    tuples, objects = (evaluations(model) for model in return_dict_pair())
    assert list(tuples) == list(objects) == list(inputs.evaluation_tasks())
    for label, result in tuples.items():
        assert_same_but_for_the_config_hash(result, objects[label])


def test_a_sweep_records_the_bound_model() -> None:
    bound = mdlm()
    actual = sweep(bound).to_dict()
    assert len(actual["results"]) == len(models_in(actual)) == 2
    for identity in models_in(actual):
        assert_bound_identity(identity, bound, hashed=False)


def test_the_prompted_llada_task_records_the_bound_model() -> None:
    bound = bound_family("llada", 8)
    actual = prompted(bound).to_dict()
    assert actual["tokens"] and actual["per_example"]
    assert_recorded_model(actual["conditions"]["model"], bound)


# --- the prompted task and the scoring tasks of the other published models ------------


def family_prompted_task() -> CountdownPrompted:
    """The prompted task of the baseline's LLaDA case with 12 free positions:
    a whole number of Nemotron's blocks and of DiffusionGemma's canvases. Its
    two prompts have different lengths."""
    return CountdownPrompted(
        [([3, 5, 7], 8), ([2, 4, 6], 12)],
        tokenizer=inputs.CharacterTokenizer(),
        gen_length=12,
        system_prompt="Solve.",
    )


ENDS = [inputs.EOS, *range(3, 12)]
"""End-of-sequence ids: enough of the vocabulary for the rows of a random
model to end inside the free positions."""

PROMPTED: dict[str, tuple[str, Any, int | None]] = {
    "dream": ("dream", DreamSampler(4), None),
    "dream/padded": ("dream", DreamSampler(4), inputs.PAD),
    "nemotron": ("nemotron", NemotronDiffusionSampler(4), None),
    "nemotron/ends": (
        "nemotron",
        NemotronDiffusionSampler(
            4,
            threshold=0.2,
            temperature=0.8,
            eos_token_id=ENDS,
            pad_token_id=inputs.PAD,
            use_cache=True,
        ),
        None,
    ),
    **{
        f"diffusion_gemma/{name}": (
            "diffusion_gemma",
            DiffusionGemmaSampler(
                4,
                canvas_length=inputs.CANVAS,
                eos_token_id=None,
                use_cache=name == "cached",
            ),
            None,
        )
        for name in ("cached", "uncached")
    },
    "flung": (
        "flung",
        FLUNGBlockSampler(
            4,
            stable_stop=0,
            max_new_tokens=12,
            eos_token_id=inputs.ABSENT,
            pad_token_id=inputs.PAD,
            temperature=1.0,
            top_p=1.0,
        ),
        None,
    ),
    "sigma": (
        "sigma",
        NemotronSigmaSampler(
            4, block_length=inputs.BLOCK, guidance_scale=1.5, max_new_tokens=12
        ),
        None,
    ),
}
"""The family, the sampler and the runner's ``pad_token_id`` of each prompted
run. With a ``pad_token_id``, the runner puts both prompts in one left-padded
batch, which only Dream's sampler takes. The last two samplers'
``max_new_tokens`` is the task's ``gen_length``."""

PROMPTED_SEEDS = {"diffusion_gemma": 7}
"""The seed of a family's weights in the prompted runs, where it is not 8."""


def prompted_with(
    model: Any, sampler: Any, pad_token_id: int | None = None
) -> dict[str, Any]:
    return evaluate_bound(
        model,
        family_prompted_task(),
        generator=procedures.seeded(95),
        sampler=copy.deepcopy(sampler),
        batch_size=2,
        keep_tokens=True,
        weights_sha256=True,
        pad_token_id=pad_token_id,
    ).to_dict()


@pytest.mark.parametrize("name", list(PROMPTED))
def test_the_prompted_task_records_each_familys_bound_model(name: str) -> None:
    family, sampler, pad_token_id = PROMPTED[name]
    bound = bound_family(family, PROMPTED_SEEDS.get(family, 8))
    actual = prompted_with(bound, sampler, pad_token_id)
    assert actual["tokens"] and actual["per_example"]
    assert_recorded_model(actual["conditions"]["model"], bound)
    # The record is the weights': another model's tokens differ.
    other = bound_family(family, 9)
    assert prompted_with(other, sampler, pad_token_id)["tokens"] != actual["tokens"]
    if name == "nemotron/ends":
        widths = [len(row) for row in actual["tokens"]]
        assert any(
            end < width for end, width in zip(actual["lengths"], widths, strict=True)
        )


@pytest.mark.parametrize("family", ["dream", "nemotron"])
def test_the_scoring_tasks_record_each_familys_bound_model(family: str) -> None:
    bound = bound_family(family, 5)
    kinds = set()
    for index, (label, task) in enumerate(inputs.evaluation_tasks().items()):
        if not isinstance(task, ModelScoringTask):
            continue
        kinds.add(type(task).__name__)
        actual = evaluate_bound(
            bound,
            task,
            generator=procedures.seeded(80 + index),
            batch_size=2,
            weights_sha256=True,
        ).to_dict()
        assert actual["per_example"] and actual["metrics"], label
        assert_recorded_model(actual["conditions"]["model"], bound)
    assert kinds == {"MaskedLikelihoodBound", "HeldOutBatchOneLoss", "TokenLoss"}


# --- BD3-LM ---------------------------------------------------------------------------


def block_tasks() -> dict[str, Any]:
    """BD3-LM's: the block-diffusion bound on sequences that the task pads to
    whole blocks, and generation without and with prompts (one of them ends
    inside a block)."""
    return {
        "bound": MaskedLikelihoodBound(
            inputs.evaluation_sequences(),
            num_time_samples=2,
            num_replicates=2,
            block_size=inputs.BLOCK,
        ),
        "uncond": UnconditionalGeneration(num_samples=3, seq_len=12),
        "prompted": inputs.PromptedCopy([[3, 4], [5, 6, 7, 8, 9], [8, 9]], seq_len=12),
    }


def block_evaluations(model: Any, sampler: str) -> dict[str, dict[str, Any]]:
    return {
        label: evaluate_bound(
            model,
            task,
            generator=procedures.seeded(80 + index),
            sampler=inputs.block_samplers()[sampler]
            if isinstance(task, GenerationTask)
            else None,
            batch_size=2,
            keep_tokens=isinstance(task, GenerationTask),
            weights_sha256=True,
        ).to_dict()
        for index, (label, task) in enumerate(block_tasks().items())
    }


@pytest.mark.parametrize("sampler", list(inputs.block_samplers()))
def test_the_block_tasks_record_the_bound_bd3lm(sampler: str) -> None:
    bound = bound_family("bd3lm", 5)
    actual = block_evaluations(bound, sampler)
    assert list(actual) == list(block_tasks())
    arguments = actual["bound"]["conditions"]["task"]["arguments"]
    assert arguments["block_size"] == inputs.BLOCK
    others = block_evaluations(bound_family("bd3lm", 6), sampler)
    for label, result in actual.items():
        assert result["per_example"] and result["metrics"], label
        assert_recorded_model(result["conditions"]["model"], bound)
        field = "per_example" if label == "bound" else "tokens"
        assert others[label][field] != result[field], label


# --- SEDD, UDLM, Duo, D3PM and diffusion over embeddings ------------------------------


SCORED = [
    "sedd",
    "sedd_uniform",
    "sedd_noeos",
    "udlm",
    "duo",
    "gaussian",
    "gaussian_velocity",
    "embedding_flow",
    "elf",
    "d3pm",
    "d3pm_uniform",
]
WITHOUT_A_BOUND = ("gaussian", "gaussian_velocity", "embedding_flow", "elf")


def scored_evaluations(family: str, model: BoundMethod) -> dict[str, Any]:
    """The family's tasks (its likelihood bounds, the held-out loss and
    generation), a user's loss task, and generation with prompts where the
    sampler takes them."""
    given = FAMILIES[family]
    held = given.tasks()
    # A task's place gives its generator's seed.
    order = ("discrete_bound", "bound", "heldout", "uncond")
    assert set(held) <= set(order)
    tasks = {label: held[label] for label in order if label in held}
    tasks["user_loss"] = inputs.TokenLoss(inputs.evaluation_sequences()[:3])
    if given.takes_a_prompt:
        tasks["prompted"] = inputs.evaluation_tasks()["prompted"]
    return {
        label: evaluate_bound(
            model,
            task,
            generator=procedures.seeded(80 + index),
            sampler=given.sampler() if isinstance(task, GenerationTask) else None,
            batch_size=2,
            keep_tokens=isinstance(task, GenerationTask),
            weights_sha256=True,
        ).to_dict()
        for index, (label, task) in enumerate(tasks.items())
    }


@pytest.mark.parametrize("family", SCORED)
def test_the_tasks_record_the_bound_model_of_each_family(family: str) -> None:
    bound = bound_family(family, 5)
    actual = scored_evaluations(family, bound)
    others = scored_evaluations(family, bound_family(family, 6))
    assert {"heldout", "uncond"} <= set(actual)
    assert ("bound" in actual or "discrete_bound" in actual) == (
        family not in WITHOUT_A_BOUND
    )
    for label, result in actual.items():
        assert_recorded_model(result["conditions"]["model"], bound)
        assert result["per_example"] and result["metrics"], label
        # The record is the weights': another model's differs.
        field = "tokens" if result.get("tokens") else "per_example"
        assert others[label][field] != result[field], label


# --- the identity of a model ---------------------------------------------------------


def test_the_identity_names_the_model_inside_its_wrappers() -> None:
    bound = mdlm()
    inner = cast(TransformerModel, bound.network)
    wrapped = mdlm_method(mask_token_id=inputs.MASK).bind(nn.DataParallel(inner))
    for model in (bound, wrapped):
        assert model.network is inner
        identity = model_identity(model, hash_weights=True)
        assert_recorded_model(identity, model)
    assert model_identity(bound) == model_identity(wrapped)


def test_the_identity_of_a_model_without_a_method_is_its_own() -> None:
    network = mdlm().network
    identity = model_identity(network, hash_weights=True)
    cls = type(network)
    assert identity["class"] == f"{cls.__module__}.{cls.__qualname__}"
    assert identity["weights_sha256"] == state_dict_sha256(network)
    assert BOUND_ONLY not in identity
    assert identity["components"] == {
        "process": None,
        "parameterization": None,
        "objective": None,
    }


def table_method(value: float = 1.0) -> DiffusionMethod:
    """MDLM with a schedule that holds a buffer (``table``), filled with
    ``value`` past its first entry: the component descriptions and the
    tensor shapes do not depend on ``value``."""
    schedule = TableSchedule()
    schedule.get_buffer("table")[1:] = value
    return mdlm_method(mask_token_id=inputs.MASK, schedule=schedule)


def test_the_unhashed_identity_has_no_hashes() -> None:
    bound = mdlm()
    identity = model_identity(bound)
    assert_bound_identity(identity, bound, hashed=False)
    assert identity["weights_sha256"] is None
    assert identity[BOUND_ONLY] == {"time_input": "t", "state_sha256": None}
    # A method without state has no state hash, also when hashing.
    assert not bound.method.state_dict()
    hashed = model_identity(bound, hash_weights=True)
    assert hashed[BOUND_ONLY] == {"time_input": "t", "state_sha256": None}


def test_methods_that_differ_only_in_the_time_input_have_different_identities() -> None:
    bound = mdlm()
    method = bound.method
    other = DiffusionMethod(
        method.process,
        method.parameterization,
        method.objective,
        time_input="total_noise",
    ).bind(bound.model)
    first = model_identity(bound, hash_weights=True)
    second = model_identity(other, hash_weights=True)
    assert first != second
    assert first[BOUND_ONLY]["time_input"] == "t"
    assert second[BOUND_ONLY]["time_input"] == "total_noise"
    del first[BOUND_ONLY], second[BOUND_ONLY]
    assert first == second


def test_a_method_buffer_changes_the_method_hash_and_not_the_weights_hash() -> None:
    bound = mdlm()
    one = table_method(1.0).bind(bound.model)
    two = table_method(2.0).bind(bound.model)
    first = model_identity(one, hash_weights=True)
    second = model_identity(two, hash_weights=True)
    assert_bound_identity(first, one, hashed=True)
    assert_bound_identity(second, two, hashed=True)
    assert first[BOUND_ONLY]["state_sha256"] is not None
    assert first[BOUND_ONLY]["state_sha256"] != second[BOUND_ONLY]["state_sha256"]
    assert first["weights_sha256"] == second["weights_sha256"]
    del first[BOUND_ONLY], second[BOUND_ONLY]
    assert first == second
    # Without hashing, neither hash is recorded.
    unhashed = model_identity(one)
    assert_bound_identity(unhashed, one, hashed=False)


def test_the_method_identity_reads_back_from_json() -> None:
    bound = mdlm()
    stateful = table_method(2.0).bind(bound.model)
    result = evaluate_bound(
        stateful,
        inputs.evaluation_tasks()["heldout"],
        generator=torch.Generator().manual_seed(1),
        batch_size=2,
        weights_sha256=True,
    )
    assert_bound_identity(result.conditions["model"], stateful, hashed=True)
    text = result.to_json()
    loaded = json.loads(text)
    assert loaded["conditions"]["model"][BOUND_ONLY] == method_identity(
        stateful.method, hashed=True
    )
    assert EvaluationResult(**loaded).to_json() == text


# --- the extension surface: user tasks and the result types -------------------------


def test_registered_user_tasks_evaluate_the_bound_model() -> None:
    """A task made by its registered name gives the record of one built from
    its class."""
    bound = mdlm()
    with restored_task_registry():
        inputs.register_user_tasks()
        assert set(inputs.USER_TASKS) <= set(registered_tasks())
        sequences = inputs.evaluation_sequences()
        arguments: dict[str, dict[str, Any]] = {
            "plain_baseline_prompted_copy": {
                "prompts": [[3, 4], [5, 6, 7]],
                "seq_len": 10,
            },
            "plain_baseline_token_loss": {"sequences": sequences[:2]},
        }
        for name, cls in inputs.USER_TASKS.items():
            assert task_class(name) is cls
            results = []
            for task in (make_task(name, **arguments[name]), cls(**arguments[name])):
                assert type(task) is cls and task.name == name
                generation = isinstance(task, GenerationTask)
                assert generation or isinstance(task, ModelScoringTask)
                results.append(
                    evaluate_bound(
                        bound,
                        task,
                        generator=torch.Generator().manual_seed(7),
                        sampler=inputs.ancestral_sampler() if generation else None,
                        batch_size=2,
                        keep_tokens=generation,
                    )
                )
            by_name, by_class = results
            assert type(by_name) is EvaluationResult
            assert by_name.task == name
            assert by_name.metrics and by_name.per_example
            assert same_values(by_name.to_dict(), by_class.to_dict())


def test_the_result_types_read_back_from_json() -> None:
    bound = mdlm()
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
    tasks = inputs.training_tasks()
    return ScheduledEvaluation(
        tasks,
        name="bound",
        every_n_steps=1,
        seed=3,
        sampler=inputs.ancestral_sampler(),
        batch_size=2,
        weights_sha256=True,
        **options,
    )


def test_a_scheduled_evaluation_with_a_method_evaluates_the_bound_model() -> None:
    """The records are those of ``evaluate`` on the bound model with each
    label's own seed, and hold what the schedule adds."""
    bound = mdlm()
    model, method = bound.model, bound.method
    model.train()
    method.train()
    evaluation = scheduled()
    metrics = evaluation.run(
        model, 4, optimizers=[], training={"framework": "x"}, method=method
    )
    # The modes of the model and of the method are restored.
    assert all(m.training for m in model.modules())
    assert all(m.training for m in method.modules())
    expected = {}
    assert set(evaluation.latest) == set(inputs.training_tasks())
    for label, task in inputs.training_tasks().items():
        seed = derive_seed("evaluation", 3, label)
        direct = evaluate_bound(
            bound,
            task,
            generator=torch.Generator().manual_seed(seed),
            sampler=inputs.ancestral_sampler()
            if isinstance(task, GenerationTask)
            else None,
            batch_size=2,
            weights_sha256=True,
        )
        assert direct.metrics
        for name, value in direct.metrics.items():
            expected[f"eval/{label}/{name}"] = float(value)
        actual = evaluation.latest[label].to_dict()
        training = actual["conditions"].pop("training")
        assert training.pop("seconds") >= 0.0
        assert training == {
            "framework": "x",
            "name": "bound",
            "label": label,
            "global_step": 4,
            "every_n_steps": 1,
            "seed": 3,
            "task_seed": seed,
            "autocast": False,
            "model_mode": "eval",
        }
        assert same_values(actual, direct.to_dict()), label
        assert_bound_identity(actual["conditions"]["model"], bound, hashed=True)
    assert same_values(metrics, expected)


def test_a_scheduled_evaluation_writes_the_bound_records(tmp_path: Any) -> None:
    bound = mdlm()
    evaluation = scheduled(output_dir=tmp_path)
    evaluation.start(0)
    evaluation.run(bound.model, 2, optimizers=[], training={}, method=bound.method)
    for label, result in evaluation.latest.items():
        path = tmp_path / "bound" / label / f"step-{2:09d}.json"
        assert json.loads(path.read_text()) == result.to_dict()
        assert result.conditions["model"]["class"].endswith(".TransformerModel")


def test_a_scheduled_evaluation_refuses_what_is_not_a_method() -> None:
    bound = mdlm()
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


class Failing(ModelScoringTask):
    """A scoring task that raises while it scores."""

    def examples(self) -> list[dict[str, Any]]:
        return [{"x": 0}]

    def score_with_model(
        self, model: Any, examples: Any, *, generator: torch.Generator
    ) -> Any:
        assert not any(m.training for m in model.modules())
        raise RuntimeError("the task failed")

    def aggregate(self, scores: Any) -> dict[str, float]:
        return {}


class WritesTheSchedule(ModelScoringTask):
    """A scoring task that writes into the method's schedule buffer, which
    the supported-task contract forbids."""

    def examples(self) -> list[dict[str, Any]]:
        return [{"x": 0}]

    def score_with_model(
        self, model: Any, examples: Any, *, generator: torch.Generator
    ) -> Any:
        model.method.process.schedule.get_buffer("table").add_(1.0)
        return TaskScores(per_example=[{"value": 0.0}])

    def aggregate(self, scores: Any) -> dict[str, float]:
        return {"value": 0.0}


def test_a_failing_task_restores_the_modes_of_the_model_and_the_method() -> None:
    bound = mdlm()
    model, method = bound.model, bound.method
    model.train()
    method.train()
    evaluation = ScheduledEvaluation(
        {"fails": Failing()}, name="bound", every_n_steps=1, seed=0
    )
    with pytest.raises(RuntimeError, match="the task failed"):
        evaluation.run(model, 1, optimizers=[], training={}, method=method)
    assert all(m.training for m in model.modules())
    assert all(m.training for m in method.modules())


def test_a_write_to_a_method_buffer_trips_the_tripwire() -> None:
    bound = mdlm()
    method = table_method()
    evaluation = ScheduledEvaluation(
        {"writes": WritesTheSchedule()}, name="bound", every_n_steps=1, seed=0
    )
    with pytest.raises(EvaluationContractError, match="table"):
        evaluation.run(bound.model, 1, optimizers=[], training={}, method=method)


# --- the evaluation records of an earlier commit ------------------------------------


RECORDS = {
    "evaluation": (
        "466115ab400e-1.json",
        "f148e642aab61cc5f22ad7d8f0bc08e58178b41e8d8b5b5f4daaa22b16dfd1d4",
    ),
    "llada_evaluation": (
        "466115ab400e-2.json",
        "c21eb2a5f7c67c7f6178616fb354ea656f08ae4a8fb12113c381102e31a12dfe",
    ),
}
"""The file that holds each case, and its SHA-256. The model evaluated there held
its components itself and is gone, so the files cannot be recorded again; their
other cases are not read. The current baseline (``weighted.py``) has cases of
the same names that keep only what an evaluation computes; these records keep
the conditions too."""


def _compare_records_with_baseline(case: str, values: dict[str, Any]) -> None:
    """``values`` (the case's values computed here) against the recorded
    ones, as JSON values, without the identity fields; skipped where the
    environment differs from the recorded one."""
    name, digest = RECORDS[case]
    text = (procedures.HERE / name).read_bytes()
    assert hashlib.sha256(text).hexdigest() == digest
    file = json.loads(text)
    with procedures.one_thread():
        here = procedures.environment()
    recorded = file["provenance"]["environment"]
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
    entry = file["cases"][case]
    assert entry["tensors"] == []
    # The recorded identities are of another class with the same components
    # and weights: the fields kept are compared with them; the three others
    # and the method's field, which those records do not have, are checked
    # with the bound object by the caller.
    assert len(models_in(entry["values"])) == len(models_in(values)) > 0
    computed = procedures.finish(procedures.Outputs(values=values)).values
    assert same_values(
        without_identities(computed, bound=True),
        without_identities(entry["values"], bound=False),
    )


@pytest.mark.recorded_environment
def test_the_bound_evaluation_matches_the_baseline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The kept record was written by this release and is pinned by its hash, so
    # it keeps that version; the field names the library, not its behaviour.
    monkeypatch.setattr("dlmkit.__version__", "0.3.0")
    # The procedure of procedures.evaluation, with the bound object.
    with procedures.one_thread():
        bound = mdlm()
        values = {
            "evaluate": procedures.evaluation_values(evaluations(bound)),
        }
        swept = sweep(bound)
        values["sweep"] = {
            "task": swept.task,
            "seed": swept.seed,
            "results": procedures.evaluation_values(swept.results),
        }
    # evaluate hashes the weights, the sweep does not (as the case runs them).
    for identity in models_in(values["evaluate"]):
        assert_bound_identity(identity, bound, hashed=True)
    for identity in models_in(values["sweep"]):
        assert_bound_identity(identity, bound, hashed=False)
    _compare_records_with_baseline("evaluation", values)


@pytest.mark.recorded_environment
def test_the_bound_llada_evaluation_matches_the_baseline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The records name the stand-in tokenizer by the module it was in then.
    monkeypatch.setattr(
        inputs.CharacterTokenizer, "__module__", "tests.plain.baseline.cases"
    )
    # The kept record was written by this release and is pinned by its hash, so
    # it keeps that version; the field names the library, not its behaviour.
    monkeypatch.setattr("dlmkit.__version__", "0.3.0")
    # The procedure of procedures.llada_evaluation, with the bound object.
    with procedures.one_thread():
        bound = bound_family("llada", 8)
        values = {
            "evaluate": procedures.evaluation_values({"prompted": prompted(bound)})
        }
    for identity in models_in(values):
        assert_bound_identity(identity, bound, hashed=True)
    _compare_records_with_baseline("llada_evaluation", values)
