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

Dream, Nemotron-Labs-Diffusion and DiffusionGemma are compared with their
composed models in the same process only: no baseline of their evaluation is
recorded (their predictions and samplers have one, in ``tests/plain``).
DiffusionGemma is transformers' model in the private wrapper, which has no
loss and holds a vision tower that the composed network lacks, so it runs
the prompted task only and its identity is checked on its own.

The publisher-named MDLM, BD3-LM, FLUNG 8B and Nemotron-Labs-Sigma are also
compared with their composed models in the same process only: MDLM on every
task, BD3-LM on the block-diffusion bound and on generation, the other two,
which have no loss, on the prompted task.

So are SEDD, UDLM, Duo, D3PM (absorbing and uniform), Gaussian embedding
diffusion, ``flung_config``'s flow and ELF: each on the likelihood bounds that
apply to it (none to the last three), the held-out loss, a user's loss task and
generation, with prompts under absorbing diffusion.

The composed model and the bound object run the same evaluation code, so
the same-process comparison does not catch a regression of that code; the
baseline does.
"""

import copy
import hashlib
import json
import math
from collections.abc import Callable
from typing import Any, cast

import pytest
import torch
from torch import Tensor, nn
from transformers import PreTrainedModel

from dlmkit._methods.method import BoundMethod, DiffusionMethod
from dlmkit._methods.presets import diffusion_gemma_method, mdlm_method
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
    evaluate,
    make_task,
    registered_tasks,
    sweep_samplers,
    task_class,
)
from dlmkit.evaluation._runner import model_identity
from dlmkit.exceptions import EvaluationContractError
from dlmkit.models import DiffusionLanguageModel, TransformerModel
from dlmkit.models.diffusion_gemma._plain_modeling import DiffusionGemmaWrapper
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
from tests.plain import test_diffusion_gemma_upstream as diffusion_gemma
from tests.plain import test_dream_method as dream
from tests.plain import test_flung_method as flung
from tests.plain import test_llada_method as llada
from tests.plain import test_mdlm_method as published_mdlm
from tests.plain import test_nemotron_method as nemotron
from tests.plain import test_transformer_mdlm as mdlm
from tests.plain.baseline import cases, record
from tests.support import published_families as families
from tests.support import score_and_embedding_families as scored
from tests.support.bits import same_values
from tests.support.bound_methods import TableSchedule
from tests.support.task_registry import restored_task_registry

pytestmark = pytest.mark.filterwarnings("error")

IDENTITY = ("class", "config_sha256", "weights_sha256")
"""The fields of ``conditions["model"]`` that differ by construction between
the composed model and the bound plain model; checked on their own."""

BOUND_ONLY = "method"
"""The field of ``conditions["model"]`` that only a bound object's record has
(the method's ``time_input`` and the hash of its own state): the composed
model's record, the recorded ones included, has no counterpart. It is checked
on its own (:func:`assert_bound_identity`) and then removed from the bound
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


def tensor_hashes(state: dict[str, Tensor]) -> dict[str, str]:
    return {
        name: hashlib.sha256(
            bytes(
                value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).tolist()
            )
        ).hexdigest()
        for name, value in state.items()
    }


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
    composed: DiffusionLanguageModel | None,
    *,
    hashed: bool,
    composed_name: Callable[[str], str] = lambda name: name,
) -> None:
    """The identity of a bound object, computed here directly: the three
    identity fields name the model inside (``weights_sha256`` present and
    equal to the state dict's hash when ``hashed``, ``None`` otherwise), the
    method's field holds its ``time_input`` and state hash, and the model's
    tensors are the composed network's, one by one under the mapped names."""
    inner = bound.network
    cls = type(inner)
    assert identity["class"] == f"{cls.__module__}.{cls.__qualname__}"
    assert isinstance(inner, PreTrainedModel)
    text = inner.config.to_json_string(use_diff=False)
    assert identity["config_sha256"] == hashlib.sha256(text.encode()).hexdigest()
    if hashed:
        assert identity["weights_sha256"] == state_dict_sha256(inner)
    else:
        assert identity["weights_sha256"] is None
    assert identity[BOUND_ONLY] == method_identity(bound.method, hashed=hashed)
    if composed is not None:
        # MDLM and BD3-LM also store tensors that the composed model lacks.
        mine = tensor_hashes(families.ddit_shared(inner.state_dict()))
        theirs = tensor_hashes(composed.network.state_dict())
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
        assert (
            same_values(result.per_example, theirs.per_example) and result.per_example
        ), label
        assert same_values(result.metrics, theirs.metrics) and result.metrics, label
        assert same_values(
            without_identity(result.to_dict(), bound=True),
            without_identity(theirs.to_dict(), bound=False),
        ), label
        assert_bound_identity(result.conditions["model"], bound, composed, hashed=True)
    assert kinds == {
        "MaskedLikelihoodBound",
        "HeldOutBatchOneLoss",
        "UnconditionalGeneration",
        "PromptedCopy",
        "TokenLoss",
    }


def return_dict_pair(side: str) -> tuple[Any, Any]:
    """Two composed (``"composed"``) or bound plain (``"bound"``) MDLMs, the
    first with ``return_dict=False`` in its configuration and the second with
    ``True``. They are built apart from different seeds, and the second is
    given a copy of the first's weights."""
    index = ("composed", "bound").index(side)
    tuples, objects = (mdlm.pair(seed=seed)[index] for seed in (5, 6))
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


@pytest.mark.parametrize("side", ["composed", "bound"])
def test_the_held_out_loss_does_not_depend_on_return_dict(side: str) -> None:
    """``score_with_model`` directly, on a whole sequence and on one with
    context: the composed model returns a tuple under ``return_dict=False``
    unless asked for its output object, the bound model always returns the
    objective's output object and takes no ``return_dict``."""
    rows = []
    for model in return_dict_pair(side):
        before = model.config.return_dict
        task = HeldOutBatchOneLoss(
            [[1, 2, 3, 4], [5, 6, 7, 8, 9]],
            target_masks=[[True] * 4, [False, False, True, True, True]],
            num_replicates=2,
        )
        scores = task.score_with_model(
            model, task.examples(), generator=record.seeded(7)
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


@pytest.mark.parametrize("side", ["composed", "bound"])
def test_the_held_out_record_does_not_depend_on_return_dict(side: str) -> None:
    tuples, objects = (
        evaluate(
            model,
            cases.evaluation_tasks()["heldout"],
            generator=record.seeded(81),
            batch_size=2,
            weights_sha256=True,
        )
        for model in return_dict_pair(side)
    )
    assert_same_but_for_the_config_hash(tuples, objects)


def test_no_bound_record_depends_on_return_dict() -> None:
    """Every task of the baseline's evaluation case, a user's loss task that
    reads ``.loss`` included. The composed model is not run here: it returns
    that task a tuple under ``return_dict=False``."""
    tuples, objects = (evaluations(model) for model in return_dict_pair("bound"))
    assert list(tuples) == list(objects) == list(cases.evaluation_tasks())
    for label, result in tuples.items():
        assert_same_but_for_the_config_hash(result, objects[label])


def test_a_sweep_gives_the_composed_models_records() -> None:
    composed, bound = mdlm_pair()
    expected = sweep(composed).to_dict()
    actual = sweep(bound).to_dict()
    assert len(actual["results"]) == 2
    assert same_values(
        without_identities(actual, bound=True),
        without_identities(expected, bound=False),
    )
    for identity in models_in(actual):
        assert_bound_identity(identity, bound, composed, hashed=False)


def test_the_prompted_llada_task_gives_the_composed_models_record() -> None:
    composed, bound = llada_pair()
    expected = prompted(composed).to_dict()
    actual = prompted(bound).to_dict()
    assert actual["tokens"] and actual["per_example"]
    assert same_values(
        without_identity(actual, bound=True), without_identity(expected, bound=False)
    )
    assert_bound_identity(
        actual["conditions"]["model"],
        bound,
        composed,
        hashed=True,
        composed_name=llada.port_name,
    )


# --- Dream, Nemotron-Labs-Diffusion and DiffusionGemma ------------------------------


def same_name(name: str) -> str:
    return name


FAMILIES: dict[str, tuple[Callable[..., Any], Callable[[str], str]]] = {
    "dream": (dream.pair, same_name),
    "nemotron": (nemotron.pair, nemotron.port_name),
}
"""The pair of each family that has a loss, and the composed network's name
of each tensor of the plain one."""


def family_prompted_task() -> CountdownPrompted:
    """The prompted task of the baseline's LLaDA case with 12 free positions:
    a whole number of Nemotron's blocks and of DiffusionGemma's canvases. Its
    two prompts have different lengths."""
    return CountdownPrompted(
        [([3, 5, 7], 8), ([2, 4, 6], 12)],
        tokenizer=cases.CharacterTokenizer(),
        gen_length=12,
        system_prompt="Solve.",
    )


def diffusion_gemma_pair(seed: int) -> tuple[DiffusionLanguageModel, BoundMethod]:
    """The composed model of the baseline's DiffusionGemma cases, and
    transformers' model with its weights in the private wrapper, bound to
    ``diffusion_gemma_method``."""
    composed, probed = diffusion_gemma._baseline_pair(seed)
    wrapper = DiffusionGemmaWrapper(cast(Any, probed.network).upstream)
    return composed, diffusion_gemma_method(vocab_size=cases.VOCAB).bind(wrapper)


ENDS = [cases.EOS, *range(3, 12)]
"""End-of-sequence ids: enough of the vocabulary for the rows of a random
model to end inside the free positions."""

PROMPTED: dict[str, tuple[str, Any, int | None]] = {
    "dream": ("dream", DreamSampler(4), None),
    "dream/padded": ("dream", DreamSampler(4), cases.PAD),
    "nemotron": ("nemotron", NemotronDiffusionSampler(4), None),
    "nemotron/ends": (
        "nemotron",
        NemotronDiffusionSampler(
            4,
            threshold=0.2,
            temperature=0.8,
            eos_token_id=ENDS,
            pad_token_id=cases.PAD,
            use_cache=True,
        ),
        None,
    ),
}
"""The family, the sampler and the runner's ``pad_token_id`` of each prompted
run. With a ``pad_token_id``, the runner puts both prompts in one left-padded
batch, which only Dream's sampler takes."""


def prompted_with(
    model: Any, sampler: Any, pad_token_id: int | None = None
) -> dict[str, Any]:
    return evaluate(
        model,
        family_prompted_task(),
        generator=record.seeded(95),
        sampler=copy.deepcopy(sampler),
        batch_size=2,
        keep_tokens=True,
        weights_sha256=True,
        pad_token_id=pad_token_id,
    ).to_dict()


@pytest.mark.parametrize("name", list(PROMPTED))
def test_the_prompted_task_gives_each_familys_composed_record(name: str) -> None:
    family, sampler, pad_token_id = PROMPTED[name]
    pair, composed_name = FAMILIES[family]
    composed, bound = pair(seed=8)
    expected = prompted_with(composed, sampler, pad_token_id)
    actual = prompted_with(bound, sampler, pad_token_id)
    assert actual["tokens"] and actual["per_example"]
    assert same_values(
        without_identity(actual, bound=True), without_identity(expected, bound=False)
    )
    assert_bound_identity(
        actual["conditions"]["model"],
        bound,
        composed,
        hashed=True,
        composed_name=composed_name,
    )
    # The record is the weights': another model's tokens differ.
    _, other = pair(seed=9)
    assert prompted_with(other, sampler, pad_token_id)["tokens"] != actual["tokens"]
    if name == "nemotron/ends":
        widths = [len(row) for row in actual["tokens"]]
        assert any(
            end < width for end, width in zip(actual["lengths"], widths, strict=True)
        )


@pytest.mark.parametrize("family", list(FAMILIES))
def test_the_scoring_tasks_give_each_familys_composed_record(family: str) -> None:
    pair, composed_name = FAMILIES[family]
    composed, bound = pair(seed=5)
    kinds = set()
    for index, (label, task) in enumerate(cases.evaluation_tasks().items()):
        if not isinstance(task, ModelScoringTask):
            continue
        kinds.add(type(task).__name__)
        theirs, mine = (
            evaluate(
                model,
                copy.deepcopy(task),
                generator=record.seeded(80 + index),
                batch_size=2,
                weights_sha256=True,
            ).to_dict()
            for model in (composed, bound)
        )
        assert mine["per_example"] and mine["metrics"], label
        assert same_values(
            without_identity(mine, bound=True), without_identity(theirs, bound=False)
        ), label
        assert_bound_identity(
            mine["conditions"]["model"],
            bound,
            composed,
            hashed=True,
            composed_name=composed_name,
        )
    assert kinds == {"MaskedLikelihoodBound", "HeldOutBatchOneLoss", "TokenLoss"}


@pytest.mark.parametrize("use_cache", [True, False], ids=["cached", "uncached"])
def test_the_prompted_task_gives_the_composed_diffusion_gemmas_record(
    use_cache: bool,
) -> None:
    """One intra-op thread, as in every bitwise comparison of the two
    DiffusionGemma models."""
    composed, bound = diffusion_gemma_pair(seed=7)
    wrapper = bound.network
    assert type(wrapper) is DiffusionGemmaWrapper
    upstream = wrapper.upstream
    sampler = DiffusionGemmaSampler(
        4, canvas_length=cases.CANVAS, eos_token_id=None, use_cache=use_cache
    )
    with record.one_thread():
        expected = prompted_with(composed, sampler)
        actual = prompted_with(bound, sampler)
    theirs = expected["conditions"].pop("model")
    mine = actual["conditions"].pop("model")
    assert actual["tokens"] and actual["per_example"]
    assert same_values(actual, expected)
    # The identity: the wrapper with everything it holds (the vision tower
    # included), under the upstream model's configuration.
    cls = type(wrapper)
    assert mine["class"] == f"{cls.__module__}.{cls.__qualname__}"
    text = upstream.config.to_json_string(use_diff=False)
    assert mine["config_sha256"] == hashlib.sha256(text.encode()).hexdigest()
    assert mine["weights_sha256"] == state_dict_sha256(wrapper)
    assert mine["num_parameters"] == sum(p.numel() for p in upstream.parameters())
    assert mine[BOUND_ONLY] == method_identity(bound.method, hashed=True)
    # The objectives differ: the method's refuses the loss.
    for part in ("process", "parameterization"):
        assert mine["components"][part] == theirs["components"][part], part
    assert mine["components"]["objective"] != theirs["components"]["objective"]


# --- MDLM, BD3-LM, FLUNG 8B and Nemotron-Labs-Sigma -----------------------------------


def assert_ddit_record(
    actual: dict[str, Any],
    expected: dict[str, Any],
    bound: BoundMethod,
    composed: DiffusionLanguageModel,
) -> None:
    """The plain DDiT's record is the composed model's but for the identity
    fields, and names the model inside; the buffers it only stores are
    counted."""
    identity = actual["conditions"]["model"]
    assert_bound_identity(
        identity,
        bound,
        composed,
        hashed=True,
        composed_name=families.ddit_network_name,
    )
    families.without_stored_buffers([identity], bound.network)
    assert actual["per_example"] and actual["metrics"]
    assert same_values(
        without_identity(actual, bound=True), without_identity(expected, bound=False)
    )


def test_the_stored_buffers_leave_a_record_only_with_their_dtypes_and_counts() -> None:
    """The right number of elements under another dtype, or beside another
    buffer's, is refused and stays in the record."""
    _, bound = families.bd3lm_pair()
    frequencies = bound.network.get_buffer("backbone.rotary_emb.inv_freq")
    count = frequencies.numel()
    # The two ends of the range of times, one of them in another dtype.
    bound.network.sampling_eps_min = bound.network.sampling_eps_min.double()
    stored = {"float32": count + 1, "float64": 1}
    for wrong in (
        {"float32": count + 2},
        {"bfloat16": count + 2},
        {"float32": count + 1, "bfloat16": 1},
        {"float32": count, "float64": 2},
        {**stored, "int64": 1},
        {},
    ):
        identity: dict[str, Any] = {"buffer_dtypes": dict(wrong)}
        with pytest.raises(AssertionError):
            families.without_stored_buffers([identity], bound.network)
        assert identity == {"buffer_dtypes": wrong}
    identity = {"buffer_dtypes": dict(stored)}
    families.without_stored_buffers([identity], bound.network)
    assert identity == {"buffer_dtypes": {}}


def test_every_task_gives_the_composed_record_of_the_published_mdlm() -> None:
    """The likelihood bound, the held-out loss, generation without and with
    prompts, and a user's loss task."""
    composed, bound = published_mdlm.pair(seed=5)
    theirs, mine = evaluations(composed), evaluations(bound)
    assert list(mine) == list(theirs) == list(cases.evaluation_tasks())
    for label, result in mine.items():
        assert_ddit_record(result.to_dict(), theirs[label].to_dict(), bound, composed)
    _, other = published_mdlm.pair(seed=6)
    for label, result in evaluations(other).items():
        field = "per_example" if result.tokens is None else "tokens"
        assert getattr(result, field) != getattr(mine[label], field), label


def block_tasks() -> dict[str, Any]:
    """BD3-LM's: the block-diffusion bound on sequences that the task pads to
    whole blocks, and generation without and with prompts (one of them ends
    inside a block)."""
    return {
        "bound": MaskedLikelihoodBound(
            cases.evaluation_sequences(),
            num_time_samples=2,
            num_replicates=2,
            block_size=cases.BLOCK,
        ),
        "uncond": UnconditionalGeneration(num_samples=3, seq_len=12),
        "prompted": cases.PromptedCopy([[3, 4], [5, 6, 7, 8, 9], [8, 9]], seq_len=12),
    }


def block_evaluations(model: Any, sampler: str) -> dict[str, dict[str, Any]]:
    return {
        label: evaluate(
            model,
            task,
            generator=record.seeded(80 + index),
            sampler=cases.block_samplers()[sampler]
            if isinstance(task, GenerationTask)
            else None,
            batch_size=2,
            keep_tokens=isinstance(task, GenerationTask),
            weights_sha256=True,
        ).to_dict()
        for index, (label, task) in enumerate(block_tasks().items())
    }


@pytest.mark.parametrize("sampler", list(cases.block_samplers()))
def test_the_block_tasks_give_the_composed_record_of_bd3lm(sampler: str) -> None:
    composed, bound = families.bd3lm_pair(seed=5)
    theirs = block_evaluations(composed, sampler)
    mine = block_evaluations(bound, sampler)
    assert list(mine) == list(theirs) == list(block_tasks())
    arguments = mine["bound"]["conditions"]["task"]["arguments"]
    assert arguments["block_size"] == cases.BLOCK
    for label, result in mine.items():
        assert_ddit_record(result, theirs[label], bound, composed)
    _, other = families.bd3lm_pair(seed=6)
    for label, result in block_evaluations(other, sampler).items():
        field = "per_example" if label == "bound" else "tokens"
        assert result[field] != mine[label][field], label


# --- SEDD, UDLM, Duo, D3PM and diffusion over embeddings ------------------------------


def scored_evaluations(family: str, model: Any, sampler: Any) -> dict[str, Any]:
    """The family's tasks (its likelihood bounds, the held-out loss and
    generation), a user's loss task, and generation with prompts where the
    sampler takes them."""
    tasks = scored.EVALUATED[family].tasks()
    tasks["user_loss"] = cases.TokenLoss(cases.evaluation_sequences()[:3])
    if scored.EVALUATED[family].takes_a_prompt:
        tasks["prompted"] = cases.evaluation_tasks()["prompted"]
    return {
        label: evaluate(
            model,
            task,
            generator=record.seeded(80 + index),
            sampler=sampler if isinstance(task, GenerationTask) else None,
            batch_size=2,
            keep_tokens=isinstance(task, GenerationTask),
            weights_sha256=True,
        ).to_dict()
        for index, (label, task) in enumerate(tasks.items())
    }


@pytest.mark.parametrize("family", list(scored.EVALUATED))
def test_the_tasks_give_the_composed_record_of_each_family(family: str) -> None:
    given = scored.EVALUATED[family]
    composed, bound = given.pair(seed=5)
    theirs = scored_evaluations(family, composed, given.composed_sampler())
    mine = scored_evaluations(family, bound, given.sampler())
    _, other = given.pair(seed=6)
    others = scored_evaluations(family, other, given.sampler())
    assert list(mine) == list(theirs) and {"heldout", "uncond"} <= set(mine)
    assert ("bound" in mine or "discrete_bound" in mine) == (
        family not in ("gaussian", "gaussian_velocity", "embedding_flow", "elf")
    )
    # Every tensor is the composed model's, a table in the representation too.
    held = tensor_hashes(families.ddit_shared(bound.network.state_dict()))
    assert {given.composed_name(name): value for name, value in held.items()} == (
        tensor_hashes(composed.state_dict())
    )
    for label, result in mine.items():
        identity = result["conditions"]["model"]
        assert_bound_identity(identity, bound, None, hashed=True)
        families.without_stored_buffers([identity], bound.network)
        assert result["per_example"] and result["metrics"], label
        assert same_values(
            without_identity(result, bound=True),
            without_identity(theirs[label], bound=False),
        ), label
        # The record is the weights': another model's differs.
        field = "tokens" if result.get("tokens") else "per_example"
        assert others[label][field] != result[field], label


GENERATED: dict[str, tuple[Callable[..., families.Pair], Any]] = {
    "flung": (
        families.flung_pair,
        FLUNGBlockSampler(
            4,
            stable_stop=0,
            max_new_tokens=12,
            eos_token_id=cases.ABSENT,
            pad_token_id=cases.PAD,
            temperature=1.0,
            top_p=1.0,
        ),
    ),
    "sigma": (
        families.sigma_pair,
        NemotronSigmaSampler(
            4, block_length=cases.BLOCK, guidance_scale=1.5, max_new_tokens=12
        ),
    ),
}
"""The two families without a loss: the pair and the sampler, whose
``max_new_tokens`` is the task's ``gen_length``."""


@pytest.mark.parametrize("family", list(GENERATED))
def test_the_prompted_task_gives_the_composed_record_of_a_continuous_family(
    family: str,
) -> None:
    pair, sampler = GENERATED[family]
    composed, bound = pair(seed=8)
    with record.one_thread():
        expected = prompted_with(composed, sampler)
        actual = prompted_with(bound, sampler)
        other = prompted_with(pair(seed=9)[1], sampler)
    assert actual["tokens"] and actual["per_example"]
    assert other["tokens"] != actual["tokens"]
    assert_bound_identity(actual["conditions"]["model"], bound, None, hashed=True)
    # Every tensor is the composed model's (FLUNG's table is in its
    # representation, not in its network).
    names: dict[str, Callable[[str], str]] = {
        "flung": flung.composed_name,
        "sigma": lambda name: f"network.{families.sigma_network_name(name)}",
    }
    mine = tensor_hashes(bound.network.state_dict())
    assert {names[family](name): value for name, value in mine.items()} == (
        tensor_hashes(composed.state_dict())
    )
    without, reference = (
        without_identity(actual, bound=True),
        without_identity(expected, bound=False),
    )
    if family == "flung":
        # The composed preset's objective needs a representation, which a
        # method does not hold: the method's refuses the loss instead.
        objectives = [
            r["conditions"]["model"]["components"].pop("objective")
            for r in (without, reference)
        ]
        assert objectives[0] != objectives[1]
    assert without == reference


def test_the_identity_names_the_model_inside_its_wrappers() -> None:
    composed, bound = mdlm_pair()
    inner = cast(TransformerModel, bound.network)
    wrapped = mdlm_method(mask_token_id=cases.MASK).bind(nn.DataParallel(inner))
    for model in (bound, wrapped):
        assert model.network is inner
        identity = model_identity(model, hash_weights=True)
        assert_bound_identity(identity, model, composed, hashed=True)
        # The other fields are the composed model's: the method's components
        # and the tensors of everything that ran.
        expected = model_identity(composed, hash_weights=True)
        for name in IDENTITY:
            del identity[name], expected[name]
        del identity[BOUND_ONLY]
        assert identity == expected


def test_the_identity_of_other_models_is_unchanged() -> None:
    composed, bound = mdlm_pair()
    identity = model_identity(composed, hash_weights=True)
    cls = type(composed)
    assert identity["class"] == f"{cls.__module__}.{cls.__qualname__}"
    assert identity["weights_sha256"] == state_dict_sha256(composed)
    assert BOUND_ONLY not in identity
    network = bound.network
    identity = model_identity(network, hash_weights=True)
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
    return mdlm_method(mask_token_id=cases.MASK, schedule=schedule)


def test_the_unhashed_identity_has_no_hashes() -> None:
    composed, bound = mdlm_pair()
    identity = model_identity(bound)
    assert_bound_identity(identity, bound, composed, hashed=False)
    assert identity["weights_sha256"] is None
    assert identity[BOUND_ONLY] == {"time_input": "t", "state_sha256": None}
    # A method without state has no state hash, also when hashing.
    assert not bound.method.state_dict()
    hashed = model_identity(bound, hash_weights=True)
    assert hashed[BOUND_ONLY] == {"time_input": "t", "state_sha256": None}


def test_methods_that_differ_only_in_the_time_input_have_different_identities() -> None:
    _, bound = mdlm_pair()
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
    _, bound = mdlm_pair()
    one = table_method(1.0).bind(bound.model)
    two = table_method(2.0).bind(bound.model)
    first = model_identity(one, hash_weights=True)
    second = model_identity(two, hash_weights=True)
    assert_bound_identity(first, one, None, hashed=True)
    assert_bound_identity(second, two, None, hashed=True)
    assert first[BOUND_ONLY]["state_sha256"] is not None
    assert first[BOUND_ONLY]["state_sha256"] != second[BOUND_ONLY]["state_sha256"]
    assert first["weights_sha256"] == second["weights_sha256"]
    del first[BOUND_ONLY], second[BOUND_ONLY]
    assert first == second
    # Without hashing, neither hash is recorded.
    unhashed = model_identity(one)
    assert_bound_identity(unhashed, one, None, hashed=False)


def test_the_method_identity_reads_back_from_json() -> None:
    _, bound = mdlm_pair()
    stateful = table_method(2.0).bind(bound.model)
    result = evaluate(
        stateful,
        cases.evaluation_tasks()["heldout"],
        generator=torch.Generator().manual_seed(1),
        batch_size=2,
        weights_sha256=True,
    )
    assert_bound_identity(result.conditions["model"], stateful, None, hashed=True)
    text = result.to_json()
    loaded = json.loads(text)
    assert loaded["conditions"]["model"][BOUND_ONLY] == method_identity(
        stateful.method, hashed=True
    )
    assert EvaluationResult(**loaded).to_json() == text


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
            assert same_values(mine.metrics, theirs.metrics) and mine.metrics
            assert same_values(mine.per_example, theirs.per_example)
            assert same_values(
                without_identity(mine.to_dict(), bound=True),
                without_identity(theirs.to_dict(), bound=False),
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
    assert same_values(metrics, expected) and metrics
    assert set(mine.latest) == set(theirs.latest) == set(cases.training_tasks())
    for label, result in mine.latest.items():
        record_ = result.to_dict()
        other = theirs.latest[label].to_dict()
        for value in (record_, other):
            value["conditions"]["training"].pop("seconds")
        assert same_values(
            without_identity(record_, bound=True), without_identity(other, bound=False)
        ), label
        assert_bound_identity(
            record_["conditions"]["model"], bound, composed, hashed=True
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
    _, bound = mdlm_pair()
    model, method = bound.model, bound.method
    model.train()
    method.train()
    evaluation = ScheduledEvaluation(
        {"fails": Failing()}, name="plain", every_n_steps=1, seed=0
    )
    with pytest.raises(RuntimeError, match="the task failed"):
        evaluation.run(model, 1, optimizers=[], training={}, method=method)
    assert all(m.training for m in model.modules())
    assert all(m.training for m in method.modules())


def test_a_write_to_a_method_buffer_trips_the_tripwire() -> None:
    _, bound = mdlm_pair()
    method = table_method()
    evaluation = ScheduledEvaluation(
        {"writes": WritesTheSchedule()}, name="plain", every_n_steps=1, seed=0
    )
    with pytest.raises(EvaluationContractError, match="table"):
        evaluation.run(bound.model, 1, optimizers=[], training={}, method=method)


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
    # compared with them; the three others and the method's field, which the
    # composed records do not have, are checked with the bound object by the
    # caller.
    assert len(models_in(entry["values"])) == len(models_in(values)) > 0
    computed = record.finish(record.Outputs(values=values)).values
    assert same_values(
        without_identities(computed, bound=True),
        without_identities(entry["values"], bound=False),
    )


@pytest.mark.recorded_environment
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
    # evaluate hashes the weights, the sweep does not (as the case runs them).
    for identity in models_in(values["evaluate"]):
        assert_bound_identity(identity, bound, composed, hashed=True)
    for identity in models_in(values["sweep"]):
        assert_bound_identity(identity, bound, composed, hashed=False)
    _compare_records_with_baseline("evaluation", values)


@pytest.mark.recorded_environment
def test_the_bound_llada_evaluation_matches_the_baseline() -> None:
    # The procedure of record.llada_evaluation, with the bound object.
    with record.one_thread():
        composed, bound = llada_pair()
        values = {"evaluate": record.evaluation_values({"prompted": prompted(bound)})}
    for identity in models_in(values):
        assert_bound_identity(
            identity, bound, composed, hashed=True, composed_name=llada.port_name
        )
    _compare_records_with_baseline("llada_evaluation", values)
