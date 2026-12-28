"""What an evaluation record identifies: the model, the data, the random
state, and how it is written as JSON; the checks made before sampling."""

import hashlib
import json
import math
import subprocess
import sys
from collections.abc import Mapping, Sequence
from typing import Any

import pytest
import torch
from torch import Tensor

from dlmkit.evaluation import (
    GenerationRequest,
    GenerationTask,
    SudokuInfilling,
    TaskScores,
    UnconditionalGeneration,
    evaluate_bound,
    generate_sudoku,
)
from dlmkit.evaluation._records import (
    generator_state_sha256,
    json_sha256,
    to_json_value,
    weights_sha256,
)
from dlmkit.evaluation._runner import (
    EvaluationResult,
    _sampler_config,
    model_identity,
)
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods import BoundMethod, llada_method, mdlm_method
from dlmkit.models import DDiTConfig, DDiTModel
from dlmkit.objectives import MDLMObjective, Objective
from dlmkit.registry import register, to_config
from dlmkit.samplers import MaskedAncestralSampler, SamplerOutput
from dlmkit.schedules import LinearTimeGrid
from tests.support.published_layouts import MASK, tiny_model


def _tiny(seed: int = 0) -> BoundMethod:
    torch.manual_seed(seed)
    network = DDiTModel(
        DDiTConfig(vocab_size=11, hidden_size=16, num_layers=1, num_heads=2, cond_dim=8)
    )
    return mdlm_method(mask_token_id=10).bind(network)


# --- JSON ---------------------------------------------------------------------------


class _NumpyLike:
    """Stands in for a NumPy scalar: its module is ``numpy``."""

    __module__ = "numpy"

    def __init__(self, value: float) -> None:
        self.value = value

    def item(self) -> float:
        return self.value


def test_values_are_normalised_recursively() -> None:
    value = {
        "a": [1, 2.5, math.nan, (math.inf, -math.inf)],
        "b": {"c": torch.tensor([[1, 2]]), "d": torch.tensor(0.5), "e": None},
        "f": _NumpyLike(3.0),
        "g": True,
    }
    assert to_json_value(value) == {
        "a": [1, 2.5, "nan", ["inf", "-inf"]],
        "b": {"c": [[1, 2]], "d": 0.5, "e": None},
        "f": 3.0,
        "g": True,
    }


@pytest.mark.parametrize(
    ("value", "path"),
    [
        ({"a": [1, {"b": object()}]}, r"\$\.a\[1\]\.b"),
        ({"a": {1: 2}}, r"\$\.a: a mapping key"),
        ([b"x"], r"\$\[0\]"),
    ],
)
def test_a_value_that_is_not_json_names_its_path(value: object, path: str) -> None:
    with pytest.raises(TypeError, match=path):
        to_json_value(value)


def test_the_whole_record_is_normalised() -> None:
    result = EvaluationResult(
        task="t",
        metrics={"a": math.nan},
        per_example=[{"a": 1.0}],
        conditions={"nested": {"x": torch.tensor([math.inf]), "y": _NumpyLike(2)}},
    )
    record = json.loads(result.to_json())
    assert record["metrics"] == {"a": "nan"}
    assert record["conditions"]["nested"] == {"x": ["inf"], "y": 2}
    bad = EvaluationResult(
        task="t", metrics={}, per_example=[], conditions={"k": object()}
    )
    with pytest.raises(TypeError, match=r"\$\.conditions\.k"):
        bad.to_json()


def test_the_json_hash_ignores_key_order() -> None:
    assert json_sha256({"a": 1, "b": [2]}) == json_sha256({"b": [2], "a": 1})
    assert json_sha256({"a": 1}) != json_sha256({"a": 2})


# --- identity ------------------------------------------------------------------------


def test_the_generator_state_is_recorded() -> None:
    fresh = torch.Generator().manual_seed(0)
    drawn = torch.Generator().manual_seed(0)
    torch.rand(3, generator=drawn)
    assert fresh.initial_seed() == drawn.initial_seed()
    assert generator_state_sha256(fresh) != generator_state_sha256(drawn)


def test_the_weights_hash_tells_checkpoints_apart() -> None:
    first, second = _tiny(0), _tiny(1)
    assert first.config.to_json_string() == second.config.to_json_string()
    weights = weights_sha256(first.network)
    assert weights == weights_sha256(_tiny(0).network)
    assert weights != weights_sha256(second.network)
    plain = model_identity(first)
    assert plain["weights_sha256"] is None
    assert plain["config_sha256"] == model_identity(second)["config_sha256"]
    hashed = model_identity(first, hash_weights=True)
    # Of a bound model, the hash is that of the model inside.
    assert hashed["weights_sha256"] == weights
    assert "name_or_path" in plain and plain["commit_hash"] is None


def test_a_ddit_model_s_hashed_configuration_holds_the_rotary_frequencies() -> None:
    """The record's ``config_sha256`` hashes the whole configuration JSON,
    defaults included, and a DDiT network's configuration holds
    ``rotary_frequencies`` (default ``"negative_power"``). DLMKit 0.1.4's DDiT
    configuration had no such field, so for the same ``DDiTModel`` and the same
    weights, a record written now has
    another ``config_sha256`` than one written by 0.1.4; ``weights_sha256``
    and the other identity fields do not depend on the field."""
    model = _tiny()
    text = model.config.to_json_string(use_diff=False)
    assert json.loads(text)["rotary_frequencies"] == "negative_power"
    identity = model_identity(model)
    assert identity["config_sha256"] == hashlib.sha256(text.encode()).hexdigest()


def test_the_commit_of_a_loaded_model_is_recorded() -> None:
    model = _tiny()
    model.config._commit_hash = "0123456789abcdef0123456789abcdef01234567"
    model.config.name_or_path = "org/model"
    identity = model_identity(model)
    assert identity["commit_hash"] == "0123456789abcdef0123456789abcdef01234567"
    assert identity["name_or_path"] == "org/model"


def test_the_record_holds_the_model_s_components_in_clear() -> None:
    """The components without weights are written as their registry
    configurations, nested ones (the time sampler, the schedule) included;
    ``config_sha256`` still hashes the configuration JSON alone."""
    model = _tiny()
    identity = model_identity(model)
    components = identity["components"]
    assert set(components) == {"process", "parameterization", "objective"}
    assert components["objective"] == {
        "class": "dlmkit.objectives.mdlm.MDLMObjective",
        "config": to_config(model.objective),
    }
    assert components["objective"]["config"]["time_sampler"] == {
        "type": "uniform",
        "eps": 0.001,
        "low_discrepancy": True,
        "independent_strata": True,
    }
    assert components["process"]["config"]["schedule"] == {
        "type": "log_linear",
        "eps": 0.001,
    }
    assert components["parameterization"]["config"] == {"type": "subs"}
    text = model.config.to_json_string(use_diff=False)
    assert identity["config_sha256"] == hashlib.sha256(text.encode()).hexdigest()


def test_a_swapped_component_is_recorded_as_it_runs() -> None:
    model = _tiny()
    before = model_identity(model)["components"]["objective"]
    method = model.method.swap(objective=MDLMObjective(normalization="sequence"))
    model = method.bind(model.model)
    after = model_identity(model)["components"]["objective"]
    assert before["config"]["normalization"] == "token"
    assert after["config"]["normalization"] == "sequence"


class _Unregistered(torch.nn.Module):
    """An objective-like module whose class is not registered."""


class _Raising(torch.nn.Module):
    """A component whose configuration attribute raises when read."""

    @property
    def max_weight(self) -> float:
        raise RuntimeError("a secret path /somewhere/private")


@register("records_test_raising")
class _RaisingObjective(Objective):
    """A registered objective whose argument raises when read."""

    def __init__(self, max_weight: float = 1.0) -> None:
        super().__init__()

    @property
    def max_weight(self) -> float:
        raise RuntimeError("a secret path /somewhere/private")

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError


def _define_redefined() -> type:
    @register("records_test_redefined")
    class Redefined(Objective):
        def forward(self, *args: Any, **kwargs: Any) -> Any:
            raise NotImplementedError

    return Redefined


def test_a_missing_or_unwritable_component_is_recorded_as_such() -> None:
    """A module without the components records each as None (absent); a
    component whose configuration cannot be read records its class and the
    type of the exception, never its ``repr`` or the exception's message."""
    plain = torch.nn.Linear(2, 2)
    identity = model_identity(plain)
    assert identity["components"] == {
        "process": None,
        "parameterization": None,
        "objective": None,
    }
    assert identity["parameter_dtypes"] == {"float32": 6}
    assert identity["buffer_dtypes"] == {}
    plain.objective = _Unregistered()
    unwritable = model_identity(plain)["components"]["objective"]
    assert unwritable == {
        "class": f"{__name__}._Unregistered",
        "config": None,
        "unavailable": "ComponentConfigError",
    }
    # A registered class redefined since (its name now builds the new one).
    old = _define_redefined()()
    _define_redefined()
    plain.objective = old
    redefined = model_identity(plain)["components"]["objective"]
    assert redefined["config"] is None
    assert redefined["unavailable"] == "ComponentConfigError"
    assert redefined["class"].endswith("_define_redefined.<locals>.Redefined")
    # An attribute that raises another exception does not stop the record.
    plain.objective = _RaisingObjective()
    raising = model_identity(plain)["components"]["objective"]
    assert raising == {
        "class": f"{__name__}._RaisingObjective",
        "config": None,
        "unavailable": "RuntimeError",
    }
    assert "secret" not in json.dumps(raising)
    plain.process = _Raising()
    assert model_identity(plain)["components"]["process"]["unavailable"] == (
        "ComponentConfigError"
    )


class _RaisingModel(torch.nn.Module):
    """A model whose component attribute itself raises when read."""

    @property
    def objective(self) -> Any:
        raise RuntimeError("cannot build the objective here")


def test_a_component_attribute_that_raises_is_recorded() -> None:
    record = model_identity(_RaisingModel())["components"]["objective"]
    assert record == {"class": None, "config": None, "unavailable": "RuntimeError"}


class _RaisingSampler:
    """A sampler whose configuration raises when it is written."""

    def __repr__(self) -> str:
        return "a secret path /somewhere/private"

    def sample_bound(self, model: object, **kwargs: Any) -> SamplerOutput:
        raise AssertionError("not called")


def test_the_sampler_entry_has_the_shape_of_the_components() -> None:
    registered = _sampler_config(MaskedAncestralSampler(LinearTimeGrid(2)))
    assert registered["class"] == "dlmkit.samplers.masked.MaskedAncestralSampler"
    assert registered["config"]["type"] == "masked_ancestral"
    assert "unavailable" not in registered
    unregistered = _sampler_config(_RaisingSampler())
    assert unregistered == {
        "class": f"{__name__}._RaisingSampler",
        "config": None,
        "unavailable": "ComponentConfigError",
    }
    assert "secret" not in json.dumps(unregistered)


_SAMPLER_SCRIPT = """
import json, torch
from dlmkit.evaluation import GenerationTask, TaskScores, evaluate, register_task
from dlmkit.evaluation import GenerationRequest
from dlmkit.methods import mdlm_method
from dlmkit.models import DDiTConfig, DDiTModel
from dlmkit.samplers import SamplerOutput

class Plain:
    def sample_bound(self, model, *, batch_size=None, seq_len=None, **kw):
        tokens = torch.ones(batch_size, seq_len, dtype=torch.long)
        return SamplerOutput(tokens=tokens, nfe=1)

@register_task("records_test_plain")
class Plain1(GenerationTask):
    def examples(self):
        return [{"i": 0}]
    def request(self, example):
        return GenerationRequest(seq_len=4)
    def score(self, examples, tokens):
        return TaskScores(per_example=[{"x": 1.0} for _ in examples])

torch.manual_seed(0)
network = DDiTModel(DDiTConfig(vocab_size=11, hidden_size=16, num_layers=1,
    num_heads=2, cond_dim=8))
result = evaluate(network, Plain1(), method=mdlm_method(mask_token_id=10),
    sampler=Plain(), generator=torch.Generator())
record = result.to_dict()
del record["conditions"]["environment"]
print(json.dumps(record, sort_keys=True))
"""


def test_a_record_with_an_unregistered_sampler_is_reproducible() -> None:
    """No memory address enters a record made with an unregistered sampler:
    two processes give byte-identical records (apart from the versions)."""
    runs = [
        subprocess.run(
            [sys.executable, "-c", _SAMPLER_SCRIPT],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for _ in range(2)
    ]
    assert runs[0] == runs[1]
    assert "0x" not in runs[0] and "object at" not in runs[0]
    assert json.loads(runs[0])["conditions"]["sampler"] == {
        "class": "__main__.Plain",
        "config": None,
        "unavailable": "ComponentConfigError",
    }


_IDENTITY_SCRIPT = """
import json, torch
from dlmkit.evaluation._runner import model_identity
class Opaque(torch.nn.Module):
    pass
model = torch.nn.Linear(2, 2)
model.objective = Opaque()
print(json.dumps(model_identity(model), sort_keys=True))
"""


def test_the_record_of_an_unwritable_component_is_reproducible() -> None:
    """No memory address enters the record: two processes (and two
    instances) give byte-identical identities."""
    runs = [
        subprocess.run(
            [sys.executable, "-c", _IDENTITY_SCRIPT],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        for _ in range(2)
    ]
    assert runs[0] == runs[1]
    assert "0x" not in runs[0]
    assert json.loads(runs[0])["components"]["objective"] == {
        "class": "__main__.Opaque",
        "config": None,
        "unavailable": "ComponentConfigError",
    }
    # Not a module: no parameters to describe, and no components.
    bare = model_identity(object())
    assert bare["components"] == dict.fromkeys(
        ("process", "parameterization", "objective")
    )
    assert "parameter_dtypes" not in bare and "buffer_dtypes" not in bare


def test_mixed_dtypes_are_recorded_per_dtype() -> None:
    """Parameters and buffers of several dtypes are counted per dtype (in
    elements), not described by one dtype."""
    model = _tiny()
    total = sum(p.numel() for p in model.parameters())
    assert model_identity(model)["parameter_dtypes"] == {"float32": total}
    head = model.get_input_embeddings()
    head.to(torch.float64)
    model.network.register_buffer("steps", torch.zeros(3, dtype=torch.int64))
    model.network.register_buffer("scale", torch.ones(2, dtype=torch.bfloat16))
    identity = model_identity(model)
    moved = sum(p.numel() for p in head.parameters())
    assert identity["parameter_dtypes"] == {
        "float32": total - moved,
        "float64": moved,
    }
    assert identity["buffer_dtypes"] == {"bfloat16": 2, "int64": 3}
    record = json.loads(
        EvaluationResult(
            task="t", metrics={}, per_example=[], conditions={"model": identity}
        ).to_json()
    )
    assert record["conditions"]["model"]["parameter_dtypes"]["float64"] == moved
    assert record["conditions"]["model"]["components"]["objective"]["config"] == (
        to_config(model.objective)
    )


def test_every_task_s_record_holds_the_components() -> None:
    puzzles, solutions = generate_sudoku(1, blanks=5, generator=torch.Generator())
    result = _run_sudoku(SudokuInfilling(puzzles, solutions))
    record = json.loads(result.to_json())["conditions"]["model"]
    assert record["components"]["objective"]["config"]["type"] == "mdlm"
    assert record["parameter_dtypes"] == {
        "float32": sum(p.numel() for p in _tiny().parameters())
    }


def _run_sudoku(task: SudokuInfilling, **kwargs: Any) -> Any:
    return evaluate_bound(
        _tiny(),
        task,
        sampler=MaskedAncestralSampler(LinearTimeGrid(2), final_step="argmax"),
        generator=torch.Generator().manual_seed(0),
        **kwargs,
    )


def test_the_record_identifies_model_data_and_random_state() -> None:
    puzzles, solutions = generate_sudoku(2, blanks=5, generator=torch.Generator())
    result = _run_sudoku(SudokuInfilling(puzzles, solutions), weights_sha256=True)
    conditions = result.conditions
    assert conditions["task"]["kind"] == "generation"
    data = conditions["task"]["data"]
    assert data["num_examples"] == 2
    assert data["examples_sha256"] == json_sha256(
        SudokuInfilling(puzzles, solutions).examples()
    )
    other = generate_sudoku(2, blanks=5, generator=torch.Generator().manual_seed(9))
    assert (
        SudokuInfilling(*other).provenance()["examples_sha256"]
        != data["examples_sha256"]
    )
    generator = conditions["generator"]
    assert generator["device"] == "cpu" and generator["initial_seed"] == 0
    assert generator["state_sha256"] == generator_state_sha256(
        torch.Generator().manual_seed(0)
    )
    assert conditions["model"]["weights_sha256"] == weights_sha256(_tiny().network)
    assert result.tokens is None  # not kept by default
    json.loads(result.to_json())


def test_a_table_records_its_columns() -> None:
    puzzles, solutions = generate_sudoku(3, blanks=5, generator=torch.Generator())
    task = SudokuInfilling.from_dataset(
        {"q": puzzles, "s": solutions}, puzzle_column="q", solution_column="s", limit=2
    )
    data = task.provenance()
    assert data["puzzle_column"] == "q" and data["solution_column"] == "s"
    assert data["num_examples"] == 2


@pytest.mark.parametrize("ids", [[1.0] * 9, ["1"] * 9, [True, *range(2, 10)]])
def test_digit_token_ids_must_be_integers(ids: list) -> None:
    puzzles, solutions = generate_sudoku(1, blanks=5, generator=torch.Generator())
    with pytest.raises(TypeError):
        SudokuInfilling(puzzles, solutions, digit_token_ids=ids)


# --- before sampling -----------------------------------------------------------------


class Counting:
    """A sampler without prompt support that counts its calls."""

    def __init__(self) -> None:
        self.calls = 0

    def sample_bound(
        self,
        model: object,
        *,
        batch_size: int | None = None,
        seq_len: int | None = None,
        **_: object,
    ) -> SamplerOutput:
        self.calls += 1
        assert batch_size is not None and seq_len is not None
        return SamplerOutput(
            tokens=torch.ones(batch_size, seq_len, dtype=torch.long), nfe=1
        )


class Mixed(GenerationTask):
    """Free canvases first, then a prompted one."""

    def examples(self) -> list[dict[str, Any]]:
        return [{"i": 0}, {"i": 1}, {"i": 2}]

    def request(self, example: Mapping[str, Any]) -> GenerationRequest:
        if example["i"] < 2:
            return GenerationRequest(seq_len=4)
        mask = torch.tensor([True, False, False, False])
        return GenerationRequest(
            seq_len=4, prompt_ids=torch.ones(4, dtype=torch.long), prompt_mask=mask
        )

    def score(
        self, examples: Sequence[Mapping[str, Any]], tokens: Tensor
    ) -> TaskScores:
        return TaskScores(per_example=[{"x": 1.0} for _ in examples])


def test_a_request_the_sampler_cannot_take_fails_before_sampling() -> None:
    sampler = Counting()
    with pytest.raises(IncompatibleComponentsError, match="does not take a prompt"):
        evaluate_bound(
            _tiny(), Mixed(), sampler=sampler, generator=torch.Generator(), batch_size=1
        )
    assert sampler.calls == 0


def test_a_canvas_longer_than_the_network_fails_before_sampling() -> None:
    model = _tiny()
    model.config.max_position_embeddings = 8
    sampler = Counting()
    with pytest.raises(ValueError, match="max_position_embeddings"):
        evaluate_bound(
            model,
            UnconditionalGeneration(2, 12),
            sampler=sampler,
            generator=torch.Generator(),
        )
    assert sampler.calls == 0


def test_a_generator_on_another_device_fails_before_sampling() -> None:
    sampler = Counting()
    with pytest.raises(ValueError, match="generator is on"):
        evaluate_bound(
            _tiny(),
            UnconditionalGeneration(1, 4),
            sampler=sampler,
            generator=torch.Generator(),
            device="meta",
        )
    assert sampler.calls == 0


# --- the weights hash ----------------------------------------------------------------


class _AB(torch.nn.Module):
    kept: Tensor
    scratch: Tensor

    def __init__(self, a_first: bool) -> None:
        super().__init__()
        a, b = torch.arange(3.0), torch.arange(4.0).view(2, 2)
        if a_first:
            self.a = torch.nn.Parameter(a)
            self.b = torch.nn.Parameter(b)
        else:
            self.b = torch.nn.Parameter(b)
            self.a = torch.nn.Parameter(a)
        self.register_buffer("kept", torch.zeros(2))
        self.register_buffer("scratch", torch.zeros(2), persistent=False)


def test_the_weights_hash_does_not_depend_on_registration_order() -> None:
    first, second = _AB(a_first=True), _AB(a_first=False)
    assert list(first.state_dict()) != list(second.state_dict())
    assert weights_sha256(first) == weights_sha256(second)


def test_the_weights_hash_covers_persistent_buffers_only() -> None:
    model = _AB(a_first=True)
    before = weights_sha256(model)
    model.scratch.add_(1)
    assert weights_sha256(model) == before
    model.kept.add_(1)
    assert weights_sha256(model) != before


# --- the step form through the runner ---------------------------------------------


def test_a_prompted_task_through_the_generic_loop() -> None:
    from dlmkit.samplers import StepSampler

    model = _tiny()
    puzzles, solutions = generate_sudoku(2, blanks=10, generator=torch.Generator())
    loop = StepSampler(
        MaskedAncestralSampler(LinearTimeGrid(2), final_step="argmax").scheduler_bound(
            model
        )
    )
    assert loop.supports_prompt
    result = evaluate_bound(
        model,
        SudokuInfilling(puzzles, solutions),
        sampler=loop,
        generator=torch.Generator().manual_seed(0),
        keep_tokens=True,
    )
    assert result.tokens is not None
    for puzzle, row in zip(puzzles, result.tokens, strict=True):
        assert all(ch == "0" or int(ch) == t for ch, t in zip(puzzle, row, strict=True))


def _count_predictions(monkeypatch: pytest.MonkeyPatch) -> list[BoundMethod]:
    """The models that every prediction from here on was made with, in order."""
    made: list[BoundMethod] = []
    predict = BoundMethod.predict

    def counted(self: BoundMethod, state: Any, **options: Any) -> Any:
        made.append(self)
        return predict(self, state, **options)

    monkeypatch.setattr(BoundMethod, "predict", counted)
    return made


def test_an_incompatible_scheduler_fails_before_sampling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dlmkit.samplers import StepSampler

    model, other = _tiny(), _tiny()
    # A step form bound to another model refuses this one in its check.
    loop = StepSampler(MaskedAncestralSampler(LinearTimeGrid(2)).scheduler_bound(other))
    predictions = _count_predictions(monkeypatch)
    with pytest.raises(ValueError, match="built for another model"):
        evaluate_bound(
            model,
            UnconditionalGeneration(2, 4),
            sampler=loop,
            generator=torch.Generator(),
        )
    assert predictions == []
    # The count sees the predictions of a run that does start.
    fits = StepSampler(MaskedAncestralSampler(LinearTimeGrid(2)).scheduler_bound(model))
    evaluate_bound(
        model,
        UnconditionalGeneration(2, 4),
        sampler=fits,
        generator=torch.Generator(),
    )
    assert predictions


class _NoPrompt:
    """A scheduler that declares no prompt support."""

    timesteps = torch.tensor([1.0])

    def set_timesteps(
        self, num_inference_steps: int | None = None, device: object = None
    ) -> None:
        return None

    def step(
        self, model_output: Tensor, timestep: Tensor, sample: Tensor, **_: object
    ) -> Any:
        return SamplerOutput(tokens=sample)


def test_a_scheduler_without_prompt_support_fails_before_sampling() -> None:
    from dlmkit.samplers import StepSampler

    loop = StepSampler(_NoPrompt())
    assert not loop.supports_prompt
    puzzles, solutions = generate_sudoku(1, blanks=10, generator=torch.Generator())
    with pytest.raises(IncompatibleComponentsError, match="does not take a prompt"):
        evaluate_bound(
            _tiny(),
            SudokuInfilling(puzzles, solutions),
            sampler=loop,
            generator=torch.Generator(),
        )


class _TwoLengths(GenerationTask):
    """Prefix prompts that leave 8 free positions, then one that leaves 6."""

    def examples(self) -> list[dict[str, Any]]:
        return [{"free": 8}, {"free": 8}, {"free": 6}]

    def request(self, example: Mapping[str, Any]) -> GenerationRequest:
        length = 2 + example["free"]
        mask = torch.zeros(length, dtype=torch.bool)
        mask[:2] = True
        ids = torch.ones(length, dtype=torch.long)
        return GenerationRequest(seq_len=length, prompt_ids=ids, prompt_mask=mask)

    def score(
        self, examples: Sequence[Mapping[str, Any]], tokens: Tensor
    ) -> TaskScores:
        return TaskScores(per_example=[{"x": 1.0} for _ in examples])


@pytest.mark.parametrize("form", ["sampler", "step"])
def test_a_later_batch_breaking_the_samplers_rule_fails_before_sampling(
    form: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dlmkit.samplers import LLaDASampler, StepSampler

    network = tiny_model("llada", max_sequence_length=64)
    model = llada_method(mask_token_id=MASK).bind(network)
    sampler = LLaDASampler(4, block_length=4)
    runner: Any = (
        sampler if form == "sampler" else StepSampler(sampler.scheduler_bound(model))
    )
    generator = torch.Generator().manual_seed(0)
    state = generator.get_state()
    predictions = _count_predictions(monkeypatch)
    # The first batch (8 free positions, two blocks) fits; the second (6)
    # is not a whole number of blocks of 4.
    with pytest.raises(ValueError, match="block_length"):
        evaluate_bound(model, _TwoLengths(), sampler=runner, generator=generator)
    assert predictions == []
    assert torch.equal(generator.get_state(), state)


# --- padded requests ----------------------------------------------------------------


class _Recording:
    """Wraps a sampler and records the arguments of each call."""

    def __init__(self, sampler: Any) -> None:
        self.sampler = sampler
        self.calls: list[dict[str, Any]] = []

    @property
    def supports_prompt(self) -> bool:
        return self.sampler.supports_prompt

    @property
    def supports_padding(self) -> bool:
        return self.sampler.supports_padding

    def check(self, model: Any) -> None:
        self.sampler.check(model)

    def check_canvas(self, model: Any, canvas: Any) -> None:
        self.sampler.check_canvas(model, canvas)

    def sample_bound(self, model: Any, **arguments: Any) -> Any:
        self.calls.append(arguments)
        return self.sampler.sample_bound(model, **arguments)


class _Prompts(GenerationTask):
    """Prefix prompts of different lengths, each followed by 3 free positions;
    the last example carries padding of its own."""

    PROMPTS = ([1, 2], [3, 4, 5, 6], [7, 8, 9], [9, 9, 4, 5])

    def examples(self) -> list[dict[str, Any]]:
        return [{"i": i} for i in range(len(self.PROMPTS))]

    def request(self, example: Mapping[str, Any]) -> GenerationRequest:
        prompt = self.PROMPTS[example["i"]]
        length = len(prompt) + 3
        ids = torch.tensor([*prompt, 1, 1, 1])
        mask = torch.arange(length) < len(prompt)
        if example["i"] == 3:
            # The first two positions are padding: fixed, not attended to.
            valid = torch.arange(length) >= 2
            return GenerationRequest(
                seq_len=length, prompt_ids=ids, prompt_mask=mask, attention_mask=valid
            )
        return GenerationRequest(seq_len=length, prompt_ids=ids, prompt_mask=mask)

    def score(
        self, examples: Sequence[Mapping[str, Any]], tokens: Tensor
    ) -> TaskScores:
        rows = []
        for example, row in zip(examples, tokens, strict=True):
            prompt = self.PROMPTS[example["i"]]
            assert row.shape[0] == len(prompt) + 3
            assert row[: len(prompt)].tolist() == prompt
            rows.append({"length": float(row.shape[0])})
        return TaskScores(per_example=rows)


def test_requests_with_padding_reach_the_sampler() -> None:
    model = _tiny()
    sampler = _Recording(MaskedAncestralSampler(LinearTimeGrid(2), final_step="argmax"))
    result = evaluate_bound(
        model,
        _Prompts(),
        sampler=sampler,
        generator=torch.Generator().manual_seed(0),
        keep_tokens=True,
    )
    # Without a pad token, requests of different lengths are generated apart;
    # the request with padding of its own passes its mask to the sampler, in
    # the batch of the request of its length.
    assert [call["prompt_ids"].shape[1] for call in sampler.calls] == [5, 7, 6]
    masks = [call.get("attention_mask") for call in sampler.calls]
    assert masks[0] is None and masks[2] is None and masks[1] is not None
    assert masks[1].tolist() == [
        [True] * 7,
        [False, False, True, True, True, True, True],
    ]
    assert result.conditions["padding"] == {
        "pad_token_id": None,
        "runner_padded_examples": 0,
        "task_padded_examples": 1,
    }
    assert [len(row) for row in result.tokens or []] == [5, 7, 6, 7]


def test_requests_of_different_lengths_are_padded_into_one_batch() -> None:
    model = _tiny()
    sampler = _Recording(MaskedAncestralSampler(LinearTimeGrid(2), final_step="argmax"))
    result = evaluate_bound(
        model,
        _Prompts(),
        sampler=sampler,
        generator=torch.Generator().manual_seed(0),
        keep_tokens=True,
        pad_token_id=0,
    )
    # One call: every request leaves 3 free positions; the shorter ones are
    # left-padded with the pad token to the longest (7).
    assert len(sampler.calls) == 1
    call = sampler.calls[0]
    assert call["prompt_ids"].shape == (4, 7)
    assert call["prompt_ids"][0, :2].tolist() == [0, 0]
    assert call["attention_mask"].tolist() == [
        [False, False, True, True, True, True, True],
        [True] * 7,
        [False, True, True, True, True, True, True],
        [False, False, True, True, True, True, True],
    ]
    assert result.conditions["padding"] == {
        "pad_token_id": 0,
        "runner_padded_examples": 2,
        "task_padded_examples": 1,
    }
    assert result.conditions["nfe_per_batch"] == [3]  # two steps and the argmax
    # The tokens and the scores are those of each request, without the
    # runner's padding.
    assert [len(row) for row in result.tokens or []] == [5, 7, 6, 7]
    assert [row["length"] for row in result.per_example] == [5.0, 7.0, 6.0, 7.0]


def test_a_sampler_without_prompts_is_not_given_padding() -> None:
    sampler = Counting()
    result = evaluate_bound(
        _tiny(),
        UnconditionalGeneration(2, 4),
        sampler=sampler,
        generator=torch.Generator(),
        pad_token_id=0,
    )
    assert sampler.calls == 1
    assert result.conditions["padding"]["runner_padded_examples"] == 0


def test_padding_needs_a_prompt_and_a_free_position() -> None:
    with pytest.raises(ValueError, match="needs prompt_ids"):
        GenerationRequest(seq_len=2, attention_mask=torch.tensor([False, True]))
    with pytest.raises(ValueError, match="no position"):
        GenerationRequest(
            seq_len=2,
            prompt_ids=torch.zeros(2, dtype=torch.long),
            prompt_mask=torch.tensor([True, False]),
            attention_mask=torch.tensor([True, False]),
        )
    request = GenerationRequest(
        seq_len=3,
        prompt_ids=torch.zeros(3, dtype=torch.long),
        prompt_mask=torch.tensor([False, True, False]),
        attention_mask=torch.tensor([False, True, True]),
    )
    assert request.num_free == 1


def test_a_model_scoring_task_takes_no_pad_token() -> None:
    from dlmkit.evaluation import MaskedLikelihoodBound

    with pytest.raises(ValueError, match="pad_token_id"):
        evaluate_bound(
            _tiny(),
            MaskedLikelihoodBound([[0, 1]], num_time_samples=1),
            generator=torch.Generator(),
            pad_token_id=0,
        )


class _PromptsWithoutPadding:
    """A user's sampler that takes prompts but declares no padding support
    (its sample has no attention_mask); it counts its calls."""

    supports_prompt = True

    def __init__(self) -> None:
        self.calls = 0

    def sample_bound(
        self,
        model: object,
        *,
        batch_size: int | None = None,
        seq_len: int | None = None,
        prompt_ids: Tensor | None = None,
        prompt_mask: Tensor | None = None,
        generator: torch.Generator | None = None,
        device: object = None,
    ) -> SamplerOutput:
        self.calls += 1
        assert prompt_ids is not None
        return SamplerOutput(tokens=prompt_ids.clone(), nfe=1)


def test_a_padded_batch_for_a_sampler_without_padding_fails_before_sampling() -> None:
    # The first batch (lengths 5) has no padding; the second (length 7) holds
    # the task's own padding, which this sampler cannot take.
    sampler = _PromptsWithoutPadding()
    with pytest.raises(IncompatibleComponentsError, match="padding"):
        evaluate_bound(
            _tiny(), _Prompts(), sampler=sampler, generator=torch.Generator()
        )
    assert sampler.calls == 0


def test_the_runner_pads_only_for_a_sampler_that_declares_padding() -> None:
    class Unpadded(GenerationTask):
        def examples(self) -> list[dict[str, Any]]:
            return [{"i": 0}, {"i": 1}]

        def request(self, example: Mapping[str, Any]) -> GenerationRequest:
            length = 4 + example["i"]
            mask = torch.arange(length) < 1 + example["i"]
            ids = torch.ones(length, dtype=torch.long)
            return GenerationRequest(seq_len=length, prompt_ids=ids, prompt_mask=mask)

        def score(
            self, examples: Sequence[Mapping[str, Any]], tokens: Tensor
        ) -> TaskScores:
            return TaskScores(per_example=[{"x": 1.0} for _ in examples])

    sampler = _PromptsWithoutPadding()
    result = evaluate_bound(
        _tiny(),
        Unpadded(),
        sampler=sampler,
        generator=torch.Generator(),
        pad_token_id=0,
    )
    # Grouped by length instead: two calls, nothing padded.
    assert sampler.calls == 2
    assert result.conditions["padding"]["runner_padded_examples"] == 0
