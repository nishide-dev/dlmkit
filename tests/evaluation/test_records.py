"""What an evaluation record identifies: the model, the data, the random
state, and how it is written as JSON; the checks made before sampling."""

import json
import math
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
    evaluate,
    generate_sudoku,
)
from dlmkit.evaluation._records import (
    generator_state_sha256,
    json_sha256,
    to_json_value,
    weights_sha256,
)
from dlmkit.evaluation._runner import EvaluationResult, model_identity
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models import DiffusionLMModel, mdlm_config
from dlmkit.samplers import MaskedAncestralSampler, SamplerOutput
from dlmkit.schedules import LinearTimeGrid


def _tiny(seed: int = 0) -> DiffusionLMModel:
    torch.manual_seed(seed)
    return DiffusionLMModel(
        mdlm_config(
            vocab_size=11, hidden_size=16, num_layers=1, num_heads=2, cond_dim=8
        )
    )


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
    assert weights_sha256(first) == weights_sha256(_tiny(0))
    assert weights_sha256(first) != weights_sha256(second)
    plain = model_identity(first)
    assert plain["weights_sha256"] is None
    assert plain["config_sha256"] == model_identity(second)["config_sha256"]
    hashed = model_identity(first, hash_weights=True)
    assert hashed["weights_sha256"] == weights_sha256(first)
    assert "name_or_path" in plain and plain["commit_hash"] is None


def test_the_commit_of_a_loaded_model_is_recorded() -> None:
    model = _tiny()
    model.config._commit_hash = "0123456789abcdef0123456789abcdef01234567"
    model.config.name_or_path = "org/model"
    identity = model_identity(model)
    assert identity["commit_hash"] == "0123456789abcdef0123456789abcdef01234567"
    assert identity["name_or_path"] == "org/model"


def _run_sudoku(task: SudokuInfilling, **kwargs: Any) -> Any:
    return evaluate(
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
    assert conditions["model"]["weights_sha256"] == weights_sha256(_tiny())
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

    def sample(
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
        evaluate(
            _tiny(), Mixed(), sampler=sampler, generator=torch.Generator(), batch_size=1
        )
    assert sampler.calls == 0


def test_a_canvas_longer_than_the_network_fails_before_sampling() -> None:
    model = _tiny()
    model.network.config.max_position_embeddings = 8
    sampler = Counting()
    with pytest.raises(ValueError, match="max_position_embeddings"):
        evaluate(
            model,
            UnconditionalGeneration(2, 12),
            sampler=sampler,
            generator=torch.Generator(),
        )
    assert sampler.calls == 0


def test_a_generator_on_another_device_fails_before_sampling() -> None:
    sampler = Counting()
    with pytest.raises(ValueError, match="generator is on"):
        evaluate(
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
        MaskedAncestralSampler(LinearTimeGrid(2), final_step="argmax").scheduler(model)
    )
    assert loop.supports_prompt
    result = evaluate(
        model,
        SudokuInfilling(puzzles, solutions),
        sampler=loop,
        generator=torch.Generator().manual_seed(0),
        keep_tokens=True,
    )
    assert result.tokens is not None
    for puzzle, row in zip(puzzles, result.tokens, strict=True):
        assert all(ch == "0" or int(ch) == t for ch, t in zip(puzzle, row, strict=True))


class _Counted(DiffusionLMModel):
    """Counts the predictions it makes."""

    calls = 0

    def predict(self, state: Any) -> Any:
        type(self).calls += 1
        return super().predict(state)


def test_an_incompatible_scheduler_fails_before_sampling() -> None:
    from dlmkit.samplers import StepSampler

    torch.manual_seed(0)
    config = mdlm_config(
        vocab_size=11, hidden_size=16, num_layers=1, num_heads=2, cond_dim=8
    )
    model = _Counted(config)
    other = _tiny()
    # A step form bound to another model refuses this one in its check.
    loop = StepSampler(MaskedAncestralSampler(LinearTimeGrid(2)).scheduler(other))
    _Counted.calls = 0
    with pytest.raises(ValueError, match="built for another model"):
        evaluate(
            model,
            UnconditionalGeneration(2, 4),
            sampler=loop,
            generator=torch.Generator(),
        )
    assert _Counted.calls == 0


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
        evaluate(
            _tiny(),
            SudokuInfilling(puzzles, solutions),
            sampler=loop,
            generator=torch.Generator(),
        )
