"""Tasks, their registry, the runner and its record, Sudoku and unconditional
generation, end to end with samplers."""

import json
import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import pytest
import torch
from torch import Tensor

from dlmkit.evaluation import (
    EvaluationResult,
    GenerationRequest,
    GenerationTask,
    ScorerPin,
    SudokuInfilling,
    Task,
    TaskScores,
    UnconditionalGeneration,
    evaluate_bound,
    generate_sudoku,
    generative_perplexity,
    is_solution,
    load_scorer,
    make_task,
    register_task,
    registered_tasks,
    sequence_unigram_entropy,
    task_class,
)
from dlmkit.evaluation import _tasks as task_registry
from dlmkit.methods import mdlm_method
from dlmkit.models import DDiTConfig, DDiTModel
from dlmkit.parameterizations import SUBSParameterization
from dlmkit.processes import MaskedDiffusion
from dlmkit.samplers import (
    ConfidenceUnmaskingSampler,
    MaskedAncestralSampler,
    SamplerOutput,
)
from dlmkit.schedules import LinearTimeGrid, LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState, Prediction
from tests.golden import golden

# A puzzle and its solution in the 81-digit convention (row-major, 0 empty).
SOLUTION = (
    "534678912672195348198342567859761423426853791713924856961537284287419635345286179"
)
PUZZLE = (
    "530070000600195000098000060800060003400803001700020006060000280000419005000080079"
)

# --- Sudoku --------------------------------------------------------------------


def test_the_reference_puzzle_and_solution() -> None:
    assert is_solution(PUZZLE, SOLUTION)
    assert not is_solution(PUZZLE, SOLUTION[:-2] + "97")  # breaks a row
    changed = "6" + SOLUTION[1:]  # a given changed
    assert not is_solution(PUZZLE, changed)
    assert not is_solution(PUZZLE, SOLUTION[:-1] + "?")


@pytest.mark.parametrize("seed", range(4))
def test_generated_puzzles_are_valid(seed: int) -> None:
    puzzles, solutions = generate_sudoku(
        5, blanks=30, generator=torch.Generator().manual_seed(seed)
    )
    for puzzle, solution in zip(puzzles, solutions, strict=True):
        assert is_solution(puzzle, solution)
        assert puzzle.count("0") == 30
    again = generate_sudoku(5, blanks=30, generator=torch.Generator().manual_seed(seed))
    assert again == (puzzles, solutions)


def test_the_request_fixes_the_givens() -> None:
    task = SudokuInfilling([PUZZLE], [SOLUTION])
    request = task.request(task.examples()[0])
    assert request.seq_len == 81
    assert request.prompt_mask is not None and request.prompt_ids is not None
    assert request.prompt_mask.tolist() == [ch != "0" for ch in PUZZLE]
    givens = [
        int(t)
        for t, m in zip(request.prompt_ids, request.prompt_mask, strict=True)
        if m
    ]
    assert givens == [int(ch) for ch in PUZZLE if ch != "0"]
    assert request.num_free == PUZZLE.count("0")


def test_scoring() -> None:
    task = SudokuInfilling([PUZZLE, PUZZLE], [SOLUTION, SOLUTION])
    right = torch.tensor([int(ch) for ch in SOLUTION])
    wrong = right.clone()
    blanks = [i for i, ch in enumerate(PUZZLE) if ch == "0"]
    wrong[blanks[0]], wrong[blanks[1]] = right[blanks[1]], right[blanks[0]]
    scores = task.score(task.examples(), torch.stack([right, wrong]))
    first, second = scores.per_example
    assert first == {"solved": 1.0, "exact_match": 1.0, "cell_accuracy": 1.0}
    assert second["solved"] == 0.0 and second["exact_match"] == 0.0
    assert second["cell_accuracy"] == pytest.approx(1 - 2 / len(blanks))
    assert task.aggregate([scores])["solved"] == 0.5


def test_other_digit_tokens() -> None:
    ids = [20 + d for d in range(9)]
    task = SudokuInfilling([PUZZLE], [SOLUTION], digit_token_ids=ids)
    tokens = torch.tensor([[20 + int(ch) - 1 for ch in SOLUTION]])
    assert task.score(task.examples(), tokens).per_example[0]["solved"] == 1.0
    tokens[0, 3] = 0  # not a digit
    assert task.score(task.examples(), tokens).per_example[0]["solved"] == 0.0


@pytest.mark.parametrize(
    ("args", "kwargs", "error"),
    [
        (([PUZZLE[:-1]],), {}, ValueError),
        (([SOLUTION],), {}, ValueError),  # no empty cell
        (([PUZZLE], [PUZZLE]), {}, ValueError),  # a solution with zeros
        (([PUZZLE], ["1" * 81]), {}, ValueError),  # does not solve it
        (([PUZZLE], [SOLUTION, SOLUTION]), {}, ValueError),
        (([PUZZLE],), {"digit_token_ids": [1] * 9}, ValueError),
        ((PUZZLE,), {}, TypeError),
    ],
)
def test_invalid_sudoku_tasks(
    args: tuple, kwargs: dict, error: type[Exception]
) -> None:
    with pytest.raises(error):
        SudokuInfilling(*args, **kwargs)


def test_from_a_table() -> None:
    task = SudokuInfilling.from_dataset(
        {"quizzes": [PUZZLE, PUZZLE], "solutions": [SOLUTION, SOLUTION]}, limit=1
    )
    assert len(task.examples()) == 1
    assert task.config()["with_solutions"] is True


def test_from_chosen_rows_of_a_table() -> None:
    other = "0" * 80 + SOLUTION[-1]
    table = {
        "question": [other.replace("0", "."), PUZZLE.replace("0", "."), PUZZLE],
        "answer": [SOLUTION, SOLUTION, SOLUTION],
    }
    task = SudokuInfilling.from_dataset(
        table,
        puzzle_column="question",
        solution_column="answer",
        rows=[2, 1],
        blank=".",
    )
    assert [e["puzzle"] for e in task.examples()] == [PUZZLE, PUZZLE]
    data = task.provenance()
    assert data["num_selected_rows"] == 2
    assert len(data["selected_rows_sha256"]) == 64
    again = SudokuInfilling.from_dataset(
        table,
        puzzle_column="question",
        solution_column="answer",
        rows=[1, 2],
        blank=".",
    )
    assert again.provenance()["selected_rows_sha256"] != data["selected_rows_sha256"]


class Solver:
    """A stand-in model whose prediction puts all its mass on the solution
    consistent with the visible cells (one of a known list), so that a
    sampler that supports prompts returns that solution."""

    def __init__(self, solutions: Sequence[str]) -> None:
        self.solutions = [torch.tensor([int(c) for c in s]) for s in solutions]
        self.process = MaskedDiffusion(LogLinearInterpolatingSchedule(), 10)
        self.parameterization = SUBSParameterization()
        self.representation = None
        self.calls = 0

    def predict(self, state: DiffusionState) -> Prediction:
        self.calls += 1
        rows = []
        for x in state.x:
            visible = x != 10
            match = [s for s in self.solutions if torch.equal(s[visible], x[visible])]
            assert len(match) == 1
            rows.append(torch.nn.functional.one_hot(match[0], 11).float())
        logits = torch.stack(rows).log()
        return Prediction(log_probs=torch.log_softmax(logits, dim=-1))


@pytest.mark.parametrize(
    "sampler",
    [
        MaskedAncestralSampler(LinearTimeGrid(6), final_step="argmax"),
        ConfidenceUnmaskingSampler(num_steps=5),
    ],
    ids=["ancestral", "confidence"],
)
def test_sudoku_end_to_end_with_a_solving_stand_in(sampler: Any) -> None:
    puzzles, solutions = generate_sudoku(
        5, blanks=40, generator=torch.Generator().manual_seed(0)
    )
    puzzles.append(PUZZLE)
    solutions.append(SOLUTION)
    task = SudokuInfilling(puzzles, solutions)
    model = Solver(solutions)
    result = evaluate_bound(
        model,
        task,
        sampler=sampler,
        generator=torch.Generator().manual_seed(0),
        batch_size=4,
        keep_tokens=True,
    )
    assert result.metrics == {"solved": 1.0, "exact_match": 1.0, "cell_accuracy": 1.0}
    assert result.tokens is not None
    assert ["".join(map(str, row)) for row in result.tokens] == solutions
    conditions = result.conditions
    assert conditions["nfe"] == sum(conditions["nfe_per_batch"])
    assert conditions["sampler"]["config"]["type"] in (
        "masked_ancestral",
        "confidence_unmasking",
    )
    json.loads(result.to_json())


def test_sudoku_end_to_end_with_a_tiny_model() -> None:
    # The plumbing with a real model and sampler: the grids are poor, but the
    # givens stay fixed and every metric is computed.
    torch.manual_seed(0)
    network = DDiTModel(
        DDiTConfig(vocab_size=11, hidden_size=16, num_layers=1, num_heads=2, cond_dim=8)
    )
    model = mdlm_method(mask_token_id=10).bind(network)
    puzzles, solutions = generate_sudoku(
        3, blanks=20, generator=torch.Generator().manual_seed(1)
    )
    task = make_task("sudoku_infilling", puzzles=puzzles, solutions=solutions)
    result = evaluate_bound(
        model,
        task,
        sampler=MaskedAncestralSampler(LinearTimeGrid(4), final_step="argmax"),
        generator=torch.Generator().manual_seed(2),
        keep_tokens=True,
    )
    assert set(result.metrics) == {"solved", "exact_match", "cell_accuracy"}
    assert result.tokens is not None
    for puzzle, row in zip(puzzles, result.tokens, strict=True):
        assert all(ch == "0" or int(ch) == t for ch, t in zip(puzzle, row, strict=True))
    assert result.conditions["nfe"] == 5
    assert result.conditions["model"]["class"].endswith(".DDiTModel")
    assert len(result.conditions["model"]["config_sha256"]) == 64
    assert result.conditions["generator"]["initial_seed"] == 2
    again = evaluate_bound(
        model,
        task,
        sampler=MaskedAncestralSampler(LinearTimeGrid(4), final_step="argmax"),
        generator=torch.Generator().manual_seed(2),
        keep_tokens=True,
    )
    assert again.tokens == result.tokens


# --- the registry ----------------------------------------------------------------


def test_the_built_in_tasks_are_registered() -> None:
    assert {"sudoku_infilling", "unconditional_generation"} <= set(registered_tasks())
    assert task_class("sudoku_infilling") is SudokuInfilling
    assert task_class("unconditional_generation") is UnconditionalGeneration
    with pytest.raises(ValueError, match="no task"):
        task_class("no_such_task")
    with pytest.raises(ValueError, match="no task"):
        make_task("no_such_task")


class Echo(GenerationTask):
    """A user's task: generate free sequences and score their first token."""

    def __init__(self, count: int = 3) -> None:
        self.count = count

    def examples(self) -> list[dict[str, Any]]:
        return [{"index": i} for i in range(self.count)]

    def request(self, example: Mapping[str, Any]) -> GenerationRequest:
        return GenerationRequest(seq_len=4)

    def score(
        self, examples: Sequence[Mapping[str, Any]], tokens: Tensor
    ) -> TaskScores:
        return TaskScores(per_example=[{"first": float(row[0])} for row in tokens])


def test_a_redefined_task_class_replaces_its_registration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Registrations made here are undone after the test.
    monkeypatch.setattr(task_registry, "_TASKS", dict(task_registry._TASKS))
    monkeypatch.setattr(task_registry, "_NAMES", dict(task_registry._NAMES))

    # Re-running a notebook cell defines a new class with the same module and
    # qualified name; it takes the name over, as in the component registry.
    def define() -> type[Task]:
        namespace: dict[str, object] = {"__name__": "__main__", "Echo": Echo}
        exec(
            "from dlmkit.evaluation import register_task\n"
            "@register_task('test_redefined_echo')\n"
            "class RedefinedEcho(Echo):\n"
            "    pass\n",
            namespace,
        )
        cls = namespace["RedefinedEcho"]
        assert isinstance(cls, type) and issubclass(cls, Task)
        return cls

    first, second = define(), define()

    assert task_class("test_redefined_echo") is second
    assert second.name == "test_redefined_echo"
    # A different class still cannot take the name.
    with pytest.raises(ValueError, match="taken"):
        register_task("test_redefined_echo")(type("Other", (Echo,), {}))
    # One name per class holds for the new definition.
    with pytest.raises(ValueError, match="already registered as"):
        register_task("test_redefined_echo_alias")(second)
    assert first is not second


def test_a_users_task_is_registered_and_run() -> None:
    register_task("test_echo")(Echo)
    assert task_class("test_echo") is Echo
    assert make_task("test_echo", count=2).name == "test_echo"
    register_task("test_echo")(Echo)  # the same class again is fine
    with pytest.raises(ValueError, match="taken"):
        register_task("test_echo")(type("Other", (Echo,), {}))
    with pytest.raises(ValueError, match="reserved"):
        register_task("sudoku_infilling")(type("Mine", (Echo,), {}))
    with pytest.raises(TypeError):
        register_task("test_not_a_task")(object)  # ty: ignore[invalid-argument-type]  # the refused case
    # One class, one name: a second name is refused and the first one kept,
    # as in the component registry.
    with pytest.raises(ValueError, match="already registered as 'test_echo'"):
        register_task("test_echo_alias")(Echo)
    assert Echo.name == "test_echo"
    assert "test_echo_alias" not in registered_tasks()
    with pytest.raises(ValueError, match="no task"):
        task_class("test_echo_alias")

    model = Solver([])  # never called

    class Uniform:
        """Samples without a model, for the registry test only."""

        def sample_bound(
            self,
            model: object,
            *,
            batch_size: int | None = None,
            seq_len: int | None = None,
            **_: object,
        ) -> SamplerOutput:
            assert batch_size is not None and seq_len is not None
            tokens = torch.arange(batch_size * seq_len).view(batch_size, seq_len)
            return SamplerOutput(tokens=tokens, nfe=1)

    result = evaluate_bound(
        model, make_task("test_echo"), sampler=Uniform(), generator=torch.Generator()
    )
    assert result.metrics == {"first": 4.0}  # rows start at 0, 4, 8
    assert result.conditions["sampler"]["class"].endswith(".Uniform")
    # Not registered: no configuration, the exception's type, and no repr.
    assert result.conditions["sampler"]["config"] is None
    assert result.conditions["sampler"]["unavailable"] == "ComponentConfigError"
    assert set(result.conditions["sampler"]) == {"class", "config", "unavailable"}
    assert result.conditions["task"]["name"] == "test_echo"


@pytest.mark.parametrize("name", ["", None, 3])
def test_an_invalid_task_name_is_a_type_error(name: object) -> None:
    # The convention of the component registry for the same mistake.
    with pytest.raises(TypeError, match="non-empty str"):
        register_task(name)  # ty: ignore[invalid-argument-type]  # the refused case
    from dlmkit.registry import register

    with pytest.raises(TypeError, match="non-empty str"):
        register(name)  # ty: ignore[invalid-argument-type]  # the refused case


def test_a_subclass_of_a_registered_task_has_its_own_name() -> None:
    base = register_task("test_echo_base")(type("Base", (Echo,), {}))
    sub = register_task("test_echo_sub")(type("Sub", (base,), {}))
    assert (base.name, sub.name) == ("test_echo_base", "test_echo_sub")
    assert task_class("test_echo_base") is base
    assert task_class("test_echo_sub") is sub


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"seq_len": 0}, "positive"),
        ({"seq_len": 2, "prompt_ids": torch.zeros(2)}, "both"),
        (
            {
                "seq_len": 2,
                "prompt_ids": torch.zeros(3),
                "prompt_mask": torch.zeros(3, dtype=torch.bool),
            },
            "shape",
        ),
        (
            {"seq_len": 2, "prompt_ids": torch.zeros(2), "prompt_mask": torch.zeros(2)},
            "boolean",
        ),
        (
            {
                "seq_len": 2,
                "prompt_ids": torch.zeros(2),
                "prompt_mask": torch.ones(2, dtype=torch.bool),
            },
            "no position",
        ),
    ],
)
def test_invalid_requests(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        GenerationRequest(**kwargs)


def test_the_record_is_json() -> None:
    result = EvaluationResult(
        task="t",
        metrics={"a": 1.0, "b": math.nan, "c": math.inf},
        per_example=[{"a": 1.0}],
        conditions={"x": 1},
    )
    record = json.loads(result.to_json())
    assert record["metrics"] == {"a": 1.0, "b": "nan", "c": "inf"}


def test_batch_size_must_be_positive() -> None:
    with pytest.raises(ValueError, match="batch_size"):
        evaluate_bound(Solver([]), Echo(), generator=torch.Generator(), batch_size=0)


# --- unconditional generation -------------------------------------------------------


def _tiny_scorer() -> Any:
    recorded = golden.load_evaluation("tiny")
    files = {
        n: (int(e[0]), str(e[1])) for n, e in recorded.values["scorer_files"].items()
    }
    pin = ScorerPin(
        repository="test/tiny-gpt2",
        revision="0123456789abcdef0123456789abcdef01234567",
        files=files,
    )
    return load_scorer(pin, golden.EVALUATION / "scorer")


ALPHABET = "abcdefgh"


def _decode(ids: list[int]) -> str:
    return "".join(ALPHABET[i % len(ALPHABET)] for i in ids)


@pytest.mark.parametrize("reduction", ["tokens", "samples"])
def test_unconditional_generation_with_the_tiny_scorer(
    reduction: Literal["tokens", "samples"],
) -> None:
    torch.manual_seed(0)
    network = DDiTModel(
        DDiTConfig(vocab_size=9, hidden_size=16, num_layers=1, num_heads=2, cond_dim=8)
    )
    model = mdlm_method(mask_token_id=8).bind(network)
    scorer = _tiny_scorer()
    task = UnconditionalGeneration(
        5,
        12,
        decode=_decode,
        scorer=scorer,
        reduction=reduction,
        max_length=16,
        decoding="letters a-h by id modulo 8",
    )
    result = evaluate_bound(
        model,
        task,
        sampler=MaskedAncestralSampler(LinearTimeGrid(3), final_step="argmax"),
        generator=torch.Generator().manual_seed(0),
        batch_size=2,
        keep_tokens=True,
    )
    assert result.tokens is not None
    texts = [_decode(row) for row in result.tokens]
    expected = generative_perplexity(
        scorer,
        texts,
        eos_targets="exclude",
        reduction=reduction,
        max_length=16,
    )
    assert expected.truncated_texts == 0 and expected.dropped_tokens == 0
    assert result.metrics["generative_perplexity"] == pytest.approx(
        expected.perplexity, rel=1e-12
    )
    assert result.metrics["truncated_texts"] == 0.0
    assert result.metrics["dropped_tokens"] == 0.0
    arguments = result.conditions["task"]["arguments"]
    assert arguments["decoding"] == "letters a-h by id modulo 8"
    assert arguments["truncation"] == "error"
    entropy = sequence_unigram_entropy(torch.tensor(result.tokens)).mean()
    assert result.metrics["entropy"] == pytest.approx(float(entropy), rel=1e-12)
    assert result.metrics["samples_without_targets"] == 0.0
    assert result.metrics["scored_tokens"] == 5 * 11
    assert (
        result.conditions["task"]["arguments"]["scorer"]["repository"]
        == "test/tiny-gpt2"
    )
    assert result.conditions["nfe_per_batch"] == [4, 4, 4]
    json.loads(result.to_json())


def test_unconditional_generation_without_a_scorer() -> None:
    task = UnconditionalGeneration(2, 4)
    scores = task.score(task.examples(), torch.tensor([[1, 1, 2, 2], [3, 3, 3, 3]]))
    assert task.aggregate([scores]) == {"entropy": pytest.approx(math.log(2) / 2)}
    with pytest.raises(ValueError, match="decode"):
        UnconditionalGeneration(2, 4, scorer=object())
    with pytest.raises(ValueError, match="decoding"):
        UnconditionalGeneration(2, 4, scorer=object(), decode=_decode)
    with pytest.raises(ValueError, match="truncation"):
        UnconditionalGeneration(2, 4, truncation="drop")  # ty: ignore[invalid-argument-type]  # the refused value


def _long_texts_task(truncation: Literal["error", "allow"]) -> UnconditionalGeneration:
    # 20 tokens decode to 20 characters, more than the tiny scorer's 16.
    return UnconditionalGeneration(
        2,
        20,
        decode=_decode,
        scorer=_tiny_scorer(),
        max_length=16,
        decoding="letters a-h by id modulo 8",
        truncation=truncation,
    )


def test_truncated_texts_are_an_error_by_default() -> None:
    task = _long_texts_task("error")
    with pytest.raises(ValueError, match="truncation='allow'"):
        task.score(task.examples(), torch.zeros(2, 20, dtype=torch.long))


def test_allowed_truncation_is_counted() -> None:
    task = _long_texts_task("allow")
    scores = task.score(task.examples(), torch.zeros(2, 20, dtype=torch.long))
    metrics = task.aggregate([scores])
    assert metrics["truncated_texts"] == 2.0
    assert metrics["dropped_tokens"] == 8.0
    texts = ["a" * 20, "a" * 20]
    with pytest.raises(ValueError, match="max_length=16"):
        generative_perplexity(
            task.scorer, texts, eos_targets="exclude", reduction="tokens", max_length=16
        )
    allowed = generative_perplexity(
        task.scorer,
        texts,
        eos_targets="exclude",
        reduction="tokens",
        max_length=16,
        truncation="allow",
    )
    assert (allowed.truncated_texts, allowed.dropped_tokens) == (2, 8)
    assert allowed.scored_tokens == 30


# --- Generative perplexity: non-finite values ------------------------------------


def _scored_task(
    reduction: Literal["tokens", "samples"], scorer: Any = None
) -> UnconditionalGeneration:
    return UnconditionalGeneration(
        2,
        12,
        decode=_decode,
        scorer=object() if scorer is None else scorer,
        reduction=reduction,
        max_length=16,
        decoding="letters a-h by id modulo 8",
    )


def _aggregate_perplexity(
    reduction: Literal["tokens", "samples"],
    nll_sums: Sequence[float],
    counts: Sequence[float],
) -> float:
    rows = [
        {"entropy": 0.0, "nll_sum": nll, "scored_tokens": count, "dropped_tokens": 0.0}
        for nll, count in zip(nll_sums, counts, strict=True)
    ]
    metrics = _scored_task(reduction).aggregate([TaskScores(per_example=rows)])
    return metrics["generative_perplexity"]


def _same_float(actual: float, expected: float) -> bool:
    return actual == expected or (math.isnan(actual) and math.isnan(expected))


# Per-sample negative log-likelihood sums and scored-target counts whose
# perplexity is finite in both reductions, with the token and the sample
# perplexity. The constants are the values the task computed before the
# sample mean was moved into a helper shared with perplexity_from_nll, so a
# regression in that helper does not pass unnoticed. In the last pair exp(710)
# alone overflows, but the sample mean exp(710) / 2 does not.
_FINITE_CASES = [
    ([3.0, 5.0], [2.0, 3.0], "0x1.3cfe7bb5b37ecp+2", "0x1.38d6759876ae8p+2"),
    (
        [1419.0, 1419.0],
        [2.0, 2.0],
        "0x1.81e9b4b52d0c9p+1023",
        "0x1.81e9b4b52d0c9p+1023",
    ),
    ([710.0, 0.0], [1.0, 1.0], "0x1.1d613bf0a8036p+512", "0x1.3e21a4645092dp+1023"),
]


@pytest.mark.parametrize(("nll_sums", "counts", "tokens", "samples"), _FINITE_CASES)
def test_a_finite_generative_perplexity_is_computed_as_before(
    nll_sums: list[float], counts: list[float], tokens: str, samples: str
) -> None:
    assert _aggregate_perplexity("tokens", nll_sums, counts) == float.fromhex(tokens)
    assert _aggregate_perplexity("samples", nll_sums, counts) == float.fromhex(samples)


# Per-sample sums and counts whose perplexity is not finite, with the value
# the task reports for both reductions: inf where the exponential overflows or
# a sum is inf, nan where a sum is nan.
_NON_FINITE_CASES = [
    ([1420.0, 1420.0], [2.0, 2.0], math.inf),
    ([1e6, 0.0], [1.0, 1.0], math.inf),
    ([math.inf, 1.0], [1.0, 1.0], math.inf),
    ([math.nan, 1.0], [1.0, 1.0], math.nan),
    ([math.inf, math.nan], [1.0, 1.0], math.nan),
]


@pytest.mark.parametrize("reduction", ["tokens", "samples"])
@pytest.mark.parametrize(("nll_sums", "counts", "expected"), _NON_FINITE_CASES)
def test_a_non_finite_generative_perplexity_is_reported_not_raised(
    reduction: Literal["tokens", "samples"],
    nll_sums: list[float],
    counts: list[float],
    expected: float,
) -> None:
    actual = _aggregate_perplexity(reduction, nll_sums, counts)
    assert _same_float(actual, expected)


def _overflowing_scorer() -> Any:
    # Scaling the final layer norm scales the logits: the targets that are not
    # the most likely get negative log-likelihoods of about 4e4 nats, far
    # beyond the about 709.78 at which exp overflows a float64.
    scorer = _tiny_scorer()
    with torch.no_grad():
        scorer.model.transformer.ln_f.weight.mul_(1e4)
        scorer.model.transformer.ln_f.bias.mul_(1e4)
    return scorer


@pytest.mark.parametrize("reduction", ["tokens", "samples"])
def test_an_overflowing_generative_perplexity_is_inf_in_the_task_only(
    reduction: Literal["tokens", "samples"],
) -> None:
    scorer = _overflowing_scorer()
    tokens = torch.tensor([list(range(12)), [1, 3, 5, 7, 0, 2, 4, 6, 1, 1, 2, 2]])
    task = _scored_task(reduction, scorer)
    metrics = task.aggregate([task.score(task.examples(), tokens)])
    assert metrics["generative_perplexity"] == math.inf
    assert metrics["scored_tokens"] == 22.0
    # The standalone function keeps refusing a non-finite result.
    texts = [_decode(row) for row in tokens.tolist()]
    with pytest.raises(ValueError, match="overflows"):
        generative_perplexity(
            scorer, texts, eos_targets="exclude", reduction=reduction, max_length=16
        )
