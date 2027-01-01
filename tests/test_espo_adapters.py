"""The comparison with ESPO's published accuracies
(experiments/espo_adapters/): its prompts, its reading of a Countdown answer,
its choice of problems and its rule, on literal values. CPU only; nothing
published is read. The committed judgement is of the registered configuration,
and the figures of the pages are its own; with the records (marker
``experiment_records``) it is the one that the script gives for them."""

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from experiment_records import manifest, records

from dlmkit.evaluation.tasks.prompted import sha256_text

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "espo_adapters"
CONFIG = json.loads((EXPERIMENT / "config.json").read_text())
RULE = CONFIG["rule"]
PAGE = EXPERIMENT.parents[1] / "docs" / "validation" / "published-numbers.md"
COMMIT = "d548dae40b2c735f4400ff612e615934ba756892"


@pytest.fixture(scope="module")
def run() -> Any:
    spec = importlib.util.spec_from_file_location(
        "espo_adapters_run", EXPERIMENT / "run.py"
    )
    assert spec is not None and spec.loader is not None
    module: ModuleType = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _Tokenizer:
    """The user's message, framed; nothing is encoded."""

    def apply_chat_template(self, conversation: Any, /, **kwargs: Any) -> str:
        assert kwargs == {"add_generation_prompt": True, "tokenize": False}
        (message,) = conversation
        assert message["role"] == "user"
        return f"[{message['content']}]"

    def encode(self, text: str, /, **kwargs: Any) -> list[int]:
        raise NotImplementedError

    def decode(self, token_ids: Any, /, **kwargs: Any) -> str:
        raise NotImplementedError


# --- the prompts and the answers --------------------------------------------------


def test_the_prompts_are_the_registered_ones(run: Any) -> None:
    task = run.tasks.EspoCountdown(
        [([30, 100, 93], 23)], tokenizer=_Tokenizer(), gen_length=128
    )
    (example,) = task.examples()
    assert task.prompt_text(example) == (
        "[\nRespond in the following format:\n<reasoning>\n...\n</reasoning>\n"
        "<answer>\n...\n</answer>\n\nUsing only the numbers [30, 100, 93], create an "
        "arithmetic expression that evaluates to exactly 23. You must use all numbers "
        "from the list, and each number must be used exactly once. You may use the "
        "operations +, -, *, and / as needed. After reasoning, provide only your final "
        "expression inside <answer></answer> tags without including an equals sign or "
        "the target number. For example, if the numbers are [2, 3, 4] and the target "
        "is 5, a valid answer is: <answer>\n2*4-3\n</answer>]<reasoning>"
    )
    # The hash of ESPO's instruction for Sudoku.
    assert sha256_text(run.tasks.SUDOKU_PROMPT) == (
        "a6198f5d80263b2927b1053b19892a04bf4dcb24c4c9ba1f3ca7995dd8d2b9e4"
    )


@pytest.mark.parametrize(
    ("text", "expression"),
    [
        ("so\n</reasoning>\n<answer>\n2*4-3\n</answer><|eot_id|>", "2*4-3"),
        ("<answer>1+2</answer> <answer>3</answer>", "1+2"),
        ("\\boxed{1+2} <answer>9</answer>", "1+2"),
        ("\\boxed 7+1$ <answer>9</answer>", "7+1"),
        ("\\boxed{1+2 <answer>9</answer>", "9"),
        ("\\fbox{3} <answer>9</answer>", "9"),
        ("<answer>2 \\times 3 \\div 1 = 6</answer>", "2 * 3 / 1"),
        ("no tags 5+6", "no tags 5+6"),
        ("5+6 = 11", "5+6"),
    ],
)
def test_the_expression_an_answer_gives(run: Any, text: str, expression: str) -> None:
    assert run.tasks.countdown_expression(text) == expression


def test_a_countdown_answer_is_scored_from_its_tags(run: Any) -> None:
    task = run.tasks.EspoCountdown(
        [([2, 3, 4], 5)], tokenizer=_Tokenizer(), gen_length=128
    )
    (example,) = task.examples()
    right = task.score_answer(example, "x <answer>\n2*4-3\n</answer>")
    assert right == {"correct": 1.0, "uses_numbers": 1.0}
    wrong = task.score_answer(example, "x <answer>\n2+4-3\n</answer>")
    assert wrong == {"correct": 0.0, "uses_numbers": 1.0}


def test_the_pilot_problems_are_not_registered_ones(run: Any) -> None:
    taken, others = run.tasks.sudoku_split(500)
    assert len(set(taken)) == 256 and taken[:4] == [361, 73, 374, 155]
    assert sorted(taken + others) == list(range(500))
    first = run.tasks.pilot_countdown(1, set())[0]
    tested = {(tuple(sorted(first[0])), first[1])}
    assert first not in run.tasks.pilot_countdown(4, tested)


# --- the rule ---------------------------------------------------------------------


def test_the_margins_are_the_stated_ones(run: Any) -> None:
    margins = {
        task: [round(run.rule.margin(p, RULE), 2) for p in published.values()]
        for task, published in RULE["published_percent"].items()
    }
    assert margins == {"countdown": [4.75, 4.71, 4.96], "sudoku": [3.19, 4.41, 4.85]}


@pytest.mark.parametrize(
    ("right", "outcome"),
    [(196, "differs"), (197, "agrees"), (221, "agrees"), (222, "differs")],
)
def test_a_cell_agrees_within_the_margin(run: Any, right: int, outcome: str) -> None:
    # 81.6 +- 4.75: 197 to 221 of 256.
    adapter = [1.0] * right + [0.0] * (256 - right)
    result = run.rule.cell(81.6, adapter, [0.0] * 256, RULE)
    assert result["outcome"] == outcome


def test_without_a_gain_there_is_no_conclusion(run: Any) -> None:
    scores = [1.0] * 209 + [0.0] * 47
    result = run.rule.cell(81.6, scores, scores, RULE)
    assert (result["outcome"], result["gain"]) == ("no conclusion", 0.0)
    with pytest.raises(ValueError, match="number of problems"):
        run.rule.cell(81.6, scores[:-1], scores[:-1], RULE)


def test_the_verdict_needs_every_cell(run: Any) -> None:
    def verdict(*outcomes: str) -> str:
        return run.rule.verdict(
            {str(i): {"outcome": o} for i, o in enumerate(outcomes)}
        )

    assert verdict("agrees", "agrees") == "agrees"
    assert verdict("agrees", "no conclusion") == "no conclusion"
    assert verdict("agrees", "no conclusion", "differs") == "differs"


def test_the_sudoku_score_is_the_share_of_cells(run: Any) -> None:
    rows = [
        {"correct_cells": 8.0, "empty_cells": 8.0},
        {"correct_cells": 2.0, "empty_cells": 8.0},
    ]
    assert run.rule.example_scores("sudoku", rows) == [1.0, 0.25]
    with pytest.raises(ValueError, match="different numbers"):
        run.rule.example_scores("sudoku", [*rows, {**rows[0], "empty_cells": 7.0}])


# --- the judgement ----------------------------------------------------------------


def _records(run: Any, directory: Path) -> None:
    for task in run.TASKS:
        for length in CONFIG["lengths"]:
            for model in run.MODELS:
                hit = round(2.56 * RULE["published_percent"][task][str(length)])
                good = [i < (hit if model == "adapter" else 20) for i in range(256)]
                rows = [
                    {"correct": float(g)}
                    if task == "countdown"
                    else {"correct_cells": 8.0 * g, "empty_cells": 8.0}
                    for g in good
                ]
                record = {
                    "task": task,
                    "model": model,
                    "length": length,
                    "pilot": 0,
                    "commit": "c",
                    "config_sha256": run.sha256(EXPERIMENT / "config.json"),
                    "environment": {"gpu": "g"},
                    "examples": [task],
                    "metrics": {},
                    "conditions": {"environment": {"torch": "t"}},
                    "per_example": rows,
                }
                path = directory / run.record_name(task, model, length)
                path.write_text(json.dumps(record))


def test_the_judgement_reads_the_twelve_records(run: Any, tmp_path: Path) -> None:
    _records(run, tmp_path)
    result = run.judgement(tmp_path)
    assert result["verdict"] == "agrees" and len(result["cells"]) == 6
    assert result["cells"]["countdown-128"]["adapter"] == pytest.approx(100 * 209 / 256)
    path = tmp_path / "sudoku-base-512.json"
    record = json.loads(path.read_text())
    for change, message in (
        ({"commit": "d"}, "one commit"),
        ({"pilot": 4}, "not the record"),
        ({"examples": ["other"]}, "problems differ"),
    ):
        path.write_text(json.dumps(record | change))
        with pytest.raises(ValueError, match=message):
            run.judgement(tmp_path)


# --- the committed result ---------------------------------------------------------


@pytest.fixture(scope="module")
def committed() -> dict[str, Any]:
    return json.loads((EXPERIMENT / "results" / "judgement.json").read_text())


def test_the_committed_judgement_is_of_the_registration(
    run: Any, committed: dict[str, Any]
) -> None:
    listed = manifest(EXPERIMENT, "results")
    assert listed["code_commit"] == committed["commit"] == COMMIT
    assert committed["config_sha256"] == run.sha256(EXPERIMENT / "config.json")
    names = {f["path"] for f in listed["files"]}
    for task in run.TASKS:
        for length in CONFIG["lengths"]:
            for model in run.MODELS:
                assert f"outputs/{run.record_name(task, model, length)}" in names
    assert committed["verdict"] == run.rule.verdict(committed["cells"]) == "agrees"


def test_the_pages_give_the_judgements_figures(committed: dict[str, Any]) -> None:
    for page in (EXPERIMENT / "README.md", PAGE):
        lines = page.read_text().splitlines()
        for name, cell in committed["cells"].items():
            task, length = name.split("-")
            row = (
                f"| {task.capitalize()} | {length} | {cell['base']:.2f} % "
                f"| {cell['adapter']:.2f} % | {cell['published']} % "
                f"| {cell['difference']:+.2f} | {cell['margin']:.2f} "
                f"| {cell['outcome']} |"
            )
            assert lines.count(row) == 1, (page.name, row)


@pytest.mark.experiment_records
def test_the_judgement_is_the_records(run: Any, committed: dict[str, Any]) -> None:
    directory = records(EXPERIMENT, "results") / "outputs"
    assert run.judgement(directory) == committed


# --- the analysis after the run -----------------------------------------------------


@pytest.fixture(scope="module")
def scoring_cases() -> Any:
    spec = importlib.util.spec_from_file_location(
        "espo_adapters_scoring_cases", EXPERIMENT / "scoring_cases.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_lenient_cases_are_counted(scoring_cases: Any) -> None:
    cases = [
        ([2, 3], 8, "2**3", 1.0),
        ([7, 2], 3, "7//2", 1.0),
        ([1, 5, 2], 3, "1.5*2", 1.0),
        ([2, 3], 5, "2+3", 1.0),
        ([2, 3], 5, "2**3", 0.0),
    ]
    record: dict[str, Any] = {
        "examples": [{"numbers": n, "target": t} for n, t, _, _ in cases],
        "answers": [f"<answer>{text}</answer>" for _, _, text, _ in cases],
        "per_example": [{"correct": correct} for *_, correct in cases],
    }
    assert scoring_cases.count(record) == {
        "accepted": 4,
        "exponent": 1,
        "floor_division": 1,
        "decimal_point": 1,
        "any": 3,
    }
    record["per_example"][-1] = {"correct": 1.0}
    with pytest.raises(ValueError, match="another score"):
        scoring_cases.count(record)


@pytest.mark.experiment_records
def test_the_readme_gives_the_counted_cases(scoring_cases: Any) -> None:
    directory = records(EXPERIMENT, "results") / "outputs"
    lines = (EXPERIMENT / "README.md").read_text().splitlines()
    for model in ("base", "adapter"):
        for length in CONFIG["lengths"]:
            path = directory / f"countdown-{model}-{length}.json"
            counts = scoring_cases.count(json.loads(path.read_text()))
            row = (
                f"| {model} | {length} | {counts['accepted']} | {counts['exponent']} "
                f"| {counts['floor_division']} | {counts['decimal_point']} |"
            )
            assert lines.count(row) == 1, row
