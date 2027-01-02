"""The training prompt, the reward, the rule and the judgement of
experiments/rl_countdown/ on literal values, and the settings of its
config.json. CPU only; nothing published is read."""

import importlib.util
import json
import math
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "rl_countdown"
NUMBERS, TARGET = [45, 2, 15], 60


@pytest.fixture(scope="module")
def run() -> Any:
    spec = importlib.util.spec_from_file_location(
        "rl_countdown_run", EXPERIMENT / "run.py"
    )
    assert spec is not None and spec.loader is not None
    module: ModuleType = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_question_is_the_published_text(run: Any) -> None:
    assert run.tasks.question(NUMBERS, TARGET) == (
        "\nRespond in the following format:\n<reasoning>\n...\n</reasoning>\n"
        "<answer>\n...\n</answer>\n"
        "\nUsing only the numbers [45, 2, 15], create an arithmetic expression that "
        "evaluates to exactly 60. You must use all numbers from the list, and each "
        "number must be used exactly once. You may use the operations +, -, *, and / "
        "as needed. After reasoning, provide only your final expression inside "
        "<answer></answer> tags without including an equals sign or the target "
        "number. For example, if the numbers are [2, 3, 4] and the target is 5, a "
        "valid answer is: <answer>\n2*4-3\n</answer>"
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("<answer>\n45 + 15 * 2 / 2\n</answer>", 0.1),
        ("<answer>\n2 * 15 + 45\n</answer>", 0.1),
        ("<answer>\n(45 - 15) * 2\n</answer>", 1.0),
        ("<answer>(45 - 15) * 2 = 60</answer>", 0.1),
        ("<answer>\n45 + 15\n</answer>", 0.1),
        ("<answer>no idea</answer>", 0.1),
        ("<answer></answer>", 0.1),
        ("<answer>1</answer> <answer>(45-15)*2</answer>", 1.0),
        ("<answer>(45-15)*2</answer> <answer>1</answer>", 0.1),
        ("(45 - 15) * 2", 0.0),
        ("<answer>(45 - 15) * 2", 0.0),
        ("\\boxed{(45 - 15) * 2}", 0.0),
        ("", 0.0),
    ],
)
def test_the_reward(run: Any, text: str, expected: float) -> None:
    assert run.tasks.reward(text, NUMBERS, TARGET) == expected


def test_a_problem_is_the_same_in_any_order_of_its_numbers(run: Any) -> None:
    keys = run.tasks.test_keys([{"input": "30,100,93", "output": "23"}])
    assert run.tasks.problem_key([93, 30, 100], 23) in keys
    assert run.tasks.problem_key([93, 30, 100], 24) not in keys
    assert run.tasks.problem_key([93, 30, 30], 23) not in keys


def test_a_file_with_another_hash_is_refused(run: Any, tmp_path: Path) -> None:
    path = tmp_path / "data.jsonl"
    path.write_text("{}\n")
    with pytest.raises(ValueError, match=r"data\.jsonl is not the registered file"):
        run.checked(path, run.CONFIG["test"]["sha256"])


def test_the_completions_are_recorded_with_their_rewards(
    run: Any, tmp_path: Path
) -> None:
    path = tmp_path / "completions.jsonl"
    reward = run.recorded_reward(path)
    texts = ["<answer>(45-15)*2</answer>", "nothing"]
    given = {
        "prompts": [[], []],
        "completions": [[{"role": "assistant", "content": t}] for t in texts],
        "completion_ids": [[1, 2, 3], [4]],
        "numbers": [NUMBERS, NUMBERS],
        "target": [TARGET, TARGET],
    }
    assert reward(**given) == [1.0, 0.0]
    assert reward.__name__ == "countdown"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(r["text"], r["reward"], r["tokens"]) for r in records] == [
        (texts[0], 1.0, 3),
        (texts[1], 0.0, 1),
    ]


def test_the_pilot_problems_are_solvable(run: Any) -> None:
    for row in run.tasks.PILOT_ROWS:
        a, b, c = (int(n) for n in row["input"].split(","))
        text = f"<answer>{a} * {b} + {c}</answer>"
        assert run.tasks.reward(text, [a, b, c], int(row["output"])) == 1.0


def test_the_hash_of_the_rows_depends_on_their_order(run: Any) -> None:
    rows = {"nums": [[1, 2, 3], [4, 5, 6]], "target": [6, 15]}
    turned = {name: values[::-1] for name, values in rows.items()}
    assert run.tasks.rows_sha256(rows) == run.tasks.rows_sha256(dict(rows))
    assert run.tasks.rows_sha256(rows) != run.tasks.rows_sha256(turned)


def test_a_layer_of_another_origin_is_refused(run: Any) -> None:
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.SiLU())
    run.require_own_layers(model)

    def forward(x: torch.Tensor) -> torch.Tensor:
        return x

    forward.__module__ = "hub_kernel.layers"
    model[1].forward = forward
    with pytest.raises(ValueError, match="layer 1 is computed by hub_kernel"):
        run.require_own_layers(model)


# --- the rule ---------------------------------------------------------------------


def _scores(both: int, adapter: int, base: int) -> tuple[list[float], list[float]]:
    """256 problems: those that both models solve, only the adapter, only the
    base, and neither."""
    neither = 256 - both - adapter - base
    return (
        [1.0] * (both + adapter) + [0.0] * (base + neither),
        [1.0] * both + [0.0] * adapter + [1.0] * base + [0.0] * neither,
    )


@pytest.mark.parametrize(
    ("adapter", "base", "outcome"),
    [
        (60, 10, "improves"),
        (10, 60, "worse"),
        (30, 30, "no difference shown"),
        (0, 0, "no difference shown"),
        # With 40 problems solved by one model only, the gain must be above
        # about 1.96 * sqrt(40) = 12.4 problems (less the square of the mean).
        (26, 14, "no difference shown"),
        (27, 13, "improves"),
    ],
)
def test_the_outcome_of_a_length(
    run: Any, adapter: int, base: int, outcome: str
) -> None:
    given = run.rule.cell(*_scores(20, adapter, base), run.RULE)
    assert given["outcome"] == outcome
    assert (given["only_adapter_correct"], given["only_base_correct"]) == (
        adapter,
        base,
    )
    mean = (adapter - base) / 256
    variance = ((adapter + base) - 256 * mean**2) / 255
    assert given["gain"] == pytest.approx(100 * mean)
    assert given["margin"] == pytest.approx(196 * math.sqrt(variance / 256))
    assert given["base"] == pytest.approx(100 * (20 + base) / 256)
    assert given["adapter"] == pytest.approx(100 * (20 + adapter) / 256)


def test_the_rule_refuses_other_scores(run: Any) -> None:
    good, _ = _scores(1, 1, 1)
    with pytest.raises(ValueError, match="number of problems"):
        run.rule.cell(good[1:], good[1:], run.RULE)
    with pytest.raises(ValueError, match="neither 0 nor 1"):
        run.rule.cell([math.nan, *good[1:]], good, run.RULE)


def test_only_the_primary_length_enters_the_verdict(run: Any) -> None:
    cells = {n: {"outcome": "improves"} for n in (128, 256, 512)}
    assert run.rule.verdict(cells, run.RULE) == "improves"
    cells[256] = {"outcome": "no difference shown"}
    assert run.rule.verdict(cells, run.RULE) == "no difference shown"
    del cells[512]
    with pytest.raises(ValueError, match="lengths"):
        run.rule.verdict(cells, run.RULE)


# --- the judgement ----------------------------------------------------------------


PROBLEMS = [
    {"input": f"{a},{a + 1},{a + 2}", "output": str(a * (a + 1) + a + 2)}
    for a in range(1, 257)
]


def _results(scores: list[float]) -> list[dict[str, Any]]:
    """A right answer where the score is 1, else one that uses no number."""
    results = []
    for problem, score in zip(PROBLEMS, scores, strict=True):
        a, b, c = problem["input"].split(",")
        answer = f"\\boxed{{{a}*{b}+{c}}}" if score else "none"
        results.append(
            {**problem, "answer": answer, "correct": score, "uses_numbers": score}
        )
    return results


@pytest.fixture
def records(run: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The records of a whole run in which the adapter solves 50 problems more
    at 256 positions, and as many as the base model at the other lengths."""
    monkeypatch.setitem(
        run.CONFIG["test"], "problems_sha256", run.tasks.problems_sha256(PROBLEMS)
    )
    header = {
        "pilot": False,
        "commit": "c",
        "config_sha256": run.sha256(EXPERIMENT / "config.json"),
        "environment": {**run.required_environment(), "cuda": "1", "gpu": "g"},
    }
    training = tmp_path / "training"
    rows = {"used": 1}
    for number, (resumed, ended) in enumerate(
        [(None, "OSError"), ("checkpoint-48", "complete")], 1
    ):
        run.write(
            training / f"attempt-{number}.json",
            {**header, "rows": rows, "resumed_from": resumed, "ended": ended},
        )
    adapter = training / "checkpoint-1008"
    adapter.mkdir()
    (adapter / "adapter_model.safetensors").write_text("weights")
    files = run.hashes(adapter)
    run.write(
        training / "training.json",
        {**header, "rows": rows, "steps": 1008, "attempts": 2, "adapter": files},
    )
    for length in (128, 256, 512):
        pair = _scores(50, 50 if length == 256 else 0, 0)
        for model, scores in zip(("adapter", "base"), pair, strict=True):
            run.write(
                tmp_path / f"{model}-{length}.json",
                {
                    **header,
                    "model": model,
                    "length": length,
                    "adapter": files if model == "adapter" else None,
                    "results": _results(scores),
                },
            )
    return tmp_path


def _change(run: Any, path: Path, **change: Any) -> None:
    run.write(path, {**run.read(path), **change}, new=False)


def test_the_judgement_of_a_run(run: Any, records: Path) -> None:
    result = run.judgement(records)
    assert result["verdict"] == "improves"
    assert {n: c["outcome"] for n, c in result["cells"].items()} == {
        128: "no difference shown",
        256: "improves",
        512: "no difference shown",
    }
    assert (result["attempts"], result["commit"]) == (2, "c")


@pytest.mark.parametrize(
    ("name", "change", "message"),
    [
        ("training/training.json", {"steps": 996}, "steps"),
        ("training/training.json", {"pilot": True}, "one commit"),
        ("training/training.json", {"rows": {"used": 2}}, "one commit"),
        ("training/training.json", {"attempts": 1}, "starts"),
        ("training/attempt-1.json", {"commit": "d"}, "one commit"),
        ("training/attempt-1.json", {"resumed_from": "checkpoint-48"}, "starts"),
        ("training/attempt-1.json", {"ended": "complete"}, "starts"),
        ("training/attempt-2.json", {"resumed_from": "checkpoint-50"}, "starts"),
        ("training/attempt-2.json", {"ended": "OSError"}, "starts"),
        ("base-128.json", {"config_sha256": "x"}, "one commit"),
        ("base-512.json", {"environment": {"gpu": "h"}}, "one commit"),
        ("adapter-256.json", {"adapter": {"f": "other"}}, "not what its name says"),
        ("base-256.json", {"length": 128}, "not what its name says"),
    ],
)
def test_records_that_do_not_fit_are_refused(
    run: Any, records: Path, name: str, change: dict[str, Any], message: str
) -> None:
    _change(run, records / name, **change)
    with pytest.raises(ValueError, match=message):
        run.judgement(records)


@pytest.mark.parametrize("name", ["attempt-1.json", "attempt-2.json"])
def test_a_judgement_needs_the_record_of_every_start(
    run: Any, records: Path, name: str
) -> None:
    (records / "training" / name).unlink()
    with pytest.raises(ValueError, match="starts"):
        run.judgement(records)


@pytest.mark.parametrize("change", [{"visible_gpus": 2}, {"world_size": 4}])
def test_records_of_one_other_environment_are_refused(
    run: Any, records: Path, change: dict[str, int]
) -> None:
    for path in [*records.glob("*.json"), *records.glob("training/*.json")]:
        environment = run.read(path)["environment"]
        _change(run, path, environment={**environment, **change})
    with pytest.raises(ValueError, match="registered environment"):
        run.judgement(records)


def _shared_wrong_list(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{**results[0], "input": "3,2,1", "output": "5"}, *results[1:]]


def _reordered(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return results[::-1]


def _one_less(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return results[:-1]


@pytest.mark.parametrize("change", [_shared_wrong_list, _reordered, _one_less])
def test_other_problems_are_refused_also_when_all_evaluations_share_them(
    run: Any, records: Path, change: Any
) -> None:
    for path in records.glob("*.json"):
        _change(run, path, results=change(run.read(path)["results"]))
    with pytest.raises(ValueError, match="registered test problems"):
        run.judgement(records)


def test_scores_moved_to_other_problems_are_refused(run: Any, records: Path) -> None:
    path = records / "adapter-256.json"
    results = run.read(path)["results"]
    scores = [each["correct"] for each in results][::-1]
    _change(
        run,
        path,
        results=[
            {**each, "correct": score}
            for each, score in zip(results, scores, strict=True)
        ],
    )
    with pytest.raises(ValueError, match="not that of its answer"):
        run.judgement(records)


def test_an_evaluation_has_one_score_for_each_problem(run: Any) -> None:
    scores = [{"correct": 1.0, "uses_numbers": 1.0}] * 2
    given = run.results(PROBLEMS[:2], ["a", "b"], scores)
    assert given[1] == {**PROBLEMS[1], "answer": "b", **scores[1]}
    for rows, answers, values in (
        (PROBLEMS[:3], ["a", "b"], scores),
        (PROBLEMS[:2], ["a"], scores),
        (PROBLEMS[:2], ["a", "b"], scores[:1]),
    ):
        with pytest.raises(ValueError, match="zip"):
            run.results(rows, answers, values)


def test_the_accepted_answers_beyond_the_prompts_rules_are_counted(run: Any) -> None:
    def result(numbers: str, target: int, answer: str, score: float) -> dict[str, Any]:
        problem = {"input": numbers, "output": str(target)}
        return {**problem, "answer": f"\\boxed{{{answer}}}", "correct": score}

    given = [
        result("2,3,4", 10, "2*3+4", 1.0),
        result("2,3,4", 12, "2**3+4", 1.0),
        result("9,2,4", 8, "9//2+4", 1.0),
        result("1,2,3", 4, "1.2+3", 0.0),
        result("5,0,3", 8, "5.0+3", 1.0),
        result("2,3,4", 99, "2**3+4", 0.0),
    ]
    assert run.tasks.accepted_forms(given) == {
        "accepted": 4,
        "exponent": 1,
        "floor_division": 1,
        "decimal_point": 1,
        "any": 3,
    }


def test_a_loss_that_is_not_finite_is_the_verdict(run: Any, records: Path) -> None:
    training = records / "training"
    _change(run, training / "attempt-2.json", ended=run.NOT_FINITE)
    with pytest.raises(ValueError, match="starts"):
        run.judgement(records)
    (training / "training.json").unlink()
    assert run.judgement(records)["verdict"] == "training failed"


def _starts(run: Any, training: Path, *starts: tuple[str | None, str | None]) -> None:
    """Replace the records of the starts by these: from where, and the end."""
    first = run.read(training / "attempt-1.json")
    for number, (resumed, ended) in enumerate(starts, 1):
        run.write(
            training / f"attempt-{number}.json",
            {**first, "resumed_from": resumed, "ended": ended},
            new=False,
        )


@pytest.mark.parametrize("last", ["complete", "the loss was not finite"])
@pytest.mark.parametrize(
    "before",
    [
        [None, None],
        ["checkpoint-48", "checkpoint-48"],
    ],
)
def test_a_start_after_the_end_of_the_run_is_refused(
    run: Any, records: Path, before: list[str | None], last: str
) -> None:
    """Two starts in a row without a new checkpoint end the run, whatever a
    later one does."""
    training = records / "training"
    stops = [(None, "OSError")] + [(resumed, None) for resumed in before]
    starts = [*stops, (before[-1], "OSError"), ("checkpoint-96", last)]
    _starts(run, training, *starts)
    _change(run, training / "training.json", attempts=len(starts))
    if last != "complete":
        (training / "training.json").unlink()
    with pytest.raises(ValueError, match="starts"):
        run.judgement(records)


@pytest.mark.parametrize("last", ["complete", "the loss was not finite"])
def test_a_third_start_from_the_same_place_is_refused(
    run: Any, records: Path, last: str
) -> None:
    training = records / "training"
    _starts(run, training, (None, "OSError"), (None, None), (None, last))
    _change(run, training / "training.json", attempts=3)
    if last != "complete":
        (training / "training.json").unlink()
    with pytest.raises(ValueError, match="starts"):
        run.judgement(records)


def test_single_starts_without_a_new_checkpoint_do_not_end_the_run(
    run: Any, records: Path
) -> None:
    training = records / "training"
    at = "checkpoint-48"
    _starts(
        run,
        training,
        *[(None, "OSError"), (None, None), (at, None), (at, "complete")],
    )
    _change(run, training / "training.json", attempts=4)
    assert run.judgement(records)["verdict"] == "improves"


def test_a_run_that_is_not_completed_has_no_verdict(run: Any, records: Path) -> None:
    training = records / "training"
    (training / "training.json").unlink()
    for number in (1, 2):
        _change(run, training / f"attempt-{number}.json", resumed_from=None, ended=None)
    with pytest.raises(FileNotFoundError):
        run.judgement(records)
    header = run.read(training / "attempt-1.json")
    run.write(
        training / "not-completed.json",
        {k: v for k, v in header.items() if k not in ("resumed_from", "ended")}
        | {"last_checkpoint": None},
    )
    result = run.judgement(records)
    assert (result["verdict"], result["outcome"]) == (None, "not completed")
    _change(run, training / "not-completed.json", last_checkpoint="checkpoint-48")
    with pytest.raises(ValueError, match="starts"):
        run.judgement(records)


def test_an_end_beside_another_end_is_refused(run: Any, records: Path) -> None:
    training = records / "training"
    pending = run.read(training / "training.json")
    _starts(run, training, (None, None), (None, None))
    first = run.read(training / "attempt-1.json")
    ended = {k: v for k, v in first.items() if k not in ("resumed_from", "ended")}
    run.write(training / "not-completed.json", {**ended, "last_checkpoint": None})
    with pytest.raises(ValueError, match=r"training\.json"):
        run.judgement(records)
    (training / "training.json").unlink()
    assert run.judgement(records)["outcome"] == "not completed"
    _starts(run, training, (None, None), (None, run.NOT_FINITE))
    with pytest.raises(ValueError, match="starts"):
        run.judgement(records)
    run.write(training / "training.json", pending)
    with pytest.raises(ValueError, match=r"training\.json"):
        run.judgement(records)


@pytest.mark.parametrize(
    ("steps", "starts", "message"),
    [
        (1008, [None, "checkpoint-48"], None),
        (996, [None, "checkpoint-48"], "steps"),
        (1008, [None, None, None], "starts"),
        (1008, [None, None, None, "checkpoint-48"], "starts"),
    ],
)
def test_only_a_registered_end_is_finished(
    run: Any, records: Path, steps: int, starts: list[str | None], message: str | None
) -> None:
    """A training.json whose last start is not marked as complete."""
    training = records / "training"
    _starts(run, training, *[(resumed, None) for resumed in starts])
    _change(run, training / "training.json", steps=steps, attempts=len(starts))
    last = training / f"attempt-{len(starts)}.json"
    before = run.read(last)
    header = {k: v for k, v in before.items() if k not in ("resumed_from", "ended")}

    def build(completions: Path) -> Any:
        pytest.fail("the training is started")

    if message is None:
        run.attempt(training, build, header)
        assert run.read(last) == {**before, "ended": "complete"}
    else:
        with pytest.raises(ValueError, match=message):
            run.attempt(training, build, header)
        assert run.read(last) == before


# --- an evaluation ----------------------------------------------------------------


def _header(run: Any, records: Path) -> dict[str, Any]:
    record = run.read(records / "base-128.json")
    return {k: record[k] for k in ("pilot", "commit", "config_sha256", "environment")}


def test_an_evaluation_needs_the_completed_training(run: Any, records: Path) -> None:
    header = _header(run, records)
    path, files = run.completed_training(records / "training", header)
    assert path == records / "training" / "checkpoint-1008"
    assert files == run.hashes(path)
    with pytest.raises(ValueError, match="one commit"):
        run.completed_training(records / "training", {**header, "commit": "d"})
    (path / "chat_template.jinja").write_text("x")
    with pytest.raises(ValueError, match="chat_template"):
        run.completed_training(records / "training", header)


@pytest.mark.parametrize("model", ["base", "adapter"])
def test_an_early_evaluation_is_refused(
    run: Any, records: Path, model: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run, "provenance", lambda pilot: _header(run, records))
    monkeypatch.setattr(run, "load", lambda directory: pytest.fail("a model is read"))
    (records / f"{model}-256.json").unlink()
    (records / "training" / "training.json").unlink()
    given = ["evaluate", "--model", model, "--length", "256", "--base", "b"]
    arguments = run.parser().parse_args(
        [*given, "--test", "t", "--records", str(records)]
    )
    with pytest.raises(SystemExit, match="the training is not complete"):
        run.evaluate(arguments)


def test_a_record_appears_whole_or_not_at_all(
    run: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "base-256.json"

    def stop(*paths: Any) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(run.os, "replace", stop)
        with pytest.raises(KeyboardInterrupt):
            run.write(path, {"a": 1})
    assert not path.exists()
    run.write(path, {"a": 2})
    assert run.read(path) == {"a": 2}
    assert [each.name for each in tmp_path.iterdir()] == [path.name]
    with pytest.raises(FileExistsError):
        run.write(path, {"a": 3})


# --- the settings -----------------------------------------------------------------


@pytest.fixture
def registered_environment(run: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("PYTORCH_ALLOC_CONF", "WORLD_SIZE", "OMPI_COMM_WORLD_SIZE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "g")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(
        run.importlib.metadata, "version", lambda name: run.CONFIG["versions"][name]
    )


@pytest.mark.usefixtures("registered_environment")
def test_the_environment_is_recorded(run: Any) -> None:
    assert run.provenance(pilot=True)["environment"] == {
        **run.CONFIG["versions"],
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "visible_gpus": 1,
        "world_size": 1,
        "cuda": torch.version.cuda,
        "gpu": "g",
    }


@pytest.mark.usefixtures("registered_environment")
@pytest.mark.parametrize("gpus", [0, 2])
def test_another_number_of_gpus_is_refused(
    run: Any, monkeypatch: pytest.MonkeyPatch, gpus: int
) -> None:
    monkeypatch.setattr(torch.cuda, "device_count", lambda: gpus)
    with pytest.raises(SystemExit, match="visible_gpus"):
        run.provenance(pilot=True)


@pytest.mark.usefixtures("registered_environment")
@pytest.mark.parametrize(
    ("name", "value", "message"),
    [
        ("WORLD_SIZE", "2", "world_size"),
        ("OMPI_COMM_WORLD_SIZE", "4", "world_size"),
        ("PYTORCH_CUDA_ALLOC_CONF", "", "PYTORCH_CUDA_ALLOC_CONF"),
        ("PYTORCH_ALLOC_CONF", "expandable_segments:True", "PYTORCH_ALLOC_CONF"),
    ],
)
def test_another_environment_is_refused(
    run: Any, monkeypatch: pytest.MonkeyPatch, name: str, value: str, message: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(SystemExit, match=message):
        run.provenance(pilot=True)


@pytest.mark.usefixtures("registered_environment")
def test_another_library_version_is_refused(
    run: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run.importlib.metadata, "version", lambda name: "0")
    with pytest.raises(SystemExit, match="transformers"):
        run.provenance(pilot=True)


# --- the model directories --------------------------------------------------------


def test_a_directory_with_an_unlisted_file_is_refused(run: Any, tmp_path: Path) -> None:
    (tmp_path / "tokenizer.json").write_text("{}")
    files = {"tokenizer.json": run.sha256(tmp_path / "tokenizer.json")}
    run.checked_directory(tmp_path, files)
    (tmp_path / "chat_template.jinja").write_text("{{ messages }}")
    with pytest.raises(ValueError, match=r"chat_template\.jinja"):
        run.checked_directory(tmp_path, files)
    (tmp_path / "chat_template.jinja").unlink()
    (tmp_path / "additional_chat_templates").mkdir()
    with pytest.raises(ValueError, match="additional_chat_templates"):
        run.checked_directory(tmp_path, files)
    with pytest.raises(ValueError, match="missing"):
        run.checked_directory(tmp_path, {**files, "config.json": "0"})
    (tmp_path / "additional_chat_templates").rmdir()
    with pytest.raises(ValueError, match=r"tokenizer\.json is not the registered file"):
        run.checked_directory(tmp_path, {"tokenizer.json": "0"})


def test_nothing_is_loaded_from_another_base_directory(
    run: Any, tmp_path: Path
) -> None:
    (tmp_path / "chat_template.jinja").write_text("{{ messages }}")
    with pytest.raises(ValueError, match=r"chat_template\.jinja"):
        run.load(tmp_path)


def test_the_settings_are_those_of_the_readme(run: Any) -> None:
    """The values read in wd1's and d1's configurations."""
    config = run.CONFIG
    assert config["lora"] == {
        "r": 128,
        "lora_alpha": 64,
        "lora_dropout": 0.05,
        "target_modules": ["q_proj", "k_proj", "v_proj", "up_proj"],
    }
    assert config["sampler"] == {
        "num_steps": 128,
        "block_length": 32,
        "temperature": 0.9,
        "remasking": "low_confidence",
        "cfg_scale": 0.0,
    }
    assert config["arguments"] == {
        "max_completion_length": 256,
        "num_generations": 6,
        "per_device_train_batch_size": 6,
        "gradient_accumulation_steps": 8,
        "learning_rate": 3e-6,
        "lr_scheduler_type": "constant_with_warmup",
        "warmup_steps": 0.0001,
        "adam_beta1": 0.9,
        "adam_beta2": 0.99,
        "weight_decay": 0.1,
        "max_grad_norm": 0.2,
        "bf16": True,
        "seed": 42,
        "logging_steps": 1,
    }
    assert config["training"] == {
        "algorithm": "wd1",
        "settings": {"prompt_mask_prob": 0.15},
        "updates_per_rollout": 12,
        "rollouts": 84,
        "save_rollouts": 4,
    }
    assert config["rule"] == {
        "z": 1.96,
        "num_examples": 256,
        "primary_length": 256,
        "secondary_lengths": [128, 512],
    }
    assert config["base"]["use_kernels"] is False
    assert config["allocator"] == {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"
    }
    readme = (EXPERIMENT / "README.md").read_text(encoding="utf-8")
    for key in ("revision", "sha256", "rows_sha256"):
        assert config["data"][key] in readme
    for key in ("sha256", "problems_sha256"):
        assert config["test"][key] in readme
    for version in config["versions"].values():
        assert version in readme
