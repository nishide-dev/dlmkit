"""The training problems that experiments/rl_countdown/ takes from a file, and
its training and resuming with a LoRA adapter on a tiny random LLaDA. CPU
only; nothing published is read."""

import importlib.util
import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("accelerate")
pytest.importorskip("datasets")

import pyarrow
import pyarrow.parquet
from datasets import Dataset
from safetensors.torch import load_file

from tests.support import rollouts
from tests.support.comparisons import assert_same

SCRIPT = Path(__file__).resolve().parents[3] / "experiments/rl_countdown/run.py"
TINY: dict[str, Any] = {
    "use_cpu": True,
    "bf16": False,
    "max_completion_length": 32,
    "disable_tqdm": True,
}


@pytest.fixture(scope="module")
def run() -> Any:
    spec = importlib.util.spec_from_file_location("rl_countdown_run_peft", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_training_rows(run: Any, tmp_path: Path) -> None:
    problems: list[dict[str, Any]] = [
        {"target": i, "nums": [i, i + 1, i + 2] + [1] * (i % 2)} for i in range(1, 41)
    ]
    path = tmp_path / "train.parquet"
    pyarrow.parquet.write_table(pyarrow.Table.from_pylist(problems), path)
    three = [row for row in problems if len(row["nums"]) == 3]
    expected = Dataset.from_list(three).shuffle(seed=42).to_list()[:15]
    tested = expected[3]
    rows, counts = run.tasks.training_rows(
        path,
        count_of_numbers=3,
        shuffle_seed=42,
        held_out=5,
        excluded={run.tasks.problem_key(tested["nums"][::-1], tested["target"])},
    )
    assert rows.to_list() == expected[:3] + expected[4:]
    assert counts == {
        "file": 40,
        "with_count_of_numbers": 20,
        "without_held_out": 15,
        "in_the_test_file": 1,
        "used": 14,
    }


def _trainer(run: Any, output: Path, algorithm: str) -> Any:
    output.mkdir()
    rows = Dataset.from_list(
        [{"target": i, "nums": [i, i + 1, i + 2]} for i in range(1, 9)]
    )
    return run.build_trainer(
        rollouts.model(max_sequence_length=256),
        rollouts.tokenizer(),
        run.tasks.prompts(rows),
        algorithm=algorithm,
        rollouts=2,
        save_rollouts=1,
        output=output,
        **TINY,
    )


@pytest.mark.parametrize("algorithm", ["wd1", "d1"])
def test_training_saves_and_resumes(run: Any, tmp_path: Path, algorithm: str) -> None:
    updates = run.CONFIG["algorithms"][algorithm]["updates_per_rollout"]
    whole = _trainer(run, tmp_path / "whole", algorithm)
    whole.train()
    resumed = _trainer(run, tmp_path / "resumed", algorithm)
    resumed.train(
        resume_from_checkpoint=str(tmp_path / "whole" / f"checkpoint-{updates}")
    )
    lines = {
        name: (tmp_path / name / "completions.jsonl").read_text().splitlines()
        for name in ("whole", "resumed")
    }
    # Two rollouts of two micro-batches of six completions; the resumed run
    # makes the second again.
    assert len(lines["whole"]) == 24
    assert lines["resumed"] == lines["whole"][12:]
    assert set(json.loads(lines["whole"][0])) == {
        "numbers",
        "target",
        "reward",
        "tokens",
        "text",
    }
    last = f"checkpoint-{2 * updates}/adapter_model.safetensors"
    expected = load_file(tmp_path / "whole" / last)
    given = load_file(tmp_path / "resumed" / last)
    assert expected.keys() == given.keys()
    for name, value in expected.items():
        assert_same(given[name], value, name)
