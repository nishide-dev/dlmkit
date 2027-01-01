"""After the registered run, and not part of the registration: how many of
the accepted Countdown answers rely on what the checker accepts beyond the
prompt's rules (``+ - * /`` on the given numbers).

    uv run --locked --all-extras python \\
        experiments/espo_adapters/scoring_cases.py <directory of the records>

It reads the retained answers, scores them again as the registered task does,
stops if a score differs from the recorded one, and prints the counts as JSON.
An accepted answer can fall under several cases.
"""

import importlib.util
import json
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType
from typing import Any

from dlmkit.evaluation import check_countdown_answer

HERE = Path(__file__).resolve().parent
CASES = {
    "exponent": re.compile(r"\*\s*\*"),
    "floor_division": re.compile(r"/\s*/"),
    "decimal_point": re.compile(r"\."),
}


def _tasks() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "espo_adapters_tasks", HERE / "tasks.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def count(record: Mapping[str, Any]) -> dict[str, int]:
    """The accepted answers of one record, and those of each case."""
    tasks = _tasks()
    counts = dict.fromkeys(("accepted", *CASES, "any"), 0)
    rows = zip(
        record["examples"], record["answers"], record["per_example"], strict=True
    )
    for example, answer, scores in rows:
        expression = tasks.countdown_expression(answer)
        _, correct = check_countdown_answer(
            expression, example["numbers"], example["target"]
        )
        if float(correct) != scores["correct"]:
            raise ValueError("the record holds another score")
        if correct:
            found = [name for name, case in CASES.items() if case.search(expression)]
            for name in ("accepted", *found, *(["any"] if found else [])):
                counts[name] += 1
    return counts


def main() -> None:
    directory = Path(sys.argv[1])
    counts = {
        f"{model}-{length}": count(
            json.loads((directory / f"countdown-{model}-{length}.json").read_text())
        )
        for length in (128, 256, 512)
        for model in ("base", "adapter")
    }
    print(json.dumps(counts, indent=1))


if __name__ == "__main__":
    main()
