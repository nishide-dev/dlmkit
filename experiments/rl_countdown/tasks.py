"""The prompt, the reward and the problems with which d1 and wd1 train on
Countdown.

Third-party material: FORMAT and the text in ``question`` are copied verbatim
from d1 (https://github.com/dllm-reasoning/d1, commit
faf85d6dcea40477c722c467023c73b08a46cb82, diffu-grpo/data_utils.py), and the
values of the reward, the cases in which each is given and the answer pattern
are taken from its diffu-grpo/reward_func.py, because the published training is
defined by them. wd1's code (https://github.com/xiaohangt/wd1, commit
1a2e254fa8d258822a63942fd7eac680100b1789) has the same prompt and reward. The
functions are written anew. d1 is licensed under the Apache License, Version
2.0 (the licence of DLMKit, in LICENSE); the material is (c) the d1 authors
(Zhao et al., 2025, arXiv:2504.12216). THIRD_PARTY_NOTICES.md lists it.
"""

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from dlmkit.evaluation import check_countdown_answer, extract_countdown_expression

FORMAT = (
    "\nRespond in the following format:\n<reasoning>\n...\n</reasoning>\n"
    "<answer>\n...\n</answer>\n"
)

CORRECT = 1.0
WRONG = 0.1
"""The reward of an answer between the tags that is not correct."""

PILOT_ROWS = [
    {"input": f"{a},{a + 1},{a + 2}", "output": str(a * (a + 1) + a + 2)}
    for a in range(2, 10)
]
"""Eight problems made here, for a check of the evaluation's pipeline."""

FORMS = {
    "exponent": re.compile(r"\*\s*\*"),
    "floor_division": re.compile(r"/\s*/"),
    "decimal_point": re.compile(r"\."),
}
"""What the evaluation's checker accepts beyond the prompt's ``+ - * /`` on the
given numbers."""

_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def question(numbers: Sequence[int], target: int) -> str:
    """The user's message of the training prompt."""
    return (
        f"{FORMAT}\nUsing only the numbers {list(numbers)}, create an arithmetic "
        f"expression that evaluates to exactly {target}. You must use all numbers "
        "from the list, and each number must be used exactly once. You may use the "
        "operations +, -, *, and / as needed. After reasoning, provide only your "
        "final expression inside <answer></answer> tags without including an equals "
        "sign or the target number. For example, if the numbers are [2, 3, 4] and "
        "the target is 5, a valid answer is: <answer>\n2*4-3\n</answer>"
    )


def reward(text: str, numbers: Sequence[int], target: int) -> float:
    """1 if the last ``<answer>...</answer>`` of the text is an expression
    that uses each number once and equals the target, 0.1 if it is anything
    else, 0 if the text has none. The expression is checked by DLMKit's
    ``check_countdown_answer``, which does not run the text as code; what it
    refuses for safety (very long expressions, very large powers) gets 0.1."""
    answers = _ANSWER.findall(text)
    if not answers:
        return 0.0
    _, correct = check_countdown_answer(answers[-1].strip(), numbers, target)
    return CORRECT if correct else WRONG


def problem_key(numbers: Sequence[int], target: int) -> tuple[tuple[int, ...], int]:
    """A problem without the order of its numbers."""
    return tuple(sorted(numbers)), target


def read_test_rows(path: Path) -> list[dict[str, str]]:
    """The rows of d1's test file, such as
    ``{"input": "30,100,93", "output": "23"}``."""
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def problems_sha256(rows: Sequence[Mapping[str, Any]]) -> str:
    """The SHA-256 of the test problems (``input`` and ``output``) in their
    order."""
    problems = [[row["input"], row["output"]] for row in rows]
    return hashlib.sha256(json.dumps(problems).encode()).hexdigest()


def score(result: Mapping[str, Any]) -> float:
    """1 if the answer of a result is correct for its problem, else 0, as the
    evaluation's task scores it."""
    numbers = [int(n) for n in result["input"].split(",")]
    expression = extract_countdown_expression(result["answer"])
    _, correct = check_countdown_answer(expression, numbers, int(result["output"]))
    return float(correct)


def accepted_forms(results: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    """The number of accepted answers, of those with each of FORMS, and of
    those with any."""
    counts = dict.fromkeys(("accepted", *FORMS, "any"), 0)
    for result in results:
        if result["correct"]:
            expression = extract_countdown_expression(result["answer"])
            found = [name for name, form in FORMS.items() if form.search(expression)]
            for name in ("accepted", *found, *(["any"] if found else [])):
                counts[name] += 1
    return counts


def test_keys(rows: Sequence[dict[str, str]]) -> set[Any]:
    return {
        problem_key([int(n) for n in row["input"].split(",")], int(row["output"]))
        for row in rows
    }


def training_rows(
    path: Path,
    *,
    count_of_numbers: int,
    shuffle_seed: int,
    held_out: int,
    excluded: set[Any],
) -> tuple[Any, dict[str, int]]:
    """The dataset that training takes from the Parquet file at ``path`` (the
    columns ``nums`` and ``target``), and the number of rows after each step.

    wd1's selection, by reading its code: the rows with ``count_of_numbers``
    numbers, shuffled by ``datasets`` with ``shuffle_seed``, without the last
    ``held_out``. Then, which wd1 does not do, without the problems in
    ``excluded`` (the test problems, in any order of their numbers).
    """
    import pyarrow.parquet
    from datasets import Dataset

    rows = Dataset(pyarrow.parquet.read_table(path))
    counts = {"file": len(rows)}
    rows = rows.select(
        [i for i, nums in enumerate(rows["nums"]) if len(nums) == count_of_numbers]
    )
    counts["with_count_of_numbers"] = len(rows)
    rows = rows.shuffle(seed=shuffle_seed)
    rows = rows.select(range(len(rows) - held_out))
    counts["without_held_out"] = len(rows)
    keep = [
        i
        for i, (nums, target) in enumerate(
            zip(rows["nums"], rows["target"], strict=True)
        )
        if problem_key(nums, target) not in excluded
    ]
    counts["in_the_test_file"] = len(rows) - len(keep)
    counts["used"] = len(keep)
    return rows.select(keep), counts


def rows_sha256(rows: Any) -> str:
    """The SHA-256 of the problems in their order."""
    digest = hashlib.sha256()
    for nums, target in zip(rows["nums"], rows["target"], strict=True):
        digest.update((json.dumps([list(nums), target]) + "\n").encode())
    return digest.hexdigest()


def prompts(rows: Any) -> Any:
    """The trainer's dataset: the chat message, ``numbers`` and ``target``."""
    return rows.map(
        lambda row: {
            "prompt": [
                {"role": "user", "content": question(row["nums"], row["target"])}
            ],
            "numbers": row["nums"],
        },
        remove_columns=["nums"],
    )
