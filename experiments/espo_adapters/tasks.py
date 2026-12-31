"""The Countdown and 4 x 4 Sudoku tasks with ESPO's prompts and its rule for
reading a Countdown answer, as subclasses of DLMKit's prompted tasks, and the
problems that ESPO's evaluation uses.

Third-party material: SUDOKU_PROMPT, COUNTDOWN_FORMAT and the text in
``EspoCountdown.examples`` are copied verbatim from ESPO
(https://github.com/ML-GSAI/ESPO, commit
b5f2dac4c54073a2f36c00bb28bc754a99730159, eval/data_utils.py), and the
patterns and the order of ``countdown_expression`` are taken from its
eval/parse_and_get_acc.py and eval/parse_utils.py, because the published
accuracies are defined by these exact strings. The function is written anew.
ESPO is licensed under the Apache License, Version 2.0 (the licence of
DLMKit, in LICENSE); the material is (c) the ESPO authors (Ou et al., 2025,
arXiv:2512.03759). THIRD_PARTY_NOTICES.md lists it.
"""

import csv
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from dlmkit.evaluation import (
    CountdownPrompted,
    Sudoku4x4Prompted,
    check_countdown_answer,
)

NUM_EXAMPLES = 256
SELECTION_SEED = 42

COUNTDOWN_FORMAT = (
    "\nRespond in the following format:\n<reasoning>\n...\n</reasoning>\n"
    "<answer>\n...\n</answer>\n"
)

SUDOKU_PROMPT = """
Please solve the following 4x4 Sudoku puzzle. The puzzle is provided as a 16-character string reading left-to-right, top-to-bottom, where '0' represents empty cells.

**Rules:**
- Fill empty cells with digits 1-4.
- Each row must contain digits 1-4 exactly once.
- Each column must contain digits 1-4 exactly once.
- Each 2x2 box must contain digits 1-4 exactly once.

**Example:**
Puzzle: 0401002010030310
This puzzle grid looks like this:
0 4 | 0 1
0 0 | 2 0
----+----
1 0 | 0 3
0 3 | 1 0

Solution: 2431312412434312
The solved grid looks like this:
2 4 | 3 1
3 1 | 2 4
----+----
1 2 | 4 3
4 3 | 1 2

**Important:** Your solution must be a COMPLETE 16-character string with only the digits 1-4, representing your final solved grid.

Respond in this exact format:
<reasoning>
Your step-by-step solving process
</reasoning>
<answer>
[16-character solution string with no spaces or separators]
</answer>
"""  # noqa: E501

_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
_EQUATION = re.compile(r"([0-9+\-*/() ]+)=[0-9. ]+")


def _boxed(text: str) -> str | None:
    """The content of the last ``\\boxed`` group, or ``None`` where ESPO's
    parser falls through to the answer tags: no ``\\boxed``, one that is not
    closed, or one not followed by its brace."""
    if "\\boxed " in text:
        return text.split("\\boxed ")[-1].split("$")[0]
    start = text.rfind("\\boxed")
    if start < 0 or not text.startswith("\\boxed{", start):
        return None
    depth = 0
    for end in range(start, len(text)):
        depth += {"{": 1, "}": -1}.get(text[end], 0)
        if depth == 0 and text[end] == "}":
            return text[start + len("\\boxed{") : end]
    return None


def countdown_expression(text: str) -> str:
    """The expression an answer gives, as ESPO's parser reads it: the last
    ``\\boxed`` group; without one, the first ``<answer>...</answer>``; without
    one, the whole text. LaTeX operators are replaced, and of ``expression =
    number`` the expression is kept."""
    expression = _boxed(text)
    if expression is None:
        answer = _ANSWER.search(text)
        expression = answer.group(1).strip() if answer else text
    expression = (
        expression.replace("\\div", "/").replace("\\times", "*").replace("\\cdot", "*")
    )
    equation = _EQUATION.search(expression)
    return equation.group(1).strip() if equation else expression


class EspoCountdown(CountdownPrompted):
    """Countdown with ESPO's prompt and its reading of the answer. The check
    of the expression is DLMKit's ``check_countdown_answer``, which follows
    the same rule without evaluating the text as code."""

    def __init__(
        self,
        problems: Sequence[tuple[Sequence[int], int]],
        *,
        tokenizer: Any,
        gen_length: int,
    ) -> None:
        super().__init__(
            problems,
            tokenizer=tokenizer,
            gen_length=gen_length,
            system_prompt=COUNTDOWN_FORMAT,
        )

    def examples(self) -> list[dict[str, Any]]:
        return [
            {
                **problem,
                "question": f"Using only the numbers {problem['numbers']}, create an "
                "arithmetic expression that evaluates to exactly "
                f"{problem['target']}. You must use all numbers from the list, and "
                "each number must be used exactly once. You may use the operations "
                "+, -, *, and / as needed. After reasoning, provide only your final "
                "expression inside <answer></answer> tags without including an "
                "equals sign or the target number. For example, if the numbers are "
                "[2, 3, 4] and the target is 5, a valid answer is: "
                "<answer>\n2*4-3\n</answer>",
            }
            for problem in super().examples()
        ]

    def prompt_text(self, example: Mapping[str, Any]) -> str:
        # One newline between the two parts, where the base class puts two.
        content = f"{self.system_prompt}\n{example['question']}"
        text = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            add_generation_prompt=True,
            tokenize=False,
        )
        return str(text) + self.prefill

    def score_answer(self, example: Mapping[str, Any], answer: str) -> dict[str, float]:
        uses, correct = check_countdown_answer(
            countdown_expression(answer), example["numbers"], example["target"]
        )
        return {"correct": float(correct), "uses_numbers": float(uses)}


def sudoku_split(count: int) -> tuple[list[int], list[int]]:
    """The rows of the test file that ESPO's evaluation takes
    (``numpy.random.seed(42)``, then ``choice(count, 256, replace=False)``),
    in its order, and the others in the file's order."""
    chosen = np.random.RandomState(SELECTION_SEED).choice(
        count, NUM_EXAMPLES, replace=False
    )
    taken = [int(i) for i in chosen]
    return taken, sorted(set(range(count)) - set(taken))


def pilot_countdown(count: int, tested: set[tuple[Any, int]]) -> list[Any]:
    """Problems made for the pilot, none of them (as an unordered set of
    numbers and a target) in the test file."""
    draw = np.random.RandomState(0)
    problems: list[Any] = []
    while len(problems) < count:
        a, b, c = (int(n) for n in draw.randint(1, 100, 3))
        target = a + b - c
        if target > 0 and (tuple(sorted((a, b, c))), target) not in tested:
            problems.append(([a, b, c], target))
    return problems


def make_task(
    name: str, path: Path, *, tokenizer: Any, gen_length: int, pilot: int = 0
) -> Any:
    """The task ``name`` on the 256 registered problems of the test file at
    ``path``, or, with ``pilot``, on that many problems outside them."""
    if name == "countdown":
        rows = [json.loads(line) for line in path.read_text().splitlines() if line]
        problems: list[Any] = [
            ([int(n) for n in row["input"].split(",")], int(row["output"]))
            for row in rows
        ]
        if len(problems) != NUM_EXAMPLES:
            raise ValueError(f"{len(problems)} Countdown problems")
        if pilot:
            tested = {(tuple(sorted(n)), t) for n, t in problems}
            problems = pilot_countdown(pilot, tested)
        return EspoCountdown(problems, tokenizer=tokenizer, gen_length=gen_length)
    with path.open(newline="") as file:
        rows = list(csv.DictReader(file))
    taken, others = sudoku_split(len(rows))
    return Sudoku4x4Prompted.from_rows(
        [rows[i] for i in (others[:pilot] if pilot else taken)],
        tokenizer=tokenizer,
        gen_length=gen_length,
        system_prompt=SUDOKU_PROMPT,
    )
