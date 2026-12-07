"""Countdown as zero-shot prompt completion.

The convention is that of Zhao et al. (2025), "d1: Scaling Reasoning in
Diffusion Large Language Models via Reinforcement Learning" (arXiv:2504.12216),
which evaluates instruction-tuned diffusion language models on Countdown with
three numbers zero-shot: the problem (the numbers and the target) is put in a
fixed instruction, the chat template is applied, the answer is generated on a
fixed number of positions after it, an expression is read from the answer
(:func:`extract_countdown_expression`: mostly the last ``\\boxed{...}``, with
the convention's fallbacks), and the answer is correct when the integers in
the expression are the given numbers and it evaluates to the target
(:func:`check_countdown_answer`). The prompt, the
extraction and the check are written here from the description of that
procedure; see ``docs/concepts/evaluation/benchmarks.md`` ("Countdown") for the
points where the convention leaves room and what DLMKit does there.
"""

import ast
import math
import operator
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from dlmkit.evaluation._tasks import register_task
from dlmkit.evaluation.tasks.prompted import PREFILL, ChatTokenizer, PromptedTask

# Third-party material: the instruction text
# (SYSTEM_PROMPT) and the question format (in _problem) are copied verbatim,
# and the patterns _ALLOWED, _EQUATION_RUN and _ANSWER are taken (without
# d1's anchors, and with the run before "=" split out) from d1
# (https://github.com/dllm-reasoning/d1, commit
# faf85d6dcea40477c722c467023c73b08a46cb82; eval/countdown.py and
# eval/parse_and_get_acc.py), because the convention
# is defined by these exact strings. d1 is licensed under the Apache License,
# Version 2.0 (the licence of DLMKit, in LICENSE). Its repository carries no
# copyright notice and no NOTICE file; its authors are those of Zhao et al.
# (2025). THIRD_PARTY_NOTICES.md lists this material.
SYSTEM_PROMPT = (
    "Using only the provided numbers, create an arithmetic expression that "
    "evaluates to exactly the provided target number. You may use the "
    "operations +, -, *, and / as needed, but each number must be used exactly "
    "once. Think step-by-step. After reasoning, provide only your final "
    "expression inside \\boxed{} tags without including an equals sign or the "
    "target number. For example: \\boxed{a + b * c}Respond in the following "
    "format:\n<reasoning>\nYour reasoning here\n</reasoning>\n<answer>\n"
    "\\boxed{...}\n</answer>"
)
"""The instruction of the convention (Zhao et al., 2025), put before the
question in the user's message. Its text, including the missing space before
"Respond", is the published one."""

TOLERANCE = 1e-5
"""The largest absolute difference between the expression's value and the
target for a correct answer."""

MAX_EXPONENT = 1024
"""The largest absolute exponent that the checker evaluates (``**`` is among
the characters the convention's checker allows); a larger one makes the
answer incorrect instead of evaluating a number of unbounded size."""

MAX_POWER_BITS = 10_000
"""The largest size in bits of an integer power (``bit_length(base) *
exponent``) that the checker evaluates; a larger one is incorrect."""

MAX_LENGTH = 1_000
"""The longest expression, in characters, that the checker reads; a longer
one is incorrect (and does not count as using the numbers)."""

MAX_NODES = 200
"""The most syntax-tree nodes of an expression that the checker evaluates."""

MAX_DEPTH = 50
"""The deepest syntax tree of an expression that the checker evaluates."""

# Taken from d1's patterns (see the note at SYSTEM_PROMPT).
_ALLOWED = re.compile(r"[\d+\-*/().\s]+")
_EQUATION_RUN = re.compile(r"[0-9+\-*/() ]+")
_EQUATION_VALUE = frozenset("0123456789. ")
_ANSWER = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def _last_boxed(text: str) -> str | None:
    """The last ``\\boxed{...}`` group of ``text`` with its braces balanced,
    ``\\boxed `` followed by the text up to the next ``$`` when that form
    appears anywhere, the whole text when neither ``\\boxed`` nor ``\\fbox``
    appears, and ``None`` when the last group is not closed."""
    if "\\boxed " in text:
        return "\\boxed " + text.split("\\boxed ")[-1].split("$")[0]
    start = text.rfind("\\boxed")
    if start < 0:
        start = text.rfind("\\fbox")
        if start < 0:
            return text
    depth = 0
    for end in range(start, len(text)):
        if text[end] == "{":
            depth += 1
        elif text[end] == "}":
            depth -= 1
            if depth == 0:
                return text[start : end + 1]
    return None


def _unbox(text: str) -> str:
    if "\\boxed " in text:
        return text[len("\\boxed ") :] if text.startswith("\\boxed ") else text
    if text.startswith("\\boxed{") and text.endswith("}"):
        return text[len("\\boxed{") : -1]
    return text


def extract_countdown_expression(text: str) -> str:
    """The expression an answer gives, read as the convention reads it.

    1. If ``\\boxed `` (with a space) appears anywhere, the text after its
       last occurrence up to the next ``$`` (this form takes precedence over
       any ``\\boxed{...}``, earlier or later, as in the convention).
       Otherwise, from the last ``\\boxed`` (or, without one, the last
       ``\\fbox``) to its matching closing brace: the content inside
       ``\\boxed{...}``, or the ``\\fbox{...}`` group unchanged. Without
       either, the whole text. If that last group is not closed, the content
       of the first ``<answer>...</answer>`` (stripped), else the whole text.
    2. ``\\div`` becomes ``/``, ``\\times`` and ``\\cdot`` become ``*``.
    3. If it holds ``expression = number``, the expression before the first
       such ``=`` (stripped).
    """
    boxed = _last_boxed(text)
    if boxed is None:
        answer = _ANSWER.search(text)
        expression = answer.group(1).strip() if answer else text
    else:
        expression = _unbox(boxed)
    expression = (
        expression.replace("\\div", "/").replace("\\times", "*").replace("\\cdot", "*")
    )
    equation = _equation(expression)
    if equation is not None:
        expression = equation.strip()
    return expression


def _equation(text: str) -> str | None:
    """The first match of ``([0-9+\\-*/() ]+)=[0-9. ]+`` in ``text`` (its
    group), found in linear time: the group cannot hold ``=``, so a match
    starts at the start of a maximal run of the group's characters that is
    followed by ``=`` and one of ``0-9``, ``.`` or a space, and the group is
    the whole run (a backtracking search of the pattern takes quadratic time
    on a long run without ``=``)."""
    for run in _EQUATION_RUN.finditer(text):
        end = run.end()
        if text[end : end + 1] == "=" and text[end + 1 : end + 2] in _EQUATION_VALUE:
            return run.group()
    return None


_BINARY: dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Pow: operator.pow,
}
_UNARY: dict[type, Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def _power(base: int | float, exponent: int | float) -> int | float:
    if abs(exponent) > MAX_EXPONENT:
        raise ValueError("exponent too large")
    integers = isinstance(base, int) and isinstance(exponent, int)
    if integers and exponent > 0 and base.bit_length() * exponent > MAX_POWER_BITS:
        raise ValueError("power too large")
    return base**exponent


def _value(node: ast.AST) -> int | float:
    # Python's arithmetic on the literals the allowed characters can form:
    # integers and decimals, + - * / // ** and parentheses; anything else
    # (a call such as "3(4)") is not an arithmetic expression.
    if isinstance(node, ast.Constant):
        value = node.value
        if isinstance(value, int | float) and not isinstance(value, bool):
            return value
        raise ValueError("not a number")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_value(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left = _value(node.left)
        right = _value(node.right)
        if isinstance(node.op, ast.Pow):
            result = _power(left, right)
        else:
            result = _BINARY[type(node.op)](left, right)
        if isinstance(result, complex):
            raise ValueError("not a real number")
        return result
    raise ValueError("not an arithmetic expression")


def _bounded(tree: ast.AST) -> bool:
    # Iterative, so that a deep tree cannot exhaust the interpreter's stack.
    stack = [(tree, 1)]
    nodes = 0
    while stack:
        node, depth = stack.pop()
        nodes += 1
        if nodes > MAX_NODES or depth > MAX_DEPTH:
            return False
        stack.extend((child, depth + 1) for child in ast.iter_child_nodes(node))
    return True


def _evaluate(expression: str) -> float | None:
    if not _ALLOWED.fullmatch(expression):
        return None
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        if not _bounded(tree):
            return None
        return float(_value(tree.body))
    except (
        SyntaxError,
        ValueError,
        ArithmeticError,
        TypeError,
        RecursionError,
        MemoryError,
    ):
        return None


def check_countdown_answer(
    expression: str | None, numbers: Sequence[int], target: float
) -> tuple[bool, bool]:
    """Whether ``expression`` uses the numbers, and whether it is correct,
    by the rule of the convention's checker (made safe; the differences are
    listed below).

    - Uses the numbers: the integers formed by its maximal runs of digits,
      as a multiset, equal ``numbers``. As in the convention, a decimal such
      as ``1.2`` counts as the two integers 1 and 2.
    - Correct: it uses the numbers, holds only digits, ``+ - * / ( ) .`` and
      whitespace, parses as a Python arithmetic expression (integer and
      decimal literals, ``+ - * / // **``, unary signs, parentheses; ``**``
      and ``//`` are allowed because the convention's character set and
      evaluation allow them), and its value is within :data:`TOLERANCE` of
      ``target``.

    Differences from the convention's checker, for safety (every such case is
    scored incorrect, never raised): an expression longer than
    :data:`MAX_LENGTH` characters or with a run of digits beyond the
    interpreter's integer-string limit (neither counted as using the numbers),
    with more than :data:`MAX_NODES` syntax-tree nodes or deeper than
    :data:`MAX_DEPTH`, with an exponent above :data:`MAX_EXPONENT` in
    absolute value or an integer power above :data:`MAX_POWER_BITS` bits, or
    with a complex value (the convention compares the magnitude of the
    difference) is incorrect. A division by zero, an overflow or any
    expression that does not evaluate is incorrect, as in the convention.

    Returns:
        ``(uses_numbers, correct)``.
    """
    if expression is None or len(expression) > MAX_LENGTH:
        return False, False
    try:
        used = sorted(int(digits) for digits in re.findall(r"\d+", expression))
    except ValueError:
        # A run of digits beyond the interpreter's integer-string limit.
        return False, False
    uses_numbers = used == sorted(int(n) for n in numbers)
    if not uses_numbers:
        return False, False
    value = _evaluate(expression)
    if value is None or not math.isfinite(value):
        return True, False
    return True, abs(value - target) < TOLERANCE


def _problem(index: int, numbers: object, target: object) -> dict[str, Any]:
    if isinstance(numbers, str | bytes) or not isinstance(numbers, Sequence):
        raise TypeError(f"problem {index}: numbers must be a sequence of integers")
    values = []
    for value in [*numbers, target]:
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"problem {index}: {value!r} is not an integer")
        values.append(operator.index(value))
    if not numbers or min(values) < 0:
        raise ValueError(
            f"problem {index}: needs at least one number, and no negative value"
        )
    return {
        "index": index,
        "numbers": values[:-1],
        "target": values[-1],
        # d1's question format, verbatim (see the note at SYSTEM_PROMPT).
        "question": f"Numbers: {values[:-1]}\nTarget: {values[-1]}",
    }


@register_task("countdown_prompted")
class CountdownPrompted(PromptedTask):
    """Countdown as zero-shot prompt completion, in the convention of Zhao et
    al. (2025, d1): given numbers and a target, write an arithmetic
    expression that uses each number exactly once and equals the target.

    The request and the decoding are those of the prompted form
    (:class:`~dlmkit.evaluation.tasks.prompted.PromptedTask`): the chat template
    of one user message ``system_prompt + "\n\n" + question`` with the
    question ``"Numbers: [a, b, c]\nTarget: t"``, then ``prefill``, then
    ``gen_length`` free positions, decoded with special tokens kept. The
    answer is scored by :func:`extract_countdown_expression` and
    :func:`check_countdown_answer`. Metrics per example, averaged by the
    task:

    - ``correct``: 1 if the expression uses the numbers and equals the
      target. Its mean is the accuracy the convention reports.
    - ``uses_numbers``: 1 if the expression uses each number exactly once.

    Prompts of different lengths are batched with the runner's left padding
    (``evaluate(..., pad_token_id=...)``); the number of free positions is the
    same for every example.

    Args:
        problems: ``(numbers, target)`` pairs of non-negative integers.
        tokenizer: A tokenizer with ``apply_chat_template``, ``encode`` and
            ``decode`` (a transformers tokenizer of an instruction-tuned
            model). Its class, ``name_or_path`` and the SHA-256 of its chat
            template are recorded.
        gen_length: The number of positions generated after the prompt (the
            convention reports 128, 256 and 512).
        system_prompt: The instruction (by default the convention's,
            :data:`SYSTEM_PROMPT`); recorded by its SHA-256.
        prefill: The text after the generation prompt (``"<reasoning>"``).
        limit: Use only the first ``limit`` problems.

    Raises:
        TypeError: If a number or target is not an integer.
        ValueError: If a problem has no number or a negative value, or
            ``gen_length`` is not positive.
    """

    def __init__(
        self,
        problems: Sequence[tuple[Sequence[int], int]],
        *,
        tokenizer: ChatTokenizer,
        gen_length: int = 256,
        system_prompt: str = SYSTEM_PROMPT,
        prefill: str = PREFILL,
        limit: int | None = None,
    ) -> None:
        super().__init__(
            tokenizer=tokenizer,
            gen_length=gen_length,
            system_prompt=system_prompt,
            prefill=prefill,
        )
        self.problems = [
            _problem(i, numbers, target)
            for i, (numbers, target) in enumerate(list(problems)[:limit])
        ]

    @classmethod
    def from_rows(
        cls,
        rows: Sequence[Mapping[str, Any]],
        *,
        numbers_column: str = "input",
        target_column: str = "output",
        **kwargs: Any,
    ) -> "CountdownPrompted":
        """The task on rows in the format of the convention's test file: the
        numbers as one comma-separated string (``"30,100,93"``) and the
        target as a string or integer (``"23"``). ``kwargs`` go to the
        task."""
        problems = []
        for row in rows:
            numbers = row[numbers_column]
            if isinstance(numbers, str):
                numbers = [int(part) for part in numbers.split(",")]
            target = row[target_column]
            problems.append(
                (numbers, int(target) if isinstance(target, str) else target)
            )
        task = cls(problems, **kwargs)
        task._source = {
            "numbers_column": numbers_column,
            "target_column": target_column,
        }
        return task

    @classmethod
    def from_hub(
        cls,
        repo_id: str,
        *,
        revision: str,
        split: str,
        numbers_column: str = "input",
        target_column: str = "output",
        **kwargs: Any,
    ) -> "CountdownPrompted":
        """The task on a split of a dataset on the Hugging Face Hub, read with
        ``datasets`` (extra ``datasets``) at a fixed revision (a commit id).

        DLMKit does not pin a Countdown dataset: the caller names the
        repository, revision and split, and checks the dataset's licence.
        ``kwargs`` go to the task.
        """
        from dlmkit.data import load_hub_dataset

        dataset = load_hub_dataset(repo_id, revision=revision, split=split)
        rows = [dict(row) for row in dataset]
        task = cls.from_rows(
            rows, numbers_column=numbers_column, target_column=target_column, **kwargs
        )
        task._source = {
            "repo_id": repo_id,
            "revision": revision,
            "split": split,
            "numbers_column": numbers_column,
            "target_column": target_column,
            "num_rows": len(rows),
        }
        return task

    def examples(self) -> list[dict[str, Any]]:
        return [dict(problem) for problem in self.problems]

    def score_answer(self, example: Mapping[str, Any], answer: str) -> dict[str, float]:
        uses, correct = check_countdown_answer(
            extract_countdown_expression(answer), example["numbers"], example["target"]
        )
        return {"correct": float(correct), "uses_numbers": float(uses)}

    def config(self) -> dict[str, Any]:
        return {"num_problems": len(self.problems), **self.prompt_config()}
