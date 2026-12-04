"""Countdown as zero-shot prompt completion.

The convention is that of Zhao et al. (2025), "d1: Scaling Reasoning in
Diffusion Large Language Models via Reinforcement Learning" (arXiv:2504.12216),
which evaluates instruction-tuned diffusion language models on Countdown with
three numbers zero-shot: the problem (the numbers and the target) is put in a
fixed instruction, the chat template is applied, the answer is generated on a
fixed number of positions after it, the last ``\\boxed{...}`` expression is
read from the answer, and the answer is correct when the expression uses each
given number exactly once and evaluates to the target. The prompt, the
extraction and the check are written here from the description of that
procedure; see ``docs/architecture.md`` (section 7, "Countdown") for the
points where the convention leaves room and what DLMKit does there.
"""

import ast
import math
import operator
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from dlmkit.evaluation._prompted import PREFILL, ChatTokenizer, PromptedTask
from dlmkit.evaluation._tasks import register_task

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
"""The largest exponent that the checker evaluates (``**`` is among the
characters the convention allows); a larger one makes the answer incorrect
instead of evaluating a number of unbounded size."""

_ALLOWED = re.compile(r"[\d+\-*/().\s]+")
_EQUATION = re.compile(r"([0-9+\-*/() ]+)=[0-9. ]+")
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

    1. The content of the last ``\\boxed{...}`` (``\\boxed `` up to the next
       ``$``, if that form appears); without ``\\boxed`` (or ``\\fbox``), the
       whole text. If the last ``\\boxed{`` is not closed, the content of the
       first ``<answer>...</answer>`` (stripped), else the whole text.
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
    equation = _EQUATION.search(expression)
    if equation:
        expression = equation.group(1).strip()
    return expression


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
        if isinstance(node.op, ast.Pow) and abs(right) > MAX_EXPONENT:
            raise ValueError("exponent too large")
        result = _BINARY[type(node.op)](left, right)
        if isinstance(result, complex):
            raise ValueError("not a real number")
        return result
    raise ValueError("not an arithmetic expression")


def _evaluate(expression: str) -> float | None:
    if not _ALLOWED.fullmatch(expression):
        return None
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        return float(_value(tree.body))
    except (SyntaxError, ValueError, ArithmeticError, TypeError):
        return None


def check_countdown_answer(
    expression: str | None, numbers: Sequence[int], target: float
) -> tuple[bool, bool]:
    """Whether ``expression`` uses the numbers, and whether it is correct.

    It uses the numbers when the integers it contains (maximal runs of
    digits) are exactly ``numbers`` as a multiset. It is correct when it also
    holds only digits, ``+ - * / ( ) .`` and whitespace, is an arithmetic
    expression (integer and decimal literals, ``+ - * / // **`` and unary
    signs, evaluated with Python's arithmetic) and its value is within
    :data:`TOLERANCE` of ``target``. A division by zero, an exponent above
    :data:`MAX_EXPONENT` or any other expression that does not evaluate makes
    it incorrect.

    Returns:
        ``(uses_numbers, correct)``.
    """
    if expression is None:
        return False, False
    used = sorted(int(digits) for digits in re.findall(r"\d+", expression))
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
        "question": f"Numbers: {values[:-1]}\nTarget: {values[-1]}",
    }


@register_task("countdown_prompted")
class CountdownPrompted(PromptedTask):
    """Countdown as zero-shot prompt completion, in the convention of Zhao et
    al. (2025, d1): given numbers and a target, write an arithmetic
    expression that uses each number exactly once and equals the target.

    The request and the decoding are those of the prompted form
    (:class:`~dlmkit.evaluation._prompted.PromptedTask`): the chat template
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
