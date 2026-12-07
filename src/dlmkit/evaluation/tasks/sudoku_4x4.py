"""4 x 4 Sudoku as zero-shot prompt completion.

The convention is that of Zhao et al. (2025), "d1: Scaling Reasoning in
Diffusion Large Language Models via Reinforcement Learning" (arXiv:2504.12216),
the Sudoku setting used with instruction-tuned diffusion language models of
LLM scale: a 4 x 4 puzzle as 16 digits in row-major order (``0`` at an empty
cell) in a text instruction, the chat template, a fixed number of positions
for the answer, the 16-character solution read from the answer text, and the
share of the puzzles' empty cells filled with the reference digit, pooled
over all puzzles. It differs from the 9 x 9 fixed-position infilling task
(``sudoku_infilling``) in grid, input form and metric; their numbers are not
comparable. The prompt, the extraction and the scoring are written here from
the description of the convention's procedure
(``docs/concepts/evaluation/benchmarks.md``, "Sudoku").
"""

import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

import torch

from dlmkit.evaluation._tasks import TaskScores, register_task
from dlmkit.evaluation.tasks.prompted import PREFILL, ChatTokenizer, PromptedTask

CELLS = 16
DIGITS = "1234"

# Third-party material: the instruction text
# (SYSTEM_PROMPT), the question format (in Sudoku4x4Prompted.examples) and
# the answer patterns (_ANSWER_PATTERNS) are copied verbatim from d1
# (https://github.com/dllm-reasoning/d1, commit
# faf85d6dcea40477c722c467023c73b08a46cb82; eval/sudoku.py and
# eval/parse_and_get_acc.py), because the convention
# is defined by these exact strings. d1 is licensed under the Apache License,
# Version 2.0 (the licence of DLMKit, in LICENSE). Its repository carries no
# copyright notice and no NOTICE file; its authors are those of Zhao et al.
# (2025). THIRD_PARTY_NOTICES.md lists this material.
SYSTEM_PROMPT = (
    "\nPlease solve the following 4x4 Sudoku puzzle. The puzzle is provided as "
    "a 16-character string reading left-to-right, top-to-bottom, where '0' "
    "represents empty cells.\n\nRules:\n- Fill empty cells with digits 1-4\n"
    "- Each row must contain digits 1-4 exactly once\n- Each column must "
    "contain digits 1-4 exactly once\n- Each 2x2 box must contain digits 1-4 "
    "exactly once\n\nImportant: Your solution must be a COMPLETE 16-character "
    "string with only the digits 1-4, representing your final solved grid.\n\n"
    "Respond in this exact format:\n<reasoning>\nYour step-by-step solving "
    "process\n</reasoning>\n<answer>\n[16-character solution string with no "
    "spaces or separators]\n</answer>\n"
)
"""The instruction of the convention, put before the question in the user's
message (its leading and trailing newlines included)."""

COMPLETION_TEMPLATE = "\n</reasoning>\n<answer>\n{solution}\n</answer>"
"""The default target completion of :meth:`Sudoku4x4Prompted.training_pair`:
after the prefilled ``<reasoning>``, an empty reasoning and the solution in
the answer format the instruction asks for."""

# The answer is the first non-blank capture of these patterns, tried in
# order on the decoded text (with "." matching newlines): digits and spaces
# in a fenced block after "<answer>"; the text between "<answer>" and the
# first "</answer>", "<|eot_id|>" or "<|endoftext|>"; the text after
# "</answer>" up to one of those markers or the end; 16 digits right before
# "</answer>"; 16 digits standing alone.
# The patterns are d1's, verbatim (see the note at SYSTEM_PROMPT).
_ANSWER_PATTERNS = tuple(
    re.compile(pattern, re.DOTALL)
    for pattern in (
        r"<answer>.*?```\s*([\d\s]+)```",
        r"<answer>(.*?)(?:<\|eot_id\|>|<\|endoftext\|>|</answer>)",
        r"</answer>\s*(.*?)(?:<\|eot_id\|>|<\|endoftext\|>|$)",
        r".*?(\d{16})\s*</answer>",
        r"\b(\d{16})\b",
    )
)


def _units() -> list[list[int]]:
    rows = [[4 * r + c for c in range(4)] for r in range(4)]
    columns = [[4 * r + c for r in range(4)] for c in range(4)]
    boxes = [
        [4 * (2 * br + r) + 2 * bc + c for r in range(2) for c in range(2)]
        for br in range(2)
        for bc in range(2)
    ]
    return rows + columns + boxes


_UNITS = _units()


def _check(name: str, grid: object, allowed: str) -> str:
    if not isinstance(grid, str):
        raise TypeError(f"{name} must be a string of 16 digits")
    if len(grid) != CELLS or any(ch not in allowed for ch in grid):
        raise ValueError(f"{name} must be 16 of the digits {allowed!r}, got {grid!r}")
    return grid


def is_solution_4x4(puzzle: str, grid: str) -> bool:
    """Whether ``grid`` solves the 4 x 4 ``puzzle``: 16 digits 1-4, each
    row, column and 2 x 2 box holding each digit once, every given kept."""
    _check("puzzle", puzzle, "0" + DIGITS)
    if len(grid) != CELLS or any(ch not in DIGITS for ch in grid):
        return False
    if any(p != "0" and p != g for p, g in zip(puzzle, grid, strict=True)):
        return False
    return all(len({grid[i] for i in unit}) == 4 for unit in _UNITS)


def generate_sudoku_4x4(
    count: int, *, blanks: int, generator: torch.Generator
) -> tuple[list[str], list[str]]:
    """Valid 4 x 4 grids and puzzles made from them, for tests and training
    pools: the pattern ``(2 (r mod 2) + floor(r / 2) + c) mod 4`` with its
    digits relabelled, its rows permuted within each band of two, its bands
    permuted, its columns permuted within each stack of two and its stacks
    permuted, all from ``generator``; ``blanks`` cells chosen from
    ``generator`` are emptied. A puzzle's solution need not be unique.

    Returns:
        The puzzles and their solutions, as 16-digit strings.
    """
    if not 0 < blanks <= CELLS:
        raise ValueError(f"blanks must be in [1, 16], got {blanks}")

    def perm(n: int) -> list[int]:
        return torch.randperm(n, generator=generator).tolist()

    puzzles: list[str] = []
    solutions: list[str] = []
    for _ in range(count):
        digits = perm(4)
        rows = [2 * band + r for band in perm(2) for r in perm(2)]
        cols = [2 * stack + c for stack in perm(2) for c in perm(2)]
        solution = "".join(
            str(digits[(2 * (r % 2) + r // 2 + c) % 4] + 1) for r in rows for c in cols
        )
        empty = set(torch.randperm(CELLS, generator=generator)[:blanks].tolist())
        puzzles.append(
            "".join("0" if i in empty else ch for i, ch in enumerate(solution))
        )
        solutions.append(solution)
    return puzzles, solutions


def extract_sudoku_answer(text: str) -> str:
    """The solution string an answer gives, read as the convention reads it:
    the first non-blank capture of the answer patterns (see the module), with
    every whitespace character removed; ``""`` when none matches. The
    string is not checked to be digits."""
    for pattern in _ANSWER_PATTERNS:
        match = pattern.search(text)
        if match and match.group(1).strip():
            return re.sub(r"\s", "", match.group(1).strip())
    return ""


def score_sudoku_answer(puzzle: str, solution: str, answer: str) -> tuple[int, int]:
    """``(correct, empty)``: the puzzle's empty cells, and those where the
    answer string holds the reference digit. An answer shorter than 16
    characters is padded with ``0`` and a longer one cut to 16; an empty
    answer fills nothing."""
    empty = [i for i, ch in enumerate(puzzle) if ch == "0"]
    if not answer:
        return 0, len(empty)
    grid = answer.ljust(CELLS, "0")[:CELLS]
    return sum(grid[i] == solution[i] for i in empty), len(empty)


@register_task("sudoku_4x4_prompted")
class Sudoku4x4Prompted(PromptedTask):
    """4 x 4 Sudoku as zero-shot prompt completion, in the convention of Zhao
    et al. (2025, d1).

    The request and the decoding are those of the prompted form
    (:class:`~dlmkit.evaluation.tasks.prompted.PromptedTask`): the chat template
    of one user message ``system_prompt + "\\n\\n" + question``, with the
    question ``"Solve the following Sudoku puzzle: <16 digits>\\n"``, then
    ``prefill``, then ``gen_length`` free positions, decoded with special
    tokens kept. The answer string is read by :func:`extract_sudoku_answer`
    and scored by :func:`score_sudoku_answer`. Metrics:

    - ``cell_accuracy``: the empty cells filled with the reference digit,
      divided by the empty cells, both summed over all puzzles (the
      convention's number).
    - ``solved``: the share of puzzles with every empty cell right.
    - ``answer_found``: the share of answers from which a nonempty answer
      string was extracted (it is not checked to be 16 digits).

    Per example: ``correct_cells``, ``empty_cells``, ``solved`` and
    ``answer_found``.

    Args:
        puzzles: 16-digit strings, ``0`` at an empty cell, each with one.
        solutions: Their solutions, 16 digits 1-4 that solve the puzzle.
        tokenizer: A tokenizer with ``apply_chat_template``, ``encode`` and
            ``decode`` (a transformers tokenizer of an instruction-tuned
            model); its class, ``name_or_path`` and chat template's SHA-256
            are recorded.
        gen_length: The positions generated after the prompt (the convention
            reports 128, 256 and 512).
        system_prompt: The instruction (:data:`SYSTEM_PROMPT` by default).
        prefill: The text after the generation prompt (``"<reasoning>"``).
        limit: Use only the first ``limit`` puzzles.

    Raises:
        ValueError: For a malformed puzzle or solution, a puzzle without an
            empty cell, a solution that does not solve its puzzle, or
            different numbers of puzzles and solutions.
    """

    def __init__(
        self,
        puzzles: Sequence[str],
        solutions: Sequence[str],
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
        if isinstance(puzzles, str) or isinstance(solutions, str):
            raise TypeError("puzzles and solutions must be sequences of strings")
        puzzles = list(puzzles)[:limit]
        solutions = list(solutions)[:limit]
        if len(puzzles) != len(solutions):
            raise ValueError(f"{len(puzzles)} puzzles but {len(solutions)} solutions")
        for index, (puzzle, solution) in enumerate(
            zip(puzzles, solutions, strict=True)
        ):
            _check(f"puzzle {index}", puzzle, "0" + DIGITS)
            _check(f"solution {index}", solution, DIGITS)
            if "0" not in puzzle:
                raise ValueError(f"puzzle {index} has no empty cell")
            if not is_solution_4x4(puzzle, solution):
                raise ValueError(f"solution {index} does not solve its puzzle")
        self.puzzles = puzzles
        self.solutions = solutions

    @classmethod
    def from_rows(
        cls,
        rows: Iterable[Mapping[str, Any]],
        *,
        puzzle_column: str = "Puzzle",
        solution_column: str = "Solution",
        **kwargs: Any,
    ) -> "Sudoku4x4Prompted":
        """The task on rows with the convention's column names (``Puzzle``,
        ``Solution``; read the digits as strings, so that a leading ``0``
        is kept). ``kwargs`` go to the task."""
        rows = list(rows)
        task = cls(
            [row[puzzle_column] for row in rows],
            [row[solution_column] for row in rows],
            **kwargs,
        )
        task._source = {
            "puzzle_column": puzzle_column,
            "solution_column": solution_column,
        }
        return task

    @classmethod
    def from_hub(
        cls,
        repo_id: str,
        *,
        revision: str,
        split: str,
        puzzle_column: str = "Puzzle",
        solution_column: str = "Solution",
        **kwargs: Any,
    ) -> "Sudoku4x4Prompted":
        """The task on a split of a dataset on the Hugging Face Hub, read with
        ``datasets`` (extra ``datasets``) at a fixed revision (a commit id).

        DLMKit does not pin a 4 x 4 Sudoku dataset: the caller names the
        repository, revision and split, and checks the dataset's licence.
        ``kwargs`` go to the task.
        """
        from dlmkit.data import load_hub_dataset

        dataset = load_hub_dataset(repo_id, revision=revision, split=split)
        rows = [dict(row) for row in dataset]
        task = cls.from_rows(
            rows, puzzle_column=puzzle_column, solution_column=solution_column, **kwargs
        )
        task._source = {
            "repo_id": repo_id,
            "revision": revision,
            "split": split,
            "puzzle_column": puzzle_column,
            "solution_column": solution_column,
            "num_rows": len(rows),
        }
        return task

    def examples(self) -> list[dict[str, Any]]:
        return [
            {
                "index": i,
                "puzzle": p,
                "solution": s,
                # d1's question format, verbatim (see the note at SYSTEM_PROMPT).
                "question": f"Solve the following Sudoku puzzle: {p}\n",
            }
            for i, (p, s) in enumerate(zip(self.puzzles, self.solutions, strict=True))
        ]

    def score_answer(self, example: Mapping[str, Any], answer: str) -> dict[str, float]:
        extracted = extract_sudoku_answer(answer)
        correct, empty = score_sudoku_answer(
            example["puzzle"], example["solution"], extracted
        )
        return {
            "correct_cells": float(correct),
            "empty_cells": float(empty),
            "solved": float(correct == empty),
            "answer_found": float(bool(extracted)),
        }

    def aggregate(self, scores: Sequence[TaskScores]) -> dict[str, float]:
        rows = [row for batch in scores for row in batch.per_example]
        empty = sum(row["empty_cells"] for row in rows)
        return {
            "cell_accuracy": sum(row["correct_cells"] for row in rows) / empty,
            "solved": sum(row["solved"] for row in rows) / len(rows),
            "answer_found": sum(row["answer_found"] for row in rows) / len(rows),
        }

    def config(self) -> dict[str, Any]:
        return {"num_puzzles": len(self.puzzles), **self.prompt_config()}

    def training_pair(
        self,
        example: Mapping[str, Any],
        *,
        completion_template: str = COMPLETION_TEMPLATE,
    ) -> dict[str, str]:
        """The prompt and a target completion of one example as text,
        ``{"prompt": ..., "completion": ...}``: the prompt is
        :meth:`prompt_text`, the completion ``completion_template`` with the
        solution in place of ``{solution}`` (scored as solving the puzzle).
        """
        return {
            "prompt": self.prompt_text(example),
            "completion": completion_template.format(solution=example["solution"]),
        }

    def training_pairs(
        self,
        *,
        exclude: Iterable[str] = (),
        completion_template: str = COMPLETION_TEMPLATE,
    ) -> list[dict[str, str]]:
        """:meth:`training_pair` of every example whose puzzle is not in
        ``exclude`` (for example ``test_task.puzzles``), so that a training
        pool built from another source keeps no puzzle of the test set. The
        puzzles are compared as strings; a puzzle is excluded however often
        it occurs."""
        held_out = set(exclude)
        return [
            self.training_pair(example, completion_template=completion_template)
            for example in self.examples()
            if example["puzzle"] not in held_out
        ]
