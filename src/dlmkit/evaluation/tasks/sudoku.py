"""Sudoku as fixed-position infilling.

The grid is the canvas: a 9 x 9 puzzle is a string of 81 digits in
row-major order, ``0`` at an empty cell; the givens are fixed positions and
the empty cells are generated; the metric is the share of puzzles solved.
This is the request form and metric of the small-model structured-reasoning
line evaluated on Sudoku-Extreme (Wang et al., 2025, the Hierarchical
Reasoning Model) and on the set of Shah et al. (2024) used by Kim et al.
(2025): models trained from scratch on 81-token grids with the clues
clamped, scored by the exact solve rate. Ye et al. (2024), "Beyond
Autoregression: Discrete Diffusion for Complex Reasoning and Planning", use
the same 81-digit strings (the column names ``quizzes`` and ``solutions`` of
the Kaggle "1 million Sudoku games" set) but generate the solution after the
puzzle as a prompt. LLM-scale diffusion models are evaluated on other
conventions (4 x 4 grids in a text prompt; see ``sudoku_4x4_prompted``). The
conventions are compared in ``docs/concepts/evaluation/benchmarks.md``
("Sudoku").
"""

import hashlib
import json
import math
import operator
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor

from dlmkit.evaluation._tasks import (
    GenerationRequest,
    GenerationTask,
    TaskScores,
    register_task,
)

CELLS = 81
"""The cells of a 9 x 9 grid, the length of the canvas."""
DIGITS = "123456789"


def _check_grid(name: str, grid: object, *, blanks: bool) -> str:
    if not isinstance(grid, str):
        raise TypeError(
            f"{name} must be a string of 81 digits, got {type(grid).__name__}"
        )
    allowed = "0" + DIGITS if blanks else DIGITS
    if len(grid) != CELLS or any(ch not in allowed for ch in grid):
        what = "digits 0-9 (0 at an empty cell)" if blanks else "digits 1-9"
        raise ValueError(f"{name} must be 81 {what}, got {grid!r}")
    return grid


def _units() -> list[list[int]]:
    rows = [[9 * r + c for c in range(9)] for r in range(9)]
    columns = [[9 * r + c for r in range(9)] for c in range(9)]
    boxes = [
        [9 * (3 * br + r) + 3 * bc + c for r in range(3) for c in range(3)]
        for br in range(3)
        for bc in range(3)
    ]
    return rows + columns + boxes


_UNITS = _units()


def is_solution(puzzle: str, grid: str) -> bool:
    """Whether ``grid`` (81 characters) solves ``puzzle``: every cell holds a
    digit 1-9, every row, column and 3 x 3 box holds each digit once, and
    every given of the puzzle is kept.

    Raises:
        ValueError: If ``puzzle`` is not 81 digits 0-9.
    """
    _check_grid("puzzle", puzzle, blanks=True)
    if len(grid) != CELLS or any(ch not in DIGITS for ch in grid):
        return False
    if any(p != "0" and p != g for p, g in zip(puzzle, grid, strict=True)):
        return False
    return all(len({grid[i] for i in unit}) == 9 for unit in _UNITS)


def generate_sudoku(
    count: int, *, blanks: int, generator: torch.Generator
) -> tuple[list[str], list[str]]:
    """Valid Sudoku grids and puzzles made from them, for tests and small runs.

    Each solution is the pattern ``(3 (r mod 3) + floor(r / 3) + c) mod 9``
    with its digits relabelled, its rows permuted within each band, its bands
    permuted, its columns permuted within each stack and its stacks permuted,
    all from ``generator``; ``blanks`` cells chosen from ``generator`` are
    emptied. The puzzles are valid but their solution need not be unique, and
    the grids do not cover every Sudoku: they are not a benchmark.

    Returns:
        The puzzles and their solutions, as 81-digit strings.
    """
    if not 0 < blanks <= CELLS:
        raise ValueError(f"blanks must be in [1, 81], got {blanks}")

    def perm(n: int) -> list[int]:
        return torch.randperm(n, generator=generator).tolist()

    puzzles: list[str] = []
    solutions: list[str] = []
    for _ in range(count):
        digits = perm(9)
        rows = [3 * band + r for band in perm(3) for r in perm(3)]
        cols = [3 * stack + c for stack in perm(3) for c in perm(3)]
        grid = [
            str(digits[(3 * (r % 3) + r // 3 + c) % 9] + 1) for r in rows for c in cols
        ]
        solution = "".join(grid)
        empty = set(torch.randperm(CELLS, generator=generator)[:blanks].tolist())
        puzzle = "".join("0" if i in empty else ch for i, ch in enumerate(solution))
        puzzles.append(puzzle)
        solutions.append(solution)
    return puzzles, solutions


@register_task("sudoku_infilling")
class SudokuInfilling(GenerationTask):
    """9 x 9 Sudoku as fixed-position infilling: 81-digit puzzles with ``0``
    at the empty cells (another character with ``blank`` when read from a
    table), the givens fixed and the empty cells generated.

    Each example is a puzzle and, if known, its solution. The request is a
    canvas of 81 positions: the givens are fixed to their digits' tokens and
    the empty cells are free. The generated grid is read back through
    ``digit_token_ids``; a position whose token is not a digit's makes the
    grid invalid. Metrics per example, averaged by the task:

    - ``solved``: 1 if the grid solves the puzzle (:func:`is_solution`), else
      0. Its mean is the solve rate of the conventions above.
    - ``exact_match`` (with solutions): 1 if the grid equals the reference
      solution. For a puzzle with one solution it equals ``solved``.
    - ``cell_accuracy`` (with solutions): the share of the empty cells that
      hold the reference digit.

    Args:
        puzzles: 81-digit strings, ``0`` at an empty cell.
        solutions: The solutions, 81 digits 1-9 each, or ``None``.
        digit_token_ids: The token ids of the digits 1 to 9, in order (by
            default 1 to 9, a vocabulary in which a digit is its own id).
        limit: Use only the first ``limit`` puzzles.

    Raises:
        ValueError: For a malformed puzzle or solution, a solution that does
            not solve its puzzle, a puzzle without an empty cell, or token ids
            that are not nine distinct non-negative integers.
    """

    def __init__(
        self,
        puzzles: Sequence[str],
        solutions: Sequence[str] | None = None,
        *,
        digit_token_ids: Sequence[int] = tuple(range(1, 10)),
        limit: int | None = None,
    ) -> None:
        if isinstance(puzzles, str):
            raise TypeError("puzzles must be a sequence of strings, not a string")
        puzzles = list(puzzles)[:limit]
        if solutions is not None:
            if isinstance(solutions, str):
                raise TypeError("solutions must be a sequence of strings, not a string")
            solutions = list(solutions)[:limit]
            if len(solutions) != len(puzzles):
                raise ValueError(
                    f"{len(puzzles)} puzzles but {len(solutions)} solutions"
                )
        ids = []
        for value in digit_token_ids:
            if isinstance(value, bool):
                raise TypeError(f"digit_token_ids must hold integers, got {value!r}")
            ids.append(operator.index(value))
        if len(ids) != 9 or len(set(ids)) != 9 or min(ids) < 0:
            raise ValueError(
                f"digit_token_ids must be nine distinct non-negative ids, got {ids}"
            )
        for index, puzzle in enumerate(puzzles):
            _check_grid(f"puzzle {index}", puzzle, blanks=True)
            if "0" not in puzzle:
                raise ValueError(f"puzzle {index} has no empty cell")
            if solutions is not None:
                _check_grid(f"solution {index}", solutions[index], blanks=False)
                if not is_solution(puzzle, solutions[index]):
                    raise ValueError(f"solution {index} does not solve its puzzle")
        self.puzzles = puzzles
        self.solutions = solutions
        self.digit_token_ids = ids
        self._digit_of = {token: DIGITS[i] for i, token in enumerate(ids)}
        self._source: dict[str, Any] | None = None

    @classmethod
    def from_dataset(
        cls,
        dataset: Any,
        *,
        puzzle_column: str = "quizzes",
        solution_column: str | None = "solutions",
        rows: Sequence[int] | None = None,
        blank: str = "0",
        **kwargs: Any,
    ) -> "SudokuInfilling":
        """The task on the rows of a table: a ``datasets.Dataset``, or any
        mapping of column names to sequences. The default column names are
        those of the Kaggle set that Ye et al. use; ``blank`` is the
        character of an empty cell in the puzzles (``"."`` in
        Sudoku-Extreme's ``question`` column), read as ``0``.

        ``rows`` chooses the rows, in that order (for example a fixed subset
        of a large test split), before ``limit``; their number and the
        SHA-256 of their JSON list go to the provenance.
        """
        if not isinstance(blank, str) or len(blank) != 1 or blank in DIGITS:
            raise ValueError(
                f"blank must be one character other than 1-9, got {blank!r}"
            )
        source: dict[str, Any] = {
            "puzzle_column": puzzle_column,
            "solution_column": solution_column,
            "blank": blank,
        }
        columns = [puzzle_column] + (
            [] if solution_column is None else [solution_column]
        )
        if rows is not None:
            chosen = [operator.index(row) for row in rows]
            if hasattr(dataset, "select"):
                dataset = dataset.select(chosen)
            else:
                dataset = {c: [dataset[c][row] for row in chosen] for c in columns}
            encoded = json.dumps(chosen, separators=(",", ":")).encode()
            source["num_selected_rows"] = len(chosen)
            source["selected_rows_sha256"] = hashlib.sha256(encoded).hexdigest()
        puzzles = [str(p).replace(blank, "0") for p in dataset[puzzle_column]]
        solutions = None if solution_column is None else list(dataset[solution_column])
        task = cls(puzzles, solutions, **kwargs)
        task._source = source
        return task

    @classmethod
    def from_hub(
        cls,
        repo_id: str,
        *,
        revision: str,
        split: str,
        puzzle_column: str = "quizzes",
        solution_column: str | None = "solutions",
        rows: Sequence[int] | None = None,
        dataset_options: Mapping[str, Any] | None = None,
        blank: str = "0",
        **kwargs: Any,
    ) -> "SudokuInfilling":
        """The task on a split of a dataset on the Hugging Face Hub, read with
        ``datasets`` (extra ``datasets``) at a fixed revision.

        DLMKit does not pin a Sudoku dataset: the caller names the repository,
        the revision (a commit id, so that the examples do not change) and the
        split, and checks the dataset's licence. ``rows`` and ``blank`` are as
        in :meth:`from_dataset`; ``dataset_options`` go to
        ``datasets.load_dataset`` (for example ``features`` or
        ``cache_dir``); ``kwargs`` go to the task. For example, Sudoku-Extreme
        (``sapientinc/sudoku-extreme``, whose dataset card declares no
        licence) at the commit DLMKit's validation used. Its CSV files need
        the column types: ``datasets`` would read the 81-digit answers as
        integers, which overflow::

            features = datasets.Features(
                {
                    "source": datasets.Value("string"),
                    "question": datasets.Value("string"),
                    "answer": datasets.Value("string"),
                    "rating": datasets.Value("int64"),
                }
            )
            SudokuInfilling.from_hub(
                "sapientinc/sudoku-extreme",
                revision="58942f96baeb572ca3127e2a9e9c70f330783d6b",
                split="test",
                puzzle_column="question",
                solution_column="answer",
                blank=".",
                dataset_options={"features": features},
            )
        """
        from dlmkit.data import load_hub_dataset

        dataset = load_hub_dataset(
            repo_id, revision=revision, split=split, **(dataset_options or {})
        )
        task = cls.from_dataset(
            dataset,
            puzzle_column=puzzle_column,
            solution_column=solution_column,
            rows=rows,
            blank=blank,
            **kwargs,
        )
        task._source = {
            "blank": blank,
            "repo_id": repo_id,
            "revision": revision,
            "split": split,
            **(task._source or {}),
            "num_rows": len(dataset[puzzle_column]),
        }
        return task

    def provenance(self) -> dict[str, Any]:
        """The number and SHA-256 of the examples used and, for a task read
        from a table or the Hub, its columns and (Hub) repository, revision,
        split and number of rows read (``limit`` may use fewer)."""
        return {**super().provenance(), **(self._source or {})}

    def examples(self) -> list[dict[str, Any]]:
        solutions = self.solutions or [None] * len(self.puzzles)
        return [
            {"index": i, "puzzle": p, "solution": s}
            for i, (p, s) in enumerate(zip(self.puzzles, solutions, strict=True))
        ]

    def request(self, example: Mapping[str, Any]) -> GenerationRequest:
        puzzle = example["puzzle"]
        given = torch.tensor([ch != "0" for ch in puzzle])
        ids = torch.tensor(
            [
                self.digit_token_ids[DIGITS.index(ch)]
                if ch != "0"
                else self.digit_token_ids[0]
                for ch in puzzle
            ]
        )
        return GenerationRequest(seq_len=CELLS, prompt_ids=ids, prompt_mask=given)

    def decode(self, tokens: Tensor) -> str:
        """The grid of one generated sequence (``?`` at a non-digit token)."""
        return "".join(self._digit_of.get(int(token), "?") for token in tokens.tolist())

    def score(
        self, examples: Sequence[Mapping[str, Any]], tokens: Tensor
    ) -> TaskScores:
        rows: list[dict[str, float]] = []
        for example, sequence in zip(examples, tokens, strict=True):
            grid = self.decode(sequence)
            puzzle = example["puzzle"]
            row = {"solved": float(is_solution(puzzle, grid))}
            solution = example.get("solution")
            if solution is not None:
                row["exact_match"] = float(grid == solution)
                empty = [i for i, ch in enumerate(puzzle) if ch == "0"]
                right = sum(grid[i] == solution[i] for i in empty)
                row["cell_accuracy"] = right / len(empty) if empty else math.nan
            rows.append(row)
        return TaskScores(per_example=rows)

    def config(self) -> dict[str, Any]:
        return {
            "num_puzzles": len(self.puzzles),
            "with_solutions": self.solutions is not None,
            "digit_token_ids": self.digit_token_ids,
        }
