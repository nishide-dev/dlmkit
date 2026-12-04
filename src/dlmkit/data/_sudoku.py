"""Sudoku training data: the symmetry augmentation, a difficulty-balanced
subset, and the collator that makes the givens context.

A grid is 81 characters in row-major order: digits ``1``-``9``, and in a
puzzle ``0`` or ``.`` at an empty cell (``.`` is the convention of the
Sudoku-Extreme set of Wang et al., 2025, "Hierarchical Reasoning Model";
``0`` that of Ye et al., 2024). Puzzles that these functions return write
empty cells as ``0``.
"""

import itertools
import operator
from collections.abc import Collection, Mapping, Sequence
from typing import Any

import torch
from torch import Tensor

from dlmkit.data._collator import IGNORE_INDEX

CELLS = 81
DIGITS = "123456789"


def _units() -> list[list[int]]:
    rows = [[9 * r + c for c in range(9)] for r in range(9)]
    columns = [[9 * r + c for r in range(9)] for c in range(9)]
    boxes = [
        [9 * (3 * br + r) + 3 * bc + c for r in range(3) for c in range(3)]
        for br in range(3)
        for bc in range(3)
    ]
    return rows + columns + boxes


UNITS = _units()
"""The 27 units of a grid (rows, columns, boxes) as lists of cell indices."""


def _puzzle(puzzle: object) -> str:
    if not isinstance(puzzle, str):
        raise TypeError(f"a puzzle must be a string, got {type(puzzle).__name__}")
    normal = puzzle.replace(".", "0")
    if len(normal) != CELLS or any(ch not in "0" + DIGITS for ch in normal):
        raise ValueError(f"a puzzle must be 81 characters 0-9 or '.', got {puzzle!r}")
    return normal


def _solution(solution: object, puzzle: str) -> str:
    if not isinstance(solution, str):
        raise TypeError(f"a solution must be a string, got {type(solution).__name__}")
    if len(solution) != CELLS or any(ch not in DIGITS for ch in solution):
        raise ValueError(f"a solution must be 81 digits 1-9, got {solution!r}")
    keeps_givens = all(p in ("0", s) for p, s in zip(puzzle, solution, strict=True))
    if not keeps_givens or any(len({solution[i] for i in u}) != 9 for u in UNITS):
        raise ValueError(f"the solution {solution!r} does not solve {puzzle!r}")
    return solution


def _line_permutation(generator: torch.Generator | None) -> list[int]:
    """The three blocks of lines in a random order, and the three lines of each
    block in a random order: the moves that keep every box's lines together."""
    blocks = torch.randperm(3, generator=generator).tolist()
    return [
        3 * block + line
        for block in blocks
        for line in torch.randperm(3, generator=generator).tolist()
    ]


def symmetry_maps(
    *, generator: torch.Generator | None = None
) -> tuple[list[int], list[int]]:
    """A random symmetry of Sudoku, as a map of cells and a map of digits.

    The symmetry transposes the grid with probability 1/2, then permutes the
    bands and the rows within each band, the stacks and the columns within
    each stack, and relabels the digits by a random permutation. Each of
    these moves sends every row, column and box onto a row, column or box, so
    every solved grid is sent to a solved grid (``tests/data/test_sudoku.py``
    checks the units of each drawn map). Draws, in order from ``generator``:
    the transpose, the row order, the column order, the digits.

    Returns:
        ``cells`` and ``digits``: cell ``i`` moves to cell ``cells[i]``, and
        digit ``d`` becomes ``digits[d - 1]``.
    """
    transpose = bool(torch.rand((), generator=generator) < 0.5)
    rows = _line_permutation(generator)
    columns = _line_permutation(generator)
    digits = [d + 1 for d in torch.randperm(9, generator=generator).tolist()]
    cells = [0] * CELLS
    for r in range(9):
        for c in range(9):
            source = (columns[c], rows[r]) if transpose else (rows[r], columns[c])
            cells[9 * source[0] + source[1]] = 9 * r + c
    return cells, digits


def sudoku_symmetry(
    puzzle: str, solution: str, *, generator: torch.Generator | None = None
) -> tuple[str, str]:
    """A puzzle and its solution moved by one random symmetry
    (:func:`symmetry_maps`), applied to both together: the givens move with
    their cells, so the new solution solves the new puzzle, with as many
    givens.

    The augmentation of Wang et al. (2025) for Sudoku-Extreme, also used by
    Helbling et al. (2026), "Flow Reasoning Models". Empty cells may be ``0``
    or ``.``; the returned puzzle writes them as ``0``.

    Raises:
        ValueError: If the puzzle or the solution is malformed, or the
            solution does not solve the puzzle.
    """
    puzzle = _puzzle(puzzle)
    solution = _solution(solution, puzzle)
    cells, digits = symmetry_maps(generator=generator)
    new_puzzle = ["0"] * CELLS
    new_solution = ["0"] * CELLS
    for i, target in enumerate(cells):
        digit = str(digits[int(solution[i]) - 1])
        new_solution[target] = digit
        if puzzle[i] != "0":
            new_puzzle[target] = digit
    return "".join(new_puzzle), "".join(new_solution)


def balanced_subset(
    ratings: Sequence[int] | Tensor,
    count: int,
    *,
    edges: Sequence[int] = (0, 5, 20, 50),
    exclude: Collection[int] = (),
    generator: torch.Generator | None = None,
) -> list[int]:
    """Row indices of a subset drawn equally from difficulty buckets.

    The rows are put in buckets by their rating: ``[edges[0], edges[1])``, ...,
    ``[edges[-1], inf)``. From each bucket, ``max(1, count // buckets)`` rows
    are drawn without replacement (all of a smaller bucket); if that leaves
    fewer than ``count`` rows, the rest are drawn uniformly from the rows not
    yet chosen. The chosen rows are shuffled and the first ``count`` kept. The
    default edges are the rating buckets ("easy", "medium", "hard",
    "extreme") of the difficulty-balanced subsets of Helbling et al. (2026),
    "Flow Reasoning Models" on Sudoku-Extreme, whose ratings count the
    backtracks of a solver. The rule is theirs; the draws come from
    ``generator``, so the rows differ from those of their code.

    Args:
        ratings: One rating per row.
        count: The number of rows.
        edges: Increasing lower edges of the buckets; no rating is below the
            first.
        exclude: Rows never chosen (a held-out set).
        generator: Random number generator.

    Returns:
        ``count`` distinct row indices.

    Raises:
        ValueError: If ``count`` is not positive or exceeds the rows
            available, the edges do not increase, or a rating is below the
            first edge.
    """
    count = operator.index(count)
    if count < 1:
        raise ValueError(f"count must be positive, got {count}")
    bounds = [operator.index(edge) for edge in edges]
    if not bounds or any(a >= b for a, b in itertools.pairwise(bounds)):
        raise ValueError(f"edges must be increasing, got {list(edges)}")
    values = torch.as_tensor(ratings, dtype=torch.int64).flatten()
    if bool((values < bounds[0]).any()):
        raise ValueError(f"a rating is below the first edge {bounds[0]}")
    allowed = torch.ones(values.shape[0], dtype=torch.bool)
    if exclude:
        allowed[torch.as_tensor(sorted(set(exclude)), dtype=torch.int64)] = False
    available = int(allowed.sum())
    if count > available:
        raise ValueError(
            f"cannot choose {count} rows: only {available} rows are available"
        )
    buckets = torch.bucketize(values, torch.tensor(bounds[1:]), right=True)
    per_bucket = max(1, count // len(bounds))
    parts = []
    for bucket in range(len(bounds)):
        members = torch.nonzero((buckets == bucket) & allowed).flatten()
        order = torch.randperm(members.shape[0], generator=generator)
        parts.append(members[order[:per_bucket]])
    chosen = torch.cat(parts)
    if chosen.shape[0] < count:
        allowed[chosen] = False
        rest = torch.nonzero(allowed).flatten()
        order = torch.randperm(rest.shape[0], generator=generator)
        chosen = torch.cat([chosen, rest[order[: count - chosen.shape[0]]]])
    chosen = chosen[torch.randperm(chosen.shape[0], generator=generator)]
    return chosen[:count].tolist()


class SudokuCollator:
    """Batch Sudoku puzzles for training the composed model on their blanks.

    Each example is a mapping with ``puzzle`` and ``solution`` (81-character
    strings, empty cells ``0`` or ``.``). The batch holds ``input_ids``, the
    solution's digit tokens ``[B, 81]``, and ``labels``: ``-100`` at the
    givens, which makes them context (kept clean, attended to, not scored),
    and the solution's tokens at the empty cells, the targets. This is the
    puzzle as a canvas with the givens clamped, the form of
    :class:`~dlmkit.evaluation.SudokuInfilling`.

    With ``symmetry_probability`` above 0, each example is first moved by a
    random symmetry (:func:`sudoku_symmetry`) with that probability, drawn
    from ``generator``: one uniform draw per example decides, then the
    symmetry's draws. Nothing is drawn when the probability is 0. A
    ``DataLoader`` with workers copies the collator, and its generator, into
    each worker: give each worker its own generator, or load in the main
    process, for draws that do not repeat across workers.

    Args:
        digit_token_ids: The token ids of the digits 1 to 9, in order.
        symmetry_probability: The probability of augmenting an example.
        generator: Random number generator of the augmentation.

    Raises:
        ValueError: If the token ids are not nine distinct non-negative
            integers or the probability is not in ``[0, 1]``.
    """

    def __init__(
        self,
        *,
        digit_token_ids: Sequence[int] = tuple(range(1, 10)),
        symmetry_probability: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> None:
        ids = [operator.index(value) for value in digit_token_ids]
        if len(ids) != 9 or len(set(ids)) != 9 or min(ids) < 0:
            raise ValueError(
                f"digit_token_ids must be nine distinct non-negative ids, got {ids}"
            )
        if not 0.0 <= symmetry_probability <= 1.0:
            raise ValueError(
                f"symmetry_probability must be in [0, 1], got {symmetry_probability}"
            )
        self.digit_token_ids = ids
        self.symmetry_probability = float(symmetry_probability)
        self.generator = generator

    def __call__(self, examples: Sequence[Mapping[str, Any]]) -> dict[str, Tensor]:
        if not examples:
            raise ValueError("no examples to collate")
        input_ids: list[list[int]] = []
        labels: list[list[int]] = []
        for example in examples:
            puzzle = _puzzle(example["puzzle"])
            solution = _solution(example["solution"], puzzle)
            if self.symmetry_probability > 0 and bool(
                torch.rand((), generator=self.generator) < self.symmetry_probability
            ):
                puzzle, solution = sudoku_symmetry(
                    puzzle, solution, generator=self.generator
                )
            tokens = [self.digit_token_ids[int(ch) - 1] for ch in solution]
            input_ids.append(tokens)
            labels.append(
                [
                    IGNORE_INDEX if given != "0" else token
                    for given, token in zip(puzzle, tokens, strict=True)
                ]
            )
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }
