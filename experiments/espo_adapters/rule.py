"""The rule of the comparison with ESPO's published accuracies, as pure
functions. The constants are in config.json under ``rule``; README.md states
the rule in words. Percentages throughout.
"""

import math
from collections.abc import Mapping, Sequence
from typing import Any


def example_scores(task: str, rows: Sequence[Mapping[str, float]]) -> list[float]:
    """The score of each problem, whose mean is the published metric: 1 for a
    correct Countdown answer; for Sudoku the share of the puzzle's empty cells
    that are right (every puzzle of the test has eight, so that the mean over
    the puzzles is the share over all cells)."""
    if task == "countdown":
        return [row["correct"] for row in rows]
    if len({row["empty_cells"] for row in rows}) != 1:
        raise ValueError("the puzzles have different numbers of empty cells")
    return [row["correct_cells"] / row["empty_cells"] for row in rows]


def margin(published: float, rule: Mapping[str, Any]) -> float:
    """``z`` binomial standard errors at the published accuracy, for the
    number of problems. For Sudoku this is the largest value the standard
    error of a mean of scores in [0, 1] can have (a puzzle all right or all
    wrong)."""
    p = published / 100
    return 100 * rule["z"] * math.sqrt(p * (1 - p) / rule["num_examples"])


def _mean_and_error(values: Sequence[float]) -> tuple[float, float]:
    mean = math.fsum(values) / len(values)
    variance = math.fsum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return 100 * mean, 100 * math.sqrt(variance / len(values))


def cell(
    published: float,
    adapter: Sequence[float],
    base: Sequence[float],
    rule: Mapping[str, Any],
) -> dict[str, Any]:
    """One task at one length. ``no conclusion`` when the adapter's gain over
    the base model on the same problems is not above ``z`` of its standard
    errors; otherwise ``agrees`` when the accuracy is within :func:`margin` of
    the published one, else ``differs``."""
    if len(adapter) != rule["num_examples"] or len(base) != rule["num_examples"]:
        raise ValueError("not the registered number of problems")
    accuracy, error = _mean_and_error(adapter)
    base_accuracy, base_error = _mean_and_error(base)
    gain, gain_error = _mean_and_error(
        [a - b for a, b in zip(adapter, base, strict=True)]
    )
    allowed = margin(published, rule)
    difference = accuracy - published
    if gain <= rule["z"] * gain_error:
        outcome = "no conclusion"
    else:
        outcome = "agrees" if abs(difference) <= allowed else "differs"
    return {
        "outcome": outcome,
        "published": published,
        "adapter": accuracy,
        "difference": difference,
        "margin": allowed,
        "adapter_standard_error": error,
        "base": base_accuracy,
        "base_standard_error": base_error,
        "gain": gain,
        "gain_standard_error": gain_error,
    }


def verdict(cells: Mapping[str, Mapping[str, Any]]) -> str:
    """``differs`` if a cell differs, else ``no conclusion`` if a cell has
    none, else ``agrees``."""
    outcomes = {c["outcome"] for c in cells.values()}
    for outcome in ("differs", "no conclusion"):
        if outcome in outcomes:
            return outcome
    return "agrees"
