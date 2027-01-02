"""The rule of the comparison of the trained adapter with the base model, as
pure functions. The constants are in config.json under ``rule``; README.md
states the rule in words. Percentages throughout.
"""

import math
from collections.abc import Mapping, Sequence
from typing import Any

IMPROVES = "improves"
WORSE = "worse"
NO_DIFFERENCE = "no difference shown"
TRAINING_FAILED = "training failed"
NOT_COMPLETED = "not completed"
"""Not a verdict: the training stopped too often to reach its last step."""


def _mean_and_error(values: Sequence[float]) -> tuple[float, float]:
    mean = math.fsum(values) / len(values)
    variance = math.fsum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return 100 * mean, 100 * math.sqrt(variance / len(values))


def cell(
    adapter: Sequence[float], base: Sequence[float], rule: Mapping[str, Any]
) -> dict[str, Any]:
    """One length: the scores (0 or 1) of the two models on the same problems
    in the same order. ``improves`` when the mean gain is above ``z`` of its
    paired standard errors, ``worse`` when it is below minus that, else ``no
    difference shown``."""
    if len(adapter) != rule["num_examples"] or len(base) != rule["num_examples"]:
        raise ValueError("not the registered number of problems")
    if not set(adapter) | set(base) <= {0, 1}:
        raise ValueError("a score is neither 0 nor 1")
    gain, error = _mean_and_error([a - b for a, b in zip(adapter, base, strict=True)])
    margin = rule["z"] * error
    outcome = NO_DIFFERENCE
    if abs(gain) > margin:
        outcome = IMPROVES if gain > 0 else WORSE
    return {
        "outcome": outcome,
        "gain": gain,
        "gain_standard_error": error,
        "margin": margin,
        "adapter": _mean_and_error(adapter)[0],
        "base": _mean_and_error(base)[0],
        "only_adapter_correct": sum(a > b for a, b in zip(adapter, base, strict=True)),
        "only_base_correct": sum(a < b for a, b in zip(adapter, base, strict=True)),
    }


def verdict(cells: Mapping[int, Mapping[str, Any]], rule: Mapping[str, Any]) -> str:
    """The outcome at the primary length. The other lengths are needed, and do
    not enter."""
    if set(cells) != {rule["primary_length"], *rule["secondary_lengths"]}:
        raise ValueError("not the registered lengths")
    return cells[rule["primary_length"]]["outcome"]
