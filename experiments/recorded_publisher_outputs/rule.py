"""The rule of the comparison with recorded publishers' outputs, as pure
functions. The constants are in config.json under ``rule``; README.md states
the rule in words. Everything is computed in float64.
"""

import math
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor

CHUNK = 1 << 24
BLOCK = 1 << 16


def scale(reference: Tensor, floor: float) -> float:
    """``max(RMS(reference), floor)``. The squares are summed exactly rounded
    in blocks of a fixed length, so that the value does not depend on the
    number of threads."""
    flat = reference.reshape(-1)
    blocks = [
        math.fsum(flat[i : i + BLOCK].double().square().tolist())
        for i in range(0, len(flat), BLOCK)
    ]
    return max(math.sqrt(math.fsum(blocks) / len(flat)), floor)


def compare(
    reference: Tensor, actual: Tensor, rule: Mapping[str, float]
) -> dict[str, Any]:
    """Judge every element of ``actual`` against ``reference``.

    With ``s`` the :func:`scale` of the reference and ``d`` the absolute
    difference, an element passes when ``d <= alpha s + rho |r|`` and fails
    when ``d > alpha_fail s + rho_fail |r|``. The outcome is ``fail`` if an
    element fails, ``pass`` if every element passes, else ``inconclusive``.
    ``largest`` (``max d / s``) is reported and not judged.

    Raises:
        ValueError: If the shapes differ, a tensor is empty or not float32,
            or a value is not finite.
    """
    if reference.shape != actual.shape or not reference.numel():
        raise ValueError(f"shapes {tuple(reference.shape)}, {tuple(actual.shape)}")
    for side in (reference, actual):
        if side.dtype != torch.float32 or not bool(side.isfinite().all()):
            raise ValueError("a side is not float32 or holds a value not finite")
    s = scale(reference, rule["scale_floor"])
    passed = failed = 0
    largest = 0.0
    r_flat, a_flat = reference.reshape(-1), actual.reshape(-1)
    for i in range(0, len(r_flat), CHUNK):
        r = r_flat[i : i + CHUNK].double()
        d = (a_flat[i : i + CHUNK].double() - r).abs()
        r = r.abs()
        passed += int((d <= rule["alpha"] * s + rule["rho"] * r).sum())
        failed += int((d > rule["alpha_fail"] * s + rule["rho_fail"] * r).sum())
        largest = max(largest, float(d.max()))
    size = len(r_flat)
    outcome = "fail" if failed else "pass" if passed == size else "inconclusive"
    return {
        "elements": size,
        "passed": passed,
        "failed": failed,
        "scale": s,
        "largest": largest / s,
        "outcome": outcome,
    }


def combined(outcomes: Sequence[str]) -> str:
    """``fail`` if one is, ``pass`` if all are, else ``inconclusive``.

    Raises:
        ValueError: If there is no outcome.
    """
    if not outcomes:
        raise ValueError("no outcomes")
    if "fail" in outcomes:
        return "fail"
    return "pass" if set(outcomes) == {"pass"} else "inconclusive"


def noise_error(reference: Tensor, actual: Tensor, floor: float) -> float:
    """The largest ``|a - r| / max(|a|, floor)``, the earlier comparison's
    measure of the total noise."""
    r, a = reference.double(), actual.double()
    return float(((a - r).abs() / a.abs().clamp(min=floor)).max())


def limited(error: float, limit: float, fail: float) -> str:
    """The outcome of one number: ``pass`` up to ``limit``, ``fail`` above
    ``fail``, else ``inconclusive``."""
    return "pass" if error <= limit else "fail" if error > fail else "inconclusive"


def verdict(record: Mapping[str, Any], cases: Sequence[str]) -> dict[str, Any]:
    """The verdict on one target's record: ``invalid`` when a registered case
    is missing, an input was not the recorded one or the altered network was
    not told apart, else the combined outcome of every case and boundary."""
    items = record["items"]
    outcomes = [i["outcome"] for i in items]
    problems = []
    if sorted({i["case"] for i in items}) != sorted(cases):
        problems.append("the cases are not the registered ones")
    if record["other_inputs"]:
        problems.append(f"other inputs than recorded: {record['other_inputs']}")
    if record["control"]["outcome"] != "fail":
        problems.append("the altered network was not told apart")
    return {
        "verdict": "invalid" if problems else combined(outcomes),
        "problems": problems,
        "judged": len(items),
        "elements": sum(i["elements"] for i in items),
        "not_passed": [
            f"{i['case']}/{i['boundary']}: {i['outcome']}"
            for i in items
            if i["outcome"] != "pass"
        ],
        "largest": max(items, key=lambda i: i["largest"]),
    }
