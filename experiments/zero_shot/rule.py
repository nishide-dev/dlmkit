"""The comparison rule of the zero-shot suite as pure functions
(``docs/concepts/evaluation/benchmarks.md``, "The comparison rule").

Every value is recomputed from the per-row, per-replicate estimates; a
stored status is never read. The constants are those of config.json
(``rule`` and ``targets``).
"""

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

CONFIG = json.loads(Path(__file__).with_name("config.json").read_text())
RULE: dict[str, Any] = CONFIG["rule"]
ORDER: list[str] = list(CONFIG["datasets"])

CONSISTENT = "consistent"
INCONCLUSIVE = "inconclusive"
NOT_REPRODUCED = "not reproduced"
NO_VERDICT = "no verdict"
NOT_EVALUATED = "not evaluated"
FAILED = "failed"
STATUSES = (CONSISTENT, INCONCLUSIVE, NOT_REPRODUCED, NO_VERDICT, NOT_EVALUATED, FAILED)
EVALUATED = (CONSISTENT, INCONCLUSIVE, NOT_REPRODUCED, NO_VERDICT)


def pilot_seed(name: str, rule: Mapping[str, Any] = RULE) -> int:
    """``C + j``, with ``j`` the dataset's place in the fixed order."""
    return int(rule["seed_constant"]) + ORDER.index(name)


def registered_seed(name: str, rule: Mapping[str, Any] = RULE) -> int:
    """``C + 100 + j``."""
    return pilot_seed(name, rule) + int(rule["registered_seed_offset"])


def cap_seconds(rule: Mapping[str, Any] = RULE) -> float:
    """The predicted time allowed per dataset: one hour over seven."""
    return float(rule["cap_seconds_per_hour"]) / float(rule["cap_datasets"])


def _exp(value: float) -> float:
    """``exp(value)``, infinite on overflow and NaN for NaN."""
    try:
        return math.exp(value)
    except OverflowError:
        return math.inf


def _sample_variance(values: Sequence[float]) -> float:
    mean = sum(values) / len(values)
    return sum((v - mean) ** 2 for v in values) / (len(values) - 1)


def estimate(
    values: Sequence[Sequence[float]], rule: Mapping[str, Any] = RULE
) -> dict[str, Any]:
    """``V``, ``P``, the standard error and its degrees of freedom from the
    per-row, per-replicate estimates ``values[i][r]`` (nats per token).

    Values that cannot be computed are ``None`` (no rows; fewer than two
    replicates for the standard error; no spread for ``nu``) or non-finite.
    """
    scale = float(rule["time_scale"])
    rows = len(values)
    replicates = {len(row) for row in values}
    result: dict[str, Any] = {
        "rows": rows,
        "replicates": None,
        "V": None,
        "P": None,
        "standard_error": None,
        "relative_standard_error": None,
        "nu": None,
        "finite_values": all(math.isfinite(v) for row in values for v in row),
    }
    if rows == 0:
        return result
    if len(replicates) != 1:
        raise ValueError(f"every row needs the same replicates, got {replicates}")
    (count,) = replicates
    result["replicates"] = count
    if count == 0:
        return result
    means = [sum(row) / count for row in values]
    v = sum(means) / rows
    result["V"] = v
    result["P"] = _exp(v / scale)
    if count < 2:
        return result
    variances = [_sample_variance(row) for row in values]
    total = sum(variances)
    se = math.sqrt(total / (count * rows * rows)) if total >= 0 else math.nan
    result["standard_error"] = se
    result["relative_standard_error"] = se / scale
    squares = sum(s * s for s in variances)
    if math.isfinite(total) and squares > 0:
        result["nu"] = (count - 1) * total * total / squares
    return result


def category(d: float, rule: Mapping[str, Any] = RULE) -> str:
    """The category of ``d = P / target - 1``."""
    if abs(d) <= rule["consistent"]:
        return CONSISTENT
    if abs(d) <= rule["inconclusive"]:
        return INCONCLUSIVE
    return NOT_REPRODUCED


def no_verdict_reason(
    found: Mapping[str, Any], scored_tokens: int, rule: Mapping[str, Any] = RULE
) -> str | None:
    """Why a completed dataset gets no verdict, or ``None`` if the gate is
    met and every value is finite."""
    if found["rows"] == 0 or scored_tokens <= 0:
        return "no scored token"
    if not found["finite_values"]:
        return "a non-finite row estimate"
    for key in ("V", "P"):
        if found[key] is None or not math.isfinite(found[key]):
            return f"a non-finite {key}"
    se = found["standard_error"]
    if se is None:
        return "standard error unavailable (fewer than two replicates)"
    if not math.isfinite(se):
        return "a non-finite standard error"
    if se == 0:
        return "zero estimated standard error"
    if found["relative_standard_error"] > rule["gate"]:
        return "estimated relative standard error above the gate"
    return None


def judge_dataset(
    values: Sequence[Sequence[float]],
    *,
    scored_tokens: int,
    target: float,
    descriptive_target: float | None = None,
    rule: Mapping[str, Any] = RULE,
) -> dict[str, Any]:
    """The status of one completed dataset, with every reported value."""
    found = estimate(values, rule)
    reason = no_verdict_reason(found, scored_tokens, rule)
    p = found["P"]
    d = p / target - 1 if p is not None and math.isfinite(p) else None
    status = NO_VERDICT if reason is not None or d is None else category(d, rule)
    descriptive = None
    if descriptive_target is not None and d is not None:
        descriptive = p / descriptive_target - 1
    return {
        "status": status,
        "reason": reason,
        "d": d,
        "target": target,
        "descriptive_d": descriptive,
        "descriptive_target": descriptive_target,
        **found,
    }


def sizing(
    sigma2: float,
    rows: int,
    seconds_per_evaluation: float,
    rule: Mapping[str, Any] = RULE,
) -> dict[str, Any]:
    """The registered ``K`` of a dataset from its pilot.

    The smallest ``K`` of the menu whose predicted relative standard error
    ``sqrt(sigma2 / (K R N)) / 0.999`` is at most the sizing target, among
    those whose predicted time ``R K N`` row-evaluations is at most one hour
    over seven (``K = 1`` is always allowed). If none reaches the target,
    the largest allowed ``K``, and the dataset is expected to get no
    verdict. An unusable pilot (a variance or a timing that is not finite
    and positive) gives ``K = 1`` and the reason.
    """
    replicates = int(rule["num_replicates"])
    scale = float(rule["time_scale"])
    cap = cap_seconds(rule)
    reasons = []
    if not (math.isfinite(sigma2) and sigma2 > 0):
        reasons.append("unusable pilot variance")
    if not (math.isfinite(seconds_per_evaluation) and seconds_per_evaluation > 0):
        reasons.append("unusable pilot timing")
    if reasons:
        return {
            "num_time_samples": 1,
            "reason": "; ".join(reasons),
            "predicted_relative_standard_error": None,
            "predicted_seconds": None,
            "expected_no_verdict": None,
        }

    def predicted(k: int) -> float:
        return math.sqrt(sigma2 / (k * replicates * rows)) / scale

    def seconds(k: int) -> float:
        return replicates * k * rows * seconds_per_evaluation

    menu = sorted(int(k) for k in rule["menu"])
    allowed = [k for k in menu if k == 1 or seconds(k) <= cap]
    meeting = [k for k in allowed if predicted(k) <= rule["sizing_target"]]
    k = min(meeting) if meeting else max(allowed)
    return {
        "num_time_samples": k,
        "reason": None
        if meeting
        else "the sizing target is not reached within the cap",
        "predicted_relative_standard_error": predicted(k),
        "predicted_seconds": seconds(k),
        "expected_no_verdict": not meeting,
    }


def summary(statuses: Mapping[str, str]) -> str:
    """The only permitted summary sentence."""
    counts = {s: sum(1 for v in statuses.values() if v == s) for s in STATUSES}
    unknown = set(statuses.values()) - set(STATUSES)
    if unknown:
        raise ValueError(f"unknown statuses {sorted(unknown)}")
    evaluated = sum(counts[s] for s in EVALUATED)
    return (
        f"Of {evaluated} evaluated datasets, {counts[CONSISTENT]} are consistent, "
        f"{counts[INCONCLUSIVE]} inconclusive, {counts[NOT_REPRODUCED]} not "
        f"reproduced and {counts[NO_VERDICT]} without a verdict; "
        f"{counts[FAILED]} failed and {counts[NOT_EVALUATED]} were not evaluated."
    )


def judge(
    registration: Mapping[str, Any],
    results: Mapping[str, Mapping[str, Any]],
    failures: Mapping[str, Sequence[Mapping[str, Any]]],
    targets: Mapping[str, Any] = CONFIG["targets"],
) -> dict[str, Any]:
    """The status of every dataset of the suite and the summary sentence.

    ``registration["datasets"][name]["status"]`` is ``"registered"``,
    ``"failed"`` (in the pilot) or ``"not evaluated"``; ``results[name]``
    holds a completed run's ``values`` and ``scored_tokens``; ``failures``
    lists each dataset's failed attempts.

    Raises:
        ValueError: If a registered dataset has neither a result nor a
            failure (the run is incomplete).
    """
    rule = registration["rule"]
    datasets: dict[str, Any] = {}
    for name in ORDER:
        entry = registration["datasets"][name]
        if entry["status"] == NOT_EVALUATED:
            datasets[name] = {"status": NOT_EVALUATED, "reason": entry.get("reason")}
            continue
        if entry["status"] == FAILED:
            datasets[name] = {
                "status": FAILED,
                "reason": "failed in the pilot",
                "error": entry.get("error"),
            }
            continue
        if name in results:
            result = results[name]
            datasets[name] = {
                **judge_dataset(
                    result["values"],
                    scored_tokens=int(result["scored_tokens"]),
                    target=float(targets["registered"]["perplexity"][name]),
                    descriptive_target=float(
                        targets["descriptive"]["perplexity"][name]
                    ),
                    rule=rule,
                ),
                "num_time_samples": entry["num_time_samples"],
                "counts": result["counts"],
            }
            continue
        if failures.get(name):
            datasets[name] = {
                "status": FAILED,
                "reason": "failed in the registered run",
                "error": failures[name][-1]["error"],
            }
            continue
        raise ValueError(f"{name} has neither a result nor a failure record")
    statuses = {name: value["status"] for name, value in datasets.items()}
    return {"datasets": datasets, "summary": summary(statuses)}


def pilot_variance(values: Sequence[Sequence[float]]) -> float:
    """``sigma2``: the mean over the pilot's rows of each row's sample
    variance over its replicates (not finite if it cannot be computed).
    Values may be the strings ``"nan"`` and ``"inf"`` of a JSON record."""
    if not values or any(len(row) < 2 for row in values):
        return math.nan
    rows = [[float(v) for v in row] for row in values]
    return sum(_sample_variance(row) for row in rows) / len(rows)


def build_registration(
    pilot: Mapping[str, Any],
    *,
    config_sha256: str,
    pilot_sha256: str,
    rule: Mapping[str, Any] = RULE,
) -> dict[str, Any]:
    """The registration computed from the pilot record.

    The time per row-evaluation is pooled over the datasets whose pilot
    completed (all rows have the same length). A dataset whose pilot failed
    is registered as failed and not run; one that was not enabled is not
    evaluated.
    """
    datasets = pilot["datasets"]
    completed = {n: d for n, d in datasets.items() if d["status"] == "completed"}
    evaluations = sum(d["row_evaluations"] for d in completed.values())
    seconds = sum(d["seconds"] for d in completed.values())
    per_evaluation = seconds / evaluations if evaluations > 0 else math.nan
    entries: dict[str, Any] = {}
    for name in ORDER:
        entry = datasets[name]
        if entry["status"] == NOT_EVALUATED:
            entries[name] = {"status": NOT_EVALUATED, "reason": entry["reason"]}
            continue
        if entry["status"] == FAILED:
            entries[name] = {
                "status": FAILED,
                "reason": "failed in the pilot",
                "error": entry["error"],
            }
            continue
        sigma2 = pilot_variance(entry["values"])
        sized = sizing(sigma2, int(entry["rows"]), per_evaluation, rule)
        entries[name] = {
            "status": "registered",
            "seed": registered_seed(name, rule),
            "num_replicates": int(rule["num_replicates"]),
            "rows": entry["rows"],
            "rows_sha256": entry["rows_sha256"],
            "sigma2": sigma2,
            **sized,
        }
    return {
        "rule": dict(rule),
        "config_sha256": config_sha256,
        "pilot_sha256": pilot_sha256,
        "enable_ptb": bool(pilot["enable_ptb"]),
        "batch_size": pilot["batch_size"],
        "precision": pilot["precision"],
        "generator_device": pilot["generator_device"],
        "checkpoint": pilot["checkpoint"],
        "seconds_per_row_evaluation": per_evaluation,
        "datasets": entries,
    }
