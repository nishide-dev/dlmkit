"""The comparison rule of the zero-shot suite as pure functions
(``docs/concepts/evaluation/benchmarks.md``, "The comparison rule").

The estimate, its standard error, the degrees of freedom, the distance and
the status are recomputed from the per-row, per-replicate estimates and the
registration; a stored status is never read, and a stored result is used
only after it is checked against the registration. The error classes and
notes reported are diagnostics, as recorded. The constants are those of
config.json (``rule`` and ``targets``).
"""

import hashlib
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
MISMATCH = "evidence does not match the registration"


def json_value(value: Any) -> Any:
    """``value`` with each non-finite float written as ``"nan"``, ``"inf"``
    or ``"-inf"``, so that a record is valid JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value, dict):
        return {k: json_value(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [json_value(v) for v in value]
    return value


def normalized(value: Any) -> Any:
    """``value`` as it reads back from its JSON record."""
    return json.loads(json.dumps(json_value(value), allow_nan=False))


def sha256_ints(values: Sequence[int]) -> str:
    return hashlib.sha256(json.dumps([int(v) for v in values]).encode()).hexdigest()


def pilot_ks(rule: Mapping[str, Any] = RULE) -> list[int]:
    """The numbers of time samples at which the pilot measures the variance."""
    return [int(k) for k in rule["pilot_num_time_samples"]]


def registered_seed(name: str, rule: Mapping[str, Any] = RULE) -> int:
    """``C + 100 + j``, with ``j`` the dataset's place in the fixed order."""
    return (
        int(rule["seed_constant"])
        + int(rule["registered_seed_offset"])
        + ORDER.index(name)
    )


def pilot_seed(name: str, num_time_samples: int, rule: Mapping[str, Any] = RULE) -> int:
    """``C + 1000 + 10 j + g``, with ``g`` the place of ``num_time_samples``
    among the pilot's numbers of time samples."""
    ks = pilot_ks(rule)
    if num_time_samples not in ks:
        raise ValueError(f"K = {num_time_samples} is not one of the pilot's {ks}")
    return (
        int(rule["seed_constant"])
        + int(rule["pilot_seed_offset"])
        + int(rule["pilot_seed_stride"]) * ORDER.index(name)
        + ks.index(num_time_samples)
    )


def warmup_seed(rule: Mapping[str, Any] = RULE) -> int:
    """``C + 999``: the seed of the pilot's untimed warm-up batch, whose
    values are discarded."""
    return int(rule["seed_constant"]) + int(rule["warmup_seed_offset"])


def _exp(value: float) -> float:
    """``exp(value)``, infinite on overflow and NaN for NaN."""
    try:
        return math.exp(value)
    except OverflowError:
        return math.inf


def _sample_variance(values: Sequence[float]) -> float:
    """The sample variance; infinite (never an exception) on overflow."""
    mean = sum(values) / len(values)
    deviations = [v - mean for v in values]
    return sum(d * d for d in deviations) / (len(values) - 1)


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
    if math.isfinite(total) and math.isfinite(squares) and squares > 0:
        result["nu"] = (count - 1) * (total * total) / squares
    return result


def category(d: float, rule: Mapping[str, Any] = RULE) -> str:
    """The category of ``d = P / target - 1``; the boundaries are inclusive,
    within the rule's tolerance."""
    tolerance = float(rule["tolerance"])
    if abs(d) <= rule["consistent"] + tolerance:
        return CONSISTENT
    if abs(d) <= rule["inconclusive"] + tolerance:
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
    if found["relative_standard_error"] > rule["gate"] + float(rule["tolerance"]):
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


def usable_variances(
    sigma2: Mapping[int, float], rule: Mapping[str, Any] = RULE
) -> bool:
    """Whether the pilot's variances can size a dataset: one for each of the
    pilot's numbers of time samples, each finite and positive."""
    return sorted(sigma2) == sorted(pilot_ks(rule)) and all(
        math.isfinite(v) and v > 0 for v in sigma2.values()
    )


def predicted_variance(sigma2: Mapping[int, float], k: int) -> float:
    """``v(K)``, the predicted variance of a row's ``K``-sample estimate:
    the measured ``sigma2[K]`` where the pilot measured it, and
    ``sigma2[K_max] K_max / K`` beyond the largest measured ``K_max``."""
    if k in sigma2:
        return sigma2[k]
    largest = max(sigma2)
    if k < largest:
        raise ValueError(f"K = {k} is below the largest measured K and not measured")
    return sigma2[largest] * largest / k


def predicted_relative_standard_error(
    sigma2: Mapping[int, float], k: int, rows: int, rule: Mapping[str, Any] = RULE
) -> float:
    """``sqrt(v(K) / (R N)) / 0.999``; ``v(K)`` is already the variance of
    the ``K``-sample row estimate, so ``K`` does not divide it again."""
    replicates = int(rule["num_replicates"])
    scale = float(rule["time_scale"])
    return math.sqrt(predicted_variance(sigma2, k) / (replicates * rows)) / scale


def needed_time_samples(
    sigma2: Mapping[int, float], rows: int, rule: Mapping[str, Any] = RULE
) -> int:
    """``K_needed``: the smallest ``K`` of the menu whose predicted relative
    standard error is at most the sizing target; the largest if none is."""
    menu = sorted(int(k) for k in rule["menu"])
    target = float(rule["sizing_target"])
    for k in menu:
        if predicted_relative_standard_error(sigma2, k, rows, rule) <= target:
            return k
    return menu[-1]


def shared_budget(
    datasets: Mapping[str, Mapping[str, Any]], rule: Mapping[str, Any] = RULE
) -> dict[str, dict[str, Any]]:
    """Each dataset's cap in time samples, ``k_cap``, from one time budget
    shared by the datasets.

    ``datasets`` maps a name to its ``rows`` (``N``), ``k_needed`` and
    ``seconds_per_evaluation``. The predicted time at ``K`` is that of
    ``R K N`` row-evaluations. Starting from ``K_needed``, while the total
    predicted time exceeds the budget, the ``K`` of the dataset with the
    largest predicted time among those with ``K > 1`` is halved (ties: the
    earlier dataset in the fixed order); it stops when every ``K`` is 1.
    ``k_cap`` is the ``K`` left for a dataset that was lowered, otherwise the
    largest ``K`` of the menu. A dataset whose timing is unusable (not finite
    and positive) gets ``k_cap = 1`` with the reason and is not costed.
    """
    replicates = int(rule["num_replicates"])
    budget = float(rule["budget_seconds"])
    largest = max(int(k) for k in rule["menu"])
    names = [name for name in ORDER if name in datasets]
    caps: dict[str, dict[str, Any]] = {}
    start: dict[str, int] = {}
    unit: dict[str, float] = {}
    for name in names:
        entry = datasets[name]
        seconds = float(entry["seconds_per_evaluation"])
        if not (math.isfinite(seconds) and seconds > 0):
            caps[name] = {"k_cap": 1, "k_cap_reason": "unusable pilot timing"}
            continue
        start[name] = int(entry["k_needed"])
        unit[name] = replicates * int(entry["rows"]) * seconds
    k = dict(start)

    def predicted(name: str) -> float:
        return k[name] * unit[name]

    while sum(predicted(name) for name in k) > budget:
        lowerable = [name for name in k if k[name] > 1]
        if not lowerable:
            break
        # max keeps the first of equal values: ties go to the earlier name.
        k[max(lowerable, key=predicted)] //= 2
    for name in k:
        lowered = k[name] < start[name]
        caps[name] = {"k_cap": k[name] if lowered else largest, "k_cap_reason": None}
    return {name: caps[name] for name in names}


def sizing(
    sigma2: Mapping[int, float], rows: int, k_cap: int, rule: Mapping[str, Any] = RULE
) -> dict[str, Any]:
    """The registered ``K`` of a dataset from its pilot, ``min(K_needed,
    k_cap)``, with the prediction at that ``K``; a dataset whose prediction
    there does not reach the sizing target is expected to get no verdict.
    Unusable pilot variances give ``K = 1`` and the reason."""
    if not usable_variances(sigma2, rule):
        return {
            "k_needed": None,
            "num_time_samples": 1,
            "reason": "unusable pilot variance",
            "predicted_relative_standard_error": None,
            "expected_no_verdict": None,
        }
    needed = needed_time_samples(sigma2, rows, rule)
    k = min(needed, int(k_cap))
    predicted = predicted_relative_standard_error(sigma2, k, rows, rule)
    reached = predicted <= float(rule["sizing_target"])
    reason = None
    if not reached:
        reason = (
            "the sizing target is not reached within the cap"
            if k < needed
            else f"the sizing target is not reached at K = {k}"
        )
    return {
        "k_needed": needed,
        "num_time_samples": k,
        "reason": reason,
        "predicted_relative_standard_error": predicted,
        "expected_no_verdict": not reached,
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


def pilot_variance(values: Sequence[Sequence[Any]]) -> float:
    """``sigma2``: the mean over the pilot's rows of each row's sample
    variance over its replicates (not finite if it cannot be computed).
    Values may be the strings ``"nan"`` and ``"inf"`` of a JSON record."""
    if not values or any(len(row) < 2 for row in values):
        return math.nan
    rows = [[float(v) for v in row] for row in values]
    return sum(_sample_variance(row) for row in rows) / len(rows)


def pilot_variances(
    evaluations: Sequence[Mapping[str, Any]], rule: Mapping[str, Any] = RULE
) -> dict[int, float]:
    """``sigma2_K`` of each of the pilot's evaluations, by ``K``.

    Raises:
        ValueError: If the evaluations are not exactly one at each of the
            pilot's numbers of time samples, in order.
    """
    ks = [int(e["num_time_samples"]) for e in evaluations]
    if ks != pilot_ks(rule):
        raise ValueError(f"the pilot evaluated K = {ks}, not {pilot_ks(rule)}")
    return {
        int(e["num_time_samples"]): pilot_variance(e["values"]) for e in evaluations
    }


def build_registration(
    pilot: Mapping[str, Any],
    config: Mapping[str, Any],
    *,
    config_sha256: str,
    pilot_sha256: str,
) -> dict[str, Any]:
    """The registration, as a function of the pilot record and config.json
    only (the guard and the judge recompute it and require equality).

    A dataset whose pilot failed is registered as failed and not run; one
    that was not enabled is not evaluated. ``sigma2_K`` is recomputed from
    the pilot's values at each ``K``, and ``k_cap`` is read from the pilot
    record (the pilot derives it from its timing, which is not recorded).

    Raises:
        ValueError: If a completed pilot did not evaluate exactly the
            pilot's numbers of time samples, each with its pilot seed, or a
            ``k_cap`` is not a candidate ``K``.
    """
    rule = config["rule"]
    menu = [int(k) for k in rule["menu"]]
    datasets = pilot["datasets"]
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
        sigma2 = pilot_variances(entry["evaluations"], rule)
        for evaluation in entry["evaluations"]:
            k = int(evaluation["num_time_samples"])
            expected = pilot_seed(name, k, rule)
            seed = evaluation.get("seed")
            # An int, not a bool or a float that merely compares equal.
            if not isinstance(seed, int) or isinstance(seed, bool) or seed != expected:
                raise ValueError(
                    f"{name}: the pilot evaluation at K = {k} records the seed "
                    f"{evaluation.get('seed')!r}, not {expected}"
                )
        if int(entry["k_cap"]) not in menu:
            raise ValueError(f"{name}: k_cap {entry['k_cap']} is not one of {menu}")
        entries[name] = {
            "status": "registered",
            "seed": registered_seed(name, rule),
            "num_replicates": int(rule["num_replicates"]),
            "rows": int(entry["rows"]),
            "rows_sha256": entry["rows_sha256"],
            "target_mask_sha256": entry["target_mask_sha256"],
            "counts": entry["counts"],
            "scored_tokens": int(entry["scored_tokens"]),
            "scored_tokens_per_row_sha256": entry["scored_tokens_per_row_sha256"],
            "sigma2": sigma2,
            "k_cap": int(entry["k_cap"]),
            "k_cap_reason": entry["k_cap_reason"],
            **sizing(sigma2, int(entry["rows"]), int(entry["k_cap"]), rule),
        }
    return normalized(
        {
            "rule": dict(rule),
            "targets": config["targets"],
            "config_sha256": config_sha256,
            "pilot_sha256": pilot_sha256,
            "code_digest": pilot["code_digest"],
            "enable_ptb": bool(pilot["enable_ptb"]),
            "batch_size": pilot["batch_size"],
            "precision": pilot["precision"],
            "generator_device": pilot["generator_device"],
            "checkpoint": pilot["checkpoint"],
            "rows": config["rows"],
            "datasets": entries,
        }
    )


def result_mismatches(
    name: str,
    result: Mapping[str, Any],
    registration: Mapping[str, Any],
    registration_sha256: str,
) -> list[str]:
    """Every way a stored result differs from what the registration fixes.

    The estimate depends on, and the registration binds: the rows' token
    ids (``rows_sha256``) and target mask (``target_mask_sha256``), and the
    counts of their cut (``counts``, ``scored_tokens``); the seed, ``K`` and
    ``R``; the batch size and the generator's device (the order of the
    draws); the precision; ``t_min``; the checkpoint's revision and file
    hash; and the code that computes it (``code_digest``, which covers
    config.json). Each of these is recorded in the result and compared
    here. The pinned files and the tokenizer revision are not recorded in
    the result: they are bound through config.json (in the code digest and
    the registration's recomputation) and through the rows' digests. The
    per-row values themselves are the evidence and are checked only for
    their shape.
    """
    entry = registration["datasets"][name]
    expected = {
        "registration_sha256": registration_sha256,
        "dataset": name,
        "seed": entry["seed"],
        "num_time_samples": entry["num_time_samples"],
        "num_replicates": entry["num_replicates"],
        "batch_size": registration["batch_size"],
        "precision": registration["precision"],
        "rows_sha256": entry["rows_sha256"],
        "target_mask_sha256": entry["target_mask_sha256"],
        "counts": entry["counts"],
        "generator_device": registration["generator_device"],
        "checkpoint": registration["checkpoint"],
        "code_digest": registration["code_digest"],
        "t_min": registration["rule"]["t_min"],
        "scored_tokens": entry["scored_tokens"],
    }
    found = [k for k, v in expected.items() if result.get(k) != v]
    values = result.get("values")
    rows = int(entry["rows"])
    replicates = int(entry["num_replicates"])
    if not isinstance(values, list) or len(values) != rows:
        found.append("values: not one entry per registered row")
    elif any(not isinstance(row, list) or len(row) != replicates for row in values):
        found.append("values: not one value per registered replicate")
    per_row = result.get("scored_tokens_per_row")
    if (
        not isinstance(per_row, list)
        or len(per_row) != rows
        or sha256_ints(per_row) != entry["scored_tokens_per_row_sha256"]
        or sum(per_row) != entry["scored_tokens"]
    ):
        found.append("scored_tokens_per_row")
    return found


def failure_mismatches(
    name: str, failure: Mapping[str, Any], registration_sha256: str
) -> list[str]:
    expected = {"registration_sha256": registration_sha256, "dataset": name}
    return [k for k, v in expected.items() if failure.get(k) != v]


def judge(
    registration: Mapping[str, Any],
    registration_sha256: str,
    results: Mapping[str, Mapping[str, Any]],
    failures: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """The status of every dataset of the suite and the summary sentence.

    Every stored result and failure record is checked against the
    registration first; evidence that does not match makes the dataset
    failed, never a verdict. A registered dataset without a valid result is
    failed, with the error classes of its failure records as recorded
    (diagnostics, not checked further).

    Raises:
        ValueError: If there is evidence for a dataset that is not
            registered.
    """
    rule = registration["rule"]
    targets = registration["targets"]
    entries = registration["datasets"]
    stray = sorted(
        name
        for name in {*results, *failures}
        if name not in entries or entries[name]["status"] != "registered"
    )
    if stray:
        raise ValueError(f"evidence for datasets that are not registered: {stray}")
    datasets: dict[str, Any] = {}
    for name in ORDER:
        entry = entries[name]
        if entry["status"] == NOT_EVALUATED:
            datasets[name] = {"status": NOT_EVALUATED, "reason": entry.get("reason")}
            continue
        if entry["status"] == FAILED:
            datasets[name] = {
                "status": FAILED,
                "reason": "failed in the pilot",
                "errors": [entry.get("error")],
            }
            continue
        attempts = list(failures.get(name, ()))
        mismatches = [
            f"failure {i + 1}: {m}"
            for i, failure in enumerate(attempts)
            for m in failure_mismatches(name, failure, registration_sha256)
        ]
        errors = [failure.get("error") for failure in attempts]
        if name in results:
            mismatches += [
                f"result: {m}"
                for m in result_mismatches(
                    name, results[name], registration, registration_sha256
                )
            ]
        if mismatches:
            datasets[name] = {
                "status": FAILED,
                "reason": MISMATCH,
                "mismatches": mismatches,
                "errors": errors,
            }
            continue
        if name not in results:
            datasets[name] = {
                "status": FAILED,
                "reason": "no valid result",
                "errors": errors,
            }
            continue
        values = [[float(v) for v in row] for row in results[name]["values"]]
        datasets[name] = {
            **judge_dataset(
                values,
                scored_tokens=int(entry["scored_tokens"]),
                target=float(targets["registered"]["perplexity"][name]),
                descriptive_target=float(targets["descriptive"]["perplexity"][name]),
                rule=rule,
            ),
            "num_time_samples": entry["num_time_samples"],
            "num_replicates": entry["num_replicates"],
            "scored_tokens": entry["scored_tokens"],
            "counts": entry["counts"],
            "errors": errors,
        }
    statuses = {name: value["status"] for name, value in datasets.items()}
    return {"datasets": datasets, "summary": summary(statuses)}
