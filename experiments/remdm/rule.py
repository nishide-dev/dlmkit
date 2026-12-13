"""The comparison rule of DLMKit's MDLM and ReMDM samplers at T = 128 with
the published values, as pure functions (``docs/concepts/evaluation/
benchmarks.md``, "Unconditional generation with 128 steps (ReMDM)").

The estimates, their standard errors, the distances and the statuses are
recomputed from the per-sample values and the registration; a stored status
is never read, and stored values are used only after their record is checked
against the registration. The constants are those of config.json (``rule``
and ``targets``).
"""

import hashlib
import json
import math
import struct
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

CONFIG = json.loads(Path(__file__).with_name("config.json").read_text())
RULE: dict[str, Any] = CONFIG["rule"]
RUNS: list[str] = list(CONFIG["runs"])
METRICS = ("gen_ppl", "entropy")
VALUE_KEYS = ("nll_sum", "scored_tokens", "entropy", "dropped_tokens")

CONSISTENT = "consistent"
INCONCLUSIVE = "inconclusive"
NOT_REPRODUCED = "not reproduced"
NO_VERDICT = "no verdict"
FAILED = "failed"
STATUSES = (CONSISTENT, INCONCLUSIVE, NOT_REPRODUCED, NO_VERDICT, FAILED)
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


def is_int(value: Any) -> bool:
    """An int, not a bool or a float that merely compares equal."""
    return isinstance(value, int) and not isinstance(value, bool)


def sha256_json(value: Any) -> str:
    return hashlib.sha256(json.dumps(normalized(value)).encode()).hexdigest()


def tokens_sha256(rows: Sequence[Sequence[int]]) -> str:
    """The SHA-256 of token ids as little-endian int64 bytes, row by row."""
    digest = hashlib.sha256()
    for row in rows:
        digest.update(struct.pack(f"<{len(row)}q", *row))
    return digest.hexdigest()


def tokens_mismatches(
    tokens: Any, record: Mapping[str, Any], length: int, vocab_size: int
) -> list[str]:
    """How a chunk's tokens (as read from its tokens file, ``None`` if there
    is none) fail to be ``record["samples"]`` rows of ``length`` integer ids
    in ``[0, vocab_size)`` whose SHA-256 is ``record["tokens_sha256"]``."""
    if tokens is None:
        return ["tokens: no tokens file"]
    if not isinstance(tokens, list) or len(tokens) != record.get("samples"):
        return ["tokens: not one row per sample"]
    if any(not isinstance(row, list) or len(row) != length for row in tokens):
        return [f"tokens: not {length} ids per row"]
    if any(not is_int(v) or not 0 <= v < vocab_size for row in tokens for v in row):
        return [f"tokens: an id outside [0, {vocab_size})"]
    if tokens_sha256(tokens) != record.get("tokens_sha256"):
        return ["tokens: SHA-256 differs from the record's"]
    return []


# --- seeds --------------------------------------------------------------------------


def registered_seed(run: str, rule: Mapping[str, Any] = RULE) -> int:
    """``C + 100 + j``, with ``j`` the run's place in the fixed order."""
    return (
        int(rule["seed_constant"])
        + int(rule["registered_seed_offset"])
        + RUNS.index(run)
    )


def pilot_seed(run: str, rule: Mapping[str, Any] = RULE) -> int:
    """``C + 1000 + j``."""
    return int(rule["seed_constant"]) + int(rule["pilot_seed_offset"]) + RUNS.index(run)


def warmup_seed(rule: Mapping[str, Any] = RULE) -> int:
    """``C + 999``: the seed of the pilot's untimed warm-up batches, whose
    samples are discarded."""
    return int(rule["seed_constant"]) + int(rule["warmup_seed_offset"])


def chunk_seed(seed: int, index: int, rule: Mapping[str, Any] = RULE) -> int:
    """The seed of chunk ``index`` of a run seeded ``seed``: ``seed * S +
    index`` with the stride ``S``, so that the chunk seeds of different run
    seeds never coincide.

    Raises:
        ValueError: If ``index`` is not in ``[0, S)``.
    """
    stride = int(rule["chunk_seed_stride"])
    if not 0 <= index < stride:
        raise ValueError(f"chunk index {index} is not in [0, {stride})")
    return int(seed) * stride + int(index)


def chunk_sizes(num_samples: int, batch_size: int) -> list[int]:
    """The number of samples of each chunk: ``batch_size`` each, the last
    with the remainder."""
    if num_samples < 0 or batch_size < 1:
        raise ValueError(
            f"need num_samples >= 0 and batch_size >= 1, got "
            f"{num_samples} and {batch_size}"
        )
    full, rest = divmod(num_samples, batch_size)
    return [batch_size] * full + ([rest] if rest else [])


# --- the estimates and their standard errors -----------------------------------------


def _sample_variance(values: Sequence[float]) -> float:
    mean = sum(values) / len(values)
    return sum((v - mean) ** 2 for v in values) / (len(values) - 1)


def gen_ppl_estimate(
    nll_sums: Sequence[float], counts: Sequence[int]
) -> dict[str, Any]:
    """The generative perplexity of ``N`` samples and its standard error.

    With ``a_i`` the summed negative log-likelihood of sample ``i`` over its
    scored targets and ``n_i`` their number, ``R = sum a_i / sum n_i`` and
    the perplexity is ``exp(R)``. ``R`` is a ratio of means, ``a_bar /
    n_bar``, so by the delta method over samples its standard error is
    ``SE = sqrt(sum_i e_i^2 / (N (N - 1))) / n_bar`` with ``e_i = a_i - R
    n_i`` (the residuals sum to zero, so ``sum e_i^2 / (N - 1)`` is their
    sample variance). ``SE`` is also the relative standard error of
    ``exp(R)`` to first order. A sample without a scored target has ``a_i =
    n_i = 0`` and still counts in ``N``.

    Values that cannot be computed are ``None`` (no sample or no scored
    target; fewer than two samples for the standard error) or non-finite.
    """
    if len(nll_sums) != len(counts):
        raise ValueError("one count per sample is needed")
    samples = len(nll_sums)
    a = [float(v) for v in nll_sums]
    n = [int(v) for v in counts]
    total = sum(n)
    result: dict[str, Any] = {
        "samples": samples,
        "scored_tokens": total,
        "finite_values": all(math.isfinite(v) for v in a),
        "log_value": None,
        "value": None,
        "standard_error": None,
        "relative_standard_error": None,
    }
    if samples == 0 or total == 0:
        return result
    r = sum(a) / total
    result["log_value"] = r
    result["value"] = _exp(r)
    if samples < 2:
        return result
    mean_count = total / samples
    squares = sum((ai - r * ni) ** 2 for ai, ni in zip(a, n, strict=True))
    se = math.sqrt(squares / (samples * (samples - 1))) / mean_count
    result["standard_error"] = se
    result["relative_standard_error"] = se
    return result


def entropy_estimate(entropies: Sequence[float]) -> dict[str, Any]:
    """The mean per-sample unigram entropy ``H`` of ``N`` samples, its
    standard error ``sd / sqrt(N)`` (``sd`` with ``N - 1``) and its relative
    standard error ``SE / H``."""
    values = [float(v) for v in entropies]
    samples = len(values)
    result: dict[str, Any] = {
        "samples": samples,
        "finite_values": all(math.isfinite(v) for v in values),
        "value": None,
        "standard_error": None,
        "relative_standard_error": None,
    }
    if samples == 0:
        return result
    mean = sum(values) / samples
    result["value"] = mean
    if samples < 2:
        return result
    se = math.sqrt(_sample_variance(values) / samples)
    result["standard_error"] = se
    result["relative_standard_error"] = se / mean if mean != 0 else math.inf
    return result


def _exp(value: float) -> float:
    try:
        return math.exp(value)
    except OverflowError:
        return math.inf


def estimate(metric: str, values: Mapping[str, Sequence[Any]]) -> dict[str, Any]:
    """The estimate of ``metric`` from the per-sample ``values`` (lists by
    name; JSON's ``"nan"`` and ``"inf"`` are read as floats)."""
    if metric == "gen_ppl":
        return gen_ppl_estimate(
            [float(v) for v in values["nll_sum"]],
            [int(v) for v in values["scored_tokens"]],
        )
    if metric == "entropy":
        return entropy_estimate([float(v) for v in values["entropy"]])
    raise ValueError(f"unknown metric {metric!r}")


# --- the statuses -------------------------------------------------------------------


def category(d: float, metric: str, rule: Mapping[str, Any] = RULE) -> str:
    """The category of ``d = value / published - 1``; the boundaries are
    inclusive, within the rule's tolerance."""
    bands = rule[metric]
    tolerance = float(rule["tolerance"])
    if abs(d) <= float(bands["consistent"]) + tolerance:
        return CONSISTENT
    if abs(d) <= float(bands["inconclusive"]) + tolerance:
        return INCONCLUSIVE
    return NOT_REPRODUCED


def no_verdict_reason(
    found: Mapping[str, Any], metric: str, rule: Mapping[str, Any] = RULE
) -> str | None:
    """Why a completed run gets no verdict on ``metric``, or ``None`` if the
    gate is met and every value is finite."""
    if found["samples"] == 0 or found.get("scored_tokens", 1) == 0:
        return "no scored token" if metric == "gen_ppl" else "no sample"
    if not found["finite_values"]:
        return "a non-finite per-sample value"
    value = found["value"]
    if value is None or not math.isfinite(value):
        return "a non-finite value"
    se = found["relative_standard_error"]
    if se is None:
        return "standard error unavailable (fewer than two samples)"
    if not math.isfinite(se):
        return "a non-finite standard error"
    if se == 0:
        return "zero estimated standard error"
    if se > float(rule[metric]["gate"]) + float(rule["tolerance"]):
        return "estimated relative standard error above the gate"
    return None


def judge_metric(
    metric: str,
    values: Mapping[str, Sequence[Any]],
    *,
    published: float,
    rule: Mapping[str, Any] = RULE,
) -> dict[str, Any]:
    """The status of one metric of one completed run, with every reported
    value."""
    found = estimate(metric, values)
    reason = no_verdict_reason(found, metric, rule)
    value = found["value"]
    d = value / published - 1 if value is not None and math.isfinite(value) else None
    status = (
        NO_VERDICT if reason is not None or d is None else category(d, metric, rule)
    )
    return {"status": status, "reason": reason, "d": d, "published": published, **found}


def summary(statuses: Mapping[str, str]) -> str:
    """The only permitted summary sentence, over the (run, metric) pairs."""
    unknown = set(statuses.values()) - set(STATUSES)
    if unknown:
        raise ValueError(f"unknown statuses {sorted(unknown)}")
    counts = {s: sum(1 for v in statuses.values() if v == s) for s in STATUSES}
    evaluated = sum(counts[s] for s in EVALUATED)
    return (
        f"Of {evaluated} evaluated (row, metric) pairs, {counts[CONSISTENT]} are "
        f"consistent, {counts[INCONCLUSIVE]} inconclusive, {counts[NOT_REPRODUCED]} "
        f"not reproduced and {counts[NO_VERDICT]} without a verdict; "
        f"{counts[FAILED]} failed."
    )


def contrast(
    judged: Mapping[str, Mapping[str, Any]], targets: Mapping[str, Any]
) -> dict[str, Any]:
    """The descriptive ReMDM - MDLM difference of each metric beside the
    published difference; no category. ``None`` where a run has no finite
    value."""
    first, second = RUNS
    found: dict[str, Any] = {}
    for metric in METRICS:
        published = float(targets[second][metric]) - float(targets[first][metric])
        ours = None
        values = [
            judged[run].get("metrics", {}).get(metric, {}).get("value")
            for run in (first, second)
        ]
        if all(v is not None and math.isfinite(v) for v in values):
            ours = values[1] - values[0]
        found[metric] = {"difference": ours, "published_difference": published}
    return found


# --- the sizing ---------------------------------------------------------------------


def sizing(seconds_per_sample: float, rule: Mapping[str, Any] = RULE) -> dict[str, Any]:
    """The registered number of samples of a run from its pilot's seconds
    per sample (generation and scoring): the largest ``N`` of the menu whose
    predicted time ``N * seconds`` is within the budget; the smallest, with
    the reason, if none is or the timing is unusable (not finite and
    positive)."""
    menu = sorted((int(n) for n in rule["num_samples_menu"]), reverse=True)
    budget = float(rule["budget_seconds"])
    if not (math.isfinite(seconds_per_sample) and seconds_per_sample > 0):
        return {"num_samples": menu[-1], "num_samples_reason": "unusable pilot timing"}
    for n in menu:
        if n * seconds_per_sample <= budget:
            return {"num_samples": n, "num_samples_reason": None}
    return {
        "num_samples": menu[-1],
        "num_samples_reason": "the predicted time exceeds the budget at the "
        "smallest number of samples",
    }


def predicted_relative_standard_errors(
    values: Mapping[str, Sequence[Any]],
    num_samples: int,
    rule: Mapping[str, Any] = RULE,
) -> dict[str, Any]:
    """Each metric's relative standard error predicted at ``num_samples``
    from the pilot's samples (``SE_pilot * sqrt(n_pilot / N)``), and whether
    it misses the gate; ``None`` where the pilot's cannot be computed."""
    predicted: dict[str, Any] = {}
    for metric in METRICS:
        found = estimate(metric, values)
        se = found["relative_standard_error"]
        if se is None or not math.isfinite(se) or not found["finite_values"]:
            predicted[metric] = {
                "relative_standard_error": None,
                "expected_no_verdict": None,
            }
            continue
        scaled = se * math.sqrt(found["samples"] / num_samples)
        predicted[metric] = {
            "relative_standard_error": scaled,
            "expected_no_verdict": scaled > float(rule[metric]["gate"]),
        }
    return predicted


# --- the registration ---------------------------------------------------------------


def _check_values(values: Any, count: int, where: str) -> list[str]:
    """How ``values`` fails to hold ``count`` per-sample entries of each
    kind (an empty list if it does)."""
    if not isinstance(values, Mapping) or sorted(values) != sorted(VALUE_KEYS):
        return [f"{where}: not the per-sample values {list(VALUE_KEYS)}"]
    found = []
    for key in VALUE_KEYS:
        entry = values[key]
        if not isinstance(entry, list) or len(entry) != count:
            found.append(f"{where}: {key} is not one entry per sample")
        elif key in ("scored_tokens", "dropped_tokens") and not all(
            is_int(v) and v >= 0 for v in entry
        ):
            found.append(f"{where}: {key} is not non-negative integers")
        elif key in ("nll_sum", "entropy") and not all(
            (isinstance(v, float | int) and not isinstance(v, bool))
            or v in ("nan", "inf", "-inf")
            for v in entry
        ):
            found.append(f"{where}: {key} is not numbers")
    return found


def build_registration(
    pilot: Mapping[str, Any],
    config: Mapping[str, Any],
    *,
    config_sha256: str,
    pilot_sha256: str,
) -> dict[str, Any]:
    """The registration, as a function of the pilot record and config.json
    only (the guard and the judge recompute it and require equality).

    A run whose pilot failed is registered as failed and not run. The
    number of samples is read from the pilot record (the pilot derives it
    from its timing, which is not recorded) and must be one of the menu; the
    predicted standard errors are recomputed from the pilot's values.

    Raises:
        ValueError: If the pilot record's seeds, sampler configuration,
            batch size, values or number of samples are not those the rule
            fixes.
    """
    rule = config["rule"]
    generation = config["generation"]
    menu = [int(n) for n in rule["num_samples_menu"]]
    batch_size = int(generation["batch_size"])
    if pilot.get("batch_size") != batch_size:
        raise ValueError(
            f"the pilot's batch size {pilot.get('batch_size')!r} is not {batch_size}"
        )
    fixed = {
        "checkpoint": config["checkpoint"],
        "scoring": config["scoring"],
        "sequence_length": generation["sequence_length"],
        "precision": generation["precision"],
        "device": generation["device"],
    }
    for key, value in fixed.items():
        if normalized(pilot.get(key)) != normalized(value):
            raise ValueError(f"the pilot's {key} is not the configured one")
    entries: dict[str, Any] = {}
    for run in RUNS:
        entry = pilot["runs"][run]
        sampler = config["runs"][run]["sampler"]
        if entry["status"] == FAILED:
            entries[run] = {
                "status": FAILED,
                "reason": "failed in the pilot",
                "error": entry["error"],
            }
            continue
        seed, expected = entry.get("seed"), pilot_seed(run, rule)
        if not is_int(seed) or seed != expected:
            raise ValueError(
                f"{run}: the pilot records the seed {seed!r}, not {expected}"
            )
        if entry.get("sampler") != sampler:
            raise ValueError(f"{run}: the pilot's sampler is not the configured one")
        samples = int(rule["pilot_samples"])
        problems = _check_values(entry.get("values"), samples, run)
        if problems:
            raise ValueError("; ".join(problems))
        n = entry.get("num_samples")
        if not is_int(n) or n not in menu:
            raise ValueError(f"{run}: the number of samples {n!r} is not one of {menu}")
        entries[run] = {
            "status": "registered",
            "seed": registered_seed(run, rule),
            "num_samples": n,
            "num_samples_reason": entry.get("num_samples_reason"),
            "chunk_sizes": chunk_sizes(n, batch_size),
            "sampler": sampler,
            "predicted": predicted_relative_standard_errors(entry["values"], n, rule),
        }
    return normalized(
        {
            "rule": dict(rule),
            "targets": config["targets"],
            "config_sha256": config_sha256,
            "pilot_sha256": pilot_sha256,
            "code_digest": pilot["code_digest"],
            "batch_size": batch_size,
            "sequence_length": int(generation["sequence_length"]),
            "precision": generation["precision"],
            "device": generation["device"],
            "checkpoint": config["checkpoint"],
            "scoring": config["scoring"],
            "runs": entries,
        }
    )


# --- the evidence and the judgement -------------------------------------------------


def chunk_mismatches(
    run: str,
    index: int,
    record: Mapping[str, Any],
    registration: Mapping[str, Any],
    registration_sha256: str,
    tokens: Any,
) -> list[str]:
    """Every way a stored chunk record and its tokens differ from what the
    registration fixes.

    The samples of a chunk depend on, and the registration binds: the run's
    seed and the chunk's seed derived from it, the number of samples of the
    chunk, the batch size, the sequence length, the sampler's configuration,
    the precision and the device; the checkpoint's revision and file hash;
    and the code (``code_digest``, which covers config.json). The values
    also depend on the scorer's pin and the scoring settings. Each of these
    is recorded in the chunk and compared here; the per-sample values
    themselves are the evidence and are checked for their shape and types.
    The tokens (``None`` without a tokens file) must be the registered
    number of rows of the registered length, with ids in the scorer's
    vocabulary, and hash to the record's ``tokens_sha256``. That the stored
    values are the scorer's output for these tokens is not checked: that
    would mean scoring them again.
    """
    entry = registration["runs"][run]
    sizes = entry["chunk_sizes"]
    if not 0 <= index < len(sizes):
        return [f"chunk {index} is not a registered chunk"]
    expected = {
        "registration_sha256": registration_sha256,
        "run": run,
        "chunk": index,
        "seed": entry["seed"],
        "chunk_seed": chunk_seed(entry["seed"], index, registration["rule"]),
        "samples": sizes[index],
        "batch_size": registration["batch_size"],
        "sequence_length": registration["sequence_length"],
        "sampler": entry["sampler"],
        "precision": registration["precision"],
        "device": registration["device"],
        "checkpoint": registration["checkpoint"],
        "scoring": registration["scoring"],
        "code_digest": registration["code_digest"],
    }
    found = [k for k, v in expected.items() if record.get(k) != v]
    for key in ("seed", "chunk_seed", "samples", "chunk"):
        if key not in found and not is_int(record.get(key)):
            found.append(key)
    found += _check_values(record.get("values"), sizes[index], "values")
    found += tokens_mismatches(
        tokens,
        {**record, "samples": sizes[index]},
        int(registration["sequence_length"]),
        int(registration["scoring"]["vocab_size"]),
    )
    return found


def failure_mismatches(
    run: str, failure: Mapping[str, Any], registration_sha256: str
) -> list[str]:
    expected = {"registration_sha256": registration_sha256, "run": run}
    return [k for k, v in expected.items() if failure.get(k) != v]


def judge(
    registration: Mapping[str, Any],
    registration_sha256: str,
    chunks: Mapping[str, Mapping[int, Mapping[str, Any]]],
    failures: Mapping[str, Sequence[Mapping[str, Any]]],
    tokens: Mapping[str, Mapping[int, Any]],
) -> dict[str, Any]:
    """The status of every (run, metric) pair, the contrast and the summary.

    ``tokens`` holds each stored chunk's tokens as read from its tokens
    file, ``None`` (or absent) where there is none.

    Every stored chunk and failure record is checked against the
    registration first; evidence that does not match makes the run failed,
    never a verdict. A registered run without a valid record for every
    registered chunk is failed, with the error classes of its failure
    records as recorded (diagnostics, not checked further).

    Raises:
        ValueError: If there is evidence for a run that is not registered.
    """
    rule = registration["rule"]
    targets = registration["targets"]
    entries = registration["runs"]
    stray = sorted(
        run
        for run in {*chunks, *failures}
        if run not in entries or entries[run]["status"] != "registered"
    )
    if stray:
        raise ValueError(f"evidence for runs that are not registered: {stray}")
    runs: dict[str, Any] = {}
    for run in RUNS:
        entry = entries[run]
        if entry["status"] == FAILED:
            runs[run] = {
                "status": FAILED,
                "reason": "failed in the pilot",
                "errors": [entry.get("error")],
            }
            continue
        attempts = list(failures.get(run, ()))
        errors = [failure.get("error") for failure in attempts]
        mismatches = [
            f"failure {i + 1}: {m}"
            for i, failure in enumerate(attempts)
            for m in failure_mismatches(run, failure, registration_sha256)
        ]
        stored = chunks.get(run, {})
        for index in sorted(stored):
            mismatches += [
                f"chunk {index}: {m}"
                for m in chunk_mismatches(
                    run,
                    index,
                    stored[index],
                    registration,
                    registration_sha256,
                    tokens.get(run, {}).get(index),
                )
            ]
        if mismatches:
            runs[run] = {
                "status": FAILED,
                "reason": MISMATCH,
                "mismatches": mismatches,
                "errors": errors,
            }
            continue
        missing = [i for i in range(len(entry["chunk_sizes"])) if i not in stored]
        if missing:
            runs[run] = {
                "status": FAILED,
                "reason": "no valid result",
                "missing_chunks": len(missing),
                "errors": errors,
            }
            continue
        values = {
            key: [v for index in sorted(stored) for v in stored[index]["values"][key]]
            for key in VALUE_KEYS
        }
        runs[run] = {
            "status": "completed",
            "num_samples": entry["num_samples"],
            "truncated_texts": sum(1 for v in values["dropped_tokens"] if v > 0),
            "dropped_tokens": sum(values["dropped_tokens"]),
            "metrics": {
                metric: judge_metric(
                    metric,
                    values,
                    published=float(targets[run][metric]),
                    rule=rule,
                )
                for metric in METRICS
            },
            "errors": errors,
        }
    statuses = {
        f"{run}/{metric}": runs[run]["metrics"][metric]["status"]
        if runs[run]["status"] == "completed"
        else FAILED
        for run in RUNS
        for metric in METRICS
    }
    return {
        "runs": runs,
        "statuses": statuses,
        "contrast": contrast(runs, targets),
        "summary": summary(statuses),
    }
