"""The comparison rule of DLMKit's ancestral sampling of the published Duo
checkpoint at T = 128 with Table 5 of Sahoo et al. (arXiv:2506.10892v3), as
pure functions of config.json, the pilot record and the stored records.

The estimates of the generative perplexity and of the entropy, their
standard errors, the gate test, the seeds of the chunks and the checks of
the tokens are the ReMDM rule's (``experiments/remdm/rule.py``), imported by
path. What is new here: two runs of the same sampler in two precisions (the
main run in the publisher's precision path, its pair in float32), each with
its own number of samples; bands widened by the pilot's spread and the
published values' own sampling error; and the verdict, whose category must
not depend on the precision.
"""

import importlib.util
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any


def _remdm_rule() -> ModuleType:
    path = Path(__file__).resolve().parents[1] / "remdm" / "rule.py"
    spec = importlib.util.spec_from_file_location("duo_gen_ppl_remdm_rule", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_shared = _remdm_rule()

RUNS = ("main", "pair")
ROW = "duo"
METRICS = _shared.METRICS
VALUE_KEYS = _shared.VALUE_KEYS
CONSISTENT = _shared.CONSISTENT
INCONCLUSIVE = _shared.INCONCLUSIVE
NOT_REPRODUCED = _shared.NOT_REPRODUCED
NO_VERDICT = _shared.NO_VERDICT
FAILED = _shared.FAILED
MISMATCH = _shared.MISMATCH

json_value = _shared.json_value
normalized = _shared.normalized
is_int = _shared.is_int
tokens_sha256 = _shared.tokens_sha256
tokens_mismatches = _shared.tokens_mismatches
chunk_seed = _shared.chunk_seed
chunk_sizes = _shared.chunk_sizes
estimate = _shared.estimate
no_verdict_reason = _shared.no_verdict_reason
summary = _shared.summary
check_values = _shared._check_values
failure_mismatches = _shared.failure_mismatches


# --- seeds --------------------------------------------------------------------------


def registered_seed(run: str, rule: Mapping[str, Any]) -> int:
    """``C`` plus the run's registered offset (``C + 100`` main, ``C + 200``
    pair)."""
    return int(rule["seed_constant"]) + int(rule["registered_seed_offsets"][run])


def pilot_seed(run: str, rule: Mapping[str, Any]) -> int:
    """``C`` plus the run's pilot offset (``C + 1000`` main, ``C + 1001``
    pair)."""
    return int(rule["seed_constant"]) + int(rule["pilot_seed_offsets"][run])


def warmup_seed(rule: Mapping[str, Any]) -> int:
    """``C + 999``: the seed of the pilot's untimed warm-up batches, whose
    samples are discarded."""
    return int(rule["seed_constant"]) + int(rule["warmup_seed_offset"])


# --- the bands ----------------------------------------------------------------------


def bands(values: Mapping[str, Sequence[Any]], config: Mapping[str, Any]) -> dict:
    """Each metric's gate and bands, from the main run's pilot ``values``.

    With ``s`` the pilot's relative standard error, ``s_ours = s sqrt(n /
    N)`` is predicted at the main run's ``N`` samples and ``s_pub = s sqrt(n
    / M)`` at the ``M`` samples behind the published value. The consistent
    band is ``max(floor, r + z sqrt(s_ours^2 + s_pub^2))``, with ``r`` the
    published value's rounding relative to it and ``z`` the interval
    multiplier; the inconclusive band adds the margin. Where the pilot's
    standard error cannot be computed, the band is the floor and
    ``widened`` is ``None``.
    """
    rule = config["rule"]
    pilot_count = None
    found: dict[str, Any] = {}
    for metric in METRICS:
        settings = rule[metric]
        floor = float(settings["consistent_floor"])
        estimated = estimate(metric, values)
        pilot_count = estimated["samples"]
        se = estimated["relative_standard_error"]
        entry: dict[str, Any] = {
            "gate": float(settings["gate"]),
            "consistent": floor,
            "widened": None,
            "pilot_relative_standard_error": None,
            "relative_standard_error": None,
            "publisher_relative_standard_error": None,
            "rounding": float(settings["rounding"]) / float(config["targets"][metric]),
        }
        if se is not None and math.isfinite(se) and estimated["finite_values"]:
            ours = se * math.sqrt(pilot_count / int(rule["num_samples"]["main"]))
            publisher = se * math.sqrt(pilot_count / int(rule["published_samples"]))
            width = entry["rounding"] + float(rule["interval_multiplier"]) * math.hypot(
                ours, publisher
            )
            entry.update(
                consistent=max(floor, width),
                widened=width > floor,
                pilot_relative_standard_error=se,
                relative_standard_error=ours,
                publisher_relative_standard_error=publisher,
            )
        entry["inconclusive"] = entry["consistent"] + float(
            settings["inconclusive_margin"]
        )
        found[metric] = entry
    return normalized(found)


def predicted(
    values: Mapping[str, Sequence[Any]], num_samples: int, rule: Mapping[str, Any]
) -> dict[str, Any]:
    """Each metric's relative standard error predicted at ``num_samples``
    from the pilot's ``values``, and whether it misses the gate; ``None``
    where the pilot's cannot be computed."""
    found: dict[str, Any] = {}
    for metric in METRICS:
        estimated = estimate(metric, values)
        se = estimated["relative_standard_error"]
        if se is None or not math.isfinite(se) or not estimated["finite_values"]:
            found[metric] = {
                "relative_standard_error": None,
                "expected_no_verdict": None,
            }
            continue
        scaled = se * math.sqrt(estimated["samples"] / num_samples)
        found[metric] = {
            "relative_standard_error": scaled,
            "expected_no_verdict": scaled > float(rule[metric]["gate"]),
        }
    return found


# --- the registration ---------------------------------------------------------------


def fixed_settings(config: Mapping[str, Any]) -> dict[str, Any]:
    """The settings every record must hold as configured."""
    generation = config["generation"]
    return {
        "batch_size": generation["batch_size"],
        "sequence_length": generation["sequence_length"],
        "device": generation["device"],
        "checkpoint": config["checkpoint"],
        "scoring": config["scoring"],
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

    Each run whose pilot completed is registered with its own number of
    samples, seed and precision, and its standard errors predicted at that
    number; one whose pilot failed is registered failed. The pair is only
    the precision condition of the main run, so without the main run it is
    not run either. The bands come from the main run's pilot values.

    Raises:
        ValueError: If the pilot record's settings, seeds, samplers,
            precisions or values are not those the rule fixes.
    """
    rule = config["rule"]
    for key, value in fixed_settings(config).items():
        if normalized(pilot.get(key)) != normalized(value):
            raise ValueError(f"the pilot's {key} is not the configured one")
    batch_size = int(config["generation"]["batch_size"])
    samples = int(rule["pilot_samples"])
    entries: dict[str, Any] = {}
    for run in RUNS:
        entry = pilot["runs"][run]
        configured = config["runs"][run]
        if entry.get("status") == FAILED:
            entries[run] = {
                "status": FAILED,
                "reason": "failed in the pilot",
                "error": entry.get("error"),
            }
            continue
        seed, expected = entry.get("seed"), pilot_seed(run, rule)
        if not is_int(seed) or seed != expected:
            raise ValueError(
                f"{run}: the pilot records the seed {seed!r}, not {expected}"
            )
        if entry.get("sampler") != configured["sampler"]:
            raise ValueError(f"{run}: the pilot's sampler is not the configured one")
        if entry.get("precision") != configured["precision"]:
            raise ValueError(f"{run}: the pilot's precision is not the configured one")
        if entry.get("samples") != samples:
            raise ValueError(f"{run}: the pilot does not hold {samples} samples")
        problems = check_values(entry.get("values"), samples, run)
        if problems:
            raise ValueError("; ".join(problems))
        n = int(rule["num_samples"][run])
        entries[run] = {
            "status": "registered",
            "seed": registered_seed(run, rule),
            "num_samples": n,
            "chunk_sizes": chunk_sizes(n, batch_size),
            "sampler": configured["sampler"],
            "precision": configured["precision"],
            "predicted": predicted(entry["values"], n, rule),
            "pilot_special_ids": entry.get("special_ids"),
            "pilot_truncated_texts": sum(
                1 for v in entry["values"]["dropped_tokens"] if v > 0
            ),
        }
    found_bands = None
    if entries["main"]["status"] == FAILED:
        if entries["pair"]["status"] != FAILED:
            entries["pair"] = {
                "status": FAILED,
                "reason": "not run: the main run failed in the pilot",
                "error": None,
            }
    else:
        found_bands = bands(pilot["runs"]["main"]["values"], config)
    return normalized(
        {
            "rule": dict(rule),
            "targets": config["targets"],
            "config_sha256": config_sha256,
            "pilot_sha256": pilot_sha256,
            "code_digest": pilot["code_digest"],
            **fixed_settings(config),
            "bands": found_bands,
            "runs": entries,
        }
    )


# --- the verdict --------------------------------------------------------------------


def category(d: float, metric_bands: Mapping[str, Any], tolerance: float) -> str:
    """The category of ``d = value / published - 1``; the boundaries are
    inclusive, within ``tolerance``."""
    if abs(d) <= float(metric_bands["consistent"]) + tolerance:
        return CONSISTENT
    if abs(d) <= float(metric_bands["inconclusive"]) + tolerance:
        return INCONCLUSIVE
    return NOT_REPRODUCED


def _finite(value: Any) -> bool:
    return value is not None and math.isfinite(value)


def precision_difference(
    main: Mapping[str, Any], pair: Mapping[str, Any]
) -> dict[str, Any]:
    """The main run's value relative to the pair's, ``main / pair - 1``, and
    its standard error ``sqrt(s_main^2 + s_pair^2)`` from the two relative
    standard errors (the runs are independent: their chains part at the
    first draw that differs). ``None`` where it cannot be computed."""
    found: dict[str, Any] = {"relative": None, "standard_error": None}
    if _finite(main["value"]) and _finite(pair["value"]) and pair["value"] != 0:
        found["relative"] = main["value"] / pair["value"] - 1
        first = main["relative_standard_error"]
        second = pair["relative_standard_error"]
        if _finite(first) and _finite(second):
            found["standard_error"] = math.hypot(first, second)
    return found


def verdict(
    metric: str,
    main: Mapping[str, Sequence[Any]],
    pair: Mapping[str, Sequence[Any]] | None,
    registration: Mapping[str, Any],
) -> dict[str, Any]:
    """The status of ``metric`` from the per-sample values of the main run
    and of the pair (``None`` if the pair failed).

    The main estimate must be finite and meet the gate, and the pair's
    estimate must be finite (it has no gate: it only tests whether the
    category depends on the precision), or there is no verdict. The
    category of ``d = value / published - 1`` is computed for both runs with
    the registered bands; if they differ, the status is inconclusive.
    """
    rule = registration["rule"]
    metric_bands = registration["bands"][metric]
    tolerance = float(rule["tolerance"])
    published = float(registration["targets"][metric])
    found = estimate(metric, main)
    result: dict[str, Any] = {
        "status": NO_VERDICT,
        "reason": None,
        "published": published,
        "bands": dict(metric_bands),
        **found,
        "d": found["value"] / published - 1 if _finite(found["value"]) else None,
        "pair": None,
        "d_pair": None,
        "category_main": None,
        "category_pair": None,
        "precision_difference": None,
    }
    reason = no_verdict_reason(found, metric, {**rule, metric: metric_bands})
    if reason is not None:
        result["reason"] = reason
        return result
    if pair is None:
        result["reason"] = "no precision pair"
        return result
    paired = estimate(metric, pair)
    result["pair"] = paired
    if not paired["finite_values"] or not _finite(paired["value"]):
        result["reason"] = "no precision pair"
        return result
    d = result["d"]
    assert d is not None  # the gate requires a finite value
    d_pair = paired["value"] / published - 1
    first = category(d, metric_bands, tolerance)
    second = category(d_pair, metric_bands, tolerance)
    result.update(
        d_pair=d_pair,
        category_main=first,
        category_pair=second,
        precision_difference=precision_difference(found, paired),
    )
    if first == second:
        result["status"] = first
    else:
        result["status"] = INCONCLUSIVE
        result["reason"] = "the category depends on the precision"
    return result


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
    registration fixes: the run's seed and the chunk's seed, the number of
    samples, the batch size, the sequence length, the sampler, the
    precision, the device, the checkpoint, the scoring and the code; the
    per-sample values' shape and types; and the tokens (``None`` without a
    tokens file), which must be the registered rows of generated ids
    (``[0, generated_vocab_size)``) hashing to the record's
    ``tokens_sha256``. That the values are the scorer's output for these
    tokens is not checked: that would mean scoring them again."""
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
        "precision": entry["precision"],
        "device": registration["device"],
        "checkpoint": registration["checkpoint"],
        "scoring": registration["scoring"],
        "code_digest": registration["code_digest"],
    }
    found = [k for k, v in expected.items() if record.get(k) != v]
    for key in ("seed", "chunk_seed", "samples", "chunk"):
        if key not in found and not is_int(record.get(key)):
            found.append(key)
    found += check_values(record.get("values"), sizes[index], "values")
    found += tokens_mismatches(
        tokens,
        {**record, "samples": sizes[index]},
        int(registration["sequence_length"]),
        int(registration["scoring"]["generated_vocab_size"]),
    )
    return found


def _judge_run(
    run: str,
    registration: Mapping[str, Any],
    registration_sha256: str,
    stored: Mapping[int, Mapping[str, Any]],
    attempts: Sequence[Mapping[str, Any]],
    tokens: Mapping[int, Any],
) -> dict[str, Any]:
    entry = registration["runs"][run]
    if entry["status"] == FAILED:
        return {
            "status": FAILED,
            "reason": entry["reason"],
            "errors": [entry.get("error")],
        }
    errors = [failure.get("error") for failure in attempts]
    mismatches = [
        f"failure {i + 1}: {m}"
        for i, failure in enumerate(attempts)
        for m in failure_mismatches(run, failure, registration_sha256)
    ]
    for index in sorted(stored):
        mismatches += [
            f"chunk {index}: {m}"
            for m in chunk_mismatches(
                run,
                index,
                stored[index],
                registration,
                registration_sha256,
                tokens.get(index),
            )
        ]
    if mismatches:
        return {
            "status": FAILED,
            "reason": MISMATCH,
            "mismatches": mismatches,
            "errors": errors,
        }
    missing = [i for i in range(len(entry["chunk_sizes"])) if i not in stored]
    if missing:
        return {
            "status": FAILED,
            "reason": "no valid result",
            "missing_chunks": len(missing),
            "errors": errors,
        }
    values = {
        key: [v for index in sorted(stored) for v in stored[index]["values"][key]]
        for key in VALUE_KEYS
    }
    return {
        "status": "completed",
        "num_samples": entry["num_samples"],
        "truncated_texts": sum(1 for v in values["dropped_tokens"] if v > 0),
        "dropped_tokens": sum(values["dropped_tokens"]),
        "values": values,
        "errors": errors,
    }


def judge(
    registration: Mapping[str, Any],
    registration_sha256: str,
    chunks: Mapping[str, Mapping[int, Mapping[str, Any]]],
    failures: Mapping[str, Sequence[Mapping[str, Any]]],
    tokens: Mapping[str, Mapping[int, Any]],
) -> dict[str, Any]:
    """The status of each metric of the row, the precision difference and
    the summary.

    Every stored chunk and failure record is checked against the
    registration first; evidence that does not match makes its run failed,
    never a verdict. A registered run without a valid record for every
    registered chunk is failed. A failed main run fails both metrics; a
    failed pair leaves them without a verdict.

    Raises:
        ValueError: If there is evidence for a run that is not registered.
    """
    entries = registration["runs"]
    stray = sorted(
        run
        for run in {*chunks, *failures}
        if run not in entries or entries[run]["status"] != "registered"
    )
    if stray:
        raise ValueError(f"evidence for runs that are not registered: {stray}")
    runs = {
        run: _judge_run(
            run,
            registration,
            registration_sha256,
            chunks.get(run, {}),
            list(failures.get(run, ())),
            tokens.get(run, {}),
        )
        for run in RUNS
    }
    verdicts: dict[str, Any] = {}
    for metric in METRICS:
        if runs["main"]["status"] != "completed":
            verdicts[metric] = {"status": FAILED, "reason": "the main run failed"}
            continue
        pair = runs["pair"]["values"] if runs["pair"]["status"] == "completed" else None
        verdicts[metric] = verdict(metric, runs["main"]["values"], pair, registration)
    for found in runs.values():
        found.pop("values", None)
    statuses = {f"{ROW}/{metric}": verdicts[metric]["status"] for metric in METRICS}
    return {
        "runs": runs,
        "verdicts": verdicts,
        "statuses": statuses,
        "summary": summary(statuses),
    }
