"""The comparison rule of the likelihood bound of the published Duo
checkpoint on OpenWebText with Table 1 of Sahoo et al. (arXiv:2506.10892v3),
as pure functions. The constants are those of config.json (``rule``).

The compared quantity is ``P = exp(D / (1 - t_min))``: ``D`` is the mean
over the validation rows of each row's diffusion term of the truncated
score-entropy bound at ``t_min`` (in nats per token; the exact prior term
is left out), so ``D / (1 - t_min)`` estimates the mean of the integrand
over ``t`` uniform on ``[t_min, 1]``, which is what the publisher's
evaluation averages. Its standard error is the spread of the per-row values
over the square root of the number of rows, which also holds the spread of
the rows themselves: an upper bound on the Monte Carlo error of the bound of
these fixed rows.

The registration is a function of the pilot record and config.json only:
it fixes the number of time samples, the chunks, the seeds, the paired
precision chunks and the bands before any registered value exists. The
judgement recomputes the estimates and the status from the stored per-row
values; a stored status is never read.
"""

import hashlib
import json
import math
import random
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

CONFIG = json.loads(Path(__file__).with_name("config.json").read_text())
RULE: dict[str, Any] = CONFIG["rule"]
RUNS = ("main", "pair")

CONSISTENT = "consistent"
INCONCLUSIVE = "inconclusive"
NOT_REPRODUCED = "not reproduced"
NO_VERDICT = "no verdict"
FAILED = "failed"
STATUSES = (CONSISTENT, INCONCLUSIVE, NOT_REPRODUCED, NO_VERDICT, FAILED)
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


def is_number(value: Any) -> bool:
    """A recorded number: an int or float (not a bool), or a non-finite
    float as written by :func:`json_value`."""
    if isinstance(value, bool):
        return False
    return isinstance(value, int | float) or value in ("nan", "inf", "-inf")


def sha256_ints(values: Sequence[int]) -> str:
    """The SHA-256 of integers as their decimal JSON list."""
    return hashlib.sha256(json.dumps([int(v) for v in values]).encode()).hexdigest()


# --- seeds, chunks and pairs ------------------------------------------------------


def _seed(offset: str, rule: Mapping[str, Any]) -> int:
    return int(rule["seed_constant"]) + int(rule[offset])


def main_seed(rule: Mapping[str, Any] = RULE) -> int:
    """``C + 100``: the seed of the registered run (both precisions)."""
    return _seed("main_seed_offset", rule)


def pair_chunks_seed(rule: Mapping[str, Any] = RULE) -> int:
    """``C + 200``: the seed of the choice of the paired precision chunks."""
    return _seed("pair_selection_offset", rule)


def pilot_rows_seed(rule: Mapping[str, Any] = RULE) -> int:
    """``C + 400``: the seed of the choice of the pilot's rows."""
    return _seed("pilot_rows_offset", rule)


def warmup_seed(rule: Mapping[str, Any] = RULE) -> int:
    """``C + 999``: the seed of the pilot's warm-up batch, whose values are
    discarded."""
    return _seed("warmup_seed_offset", rule)


def pilot_seed(
    num_time_samples: int, repeat: int, rule: Mapping[str, Any] = RULE
) -> int:
    """``C + 1000 + 10 i + p``: pass ``p`` (0 or 1) of the pilot at the
    ``i``-th number of time samples of the menu."""
    if repeat not in (0, 1):
        raise ValueError(f"the pilot has passes 0 and 1, not {repeat}")
    index = list(rule["num_time_samples_menu"]).index(num_time_samples)
    return _seed("pilot_seed_offset", rule) + 10 * index + repeat


def chunk_seed(seed: int, index: int, rule: Mapping[str, Any] = RULE) -> int:
    """The seed of chunk ``index`` of a run seeded ``seed``: ``seed * S +
    index`` with the stride ``S``.

    Raises:
        ValueError: If ``index`` is not in ``[0, S)``.
    """
    stride = int(rule["chunk_seed_stride"])
    if not 0 <= index < stride:
        raise ValueError(f"chunk index {index} is not in [0, {stride})")
    return int(seed) * stride + int(index)


def chunk_bounds(num_rows: int, chunk_rows: int) -> list[list[int]]:
    """The ``[start, stop)`` rows of each chunk, in order: ``chunk_rows``
    each, the last with the remainder."""
    if num_rows < 0 or chunk_rows < 1:
        raise ValueError(
            f"need num_rows >= 0 and chunk_rows >= 1, got {num_rows} and {chunk_rows}"
        )
    return [
        [start, min(start + chunk_rows, num_rows)]
        for start in range(0, num_rows, chunk_rows)
    ]


def pair_chunk_indices(num_chunks: int, count: int, *, seed: int) -> list[int]:
    """``count`` distinct chunk indices of ``range(num_chunks)``, drawn by
    Python's ``random.Random(seed).sample``, in ascending order."""
    if not 0 < count <= num_chunks:
        raise ValueError(f"cannot draw {count} of {num_chunks} chunks")
    return sorted(random.Random(seed).sample(range(num_chunks), count))


# --- the estimate and its standard error --------------------------------------------


def _floats(values: Sequence[Any]) -> list[float]:
    return [float(v) for v in values]


def _variance(values: Sequence[float]) -> float:
    mean = sum(values) / len(values)
    return sum((v - mean) ** 2 for v in values) / (len(values) - 1)


def _exp(value: float) -> float:
    try:
        return math.exp(value)
    except OverflowError:
        return math.inf


def bound_estimate(values: Sequence[Any], *, t_min: float) -> dict[str, Any]:
    """``D`` (the mean of the per-row values, nats per token), its standard
    error ``sd / sqrt(N)`` (``sd`` with ``N - 1``), ``log P = D / (1 -
    t_min)``, ``P`` and the relative standard error of ``P`` to first order,
    ``SE / (1 - t_min)``. Values that cannot be computed are ``None``."""
    rows = _floats(values)
    found: dict[str, Any] = {
        "rows": len(rows),
        "finite_values": all(math.isfinite(v) for v in rows),
        "diffusion": None,
        "standard_error": None,
        "log_value": None,
        "value": None,
        "relative_standard_error": None,
    }
    if not rows:
        return found
    scale = 1.0 - float(t_min)
    mean = sum(rows) / len(rows)
    found.update(diffusion=mean, log_value=mean / scale, value=_exp(mean / scale))
    if len(rows) < 2 or not found["finite_values"]:
        return found
    se = math.sqrt(_variance(rows) / len(rows))
    found.update(standard_error=se, relative_standard_error=se / scale)
    return found


def paired_difference(
    first: Sequence[Any], second: Sequence[Any], *, t_min: float
) -> dict[str, Any]:
    """The mean per-row difference ``first - second`` (nats per token), its
    standard error over the rows, and its relative effect on ``P``,
    ``exp(mean / (1 - t_min)) - 1``.

    Raises:
        ValueError: If the two are not paired (of different lengths).
    """
    a, b = _floats(first), _floats(second)
    if len(a) != len(b):
        raise ValueError("the values are not paired: different numbers of rows")
    differences = [x - y for x, y in zip(a, b, strict=True)]
    found: dict[str, Any] = {
        "rows": len(differences),
        "mean": None,
        "standard_error": None,
        "relative_effect": None,
    }
    if len(differences) < 2 or not all(math.isfinite(d) for d in differences):
        return found
    mean = sum(differences) / len(differences)
    found.update(
        mean=mean,
        standard_error=math.sqrt(_variance(differences) / len(differences)),
        relative_effect=_exp(mean / (1.0 - float(t_min))) - 1,
    )
    return found


def pilot_variances(first: Sequence[Any], second: Sequence[Any]) -> dict[str, float]:
    """From two independent passes over the same rows: ``total``, the
    variance of a row's value (the mean of the two passes' sample
    variances; the spread of the rows and of the draws), and
    ``monte_carlo``, the variance of the draws alone (half the sample
    variance of the per-row differences)."""
    a, b = _floats(first), _floats(second)
    if len(a) != len(b) or len(a) < 2:
        raise ValueError("two passes over the same rows (at least two) are needed")
    return {
        "total": (_variance(a) + _variance(b)) / 2,
        "monte_carlo": _variance([x - y for x, y in zip(a, b, strict=True)]) / 2,
    }


# --- the registration ---------------------------------------------------------------


def _check_values(values: Any, count: int, where: str) -> None:
    if not isinstance(values, list) or len(values) != count:
        raise ValueError(f"{where}: the values are not one per row ({count})")
    if not all(is_number(v) and math.isfinite(float(v)) for v in values):
        raise ValueError(f"{where}: the values are not finite numbers")


def _fixed(config: Mapping[str, Any]) -> dict[str, Any]:
    """What the pilot record must hold as config.json fixes it."""
    estimator = config["estimator"]
    data = config["data"]
    return {
        "t_min": estimator["t_min"],
        "batch_size": estimator["batch_size"],
        "sequence_length": data["sequence_length"],
        "precision": config["precision"],
        "device": estimator["device"],
        "checkpoint": config["checkpoint"],
        "data": {"rows": data["rows"], "rows_sha256": data["rows_sha256"]},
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

    For each number of time samples ``K`` of the menu, the pilot holds two
    passes over the same ``pilot_rows`` rows in the main precision. The
    relative standard error predicted for all the rows is ``sqrt(v_K / N) /
    (1 - t_min)`` with ``v_K`` the total variance of a row's value; the
    registered ``K`` is the smallest whose prediction meets the target (the
    largest of the menu if none does, flagged as expected to miss the gate
    if it is above it). The publisher's Monte Carlo error is estimated as
    that of one draw of ``t`` per row, ``sqrt(m_1 / N) / (1 - t_min)`` with
    ``m_1`` the Monte Carlo variance at the smallest ``K`` (its draws are
    stratified over each batch of 8 rows, which can only lower it). The
    consistent band is ``max(floor, r + z sqrt(s^2 + s_pub^2))`` with ``r``
    the published value's rounding relative to it, ``s`` the predicted
    relative standard error at the registered ``K`` and ``z`` the interval
    multiplier; the inconclusive band adds the margin.

    Raises:
        ValueError: If the pilot record's settings, seeds, rows or values are
            not those the rule fixes, or its precision pass is not paired
            with its first main pass.
    """
    rule = config["rule"]
    estimator = config["estimator"]
    data = config["data"]
    for key, value in _fixed(config).items():
        if normalized(pilot.get(key)) != normalized(value):
            raise ValueError(f"the pilot's {key} is not the configured one")
    count = int(rule["pilot_rows"])
    rows = pilot.get("rows", {})
    if rows.get("count") != count or rows.get("seed") != pilot_rows_seed(rule):
        raise ValueError(f"the pilot's rows are not {count} rows drawn by the rule")
    menu = [int(k) for k in rule["num_time_samples_menu"]]
    passes = pilot.get("passes", {})
    if sorted(passes) != sorted(str(k) for k in menu):
        raise ValueError(f"the pilot's passes are not those of the menu {menu}")
    n = int(data["rows"])
    scale = 1.0 - float(estimator["t_min"])
    predicted: dict[str, Any] = {}
    variances: dict[int, dict[str, float]] = {}
    for k in menu:
        entries = passes[str(k)]
        if not isinstance(entries, list) or len(entries) != 2:
            raise ValueError(f"the pilot's passes at K = {k} are not two")
        for repeat, entry in enumerate(entries):
            if entry.get("seed") != pilot_seed(k, repeat, rule):
                raise ValueError(f"the pilot's seed at K = {k}, pass {repeat}")
            _check_values(entry.get("values"), count, f"K = {k}, pass {repeat}")
        variances[k] = pilot_variances(entries[0]["values"], entries[1]["values"])
        relative = math.sqrt(variances[k]["total"] / n) / scale
        predicted[str(k)] = {
            "relative_standard_error": relative,
            "expected_no_verdict": relative > float(rule["gate"]),
            "variance": variances[k],
        }
    pair = pilot.get("pair", {})
    first = passes[str(menu[0])][0]
    if (
        pair.get("num_time_samples") != menu[0]
        or pair.get("seed") != first["seed"]
        or pair.get("inputs_sha256") != first.get("inputs_sha256")
    ):
        raise ValueError("the pilot's precision pass is not paired with its first pass")
    _check_values(pair.get("values"), count, "the precision pass")
    sufficient = [
        k
        for k in menu
        if predicted[str(k)]["relative_standard_error"]
        <= float(rule["target_relative_standard_error"])
    ]
    k = min(sufficient) if sufficient else max(menu)
    publisher = math.sqrt(variances[menu[0]]["monte_carlo"] / n) / scale
    ours = predicted[str(k)]["relative_standard_error"]
    target = config["target"]
    rounding = float(target["rounding"]) / float(target["perplexity"])
    consistent = max(
        float(rule["consistent_floor"]),
        rounding + float(rule["interval_multiplier"]) * math.hypot(ours, publisher),
    )
    bounds = chunk_bounds(n, int(estimator["chunk_rows"]))
    return normalized(
        {
            "rule": dict(rule),
            "target": target,
            "config_sha256": config_sha256,
            "pilot_sha256": pilot_sha256,
            "code_digest": pilot["code_digest"],
            **_fixed(config),
            "num_time_samples": k,
            "seed": main_seed(rule),
            "chunks": bounds,
            "pair_chunks": pair_chunk_indices(
                len(bounds), int(rule["pair_chunks"]), seed=pair_chunks_seed(rule)
            ),
            "predicted": predicted,
            "publisher_relative_standard_error": publisher,
            "pilot_precision_difference": paired_difference(
                first["values"], pair["values"], t_min=float(estimator["t_min"])
            ),
            "bands": {
                "gate": float(rule["gate"]),
                "consistent": consistent,
                "inconclusive": consistent + float(rule["inconclusive_margin"]),
            },
        }
    )


# --- the statuses -------------------------------------------------------------------


def category(d: float, bands: Mapping[str, Any], rule: Mapping[str, Any] = RULE) -> str:
    """The category of ``d = P / published - 1``; the boundaries are
    inclusive, within the rule's tolerance."""
    tolerance = float(rule["tolerance"])
    if abs(d) <= float(bands["consistent"]) + tolerance:
        return CONSISTENT
    if abs(d) <= float(bands["inconclusive"]) + tolerance:
        return INCONCLUSIVE
    return NOT_REPRODUCED


def _no_verdict_reason(
    found: Mapping[str, Any], gate: float, tolerance: float
) -> str | None:
    if found["rows"] < 2:
        return "fewer than two rows"
    if not found["finite_values"]:
        return "a non-finite per-row value"
    value = found["value"]
    if value is None or not math.isfinite(value):
        return "a non-finite value"
    se = found["relative_standard_error"]
    if se is None or not math.isfinite(se):
        return "standard error unavailable"
    if se == 0:
        return "zero estimated standard error"
    if se > gate + tolerance:
        return "estimated relative standard error above the gate"
    return None


def verdict(
    main: Sequence[Any],
    pair_main: Sequence[Any] | None,
    pair: Sequence[Any] | None,
    registration: Mapping[str, Any],
) -> dict[str, Any]:
    """The status of the comparison from the per-row values of the main run
    (``main``), and of the paired chunks in the main precision
    (``pair_main``) and in the pair precision (``pair``; both ``None`` if the
    pair failed).

    The main estimate must be finite and meet the gate, and the pair must
    exist, or there is no verdict. The category of ``d = P / published - 1``
    is computed for the main estimate and for the estimate adjusted to the
    pair precision, ``exp((D - delta) / (1 - t_min))`` with ``delta`` the
    mean paired difference (main minus pair); if the two categories differ,
    the status is inconclusive.
    """
    rule = registration["rule"]
    bands = registration["bands"]
    t_min = float(registration["t_min"])
    published = float(registration["target"]["perplexity"])
    found = bound_estimate(main, t_min=t_min)
    result: dict[str, Any] = {
        "status": NO_VERDICT,
        "reason": None,
        "published": published,
        "bands": dict(bands),
        **found,
        "d": None,
        "precision": None,
        "value_pair_adjusted": None,
        "d_pair_adjusted": None,
        "category_main": None,
        "category_pair_adjusted": None,
    }
    value = found["value"]
    if value is not None and math.isfinite(value):
        result["d"] = value / published - 1
    reason = _no_verdict_reason(found, float(bands["gate"]), float(rule["tolerance"]))
    if reason is not None:
        result["reason"] = reason
        return result
    if pair_main is None or pair is None:
        result["reason"] = "no precision pair"
        return result
    difference = paired_difference(pair_main, pair, t_min=t_min)
    result["precision"] = difference
    if difference["mean"] is None:
        result["reason"] = "the precision difference cannot be computed"
        return result
    adjusted = _exp((found["diffusion"] - difference["mean"]) / (1.0 - t_min))
    d_adjusted = adjusted / published - 1
    d = result["d"]
    assert d is not None  # the gate requires a finite value
    first = category(d, bands, rule)
    second = category(d_adjusted, bands, rule)
    result.update(
        value_pair_adjusted=adjusted,
        d_pair_adjusted=d_adjusted,
        category_main=first,
        category_pair_adjusted=second,
    )
    if first == second:
        result["status"] = first
    else:
        result["status"] = INCONCLUSIVE
        result["reason"] = "the category depends on the precision"
    return result


def summary(status: str) -> str:
    """The only permitted summary sentence."""
    if status not in STATUSES:
        raise ValueError(f"unknown status {status!r}")
    return (
        "The likelihood bound of the published Duo checkpoint on OpenWebText, "
        f"against Table 1 of arXiv:2506.10892v3: {status}."
    )


# --- the evidence and the judgement -------------------------------------------------


def chunk_mismatches(
    run: str,
    index: int,
    record: Mapping[str, Any],
    registration: Mapping[str, Any],
    registration_sha256: str,
) -> list[str]:
    """Every way a stored chunk record differs from what the registration
    fixes: its run, chunk, seeds, rows, number of time samples, ``t_min``,
    precision, device, batch size, sequence length, checkpoint and code, and
    one finite-or-not number per row for the values and the prior."""
    chunks = registration["chunks"]
    if not 0 <= index < len(chunks):
        return [f"chunk {index} is not a registered chunk"]
    if run == "pair" and index not in registration["pair_chunks"]:
        return [f"chunk {index} is not a registered pair chunk"]
    start, stop = chunks[index]
    seed = registration["seed"]
    expected = {
        "registration_sha256": registration_sha256,
        "run": run,
        "chunk": index,
        "seed": seed,
        "chunk_seed": chunk_seed(seed, index, registration["rule"]),
        "rows": [start, stop],
        "num_time_samples": registration["num_time_samples"],
        "t_min": registration["t_min"],
        "precision": registration["precision"][run],
        "device": registration["device"],
        "batch_size": registration["batch_size"],
        "sequence_length": registration["sequence_length"],
        "checkpoint": registration["checkpoint"],
        "code_digest": registration["code_digest"],
    }
    found = [k for k, v in expected.items() if record.get(k) != v]
    for key in ("seed", "chunk_seed", "chunk", "num_time_samples"):
        if key not in found and not is_int(record.get(key)):
            found.append(key)
    for key in ("values", "prior"):
        values = record.get(key)
        if not isinstance(values, list) or len(values) != stop - start:
            found.append(f"{key}: not one per row")
        elif not all(is_number(v) for v in values):
            found.append(f"{key}: not numbers")
    for key in ("rows_sha256", "inputs_sha256"):
        if not isinstance(record.get(key), str):
            found.append(key)
    return found


def failure_mismatches(
    run: str, failure: Mapping[str, Any], registration_sha256: str
) -> list[str]:
    expected = {"registration_sha256": registration_sha256, "run": run}
    return [k for k, v in expected.items() if failure.get(k) != v]


def _judge_run(
    run: str,
    expected: Sequence[int],
    stored: Mapping[int, Mapping[str, Any]],
    attempts: Sequence[Mapping[str, Any]],
    registration: Mapping[str, Any],
    registration_sha256: str,
) -> dict[str, Any]:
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
                run, index, stored[index], registration, registration_sha256
            )
        ]
    if mismatches:
        return {
            "status": FAILED,
            "reason": MISMATCH,
            "mismatches": mismatches,
            "errors": errors,
        }
    missing = [i for i in expected if i not in stored]
    if missing:
        return {
            "status": FAILED,
            "reason": "no valid result",
            "missing_chunks": len(missing),
            "errors": errors,
        }
    return {"status": "completed", "chunks": len(expected), "errors": errors}


def judge(
    registration: Mapping[str, Any],
    registration_sha256: str,
    chunks: Mapping[str, Mapping[int, Mapping[str, Any]]],
    failures: Mapping[str, Sequence[Mapping[str, Any]]],
) -> dict[str, Any]:
    """The status of the comparison, from the stored chunk and failure
    records of each run, each checked against the registration first.

    The main run needs a valid record for every registered chunk, or the
    comparison is failed. The pair run needs one for every registered pair
    chunk, on the same rows (``rows_sha256``) and the same network inputs
    (``inputs_sha256``, the corrupted tokens and times of every call) as the
    main run's chunk, or it is failed and the comparison gets no verdict.

    Raises:
        ValueError: If there is evidence for no run of the comparison.
    """
    stray = sorted(run for run in {*chunks, *failures} if run not in RUNS)
    if stray:
        raise ValueError(f"evidence for no run of the comparison: {stray}")
    expected = {
        "main": list(range(len(registration["chunks"]))),
        "pair": list(registration["pair_chunks"]),
    }
    runs = {
        run: _judge_run(
            run,
            expected[run],
            chunks.get(run, {}),
            list(failures.get(run, ())),
            registration,
            registration_sha256,
        )
        for run in RUNS
    }
    main, pair = chunks.get("main", {}), chunks.get("pair", {})
    if runs["main"]["status"] == "completed" and runs["pair"]["status"] == "completed":
        unpaired = [
            f"chunk {index}: {key}"
            for index in expected["pair"]
            for key in ("rows_sha256", "inputs_sha256")
            if pair[index][key] != main[index][key]
        ]
        if unpaired:
            runs["pair"] = {
                "status": FAILED,
                "reason": "not paired with the main run",
                "mismatches": unpaired,
                "errors": runs["pair"]["errors"],
            }
    if runs["main"]["status"] != "completed":
        status = FAILED
        found: dict[str, Any] = {"status": FAILED}
    else:
        values = [v for index in expected["main"] for v in main[index]["values"]]
        paired = runs["pair"]["status"] == "completed"
        found = verdict(
            values,
            [v for i in expected["pair"] for v in main[i]["values"]]
            if paired
            else None,
            [v for i in expected["pair"] for v in pair[i]["values"]]
            if paired
            else None,
            registration,
        )
        status = found["status"]
    return {
        "status": status,
        "comparison": found,
        "runs": runs,
        "summary": summary(status),
    }
