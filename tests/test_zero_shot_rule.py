"""The comparison rule of the zero-shot suite: the estimate, its standard
error and degrees of freedom, the statuses and their boundaries, the sizing
of the budget, the seeds, the registration and the summary sentence.
Hand-computed values, CPU only."""

import importlib.util
import json
import math
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "experiments" / "zero_shot" / "rule.py"
ORDER = ["ptb", "wikitext", "lm1b", "lambada", "ag_news", "pubmed", "arxiv"]


@pytest.fixture(scope="module")
def rule() -> ModuleType:
    spec = importlib.util.spec_from_file_location("zero_shot_rule", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_constants_are_the_documented_rule(rule: ModuleType) -> None:
    assert rule.RULE == {
        "t_min": 0.001,
        "time_scale": 0.999,
        "num_replicates": 2,
        "pilot_rows": 64,
        "pilot_num_time_samples": [1, 2, 4, 8],
        "menu": [1, 2, 4, 8, 16, 32, 64, 128],
        "sizing_target": 0.0035,
        "budget_seconds": 3600,
        "gate": 0.005,
        "consistent": 0.02,
        "inconclusive": 0.05,
        "tolerance": 1e-9,
        "seed_constant": 20261400,
        "registered_seed_offset": 100,
        "pilot_seed_offset": 1000,
        "pilot_seed_stride": 10,
        "warmup_seed_offset": 999,
    }


def test_the_targets_are_bd3lms_table_5_and_mdlm_table_3(rule: ModuleType) -> None:
    targets = rule.CONFIG["targets"]
    assert targets["registered"]["perplexity"] == {
        "ptb": 90.96,
        "wikitext": 33.22,
        "lm1b": 64.94,
        "lambada": 48.29,
        "ag_news": 62.78,
        "pubmed": 43.13,
        "arxiv": 37.89,
    }
    assert "arXiv:2503.09573v3, Table 5" in targets["registered"]["source"]
    assert targets["descriptive"]["perplexity"] == {
        "ptb": 95.26,
        "wikitext": 32.83,
        "lm1b": 67.01,
        "lambada": 47.52,
        "ag_news": 61.15,
        "pubmed": 41.89,
        "arxiv": 37.37,
    }
    assert "arXiv:2406.07524v2, Table 3" in targets["descriptive"]["source"]


# The estimate.


def test_the_estimate_and_its_standard_error(rule: ModuleType) -> None:
    # Row means 2 and 2; row variances 2 and 0 (pairs (1, 3) and (2, 2)).
    found = rule.estimate([[1.0, 3.0], [2.0, 2.0]])
    assert found["rows"] == 2 and found["replicates"] == 2
    assert found["V"] == 2.0
    assert found["P"] == pytest.approx(math.exp(2.0 / 0.999))
    # SE_V^2 = (2 + 0) / (2 * 2^2) = 0.25.
    assert found["standard_error"] == pytest.approx(0.5)
    assert found["relative_standard_error"] == pytest.approx(0.5 / 0.999)
    # nu = (R - 1)(sum s^2)^2 / sum s^4 = 1 * 4 / 4.
    assert found["nu"] == pytest.approx(1.0)


def test_nu_counts_the_rows_that_carry_the_spread(rule: ModuleType) -> None:
    found = rule.estimate([[1.0, 3.0], [2.0, 4.0], [5.0, 9.0]])
    variances = [2.0, 2.0, 8.0]
    total = sum(variances)
    assert found["standard_error"] == pytest.approx(math.sqrt(total / (2 * 9)))
    assert found["nu"] == pytest.approx(total**2 / sum(v * v for v in variances))


def test_three_replicates(rule: ModuleType) -> None:
    found = rule.estimate([[1.0, 2.0, 3.0]])
    assert found["V"] == 2.0
    assert found["standard_error"] == pytest.approx(math.sqrt(1.0 / 3))
    assert found["nu"] == pytest.approx(2.0)


def test_rows_with_different_replicates_are_refused(rule: ModuleType) -> None:
    with pytest.raises(ValueError, match="replicates"):
        rule.estimate([[1.0, 2.0], [1.0]])


# The categories and the gate.


@pytest.mark.parametrize(
    ("d", "expected"),
    [
        (0.0, "consistent"),
        (0.02, "consistent"),
        (-0.02, "consistent"),
        (0.0200001, "inconclusive"),
        (0.05, "inconclusive"),
        (-0.05, "inconclusive"),
        (0.0500001, "not reproduced"),
        (-0.3, "not reproduced"),
    ],
)
def test_the_category_boundaries(rule: ModuleType, d: float, expected: str) -> None:
    assert rule.category(d) == expected


def _found(rule: ModuleType, relative: float, value: float = 3.0) -> dict[str, Any]:
    return {
        "rows": 4,
        "replicates": 2,
        "V": value,
        "P": math.exp(value / 0.999),
        "standard_error": relative * 0.999,
        "relative_standard_error": relative,
        "nu": 3.0,
        "finite_values": True,
    }


def test_the_gate_is_met_at_exactly_half_a_percent(rule: ModuleType) -> None:
    assert rule.no_verdict_reason(_found(rule, 0.005), 100) is None
    assert rule.no_verdict_reason(_found(rule, 0.0050001), 100) == (
        "estimated relative standard error above the gate"
    )


def _values(target_d: float, spread: float, rows: int = 4) -> tuple[list, float]:
    """Rows whose P is ``exp(3 / 0.999)`` and a target giving ``d``."""
    values = [[3.0 - spread, 3.0 + spread] for _ in range(rows)]
    target = math.exp(3.0 / 0.999) / (1 + target_d)
    return values, target


@pytest.mark.parametrize(
    ("d", "status"),
    [(0.01, "consistent"), (0.03, "inconclusive"), (0.08, "not reproduced")],
)
def test_a_dataset_with_a_met_gate_gets_its_category(
    rule: ModuleType, d: float, status: str
) -> None:
    values, target = _values(d, 0.001)
    judged = rule.judge_dataset(values, scored_tokens=40, target=target)
    assert judged["status"] == status
    assert judged["reason"] is None
    assert judged["d"] == pytest.approx(d)


def test_a_zero_standard_error_is_no_verdict(rule: ModuleType) -> None:
    judged = rule.judge_dataset([[3.0, 3.0]] * 4, scored_tokens=40, target=20.0)
    assert judged["status"] == "no verdict"
    assert judged["reason"] == "zero estimated standard error"
    assert judged["nu"] is None
    assert judged["d"] is not None


@pytest.mark.parametrize(
    ("values", "scored", "reason"),
    [
        ([], 0, "no scored token"),
        ([[3.0, 3.1]], 0, "no scored token"),
        ([[3.0, math.inf]], 10, "a non-finite row estimate"),
        ([[math.nan, 3.0]], 10, "a non-finite row estimate"),
        ([[3.0], [3.1]], 10, "standard error unavailable (fewer than two replicates)"),
        ([[3.0, 3.4]], 10, "estimated relative standard error above the gate"),
    ],
)
def test_each_no_verdict_reason(
    rule: ModuleType, values: list, scored: int, reason: str
) -> None:
    judged = rule.judge_dataset(values, scored_tokens=scored, target=20.0)
    assert judged["status"] == "no verdict"
    assert judged["reason"] == reason


def test_a_non_finite_p_is_no_verdict(rule: ModuleType) -> None:
    # Finite rows whose mean overflows exp.
    judged = rule.judge_dataset([[1e6, 1e6 + 1]], scored_tokens=10, target=20.0)
    assert judged["status"] == "no verdict"
    assert judged["reason"] == "a non-finite P"
    assert judged["d"] is None


def test_the_mdlm_table_3_distance_has_no_category(rule: ModuleType) -> None:
    values, target = _values(0.0, 0.001)
    judged = rule.judge_dataset(
        values, scored_tokens=40, target=target, descriptive_target=target * 2
    )
    assert judged["descriptive_d"] == pytest.approx(-0.5)
    assert judged["status"] == "consistent"


# Boundaries computed end to end from row values, and extreme inputs.


def _rows_for(p: float, relative_se: float = 0.001) -> list:
    """One row whose P is ``p`` and whose relative standard error is
    ``relative_se``: replicates ``v -/+ delta`` give SE_V = delta."""
    v = 0.999 * math.log(p)
    delta = relative_se * 0.999
    return [[v - delta, v + delta]]


@pytest.mark.parametrize(
    ("ratio", "status"), [(1.02, "consistent"), (1.05, "inconclusive")]
)
def test_the_inclusive_boundaries_from_row_values(
    rule: ModuleType, ratio: float, status: str
) -> None:
    target = 37.89
    judged = rule.judge_dataset(
        _rows_for(target * ratio), scored_tokens=10, target=target
    )
    assert judged["status"] == status
    judged = rule.judge_dataset(
        _rows_for(target * (2 - ratio)), scored_tokens=10, target=target
    )
    assert judged["status"] == status


def test_a_relative_standard_error_of_exactly_half_a_percent_meets_the_gate(
    rule: ModuleType,
) -> None:
    judged = rule.judge_dataset(_rows_for(40.0, 0.005), scored_tokens=10, target=40.0)
    assert judged["relative_standard_error"] == pytest.approx(0.005)
    assert judged["reason"] is None and judged["status"] == "consistent"
    judged = rule.judge_dataset(_rows_for(40.0, 0.00501), scored_tokens=10, target=40.0)
    assert judged["reason"] == "estimated relative standard error above the gate"


def test_extreme_finite_values_give_no_verdict_not_an_exception(
    rule: ModuleType,
) -> None:
    judged = rule.judge_dataset([[1e308, -1e308]], scored_tokens=10, target=20.0)
    assert judged["status"] == "no verdict"
    assert judged["reason"] == "a non-finite standard error"
    judged = rule.judge_dataset([[1e308, 1e308]] * 3, scored_tokens=10, target=20.0)
    assert judged["status"] == "no verdict"
    assert judged["reason"] == "a non-finite V"
    assert math.isinf(rule.pilot_variance([[1e308, -1e308]]))


# The sizing of the budget.


# The variance of a row's estimate measured at K = 1, 2, 4 and 8; it falls
# faster than 1 / K, as stratified times make it.
SIGMA2 = {1: 0.08, 2: 0.03, 4: 0.012, 8: 0.004}


def test_the_predicted_variance_is_the_measured_one_up_to_k_eight(
    rule: ModuleType,
) -> None:
    for k, value in SIGMA2.items():
        assert rule.predicted_variance(SIGMA2, k) == value


@pytest.mark.parametrize("k", [16, 32, 64, 128])
def test_the_predicted_variance_beyond_k_eight_falls_as_one_over_k(
    rule: ModuleType, k: int
) -> None:
    assert rule.predicted_variance(SIGMA2, k) == pytest.approx(0.004 * 8 / k)


def test_the_predicted_relative_standard_error(rule: ModuleType) -> None:
    # v(K) is the variance of a row's K-sample estimate: SE_V^2 = v(K) / (R N).
    assert rule.predicted_relative_standard_error(SIGMA2, 4, 100) == pytest.approx(
        math.sqrt(0.012 / (2 * 100)) / 0.999
    )
    assert rule.predicted_relative_standard_error(SIGMA2, 32, 100) == pytest.approx(
        math.sqrt(0.001 / (2 * 100)) / 0.999
    )


@pytest.mark.parametrize(
    ("rows", "k_needed"),
    [
        # The threshold on v(K) is (0.0035 * 0.999)^2 * 2 N.
        (1000, 4),
        # Measured: v(4) = 0.012 misses 0.00978 and v(8) = 0.004 meets it
        # (the K = 1 variance divided by K would need K = 16).
        (400, 8),
        # Extrapolated: v(8) = 0.004 misses 0.00245 and v(16) = 0.002 meets it.
        (100, 16),
        (1, 128),
    ],
)
def test_the_needed_k_is_the_smallest_reaching_the_target(
    rule: ModuleType, rows: int, k_needed: int
) -> None:
    assert rule.needed_time_samples(SIGMA2, rows) == k_needed


def test_the_needed_k_is_the_smallest_even_if_a_larger_one_measures_worse(
    rule: ModuleType,
) -> None:
    sigma2 = {1: 0.08, 2: 0.001, 4: 0.05, 8: 0.05}
    assert rule.needed_time_samples(sigma2, 400) == 2


def test_the_needed_k_is_128_when_no_k_reaches_the_target(rule: ModuleType) -> None:
    sigma2 = dict.fromkeys((1, 2, 4, 8), 100.0)
    assert rule.needed_time_samples(sigma2, 10) == 128
    assert rule.predicted_relative_standard_error(sigma2, 128, 10) > 0.0035


def _budget(rule: ModuleType, **datasets: tuple[int, int, float]) -> dict[str, Any]:
    """``shared_budget`` of datasets given as (rows, K_needed, seconds per
    row-evaluation)."""
    return rule.shared_budget(
        {
            name: {"rows": rows, "k_needed": k, "seconds_per_evaluation": seconds}
            for name, (rows, k, seconds) in datasets.items()
        }
    )


def _caps(found: dict[str, Any]) -> dict[str, int]:
    assert all(entry["k_cap_reason"] is None for entry in found.values())
    return {name: entry["k_cap"] for name, entry in found.items()}


def test_nothing_is_lowered_within_the_budget(rule: ModuleType) -> None:
    # 2 * 16 * 100 * 0.5 + 2 * 8 * 50 * 1.0 = 1600 + 800 <= 3600.
    found = _budget(rule, wikitext=(100, 16, 0.5), lm1b=(50, 8, 1.0))
    assert _caps(found) == {"wikitext": 128, "lm1b": 128}


def test_exactly_the_budget_is_within_it(rule: ModuleType) -> None:
    # 2 * 1 * 100 * 18.0 = 3600.
    found = _budget(rule, wikitext=(100, 1, 18.0))
    assert _caps(found) == {"wikitext": 128}


def test_the_largest_predicted_time_is_halved(rule: ModuleType) -> None:
    # 3200 + 800 > 3600; wikitext at K = 16 gives 1600 + 800.
    found = _budget(rule, wikitext=(100, 32, 0.5), lm1b=(50, 8, 1.0))
    assert _caps(found) == {"wikitext": 16, "lm1b": 128}


def test_the_halving_moves_between_datasets(rule: ModuleType) -> None:
    # 6400 + 3200; wikitext to 32: 3200 + 3200; the tie goes to wikitext,
    # to 16: 1600 + 3200; lm1b to 16: 1600 + 1600 <= 3600.
    found = _budget(rule, wikitext=(100, 64, 0.5), lm1b=(100, 32, 0.5))
    assert _caps(found) == {"wikitext": 16, "lm1b": 16}


def test_a_tie_halves_the_earlier_dataset_in_the_fixed_order(rule: ModuleType) -> None:
    # 1600 (lambada) + 800 (lm1b) + 1600 (wikitext) = 4000; lambada and
    # wikitext tie, and wikitext comes first in the fixed order, whatever the
    # order of the mapping.
    found = _budget(
        rule, lambada=(100, 8, 1.0), lm1b=(100, 4, 1.0), wikitext=(100, 8, 1.0)
    )
    assert _caps(found) == {"lambada": 128, "lm1b": 128, "wikitext": 4}


def test_the_halving_stops_when_every_k_is_one(rule: ModuleType) -> None:
    # 8000 + 2000; wikitext to 2: 6000, to 1: 4000, still above the budget.
    found = _budget(rule, wikitext=(1000, 4, 1.0), lm1b=(1000, 1, 1.0))
    assert _caps(found) == {"wikitext": 1, "lm1b": 128}


@pytest.mark.parametrize("seconds", [0.0, -1.0, math.nan, math.inf])
def test_an_unusable_timing_gives_k_cap_one_and_is_not_costed(
    rule: ModuleType, seconds: float
) -> None:
    found = _budget(rule, wikitext=(100, 16, seconds), lm1b=(100, 16, 1.0))
    assert found["wikitext"] == {"k_cap": 1, "k_cap_reason": "unusable pilot timing"}
    # lm1b alone: 2 * 16 * 100 * 1.0 = 3200 <= 3600.
    assert found["lm1b"] == {"k_cap": 128, "k_cap_reason": None}


def test_the_registered_k_is_the_needed_k_within_the_cap(rule: ModuleType) -> None:
    sized = rule.sizing(SIGMA2, 400, 128)
    assert sized["k_needed"] == 8
    assert sized["num_time_samples"] == 8
    assert sized["expected_no_verdict"] is False
    assert sized["reason"] is None
    assert sized["predicted_relative_standard_error"] == pytest.approx(
        math.sqrt(0.004 / (2 * 400)) / 0.999
    )


def test_a_cap_below_the_needed_k(rule: ModuleType) -> None:
    sized = rule.sizing(SIGMA2, 400, 4)
    assert (sized["k_needed"], sized["num_time_samples"]) == (8, 4)
    assert sized["expected_no_verdict"] is True
    assert sized["reason"] == "the sizing target is not reached within the cap"
    assert sized["predicted_relative_standard_error"] == pytest.approx(
        math.sqrt(0.012 / (2 * 400)) / 0.999
    )


def test_the_target_out_of_reach_at_k_128(rule: ModuleType) -> None:
    sized = rule.sizing(dict.fromkeys((1, 2, 4, 8), 100.0), 10, 128)
    assert (sized["k_needed"], sized["num_time_samples"]) == (128, 128)
    assert sized["expected_no_verdict"] is True
    assert sized["reason"] == "the sizing target is not reached at K = 128"


@pytest.mark.parametrize("value", [0.0, -1.0, math.nan, math.inf])
@pytest.mark.parametrize("k", [1, 2, 4, 8])
def test_any_unusable_pilot_variance_gives_k_one(
    rule: ModuleType, value: float, k: int
) -> None:
    sized = rule.sizing({**SIGMA2, k: value}, 400, 128)
    assert sized == {
        "k_needed": None,
        "num_time_samples": 1,
        "reason": "unusable pilot variance",
        "predicted_relative_standard_error": None,
        "expected_no_verdict": None,
    }


def test_a_missing_pilot_variance_is_unusable(rule: ModuleType) -> None:
    sigma2 = {k: v for k, v in SIGMA2.items() if k != 8}
    assert rule.sizing(sigma2, 400, 128)["reason"] == "unusable pilot variance"


def test_the_pilot_variance(rule: ModuleType) -> None:
    assert rule.pilot_variance([[1.0, 3.0], [2.0, 2.0]]) == pytest.approx(1.0)
    assert math.isnan(rule.pilot_variance([]))
    assert math.isnan(rule.pilot_variance([[1.0]]))
    assert math.isnan(rule.pilot_variance([[1.0, "nan"]]))


def _evaluations(spread: float = 0.2) -> list[dict[str, Any]]:
    """Two rows evaluated at each pilot K; the replicates of a row differ by
    ``spread / K``, so the variance at K is ``spread^2 / (2 K^2)``."""
    return [
        {
            "num_time_samples": k,
            "seed": 0,
            "values": [[1.0, 1.0 + spread / k], [2.0, 2.0 + spread / k]],
        }
        for k in (1, 2, 4, 8)
    ]


def test_the_pilot_variances_per_k(rule: ModuleType) -> None:
    found = rule.pilot_variances(_evaluations())
    assert list(found) == [1, 2, 4, 8]
    for k, value in found.items():
        assert value == pytest.approx(0.02 / k**2)


@pytest.mark.parametrize(
    "ks", [(1, 2, 4), (1, 2, 4, 8, 16), (1, 2, 4, 4), (1, 2, 8, 4, 16)]
)
def test_the_pilot_variances_need_exactly_the_pilot_ks(
    rule: ModuleType, ks: tuple[int, ...]
) -> None:
    evaluations = [{"num_time_samples": k, "values": [[1.0, 2.0]]} for k in ks]
    with pytest.raises(ValueError, match="pilot"):
        rule.pilot_variances(evaluations)


# Seeds.

# The constant of the first pilot, run under the earlier sizing procedure.
FIRST_CONSTANT = 20261213


def test_the_seeds_follow_the_constant(rule: ModuleType) -> None:
    constant = 20261400
    assert [rule.registered_seed(n) for n in ORDER] == [
        constant + 100 + j for j in range(7)
    ]
    assert [[rule.pilot_seed(n, k) for k in (1, 2, 4, 8)] for n in ORDER] == [
        [constant + 1000 + 10 * j + g for g in range(4)] for j in range(7)
    ]
    assert rule.warmup_seed() == constant + 999


SUPERSEDED = SCRIPT.parent / "registered" / "superseded"


def _superseded_seeds(name: str) -> set[int]:
    record = json.loads((SUPERSEDED / name).read_text())
    return {e["seed"] for e in record["datasets"].values() if "seed" in e}


def test_every_seed_is_distinct_and_none_is_a_seed_of_the_first_pilot(
    rule: ModuleType,
) -> None:
    pilot = [rule.pilot_seed(n, k) for n in ORDER for k in (1, 2, 4, 8)]
    registered = [rule.registered_seed(n) for n in ORDER]
    seeds = [*pilot, *registered, rule.warmup_seed()]
    assert len(set(seeds)) == len(seeds) == 36
    # The seeds the first pilot evaluated with and those its registration
    # assigned, as committed.
    first_pilot = _superseded_seeds("pilot.json")
    first_registered = _superseded_seeds("registration.json")
    assert len(first_pilot) == len(first_registered) == 6
    assert not set(seeds) & (first_pilot | first_registered)
    # Also every seed the earlier rule defined, PTB's included.
    defined = {FIRST_CONSTANT + j for j in range(7)}
    defined |= {FIRST_CONSTANT + 100 + j for j in range(7)}
    assert first_pilot | first_registered <= defined
    assert not set(seeds) & defined


def test_a_pilot_seed_needs_a_pilot_k(rule: ModuleType) -> None:
    with pytest.raises(ValueError, match="pilot"):
        rule.pilot_seed("lm1b", 16)


# The registration.


def _pilot_seed(name: str, k: int) -> int:
    """``C + 1000 + 10 j + g``, written out apart from the rule module."""
    return 20261400 + 1000 + 10 * ORDER.index(name) + [1, 2, 4, 8].index(k)


def pilot(rows: int = 8) -> dict[str, Any]:
    completed = {
        "status": "completed",
        "pilot_rows": 2,
        "num_replicates": 2,
        "evaluations": _evaluations(),
        "rows": rows,
        "rows_sha256": "0" * 64,
        "target_mask_sha256": "m" * 64,
        "counts": {
            "documents": 3,
            "stream_tokens": 6 * rows + 2,
            "dropped_tokens": 2,
            "rows": rows,
        },
        "scored_tokens": 5 * rows,
        "scored_tokens_per_row_sha256": "t" * 64,
        "k_cap": 128,
        "k_cap_reason": None,
    }
    datasets: dict[str, Any] = {name: dict(completed) for name in ORDER}
    datasets["ptb"] = {"status": "not evaluated", "reason": "PTB not enabled"}
    datasets["arxiv"] = {"status": "failed", "error": "OSError"}
    unusable = _evaluations()
    unusable[2] = {**unusable[2], "values": [[1.0, 1.0], [2.0, 2.0]]}
    datasets["pubmed"] = {**completed, "evaluations": unusable}
    datasets["lambada"] = {**completed, "k_cap": 2}
    datasets["ag_news"] = {
        **completed,
        "k_cap": 1,
        "k_cap_reason": "unusable pilot timing",
    }
    for name, entry in datasets.items():
        if entry["status"] == "completed":
            entry["evaluations"] = [
                {**e, "seed": _pilot_seed(name, e["num_time_samples"])}
                for e in entry["evaluations"]
            ]
    return {
        "datasets": datasets,
        "enable_ptb": False,
        "batch_size": 32,
        "precision": "bf16",
        "generator_device": "cuda",
        "checkpoint": {"name": "mdlm-owt"},
        "code_digest": "d" * 64,
    }


def registration(rule: ModuleType, rows: int = 8) -> dict[str, Any]:
    return rule.build_registration(
        pilot(rows), rule.CONFIG, config_sha256="c" * 64, pilot_sha256="p" * 64
    )


def test_the_registration_from_a_pilot(rule: ModuleType) -> None:
    built = registration(rule)
    datasets = built["datasets"]
    assert datasets["ptb"]["status"] == "not evaluated"
    assert datasets["arxiv"] == {
        "status": "failed",
        "reason": "failed in the pilot",
        "error": "OSError",
    }
    lm1b = datasets["lm1b"]
    assert lm1b["status"] == "registered"
    assert lm1b["seed"] == rule.registered_seed("lm1b")
    assert list(lm1b["sigma2"]) == ["1", "2", "4", "8"]
    for k, value in lm1b["sigma2"].items():
        assert value == pytest.approx(0.02 / int(k) ** 2)
    # With N = 8 the threshold on v(K) is (0.0035 * 0.999)^2 * 16 = 1.96e-4:
    # v(8) = 3.1e-4 misses it and v(16) = 1.6e-4 meets it.
    assert lm1b["k_needed"] == 16
    assert (lm1b["k_cap"], lm1b["num_time_samples"]) == (128, 16)
    assert lm1b["expected_no_verdict"] is False
    lambada = datasets["lambada"]
    assert (lambada["k_needed"], lambada["num_time_samples"]) == (16, 2)
    assert lambada["expected_no_verdict"] is True
    assert datasets["pubmed"]["num_time_samples"] == 1
    assert datasets["pubmed"]["reason"] == "unusable pilot variance"
    ag_news = datasets["ag_news"]
    assert ag_news["num_time_samples"] == 1
    assert ag_news["k_cap_reason"] == "unusable pilot timing"
    assert built["precision"] == "bf16" and built["batch_size"] == 32
    assert built["targets"] == rule.CONFIG["targets"]
    assert built["rule"] == rule.CONFIG["rule"]
    assert built["code_digest"] == "d" * 64
    assert built["rows"] == rule.CONFIG["rows"]
    assert datasets["lm1b"]["target_mask_sha256"] == "m" * 64
    assert datasets["lm1b"]["counts"]["dropped_tokens"] == 2


def test_the_registered_k_is_the_minimum_of_the_needed_k_and_the_cap(
    rule: ModuleType,
) -> None:
    for entry in registration(rule)["datasets"].values():
        if entry["status"] == "registered" and entry["k_needed"] is not None:
            assert entry["num_time_samples"] == min(entry["k_needed"], entry["k_cap"])


@pytest.mark.parametrize("k_cap", [0, 3, 256])
def test_a_cap_outside_the_candidates_is_refused(rule: ModuleType, k_cap: int) -> None:
    record = pilot()
    record["datasets"]["lm1b"]["k_cap"] = k_cap
    with pytest.raises(ValueError, match="k_cap"):
        rule.build_registration(
            record, rule.CONFIG, config_sha256="c" * 64, pilot_sha256="p" * 64
        )


def test_a_pilot_without_every_pilot_k_is_refused(rule: ModuleType) -> None:
    record = pilot()
    record["datasets"]["lm1b"]["evaluations"] = _evaluations()[:3]
    with pytest.raises(ValueError, match="pilot"):
        rule.build_registration(
            record, rule.CONFIG, config_sha256="c" * 64, pilot_sha256="p" * 64
        )


@pytest.mark.parametrize("k", [1, 2, 4, 8])
@pytest.mark.parametrize(
    "seed",
    [1, "missing", "another dataset's", "float", "string", True, False],
)
def test_a_wrong_pilot_seed_is_refused(rule: ModuleType, k: int, seed: Any) -> None:
    record = pilot()
    evaluation = record["datasets"]["lm1b"]["evaluations"][[1, 2, 4, 8].index(k)]
    expected = _pilot_seed("lm1b", k)
    if seed == "missing":
        del evaluation["seed"]
    elif seed == "another dataset's":
        evaluation["seed"] = _pilot_seed("wikitext", k)
    elif seed == "float":
        # Equal in value to the pilot seed, but not an integer.
        evaluation["seed"] = float(expected)
    elif seed == "string":
        evaluation["seed"] = str(expected)
    else:
        evaluation["seed"] = seed
    with pytest.raises(ValueError, match=f"lm1b.*K = {k}.*seed"):
        rule.build_registration(
            record, rule.CONFIG, config_sha256="c" * 64, pilot_sha256="p" * 64
        )


def test_the_registration_holds_no_timing(rule: ModuleType) -> None:
    built = registration(rule)
    keys = {key for entry in built["datasets"].values() for key in entry}
    keys |= set(built)
    assert not {k for k in keys if "second" in k or "throughput" in k}
    assert "second" not in json.dumps(built["datasets"])


# The judgement.

REGISTRATION_SHA = "r" * 64


def result(
    rule: ModuleType, built: dict[str, Any], name: str, values: list
) -> dict[str, Any]:
    entry = built["datasets"][name]
    per_row = [5] * len(values)
    return {
        "dataset": name,
        "registration_sha256": REGISTRATION_SHA,
        "seed": entry["seed"],
        "num_time_samples": entry["num_time_samples"],
        "num_replicates": entry["num_replicates"],
        "batch_size": built["batch_size"],
        "precision": built["precision"],
        "rows_sha256": entry["rows_sha256"],
        "target_mask_sha256": entry["target_mask_sha256"],
        "generator_device": built["generator_device"],
        "checkpoint": built["checkpoint"],
        "code_digest": built["code_digest"],
        "t_min": built["rule"]["t_min"],
        "scored_tokens": sum(per_row),
        "scored_tokens_per_row": per_row,
        "counts": entry["counts"],
        "values": values,
    }


def _registration_with_tokens(rule: ModuleType, rows: int) -> dict[str, Any]:
    built = registration(rule, rows)
    for entry in built["datasets"].values():
        if entry["status"] == "registered":
            entry["scored_tokens_per_row_sha256"] = rule.sha256_ints([5] * rows)
    return built


def near(name: str, d: float, rows: int = 8) -> list:
    target = 1.0
    from_config = {
        "wikitext": 33.22,
        "lm1b": 64.94,
        "lambada": 48.29,
        "ag_news": 62.78,
        "pubmed": 43.13,
    }
    target = from_config[name]
    v = 0.999 * math.log(target * (1 + d))
    return [[v - 1e-4, v + 1e-4]] * rows


def test_the_judgement_covers_every_status(rule: ModuleType) -> None:
    built = _registration_with_tokens(rule, 8)
    results = {
        "wikitext": result(rule, built, "wikitext", near("wikitext", 0.01)),
        "lm1b": result(rule, built, "lm1b", near("lm1b", 0.03)),
        "lambada": result(rule, built, "lambada", near("lambada", -0.2)),
        "ag_news": result(rule, built, "ag_news", [[3.0, 3.0]] * 8),
    }
    failures = {
        "pubmed": [
            {
                "dataset": "pubmed",
                "registration_sha256": REGISTRATION_SHA,
                "error": "RuntimeError",
            }
        ]
    }
    judged = rule.judge(built, REGISTRATION_SHA, results, failures)
    statuses = {n: v["status"] for n, v in judged["datasets"].items()}
    assert statuses == {
        "ptb": "not evaluated",
        "wikitext": "consistent",
        "lm1b": "inconclusive",
        "lambada": "not reproduced",
        "ag_news": "no verdict",
        "pubmed": "failed",
        "arxiv": "failed",
    }
    assert judged["datasets"]["pubmed"]["reason"] == "no valid result"
    wikitext = judged["datasets"]["wikitext"]
    assert wikitext["scored_tokens"] == 40
    assert wikitext["counts"] == built["datasets"]["wikitext"]["counts"]
    assert judged["datasets"]["pubmed"]["errors"] == ["RuntimeError"]
    assert judged["summary"] == (
        "Of 4 evaluated datasets, 1 are consistent, 1 inconclusive, 1 not "
        "reproduced and 1 without a verdict; 2 failed and 1 were not evaluated."
    )


def test_a_registered_dataset_without_records_is_failed(rule: ModuleType) -> None:
    judged = rule.judge(_registration_with_tokens(rule, 8), REGISTRATION_SHA, {}, {})
    assert judged["datasets"]["lm1b"] == {
        "status": "failed",
        "reason": "no valid result",
        "errors": [],
    }


def _mismatched(rule: ModuleType, change: Any) -> dict[str, Any]:
    built = _registration_with_tokens(rule, 100)
    for entry in built["datasets"].values():
        if entry["status"] == "registered":
            entry["num_time_samples"] = 8
    good = result(rule, built, "wikitext", near("wikitext", 0.0, 100))
    change(good)
    return rule.judge(built, REGISTRATION_SHA, {"wikitext": good}, {})["datasets"][
        "wikitext"
    ]


def test_the_reviewers_case_is_failed(rule: ModuleType) -> None:
    def one_row(r: dict[str, Any]) -> None:
        r.update(
            values=r["values"][:1],
            scored_tokens_per_row=[5],
            scored_tokens=5,
            registration_sha256="x" * 64,
            seed=1,
            num_time_samples=1,
            rows_sha256="f" * 64,
        )

    judged = _mismatched(rule, one_row)
    assert judged["status"] == "failed"
    assert judged["reason"] == "evidence does not match the registration"
    assert "d" not in judged


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r.update(values=r["values"][:-1]),
        lambda r: r.update(values=[*r["values"], r["values"][0]]),
        lambda r: r.update(values=[[*row, row[0]] for row in r["values"]]),
        lambda r: r.update(num_replicates=3),
        lambda r: r.update(batch_size=16),
        lambda r: r.update(precision="fp32"),
        lambda r: r.update(dataset="lm1b"),
        lambda r: r.update(scored_tokens_per_row=[4, *r["scored_tokens_per_row"][1:]]),
        lambda r: r.update(scored_tokens=1),
        lambda r: r.pop("seed"),
        lambda r: r.update(target_mask_sha256="a" * 64),
        lambda r: r.update(generator_device="cpu"),
        lambda r: r.update(checkpoint={"name": "another"}),
        lambda r: r.update(code_digest="e" * 64),
        lambda r: r.update(t_min=0.0),
        lambda r: r.update(counts={**r["counts"], "dropped_tokens": 0}),
        lambda r: r.update(counts={**r["counts"], "documents": 4}),
    ],
)
def test_evidence_that_differs_from_the_registration_is_failed(
    rule: ModuleType, change: Any
) -> None:
    judged = _mismatched(rule, change)
    assert judged["status"] == "failed"
    assert judged["reason"] == "evidence does not match the registration"


def test_a_failure_record_of_another_registration_is_failed(rule: ModuleType) -> None:
    built = _registration_with_tokens(rule, 8)
    results = {"lm1b": result(rule, built, "lm1b", near("lm1b", 0.0))}
    failures = {
        "lm1b": [{"dataset": "lm1b", "registration_sha256": "y" * 64, "error": "E"}]
    }
    judged = rule.judge(built, REGISTRATION_SHA, results, failures)
    assert judged["datasets"]["lm1b"]["reason"] == (
        "evidence does not match the registration"
    )


def test_evidence_for_an_unregistered_dataset_is_refused(rule: ModuleType) -> None:
    built = _registration_with_tokens(rule, 8)
    with pytest.raises(ValueError, match="not registered"):
        rule.judge(built, REGISTRATION_SHA, {"ptb": {}}, {})
    with pytest.raises(ValueError, match="not registered"):
        rule.judge(built, REGISTRATION_SHA, {}, {"arxiv": [{}]})


def test_the_summary_refuses_unknown_statuses(rule: ModuleType) -> None:
    with pytest.raises(ValueError, match="unknown statuses"):
        rule.summary({"x": "passed"})
