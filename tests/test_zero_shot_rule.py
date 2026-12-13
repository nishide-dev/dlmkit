"""The comparison rule of the zero-shot suite: the estimate, its standard
error and degrees of freedom, the statuses and their boundaries, the sizing
of the budget, the seeds, the registration and the summary sentence.
Hand-computed values, CPU only."""

import importlib.util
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
        "pilot_num_time_samples": 1,
        "menu": [1, 2, 4, 8, 16, 32, 64, 128],
        "sizing_target": 0.0035,
        "cap_seconds_per_hour": 3600,
        "cap_datasets": 7,
        "gate": 0.005,
        "consistent": 0.02,
        "inconclusive": 0.05,
        "seed_constant": 20261213,
        "registered_seed_offset": 100,
    }
    assert rule.cap_seconds() == pytest.approx(3600 / 7)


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


# The sizing of the budget.


def test_the_smallest_k_reaching_the_target(rule: ModuleType) -> None:
    # sqrt(0.02 / (2 K 100)) / 0.999 <= 0.0035 first holds at K = 16.
    sized = rule.sizing(0.02, 100, 0.01)
    assert sized["num_time_samples"] == 16
    assert sized["expected_no_verdict"] is False
    assert sized["predicted_relative_standard_error"] == pytest.approx(
        math.sqrt(0.02 / (2 * 16 * 100)) / 0.999
    )
    assert sized["predicted_seconds"] == pytest.approx(2 * 16 * 100 * 0.01)


def test_k_one_when_it_reaches_the_target(rule: ModuleType) -> None:
    assert rule.sizing(1e-6, 100, 0.01)["num_time_samples"] == 1


def test_the_cap_limits_k(rule: ModuleType) -> None:
    # 2 K 100 s per K: K = 2 is the largest within 3600 / 7 s.
    sized = rule.sizing(0.02, 100, 1.0)
    assert sized["num_time_samples"] == 2
    assert sized["expected_no_verdict"] is True
    assert sized["reason"] == "the sizing target is not reached within the cap"


def test_k_one_is_always_allowed(rule: ModuleType) -> None:
    sized = rule.sizing(0.02, 100, 10.0)
    assert sized["num_time_samples"] == 1
    assert sized["predicted_seconds"] > rule.cap_seconds()
    assert sized["expected_no_verdict"] is True
    assert rule.sizing(1e-9, 100, 10.0)["expected_no_verdict"] is False


def test_the_largest_menu_k_when_the_target_is_out_of_reach(rule: ModuleType) -> None:
    sized = rule.sizing(100.0, 10, 1e-6)
    assert sized["num_time_samples"] == 128
    assert sized["expected_no_verdict"] is True


@pytest.mark.parametrize(
    ("sigma2", "seconds", "reason"),
    [
        (0.0, 0.01, "unusable pilot variance"),
        (math.nan, 0.01, "unusable pilot variance"),
        (math.inf, 0.01, "unusable pilot variance"),
        (0.02, 0.0, "unusable pilot timing"),
        (0.02, math.nan, "unusable pilot timing"),
        (0.0, math.nan, "unusable pilot variance; unusable pilot timing"),
    ],
)
def test_an_unusable_pilot_gives_k_one(
    rule: ModuleType, sigma2: float, seconds: float, reason: str
) -> None:
    sized = rule.sizing(sigma2, 100, seconds)
    assert sized["num_time_samples"] == 1
    assert sized["reason"] == reason


def test_the_pilot_variance(rule: ModuleType) -> None:
    assert rule.pilot_variance([[1.0, 3.0], [2.0, 2.0]]) == pytest.approx(1.0)
    assert math.isnan(rule.pilot_variance([]))
    assert math.isnan(rule.pilot_variance([[1.0]]))


# Seeds.


def test_the_seeds_follow_the_constant(rule: ModuleType) -> None:
    assert [rule.pilot_seed(n) for n in ORDER] == [20261213 + j for j in range(7)]
    assert [rule.registered_seed(n) for n in ORDER] == [20261313 + j for j in range(7)]


# The registration and the judgement.


def _pilot() -> dict[str, Any]:
    completed = {
        "status": "completed",
        "values": [[1.0, 1.2], [2.0, 2.2]],
        "rows": 50,
        "rows_sha256": "0" * 64,
        "seconds": 1.0,
        "row_evaluations": 4,
    }
    datasets: dict[str, Any] = {name: dict(completed) for name in ORDER}
    datasets["ptb"] = {"status": "not evaluated", "reason": "PTB not enabled"}
    datasets["arxiv"] = {"status": "failed", "error": "OSError"}
    datasets["pubmed"] = {**completed, "values": [[1.0, 1.0], [2.0, 2.0]]}
    return {
        "datasets": datasets,
        "enable_ptb": False,
        "batch_size": 32,
        "precision": "bf16",
        "generator_device": "cuda",
        "checkpoint": {"name": "mdlm-owt"},
    }


def test_the_registration_from_a_pilot(rule: ModuleType) -> None:
    registration = rule.build_registration(
        _pilot(), config_sha256="c" * 64, pilot_sha256="p" * 64
    )
    datasets = registration["datasets"]
    assert datasets["ptb"]["status"] == "not evaluated"
    assert datasets["arxiv"] == {
        "status": "failed",
        "reason": "failed in the pilot",
        "error": "OSError",
    }
    # Pooled timing: 5 completed pilots of 1 s and 4 row-evaluations.
    assert registration["seconds_per_row_evaluation"] == pytest.approx(0.25)
    lm1b = datasets["lm1b"]
    assert lm1b["status"] == "registered"
    assert lm1b["seed"] == rule.registered_seed("lm1b")
    assert lm1b["sigma2"] == pytest.approx(0.02)
    expected = rule.sizing(0.02, 50, 0.25)
    assert lm1b["num_time_samples"] == expected["num_time_samples"]
    # A pilot without spread: K = 1 with the reason.
    assert datasets["pubmed"]["num_time_samples"] == 1
    assert datasets["pubmed"]["reason"] == "unusable pilot variance"
    assert registration["precision"] == "bf16"
    assert registration["batch_size"] == 32
    assert registration["enable_ptb"] is False


def _registration(rule: ModuleType) -> dict[str, Any]:
    return rule.build_registration(
        _pilot(), config_sha256="c" * 64, pilot_sha256="p" * 64
    )


def _result(values: list) -> dict[str, Any]:
    return {
        "values": values,
        "scored_tokens": 10 * len(values),
        "counts": {"rows": len(values)},
    }


def test_the_judgement_covers_every_status(rule: ModuleType) -> None:
    registration = _registration(rule)
    targets = rule.CONFIG["targets"]["registered"]["perplexity"]
    p = {name: targets[name] for name in ORDER}

    def near(name: str, d: float) -> list:
        v = 0.999 * math.log(p[name] * (1 + d))
        return [[v - 1e-4, v + 1e-4]] * 8

    results = {
        "wikitext": _result(near("wikitext", 0.01)),
        "lm1b": _result(near("lm1b", 0.03)),
        "lambada": _result(near("lambada", -0.2)),
        "ag_news": _result([[3.0, 3.0]] * 8),
    }
    failures = {"pubmed": [{"error": "RuntimeError"}]}
    judged = rule.judge(registration, results, failures)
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
    assert judged["datasets"]["pubmed"]["error"] == "RuntimeError"
    assert judged["summary"] == (
        "Of 4 evaluated datasets, 1 are consistent, 1 inconclusive, 1 not "
        "reproduced and 1 without a verdict; 2 failed and 1 were not evaluated."
    )


def test_an_incomplete_run_is_not_judged(rule: ModuleType) -> None:
    with pytest.raises(ValueError, match="neither a result nor a failure"):
        rule.judge(_registration(rule), {}, {})


def test_the_summary_refuses_unknown_statuses(rule: ModuleType) -> None:
    with pytest.raises(ValueError, match="unknown statuses"):
        rule.summary({"x": "passed"})
