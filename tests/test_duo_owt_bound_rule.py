"""The comparison rule of the Duo OpenWebText bound experiment: the
constants and the target, the seeds, chunks and paired chunks, the estimate
and its standard error (against hand computations and repeated synthetic
draws), the registration computed from a pilot, the statuses and their
boundaries, and the judgement of stored chunk records. CPU only."""

import copy
import importlib.util
import json
import math
import random
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "duo_owt_bound"


@pytest.fixture(scope="module")
def rule() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "duo_owt_bound_rule", EXPERIMENT / "rule.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# The configuration.


def test_the_target_is_the_duo_row_of_table_1_on_openwebtext(rule: ModuleType) -> None:
    target = rule.CONFIG["target"]
    assert target["perplexity"] == 25.2
    assert target["rounding"] == 0.05
    assert "arXiv:2506.10892v3, Table 1" in target["source"]
    assert "column OWT" in target["source"] and "row Duo" in target["source"]


def test_the_checkpoint_is_the_pinned_published_file(rule: ModuleType) -> None:
    assert rule.CONFIG["checkpoint"] == {
        "name": "duo",
        "repository": "s-sahoo/duo",
        "revision": "ef8ad7a25a4bf9624306230913dd7ae5cb2a00bd",
        "file": "model.safetensors",
        "model_sha256": (
            "c9e98629579f5dc7c7fcf15cd10c66f585fd6cfa31a9ce4ac09255bc84ec9ad3"
        ),
    }


def test_the_rows_are_built_by_the_mdlm_bound_experiment(rule: ModuleType) -> None:
    data = rule.CONFIG["data"]
    root = EXPERIMENT.parents[1]
    assert (root / data["builder"] / "run.py").is_file()
    assert (data["rows"], data["sequence_length"]) == (110473, 1024)
    assert len(data["rows_sha256"]) == 64


def test_the_estimator_truncates_at_the_publishers_lowest_time(
    rule: ModuleType,
) -> None:
    estimator = rule.CONFIG["estimator"]
    assert estimator["t_min"] == 0.001
    assert estimator["num_replicates"] == 1
    assert estimator["device"] == "cuda"
    assert rule.CONFIG["precision"]["main"] == "bf16"
    assert rule.CONFIG["precision"]["pair"] == "fp32"


def test_the_seed_constant_is_not_shared_with_another_experiment(
    rule: ModuleType,
) -> None:
    constant = rule.RULE["seed_constant"]
    experiments = EXPERIMENT.parent
    for path in experiments.glob("*/config.json"):
        if path.parent == EXPERIMENT:
            continue
        assert str(constant) not in path.read_text(), path.parent.name


# Seeds and chunks.


def test_the_seeds_follow_the_constant(rule: ModuleType) -> None:
    c = rule.RULE["seed_constant"]
    assert rule.main_seed() == c + 100
    assert rule.warmup_seed() == c + 999
    assert rule.pilot_rows_seed() == c + 400
    assert rule.pair_chunks_seed() == c + 200
    menu = rule.RULE["num_time_samples_menu"]
    seeds = {rule.pilot_seed(k, p) for k in menu for p in (0, 1)}
    assert len(seeds) == 2 * len(menu)
    assert rule.pilot_seed(menu[0], 0) == c + 1000
    assert rule.pilot_seed(menu[1], 1) == c + 1011
    assert rule.main_seed() not in seeds and rule.warmup_seed() not in seeds


def test_a_chunk_seed_is_the_seed_times_the_stride_plus_the_index(
    rule: ModuleType,
) -> None:
    stride = rule.RULE["chunk_seed_stride"]
    assert rule.chunk_seed(7, 3) == 7 * stride + 3
    with pytest.raises(ValueError, match="not in"):
        rule.chunk_seed(7, stride)
    with pytest.raises(ValueError, match="not in"):
        rule.chunk_seed(7, -1)


def test_the_chunks_cover_the_rows_in_order(rule: ModuleType) -> None:
    assert rule.chunk_bounds(10, 4) == [[0, 4], [4, 8], [8, 10]]
    assert rule.chunk_bounds(8, 4) == [[0, 4], [4, 8]]
    bounds = rule.chunk_bounds(110473, 512)
    assert len(bounds) == 216 and bounds[-1] == [110080, 110473]
    with pytest.raises(ValueError):
        rule.chunk_bounds(10, 0)


def test_the_paired_chunks_are_a_fixed_draw_without_replacement(
    rule: ModuleType,
) -> None:
    chosen = rule.pair_chunk_indices(216, 16, seed=5)
    assert chosen == sorted(set(chosen)) and len(chosen) == 16
    assert all(0 <= i < 216 for i in chosen)
    assert chosen == rule.pair_chunk_indices(216, 16, seed=5)
    assert chosen != rule.pair_chunk_indices(216, 16, seed=6)
    assert rule.pair_chunk_indices(3, 3, seed=1) == [0, 1, 2]
    with pytest.raises(ValueError, match="cannot draw"):
        rule.pair_chunk_indices(3, 4, seed=1)


# The estimate and its standard error.


def test_the_estimate_by_hand(rule: ModuleType) -> None:
    found = rule.bound_estimate([1.0, 2.0, 3.0], t_min=0.001)
    assert found["rows"] == 3 and found["finite_values"]
    assert found["diffusion"] == pytest.approx(2.0, rel=1e-15)
    assert found["standard_error"] == pytest.approx(1 / math.sqrt(3), rel=1e-15)
    assert found["log_value"] == pytest.approx(2 / 0.999, rel=1e-15)
    assert found["value"] == pytest.approx(math.exp(2 / 0.999), rel=1e-15)
    assert found["relative_standard_error"] == pytest.approx(
        1 / math.sqrt(3) / 0.999, rel=1e-15
    )


def test_the_estimate_of_too_few_or_non_finite_rows(rule: ModuleType) -> None:
    assert rule.bound_estimate([], t_min=0.001)["value"] is None
    one = rule.bound_estimate([2.0], t_min=0.001)
    assert one["value"] is not None and one["standard_error"] is None
    bad = rule.bound_estimate([1.0, "nan"], t_min=0.001)
    assert not bad["finite_values"]


def test_the_standard_error_matches_the_spread_of_repeated_estimates(
    rule: ModuleType,
) -> None:
    # 400 estimates of 50 rows each; the standard deviation of the estimates
    # has a relative standard error of about 1 / sqrt(2 * 399) = 3.5%, so the
    # predicted and the observed spread agree within 4 of those.
    generator = random.Random(3)
    estimates, predicted = [], []
    for _ in range(400):
        values = [generator.gauss(3.0, 0.8) for _ in range(50)]
        found = rule.bound_estimate(values, t_min=0.001)
        estimates.append(found["diffusion"])
        predicted.append(found["standard_error"])
    mean = sum(estimates) / len(estimates)
    observed = math.sqrt(sum((e - mean) ** 2 for e in estimates) / (len(estimates) - 1))
    expected = math.sqrt(sum(p * p for p in predicted) / len(predicted))
    assert abs(observed / expected - 1) < 4 / math.sqrt(2 * 399)


def test_the_paired_difference_by_hand(rule: ModuleType) -> None:
    found = rule.paired_difference([1.0, 2.0, 4.0], [1.0, 1.5, 3.0], t_min=0.001)
    differences = [0.0, 0.5, 1.0]
    assert found["rows"] == 3
    assert found["mean"] == pytest.approx(0.5, rel=1e-15)
    assert found["standard_error"] == pytest.approx(0.5 / math.sqrt(3), rel=1e-15)
    assert found["relative_effect"] == pytest.approx(
        math.exp(0.5 / 0.999) - 1, rel=1e-15
    )
    assert sum(differences) / 3 == found["mean"]
    with pytest.raises(ValueError, match="paired"):
        rule.paired_difference([1.0], [1.0, 2.0], t_min=0.001)


def test_the_pilot_variances_by_hand(rule: ModuleType) -> None:
    first, second = [1.0, 2.0, 3.0], [2.0, 2.0, 5.0]
    found = rule.pilot_variances(first, second)
    # Sample variances 1 and 3; differences 1, 0, 2 with variance 1.
    assert found["total"] == pytest.approx(2.0, rel=1e-15)
    assert found["monte_carlo"] == pytest.approx(0.5, rel=1e-15)


def test_the_monte_carlo_variance_is_recovered_from_two_passes(
    rule: ModuleType,
) -> None:
    # Rows with a data spread of 1 and a Monte Carlo spread of 0.5: the
    # total variance is 1.25 and the Monte Carlo variance 0.25; with 4,000
    # rows each is within 4 of its standard errors (about sqrt(2 / 4000)
    # relative).
    generator = random.Random(11)
    rows = [generator.gauss(0, 1) for _ in range(4000)]
    first = [r + generator.gauss(0, 0.5) for r in rows]
    second = [r + generator.gauss(0, 0.5) for r in rows]
    found = rule.pilot_variances(first, second)
    tolerance = 4 * math.sqrt(2 / 4000)
    assert abs(found["total"] / 1.25 - 1) < tolerance
    assert abs(found["monte_carlo"] / 0.25 - 1) < tolerance


# The registration.


def _config(rule: ModuleType) -> dict[str, Any]:
    config = copy.deepcopy(rule.CONFIG)
    config["data"].update(rows=1000, rows_sha256="ab" * 32)
    config["estimator"].update(chunk_rows=100)
    config["rule"].update(
        pilot_rows=50,
        pair_chunks=3,
        provisional=False,
        target_relative_standard_error=0.03,
    )
    return config


def _pilot(rule: ModuleType, config: dict[str, Any], spreads: Any = None) -> Any:
    """A pilot record: for each number of time samples, two passes over the
    pilot rows with a data spread of 0.5 and a Monte Carlo spread of
    ``spreads[k]``, and the fp32 pass paired with the first pass at the
    smallest number."""
    settings = config["rule"]
    menu = settings["num_time_samples_menu"]
    spreads = spreads or {1: 1.0, 2: 0.6, 4: 0.4}
    generator = random.Random(5)
    rows = [3.2 + generator.gauss(0, 0.5) for _ in range(settings["pilot_rows"])]
    passes: dict[str, Any] = {}
    for k in menu:
        passes[str(k)] = [
            {
                "seed": rule.pilot_seed(k, p, settings),
                "inputs_sha256": f"{k}-{p}",
                "values": [r + generator.gauss(0, spreads[k]) for r in rows],
            }
            for p in (0, 1)
        ]
    first = passes[str(menu[0])][0]
    pair = {
        "num_time_samples": menu[0],
        "seed": first["seed"],
        "inputs_sha256": first["inputs_sha256"],
        "values": [v - 0.001 for v in first["values"]],
    }
    estimator = config["estimator"]
    return copy.deepcopy(
        {
            "rows": {
                "count": settings["pilot_rows"],
                "seed": rule.pilot_rows_seed(settings),
                "indices_sha256": "cd" * 32,
            },
            "passes": passes,
            "pair": pair,
            "t_min": estimator["t_min"],
            "batch_size": estimator["batch_size"],
            "sequence_length": config["data"]["sequence_length"],
            "precision": config["precision"],
            "device": estimator["device"],
            "checkpoint": config["checkpoint"],
            "data": {k: config["data"][k] for k in ("rows", "rows_sha256")},
            "code_digest": "ef" * 32,
            "environment": {"versions": {}},
        }
    )


def _register(rule: ModuleType, config: Any, pilot: Any) -> dict[str, Any]:
    return rule.build_registration(
        rule.normalized(pilot), config, config_sha256="c" * 64, pilot_sha256="p" * 64
    )


def test_the_registration_takes_the_smallest_sufficient_number_of_time_samples(
    rule: ModuleType,
) -> None:
    config = _config(rule)
    pilot = _pilot(rule, config)
    registration = _register(rule, config, pilot)
    n = config["data"]["rows"]
    predicted = registration["predicted"]
    for k in ("1", "2", "4"):
        first, second = (p["values"] for p in pilot["passes"][k])
        variances = rule.pilot_variances(first, second)
        assert predicted[k]["relative_standard_error"] == pytest.approx(
            math.sqrt(variances["total"] / n) / 0.999, rel=1e-12
        )
    sufficient = [
        int(k)
        for k in ("1", "2", "4")
        if predicted[k]["relative_standard_error"] <= 0.03
    ]
    assert sufficient and registration["num_time_samples"] == min(sufficient)
    assert registration["num_time_samples"] == 2


def test_the_registration_fixes_the_bands_from_the_pilot(rule: ModuleType) -> None:
    config = _config(rule)
    pilot = _pilot(rule, config)
    registration = _register(rule, config, pilot)
    n = config["data"]["rows"]
    k = str(registration["num_time_samples"])
    first, second = (p["values"] for p in pilot["passes"]["1"])
    publisher = (
        math.sqrt(rule.pilot_variances(first, second)["monte_carlo"] / n) / 0.999
    )
    assert registration["publisher_relative_standard_error"] == pytest.approx(
        publisher, rel=1e-12
    )
    ours = registration["predicted"][k]["relative_standard_error"]
    settings = config["rule"]
    consistent = max(
        settings["consistent_floor"],
        0.05 / 25.2
        + settings["interval_multiplier"] * math.sqrt(ours**2 + publisher**2),
    )
    assert registration["bands"]["consistent"] == pytest.approx(consistent, rel=1e-12)
    assert registration["bands"]["inconclusive"] == pytest.approx(
        consistent + settings["inconclusive_margin"], rel=1e-12
    )
    assert registration["bands"]["gate"] == settings["gate"]


def test_the_registration_fixes_the_chunks_seeds_and_pairs(rule: ModuleType) -> None:
    config = _config(rule)
    registration = _register(rule, config, _pilot(rule, config))
    assert registration["chunks"] == rule.chunk_bounds(1000, 100)
    assert registration["pair_chunks"] == rule.pair_chunk_indices(
        10, 3, seed=rule.pair_chunks_seed(config["rule"])
    )
    assert registration["seed"] == rule.main_seed(config["rule"])
    assert registration["target"] == config["target"]
    assert registration["code_digest"] == "ef" * 32
    assert registration["checkpoint"] == config["checkpoint"]
    assert registration["precision"] == config["precision"]
    assert registration == _register(rule, config, _pilot(rule, config))


def test_without_a_sufficient_number_the_largest_is_registered_and_flagged(
    rule: ModuleType,
) -> None:
    config = _config(rule)
    config["rule"]["target_relative_standard_error"] = 1e-6
    config["rule"]["gate"] = 1e-6
    registration = _register(rule, config, _pilot(rule, config))
    assert registration["num_time_samples"] == 4
    assert registration["predicted"]["4"]["expected_no_verdict"] is True


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda p: p["passes"]["2"][1].update(seed=1), "seed"),
        (lambda p: p["pair"].update(inputs_sha256="other"), "paired"),
        (lambda p: p["pair"].update(seed=1), "paired"),
        (lambda p: p["passes"]["4"][0]["values"].pop(), "values"),
        (lambda p: p["passes"]["4"][0]["values"].__setitem__(0, "nan"), "finite"),
        (lambda p: p.update(precision={"main": "fp32", "pair": "fp32"}), "precision"),
        (lambda p: p.update(batch_size=3), "batch_size"),
        (lambda p: p["checkpoint"].update(revision="0" * 40), "checkpoint"),
        (lambda p: p["data"].update(rows_sha256="0" * 64), "data"),
        (lambda p: p["rows"].update(count=49), "rows"),
        (lambda p: p["rows"].update(seed=1), "rows"),
        (lambda p: p["passes"].pop("4"), "passes"),
    ],
)
def test_a_pilot_record_that_breaks_the_rule_is_refused(
    rule: ModuleType, change: Any, match: str
) -> None:
    config = _config(rule)
    pilot = _pilot(rule, config)
    change(pilot)
    with pytest.raises(ValueError, match=match):
        _register(rule, config, pilot)


# The statuses.


def test_the_categories_and_their_inclusive_boundaries(rule: ModuleType) -> None:
    bands = {"consistent": 0.01, "inconclusive": 0.03}
    tolerance = rule.RULE["tolerance"]
    assert rule.category(0.0, bands) == rule.CONSISTENT
    assert rule.category(0.01, bands) == rule.CONSISTENT
    assert rule.category(-0.01 - tolerance / 2, bands) == rule.CONSISTENT
    assert rule.category(0.0101, bands) == rule.INCONCLUSIVE
    assert rule.category(-0.03, bands) == rule.INCONCLUSIVE
    assert rule.category(0.0301, bands) == rule.NOT_REPRODUCED


def _registration(rule: ModuleType) -> dict[str, Any]:
    config = _config(rule)
    registration = _register(rule, config, _pilot(rule, config))
    registration["bands"].update(consistent=0.01, inconclusive=0.03, gate=0.005)
    return registration


def _rows(mean: float, count: int, spread: float = 0.05, seed: int = 1) -> list[float]:
    generator = random.Random(seed)
    values = [generator.gauss(0, spread) for _ in range(count)]
    shift = mean - sum(values) / count
    return [v + shift for v in values]


def _log_target(value: float) -> float:
    return math.log(value) * 0.999


def test_a_value_within_the_band_is_consistent(rule: ModuleType) -> None:
    registration = _registration(rule)
    main = _rows(_log_target(25.2 * 1.005), 1000)
    found = rule.verdict(main, main[:300], main[:300], registration)
    assert found["status"] == rule.CONSISTENT
    assert found["d"] == pytest.approx(0.005, rel=1e-9)
    assert found["value"] == pytest.approx(25.2 * 1.005, rel=1e-12)


def test_a_value_beyond_the_bands_is_not_reproduced(rule: ModuleType) -> None:
    registration = _registration(rule)
    main = _rows(_log_target(25.2 * 1.05), 1000)
    found = rule.verdict(main, main[:300], main[:300], registration)
    assert found["status"] == rule.NOT_REPRODUCED


def test_a_category_that_depends_on_the_precision_is_inconclusive(
    rule: ModuleType,
) -> None:
    # bf16 gives d = +0.5% (consistent); the fp32 pair is lower by 0.02
    # nats per token, so the fp32 value is about 1.5% below (inconclusive).
    registration = _registration(rule)
    main = _rows(_log_target(25.2 * 1.005), 1000)
    pair = [v - 0.02 for v in main[:300]]
    found = rule.verdict(main, main[:300], pair, registration)
    assert found["category_main"] == rule.CONSISTENT
    assert found["category_pair_adjusted"] == rule.INCONCLUSIVE
    assert found["status"] == rule.INCONCLUSIVE
    assert found["reason"] == "the category depends on the precision"


def test_an_estimate_above_the_gate_has_no_verdict(rule: ModuleType) -> None:
    registration = _registration(rule)
    main = _rows(_log_target(25.2), 1000, spread=2.0)
    found = rule.verdict(main, main[:300], main[:300], registration)
    assert found["status"] == rule.NO_VERDICT
    assert "gate" in found["reason"]


def test_without_the_precision_pair_there_is_no_verdict(rule: ModuleType) -> None:
    registration = _registration(rule)
    main = _rows(_log_target(25.2), 1000)
    found = rule.verdict(main, None, None, registration)
    assert found["status"] == rule.NO_VERDICT
    assert "pair" in found["reason"]


def test_a_non_finite_row_has_no_verdict(rule: ModuleType) -> None:
    registration = _registration(rule)
    main = [*_rows(_log_target(25.2), 999), "inf"]
    found = rule.verdict(main, main[:300], main[:300], registration)
    assert found["status"] == rule.NO_VERDICT


# The judgement of stored records.


def _chunk(
    rule: ModuleType,
    registration: dict[str, Any],
    run: str,
    index: int,
    values: list[float],
) -> dict[str, Any]:
    start, stop = registration["chunks"][index]
    return {
        "registration_sha256": "r" * 64,
        "run": run,
        "chunk": index,
        "seed": registration["seed"],
        "chunk_seed": rule.chunk_seed(registration["seed"], index),
        "rows": [start, stop],
        "rows_sha256": f"rows-{index}",
        "num_time_samples": registration["num_time_samples"],
        "t_min": registration["t_min"],
        "precision": registration["precision"][run],
        "device": registration["device"],
        "batch_size": registration["batch_size"],
        "sequence_length": registration["sequence_length"],
        "checkpoint": registration["checkpoint"],
        "code_digest": registration["code_digest"],
        "inputs_sha256": f"inputs-{index}",
        "values": values[start:stop],
        "prior": [0.003] * (stop - start),
        "environment": {},
    }


def _evidence(
    rule: ModuleType, registration: dict[str, Any], factor: float = 1.005
) -> dict[str, Any]:
    main = _rows(_log_target(25.2 * factor), 1000)
    chunks: dict[str, Any] = {"main": {}, "pair": {}}
    for index in range(len(registration["chunks"])):
        chunks["main"][index] = _chunk(rule, registration, "main", index, main)
    for index in registration["pair_chunks"]:
        chunks["pair"][index] = _chunk(rule, registration, "pair", index, main)
    return chunks


def test_complete_evidence_is_judged(rule: ModuleType) -> None:
    registration = _registration(rule)
    judged = rule.judge(registration, "r" * 64, _evidence(rule, registration), {})
    assert judged["status"] == rule.CONSISTENT
    assert judged["runs"]["main"]["status"] == "completed"
    assert judged["runs"]["pair"]["status"] == "completed"
    assert judged["summary"] == rule.summary(rule.CONSISTENT)
    assert "consistent" in judged["summary"]


def test_a_missing_main_chunk_fails_the_comparison(rule: ModuleType) -> None:
    registration = _registration(rule)
    chunks = _evidence(rule, registration)
    del chunks["main"][4]
    failures = {"main": [{"registration_sha256": "r" * 64, "run": "main"}]}
    judged = rule.judge(registration, "r" * 64, chunks, failures)
    assert judged["status"] == rule.FAILED
    assert judged["runs"]["main"]["missing_chunks"] == 1


@pytest.mark.parametrize(
    "field",
    ["seed", "chunk_seed", "rows", "num_time_samples", "precision", "code_digest"],
)
def test_a_chunk_that_does_not_match_the_registration_fails(
    rule: ModuleType, field: str
) -> None:
    registration = _registration(rule)
    chunks = _evidence(rule, registration)
    chunks["main"][2][field] = "other"
    judged = rule.judge(registration, "r" * 64, chunks, {})
    assert judged["status"] == rule.FAILED
    assert any(field in m for m in judged["runs"]["main"]["mismatches"])


def test_a_chunk_with_the_wrong_number_of_values_fails(rule: ModuleType) -> None:
    registration = _registration(rule)
    chunks = _evidence(rule, registration)
    chunks["main"][0]["values"].pop()
    judged = rule.judge(registration, "r" * 64, chunks, {})
    assert judged["status"] == rule.FAILED


def test_a_pair_on_other_inputs_leaves_no_verdict(rule: ModuleType) -> None:
    registration = _registration(rule)
    chunks = _evidence(rule, registration)
    first = registration["pair_chunks"][0]
    chunks["pair"][first]["inputs_sha256"] = "other"
    judged = rule.judge(registration, "r" * 64, chunks, {})
    assert judged["runs"]["pair"]["status"] == rule.FAILED
    assert judged["status"] == rule.NO_VERDICT


def test_a_pair_chunk_that_is_not_registered_is_a_mismatch(rule: ModuleType) -> None:
    registration = _registration(rule)
    chunks = _evidence(rule, registration)
    other = next(i for i in range(10) if i not in registration["pair_chunks"])
    chunks["pair"][other] = _chunk(rule, registration, "pair", other, [0.0] * 1000)
    judged = rule.judge(registration, "r" * 64, chunks, {})
    assert judged["runs"]["pair"]["status"] == rule.FAILED


def test_evidence_for_no_run_is_refused(rule: ModuleType) -> None:
    registration = _registration(rule)
    with pytest.raises(ValueError, match="no run"):
        rule.judge(registration, "r" * 64, {"other": {}}, {})


def test_the_summary_is_one_fixed_sentence(rule: ModuleType) -> None:
    for status in rule.STATUSES:
        sentence = rule.summary(status)
        assert sentence.count(".") >= 1 and status in sentence
    with pytest.raises(ValueError):
        rule.summary("unknown")


def test_the_registration_is_json(rule: ModuleType) -> None:
    config = _config(rule)
    registration = _register(rule, config, _pilot(rule, config))
    assert json.loads(json.dumps(registration, allow_nan=False)) == registration
