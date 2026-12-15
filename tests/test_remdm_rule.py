"""The comparison rule of the ReMDM experiment: the constants and targets,
the seeds and chunks, the two estimates and their standard errors (checked
against hand computations, a bootstrap and repeated synthetic draws), the
statuses and their boundaries, the number of samples, the registration and
the judgement. CPU only."""

import hashlib
import importlib.util
import json
import math
import random
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from dlmkit.evaluation import GPT2_LARGE
from dlmkit.registry import from_config
from dlmkit.samplers import MaskedAncestralSampler, ReMDMSampler, Sampler
from dlmkit.schedules import LinearTimeGrid

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "remdm"


@pytest.fixture(scope="module")
def rule() -> ModuleType:
    spec = importlib.util.spec_from_file_location("remdm_rule", EXPERIMENT / "rule.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# The configuration.


def test_the_samplers_are_the_registered_constructor_calls(rule: ModuleType) -> None:
    grid = LinearTimeGrid(128, t_end=1e-5)
    expected = {
        "mdlm": MaskedAncestralSampler(
            grid, top_p=0.9, sampling_dtype="float64", final_step="argmax"
        ),
        "remdm": ReMDMSampler(
            grid,
            eta=0.04,
            sigma_schedule="max_capped",
            top_p=0.9,
            sampling_dtype="float64",
            final_step="argmax",
        ),
    }
    assert rule.RUNS == ["mdlm", "remdm"]
    for run, sampler in expected.items():
        configured = rule.CONFIG["runs"][run]["sampler"]
        assert configured == sampler.to_config()
        built = from_config(configured, kind=Sampler)
        assert isinstance(built, Sampler) and type(built) is type(sampler)
        assert built.to_config() == configured


def test_the_targets_are_table_1_at_t_128(rule: ModuleType) -> None:
    targets = rule.CONFIG["targets"]
    assert targets["mdlm"] == {"gen_ppl": 61.5, "entropy": 5.52}
    assert targets["remdm"] == {"gen_ppl": 42.5, "entropy": 5.43}
    assert "arXiv:2503.00307v4, Table 1" in targets["source"]


def test_the_scorer_and_the_checkpoint_are_pinned(rule: ModuleType) -> None:
    scoring = rule.CONFIG["scoring"]
    assert scoring["scorer"]["repository"] == GPT2_LARGE.repository
    assert scoring["scorer"]["revision"] == GPT2_LARGE.revision
    assert scoring["scorer"]["files"] == {
        name: list(entry) for name, entry in GPT2_LARGE.files.items()
    }
    assert (scoring["eos_targets"], scoring["reduction"], scoring["truncation"]) == (
        "first",
        "tokens",
        "allow",
    )
    assert scoring["max_length"] == 1024
    # GPT-2's vocabulary: every generated id must be below it (the mask
    # token of the converted checkpoint, 50257, is not).
    assert scoring["vocab_size"] == 50257
    zero_shot = json.loads(
        (EXPERIMENT.parent / "zero_shot" / "config.json").read_text()
    )
    assert rule.CONFIG["checkpoint"] == zero_shot["checkpoint"]


def test_the_constants_are_the_documented_rule(rule: ModuleType) -> None:
    constants = rule.RULE
    assert constants == {
        "num_samples": 2500,
        "pilot_samples": 64,
        "gen_ppl": {"gate": 0.01, "consistent": 0.05, "inconclusive": 0.1},
        "entropy": {"gate": 0.001, "consistent": 0.005, "inconclusive": 0.01},
        "provisional": False,
        "tolerance": 1e-9,
        "seed_constant": 20263000,
        "registered_seed_offset": 100,
        "pilot_seed_offset": 1000,
        "warmup_seed_offset": 999,
        "chunk_seed_stride": 1_000_000,
    }
    generation = rule.CONFIG["generation"]
    assert (generation["batch_size"], generation["sequence_length"]) == (8, 1024)
    assert (generation["precision"], generation["device"]) == ("fp32", "cuda")


def test_the_documented_constants_are_those_of_the_configuration(
    rule: ModuleType,
) -> None:
    # The rule text states the constants once, in one table; a change of
    # config.json without the text fails here.
    page = (
        Path(__file__).resolve().parents[1]
        / "docs"
        / "concepts"
        / "evaluation"
        / "benchmarks.md"
    ).read_text()
    section = page.split("### The comparison rule with 128 steps", 1)[1].split(
        "\n### ", 1
    )[0]
    rows = {
        line.split("|")[1].strip().strip("`"): line.split("|")[2].strip()
        for line in section.splitlines()
        if line.startswith("| `rule.")
    }
    r = rule.RULE
    assert rows == {
        "rule.gen_ppl.gate": f"{r['gen_ppl']['gate']:.0%}",
        "rule.gen_ppl.consistent": f"{r['gen_ppl']['consistent']:.0%}",
        "rule.gen_ppl.inconclusive": f"{r['gen_ppl']['inconclusive']:.0%}",
        "rule.entropy.gate": f"{r['entropy']['gate']:.1%}",
        "rule.entropy.consistent": f"{r['entropy']['consistent']:.1%}",
        "rule.entropy.inconclusive": f"{r['entropy']['inconclusive']:.1%}",
        "rule.num_samples": f"{r['num_samples']:,}",
        "rule.pilot_samples": str(r["pilot_samples"]),
        "rule.seed_constant": str(r["seed_constant"]),
    }


# Seeds and chunks.


def test_the_seeds_are_distinct_and_apart_from_the_zero_shot_seeds(
    rule: ModuleType,
) -> None:
    registered = [rule.registered_seed(run) for run in rule.RUNS]
    pilot = [rule.pilot_seed(run) for run in rule.RUNS]
    assert registered == [20263100, 20263101]
    assert pilot == [20264000, 20264001]
    assert rule.warmup_seed() == 20263999
    roots = [*registered, *pilot, rule.warmup_seed()]
    assert len(set(roots)) == len(roots)
    # Every chunk seed of every run, the number of samples in chunks of one.
    count = rule.RULE["num_samples"]
    chunk_seeds = [rule.chunk_seed(seed, i) for seed in roots for i in range(count)]
    assert len(set(chunk_seeds)) == len(chunk_seeds)
    # The zero-shot comparison's seeds lie between 20261213 and 20262463.
    assert min(chunk_seeds) > 20262463
    assert all(isinstance(s, int) for s in chunk_seeds)


FIRST_CONSTANT = 20261700
SUPERSEDED = EXPERIMENT / "registered" / "superseded"


def _first_procedure_seeds(rule: ModuleType) -> tuple[set[int], set[int]]:
    """The run, pilot and warm-up seeds the first procedure defined (seed
    constant 20261700), and every chunk seed derived from them (its largest
    number of samples, 5,000, in chunks of one)."""
    first = {**rule.RULE, "seed_constant": FIRST_CONSTANT}
    roots = {rule.registered_seed(run, first) for run in rule.RUNS}
    roots |= {rule.pilot_seed(run, first) for run in rule.RUNS}
    roots.add(rule.warmup_seed(first))
    chunks = {rule.chunk_seed(seed, i, first) for seed in roots for i in range(5000)}
    return roots, chunks


def test_no_seed_is_a_seed_of_the_first_pilot_or_registration(
    rule: ModuleType,
) -> None:
    first_roots, first_chunks = _first_procedure_seeds(rule)
    assert first_roots == {20261800, 20261801, 20262700, 20262701, 20262699}
    # The seeds the first pilot drew with and those its registration
    # assigned, as committed, are among them.
    pilot = json.loads((SUPERSEDED / "pilot.json").read_text())
    registration = json.loads((SUPERSEDED / "registration.json").read_text())
    committed = {pilot["runs"][run]["seed"] for run in rule.RUNS}
    committed |= {registration["runs"][run]["seed"] for run in rule.RUNS}
    assert committed == {20261800, 20261801, 20262700, 20262701}
    assert committed <= first_roots
    roots = [rule.registered_seed(run) for run in rule.RUNS]
    roots += [rule.pilot_seed(run) for run in rule.RUNS]
    roots.append(rule.warmup_seed())
    count = rule.RULE["num_samples"]
    chunks = {rule.chunk_seed(seed, i) for seed in roots for i in range(count)}
    assert not set(roots) & (first_roots | first_chunks)
    assert not chunks & (first_roots | first_chunks)


def test_the_superseded_records_are_those_the_amendment_discloses(
    rule: ModuleType,
) -> None:
    pilot_content = (SUPERSEDED / "pilot.json").read_bytes()
    pilot = json.loads(pilot_content)
    registration = json.loads((SUPERSEDED / "registration.json").read_text())
    # The earlier procedure: a menu of numbers of samples and a time budget.
    assert registration["rule"]["seed_constant"] == FIRST_CONSTANT
    assert registration["rule"]["num_samples_menu"] == [5000, 2500, 1250, 625]
    assert registration["rule"]["budget_seconds"] == 3600
    assert registration["pilot_sha256"] == hashlib.sha256(pilot_content).hexdigest()
    assert registration["code_digest"] == pilot["code_digest"]
    reason = "the predicted time exceeds the budget at the smallest number of samples"
    predicted = {
        ("mdlm", "gen_ppl"): 0.01176,
        ("mdlm", "entropy"): 0.00116,
        ("remdm", "gen_ppl"): 0.01121,
        ("remdm", "entropy"): 0.00139,
    }
    for run in rule.RUNS:
        entry = registration["runs"][run]
        assert entry["status"] == "registered"
        assert (entry["num_samples"], entry["num_samples_reason"]) == (625, reason)
        assert pilot["runs"][run]["num_samples_reason"] == reason
        # The pilot record holds each run's per-sample values of 64 samples.
        assert pilot["runs"][run]["samples"] == 64
        assert all(len(v) == 64 for v in pilot["runs"][run]["values"].values())
        for metric in rule.METRICS:
            found = entry["predicted"][metric]
            assert found["expected_no_verdict"] is True
            assert round(found["relative_standard_error"], 5) == predicted[run, metric]
            assert found["relative_standard_error"] > rule.RULE[metric]["gate"]


def test_the_first_pilot_is_refused_by_the_amended_rule(rule: ModuleType) -> None:
    pilot = json.loads((SUPERSEDED / "pilot.json").read_text())
    with pytest.raises(ValueError, match="seed"):
        _registration(rule, pilot)


def test_a_chunk_index_beyond_the_stride_is_refused(rule: ModuleType) -> None:
    assert rule.chunk_seed(7, 999_999) == 7 * 1_000_000 + 999_999
    with pytest.raises(ValueError, match="chunk index"):
        rule.chunk_seed(7, 1_000_000)
    with pytest.raises(ValueError, match="chunk index"):
        rule.chunk_seed(7, -1)


@pytest.mark.parametrize(
    ("n", "b", "sizes"),
    [(625, 8, [8] * 78 + [1]), (16, 8, [8, 8]), (5, 8, [5]), (0, 8, [])],
)
def test_the_chunks_cover_the_samples(
    rule: ModuleType, n: int, b: int, sizes: list[int]
) -> None:
    assert rule.chunk_sizes(n, b) == sizes


# The estimates.


def test_the_gen_ppl_estimate_by_hand(rule: ModuleType) -> None:
    a, n = [10.0, 30.0, 20.0], [5, 10, 5]
    found = rule.gen_ppl_estimate(a, n)
    r = 60.0 / 20.0
    residuals = [10 - 3 * 5, 30 - 3 * 10, 20 - 3 * 5]  # -5, 0, 5
    se = math.sqrt(sum(e * e for e in residuals) / (3 * 2)) / (20 / 3)
    assert found["log_value"] == pytest.approx(r, rel=1e-15)
    assert found["value"] == pytest.approx(math.exp(r), rel=1e-15)
    assert found["standard_error"] == pytest.approx(se, rel=1e-15)
    assert found["relative_standard_error"] == found["standard_error"]
    assert found["scored_tokens"] == 20 and found["samples"] == 3


def test_the_gen_ppl_is_token_weighted_as_the_library_computes_it(
    rule: ModuleType,
) -> None:
    import torch

    from dlmkit.evaluation import perplexity_from_nll

    nll = torch.tensor([[1.0, 2.0, 0.0], [4.0, 0.5, 3.0]], dtype=torch.float64)
    mask = torch.tensor([[True, True, False], [True, True, True]])
    found = rule.gen_ppl_estimate(
        (nll * mask).sum(dim=1).tolist(), mask.sum(dim=1).tolist()
    )
    expected = float(perplexity_from_nll(nll, mask, "tokens"))
    assert found["value"] == pytest.approx(expected, rel=1e-14)


def test_a_sample_without_a_target_counts_in_n_only(rule: ModuleType) -> None:
    with_empty = rule.gen_ppl_estimate([10.0, 30.0, 0.0], [5, 10, 0])
    without = rule.gen_ppl_estimate([10.0, 30.0], [5, 10])
    assert with_empty["value"] == without["value"]
    assert with_empty["samples"] == 3


def _synthetic(rng: random.Random, count: int) -> tuple[list[float], list[int]]:
    """Samples with a random number of targets and a per-sample mean
    negative log-likelihood that varies between samples, as generated text
    does."""
    nll, counts = [], []
    for _ in range(count):
        n = rng.randint(800, 1024)
        level = rng.gauss(3.5, 0.4)
        nll.append(sum(rng.gauss(level, 1.5) for _ in range(8)) * n / 8)
        counts.append(n)
    return nll, counts


def test_the_gen_ppl_standard_error_agrees_with_a_bootstrap(rule: ModuleType) -> None:
    rng = random.Random(20261700)
    nll, counts = _synthetic(rng, 400)
    se = rule.gen_ppl_estimate(nll, counts)["standard_error"]
    replicates = 2000
    draws = []
    for _ in range(replicates):
        picks = [rng.randrange(400) for _ in range(400)]
        draws.append(sum(nll[i] for i in picks) / sum(counts[i] for i in picks))
    mean = sum(draws) / replicates
    bootstrap = math.sqrt(sum((d - mean) ** 2 for d in draws) / (replicates - 1))
    # The bootstrap's own standard deviation has a relative error of about
    # 1 / sqrt(2 (B - 1)); allow 5 of these, plus the bootstrap's factor
    # (N - 1) / N and the delta method's second-order terms (below 1%).
    tolerance = 5 / math.sqrt(2 * (replicates - 1)) + 0.01
    assert bootstrap == pytest.approx(se, rel=tolerance)


def test_the_gen_ppl_standard_error_is_the_spread_over_repeated_runs(
    rule: ModuleType,
) -> None:
    # Brute force: the spread of R over independent synthetic runs.
    rng = random.Random(20261701)
    runs, size = 600, 200
    ratios, errors = [], []
    for _ in range(runs):
        nll, counts = _synthetic(rng, size)
        found = rule.gen_ppl_estimate(nll, counts)
        ratios.append(found["log_value"])
        errors.append(found["standard_error"])
    mean = sum(ratios) / runs
    spread = math.sqrt(sum((r - mean) ** 2 for r in ratios) / (runs - 1))
    typical = sum(errors) / runs
    tolerance = 5 / math.sqrt(2 * (runs - 1)) + 0.02
    assert spread == pytest.approx(typical, rel=tolerance)


def test_the_entropy_estimate_by_hand(rule: ModuleType) -> None:
    found = rule.entropy_estimate([5.0, 5.5, 6.0])
    assert found["value"] == pytest.approx(5.5, rel=1e-15)
    assert found["standard_error"] == pytest.approx(math.sqrt(0.25 / 3), rel=1e-15)
    assert found["relative_standard_error"] == pytest.approx(
        math.sqrt(0.25 / 3) / 5.5, rel=1e-15
    )


def test_the_entropy_standard_error_is_the_spread_over_repeated_runs(
    rule: ModuleType,
) -> None:
    rng = random.Random(20261702)
    runs, size = 600, 100
    means, errors = [], []
    for _ in range(runs):
        found = rule.entropy_estimate([rng.gauss(5.5, 0.1) for _ in range(size)])
        means.append(found["value"])
        errors.append(found["standard_error"])
    mean = sum(means) / runs
    spread = math.sqrt(sum((m - mean) ** 2 for m in means) / (runs - 1))
    tolerance = 5 / math.sqrt(2 * (runs - 1)) + 0.01
    assert spread == pytest.approx(sum(errors) / runs, rel=tolerance)


@pytest.mark.parametrize("metric", ["gen_ppl", "entropy"])
def test_values_that_cannot_be_computed_are_none(rule: ModuleType, metric: str) -> None:
    empty = rule.estimate(
        metric,
        {"nll_sum": [], "scored_tokens": [], "entropy": [], "dropped_tokens": []},
    )
    assert empty["value"] is None and empty["standard_error"] is None
    one = rule.estimate(
        metric,
        {
            "nll_sum": [3.0],
            "scored_tokens": [2],
            "entropy": [5.0],
            "dropped_tokens": [0],
        },
    )
    assert one["value"] is not None and one["standard_error"] is None


# The statuses.


def _values(level: float, spread: float, count: int = 400) -> dict[str, list[Any]]:
    """Per-sample values whose Gen PPL is exp(level) and whose entropy is
    5.52 times exp(level) / 61.5, with a small spread."""
    # Alternating signs: the deviations sum to zero for an even count.
    deviations = [spread if i % 2 else -spread for i in range(count)]
    return {
        "nll_sum": [(level + e) * 1000 for e in deviations],
        "scored_tokens": [1000] * count,
        "entropy": [5.52 * math.exp(level) / 61.5 * (1 + e / 100) for e in deviations],
        "dropped_tokens": [0] * count,
    }


@pytest.mark.parametrize(
    ("relative", "status"),
    [
        (0.0, "consistent"),
        (0.0499, "consistent"),
        (-0.0499, "consistent"),
        (0.0501, "inconclusive"),
        (-0.0999, "inconclusive"),
        (0.1001, "not reproduced"),
        (-0.2, "not reproduced"),
    ],
)
def test_the_gen_ppl_categories(rule: ModuleType, relative: float, status: str) -> None:
    values = _values(math.log(61.5 * (1 + relative)), 0.01)
    judged = rule.judge_metric("gen_ppl", values, published=61.5)
    assert judged["status"] == status
    assert judged["d"] == pytest.approx(relative, abs=1e-9)


@pytest.mark.parametrize(
    ("d", "status"),
    [
        (0.05, "consistent"),
        (0.05 + 5e-10, "consistent"),
        (0.05 + 2e-9, "inconclusive"),
        (0.1, "inconclusive"),
        (-0.1 - 2e-9, "not reproduced"),
    ],
)
def test_the_boundaries_are_inclusive_within_the_tolerance(
    rule: ModuleType, d: float, status: str
) -> None:
    assert rule.category(d, "gen_ppl") == status


@pytest.mark.parametrize(
    ("d", "status"),
    [
        (0.005, "consistent"),
        (-0.005, "consistent"),
        (0.0051, "inconclusive"),
        (0.01, "inconclusive"),
        (-0.0101, "not reproduced"),
    ],
)
def test_the_entropy_categories(rule: ModuleType, d: float, status: str) -> None:
    assert rule.category(d, "entropy") == status


def test_the_gate_gives_no_verdict(rule: ModuleType) -> None:
    # Deviations of +-s nats per token, 1,000 targets each, over 400
    # samples: e_i = 1000 (+-s), so SE = s / sqrt(399).
    judged = rule.judge_metric("gen_ppl", _values(math.log(61.5), 0.4), published=61.5)
    assert judged["status"] == "no verdict"
    assert judged["reason"] == "estimated relative standard error above the gate"
    assert judged["relative_standard_error"] == pytest.approx(
        0.4 / math.sqrt(399), rel=1e-9
    )
    # At the gate: SE = 1%.
    at_gate = rule.judge_metric(
        "gen_ppl", _values(math.log(61.5), 0.01 * math.sqrt(399)), published=61.5
    )
    assert at_gate["relative_standard_error"] == pytest.approx(0.01, rel=1e-9)
    assert at_gate["status"] == "consistent"
    above = rule.judge_metric(
        "gen_ppl", _values(math.log(61.5), 0.0101 * math.sqrt(399)), published=61.5
    )
    assert above["status"] == "no verdict"


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"nll_sum": "nan"}, "a non-finite per-sample value"),
        ({"nll_sum": "inf"}, "a non-finite per-sample value"),
        ({"entropy": "nan"}, None),
    ],
)
def test_a_non_finite_value_gives_no_verdict(
    rule: ModuleType, change: dict[str, str], reason: str | None
) -> None:
    values = _values(math.log(61.5), 0.01)
    for key, value in change.items():
        values[key][7] = value
    judged = rule.judge_metric("gen_ppl", values, published=61.5)
    if reason is None:
        assert judged["status"] == "consistent"
    else:
        assert judged["status"] == "no verdict" and judged["reason"] == reason
    entropy = rule.judge_metric("entropy", values, published=5.52)
    if "entropy" in change:
        assert entropy["status"] == "no verdict"


def test_zero_spread_gives_no_verdict(rule: ModuleType) -> None:
    # Every sample at exactly 3 nats per token: the residuals are exactly 0.
    values = _values(3.0, 0.0)
    judged = rule.judge_metric("gen_ppl", values, published=61.5)
    assert judged["reason"] == "zero estimated standard error"


def test_no_scored_token_gives_no_verdict(rule: ModuleType) -> None:
    values = {
        "nll_sum": [0.0, 0.0],
        "scored_tokens": [0, 0],
        "entropy": [1.0, 2.0],
        "dropped_tokens": [0, 0],
    }
    judged = rule.judge_metric("gen_ppl", values, published=61.5)
    assert judged["status"] == "no verdict" and judged["reason"] == "no scored token"


def test_the_summary_sentence(rule: ModuleType) -> None:
    statuses = {
        "mdlm/gen_ppl": "consistent",
        "mdlm/entropy": "no verdict",
        "remdm/gen_ppl": "failed",
        "remdm/entropy": "failed",
    }
    assert rule.summary(statuses) == (
        "Of 2 evaluated (row, metric) pairs, 1 are consistent, 0 inconclusive, "
        "0 not reproduced and 1 without a verdict; 2 failed."
    )
    with pytest.raises(ValueError, match="unknown"):
        rule.summary({"x": "fine"})


# The number of samples and the predicted standard errors.


def test_the_predicted_standard_error_scales_with_the_number_of_samples(
    rule: ModuleType,
) -> None:
    values = _values(math.log(61.5), 0.4, count=64)
    pilot = rule.estimate("gen_ppl", values)["relative_standard_error"]
    predicted = rule.predicted_relative_standard_errors(values, 1024)
    assert predicted["gen_ppl"]["relative_standard_error"] == pytest.approx(
        pilot / 4, rel=1e-12
    )
    assert predicted["gen_ppl"]["expected_no_verdict"] == (pilot / 4 > 0.01)


# The registration and the judgement on synthetic records.


def _pilot(rule: ModuleType, **changes: Any) -> dict[str, Any]:
    count = rule.RULE["pilot_samples"]
    runs = {
        run: {
            "status": "completed",
            "seed": rule.pilot_seed(run),
            "sampler": rule.CONFIG["runs"][run]["sampler"],
            "values": rule.normalized(_values(math.log(61.5), 0.3, count)),
        }
        for run in rule.RUNS
    }
    return {
        "runs": runs,
        "batch_size": 8,
        "sequence_length": 1024,
        "precision": "fp32",
        "device": "cuda",
        "checkpoint": dict(rule.CONFIG["checkpoint"]),
        "scoring": json.loads(json.dumps(rule.CONFIG["scoring"])),
        "code_digest": "c" * 64,
        **changes,
    }


def _registration(rule: ModuleType, pilot: dict[str, Any]) -> dict[str, Any]:
    return rule.build_registration(
        pilot, rule.CONFIG, config_sha256="a" * 64, pilot_sha256="b" * 64
    )


def test_the_registration_of_a_pilot(rule: ModuleType) -> None:
    registration = _registration(rule, _pilot(rule))
    entry = registration["runs"]["remdm"]
    assert entry["seed"] == 20263101
    # Fixed by the rule, not by the pilot.
    assert entry["num_samples"] == 2500
    assert "num_samples_reason" not in entry
    assert entry["chunk_sizes"] == [8] * 312 + [4]
    assert entry["predicted"] == rule.normalized(
        rule.predicted_relative_standard_errors(
            _pilot(rule)["runs"]["remdm"]["values"], 2500
        )
    )
    assert entry["sampler"] == rule.CONFIG["runs"]["remdm"]["sampler"]
    assert set(entry["predicted"]) == {"gen_ppl", "entropy"}
    assert registration["scoring"] == rule.CONFIG["scoring"]


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (lambda p: p["runs"]["mdlm"].update(seed=1), "seed"),
        (lambda p: p["runs"]["mdlm"].update(seed=20264000.0), "seed"),
        (lambda p: p["runs"]["mdlm"].update(seed=20262700), "seed"),
        (lambda p: p["runs"]["remdm"]["sampler"].update(eta=0.05), "sampler"),
        (lambda p: p["runs"]["remdm"]["values"]["entropy"].pop(), "entropy"),
        (lambda p: p.update(batch_size=16), "batch size"),
    ],
)
def test_a_pilot_record_against_the_rule_is_refused(
    rule: ModuleType, edit: Any, match: str
) -> None:
    pilot = json.loads(json.dumps(_pilot(rule)))
    edit(pilot)
    with pytest.raises(ValueError, match=match):
        _registration(rule, pilot)


def test_a_pilot_failure_is_registered_failed(rule: ModuleType) -> None:
    pilot = _pilot(rule)
    pilot["runs"]["mdlm"] = {"status": "failed", "error": "OutOfMemoryError"}
    registration = _registration(rule, pilot)
    assert registration["runs"]["mdlm"] == {
        "status": "failed",
        "reason": "failed in the pilot",
        "error": "OutOfMemoryError",
    }
    judged = rule.judge(registration, "r" * 64, {}, {}, {})
    assert judged["statuses"]["mdlm/gen_ppl"] == "failed"
    assert judged["statuses"]["mdlm/entropy"] == "failed"


def _chunks(
    rule: ModuleType, registration: dict[str, Any], run: str, digest: str
) -> dict[int, dict[str, Any]]:
    entry = registration["runs"][run]
    records = {}
    level = math.log(registration["targets"][run]["gen_ppl"])
    for index, size in enumerate(entry["chunk_sizes"]):
        values = _values(level, 0.05, size)
        values["entropy"] = [registration["targets"][run]["entropy"]] * size
        values["entropy"][0] *= 1.001
        records[index] = rule.normalized(
            {
                "registration_sha256": digest,
                "run": run,
                "chunk": index,
                "seed": entry["seed"],
                "chunk_seed": rule.chunk_seed(entry["seed"], index),
                "samples": size,
                "batch_size": registration["batch_size"],
                "sequence_length": registration["sequence_length"],
                "sampler": entry["sampler"],
                "precision": registration["precision"],
                "device": registration["device"],
                "checkpoint": registration["checkpoint"],
                "scoring": registration["scoring"],
                "code_digest": registration["code_digest"],
                "tokens_sha256": rule.tokens_sha256(_chunk_tokens(index, size)),
                "values": values,
            }
        )
    return records


def _chunk_tokens(index: int, size: int, length: int = 1024) -> list[list[int]]:
    return [[(index + 3 * i + j) % 50257 for j in range(length)] for i in range(size)]


def _tokens(
    chunks: dict[str, dict[int, dict[str, Any]]],
) -> dict[str, dict[int, list[list[int]] | None]]:
    """The token files of the chunks, as the run writes them."""
    return {
        run: {i: _chunk_tokens(i, record["samples"]) for i, record in records.items()}
        for run, records in chunks.items()
    }


def test_matching_chunks_are_judged(rule: ModuleType) -> None:
    registration = _registration(rule, _pilot(rule))
    chunks = {run: _chunks(rule, registration, run, "r" * 64) for run in rule.RUNS}
    judged = rule.judge(registration, "r" * 64, chunks, {}, _tokens(chunks))
    for run in rule.RUNS:
        assert judged["runs"][run]["status"] == "completed"
        assert judged["runs"][run]["metrics"]["gen_ppl"]["status"] == "consistent"
        assert judged["runs"][run]["metrics"]["gen_ppl"]["samples"] == 2500
    assert judged["contrast"]["gen_ppl"]["published_difference"] == pytest.approx(-19.0)
    assert judged["contrast"]["entropy"]["published_difference"] == pytest.approx(
        -0.09, abs=1e-12
    )
    assert judged["contrast"]["gen_ppl"]["difference"] == pytest.approx(-19.0, rel=0.01)
    assert judged["summary"].startswith("Of 4 evaluated (row, metric) pairs, 4 are")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("seed", 1),
        ("seed", 20261800.0),
        ("chunk_seed", 5),
        ("samples", 7),
        ("batch_size", 4),
        ("sequence_length", 512),
        ("precision", "bf16"),
        ("device", "cpu"),
        ("checkpoint", {"name": "other"}),
        ("code_digest", "d" * 64),
        ("registration_sha256", "s" * 64),
    ],
)
def test_a_chunk_that_does_not_match_fails_its_run(
    rule: ModuleType, key: str, value: Any
) -> None:
    registration = _registration(rule, _pilot(rule))
    chunks = {run: _chunks(rule, registration, run, "r" * 64) for run in rule.RUNS}
    chunks["mdlm"][3][key] = value
    judged = rule.judge(registration, "r" * 64, chunks, {}, _tokens(chunks))
    assert judged["runs"]["mdlm"]["status"] == "failed"
    assert (
        judged["runs"]["mdlm"]["reason"] == "evidence does not match the registration"
    )
    assert any(key in m for m in judged["runs"]["mdlm"]["mismatches"])
    assert judged["runs"]["remdm"]["status"] == "completed"


@pytest.mark.parametrize(
    "edit",
    [
        lambda r: r["sampler"].update(eta=0.02),
        lambda r: r["sampler"].update(top_p=0.95),
        lambda r: r["sampler"]["time_grid"].update(num_steps=256),
        lambda r: r["scoring"].update(eos_targets="exclude"),
        lambda r: r["scoring"]["scorer"].update(revision="0" * 40),
        lambda r: r["checkpoint"].update(model_sha256="0" * 64),
        lambda r: r["values"]["nll_sum"].pop(),
        lambda r: r["values"]["scored_tokens"].__setitem__(0, 1.5),
        lambda r: r["values"].pop("dropped_tokens"),
    ],
)
def test_other_evidence_fails_its_run(rule: ModuleType, edit: Any) -> None:
    registration = _registration(rule, _pilot(rule))
    chunks = {run: _chunks(rule, registration, run, "r" * 64) for run in rule.RUNS}
    edit(chunks["remdm"][0])
    judged = rule.judge(registration, "r" * 64, chunks, {}, _tokens(chunks))
    assert judged["runs"]["remdm"]["status"] == "failed"
    assert (
        judged["runs"]["remdm"]["reason"] == "evidence does not match the registration"
    )


def test_a_missing_chunk_fails_its_run(rule: ModuleType) -> None:
    registration = _registration(rule, _pilot(rule))
    chunks = {run: _chunks(rule, registration, run, "r" * 64) for run in rule.RUNS}
    del chunks["remdm"][10]
    failure = {"run": "remdm", "registration_sha256": "r" * 64, "error": "RuntimeError"}
    judged = rule.judge(
        registration, "r" * 64, chunks, {"remdm": [failure]}, _tokens(chunks)
    )
    assert judged["runs"]["remdm"] == {
        "status": "failed",
        "reason": "no valid result",
        "missing_chunks": 1,
        "errors": ["RuntimeError"],
    }
    assert judged["contrast"]["gen_ppl"]["difference"] is None


def test_a_chunk_beyond_the_registered_ones_fails_its_run(rule: ModuleType) -> None:
    registration = _registration(rule, _pilot(rule))
    chunks = {run: _chunks(rule, registration, run, "r" * 64) for run in rule.RUNS}
    chunks["mdlm"][79] = dict(chunks["mdlm"][78], chunk=79)
    judged = rule.judge(registration, "r" * 64, chunks, {}, _tokens(chunks))
    assert (
        judged["runs"]["mdlm"]["reason"] == "evidence does not match the registration"
    )


def test_evidence_for_an_unregistered_run_is_refused(rule: ModuleType) -> None:
    registration = _registration(rule, _pilot(rule))
    with pytest.raises(ValueError, match="not registered"):
        rule.judge(registration, "r" * 64, {"sedd": {}}, {}, {})


# The tokens of each chunk.


@pytest.mark.parametrize(
    ("edit", "found"),
    [
        (lambda t: None, "tokens: no tokens file"),
        (lambda t: t[:-1], "tokens: not one row per sample"),
        (lambda t: [t[0][:-1], *t[1:]], "tokens: not 1024 ids per row"),
        (lambda t: [[50257, *t[0][1:]], *t[1:]], "tokens: an id outside [0, 50257)"),
        (lambda t: [[-1, *t[0][1:]], *t[1:]], "tokens: an id outside [0, 50257)"),
        (lambda t: [[1.0, *t[0][1:]], *t[1:]], "tokens: an id outside [0, 50257)"),
        (
            lambda t: [[t[0][0] + 1, *t[0][1:]], *t[1:]],
            "tokens: SHA-256 differs from the record's",
        ),
        (lambda t: "not a list", "tokens: not one row per sample"),
    ],
)
def test_tokens_that_do_not_match_their_record_fail_the_run(
    rule: ModuleType, edit: Any, found: str
) -> None:
    registration = _registration(rule, _pilot(rule))
    chunks = {run: _chunks(rule, registration, run, "r" * 64) for run in rule.RUNS}
    tokens = _tokens(chunks)
    tokens["mdlm"][5] = edit(tokens["mdlm"][5])
    judged = rule.judge(registration, "r" * 64, chunks, {}, tokens)
    assert judged["runs"]["mdlm"]["status"] == "failed"
    assert judged["runs"]["mdlm"]["reason"] == rule.MISMATCH
    assert f"chunk 5: {found}" in judged["runs"]["mdlm"]["mismatches"]
    assert judged["runs"]["remdm"]["status"] == "completed"


def test_the_token_mismatches_of_matching_tokens_are_none(rule: ModuleType) -> None:
    record = {"samples": 2, "tokens_sha256": rule.tokens_sha256(_chunk_tokens(0, 2))}
    assert rule.tokens_mismatches(_chunk_tokens(0, 2), record, 1024, 50257) == []


def test_the_token_hash_is_that_of_int64_bytes(rule: ModuleType) -> None:
    import hashlib

    import numpy as np

    rows = [[0, 1, 50256], [7, 2**40, 3]]
    expected = hashlib.sha256(np.asarray(rows, dtype="<i8").tobytes()).hexdigest()
    assert rule.tokens_sha256(rows) == expected


# The registration binds what config.json fixes.


@pytest.mark.parametrize(
    "edit",
    [
        lambda p: p["checkpoint"].update(repository="someone/mdlm-owt"),
        lambda p: p["checkpoint"].update(revision="0" * 40),
        lambda p: p["checkpoint"].update(file="pytorch_model.bin"),
        lambda p: p["checkpoint"].update(model_sha256="0" * 64),
        lambda p: p["scoring"]["scorer"].update(revision="0" * 40),
        lambda p: p["scoring"].update(eos_targets="exclude"),
        lambda p: p.update(sequence_length=512),
        lambda p: p.update(precision="bf16"),
        lambda p: p.update(device="cpu"),
    ],
)
def test_a_pilot_record_against_the_configuration_is_refused(
    rule: ModuleType, edit: Any
) -> None:
    pilot = json.loads(json.dumps(_pilot(rule)))
    edit(pilot)
    with pytest.raises(ValueError, match="not the configured"):
        _registration(rule, pilot)
