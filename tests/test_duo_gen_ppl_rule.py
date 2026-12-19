"""The comparison rule of the Duo generative-perplexity experiment: the
constants and targets, the seeds and chunks, the bands widened by the
pilot's spread, the registration, the verdict with its precision condition
and the judgement. The estimates themselves are the ReMDM rule's (tested
there). CPU only."""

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
from dlmkit.samplers import InterpolatingAncestralSampler, Sampler
from dlmkit.schedules.time_grids import LinearTimeGrid

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "duo_gen_ppl"


@pytest.fixture(scope="module")
def rule() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "duo_gen_ppl_rule", EXPERIMENT / "rule.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _config() -> dict[str, Any]:
    return json.loads((EXPERIMENT / "config.json").read_text())


# The configuration.


def test_both_runs_use_the_registered_ancestral_sampler(rule: ModuleType) -> None:
    expected = InterpolatingAncestralSampler(
        LinearTimeGrid(128, t_end=1e-5), sampling_dtype="float64", final_step="denoise"
    ).to_config()
    config = _config()
    assert rule.RUNS == ("main", "pair")
    assert list(config["runs"]) == list(rule.RUNS)
    for run in rule.RUNS:
        configured = config["runs"][run]["sampler"]
        assert configured == expected
        built = from_config(configured, kind=Sampler)
        assert isinstance(built, Sampler) and built.to_config() == configured
    assert config["runs"]["main"]["precision"] == "publisher_bf16"
    assert config["runs"]["pair"]["precision"] == "fp32"


def test_the_targets_are_table_5_at_t_128() -> None:
    targets = _config()["targets"]
    assert (targets["gen_ppl"], targets["entropy"]) == (80.02, 5.55)
    assert "arXiv:2506.10892v3, Table 5" in targets["source"]


def test_the_scorer_checkpoint_and_decoding_are_pinned() -> None:
    config = _config()
    scoring = config["scoring"]
    assert scoring["scorer"] == {
        "repository": GPT2_LARGE.repository,
        "revision": GPT2_LARGE.revision,
        "files": {name: list(entry) for name, entry in GPT2_LARGE.files.items()},
    }
    assert (scoring["eos_targets"], scoring["reduction"], scoring["truncation"]) == (
        "first",
        "tokens",
        "allow",
    )
    assert (scoring["vocab_size"], scoring["generated_vocab_size"]) == (50257, 50258)
    assert (scoring["special_id"], scoring["special_text"]) == (50257, "[PAD]")
    assert scoring["clean_up_tokenization_spaces"] is True
    assert config["checkpoint"]["name"] == "duo"
    assert config["checkpoint"]["repository"] == "s-sahoo/duo"


def test_the_approved_rule_is_not_provisional() -> None:
    rule = _config()["rule"]
    assert rule["provisional"] is False
    assert "approved by the maintainers on 2026-12-19" in rule["provisional_note"]


def test_the_seeds_are_distinct_from_every_run_and_earlier_constant(
    rule: ModuleType,
) -> None:
    settings = _config()["rule"]
    seeds = [rule.registered_seed(run, settings) for run in rule.RUNS]
    seeds += [rule.pilot_seed(run, settings) for run in rule.RUNS]
    seeds.append(rule.warmup_seed(settings))
    assert seeds == [20268100, 20268200, 20269000, 20269001, 20268999]
    chunks = {
        rule.chunk_seed(seed, index, settings) for seed in seeds for index in range(64)
    }
    assert len(chunks) == len(seeds) * 64
    for earlier in (20261700, 20263000, 20267000):
        assert all(abs(seed - earlier) >= 1000 for seed in seeds)


# The bands.


def _values(
    count: int, *, spread: float = 0.2, entropy_spread: float = 0.02, seed: int = 0
) -> dict[str, list[Any]]:
    """Synthetic per-sample values: about 80 in perplexity and 5.55 in
    entropy, with the given relative spreads."""
    draw = random.Random(seed)
    counts = [draw.randint(900, 1024) for _ in range(count)]
    return {
        "nll_sum": [
            n * math.log(80.0) * (1 + spread * draw.gauss(0, 1)) / 4 + 0.75 * n * 4.38
            for n in counts
        ],
        "scored_tokens": counts,
        "entropy": [5.55 * (1 + entropy_spread * draw.gauss(0, 1)) for _ in counts],
        "dropped_tokens": [0] * count,
    }


def test_the_bands_stay_at_their_floors_for_a_narrow_pilot(rule: ModuleType) -> None:
    config = _config()
    bands = rule.bands(_values(64, spread=0.01, entropy_spread=0.001), config)
    for metric in rule.METRICS:
        settings = config["rule"][metric]
        assert bands[metric]["consistent"] == settings["consistent_floor"]
        assert bands[metric]["inconclusive"] == pytest.approx(
            settings["consistent_floor"] + settings["inconclusive_margin"]
        )
        assert bands[metric]["gate"] == settings["gate"]
        assert bands[metric]["widened"] is False


def test_the_bands_widen_to_the_rounding_and_both_standard_errors(
    rule: ModuleType,
) -> None:
    config = _config()
    values = _values(64, spread=2.0, entropy_spread=0.2)
    bands = rule.bands(values, config)
    settings = config["rule"]
    for metric in rule.METRICS:
        found = rule.estimate(metric, values)
        se = found["relative_standard_error"]
        ours = se * math.sqrt(64 / settings["num_samples"]["main"])
        publisher = se * math.sqrt(64 / settings["published_samples"])
        rounding = settings[metric]["rounding"] / config["targets"][metric]
        expected = rounding + 2.0 * math.hypot(ours, publisher)
        assert expected > settings[metric]["consistent_floor"]
        assert bands[metric]["consistent"] == pytest.approx(expected, rel=1e-12)
        assert bands[metric]["inconclusive"] == pytest.approx(
            expected + settings[metric]["inconclusive_margin"], rel=1e-12
        )
        assert bands[metric]["widened"] is True
        assert bands[metric]["publisher_relative_standard_error"] == pytest.approx(
            publisher
        )


def test_a_pilot_without_a_standard_error_keeps_the_floors(rule: ModuleType) -> None:
    values = _values(64)
    values["entropy"] = ["nan"] * 64
    bands = rule.bands(values, _config())
    assert (
        bands["entropy"]["consistent"]
        == _config()["rule"]["entropy"]["consistent_floor"]
    )
    assert bands["entropy"]["widened"] is None


# The registration.


def _pilot(config: dict[str, Any], **changes: Any) -> dict[str, Any]:
    settings = config["rule"]
    runs = {
        run: {
            "status": "completed",
            "seed": settings["pilot_seed_offsets"][run] + settings["seed_constant"],
            "sampler": config["runs"][run]["sampler"],
            "precision": config["runs"][run]["precision"],
            "samples": settings["pilot_samples"],
            "tokens_sha256": "0" * 64,
            "special_ids": 3,
            "values": _values(settings["pilot_samples"], seed=index),
        }
        for index, run in enumerate(("main", "pair"))
    }
    generation = config["generation"]
    pilot = {
        "runs": runs,
        "batch_size": generation["batch_size"],
        "sequence_length": generation["sequence_length"],
        "device": generation["device"],
        "checkpoint": config["checkpoint"],
        "scoring": config["scoring"],
        "code_digest": "c" * 64,
        "environment": {},
    }
    pilot.update(changes)
    return json.loads(json.dumps(pilot))


def _register(rule: ModuleType, pilot: Any, config: Any) -> dict[str, Any]:
    return rule.build_registration(
        pilot, config, config_sha256="a" * 64, pilot_sha256="b" * 64
    )


def test_the_registration_registers_both_runs_with_their_numbers(
    rule: ModuleType,
) -> None:
    config = _config()
    registration = _register(rule, _pilot(config), config)
    assert registration == _register(rule, _pilot(config), config)
    main, pair = registration["runs"]["main"], registration["runs"]["pair"]
    assert (main["status"], pair["status"]) == ("registered", "registered")
    assert (main["seed"], pair["seed"]) == (20268100, 20268200)
    assert (main["num_samples"], pair["num_samples"]) == (512, 256)
    assert main["chunk_sizes"] == [8] * 64 and pair["chunk_sizes"] == [8] * 32
    assert (main["precision"], pair["precision"]) == ("publisher_bf16", "fp32")
    assert main["pilot_special_ids"] == 3
    assert registration["bands"] == rule.bands(
        _pilot(config)["runs"]["main"]["values"], config
    )
    assert registration["code_digest"] == "c" * 64
    assert set(main["predicted"]) == set(rule.METRICS)


@pytest.mark.parametrize(
    "change",
    [
        {"batch_size": 4},
        {"sequence_length": 512},
        {"device": "cpu"},
        {"checkpoint": {"name": "other"}},
    ],
)
def test_the_registration_refuses_a_pilot_of_other_settings(
    rule: ModuleType, change: dict[str, Any]
) -> None:
    config = _config()
    with pytest.raises(ValueError):
        _register(rule, _pilot(config, **change), config)


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("seed", 1),
        ("precision", "fp32"),
        ("sampler", {"type": "other"}),
        ("values", {"nll_sum": []}),
    ],
)
def test_the_registration_refuses_a_run_of_other_settings(
    rule: ModuleType, key: str, value: Any
) -> None:
    config = _config()
    pilot = _pilot(config)
    pilot["runs"]["main"][key] = value
    with pytest.raises(ValueError):
        _register(rule, pilot, config)


def test_a_failed_pilot_run_is_registered_failed(rule: ModuleType) -> None:
    config = _config()
    pilot = _pilot(config)
    pilot["runs"]["pair"] = {"status": "failed", "error": "OutOfMemoryError"}
    registration = _register(rule, pilot, config)
    assert registration["runs"]["pair"]["status"] == "failed"
    assert registration["runs"]["main"]["status"] == "registered"
    pilot = _pilot(config)
    pilot["runs"]["main"] = {"status": "failed", "error": "OutOfMemoryError"}
    registration = _register(rule, pilot, config)
    assert registration["runs"]["main"]["status"] == "failed"
    # The pair only checks the main run's category: without it, it is not run.
    assert registration["runs"]["pair"]["status"] == "failed"
    assert registration["bands"] is None


# The verdict.


def _bands() -> dict[str, Any]:
    return {
        "gen_ppl": {"gate": 0.015, "consistent": 0.05, "inconclusive": 0.1},
        "entropy": {"gate": 0.002, "consistent": 0.005, "inconclusive": 0.01},
    }


def _scaled(values: dict[str, list[Any]], factor: float) -> dict[str, list[Any]]:
    """``values`` whose perplexity is multiplied by ``factor``."""
    shift = math.log(factor)
    return {
        **values,
        "nll_sum": [
            a + shift * n
            for a, n in zip(values["nll_sum"], values["scored_tokens"], strict=True)
        ],
    }


def _registration(rule: ModuleType) -> dict[str, Any]:
    return {
        "rule": _config()["rule"],
        "targets": {"gen_ppl": 80.0, "entropy": 5.55},
        "bands": _bands(),
    }


def test_the_status_is_the_category_when_both_precisions_agree(
    rule: ModuleType,
) -> None:
    main = _values(512, spread=0.05, entropy_spread=0.001)
    value = rule.estimate("gen_ppl", main)["value"]
    main = _scaled(main, 80.0 * 1.02 / value)
    pair = _scaled(main, 1.01)
    found = rule.verdict("gen_ppl", main, pair, _registration(rule))
    assert found["status"] == rule.CONSISTENT
    assert found["d"] == pytest.approx(0.02)
    assert found["category_main"] == found["category_pair"] == rule.CONSISTENT
    assert found["precision_difference"]["relative"] == pytest.approx(-1 / 101)


def test_the_status_is_inconclusive_when_the_category_depends_on_the_precision(
    rule: ModuleType,
) -> None:
    main = _values(512, spread=0.05, entropy_spread=0.001)
    value = rule.estimate("gen_ppl", main)["value"]
    main = _scaled(main, 80.0 * 1.04 / value)
    pair = _scaled(main, 1.03)
    found = rule.verdict("gen_ppl", main, pair, _registration(rule))
    assert (found["category_main"], found["category_pair"]) == (
        rule.CONSISTENT,
        rule.INCONCLUSIVE,
    )
    assert found["status"] == rule.INCONCLUSIVE
    assert found["reason"] == "the category depends on the precision"


def test_the_boundaries_are_inclusive(rule: ModuleType) -> None:
    bands = _bands()["gen_ppl"]
    assert rule.category(0.05, bands, 1e-9) == rule.CONSISTENT
    assert rule.category(-0.1, bands, 1e-9) == rule.INCONCLUSIVE
    assert rule.category(0.1 + 1e-6, bands, 1e-9) == rule.NOT_REPRODUCED


def test_no_verdict_without_the_gate_or_the_pair(rule: ModuleType) -> None:
    registration = _registration(rule)
    noisy = _values(16, spread=0.5)
    found = rule.verdict("gen_ppl", noisy, noisy, registration)
    assert found["status"] == rule.NO_VERDICT
    assert found["reason"] == "estimated relative standard error above the gate"
    main = _values(512, spread=0.05)
    found = rule.verdict("gen_ppl", main, None, registration)
    assert (found["status"], found["reason"]) == (rule.NO_VERDICT, "no precision pair")
    pair = {**main, "nll_sum": ["nan", *main["nll_sum"][1:]]}
    found = rule.verdict("gen_ppl", main, pair, registration)
    assert (found["status"], found["reason"]) == (rule.NO_VERDICT, "no precision pair")


def test_the_pair_needs_no_gate(rule: ModuleType) -> None:
    main = _values(512, spread=0.05, entropy_spread=0.001)
    pair = _values(16, spread=0.05, entropy_spread=0.01, seed=3)
    assert rule.estimate("entropy", pair)["relative_standard_error"] > 0.002
    found = rule.verdict("entropy", main, pair, _registration(rule))
    assert found["status"] != rule.NO_VERDICT


# The judgement.


def _judgeable(rule: ModuleType) -> tuple[dict[str, Any], Any, Any, Any]:
    """A registration of 16 + 8 samples with matching chunk records."""
    config = _config()
    config["rule"]["num_samples"] = {"main": 16, "pair": 8}
    config["generation"]["sequence_length"] = 4
    registration = _register(rule, _pilot(config, sequence_length=4), config)
    chunks: dict[str, dict[int, Any]] = {}
    tokens: dict[str, dict[int, Any]] = {}
    for run in rule.RUNS:
        entry = registration["runs"][run]
        for index, size in enumerate(entry["chunk_sizes"]):
            rows = [[(index + r) % 50258, 50257, 7, 7] for r in range(size)]
            values = _values(size, spread=0.001, entropy_spread=0.0001, seed=index)
            chunks.setdefault(run, {})[index] = {
                "registration_sha256": "r" * 64,
                "run": run,
                "chunk": index,
                "seed": entry["seed"],
                "chunk_seed": rule.chunk_seed(entry["seed"], index, config["rule"]),
                "samples": size,
                "batch_size": registration["batch_size"],
                "sequence_length": 4,
                "sampler": entry["sampler"],
                "precision": entry["precision"],
                "device": registration["device"],
                "checkpoint": registration["checkpoint"],
                "scoring": registration["scoring"],
                "code_digest": registration["code_digest"],
                "tokens_sha256": rule.tokens_sha256(rows),
                "values": values,
            }
            tokens.setdefault(run, {})[index] = rows
    return registration, chunks, {}, tokens


def test_the_judgement_of_matching_evidence(rule: ModuleType) -> None:
    registration, chunks, failures, tokens = _judgeable(rule)
    judged = rule.judge(registration, "r" * 64, chunks, failures, tokens)
    assert judged["runs"]["main"]["status"] == "completed"
    assert judged["runs"]["pair"]["status"] == "completed"
    assert set(judged["statuses"]) == {"duo/gen_ppl", "duo/entropy"}
    for metric in rule.METRICS:
        assert (
            judged["verdicts"][metric]["status"] == judged["statuses"][f"duo/{metric}"]
        )
    assert judged["summary"].startswith("Of 2 evaluated (row, metric) pairs")


def test_evidence_that_does_not_match_fails_the_run(rule: ModuleType) -> None:
    registration, chunks, failures, tokens = _judgeable(rule)
    chunks["main"][1]["precision"] = "fp32"
    tokens["pair"][0][0][0] = 50258
    judged = rule.judge(registration, "r" * 64, chunks, failures, tokens)
    assert judged["runs"]["main"]["status"] == rule.FAILED
    assert any("precision" in m for m in judged["runs"]["main"]["mismatches"])
    assert judged["runs"]["pair"]["status"] == rule.FAILED
    assert judged["statuses"] == {
        "duo/gen_ppl": rule.FAILED,
        "duo/entropy": rule.FAILED,
    }


def test_a_failed_pair_leaves_the_main_run_without_a_verdict(
    rule: ModuleType,
) -> None:
    registration, chunks, failures, tokens = _judgeable(rule)
    del chunks["pair"][0]
    judged = rule.judge(registration, "r" * 64, chunks, failures, tokens)
    assert judged["runs"]["pair"]["status"] == rule.FAILED
    assert judged["runs"]["pair"]["reason"] == "no valid result"
    for metric in rule.METRICS:
        assert judged["verdicts"][metric]["status"] == rule.NO_VERDICT
        assert judged["verdicts"][metric]["reason"] == "no precision pair"


def test_evidence_for_an_unregistered_run_is_refused(rule: ModuleType) -> None:
    registration, chunks, failures, tokens = _judgeable(rule)
    with pytest.raises(ValueError, match="not registered"):
        rule.judge(registration, "r" * 64, {**chunks, "other": {}}, failures, tokens)
