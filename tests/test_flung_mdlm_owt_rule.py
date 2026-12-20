"""The rule of the FLUNG / MDLM comparison on OpenWebText: the per-arm
values, the bootstrap intervals, the verdicts and their readings."""

import importlib.util
import json
import math
import random
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "experiments" / "flung_mdlm_owt"
CONFIG = json.loads((HERE / "config.json").read_text())


@pytest.fixture(scope="module")
def rule() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "flung_mdlm_owt_rule", HERE / "rule.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _scores(
    seed: int, count: int, *, nll_per_token: float, entropy: float
) -> dict[str, list[float]]:
    draw = random.Random(seed)
    tokens = [float(draw.randint(200, 260)) for _ in range(count)]
    return {
        "nll_sum": [t * (nll_per_token + draw.gauss(0, 0.3)) for t in tokens],
        "scored_tokens": tokens,
        "entropy": [entropy + draw.gauss(0, 0.1) for _ in range(count)],
    }


def test_the_generative_perplexity_is_token_weighted(rule: ModuleType) -> None:
    # Per sample the NLL per token is 1 and 3; weighted by the token counts
    # 10 and 30 it is 100 / 40 = 2.5, not the unweighted mean 2.
    assert rule.gen_ppl([10.0, 90.0], [10.0, 30.0]) == pytest.approx(math.exp(2.5))
    with pytest.raises(ValueError, match="no scored tokens"):
        rule.gen_ppl([], [])


@pytest.mark.parametrize(
    ("interval", "expected"),
    [
        ((0.7, 0.85), "flung_lower"),
        ((1.2, 1.3), "mdlm_lower"),
        ((0.95, 1.05), "comparable"),
        ((1 / 1.1, 1.1), "comparable"),
        ((0.85, 1.0), "inconclusive"),
        ((0.8, 1.2), "inconclusive"),
    ],
)
def test_the_generative_perplexity_verdict(
    rule: ModuleType, interval: tuple[float, float], expected: str
) -> None:
    assert rule.gen_ppl_verdict(interval, 0.1) == expected


@pytest.mark.parametrize(
    ("interval", "expected"),
    [
        ((0.06, 0.2), "flung_higher"),
        ((-0.2, -0.06), "flung_lower"),
        ((-0.05, 0.05), "comparable"),
        ((-0.02, 0.07), "inconclusive"),
    ],
)
def test_the_entropy_verdict(
    rule: ModuleType, interval: tuple[float, float], expected: str
) -> None:
    assert rule.entropy_verdict(interval, 0.05) == expected


def test_every_pair_of_verdicts_has_a_report(rule: ModuleType) -> None:
    assert rule.reading("flung_lower", "comparable") == (
        "FLUNG has the lower generative perplexity at a comparable entropy"
    )
    assert "not read as better samples" in rule.reading("flung_lower", "flung_lower")
    assert rule.reading("inconclusive", "comparable") == (
        "no reading: generative perplexity inconclusive, entropy comparable"
    )


def test_the_bootstrap_is_seeded(rule: ModuleType) -> None:
    flung = _scores(1, 200, nll_per_token=3.0, entropy=5.0)
    mdlm = _scores(2, 200, nll_per_token=3.0, entropy=5.0)
    first = rule.bootstrap(flung, mdlm, resamples=500, seed=7, confidence=0.95)
    again = rule.bootstrap(flung, mdlm, resamples=500, seed=7, confidence=0.95)
    other = rule.bootstrap(flung, mdlm, resamples=500, seed=8, confidence=0.95)
    assert first == again
    assert first != other


def _quantile(values: list[float], q: float) -> float:
    """Linear interpolation between the order statistics at ``q (n - 1)``."""
    ordered = sorted(values)
    position = q * (len(ordered) - 1)
    below = math.floor(position)
    above = min(below + 1, len(ordered) - 1)
    return ordered[below] + (position - below) * (ordered[above] - ordered[below])


def test_the_bootstrap_matches_a_computation_by_hand(rule: ModuleType) -> None:
    import torch

    flung = {
        "nll_sum": [12.0, 50.0, 7.0],
        "scored_tokens": [4.0, 10.0, 7.0],
        "entropy": [3.0, 4.5, 2.0],
    }
    mdlm = {
        "nll_sum": [30.0, 9.0],
        "scored_tokens": [10.0, 3.0],
        "entropy": [4.0, 3.5],
    }
    resamples, seed, confidence = 5, 7, 0.5
    # The same draws as the rule: one generator, FLUNG's indices first.
    generator = torch.Generator().manual_seed(seed)
    flung_index = torch.randint(0, 3, (resamples, 3), generator=generator).tolist()
    mdlm_index = torch.randint(0, 2, (resamples, 2), generator=generator).tolist()

    def log_ppl(scores: dict[str, list[float]], rows: list[int]) -> float:
        nll = sum(scores["nll_sum"][i] for i in rows)
        return nll / sum(scores["scored_tokens"][i] for i in rows)

    def entropy(scores: dict[str, list[float]], rows: list[int]) -> float:
        return sum(scores["entropy"][i] for i in rows) / len(rows)

    ratios = [
        log_ppl(flung, f) - log_ppl(mdlm, m)
        for f, m in zip(flung_index, mdlm_index, strict=True)
    ]
    differences = [
        entropy(flung, f) - entropy(mdlm, m)
        for f, m in zip(flung_index, mdlm_index, strict=True)
    ]
    intervals = rule.bootstrap(
        flung, mdlm, resamples=resamples, seed=seed, confidence=confidence
    )
    # float64 throughout; a few roundings of values of order 10.
    tolerance = 64 * torch.finfo(torch.float64).eps
    expected_ratio = [math.exp(_quantile(ratios, q)) for q in (0.25, 0.75)]
    expected_entropy = [_quantile(differences, q) for q in (0.25, 0.75)]
    assert intervals["gen_ppl_ratio"] == pytest.approx(expected_ratio, rel=tolerance)
    assert intervals["entropy_difference"] == pytest.approx(
        expected_entropy, rel=tolerance, abs=tolerance
    )
    # The resamples differ, so the oracle is not a constant.
    assert len(set(ratios)) > 1 and len(set(differences)) > 1


def test_the_intervals_cover_the_point_values(rule: ModuleType) -> None:
    flung = _scores(1, 400, nll_per_token=3.0, entropy=5.0)
    mdlm = _scores(2, 400, nll_per_token=3.2, entropy=4.9)
    judged = rule.judge({"flung": flung, "mdlm": mdlm}, CONFIG["rule"], num_samples=400)
    low, high = judged["intervals"]["gen_ppl_ratio"]
    assert low < judged["gen_ppl_ratio"] < high
    low, high = judged["intervals"]["entropy_difference"]
    assert low < judged["entropy_difference"] < high
    # exp(-0.2) = 0.82 is outside the band, and its interval with it.
    assert judged["verdicts"]["gen_ppl"] == "flung_lower"
    assert judged["verdicts"]["entropy"] == "flung_higher"


def test_equal_arms_are_comparable(rule: ModuleType) -> None:
    flung = _scores(1, 1000, nll_per_token=3.0, entropy=5.0)
    mdlm = _scores(2, 1000, nll_per_token=3.0, entropy=5.0)
    judged = rule.judge(
        {"flung": flung, "mdlm": mdlm}, CONFIG["rule"], num_samples=1000
    )
    assert judged["verdicts"] == {"gen_ppl": "comparable", "entropy": "comparable"}
    assert judged["reading"] == "comparable in generative perplexity and entropy"


def test_the_judgement_needs_the_registered_sample_count(rule: ModuleType) -> None:
    scores = _scores(1, 10, nll_per_token=3.0, entropy=5.0)
    with pytest.raises(ValueError, match="10 samples, not 1000"):
        rule.judge({"flung": scores, "mdlm": scores}, CONFIG["rule"], num_samples=1000)


def test_the_registration_fixes_the_constants() -> None:
    assert CONFIG["sampling"]["num_samples"] == 1000
    assert CONFIG["rule"]["gen_ppl_band"] == 0.1
    assert CONFIG["rule"]["entropy_band"] == 0.05
    assert CONFIG["rule"]["confidence"] == 0.95
    assert CONFIG["training"]["probe_margin"] == 0.2
    assert CONFIG["training"]["budget_hours"] == 8
    # The step count, fixed from the timing probe before any training run,
    # is a multiple of the checkpoint interval.
    steps = CONFIG["training"]["max_steps"]
    assert steps == 17000
    assert steps % CONFIG["training"]["checkpoint_every"] == 0
