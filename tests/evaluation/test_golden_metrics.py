"""The metrics, the scorer and the comparison rules give the values that the
earlier implementation (v0.5.0 of an earlier code base, not release 0.5.0 of
this repository) gave for the same inputs.

The values were written by ``tests/golden/generate_evaluation_v0_5_0.py`` in
the earlier implementation's own environment. Tensors are compared under the
golden rule (``tests/golden/README.md``): bitwise with the recorded torch
release and one thread, within the stated tolerance otherwise. Numbers
computed in Python's float64 arithmetic (the t quantiles, the word share) are
compared exactly; numbers derived from tensors follow the tensors' rule.
"""

import math
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

import pytest
import torch

from dlmkit.evaluation import (
    GPT2_LARGE,
    ScorerPin,
    equivalence_verdict,
    frequent_word_share,
    load_scorer,
    perplexity_from_nll,
    reference_word_counts,
    score_texts,
    seed_cluster_interval,
    sequence_unigram_entropy,
    text_words,
    unigram_entropy,
)
from dlmkit.evaluation._student_t import student_t_quantile
from tests.golden import golden
from tests.golden.golden import EvaluationGolden, assert_matches

EosTargets = Literal["exclude", "first"]
FIELDS = ("ids", "nll", "mask", "nll_sum", "count", "lengths", "truncated")


@pytest.fixture
def recorded() -> Iterator[EvaluationGolden]:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield golden.load_evaluation("tiny")
    finally:
        torch.set_num_threads(threads)


def _number(actual: float, expected: float, what: str) -> None:
    assert_matches(
        torch.tensor([actual], dtype=torch.float64),
        torch.tensor([expected], dtype=torch.float64),
        what=what,
    )


def test_the_evaluation_goldens_are_intact() -> None:
    manifest = golden.evaluation_manifest()
    on_disk = {
        path.relative_to(golden.EVALUATION).as_posix()
        for path in golden.EVALUATION.rglob("*")
        if path.is_file() and path.name != "manifest.json"
    }
    assert on_disk == set(manifest["files"])
    for path, digest in manifest["files"].items():
        assert golden.file_sha256(golden.EVALUATION / path) == digest, path
    for family in ("tiny", "gpt2_large"):
        environment = manifest[family]["environment"]
        assert environment["earlier_implementation"] == "v0.5.0"


def _tiny_pin(recorded: EvaluationGolden) -> ScorerPin:
    files = {
        name: (int(e[0]), str(e[1]))
        for name, e in recorded.values["scorer_files"].items()
    }
    return ScorerPin(
        repository="test/tiny-gpt2",
        revision="0123456789abcdef0123456789abcdef01234567",
        files=files,
    )


@pytest.mark.parametrize("eos_targets", ["exclude", "first"])
@pytest.mark.parametrize("max_length", [16, 6])
def test_scores_of_the_tiny_scorer(
    recorded: EvaluationGolden, eos_targets: EosTargets, max_length: int
) -> None:
    scorer = load_scorer(_tiny_pin(recorded), golden.EVALUATION / "scorer")
    scored = score_texts(
        scorer,
        recorded.values["texts"],
        max_length=max_length,
        eos_targets=eos_targets,
    )
    key = f"score/{eos_targets}/{max_length}"
    for field in FIELDS:
        assert_matches(
            getattr(scored, field), recorded.tensors[f"{key}/{field}"], what=field
        )
    rows = scored.count > 0
    for reduction in ("tokens", "samples"):
        value = perplexity_from_nll(scored.nll[rows], scored.mask[rows], reduction)
        _number(
            value.item(), recorded.number(f"{key}/perplexity/{reduction}"), reduction
        )


def test_perplexities(recorded: EvaluationGolden) -> None:
    nll = recorded.tensors["perplexity/nll"]
    mask = recorded.tensors["perplexity/mask"]
    for reduction in ("tokens", "samples"):
        value = perplexity_from_nll(nll, mask, reduction)
        _number(value.item(), recorded.number(f"perplexity/{reduction}"), reduction)


def test_entropies(recorded: EvaluationGolden) -> None:
    tokens = recorded.tensors["entropy/tokens"]
    assert_matches(unigram_entropy(tokens, 12), recorded.tensors["entropy/unigram"])
    assert_matches(
        sequence_unigram_entropy(tokens), recorded.tensors["entropy/sequence"]
    )


def test_frequent_word_share(recorded: EvaluationGolden) -> None:
    counts = reference_word_counts(recorded.values["words/reference"])
    samples = [text_words(s) for s in recorded.values["words/samples"]]
    for min_count, edges in ((2, True), (3, True), (2, False)):
        share = frequent_word_share(
            samples, counts, min_count=min_count, drop_edge_words=edges
        )
        assert share == recorded.number(f"words/share/{min_count}/{edges}")


def test_student_t_quantiles(recorded: EvaluationGolden) -> None:
    for key, value in recorded.values["student_t"].items():
        p, df = key.split("/")
        assert student_t_quantile(float(p), int(df)) == float.fromhex(value), key


@pytest.mark.parametrize("name", ["s12", "s3"])
def test_intervals_and_verdicts(recorded: EvaluationGolden, name: str) -> None:
    interval = seed_cluster_interval(
        recorded.tensors[f"interval/{name}/values"], bootstrap_seed=7
    )
    expected = recorded.values[f"interval/{name}"]
    _number(interval.estimate, float.fromhex(expected["estimate"]), "estimate")
    for field in ("t_interval", "bootstrap_interval"):
        for actual, value in zip(
            getattr(interval, field), expected[field], strict=True
        ):
            _number(actual, float.fromhex(value), field)
    assert interval.num_seeds == expected["num_seeds"]
    assert interval.samples_per_seed == expected["samples_per_seed"]
    for target, margin in ((50.0, 2.6), (60.0, 1.0), (50.5, 0.5)):
        verdict = equivalence_verdict(
            interval,
            target=target,
            margin=margin,
            conditions=["checkpoint identity assumed"],
        )
        record = recorded.values[f"verdict/{name}/{target}/{margin}"]
        assert verdict.verdict == record["verdict"]
        assert verdict.label == record["label"]
        assert list(verdict.reasons) == record["reasons"]


def test_the_protocol_invalid_verdict(recorded: EvaluationGolden) -> None:
    verdict = equivalence_verdict(
        None,
        target=52.0,
        margin=2.6,
        conditions=["reduction inferred"],
        protocol_invalid=["a seed had no scored target"],
    )
    record = recorded.values["verdict/invalid"]
    assert (verdict.verdict, verdict.label) == (record["verdict"], record["label"])


@pytest.mark.scorer_weights
@pytest.mark.parametrize("eos_targets", ["exclude", "first"])
def test_scores_of_the_pinned_gpt2_large(eos_targets: EosTargets) -> None:
    directory = golden.scorer_weights_directory()
    assert directory is not None  # the marker skips otherwise
    recorded = golden.load_evaluation("gpt2_large")
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        scorer = load_scorer(GPT2_LARGE, Path(directory))
        scored = score_texts(
            scorer,
            recorded.values["texts"],
            eos_targets=eos_targets,
        )
    finally:
        torch.set_num_threads(threads)
    for field in FIELDS:
        assert_matches(
            getattr(scored, field),
            recorded.tensors[f"score/{eos_targets}/{field}"],
            what=field,
        )
    assert math.isfinite(float(scored.nll_sum.sum()))
