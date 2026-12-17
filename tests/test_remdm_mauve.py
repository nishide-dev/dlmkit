"""The descriptive MAUVE measurement of the ReMDM comparison's registered
runs: its constants (pinned, the seeds apart from every other comparison's),
the reference blocks (MDLM's packing, a seeded draw without replacement),
the check of the registered runs' tokens files, and the report's arithmetic
without any verdict. Synthetic data and stand-ins on the CPU; the run with
mauve-text is in tests/extras/mauve/. No network."""

import argparse
import hashlib
import importlib.util
import inspect
import json
import math
import shutil
import statistics
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch

from dlmkit.data import tokenize_documents
from dlmkit.evaluation import GPT2_LARGE, mauve_score
from tests import test_remdm_run as remdm_tests
from tests.evaluation.test_tasks import _tiny_scorer

REPOSITORY = Path(__file__).resolve().parents[1]
EXPERIMENTS = REPOSITORY / "experiments"
SCRIPT = EXPERIMENTS / "remdm_mauve" / "run.py"
RUNS = ["mdlm", "remdm"]
# Words of a verdict, which the report must not hold.
VERDICT_WORDS = (
    "consistent",
    "inconclusive",
    "reproduc",
    "agree",
    "verdict",
    "status",
    "within",
    "band",
)


def load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def run() -> ModuleType:
    return load(SCRIPT, "remdm_mauve_run")


def _json(path: Path) -> Any:
    return json.loads(path.read_text())


# --- the constants ------------------------------------------------------------------


def test_the_samples_are_the_registered_runs(run: ModuleType) -> None:
    samples = run.CONFIG["samples"]
    path = REPOSITORY / samples["registration"]
    assert samples["registration"] == "experiments/remdm/registered/registration.json"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest() == samples["registration_sha256"]
    )
    registration = _json(path)
    assert samples["runs"] == RUNS == list(registration["runs"])
    assert all(registration["runs"][r]["num_samples"] == 2500 for r in samples["runs"])
    # The pinned registration loads; another file is refused.
    loaded, digest = run.load_registration(path, samples["registration_sha256"])
    assert loaded == registration and digest == samples["registration_sha256"]
    with pytest.raises(run.RefusedError, match="SHA-256"):
        run.load_registration(path, "0" * 64)


def test_the_published_values_are_table_1_at_t_128(run: ModuleType) -> None:
    published = run.CONFIG["published"]
    assert published["mdlm"] == {"row": "MDLM†", "mauve": 0.015}
    assert published["remdm"] == {"row": "ReMDM†", "mauve": 0.057}
    assert "arXiv:2503.00307v4, Table 1" in published["source"]
    assert "T = 128 of MAUVE" in published["source"]
    remdm = _json(EXPERIMENTS / "remdm" / "config.json")
    # The same rows as the registered comparison's targets.
    assert (
        remdm["targets"]["source"].split(", Table 1")[0]
        == published["source"].split(", Table 1")[0]
    )


def test_the_reference_follows_the_mdlm_validation_rows(run: ModuleType) -> None:
    reference = run.CONFIG["reference"]
    bound = _json(EXPERIMENTS / "mdlm_owt_bound" / "config.json")["data"]
    assert reference["repository"] == bound["repository"] == "Skylion007/openwebtext"
    assert reference["revision"] == bound["revision"]
    assert reference["split"] == "train"
    # The last file of the split; it holds the last 100,000 documents.
    assert reference["file"] == (
        f"{bound['config']}/train-{bound['shards'] - 1:05d}-of-{bound['shards']:05d}"
        ".parquet"
    )
    assert reference["documents"] == bound["validation_documents"] == 100_000
    assert reference["file_rows"] >= reference["documents"]
    assert reference["documents_per_group"] == bound["documents_per_group"]
    assert reference["eos_token_id"] == bound["eos_token_id"] == 50256
    assert reference["block_size"] == bound["sequence_length"] == 1024
    assert reference["rows"] == 110_473
    assert reference["rows_sha256"].startswith("994f8bdc")
    assert reference["rows_sha256"].endswith("2f12")
    assert reference["blocks"] == 5000
    assert len(reference["file_sha256"]) == 64


def test_the_features_mirror_the_registered_scoring(run: ModuleType) -> None:
    features = run.CONFIG["features"]
    remdm = _json(EXPERIMENTS / "remdm" / "config.json")
    assert features["scorer"] == remdm["scoring"]["scorer"]
    assert features["scorer"]["repository"] == GPT2_LARGE.repository
    assert features["scorer"]["revision"] == GPT2_LARGE.revision
    assert features["scorer"]["files"] == {
        name: list(entry) for name, entry in GPT2_LARGE.files.items()
    }
    assert features["decoding"] == remdm["scoring"]["decoding"]
    assert features["max_length"] == remdm["scoring"]["max_length"] == 1024
    assert features["precision"] == remdm["generation"]["precision"] == "fp32"
    assert features["device"] == remdm["generation"]["device"] == "cuda"
    assert features["batch_size"] == 1


def test_the_mauve_parameters_are_the_package_defaults(run: ModuleType) -> None:
    settings = run.CONFIG["mauve"]
    defaults = {
        name: parameter.default
        for name, parameter in inspect.signature(mauve_score).parameters.items()
        if parameter.kind is inspect.Parameter.KEYWORD_ONLY
    }
    assert {key: settings[key] for key in run.MAUVE_KEYS} == {
        key: defaults[key] for key in run.MAUVE_KEYS
    }
    assert set(defaults) == {*run.MAUVE_KEYS, "seed"}
    constant = run.CONFIG["seed_constant"]
    assert settings["seeds"] == [25] + [constant + 10 * i for i in range(1, 5)]
    assert settings["seeds"][0] == defaults["seed"] == 25
    assert run.CONFIG["draw_seed"] == constant + 1


def _family(rule: ModuleType, constant: int, count: int) -> tuple[set[int], int]:
    """The run, pilot and warm-up seeds of the ReMDM rule with ``constant``,
    and the chunk-seed stride (chunk seeds lie in ``[s * S, (s + 1) * S)``)."""
    settings = {**rule.RULE, "seed_constant": constant}
    roots = {rule.registered_seed(r, settings) for r in rule.RUNS}
    roots |= {rule.pilot_seed(r, settings) for r in rule.RUNS}
    roots.add(rule.warmup_seed(settings))
    assert count <= int(settings["chunk_seed_stride"])
    return roots, int(settings["chunk_seed_stride"])


def test_the_seeds_are_apart_from_every_comparisons_seeds(run: ModuleType) -> None:
    remdm_rule = load(EXPERIMENTS / "remdm" / "rule.py", "remdm_rule_seeds")
    zero_shot = load(EXPERIMENTS / "zero_shot" / "rule.py", "zero_shot_rule_seeds")
    seeds = run.CONFIG["mauve"]["seeds"]
    # mauve-text seeds its PCA with seed + 1 and its k-means with seed + 2.
    used = [s + offset for s in seeds for offset in (0, 1, 2)]
    used.append(run.CONFIG["draw_seed"])
    assert len(set(used)) == len(used)
    forbidden: set[int] = set()
    strides = []
    for constant in (20263000, 20261700):
        roots, stride = _family(remdm_rule, constant, 5000)
        forbidden |= roots
        strides += [(root, stride) for root in roots]
    assert remdm_rule.RULE["seed_constant"] == 20263000
    zero = zero_shot.RULE
    assert zero["seed_constant"] == 20261400
    forbidden |= {zero_shot.registered_seed(name) for name in zero_shot.ORDER}
    forbidden |= {
        zero_shot.pilot_seed(name, k)
        for name in zero_shot.ORDER
        for k in zero_shot.pilot_ks()
    }
    forbidden.add(zero_shot.warmup_seed())
    assert not forbidden & set(used)
    for root, stride in strides:
        assert not any(root * stride <= s < (root + 1) * stride for s in used)
    # Every seed of the families lies between 20261213 and 20264001; the
    # measurement's own constant is above them, and 25 below.
    assert max(forbidden) < run.CONFIG["seed_constant"]
    assert min(forbidden) > 27


# --- the reference blocks -----------------------------------------------------------


def _encode(texts: list[str]) -> list[list[int]]:
    """A stand-in tokenizer: each character's code point modulo 50."""
    return [[ord(c) % 50 for c in text] for text in texts]


def _documents(count: int) -> list[str]:
    generator = torch.Generator().manual_seed(3)
    lengths = torch.randint(1, 30, (count,), generator=generator).tolist()
    return [chr(97 + i % 26) * n + "xyz"[: i % 4] for i, n in enumerate(lengths)]


def test_the_draw_is_seeded_uniform_and_without_replacement(run: ModuleType) -> None:
    first = run.draw_indices(1000, 50, seed=20265001)
    assert first == run.draw_indices(1000, 50, seed=20265001)
    assert first == sorted(first) and len(set(first)) == 50
    assert all(0 <= i < 1000 for i in first)
    generator = torch.Generator().manual_seed(20265001)
    assert first == sorted(torch.randperm(1000, generator=generator)[:50].tolist())
    assert first != run.draw_indices(1000, 50, seed=20265002)
    assert run.draw_indices(7, 7, seed=0) == list(range(7))
    for count in (0, 8):
        with pytest.raises(ValueError, match="cannot draw"):
            run.draw_indices(7, count, seed=0)


def test_uniformity_of_the_draw(run: ModuleType) -> None:
    # Each of 20 rows is drawn in 5 of 20 per draw: over 2,000 seeded draws,
    # each count is binomial(2,000, 1/4) (mean 500, SD about 19.4); 6 SD.
    counts = [0] * 20
    for seed in range(2000):
        for i in run.draw_indices(20, 5, seed=seed):
            counts[i] += 1
    sd = math.sqrt(2000 * 0.25 * 0.75)
    assert all(abs(c - 500) <= 6 * sd for c in counts)


def test_the_rows_are_those_of_the_mdlm_validation_rows(run: ModuleType) -> None:
    bound = load(EXPERIMENTS / "mdlm_owt_bound" / "run.py", "mdlm_owt_bound_rows")
    documents = _documents(40)
    ours, counts = run.build_rows(
        documents, _encode, eos=49, block_size=8, documents_per_group=7
    )
    theirs, their_counts = bound.build_rows(
        documents, _encode, eos=49, length=8, documents_per_group=7
    )
    assert torch.equal(ours, theirs) and ours.dtype == torch.int32
    assert counts == their_counts
    # MDLM's framing: <eos> + 6 tokens + <eos>; each group's remainder is
    # dropped, so no row spans two groups.
    assert bool((ours[:, 0] == 49).all()) and bool((ours[:, -1] == 49).all())
    assert run.rows_sha256(ours) == hashlib.sha256(ours.numpy().tobytes()).hexdigest()


def _reference(rows: int, blocks: int, digest: str) -> dict[str, Any]:
    return {
        "rows_sha256": digest,
        "documents": 40,
        "eos_token_id": 49,
        "block_size": 8,
        "documents_per_group": 7,
        "rows": rows,
        "blocks": blocks,
    }


def test_the_reference_blocks_are_the_drawn_rows(run: ModuleType) -> None:
    documents = _documents(40)
    rows, counts = run.build_rows(
        documents, _encode, eos=49, block_size=8, documents_per_group=7
    )
    reference = _reference(counts["rows"], 10, run.rows_sha256(rows))
    blocks, record = run.reference_blocks(documents, _encode, reference, draw_seed=5)
    indices = run.draw_indices(counts["rows"], 10, seed=5)
    assert record["indices"] == indices
    assert blocks == rows[indices].tolist()
    assert record["blocks"] == 10 and record["draw_seed"] == 5
    assert record["rows"] == counts["rows"]
    assert record["rows_sha256"] == run.rows_sha256(rows)
    assert record["blocks_sha256"] == run.rule.tokens_sha256(blocks)
    assert record["documents_sha256"] == run.sha256_texts(documents)
    again, record_again = run.reference_blocks(
        documents, _encode, reference, draw_seed=5
    )
    assert again == blocks and record_again == record
    with pytest.raises(ValueError, match="rows, not"):
        run.reference_blocks(
            documents, _encode, {**reference, "rows": counts["rows"] + 1}, draw_seed=5
        )
    with pytest.raises(ValueError, match="SHA-256"):
        run.reference_blocks(
            documents, _encode, {**reference, "rows_sha256": "0" * 64}, draw_seed=5
        )
    with pytest.raises(ValueError, match="documents, not"):
        run.reference_blocks(documents[1:], _encode, reference, draw_seed=5)


def test_the_documents_are_the_last_of_the_pinned_file(
    run: ModuleType, tmp_path: Path
) -> None:
    path = tmp_path / "train-00079-of-00080.parquet"
    path.write_bytes(b"stand-in bytes of the file")
    texts = [f"document {i}" for i in range(9)]
    reference = {
        "repository": "test/openwebtext",
        "revision": "0" * 40,
        "file": "plain_text/train-00079-of-00080.parquet",
        "file_size": path.stat().st_size,
        "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "file_rows": 9,
        "column": "text",
        "documents": 4,
    }
    fetched: list[tuple[str, str, str]] = []

    def fetch(repository: str, filename: str, revision: str) -> Path:
        fetched.append((repository, filename, revision))
        return path

    def read(found: Path, column: str) -> list[str]:
        assert (found, column) == (path, "text")
        return list(texts)

    assert run.load_documents(reference, fetch=fetch, read=read) == texts[-4:]
    assert fetched == [(reference["repository"], reference["file"], "0" * 40)]
    for key, value, message in (
        ("file_size", 1, "bytes"),
        ("file_sha256", "0" * 64, "SHA-256"),
        ("file_rows", 10, "rows"),
    ):
        with pytest.raises(ValueError, match=message):
            run.load_documents({**reference, key: value}, fetch=fetch, read=read)


# --- the registered runs' tokens ----------------------------------------------------

SEQUENCE = 12
VOCAB = 257
CHUNKS = [4, 4, 2]


def synthetic_registration(directory: Path) -> tuple[dict[str, Any], str]:
    """A registration of the two runs, 10 samples of 12 ids each in chunks
    of 4, written to ``directory`` and returned with its SHA-256."""
    registration = {
        "rule": {"chunk_seed_stride": 1_000_000},
        "batch_size": 4,
        "sequence_length": SEQUENCE,
        "precision": "fp32",
        "device": "cpu",
        "checkpoint": {"name": "tiny"},
        "scoring": {"vocab_size": VOCAB, "max_length": 16},
        "code_digest": "c" * 64,
        "runs": {
            run: {
                "status": "registered",
                "seed": 11 + j,
                "num_samples": sum(CHUNKS),
                "chunk_sizes": CHUNKS,
                "sampler": {"type": run},
            }
            for j, run in enumerate(RUNS)
        },
    }
    path = directory / "registration.json"
    path.write_text(json.dumps(registration, indent=1) + "\n")
    return registration, hashlib.sha256(path.read_bytes()).hexdigest()


def write_run(
    run_module: ModuleType,
    directory: Path,
    run: str,
    registration: dict[str, Any],
    digest: str,
    *,
    offset: int = 0,
) -> list[list[int]]:
    """Chunk records and tokens files of one registered run, as the
    registered run writes them; returns the tokens in chunk order."""
    entry = registration["runs"][run]
    generator = torch.Generator().manual_seed(entry["seed"] + offset)
    rows: list[list[int]] = []
    for index, size in enumerate(entry["chunk_sizes"]):
        tokens = torch.randint(0, VOCAB, (size, SEQUENCE), generator=generator)
        run_module.remdm_run.write_tokens(
            directory / f"chunk-{index}.tokens.json", tokens
        )
        run_module.write_record(
            directory / f"chunk-{index}.json",
            {
                "registration_sha256": digest,
                "run": run,
                "chunk": index,
                "seed": entry["seed"],
                "chunk_seed": entry["seed"] * 1_000_000 + index,
                "samples": size,
                "batch_size": registration["batch_size"],
                "sequence_length": SEQUENCE,
                "sampler": entry["sampler"],
                "precision": "fp32",
                "device": "cpu",
                "checkpoint": registration["checkpoint"],
                "scoring": registration["scoring"],
                "code_digest": registration["code_digest"],
                "tokens_sha256": run_module.rule.tokens_sha256(tokens.tolist()),
                "values": {
                    "nll_sum": [1.0] * size,
                    "scored_tokens": [3] * size,
                    "entropy": [2.0] * size,
                    "dropped_tokens": [0] * size,
                },
            },
        )
        rows += tokens.tolist()
    return rows


def test_the_tokens_of_a_registered_run_are_read_and_bound(
    run: ModuleType, tmp_path: Path
) -> None:
    registration, digest = synthetic_registration(tmp_path)
    loaded, found = run.load_registration(tmp_path / "registration.json", digest)
    assert (loaded, found) == (registration, digest)
    directory = tmp_path / "run" / "mdlm"
    expected = write_run(run, directory, "mdlm", registration, digest)
    rows, files = run.run_tokens(directory, "mdlm", registration, digest)
    assert rows == expected and len(rows) == sum(CHUNKS)
    assert [f["chunk"] for f in files] == [0, 1, 2]
    assert [f["samples"] for f in files] == CHUNKS
    for entry in files:
        path = directory / f"chunk-{entry['chunk']}.tokens.json"
        assert entry["file_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
        record = _json(directory / f"chunk-{entry['chunk']}.json")
        assert entry["tokens_sha256"] == record["tokens_sha256"]


def test_an_altered_tokens_file_is_refused(run: ModuleType, tmp_path: Path) -> None:
    registration, digest = synthetic_registration(tmp_path)
    directory = tmp_path / "run" / "remdm"
    write_run(run, directory, "remdm", registration, digest)
    path = directory / "chunk-1.tokens.json"
    tokens = _json(path)
    tokens[2][5] = (tokens[2][5] + 1) % VOCAB
    path.write_text(json.dumps(tokens) + "\n")
    with pytest.raises(ValueError, match="chunk 1: tokens: SHA-256 differs"):
        run.run_tokens(directory, "remdm", registration, digest)


def test_a_missing_or_foreign_chunk_is_refused(run: ModuleType, tmp_path: Path) -> None:
    registration, digest = synthetic_registration(tmp_path)
    directory = tmp_path / "run" / "mdlm"
    write_run(run, directory, "mdlm", registration, digest)
    (directory / "chunk-2.tokens.json").unlink()
    with pytest.raises(ValueError, match="chunk 2: tokens: no tokens file"):
        run.run_tokens(directory, "mdlm", registration, digest)
    (directory / "chunk-2.json").unlink()
    with pytest.raises(ValueError, match="chunk 2: no readable record"):
        run.run_tokens(directory, "mdlm", registration, digest)
    # Records of another registration are refused.
    other = tmp_path / "other"
    write_run(run, other, "mdlm", registration, "f" * 64)
    with pytest.raises(ValueError, match="registration_sha256"):
        run.run_tokens(other, "mdlm", registration, digest)
    failed = {
        **registration,
        "runs": {**registration["runs"], "mdlm": {"status": "failed"}},
    }
    with pytest.raises(ValueError, match="not a registered run"):
        run.run_tokens(directory, "mdlm", failed, digest)


# --- the report ---------------------------------------------------------------------


@dataclass(frozen=True)
class FakeScore:
    mauve: float
    mauve_star: float
    num_buckets: int = 250
    reference_points: int = 5000
    sample_points: int = 2500
    parameters: dict[str, Any] = field(default_factory=dict)
    versions: dict[str, str] = field(default_factory=lambda: {"mauve-text": "0.4.0"})


@dataclass(frozen=True)
class FakeSeeds:
    seeds: tuple[int, ...]
    scores: tuple[FakeScore, ...]


VALUES = {
    "mdlm": ([0.010, 0.014, 0.016, 0.012, 0.018], [0.02, 0.03, 0.025, 0.02, 0.03]),
    "remdm": ([0.050, 0.060, 0.055, 0.065, 0.045], [0.07, 0.06, 0.08, 0.05, 0.09]),
}


def _over_seeds(calls: list[dict[str, Any]]) -> Any:
    def over_seeds(
        reference: torch.Tensor,
        samples: torch.Tensor,
        *,
        seeds: Sequence[int],
        **kw: Any,
    ) -> FakeSeeds:
        calls.append({"reference": reference, "samples": samples, "seeds": seeds, **kw})
        run = "mdlm" if float(samples[0, 0]) == 0.0 else "remdm"
        mauve, star = VALUES[run]
        return FakeSeeds(
            tuple(seeds),
            tuple(
                FakeScore(m, s, parameters=dict(kw))
                for m, s in zip(mauve, star, strict=True)
            ),
        )

    return over_seeds


def test_the_report_holds_the_spread_and_the_differences(run: ModuleType) -> None:
    calls: list[dict[str, Any]] = []
    reference = torch.ones(6, 3)
    samples = {"mdlm": torch.zeros(4, 3), "remdm": torch.full((4, 3), 2.0)}
    report = run.build_report(run.CONFIG, reference, samples, _over_seeds(calls))
    seeds = run.CONFIG["mauve"]["seeds"]
    assert len(calls) == 2 and all(call["seeds"] == seeds for call in calls)
    assert all(call["reference"] is reference for call in calls)
    assert calls[0]["samples"] is samples["mdlm"]
    assert {k: v for k, v in calls[0].items() if k in run.MAUVE_KEYS} == {
        key: run.CONFIG["mauve"][key] for key in run.MAUVE_KEYS
    }
    for name, (mauve, star) in VALUES.items():
        found = report["runs"][name]
        assert found["available"] is True
        assert found["published_mauve"] == run.CONFIG["published"][name]["mauve"]
        assert found["row"] == run.CONFIG["published"][name]["row"]
        assert found["first_seed"] == {
            "seed": 25,
            "mauve": mauve[0],
            "mauve_star": star[0],
            "num_buckets": 250,
        }
        assert [row["mauve"] for row in found["per_seed"]] == mauve
        assert [row["seed"] for row in found["per_seed"]] == seeds
        assert found["mauve"]["mean"] == pytest.approx(sum(mauve) / 5, abs=1e-15)
        variance = sum((v - sum(mauve) / 5) ** 2 for v in mauve) / 4
        assert found["mauve"]["sd"] == pytest.approx(math.sqrt(variance), abs=1e-15)
        assert found["mauve_star"]["mean"] == pytest.approx(statistics.fmean(star))
        assert found["mauve_star"]["sd"] == pytest.approx(statistics.stdev(star))
        assert (found["reference_points"], found["sample_points"]) == (5000, 2500)
    difference = report["difference"]
    assert difference["of"] == "remdm - mdlm"
    assert difference["published_difference"] == pytest.approx(0.042, abs=1e-12)
    expected = [
        b - a for a, b in zip(VALUES["mdlm"][0], VALUES["remdm"][0], strict=True)
    ]
    assert [row["mauve"] for row in difference["per_seed"]] == expected
    assert [row["seed"] for row in difference["per_seed"]] == seeds
    assert difference["mauve"]["mean"] == pytest.approx(statistics.fmean(expected))
    assert difference["mauve"]["sd"] == pytest.approx(statistics.stdev(expected))
    stars = [b - a for a, b in zip(VALUES["mdlm"][1], VALUES["remdm"][1], strict=True)]
    assert [row["mauve_star"] for row in difference["per_seed"]] == stars
    # The mean of the differences is the difference of the means.
    assert difference["mauve"]["mean"] == pytest.approx(
        report["runs"]["remdm"]["mauve"]["mean"]
        - report["runs"]["mdlm"]["mauve"]["mean"]
    )
    _assert_no_verdict(report)


def _assert_no_verdict(report: dict[str, Any]) -> None:
    text = json.dumps(report).lower()
    found = [word for word in VERDICT_WORDS if word in text]
    assert not found, found


def test_a_run_without_features_is_unavailable(run: ModuleType) -> None:
    report = run.build_report(
        run.CONFIG, torch.ones(6, 3), {"mdlm": torch.zeros(4, 3)}, _over_seeds([])
    )
    assert report["runs"]["mdlm"]["available"] is True
    assert report["runs"]["remdm"] == {
        "row": "ReMDM†",
        "published_mauve": 0.057,
        "available": False,
        "reason": "no sample features",
    }
    assert report["difference"]["available"] is False
    assert "per_seed" not in report["difference"]
    _assert_no_verdict(report)


def test_a_result_with_other_seeds_is_refused(run: ModuleType) -> None:
    def over_seeds(reference: Any, samples: Any, *, seeds: Any, **kw: Any) -> Any:
        return FakeSeeds((1, 2), (FakeScore(0.1, 0.1), FakeScore(0.2, 0.2)))

    with pytest.raises(ValueError, match="one score per seed"):
        run.build_report(
            run.CONFIG, torch.ones(6, 3), {"mdlm": torch.zeros(4, 3)}, over_seeds
        )


def test_features_are_hashed_as_little_endian_float32(
    run: ModuleType, tmp_path: Path
) -> None:
    features = torch.tensor([[1.0, -2.5], [0.25, 3.0]])
    expected = hashlib.sha256(features.numpy().astype("<f4").tobytes()).hexdigest()
    assert run.features_sha256(features) == expected
    assert run.features_sha256(features.double()) == expected
    run.write_tensor(tmp_path / "x.features.pt", features)
    with pytest.raises(FileExistsError):
        run.write_tensor(tmp_path / "x.features.pt", features)
    run.write_record(tmp_path / "x.json", {"features_sha256": expected})
    loaded, record = run.load_features(tmp_path, "x")
    assert torch.equal(loaded, features) and record["features_sha256"] == expected
    (tmp_path / "x.features.pt").unlink()
    run.write_tensor(tmp_path / "x.features.pt", features + 1)
    with pytest.raises(run.RefusedError, match="do not match"):
        run.load_features(tmp_path, "x")


def test_the_documented_constants_are_those_of_the_configuration(
    run: ModuleType,
) -> None:
    page = (
        REPOSITORY / "docs" / "concepts" / "evaluation" / "benchmarks.md"
    ).read_text()
    heading = "### MAUVE of the registered runs (descriptive)"
    assert "=" not in heading
    section = page.split(heading, 1)[1].split("\n### ", 1)[0]
    rows = {
        line.split("|")[1].strip().strip("`"): line.split("|")[2].strip()
        for line in section.splitlines()
        if line.startswith("| `")
    }
    config = run.CONFIG
    reference = config["reference"]
    assert rows == {
        "reference.repository": f"`{reference['repository']}`",
        "reference.revision": f"`{reference['revision']}`",
        "reference.file": f"`{reference['file']}`",
        "reference.documents": f"{reference['documents']:,}",
        "reference.documents_per_group": f"{reference['documents_per_group']:,}",
        "reference.block_size": f"{reference['block_size']:,}",
        "reference.rows": f"{reference['rows']:,}",
        "reference.blocks": f"{reference['blocks']:,}",
        "draw_seed": str(config["draw_seed"]),
        "features.max_length": f"{config['features']['max_length']:,}",
        "features.batch_size": str(config["features"]["batch_size"]),
        "mauve.seeds": ", ".join(str(s) for s in config["mauve"]["seeds"]),
        "mauve.num_buckets": f'`"{config["mauve"]["num_buckets"]}"`',
    }
    # The hashes quoted in the meanings are the pinned ones.
    assert f"`{reference['file_sha256'][:8]}…`" in section
    digest = reference["rows_sha256"]
    assert f"`{digest[:8]}…{digest[-4:]}`" in section
    assert f"{reference['file_rows']:,} rows" in section
    assert f"{reference['file_size']:,} bytes" in section


# --- the commands on a judged registered run ----------------------------------------

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


@dataclass
class Operator:
    """The commands' inputs: a registered ReMDM run made and judged by its
    own tooling (tiny model, tiny scorer, 24 samples per run) in a temporary
    repository, and the measurement's outputs."""

    run: ModuleType
    remdm: Path
    registration: Path
    digest: str
    out: Path

    def args(self, **kw: Any) -> argparse.Namespace:
        return argparse.Namespace(output=str(self.out), **kw)

    def samples(self, which: str = "all") -> None:
        self.run.samples_command(self.args(remdm_outputs=str(self.remdm), run=which))


def operator(
    run: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Operator:
    """The measurement set up as the operator runs it, with the tiny
    stand-in scorer on the CPU in place of GPT-2 Large on a GPU, a stand-in
    dataset file and a working tree that counts as clean."""
    remdm = run.remdm_run
    root = remdm_tests._repository(remdm, tmp_path)
    remdm_tests._run(remdm, root)
    judged = remdm.judge_all(root)
    assert judged.get("finalised") is not False
    registration = root / remdm.REGISTERED_DIRECTORY / "registration.json"
    digest = hashlib.sha256(registration.read_bytes()).hexdigest()
    scorer = _tiny_scorer()
    eos = scorer.eos_id
    generator = torch.Generator().manual_seed(1)
    documents = [
        "".join(
            chr(97 + int(c))
            for c in torch.randint(0, 8, (int(n),), generator=generator)
        )
        for n in torch.randint(2, 20, (60,), generator=generator)
    ]

    def encode(texts: list[str]) -> list[list[int]]:
        return tokenize_documents(scorer.tokenizer, texts)

    rows, counts = run.build_rows(
        documents, encode, eos=eos, block_size=12, documents_per_group=10
    )
    config = json.loads(json.dumps(run.CONFIG))
    config["reference"].update(
        documents=60,
        eos_token_id=eos,
        block_size=12,
        documents_per_group=10,
        rows=counts["rows"],
        rows_sha256=run.rows_sha256(rows),
        blocks=30,
    )
    config["features"].update(max_length=16)
    config["samples"].update(registration=str(registration), registration_sha256=digest)
    monkeypatch.setattr(run, "CONFIG", config)
    monkeypatch.setattr(run, "load_documents", lambda reference: documents)
    monkeypatch.setattr(run, "_pinned_tokenizer", lambda: scorer.tokenizer)
    monkeypatch.setattr(run, "_setup", lambda: (scorer, torch.device("cpu")))
    monkeypatch.setattr(run, "check_clean", lambda: {"commit": "0" * 40, "clean": True})
    return Operator(
        run, root / "outputs" / "remdm", registration, digest, tmp_path / "out"
    )


def _registration(op: Operator) -> tuple[dict[str, Any], str]:
    return json.loads(op.registration.read_text()), op.digest


@needs_git
def test_the_judgement_is_the_recomputed_one(
    run: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    op = operator(run, tmp_path, monkeypatch)
    registration, digest = _registration(op)
    path = op.remdm / "judgement.json"
    genuine = path.read_text()
    judged = run.check_judgement(op.remdm, registration, digest)
    assert {judged["runs"][r]["status"] for r in RUNS} == {"completed"}

    def refused(content: str | None, match: str) -> None:
        if content is None:
            path.unlink(missing_ok=True)
        else:
            path.write_text(content)
        with pytest.raises(run.RefusedError, match=match):
            run.check_judgement(op.remdm, registration, digest)

    refused(None, "no readable judgement")
    refused("not json\n", "no readable judgement")
    refused("[]\n", "no readable judgement")
    refused("{}\n", "not the one recomputed")
    fabricated = json.loads(genuine)
    fabricated["runs"]["mdlm"]["metrics"]["gen_ppl"]["value"] = 1.0
    refused(json.dumps(fabricated), "not the one recomputed")
    # Another registration: every chunk record names the pinned one.
    path.write_text(genuine)
    with pytest.raises(run.RefusedError, match="not the one recomputed"):
        run.check_judgement(op.remdm, registration, "0" * 64)
    # Stale: a tokens file changed after the judgement.
    tokens = op.remdm / "run" / "remdm" / "chunk-2.tokens.json"
    rows = json.loads(tokens.read_text())
    rows[0][0] = (rows[0][0] + 1) % 257
    tokens.write_text(json.dumps(rows) + "\n")
    refused(genuine, "not the one recomputed")


@needs_git
def test_samples_refuse_without_a_genuine_judgement(
    run: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    op = operator(run, tmp_path, monkeypatch)
    (op.remdm / "judgement.json").write_text("{}\n")
    with pytest.raises(run.RefusedError, match="not the one recomputed"):
        op.samples()
    assert not (op.out / "samples").exists()


@needs_git
def test_an_interrupted_step_is_resumed(
    run: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    op = operator(run, tmp_path, monkeypatch)
    directory = op.out / "samples"
    write = run.write_record

    def interrupted(path: Path, value: Any) -> bytes:
        raise KeyboardInterrupt

    # Interrupted between the first run's features and its record.
    monkeypatch.setattr(run, "write_record", interrupted)
    with pytest.raises(KeyboardInterrupt):
        op.samples()
    assert (directory / "mdlm.features.pt").exists()
    assert not (directory / "mdlm.json").exists()
    monkeypatch.setattr(run, "write_record", write)
    # Interrupted after the first run is complete, during the second.
    featurise = run.featurise
    calls: list[int] = []

    def second_fails(*args: Any, **kw: Any) -> Any:
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return featurise(*args, **kw)

    monkeypatch.setattr(run, "featurise", second_fails)
    with pytest.raises(KeyboardInterrupt):
        op.samples()
    first = (directory / "mdlm.json").read_bytes()
    features = (directory / "mdlm.features.pt").read_bytes()
    assert not (directory / "remdm.json").exists()
    monkeypatch.setattr(run, "featurise", featurise)
    # Resumed: the complete run is kept as it is, the other one is made.
    calls.clear()
    counted: list[str] = []

    def counting(scorer: Any, texts: Any, settings: Any) -> Any:
        counted.append("call")
        return featurise(scorer, texts, settings)

    monkeypatch.setattr(run, "featurise", counting)
    op.samples()
    assert counted == ["call"]
    assert (directory / "mdlm.json").read_bytes() == first
    assert (directory / "mdlm.features.pt").read_bytes() == features
    for name in RUNS:
        _, record = run.load_features(directory, name)
        assert record["registration_sha256"] == op.digest
        assert record["points"] == 24
    # Nothing left to do; and a complete record is never replaced.
    op.samples()
    assert counted == ["call"]
    torch.save(torch.zeros(2, 2), directory / "remdm.features.pt")
    with pytest.raises(run.RefusedError, match="do not match"):
        op.samples()


@needs_git
def test_the_reference_is_resumed_and_the_report_needs_both_runs(
    run: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    op = operator(run, tmp_path, monkeypatch)
    directory = op.out / "reference"
    write = run.write_record
    names: list[str] = []

    def interrupted(path: Path, value: Any) -> bytes:
        names.append(path.name)
        if path.name == "reference.json":
            raise KeyboardInterrupt
        return write(path, value)

    monkeypatch.setattr(run, "write_record", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run.reference_command(op.args())
    assert names == ["blocks.json", "reference.json"]
    assert (directory / "reference.features.pt").exists()
    monkeypatch.setattr(run, "write_record", write)
    blocks = (directory / "blocks.json").read_bytes()
    run.reference_command(op.args())
    assert (directory / "blocks.json").read_bytes() == blocks
    features, record = run.load_features(directory, "reference")
    assert record["points"] == 30
    run.reference_command(op.args())
    assert torch.equal(run.load_features(directory, "reference")[0], features)
    op.samples("mdlm")
    with pytest.raises(run.RefusedError, match="no sample features of remdm"):
        run.report_command(op.args())
    assert not (op.out / "report.json").exists()


def _second_judged_run(op: Operator, tmp_path: Path, run: str) -> Path:
    """Another valid judged directory under the same registration: a copy of
    the repository whose ``run`` has one chunk of other tokens (its record
    updated to them), judged again by the ReMDM tooling."""
    remdm = op.run.remdm_run
    root = op.remdm.parents[1]
    other = tmp_path / "other"
    shutil.copytree(root, other, symlinks=True)
    directory = other / "outputs" / "remdm" / "run" / run
    tokens = json.loads((directory / "chunk-0.tokens.json").read_text())
    tokens[0][0] = (tokens[0][0] + 1) % 257
    (directory / "chunk-0.tokens.json").write_text(json.dumps(tokens) + "\n")
    record = json.loads((directory / "chunk-0.json").read_text())
    record["tokens_sha256"] = remdm.rule.tokens_sha256(tokens)
    (directory / "chunk-0.json").write_text(json.dumps(record, indent=1) + "\n")
    (other / "outputs" / "remdm" / "judgement.json").unlink()
    judged = remdm.judge_all(other)
    assert {judged["runs"][r]["status"] for r in RUNS} == {"completed"}
    return other / "outputs" / "remdm"


@needs_git
@pytest.mark.parametrize("changed", RUNS)
def test_a_resume_from_other_judged_inputs_is_refused(
    run: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    op = operator(run, tmp_path, monkeypatch)
    other = _second_judged_run(op, tmp_path, changed)
    directory = op.out / "samples"
    featurise = run.featurise
    calls: list[int] = []

    def second_fails(*args: Any, **kw: Any) -> Any:
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return featurise(*args, **kw)

    monkeypatch.setattr(run, "featurise", second_fails)
    with pytest.raises(KeyboardInterrupt):
        op.samples()
    monkeypatch.setattr(run, "featurise", featurise)
    first = (directory / "mdlm.json").read_bytes()
    # The same command pointed at the other judged directory: whichever run's
    # chunks differ, the judged input differs (the judgement itself may be
    # the same), so the kept MDLM features are refused.
    op.remdm = other
    with pytest.raises(run.RefusedError, match="other inputs"):
        op.samples()
    assert (directory / "mdlm.json").read_bytes() == first
    assert not (directory / "remdm.json").exists()
    assert not (directory / "remdm.features.pt").exists()


@needs_git
@pytest.mark.parametrize("key", ["judgement_sha256", "inputs_sha256"])
def test_the_report_needs_one_judgement_for_both_runs(
    run: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, key: str
) -> None:
    op = operator(run, tmp_path, monkeypatch)
    run.reference_command(op.args())
    op.samples()
    path = op.out / "samples" / "remdm.json"
    record = json.loads(path.read_text())
    record[key] = "0" * 64
    path.write_text(json.dumps(record, indent=1) + "\n")
    with pytest.raises(run.RefusedError, match=key):
        run.report_command(op.args())
    assert not (op.out / "report.json").exists()


@needs_git
def test_a_damaged_blocks_record_is_refused_untouched(
    run: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    op = operator(run, tmp_path, monkeypatch)
    run.blocks_command(op.args())
    directory = op.out / "reference"
    tokens = (directory / "blocks.tokens.json").read_bytes()
    for damaged in (b"{not json", b"[]\n"):
        (directory / "blocks.json").write_bytes(damaged)
        for command in (run.blocks_command, run.reference_command):
            with pytest.raises(run.RefusedError, match=r"blocks\.json exists"):
                command(op.args())
            assert (directory / "blocks.json").read_bytes() == damaged
            assert (directory / "blocks.tokens.json").read_bytes() == tokens
    assert not (directory / "reference.features.pt").exists()


@needs_git
def test_blocks_interrupted_before_their_record_are_built_again(
    run: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    op = operator(run, tmp_path, monkeypatch)
    directory = op.out / "reference"
    write = run.write_record

    def interrupted(path: Path, value: Any) -> bytes:
        raise KeyboardInterrupt

    monkeypatch.setattr(run, "write_record", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run.blocks_command(op.args())
    assert (directory / "blocks.tokens.json").exists()
    assert not (directory / "blocks.json").exists()
    (directory / "blocks.tokens.json").write_text("[[1, 2]]\n")
    monkeypatch.setattr(run, "write_record", write)
    run.reference_command(op.args())
    record = json.loads((directory / "blocks.json").read_text())
    blocks = json.loads((directory / "blocks.tokens.json").read_text())
    assert run.rule.tokens_sha256(blocks) == record["blocks_sha256"]
    assert len(blocks) == 30
    assert run.load_features(directory, "reference")[1]["points"] == 30


@needs_git
@pytest.mark.parametrize("key", ["judgement_sha256", "inputs_sha256"])
@pytest.mark.parametrize("value", [None, "", "not a hash", 7])
def test_the_report_needs_well_formed_input_identities(
    run: ModuleType,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    key: str,
    value: Any,
) -> None:
    op = operator(run, tmp_path, monkeypatch)
    run.reference_command(op.args())
    op.samples()
    # The same malformed identity in both records: equal, still refused.
    for name in RUNS:
        path = op.out / "samples" / f"{name}.json"
        record = json.loads(path.read_text())
        if value is None:
            del record[key]
        else:
            record[key] = value
        path.write_text(json.dumps(record, indent=1) + "\n")
    with pytest.raises(run.RefusedError, match=key):
        run.report_command(op.args())
    assert not (op.out / "report.json").exists()
    # A finished run whose record lacks it is not kept by samples either.
    with pytest.raises(run.RefusedError, match=key):
        op.samples()
