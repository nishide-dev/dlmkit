"""The committed records of the registered ReMDM comparison and of the
descriptive MAUVE measurement of its runs.

The comparison: the chunk records are those of every registered chunk of one
invocation, and the committed judgement is the one recomputed from the
committed chunk records and registration. The tokens files are not
committed (each chunk record names their SHA-256), so the recomputation
leaves out the check of the tokens against those hashes, which the
judgement made when it was written.

The MAUVE measurement: its sample records name this judgement, these chunks
and the pinned registration; the report holds the committed records of its
inputs; the reference blocks are the seeded draw; and the report's summaries
follow from its values per seed. CPU only; no network."""

import hashlib
import importlib.util
import json
import statistics
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
REMDM = EXPERIMENTS / "remdm"
REGISTERED = REMDM / "registered"
RESULTS = REGISTERED / "results"
MAUVE = EXPERIMENTS / "remdm_mauve"
MAUVE_RESULTS = MAUVE / "results"
RUNS = ["mdlm", "remdm"]


def _load(path: Path, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _json(path: Path) -> Any:
    return json.loads(path.read_text())


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def rule() -> ModuleType:
    # Loaded afresh for each test, so that a patched function stays local.
    return _load(REMDM / "rule.py", "remdm_results_rule")


@pytest.fixture(scope="module")
def registration() -> tuple[dict[str, Any], str]:
    content = (REGISTERED / "registration.json").read_bytes()
    return json.loads(content), hashlib.sha256(content).hexdigest()


@pytest.fixture(scope="module")
def chunks() -> dict[str, dict[int, Any]]:
    return {
        run: {
            int(path.stem.removeprefix("chunk-")): _json(path)
            for path in (RESULTS / run).glob("chunk-*.json")
        }
        for run in RUNS
    }


def test_the_committed_files_are_the_records_of_one_invocation(
    registration: tuple[dict[str, Any], str],
) -> None:
    registered, digest = registration
    assert sorted(path.name for path in RESULTS.iterdir()) == sorted(
        ["invocation-1.json", "judgement.json", *RUNS]
    )
    for run in RUNS:
        entry = registered["runs"][run]
        assert entry["status"] == "registered"
        expected = [f"chunk-{i}.json" for i in range(len(entry["chunk_sizes"]))]
        assert sorted(p.name for p in (RESULTS / run).iterdir()) == sorted(expected)
    invocation = _json(RESULTS / "invocation-1.json")
    assert invocation["registration_sha256"] == digest
    assert invocation["attempted"] == RUNS
    assert invocation["completed"] == RUNS
    assert invocation["kept"] == []
    assert invocation["raised"] == {}
    assert invocation["temporaries_ignored"] == []


def test_the_committed_judgement_is_recomputed_from_the_committed_records(
    rule: ModuleType,
    registration: tuple[dict[str, Any], str],
    chunks: dict[str, dict[int, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registered, digest = registration
    # The tokens files are not committed: their check against each record's
    # SHA-256 is the one part of the judgement left out here.
    monkeypatch.setattr(rule, "tokens_mismatches", lambda *args: [])
    # No failure records and no notes: the one invocation completed both
    # runs and left no temporary or unreadable file.
    recomputed = {**rule.judge(registered, digest, chunks, {}, {}), "notes": []}
    stored = _json(RESULTS / "judgement.json")
    assert stored == rule.normalized(recomputed)
    assert stored["statuses"] == {
        f"{run}/{metric}": "not reproduced" for run in RUNS for metric in rule.METRICS
    }


def test_the_sample_records_name_the_committed_judgement_and_chunks(
    rule: ModuleType,
    registration: tuple[dict[str, Any], str],
    chunks: dict[str, dict[int, Any]],
) -> None:
    _, digest = registration
    config = _json(MAUVE / "config.json")
    assert config["samples"]["registration_sha256"] == digest
    judgement_sha256 = _sha256(RESULTS / "judgement.json")
    judgement = _json(RESULTS / "judgement.json")
    records = {run: _json(MAUVE_RESULTS / "samples" / f"{run}.json") for run in RUNS}
    for run, record in records.items():
        assert record["run"] == run
        assert record["registration_sha256"] == digest
        assert record["judgement_sha256"] == judgement_sha256
        assert [c["chunk"] for c in record["chunks"]] == sorted(chunks[run])
        for entry in record["chunks"]:
            stored = chunks[run][entry["chunk"]]
            assert entry["tokens_sha256"] == stored["tokens_sha256"]
            assert entry["samples"] == stored["samples"]
        assert record["points"] == judgement["runs"][run]["num_samples"]
        assert record["truncated_texts"] == judgement["runs"][run]["truncated_texts"]
        assert record["dropped_ids"] == judgement["runs"][run]["dropped_tokens"]
    inputs_sha256 = rule.sha256_json(
        {
            "registration_sha256": digest,
            "judgement_sha256": judgement_sha256,
            "runs": {run: records[run]["chunks"] for run in RUNS},
        }
    )
    assert {record["inputs_sha256"] for record in records.values()} == {inputs_sha256}


def test_the_report_holds_the_committed_input_records() -> None:
    report = _json(MAUVE_RESULTS / "report.json")
    config_sha256 = _sha256(MAUVE / "config.json")
    blocks = _json(MAUVE_RESULTS / "reference" / "blocks.json")
    reference = _json(MAUVE_RESULTS / "reference" / "reference.json")
    samples = {run: _json(MAUVE_RESULTS / "samples" / f"{run}.json") for run in RUNS}
    assert report["config_sha256"] == config_sha256
    for record in [blocks, reference, *samples.values()]:
        assert record["config_sha256"] == config_sha256
    assert report["inputs"]["samples"] == samples
    assert report["inputs"]["reference"]["features"] == reference
    assert report["inputs"]["reference"]["blocks"] == {
        k: v for k, v in blocks.items() if k != "indices"
    }
    assert reference["blocks_record_sha256"] == _sha256(
        MAUVE_RESULTS / "reference" / "blocks.json"
    )
    assert reference["blocks_sha256"] == blocks["blocks_sha256"]


def test_the_reference_blocks_are_the_seeded_draw() -> None:
    run = _load(MAUVE / "run.py", "remdm_results_mauve_run")
    config = _json(MAUVE / "config.json")
    blocks = _json(MAUVE_RESULTS / "reference" / "blocks.json")
    assert blocks["rows"] == config["reference"]["rows"]
    assert blocks["draw_seed"] == config["draw_seed"]
    indices = run.draw_indices(
        blocks["rows"], config["reference"]["blocks"], seed=config["draw_seed"]
    )
    assert blocks["indices"] == indices
    assert blocks["indices_sha256"] == run.sha256_bytes(json.dumps(indices).encode())


def test_the_report_summaries_follow_from_the_values_per_seed() -> None:
    config = _json(MAUVE / "config.json")
    report = _json(MAUVE_RESULTS / "report.json")
    seeds = config["mauve"]["seeds"]
    assert report["seeds"] == seeds
    for run in RUNS:
        entry = report["runs"][run]
        assert entry["available"] is True
        assert entry["published_mauve"] == config["published"][run]["mauve"]
        assert [row["seed"] for row in entry["per_seed"]] == seeds
        assert entry["first_seed"] == entry["per_seed"][0]
        for key in ("mauve", "mauve_star"):
            values = [row[key] for row in entry["per_seed"]]
            assert entry[key]["mean"] == pytest.approx(statistics.fmean(values))
            assert entry[key]["sd"] == pytest.approx(statistics.stdev(values))
    difference = report["difference"]
    first, second = (report["runs"][run]["per_seed"] for run in RUNS)
    for row, a, b in zip(difference["per_seed"], first, second, strict=True):
        assert row["seed"] == a["seed"] == b["seed"]
        for key in ("mauve", "mauve_star"):
            assert row[key] == pytest.approx(b[key] - a[key])
    for key in ("mauve", "mauve_star"):
        values = [row[key] for row in difference["per_seed"]]
        assert difference[key]["mean"] == pytest.approx(statistics.fmean(values))
        assert difference[key]["sd"] == pytest.approx(statistics.stdev(values))
