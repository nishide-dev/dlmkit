"""The records of the registered ReMDM comparison and of the descriptive
MAUVE measurement of its runs.

The repository keeps the registration, the pilot record, the judgement, the
MAUVE report and, per experiment, the manifest of the moved records. From
these alone: the registration is the one recomputed from the pilot record
and config.json (and an altered pilot record or configuration gives another
one, or is refused); the manifests list the records of every registered
chunk of one invocation and the report's input records; the sample records
the report holds name this judgement and the pinned registration; and the
report's summaries follow from its values per seed.

With the records (marker ``experiment_records``): every chunk was drawn
under the pilot's code digest; the invocation record accounts for both runs;
the judgement is the one recomputed from the chunk records and the
registration; the sample records name these chunks; the report holds the
records of its inputs; and the reference blocks are the seeded draw. The
tokens files were never committed (each chunk record names their SHA-256),
so the recomputation leaves out every check of them: that each exists, its
number of rows, the length of each row, the type and range of the ids and
the SHA-256. The judgement made those checks when it was written. CPU only;
no network."""

import hashlib
import importlib.util
import json
import statistics
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from experiment_records import manifest, records

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"
REMDM = EXPERIMENTS / "remdm"
REGISTERED = REMDM / "registered"
RESULTS = REGISTERED / "results"
MAUVE = EXPERIMENTS / "remdm_mauve"
MAUVE_RESULTS = MAUVE / "results"
RESULTS_PATH = "registered/results"
MAUVE_RESULTS_PATH = "results"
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


def _stored() -> Path:
    """The comparison's results directory in the records."""
    return records(REMDM, RESULTS_PATH) / RESULTS_PATH


def _mauve_stored() -> Path:
    """The MAUVE measurement's results directory in the records."""
    return records(MAUVE, MAUVE_RESULTS_PATH) / MAUVE_RESULTS_PATH


@pytest.fixture(scope="module")
def chunks() -> dict[str, dict[int, Any]]:
    return {
        run: {
            int(path.stem.removeprefix("chunk-")): _json(path)
            for path in (_stored() / run).glob("chunk-*.json")
        }
        for run in RUNS
    }


def _recomputed_registration(
    rule: ModuleType, pilot_content: bytes, config_content: bytes
) -> dict[str, Any]:
    """The registration as the guard of ``run`` and ``judge`` recomputes it:
    from the pilot record and config.json and their SHA-256."""
    return rule.build_registration(
        json.loads(pilot_content),
        json.loads(config_content),
        config_sha256=hashlib.sha256(config_content).hexdigest(),
        pilot_sha256=hashlib.sha256(pilot_content).hexdigest(),
    )


def test_the_registration_is_recomputed_from_the_committed_pilot_and_config(
    rule: ModuleType,
    registration: tuple[dict[str, Any], str],
) -> None:
    registered, _ = registration
    pilot_content = (REGISTERED / "pilot.json").read_bytes()
    config_content = (REMDM / "config.json").read_bytes()
    recomputed = _recomputed_registration(rule, pilot_content, config_content)
    assert recomputed == registered
    assert registered["code_digest"] == json.loads(pilot_content)["code_digest"]


@pytest.mark.experiment_records
def test_every_chunk_was_drawn_under_the_pilots_code_digest(
    registration: tuple[dict[str, Any], str],
    chunks: dict[str, dict[int, Any]],
) -> None:
    registered, _ = registration
    digest = registered["code_digest"]
    assert {
        record["code_digest"] for run in RUNS for record in chunks[run].values()
    } == {digest}


@pytest.mark.parametrize(
    "change",
    [
        None,
        "a pilot value",
        "a pilot seed",
        "the pilot's code digest",
        "a configured target",
    ],
)
def test_an_altered_pilot_or_config_gives_another_registration(
    rule: ModuleType, registration: tuple[dict[str, Any], str], change: str | None
) -> None:
    """The content alone, with the committed digests of the pilot record and
    config.json held fixed, so that only the altered data can differ; the
    unaltered content (``None``) gives the committed registration."""
    registered, _ = registration
    pilot = _json(REGISTERED / "pilot.json")
    config = _json(REMDM / "config.json")
    if change == "a pilot value":
        pilot["runs"]["remdm"]["values"]["nll_sum"][0] += 1.0
    elif change == "a pilot seed":
        pilot["runs"]["mdlm"]["seed"] += 1
    elif change == "the pilot's code digest":
        pilot["code_digest"] = "0" * 64
    elif change == "a configured target":
        config["targets"]["mdlm"]["gen_ppl"] = 43.5
    try:
        recomputed = rule.build_registration(
            pilot,
            config,
            config_sha256=registered["config_sha256"],
            pilot_sha256=registered["pilot_sha256"],
        )
    except ValueError:
        assert change == "a pilot seed"  # the rule refuses another seed
        return
    assert (recomputed == registered) is (change is None)


def test_the_registration_binds_the_digests_of_the_pilot_and_config(
    rule: ModuleType, registration: tuple[dict[str, Any], str]
) -> None:
    registered, _ = registration
    pilot_content = (REGISTERED / "pilot.json").read_bytes()
    config_content = (REMDM / "config.json").read_bytes()
    for pilot_bytes, config_bytes in [
        (pilot_content + b"\n", config_content),
        (pilot_content, config_content + b"\n"),
    ]:
        recomputed = _recomputed_registration(rule, pilot_bytes, config_bytes)
        assert recomputed != registered


def test_the_repository_keeps_the_judgements_and_the_manifests() -> None:
    assert sorted(path.name for path in RESULTS.iterdir()) == [
        "judgement.json",
        "records-manifest.json",
    ]
    assert sorted(path.name for path in MAUVE_RESULTS.iterdir()) == [
        "records-manifest.json",
        "report.json",
    ]


def test_the_manifests_list_the_records_of_one_invocation(
    registration: tuple[dict[str, Any], str],
) -> None:
    registered, _ = registration
    expected = [f"{RESULTS_PATH}/invocation-1.json"]
    for run in RUNS:
        entry = registered["runs"][run]
        assert entry["status"] == "registered"
        expected += [
            f"{RESULTS_PATH}/{run}/chunk-{i}.json"
            for i in range(len(entry["chunk_sizes"]))
        ]
    listed = [e["path"] for e in manifest(REMDM, RESULTS_PATH)["files"]]
    assert sorted(listed) == sorted(expected)
    listed = [e["path"] for e in manifest(MAUVE, MAUVE_RESULTS_PATH)["files"]]
    assert sorted(listed) == sorted(
        f"{MAUVE_RESULTS_PATH}/{name}"
        for name in [
            "reference/blocks.json",
            "reference/reference.json",
            *(f"samples/{run}.json" for run in RUNS),
        ]
    )


@pytest.mark.experiment_records
def test_the_invocation_record_accounts_for_both_runs(
    registration: tuple[dict[str, Any], str],
) -> None:
    _, digest = registration
    invocation = _json(_stored() / "invocation-1.json")
    assert invocation["registration_sha256"] == digest
    assert invocation["attempted"] == RUNS
    assert invocation["completed"] == RUNS
    assert invocation["kept"] == []
    assert invocation["raised"] == {}
    assert invocation["temporaries_ignored"] == []


@pytest.mark.experiment_records
def test_the_committed_judgement_is_recomputed_from_the_records(
    rule: ModuleType,
    registration: tuple[dict[str, Any], str],
    chunks: dict[str, dict[int, Any]],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registered, digest = registration
    # The tokens files were never committed: every check of them (existence,
    # rows, row length, id type and range, SHA-256) is left out here.
    monkeypatch.setattr(rule, "tokens_mismatches", lambda *args: [])
    # No failure records and no notes: the one invocation completed both
    # runs and left no temporary or unreadable file.
    recomputed = {**rule.judge(registered, digest, chunks, {}, {}), "notes": []}
    stored = _json(RESULTS / "judgement.json")
    assert stored == rule.normalized(recomputed)
    assert stored["statuses"] == {
        f"{run}/{metric}": "not reproduced" for run in RUNS for metric in rule.METRICS
    }


def test_the_sample_records_in_the_report_name_the_committed_judgement(
    rule: ModuleType,
    registration: tuple[dict[str, Any], str],
) -> None:
    registered, digest = registration
    config = _json(MAUVE / "config.json")
    assert config["samples"]["registration_sha256"] == digest
    judgement_sha256 = _sha256(RESULTS / "judgement.json")
    judgement = _json(RESULTS / "judgement.json")
    samples = _json(MAUVE_RESULTS / "report.json")["inputs"]["samples"]
    for run in RUNS:
        record = samples[run]
        assert record["run"] == run
        assert record["registration_sha256"] == digest
        assert record["judgement_sha256"] == judgement_sha256
        chunk_sizes = registered["runs"][run]["chunk_sizes"]
        assert [c["chunk"] for c in record["chunks"]] == list(range(len(chunk_sizes)))
        assert [c["samples"] for c in record["chunks"]] == chunk_sizes
        assert record["points"] == judgement["runs"][run]["num_samples"]
        assert record["truncated_texts"] == judgement["runs"][run]["truncated_texts"]
        assert record["dropped_ids"] == judgement["runs"][run]["dropped_tokens"]
    inputs_sha256 = rule.sha256_json(
        {
            "registration_sha256": digest,
            "judgement_sha256": judgement_sha256,
            "runs": {run: samples[run]["chunks"] for run in RUNS},
        }
    )
    assert {samples[run]["inputs_sha256"] for run in RUNS} == {inputs_sha256}


@pytest.mark.experiment_records
def test_the_sample_records_name_the_chunks(
    chunks: dict[str, dict[int, Any]],
) -> None:
    for run in RUNS:
        record = _json(_mauve_stored() / "samples" / f"{run}.json")
        assert [c["chunk"] for c in record["chunks"]] == sorted(chunks[run])
        for entry in record["chunks"]:
            stored = chunks[run][entry["chunk"]]
            assert entry["tokens_sha256"] == stored["tokens_sha256"]
            assert entry["samples"] == stored["samples"]


@pytest.mark.experiment_records
def test_the_report_holds_the_input_records() -> None:
    report = _json(MAUVE_RESULTS / "report.json")
    config_sha256 = _sha256(MAUVE / "config.json")
    stored = _mauve_stored()
    blocks = _json(stored / "reference" / "blocks.json")
    reference = _json(stored / "reference" / "reference.json")
    samples = {run: _json(stored / "samples" / f"{run}.json") for run in RUNS}
    assert report["config_sha256"] == config_sha256
    for record in [blocks, reference, *samples.values()]:
        assert record["config_sha256"] == config_sha256
    assert report["inputs"]["samples"] == samples
    assert report["inputs"]["reference"]["features"] == reference
    assert report["inputs"]["reference"]["blocks"] == {
        k: v for k, v in blocks.items() if k != "indices"
    }
    assert reference["blocks_record_sha256"] == _sha256(
        stored / "reference" / "blocks.json"
    )
    assert reference["blocks_sha256"] == blocks["blocks_sha256"]


@pytest.mark.experiment_records
def test_the_reference_blocks_are_the_seeded_draw() -> None:
    run = _load(MAUVE / "run.py", "remdm_results_mauve_run")
    config = _json(MAUVE / "config.json")
    blocks = _json(_mauve_stored() / "reference" / "blocks.json")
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
