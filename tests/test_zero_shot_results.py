"""The records of the registered zero-shot run. The repository keeps the
judgement and the manifest of the moved records, which must list exactly the
records of one invocation over the registered datasets. With the records
(marker ``experiment_records``): every result matches the committed
registration, the invocation record accounts for every registered dataset,
and the committed judgement is the one recomputed from the results and the
registration. CPU only; no network."""

import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from experiment_records import manifest, records

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "zero_shot"
REGISTERED = EXPERIMENT / "registered"
RESULTS = REGISTERED / "results"
RESULTS_PATH = "registered/results"
ORDER = ["ptb", "wikitext", "lm1b", "lambada", "ag_news", "pubmed", "arxiv"]


@pytest.fixture(scope="module")
def rule() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "zero_shot_rule", EXPERIMENT / "rule.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def registration() -> tuple[dict[str, Any], str]:
    content = (REGISTERED / "registration.json").read_bytes()
    return json.loads(content), hashlib.sha256(content).hexdigest()


def _registered(registration: dict[str, Any]) -> list[str]:
    return [
        name
        for name in ORDER
        if registration["datasets"][name]["status"] == "registered"
    ]


@pytest.fixture(scope="module")
def results(registration: tuple[dict[str, Any], str]) -> dict[str, Any]:
    stored = records(EXPERIMENT, RESULTS_PATH) / RESULTS_PATH
    return {
        name: json.loads((stored / f"{name}.json").read_text())
        for name in _registered(registration[0])
    }


def test_the_repository_keeps_the_judgement_and_the_manifest() -> None:
    names = sorted(path.name for path in RESULTS.iterdir())
    assert names == ["judgement.json", "records-manifest.json"]


def test_the_manifest_lists_the_records_of_one_invocation(
    registration: tuple[dict[str, Any], str],
) -> None:
    registered, _ = registration
    listed = sorted(e["path"] for e in manifest(EXPERIMENT, RESULTS_PATH)["files"])
    expected = [f"{name}.json" for name in _registered(registered)]
    assert listed == sorted(
        f"{RESULTS_PATH}/{name}" for name in [*expected, "invocation-1.json"]
    )


@pytest.mark.experiment_records
def test_the_invocation_record_accounts_for_every_registered_dataset(
    registration: tuple[dict[str, Any], str],
) -> None:
    registered, digest = registration
    stored = records(EXPERIMENT, RESULTS_PATH) / RESULTS_PATH
    invocation = json.loads((stored / "invocation-1.json").read_text())
    assert invocation["registration_sha256"] == digest
    assert invocation["attempted"] == _registered(registered)
    assert invocation["completed"] == _registered(registered)
    assert invocation["raised"] == {}
    assert "interrupted" not in invocation
    assert "setup_failed" not in invocation


@pytest.mark.experiment_records
def test_each_result_matches_the_registration(
    rule: ModuleType,
    registration: tuple[dict[str, Any], str],
    results: dict[str, Any],
) -> None:
    registered, digest = registration
    for name, result in results.items():
        assert rule.result_mismatches(name, result, registered, digest) == []


@pytest.mark.experiment_records
def test_the_committed_judgement_is_recomputed_from_the_results(
    rule: ModuleType,
    registration: tuple[dict[str, Any], str],
    results: dict[str, Any],
) -> None:
    registered, digest = registration
    # No failure records and no notes: the one invocation completed every
    # registered dataset and left no temporary or unreadable file.
    recomputed = {**rule.judge(registered, digest, results, {}), "notes": []}
    stored = json.loads((RESULTS / "judgement.json").read_text())
    assert stored == rule.normalized(recomputed)
