"""The committed records of the registered zero-shot run: every result
matches the committed registration, the invocation record accounts for every
registered dataset, and the committed judgement is the one recomputed from
the committed results and registration. CPU only; no network."""

import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "zero_shot"
REGISTERED = EXPERIMENT / "registered"
RESULTS = REGISTERED / "results"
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
    return {
        name: json.loads((RESULTS / f"{name}.json").read_text())
        for name in _registered(registration[0])
    }


def test_the_committed_files_are_the_records_of_one_invocation(
    registration: tuple[dict[str, Any], str],
) -> None:
    registered, digest = registration
    names = sorted(path.name for path in RESULTS.iterdir())
    expected = [f"{name}.json" for name in _registered(registered)]
    assert names == sorted([*expected, "invocation-1.json", "judgement.json"])
    invocation = json.loads((RESULTS / "invocation-1.json").read_text())
    assert invocation["registration_sha256"] == digest
    assert invocation["attempted"] == _registered(registered)
    assert invocation["completed"] == _registered(registered)
    assert invocation["raised"] == {}
    assert "interrupted" not in invocation
    assert "setup_failed" not in invocation


def test_each_committed_result_matches_the_registration(
    rule: ModuleType,
    registration: tuple[dict[str, Any], str],
    results: dict[str, Any],
) -> None:
    registered, digest = registration
    for name, result in results.items():
        assert rule.result_mismatches(name, result, registered, digest) == []


def test_the_committed_judgement_is_recomputed_from_the_committed_results(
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
