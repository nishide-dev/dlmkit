"""The checks of the baseline's manifest, on small record files made here: a
deleted part, a case removed from a record, an unlisted record file and an
unjustified retirement are each reported."""

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from tests.plain.baseline import manifest

COMMIT = "0123456789ab" + "0" * 28


def _write_part(directory: Path, name: str, cases: list[str]) -> dict[str, Any]:
    record = directory / f"{name}.json"
    content = {"provenance": {"commit": COMMIT}, "cases": {case: {} for case in cases}}
    record.write_text(json.dumps(content))
    tensors = record.with_suffix(".safetensors")
    tensors.write_bytes(name.encode())
    return {
        "name": name,
        "json_sha256": hashlib.sha256(record.read_bytes()).hexdigest(),
        "tensors_sha256": hashlib.sha256(tensors.read_bytes()).hexdigest(),
        "cases": cases,
    }


@pytest.fixture
def listed(tmp_path: Path) -> dict[str, Any]:
    return {
        "commit": COMMIT,
        "parts": [
            _write_part(tmp_path, f"{COMMIT[:12]}-1", ["one", "two"]),
            _write_part(tmp_path, f"{COMMIT[:12]}-2", ["three"]),
        ],
        "retired": [{"case": "two", "reason": "renamed", "replacement": "three"}],
    }


def test_intact_records_have_no_problem(tmp_path: Path, listed: dict) -> None:
    assert manifest.part_problems(tmp_path, listed) == []
    assert manifest.retirement_problems(listed) == []
    assert manifest.required_cases(listed) == ["one", "three"]


def test_a_missing_record_part_is_reported(tmp_path: Path, listed: dict) -> None:
    (tmp_path / f"{COMMIT[:12]}-2.json").unlink()
    (tmp_path / f"{COMMIT[:12]}-2.safetensors").unlink()
    problems = manifest.part_problems(tmp_path, listed)
    assert problems == [f"{COMMIT[:12]}-2: missing ['{COMMIT[:12]}-2.json', "
                        f"'{COMMIT[:12]}-2.safetensors']"]  # fmt: skip


def test_an_empty_directory_is_reported(tmp_path: Path, listed: dict) -> None:
    for path in tmp_path.iterdir():
        path.unlink()
    assert len(manifest.part_problems(tmp_path, listed)) == 2
    empty = {**listed, "parts": [], "retired": []}
    assert manifest.part_problems(tmp_path, empty) == [
        "the manifest lists no record part"
    ]


def test_a_case_removed_from_a_record_is_reported(tmp_path: Path, listed: dict) -> None:
    record = tmp_path / f"{COMMIT[:12]}-1.json"
    content = json.loads(record.read_text())
    del content["cases"]["one"]
    record.write_text(json.dumps(content))
    problems = manifest.part_problems(tmp_path, listed)
    assert f"{COMMIT[:12]}-1: the JSON file differs from its hash" in problems
    assert any(
        "holds ['two'], the manifest lists ['one', 'two']" in p for p in problems
    )


def test_a_changed_tensors_file_is_reported(tmp_path: Path, listed: dict) -> None:
    (tmp_path / f"{COMMIT[:12]}-1.safetensors").write_bytes(b"other")
    assert manifest.part_problems(tmp_path, listed) == [
        f"{COMMIT[:12]}-1: the tensors file differs from its hash"
    ]


def test_an_unlisted_record_file_is_reported(tmp_path: Path, listed: dict) -> None:
    _write_part(tmp_path, f"{COMMIT[:12]}-3", ["four"])
    assert manifest.part_problems(tmp_path, listed) == [
        f"{COMMIT[:12]}-3: a record file the manifest does not list"
    ]


@pytest.mark.parametrize(
    ("entry", "problem"),
    [
        ({"case": "two"}, "a retirement has the keys"),
        ({"case": "two", "reason": "", "replacement": "three"}, "without a reason"),
        ({"case": "two", "reason": "x", "replacement": "five"}, "replacement 'five'"),
        ({"case": "two", "reason": "x", "replacement": "two"}, "replacement 'two'"),
        ({"case": "six", "reason": "x", "replacement": "none"}, "not listed"),
    ],
)
def test_an_unjustified_retirement_is_reported(
    listed: dict, entry: dict[str, str], problem: str
) -> None:
    changed = copy.deepcopy(listed)
    changed["retired"] = [entry]
    problems = manifest.retirement_problems(changed)
    assert any(problem in found for found in problems), problems


def test_a_retirement_without_replacement_names_none(listed: dict) -> None:
    changed = copy.deepcopy(listed)
    changed["retired"] = [{"case": "two", "reason": "dropped", "replacement": "none"}]
    assert manifest.retirement_problems(changed) == []
