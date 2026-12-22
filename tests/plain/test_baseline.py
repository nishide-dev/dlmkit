"""The current classes on this branch against the baseline recorded at the
pinned commit.

The baseline (``tests/plain/baseline/<commit[:12]>.safetensors`` and
``.json``) holds what ``tests/plain/baseline/record.py`` computed on the
cases of ``cases.py`` with the pinned commit's library. The comparison runs
the same functions here and asks for bitwise equality: a tensor's dtype,
shape and values (``torch.equal``), and the other values exactly (JSON
values, floats included). The expected values come from the record only.

Bitwise agreement holds only in the environment the record was made in, so
a case is compared only when every item of the recorded environment (library
versions, threads, CPU capability, torch's numerical settings) is the same
here; otherwise it is skipped with the items that differ, and such a skip
counts as not run, not as passed.
"""

import hashlib
import json
from functools import cache
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file
from torch import Tensor

from tests.plain.baseline import record

BASELINE_COMMIT = "ff729110814da539b277cd40b29b34ac7b7a974f"
"""The pinned commit whose record the current classes are compared with."""
BASELINE = Path(record.__file__).resolve().parent
RECORD = BASELINE / f"{BASELINE_COMMIT[:12]}.json"
TENSORS = BASELINE / f"{BASELINE_COMMIT[:12]}.safetensors"
PROVENANCE = {
    "commit",
    "record_sha256",
    "cases_sha256",
    "tensors_sha256",
    "date",
    "environment",
}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@cache
def _record() -> dict[str, Any]:
    return json.loads(RECORD.read_text())


@cache
def _tensors() -> dict[str, Tensor]:
    return load_file(TENSORS)


def test_the_record_names_its_commit_and_files() -> None:
    provenance = _record()["provenance"]
    assert set(provenance) == PROVENANCE
    assert provenance["commit"] == BASELINE_COMMIT
    assert provenance["tensors_sha256"] == _sha256(TENSORS)
    assert isinstance(provenance["date"], str) and provenance["date"]


def test_the_record_was_made_by_the_current_procedure() -> None:
    """A change to ``record.py`` or ``cases.py`` needs a new record."""
    provenance = _record()["provenance"]
    assert provenance["record_sha256"] == _sha256(BASELINE / "record.py")
    assert provenance["cases_sha256"] == _sha256(BASELINE / "cases.py")


def test_the_record_holds_every_case_and_tensor() -> None:
    cases = _record()["cases"]
    assert set(cases) == set(record.CASES)
    names = {
        f"{case}/{key}" for case, entry in cases.items() for key in entry["tensors"]
    }
    assert names == set(_tensors())
    for entry in cases.values():
        assert entry["tensors"] or entry["values"]


def test_the_record_holds_the_environment() -> None:
    with record.one_thread():
        here = record.environment()
    recorded = _record()["provenance"]["environment"]
    assert set(recorded) == set(here)
    assert recorded["num_threads"] == 1
    assert all(recorded[name] is not None for name in record.LIBRARIES)


def _differences(recorded: dict[str, Any], here: dict[str, Any]) -> list[str]:
    return [
        f"{name}: recorded {recorded.get(name)!r}, here {here.get(name)!r}"
        for name in sorted(set(recorded) | set(here))
        if recorded.get(name) != here.get(name)
    ]


def test_differences_name_every_differing_item() -> None:
    recorded = {"torch": "2.1", "num_threads": 1, "gone": True}
    here = {"torch": "2.2", "num_threads": 1, "new": 0}
    assert _differences(recorded, here) == [
        "gone: recorded True, here None",
        "new: recorded None, here 0",
        "torch: recorded '2.1', here '2.2'",
    ]


@pytest.mark.parametrize("case", list(record.CASES))
def test_the_current_classes_match_the_baseline(case: str, tmp_path: Path) -> None:
    with record.one_thread():
        here = record.environment()
    differences = _differences(_record()["provenance"]["environment"], here)
    if differences:
        pytest.skip(
            "not run: the environment differs from the recorded one ("
            + "; ".join(differences)
            + ")"
        )
    outputs = record.run(case, tmp_path)
    entry = _record()["cases"][case]
    assert sorted(outputs.tensors) == entry["tensors"]
    tensors = _tensors()
    unequal = [
        key
        for key, value in outputs.tensors.items()
        if not _same(value, tensors[f"{case}/{key}"])
    ]
    assert not unequal, f"tensors that differ from the baseline: {unequal}"
    assert outputs.values == entry["values"]


def _same(actual: Tensor, expected: Tensor) -> bool:
    return (
        actual.dtype == expected.dtype
        and actual.shape == expected.shape
        and torch.equal(actual, expected)
    )
