"""The current classes on this branch against the baseline recorded at the
pinned commit.

The baseline is a set of record files, ``tests/plain/baseline/<commit[:12]>-
<part>.safetensors`` and ``.json``, written by ``tests/plain/baseline/
record.py`` with the pinned commit's library; ``baseline.json`` names the
commit the current classes are compared with and the cases retired from the
comparison. A record file is never rewritten: new cases go into a new part
(``record.py`` explains how to add or re-record a case). The comparison runs
the same functions here and asks for bitwise equality: a tensor's dtype,
shape and values (``torch.equal``), and the other values exactly (JSON
values, floats included). The expected values come from the records only.

Each recorded case carries the SHA-256 of its procedure (the source of its
functions in ``record.py`` and ``cases.py``); a case whose procedure changed
since it was recorded fails, while the whole-file hashes in each record
file's provenance are not compared.

Bitwise agreement holds only in the environment a record was made in, so a
case is compared only when every item of its record file's environment
(library versions and torch's build, thread counts, BLAS and parallel
libraries, CPU capability, torch's numerical settings) is the same here;
otherwise it is skipped with the items that differ. Such a skip counts as
not run, not as passed. Where the comparisons are required (the gate of a
stage, and CI when its runner matches the recorded environment), run with
``DLMKIT_BASELINE_STRICT=1``::

    DLMKIT_BASELINE_STRICT=1 CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 \\
        uv run --all-extras pytest -n 24 tests/plain

The root ``conftest.py`` then fails the run when a comparison of a case
that the baseline requires was skipped or did not pass in that run
(deselected, not collected, or failed).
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

BASELINE = Path(record.__file__).resolve().parent
SETTINGS = json.loads((BASELINE / "baseline.json").read_text())
BASELINE_COMMIT: str = SETTINGS["commit"]
"""The pinned commit whose records the current classes are compared with."""
RETIRED_CASES: frozenset[str] = frozenset(SETTINGS["retired_cases"])
"""Recorded cases that are no longer compared (their procedure was replaced
by a case of another name); their entries stay in their record files."""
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


def record_files() -> list[Path]:
    """The record files of the pinned commit, in the order of their parts."""
    paths = BASELINE.glob(f"{BASELINE_COMMIT[:12]}-*.json")
    return sorted(paths, key=lambda path: int(path.stem.rpartition("-")[2]))


@cache
def _file(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


@cache
def _tensors(path: Path) -> dict[str, Tensor]:
    return load_file(path.with_suffix(".safetensors"))


def _holder(case: str) -> Path:
    (path,) = [path for path in record_files() if case in _file(path)["cases"]]
    return path


def test_there_are_record_files_of_consecutive_parts() -> None:
    parts = [int(path.stem.rpartition("-")[2]) for path in record_files()]
    assert parts == list(range(1, len(parts) + 1))


@pytest.mark.parametrize("path", record_files(), ids=lambda path: path.stem)
def test_a_record_file_names_its_commit_and_tensors(path: Path) -> None:
    content = _file(path)
    provenance = content["provenance"]
    assert set(provenance) == PROVENANCE
    assert provenance["commit"] == BASELINE_COMMIT
    assert provenance["tensors_sha256"] == _sha256(path.with_suffix(".safetensors"))
    assert isinstance(provenance["date"], str) and provenance["date"]
    names = {
        f"{case}/{key}"
        for case, entry in content["cases"].items()
        for key in entry["tensors"]
    }
    assert names == set(_tensors(path))
    for entry in content["cases"].values():
        assert set(entry) == {"procedure_sha256", "tensors", "values"}
        assert entry["tensors"] or entry["values"]


def test_every_case_is_recorded_once_and_compared_unless_retired() -> None:
    recorded = [case for path in record_files() for case in _file(path)["cases"]]
    assert len(recorded) == len(set(recorded))
    assert set(recorded) >= RETIRED_CASES
    assert set(record.CASES) == set(recorded) - RETIRED_CASES


@pytest.mark.parametrize("case", list(record.CASES))
def test_the_procedure_of_a_case_is_the_recorded_one(case: str) -> None:
    """A case whose functions changed needs a new recording (``record.py``
    explains how); changes elsewhere in the two files do not."""
    recorded = _file(_holder(case))["cases"][case]["procedure_sha256"]
    assert record.procedure_sha256(case) == recorded


def test_a_procedure_holds_what_its_case_reaches_and_nothing_else() -> None:
    parts = record.procedure_parts("collator")
    assert {"record.collator", "record.one_thread", "record.finish"} <= set(parts)
    assert {"cases.examples", "cases.collator", "cases.PAD"} <= set(parts)
    assert parts["cases.PAD"] == repr(record.cases.PAD)
    assert "record.lightning" not in parts and "record.trainer" not in parts
    shared = record.procedure_parts("trainer")
    assert "record._trainer" in shared and "record.evaluation" not in shared
    assert len({record.procedure_sha256(case) for case in record.CASES}) == len(
        record.CASES
    )


@pytest.mark.parametrize("path", record_files(), ids=lambda path: path.stem)
def test_a_record_file_holds_the_environment(path: Path) -> None:
    with record.one_thread():
        here = record.environment()
    recorded = _file(path)["provenance"]["environment"]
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
    path = _holder(case)
    with record.one_thread():
        here = record.environment()
    differences = _differences(_file(path)["provenance"]["environment"], here)
    if differences:
        pytest.skip(
            "not run: the environment differs from the recorded one ("
            + "; ".join(differences)
            + ")"
        )
    outputs = record.run(case, tmp_path)
    entry = _file(path)["cases"][case]
    assert sorted(outputs.tensors) == entry["tensors"]
    tensors = _tensors(path)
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
