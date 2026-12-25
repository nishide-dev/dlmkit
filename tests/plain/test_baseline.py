"""The current classes on this branch against the baseline recorded at the
pinned commit.

The baseline is a set of record files, ``tests/plain/baseline/<commit[:12]>-
<part>.safetensors`` and ``.json``, written by ``tests/plain/baseline/
record.py`` with the pinned commit's library. The manifest ``baseline.json``
(``tests/plain/baseline/manifest.py``) names the commit, each record part
with the SHA-256 of its files and its cases, and the retired cases with
their reason and replacement; the required cases come from it, not from the
record files. A record file is never rewritten: new cases go into a new part
(``record.py`` explains how to add or re-record a case). The comparison runs
the same functions here and asks for bitwise equality: a tensor's dtype,
shape and bit patterns (``tests/support/bits.py``: the sign of a zero counts,
and a NaN matches only a NaN with the same payload), and the other values
exactly (JSON values, floats by their bit patterns). The safetensors files
keep each tensor's bytes, so the records are compared as they are. The
expected values come from the records only.

Each recorded case carries the SHA-256 of its procedure (the syntax trees
of its functions in ``record.py`` and ``cases.py``, see
``record.procedure_parts``); a case whose procedure changed
since it was recorded fails, while the whole-file hashes in each record
file's provenance are not compared.

Bitwise agreement holds only in the environment a record was made in, so a
case is compared only when every item of its record file's environment
(library versions and torch's build, thread counts, BLAS and parallel
libraries, CPU capability, torch's numerical settings, a default mixed
precision set for ``Trainer``) is the same here;
otherwise it is skipped with the items that differ. Such a skip counts as
not run, not as passed. Where the comparisons are required (the gate of a
stage, and CI when its runner matches the recorded environment), run with
``DLMKIT_BASELINE_STRICT=1``::

    DLMKIT_BASELINE_STRICT=1 CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 \\
        uv run --all-extras pytest -n 24 tests/plain

The root ``conftest.py`` then fails the run unless every test of this file
that the manifest requires ran and passed: the integrity checks (the parts
against the manifest, the retirements, the set of cases, each part's
provenance and environment, each case's procedure hash) and the comparison
of each required case. A skipped, deselected, uncollected or failed one
fails the run.
"""

import hashlib
import inspect
import json
from functools import cache
from pathlib import Path
from typing import Any

import pytest
from safetensors.torch import load_file
from torch import Tensor

from tests.plain.baseline import manifest, record
from tests.support.bits import bit_differences, same_values

BASELINE = Path(record.__file__).resolve().parent
MANIFEST = manifest.load(BASELINE)
BASELINE_COMMIT: str = MANIFEST["commit"]
"""The pinned commit whose records the current classes are compared with."""
PARTS: list[str] = [part["name"] for part in MANIFEST["parts"]]
"""The record parts that the manifest lists."""
REQUIRED: list[str] = manifest.required_cases(MANIFEST)
"""The cases that the manifest requires to be compared."""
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
def _file(part: str) -> dict[str, Any]:
    return json.loads((BASELINE / f"{part}.json").read_text())


@cache
def _tensors(part: str) -> dict[str, Tensor]:
    return load_file(BASELINE / f"{part}.safetensors")


def _holder(case: str) -> str:
    (part,) = [part["name"] for part in MANIFEST["parts"] if case in part["cases"]]
    return part


# --- the integrity of the records (required by the strict mode) ---------------


def test_the_record_parts_match_the_manifest() -> None:
    assert manifest.part_problems(BASELINE, MANIFEST) == []
    numbers = [int(part.rpartition("-")[2]) for part in PARTS]
    assert numbers == list(range(1, len(PARTS) + 1))
    assert all(part.startswith(BASELINE_COMMIT[:12] + "-") for part in PARTS)


def test_retirements_are_justified() -> None:
    assert manifest.retirement_problems(MANIFEST) == []


def test_every_case_is_recorded_once_and_compared_unless_retired() -> None:
    """The cases of ``record.py`` are exactly the required ones."""
    assert len(REQUIRED) == len(set(REQUIRED))
    assert set(record.CASES) == set(REQUIRED)


@pytest.mark.parametrize("part", PARTS)
def test_a_record_file_names_its_commit_and_tensors(part: str) -> None:
    content = _file(part)
    provenance = content["provenance"]
    assert set(provenance) == PROVENANCE
    assert provenance["commit"] == BASELINE_COMMIT
    assert provenance["tensors_sha256"] == _sha256(BASELINE / f"{part}.safetensors")
    assert isinstance(provenance["date"], str) and provenance["date"]
    names = {
        f"{case}/{key}"
        for case, entry in content["cases"].items()
        for key in entry["tensors"]
    }
    assert names == set(_tensors(part))
    for entry in content["cases"].values():
        assert set(entry) == {"procedure_sha256", "tensors", "values"}
        assert entry["tensors"] or entry["values"]


@pytest.mark.parametrize("case", REQUIRED)
def test_the_procedure_of_a_case_is_the_recorded_one(case: str) -> None:
    """A case whose functions changed needs a new recording (``record.py``
    explains how); changes elsewhere in the two files do not."""
    recorded = _file(_holder(case))["cases"][case]["procedure_sha256"]
    assert record.procedure_sha256(case) == recorded


def test_a_procedure_is_hashed_from_its_syntax_tree() -> None:
    """Docstrings, comments and formatting do not enter the hash; code does."""
    plain = "def f(x):\n    return g(x, 1)\n"
    styled = (
        'def f(x):\n    """What f does."""\n    # a comment\n'
        "    return g(\n        x,\n        1,\n    )\n"
    )
    other = "def f(x):\n    return g(x, 2)\n"
    assert record.normalised(plain) == record.normalised(styled)
    assert record.normalised(plain) != record.normalised(other)
    only_docstring = 'class C:\n    """Doc."""\n'
    assert record.normalised(only_docstring) == record.normalised(
        "class C:\n    pass\n"
    )
    parts = record.procedure_parts("collator")
    assert parts["record.collator"] == record.normalised(
        inspect.getsource(record.collator)
    )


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


@pytest.mark.parametrize("part", PARTS)
def test_a_record_file_holds_the_environment(
    part: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An item only where it is set; the comparisons skip there.
    monkeypatch.delenv(record.MIXED_PRECISION_VARIABLE, raising=False)
    with record.one_thread():
        here = record.environment()
    recorded = _file(part)["provenance"]["environment"]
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


@pytest.mark.parametrize("part", PARTS)
def test_a_default_mixed_precision_is_a_difference(
    part: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``Trainer`` takes its mixed precision from the variable when its
    arguments name none, so the comparisons are not run where it is set; unset
    and ``"no"`` are the same to ``Trainer``."""
    recorded = _file(part)["provenance"]["environment"]
    name = "ACCELERATE_MIXED_PRECISION"

    def differences() -> list[str]:
        with record.one_thread():
            return _differences(recorded, record.environment())

    monkeypatch.delenv(name, raising=False)
    unset = differences()
    monkeypatch.setenv(name, "no")
    assert differences() == unset
    monkeypatch.setenv(name, "bf16")
    assert set(differences()) - set(unset) == {f"{name}: recorded None, here 'bf16'"}


# --- the comparisons ------------------------------------------------------------


@pytest.mark.recorded_environment
@pytest.mark.parametrize("case", REQUIRED)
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
    unequal = {
        key: found
        for key, value in outputs.tensors.items()
        if (found := bit_differences(value, tensors[f"{case}/{key}"])) is not None
    }
    assert not unequal, f"tensors that differ from the baseline: {unequal}"
    assert same_values(outputs.values, entry["values"])
