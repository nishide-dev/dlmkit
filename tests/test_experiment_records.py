"""The check of the moved experiment records against their manifest, and
the manifests themselves. CPU only; no network."""

import hashlib
import json
from pathlib import Path

import pytest
from experiment_records import MANIFEST, ROOT, mismatches

CONTENT = b'{"value": 1}\n'
# The comparisons whose records were written after the move and never
# committed to the repository.
NEVER_COMMITTED = {
    "espo_adapters",
    "flung_mdlm_owt",
    "recorded_publisher_outputs",
    "udlm_lm1b_bound",
}
ENTRY = {
    "path": "results/a.json",
    "sha256": hashlib.sha256(CONTENT).hexdigest(),
    "size": len(CONTENT),
}


def _write(base: Path, content: bytes) -> None:
    (base / "results").mkdir()
    (base / "results" / "a.json").write_bytes(content)


def test_a_file_as_listed_passes(tmp_path: Path) -> None:
    _write(tmp_path, CONTENT)
    assert mismatches(tmp_path, [ENTRY]) == []


@pytest.mark.parametrize(
    ("content", "problem"),
    [
        (None, "results/a.json: missing"),
        (CONTENT + b"\n", "results/a.json: 14 bytes, not 13"),
        (b'{"value": 2}\n', "results/a.json: another SHA-256 than the manifest's"),
    ],
)
def test_a_missing_or_altered_file_is_reported(
    tmp_path: Path, content: bytes | None, problem: str
) -> None:
    if content is not None:
        _write(tmp_path, content)
    assert mismatches(tmp_path, [ENTRY]) == [problem]


def test_every_manifest_lists_distinct_files_outside_the_repository() -> None:
    manifests = sorted((ROOT / "experiments").rglob(MANIFEST))
    assert len(manifests) == 10
    for path in manifests:
        record = json.loads(path.read_text())
        # Paths are relative to the experiment's directory.
        experiments = ROOT / "experiments"
        comparison = experiments / path.relative_to(experiments).parts[0]
        paths = [entry["path"] for entry in record["files"]]
        assert paths == sorted(set(paths)), path
        # The commit the records were moved from; for the records never
        # committed here, the commit whose code made them instead.
        key = "code_commit" if comparison.name in NEVER_COMMITTED else "source_commit"
        assert [k for k in ("source_commit", "code_commit") if k in record] == [key]
        assert len(record[key]) == 40, path
        for entry in record["files"]:
            assert set(entry) == {"path", "sha256", "size"}
            assert len(entry["sha256"]) == 64
            assert not (comparison / entry["path"]).exists(), entry["path"]
