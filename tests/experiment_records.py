"""The detailed records of the registered comparisons and of the agreement
checks, which are kept outside the repository.

The repository keeps, per comparison, the registration, the judgement (or
the comparison's single-file summaries) and ``records-manifest.json``, which
lists each moved record's path relative to the comparison's directory, its
SHA-256 and its size. Tests marked ``experiment_records`` read the records
themselves; they are skipped unless ``DLMKIT_EXPERIMENT_RECORDS`` names a
directory laid out as the repository (``experiments/<comparison>/...``)
that holds them. Before a test reads them, every file the manifest lists is
checked for its size and SHA-256.
"""

import functools
import hashlib
import json
import os
from pathlib import Path

import pytest

MARKER = "experiment_records"
VARIABLE = "DLMKIT_EXPERIMENT_RECORDS"
ROOT = Path(__file__).resolve().parents[1]
MANIFEST = "records-manifest.json"


def manifest(comparison: Path, results: str) -> dict:
    """The manifest of a comparison's moved records, kept in its results
    directory ``results`` (relative to the comparison's directory)."""
    return json.loads((comparison / results / MANIFEST).read_text())


def mismatches(base: Path, files: list[dict]) -> list[str]:
    """The files of a manifest's list that are missing under ``base`` or
    differ from it in size or SHA-256."""
    found = []
    for entry in files:
        path = base / entry["path"]
        if not path.is_file():
            found.append(f"{entry['path']}: missing")
            continue
        content = path.read_bytes()
        if len(content) != entry["size"]:
            found.append(f"{entry['path']}: {len(content)} bytes, not {entry['size']}")
        elif hashlib.sha256(content).hexdigest() != entry["sha256"]:
            found.append(f"{entry['path']}: another SHA-256 than the manifest's")
    return found


@functools.cache
def records(comparison: Path, results: str) -> Path:
    """The comparison's directory in the records named by
    ``DLMKIT_EXPERIMENT_RECORDS``, after checking every file the manifest
    lists (a missing file, or another size or SHA-256, fails the test)."""
    location = os.environ.get(VARIABLE, "")
    if not location:
        pytest.fail(f"{VARIABLE} is not set; the test needs the marker {MARKER}")
    base = Path(location) / comparison.relative_to(ROOT)
    found = mismatches(base, manifest(comparison, results)["files"])
    if found:
        pytest.fail(f"the records differ from the manifest: {found[:5]}")
    return base
