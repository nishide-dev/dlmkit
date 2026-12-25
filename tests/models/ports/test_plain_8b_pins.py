"""The pinned digests of the tensors that the publisher-named FLUNG 8B and
Nemotron-Labs-Sigma models ignore (``compare_plain_8b.IGNORED``) are those of
the registered comparisons' reference records.

Apart from ``test_plain_8b_validation.py``, whose tests must all run on the
built wheel: the records are kept outside the repository, and the test that
reads them is skipped without them.
"""

import json
import os
from pathlib import Path
from typing import Any

import pytest

from tests.models.ports import compare_plain_8b as plain

PINS_FILE = Path(__file__).parent / "references" / "plain-8b.ignored-tensors.json"
MANIFESTS = {
    "flung": "flung-8b.records-manifest.json",
    "sigma": "nemotron-labs-sigma-8b-validation.records-manifest.json",
}


def _source(family: str) -> dict[str, Any]:
    """The registered comparison's reference record, as its manifest lists it."""
    manifest = json.loads((PINS_FILE.parent / MANIFESTS[family]).read_text())
    (entry,) = (e for e in manifest["files"] if e["role"] == "reference")
    return entry


@pytest.mark.parametrize("family", plain.FAMILIES)
def test_the_pins_are_those_read_from_the_registered_reference(family: str) -> None:
    kept = json.loads(PINS_FILE.read_text())["families"][family]
    source = _source(family)
    assert kept["source"] == {name: source[name] for name in ("path", "sha256")}
    pins = {
        key: {
            name: {
                "dtype": p.dtype,
                "shape": list(p.shape),
                "bfloat16_sha256": p.sha256,
            }
            for name, p in plain.IGNORED[key].items()
        }
        for key in plain.FAMILIES[family].checkpoints
    }
    assert pins == kept["checkpoints"]


@pytest.mark.experiment_records
@pytest.mark.parametrize("family", plain.FAMILIES)
def test_the_registered_reference_gives_the_pins(family: str) -> None:
    from tests.experiment_records import VARIABLE, mismatches

    source = _source(family)
    base = Path(os.environ[VARIABLE])
    assert mismatches(base, [source]) == []
    reference = json.loads((base / source["path"]).read_text())
    entry = plain.FAMILIES[family]
    for key in entry.checkpoints:
        tensors: Any = entry.reference_tensors(reference, key)
        for name, pin in plain.IGNORED[key].items():
            assert tensors[name] == pin.sha256
