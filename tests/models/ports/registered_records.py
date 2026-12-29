"""The records of the publishers' outputs that are kept outside the repository.

The publishers' code gives the same whichever commit of DLMKit drove it, so its
record needs no particular commit: it is identified by its bytes. The manifests
``references/plain-<name>.records-manifest.json`` hold the size and the SHA-256 of
the record each comparison reads, and another file is refused."""

import json
import re
from pathlib import Path

from tests.models.ports import diffusion_gemma_validation as common

REFERENCES = Path(__file__).parent / "references"

Identity = dict[str, str | int]


def is_commit(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{40}", value) is not None


def identity_of(path: Path) -> Identity:
    return {"sha256": common.file_sha256(path), "size": path.stat().st_size}


def registered_reference(name: str) -> Identity:
    """The identity of the publisher's record of the comparison ``name``."""
    path = REFERENCES / f"plain-{name}.records-manifest.json"
    files = json.loads(path.read_text())["files"]
    (entry,) = (file for file in files if file["role"] == "reference")
    return {"sha256": entry["sha256"], "size": entry["size"]}


def check_registered_reference(path: Path, name: str) -> Identity:
    """The identity of the record ``path``.

    Raises:
        SystemExit: If it is not the registered one.
    """
    found = identity_of(path)
    if found != registered_reference(name):
        raise SystemExit(
            f"the reference is not the registered record of {name}: its size or "
            "SHA-256 is another than the committed manifest's"
        )
    return found
