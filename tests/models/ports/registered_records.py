"""The records of the publishers' outputs that are kept outside the repository.

The publishers' code gives the same whichever commit of DLMKit drove it, so its
record needs no particular commit: it is identified by its bytes. The manifests
``references/plain-<name>.records-manifest.json`` hold the size and the SHA-256 of
the record each comparison reads. The bytes are read once: those that are checked
are those that are compared with."""

import hashlib
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REFERENCES = Path(__file__).parent / "references"

Identity = dict[str, str | int]


@dataclass(frozen=True)
class Reference:
    record: dict[str, Any]
    identity: Identity


def is_commit(value: object) -> bool:
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{40}", value) is not None


def identity_of(data: bytes) -> Identity:
    return {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}


def registered_reference(name: str) -> Identity:
    """The identity of the publisher's record of the comparison ``name``."""
    path = REFERENCES / f"plain-{name}.records-manifest.json"
    files = json.loads(path.read_text())["files"]
    (entry,) = (file for file in files if file["role"] == "reference")
    return {"sha256": entry["sha256"], "size": entry["size"]}


def record_file(path: Path) -> Path:
    """``path``, or ``reference.json`` in it."""
    return path if path.is_file() else path / "reference.json"


def read_reference(path: Path, tool: Any, tiny: bool) -> Reference:
    """The record at ``path`` (a file, or its directory) for the validation
    module ``tool``. A tiny one, made by the tests, is not registered.

    Raises:
        SystemExit: If there is none, or it is not the registered one.
    """
    path = record_file(path)
    if not path.is_file():
        raise SystemExit(f"no reference record at {path.name}")
    data = path.read_bytes()
    identity = identity_of(data)
    if not tiny and identity != registered_reference(tool.NAME):
        raise SystemExit(
            f"the reference is not the registered record of {tool.NAME}: its size or "
            "SHA-256 is another than the committed manifest's"
        )
    parse: Callable[[bytes, str], dict[str, Any]] = tool.parse_record
    return Reference(parse(data, "reference"), identity)
