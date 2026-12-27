"""The manifest of the baseline, ``weighted.json``, and its checks.

The manifest is written and reviewed by hand, independently of the record
files it describes, so that what the comparison requires cannot shrink with
them::

    {
     "commit": "<the pinned commit>",
     "parts": [
      {"name": "<commit[:12]>-<N>", "json_sha256": "...",
       "tensors_sha256": "...", "cases": ["<case>", ...]},
      ...
     ],
     "retired": [
      {"case": "<case>", "reason": "<why>", "replacement": "<case>" or "none"}
     ],
     "parameter_order": {"<family>": ["<parameter>", ...], ...}
    }

A record part is listed with the SHA-256 of its two files and the cases it
holds; the required cases are every listed case that is not retired. A
retirement names its reason and the case that replaces it, or ``"none"``
(the reason then says why nothing replaces it). ``parameter_order`` is the
order in which ``weighted.py`` draws a family's weights. The manifest names no
test: the root ``conftest.py``, which reads it for the strict mode, names the
tests elsewhere that compare with a case, so :func:`load` refuses the key
``comparisons``. ``tests/baseline/test_weighted_baseline.py`` runs the checks
below.
"""

import hashlib
import json
from pathlib import Path
from typing import Any

RETIREMENT_KEYS = {"case", "reason", "replacement"}


def load(directory: Path, name: str) -> dict[str, Any]:
    manifest = json.loads((directory / name).read_text())
    if "comparisons" in manifest:
        raise ValueError(f"{name} cannot list comparisons: nothing requires them")
    return manifest


def listed_cases(manifest: dict[str, Any]) -> list[str]:
    """Every case of every listed part, in order."""
    return [case for part in manifest["parts"] for case in part["cases"]]


def required_cases(manifest: dict[str, Any]) -> list[str]:
    """The listed cases that are not retired."""
    retired = {entry.get("case") for entry in manifest["retired"]}
    return [case for case in listed_cases(manifest) if case not in retired]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def part_problems(directory: Path, manifest: dict[str, Any]) -> list[str]:
    """What differs between the listed parts and the record files: a part
    missing or with other bytes, a record file whose cases or commit differ
    from the listing, a record file of the commit that is not listed, no
    part at all, or a case listed twice."""
    commit = manifest["commit"]
    parts = manifest["parts"]
    problems = [] if parts else ["the manifest lists no record part"]
    for part in parts:
        record = directory / f"{part['name']}.json"
        tensors = record.with_suffix(".safetensors")
        missing = [path.name for path in (record, tensors) if not path.is_file()]
        if missing:
            problems.append(f"{part['name']}: missing {missing}")
            continue
        if _sha256(record) != part["json_sha256"]:
            problems.append(f"{part['name']}: the JSON file differs from its hash")
        if _sha256(tensors) != part["tensors_sha256"]:
            problems.append(f"{part['name']}: the tensors file differs from its hash")
        content = json.loads(record.read_text())
        if content["provenance"]["commit"] != commit:
            problems.append(f"{part['name']}: recorded at another commit")
        if sorted(content["cases"]) != sorted(part["cases"]):
            problems.append(
                f"{part['name']}: holds {sorted(content['cases'])}, the manifest "
                f"lists {sorted(part['cases'])}"
            )
    names = {part["name"] for part in parts}
    for path in sorted(directory.glob(f"{commit[:12]}-*.json")):
        if path.stem not in names:
            problems.append(f"{path.stem}: a record file the manifest does not list")
    cases = listed_cases(manifest)
    if len(cases) != len(set(cases)):
        problems.append("a case is listed in more than one part")
    return problems


def retirement_problems(manifest: dict[str, Any]) -> list[str]:
    """A retirement without a reason, without a replacement (a listed case
    that is not retired, or ``"none"``), of a case that is not listed, with
    other keys, or listed twice."""
    listed = set(listed_cases(manifest))
    retired = [entry.get("case") for entry in manifest["retired"]]
    problems = []
    if len(retired) != len(set(retired)):
        problems.append("a case is retired twice")
    for entry in manifest["retired"]:
        case = entry.get("case")
        if set(entry) != RETIREMENT_KEYS:
            problems.append(f"{case}: a retirement has the keys {sorted(entry)}")
            continue
        if case not in listed:
            problems.append(f"{case}: retired but not listed in a part")
        if not isinstance(entry["reason"], str) or not entry["reason"].strip():
            problems.append(f"{case}: retired without a reason")
        replacement = entry["replacement"]
        if replacement != "none" and (
            replacement not in listed or replacement in retired
        ):
            problems.append(
                f"{case}: the replacement {replacement!r} is not a required case "
                "(name one, or 'none' with the reason)"
            )
    return problems
