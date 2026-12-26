"""The manifest of the baseline, ``baseline.json``, and its checks.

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
     "comparisons": {"<case>": ["tests/<path>.py::<test>[<id>]", ...], ...}
    }

A record part is listed with the SHA-256 of its two files and the cases it
holds; the required cases are every listed case that is not retired. A
retirement names its reason and the case that replaces it, or ``"none"``
(the reason then says why nothing replaces it). ``comparisons``, which may
be left out, lists by case the node ids of tests elsewhere that compare
another code path with the case's records; the strict mode requires those
of the required cases as well. The root ``conftest.py``
reads the same file for the strict mode; ``tests/plain/test_baseline.py``
runs the checks below. The manifest ``weighted.json`` of the second record
set (``weighted.py``) has the same form, with the key ``parameter_order`` and
without ``comparisons``, which :func:`load` refuses there;
``tests/plain/test_weighted_baseline.py`` checks it.
"""

import hashlib
import json
from pathlib import Path
from typing import Any

MANIFEST = "baseline.json"
RETIREMENT_KEYS = {"case", "reason", "replacement"}


def load(directory: Path, name: str = MANIFEST) -> dict[str, Any]:
    manifest = json.loads((directory / name).read_text())
    if name != MANIFEST and "comparisons" in manifest:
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


def _comparison_map(manifest: dict[str, Any]) -> dict[str, list[str]]:
    comparisons = manifest.get("comparisons", {})
    if not isinstance(comparisons, dict) or not all(
        isinstance(ids, list) and all(isinstance(i, str) for i in ids)
        for ids in comparisons.values()
    ):
        raise ValueError("comparisons must map cases to lists of node ids")
    return comparisons


def required_comparisons(manifest: dict[str, Any]) -> list[str]:
    """The node ids listed under ``comparisons`` for the required cases."""
    required = set(required_cases(manifest))
    return [
        node_id
        for case, node_ids in _comparison_map(manifest).items()
        if case in required
        for node_id in node_ids
    ]


def comparison_problems(manifest: dict[str, Any]) -> list[str]:
    """A malformed ``comparisons`` entry: not a map of cases to lists of
    node ids, a case that is not listed, a node id that is not a test under
    ``tests/``, one listed twice, or one of the baseline's own tests (which
    the strict mode requires already)."""
    try:
        comparisons = _comparison_map(manifest)
    except ValueError as error:
        return [str(error)]
    listed = set(listed_cases(manifest))
    problems = []
    seen: set[str] = set()
    for case, node_ids in comparisons.items():
        if case not in listed:
            problems.append(f"{case}: not a listed case")
        for node_id in node_ids:
            path, separator, name = node_id.partition("::")
            if not (separator and name and path.startswith("tests/")):
                problems.append(f"{case}: {node_id!r} is not a test under tests/")
            elif path == "tests/plain/test_baseline.py":
                problems.append(
                    f"{case}: {node_id!r}: the baseline's own tests are required "
                    "already"
                )
            if node_id in seen:
                problems.append(f"{case}: {node_id!r} is listed more than once")
            seen.add(node_id)
    return problems
