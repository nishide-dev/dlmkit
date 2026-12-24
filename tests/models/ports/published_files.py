"""The digests of the published files that the plain entrances of Dream and
Nemotron-Labs-Diffusion read, and the check of a local copy against them.

``references/published-files.json`` lists, for each checkpoint, its
repository, its pinned revision and, for every file of
:data:`FILE_PATTERNS` that the Hub's file listing of that revision has, the
file's size and the digest the listing gives: the SHA-256 for a file stored
with Git LFS, the git blob SHA-1 for the others.

:func:`check_published_files` hashes a local copy against that list, so a
plain directory (one that is not a snapshot of a Hub cache, where nothing
names the files' digests) can be used: what it establishes is that each
listed file has the content the listing gave for the pinned revision. It
does not look at files outside the patterns (the publisher's code among
them), which the entrances never read.
"""

import json
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

from tests.models.ports.weights_identity import CacheIntegrity, _digests

LISTING = Path(__file__).parent / "references" / "published-files.json"
# What the entrances and the libraries under them read of a checkpoint: the
# configurations, the weights and the tokenizer's files.
FILE_PATTERNS = (
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "model.safetensors.index.json",
    "model-*-of-*.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "chat_template.json",
)


def published_files() -> dict[str, dict[str, Any]]:
    """The listing, by checkpoint name: ``repository``, ``revision`` and
    ``files`` (each with ``algorithm``, ``digest`` and ``size``)."""
    return json.loads(LISTING.read_text())


def check_published_files(
    directory: Path,
    listed: dict[str, dict[str, Any]],
    known: dict[str, dict[str, Any]] | None = None,
) -> CacheIntegrity:
    """Check that ``directory`` holds every file of ``listed`` with its size
    and digest, and no other file of :data:`FILE_PATTERNS` (one the
    libraries would read although the revision does not have it). The
    reasons name listed files only, and no path.

    Args:
        directory: The local copy.
        listed: The published files, by name.
        known: The files already hashed by
            :func:`~tests.models.ports.weights_identity.check_cache_integrity`,
            which are then not read again.
    """
    present = {entry.name for entry in directory.iterdir() if entry.is_file()}
    absent = sorted(set(listed) - present)
    if absent:
        return CacheIntegrity(False, f"absent: {', '.join(absent)}")
    extra = {
        name
        for name in present - set(listed)
        if any(fnmatchcase(name, pattern) for pattern in FILE_PATTERNS)
    }
    if extra:
        return CacheIntegrity(
            False, f"{len(extra)} files the entrance would read are not published"
        )
    files: dict[str, dict[str, Any]] = {}
    for name, expected in sorted(listed.items()):
        algorithm = expected["algorithm"]
        if known is not None and known[name]["blob_algorithm"] == algorithm:
            found = known[name]
        else:
            path = directory / name
            blob, sha256 = _digests(path, algorithm)
            found = {
                "blob": blob,
                "blob_algorithm": algorithm,
                "sha256": sha256,
                "size": path.stat().st_size,
            }
        files[name] = found
        if (found["blob"], found["size"]) != (expected["digest"], expected["size"]):
            return CacheIntegrity(
                False, f"{name} is not the published file of the revision", files
            )
    return CacheIntegrity(True, None, files)
