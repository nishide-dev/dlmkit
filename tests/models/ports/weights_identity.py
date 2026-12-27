"""The integrity of a checkpoint's files in the local Hub cache.

The repository registers a published checkpoint by its repository and
revision only (the known checkpoints of the published formats and the
reference files); it registers no digest of its files. This module therefore
checks the cache's integrity, not the checkpoint's identity: a snapshot
``models--<owner>--<name>/snapshots/<revision>`` holds links into the
repository's ``blobs``, and the cache names each blob by its content's digest
(the SHA-256 for a file stored with Git LFS, the safetensors files; the git
blob SHA-1 for the others). :func:`check_cache_integrity` hashes every file
of the snapshot, compares the digest with its blob's name, and records the
SHA-256 of every file.

What this establishes: the directory is laid out as the snapshot of the
named revision, it holds the configuration and the weight files it names,
and no file changed after the cache stored it. What it does not establish:
that the files are the revision's. Nothing binds the blob names or the
snapshot's links to the commit, so an internally consistent snapshot of
other files passes. That the pinned checkpoint was read is established
elsewhere, by the model that reads it reproducing the registered references
recorded from it.
"""

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SHA256 = re.compile(r"[0-9a-f]{64}")
GIT_BLOB_SHA1 = re.compile(r"[0-9a-f]{40}")
BLOCK = 1 << 24


@dataclass(frozen=True)
class CacheIntegrity:
    """The outcome of :func:`check_cache_integrity`.

    Attributes:
        intact: Whether the layout is the snapshot's and every file is the
            blob it links to.
        reason: Why not, when not intact.
        files: Each file checked, by its name in the snapshot: the blob's
            name (``blob``), the algorithm that names it (``blob_algorithm``:
            ``sha256`` or ``git-blob-sha1``), the file's ``sha256`` and its
            ``size`` in bytes.
    """

    intact: bool
    reason: str | None = None
    files: dict[str, dict[str, Any]] = field(default_factory=dict)


def cache_folder(repository: str) -> str:
    """The name of the repository's folder in the Hub cache."""
    return "models--" + repository.replace("/", "--")


def _digests(path: Path, algorithm: str) -> tuple[str, str]:
    """The digest that names the blob and the file's SHA-256 (the same for a
    blob named by its SHA-256), in one reading."""
    sha256 = hashlib.sha256()
    git = None
    if algorithm == "git-blob-sha1":
        git = hashlib.sha1(usedforsecurity=False)
        git.update(b"blob %d\0" % path.stat().st_size)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(BLOCK), b""):
            sha256.update(block)
            if git is not None:
                git.update(block)
    content = sha256.hexdigest()
    return (content if git is None else git.hexdigest()), content


def _weight_files(snapshot: Path) -> list[str]:
    """The safetensors files the checkpoint names: those of its index, or
    the single ``model.safetensors``."""
    index = snapshot / "model.safetensors.index.json"
    if index.exists():
        return sorted(set(json.loads(index.read_text())["weight_map"].values()))
    return ["model.safetensors"]


def check_cache_integrity(
    directory: Path, repository: str, revision: str
) -> CacheIntegrity:
    """Check that ``directory`` (a link to it is followed) is laid out as the
    snapshot of ``repository`` at ``revision`` in a Hub cache, that it holds
    the configuration and the weight files it names, and that each of its
    files is the blob it links to. The reasons name no path.

    Args:
        directory: The snapshot directory, or a link to it.
        repository: The repository, ``<owner>/<name>``.
        revision: The full commit hash of the revision.
    """
    snapshot = directory.resolve()
    expected = (cache_folder(repository), "snapshots", revision)
    if snapshot.parts[-3:] != expected:
        return CacheIntegrity(
            False,
            f"the directory is not laid out as {'/'.join(expected)} of a Hub cache",
        )
    blobs = snapshot.parents[1] / "blobs"
    if not (snapshot / "config.json").exists():
        return CacheIntegrity(False, "config.json is not in the snapshot")
    try:
        needed = ["config.json", *_weight_files(snapshot)]
    except (OSError, ValueError, KeyError, AttributeError):
        return CacheIntegrity(False, "the weight index cannot be read")
    # The index's names are not the snapshot's own entries: counted, not
    # named (one can be a path to elsewhere).
    absent = sum(1 for name in needed if not (snapshot / name).exists())
    if absent:
        verb = "file of the index is" if absent == 1 else "files of the index are"
        return CacheIntegrity(False, f"{absent} {verb} not in the snapshot")
    files: dict[str, dict[str, Any]] = {}
    # A reason names an entry of the snapshot by its final component only.
    for path in sorted(snapshot.rglob("*")):
        name = path.relative_to(snapshot).as_posix()
        if path.is_dir() and not path.is_symlink():
            continue
        target = path.resolve()
        if not path.is_symlink() or target.parent != blobs:
            return CacheIntegrity(
                False, f"{path.name} is not a link into the cache's blobs"
            )
        if SHA256.fullmatch(target.name):
            algorithm = "sha256"
        elif GIT_BLOB_SHA1.fullmatch(target.name):
            algorithm = "git-blob-sha1"
        else:
            return CacheIntegrity(
                False, f"the blob of {path.name} is not named by a digest"
            )
        try:
            blob_digest, sha256 = _digests(target, algorithm)
            size = target.stat().st_size
        except OSError:
            return CacheIntegrity(False, f"{path.name} cannot be read")
        if blob_digest != target.name:
            return CacheIntegrity(
                False, f"the content of {path.name} differs from its blob name"
            )
        files[name] = {
            "blob": target.name,
            "blob_algorithm": algorithm,
            "sha256": sha256,
            "size": size,
        }
    return CacheIntegrity(True, None, files)
