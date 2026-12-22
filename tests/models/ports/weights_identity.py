"""The identity of a published checkpoint read from the local Hub cache.

The repository registers a checkpoint by its repository and revision only
(the known checkpoints of the published formats and the reference files);
it registers no digest of its files. The identity is therefore checked
against the Hub cache itself, which is content-addressed: a snapshot
``models--<owner>--<name>/snapshots/<revision>`` holds links into the
repository's ``blobs``, and each blob is named by its content's digest, the
SHA-256 for a file stored with Git LFS (the safetensors files) and the git
blob SHA-1 for the others. :func:`verify_snapshot` hashes every file of the
snapshot and compares the digest with its blob's name, so that the files read
are the revision's, closed to any doubt: a directory that is not such a
snapshot, a file that is not a link into the blobs, a blob named otherwise
or a file that cannot be read leaves the identity unverified.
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
class Identity:
    """The outcome of :func:`verify_snapshot`.

    Attributes:
        verified: Whether every file of the snapshot is its blob.
        reason: Why not, when not verified.
        files: Each file checked, by its name in the snapshot: the
            ``algorithm`` (``sha256`` or ``git-blob-sha1``), the ``digest``
            and the ``size`` in bytes.
    """

    verified: bool
    reason: str | None = None
    files: dict[str, dict[str, Any]] = field(default_factory=dict)


def cache_folder(repository: str) -> str:
    """The name of the repository's folder in the Hub cache."""
    return "models--" + repository.replace("/", "--")


def _digest(path: Path, algorithm: str) -> str:
    if algorithm == "sha256":
        digest = hashlib.sha256()
    else:
        digest = hashlib.sha1(usedforsecurity=False)
        digest.update(b"blob %d\0" % path.stat().st_size)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(BLOCK), b""):
            digest.update(block)
    return digest.hexdigest()


def _weight_files(snapshot: Path) -> list[str]:
    """The safetensors files the checkpoint names: those of its index, or
    the single ``model.safetensors``."""
    index = snapshot / "model.safetensors.index.json"
    if index.exists():
        return sorted(set(json.loads(index.read_text())["weight_map"].values()))
    return ["model.safetensors"]


def verify_snapshot(directory: Path, repository: str, revision: str) -> Identity:
    """Check that ``directory`` (a link to it is followed) is the snapshot of
    ``repository`` at ``revision`` in a Hub cache and that each of its files
    is the blob it links to.

    Args:
        directory: The snapshot directory, or a link to it.
        repository: The repository, ``<owner>/<name>``.
        revision: The full commit hash of the revision.
    """
    snapshot = directory.resolve()
    expected = (cache_folder(repository), "snapshots", revision)
    if snapshot.parts[-3:] != expected:
        return Identity(
            False,
            f"the directory is not the snapshot {'/'.join(expected)} of a Hub cache",
        )
    blobs = snapshot.parents[1] / "blobs"
    if not (snapshot / "config.json").exists():
        return Identity(False, "config.json is not in the snapshot")
    try:
        needed = ["config.json", *_weight_files(snapshot)]
    except (OSError, ValueError, KeyError, AttributeError) as error:
        return Identity(False, f"the weight index cannot be read: {error}")
    for name in needed:
        if not (snapshot / name).exists():
            return Identity(False, f"{name} is not in the snapshot")
    files: dict[str, dict[str, Any]] = {}
    for path in sorted(snapshot.rglob("*")):
        name = path.relative_to(snapshot).as_posix()
        if path.is_dir() and not path.is_symlink():
            continue
        target = path.resolve()
        if not path.is_symlink() or target.parent != blobs:
            return Identity(False, f"{name} is not a link into the cache's blobs")
        if SHA256.fullmatch(target.name):
            algorithm = "sha256"
        elif GIT_BLOB_SHA1.fullmatch(target.name):
            algorithm = "git-blob-sha1"
        else:
            return Identity(False, f"the blob of {name} is not named by a digest")
        try:
            digest = _digest(target, algorithm)
            size = target.stat().st_size
        except OSError as error:
            return Identity(False, f"{name} cannot be read: {error}")
        if digest != target.name:
            return Identity(False, f"the content of {name} differs from its blob name")
        files[name] = {"algorithm": algorithm, "digest": digest, "size": size}
    return Identity(True, None, files)
