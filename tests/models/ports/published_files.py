"""The listed digests of the published files that the
``published_gate_families.py`` harness and the tests of Dream and
Nemotron-Labs-Diffusion read, and the check of a local copy against them.

``references/published-files.json`` is the committed listing that
represents the pinned revisions. For each checkpoint it has the repository,
the revision and, for every file of the revision that
:func:`read_by_the_loaders` names, its size and the digest the Hub gives:
the SHA-256 for a file stored with Git LFS (the weights and a large
tokenizer file), the git blob SHA-1 for the others.

Where it comes from. The Hub's answer about a model
(``/api/models/<repository>/revision/<revision>?blobs=true``) names the
revision (``sha``) and lists every file of it (``siblings``) with its size,
its ``blobId`` and, for LFS, its ``sha256``. Such answers had been saved
when the checkpoints were first studied; the listing was built from the
saved files, without a new request, by this module's command, which refuses
an answer about another repository or revision than the known checkpoint's::

    python tests/models/ports/published_files.py ANSWER.json ... > LISTING

``answer_sha256`` is the SHA-256 of the saved answer an entry was built
from. The answers are not in the repository (they hold unrelated fields),
and the exact requests that gave them were not recorded. One digest is
corroborated by a record made apart from them: Nemotron-Labs-Diffusion's
weights in the generation references. Anyone can ask the Hub again and
compare.

:func:`check_published_files` hashes a local copy against that listing, so a
plain directory (one that is not a snapshot of a Hub cache, where nothing
names the files' digests) can be used. It refuses a listed file that is
absent or differs, and an unlisted one with a name of :data:`FILE_PATTERNS`
or under :data:`CHAT_TEMPLATES` (an adapter's configuration, other
vocabulary files or further chat templates among them). It does not look at
any other file (the publisher's code among them).

These names come from reading transformers' loading code. A test compares
them with the names requested through ``os.stat``, ``os.lstat``,
``os.listdir``, ``os.scandir``, ``os.path.isfile``, ``os.path.isdir``,
``os.path.exists`` and the built-in ``open`` in whole runs on tiny
checkpoints with the installed transformers. It does not observe other
Python entry points (``io.open``, ``Path.open``, ``os.open``) or native
code, so the names are not shown to be all that a loader can read.
"""

import hashlib
import json
import sys
from collections.abc import Sequence
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from tests.models.ports.weights_identity import CacheIntegrity, _digests

LISTING = Path(__file__).parent / "references" / "published-files.json"
# Names the libraries under the entrances look for at the top of a
# checkpoint's directory: the configurations, the weights and the
# tokenizer's files. transformers searches the directory's names for the
# last three vocabulary files when there is no ``tokenizer.json``; an
# ``adapter_config.json`` would redirect the loading to another model.
FILE_PATTERNS = (
    "config.json",
    "generation_config.json",
    "adapter_config.json",
    "*.safetensors",
    "*.safetensors.index.json",
    "pytorch_model*",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "chat_template.jinja",
    "chat_template.json",
    "*tokenizer.model*",
    "*tekken.json*",
    "*tiktoken.model*",
)
# The one nested directory they look into.
CHAT_TEMPLATES = "additional_chat_templates"


def read_by_the_loaders(name: str) -> bool:
    """Whether ``name``, relative to the checkpoint's directory, is one of
    the names above."""
    if name == CHAT_TEMPLATES or name.startswith(f"{CHAT_TEMPLATES}/"):
        return True
    return "/" not in name and any(
        fnmatchcase(name, pattern) for pattern in FILE_PATTERNS
    )


def published_files() -> dict[str, dict[str, Any]]:
    """The listing, by checkpoint name: ``repository``, ``revision``,
    ``answer_sha256`` and ``files`` (each with ``algorithm``, ``digest`` and
    ``size``)."""
    return json.loads(LISTING.read_text())


def check_published_files(
    directory: Path,
    listed: dict[str, dict[str, Any]],
    known: dict[str, dict[str, Any]] | None = None,
) -> CacheIntegrity:
    """Check that ``directory`` holds every file of ``listed`` with its size
    and digest, and nothing else that :func:`read_by_the_loaders` names. The
    reasons name listed files only, and no path.

    Args:
        directory: The local copy.
        listed: The published files, by name.
        known: The files already hashed by
            :func:`~tests.models.ports.weights_identity.check_cache_integrity`,
            which are then not read again.
    """
    entries = {entry.name: entry for entry in directory.iterdir()}
    absent = sorted(
        name for name in listed if name not in entries or not entries[name].is_file()
    )
    if absent:
        return CacheIntegrity(False, f"absent: {', '.join(absent)}")
    extra = [name for name in set(entries) - set(listed) if read_by_the_loaders(name)]
    if extra:
        return CacheIntegrity(
            False, f"{len(extra)} files the loaders would read are not listed"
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
                False, f"{name} is not the listed file of the revision", files
            )
    return CacheIntegrity(True, None, files)


def listing_entry(answer: bytes, repository: str, revision: str) -> dict[str, Any]:
    """The listing's entry of a checkpoint from the Hub's answer about it."""
    value = json.loads(answer)
    if (value["id"], value["sha"]) != (repository, revision):
        raise ValueError("the answer is about another repository or revision")
    files = {}
    for sibling in value["siblings"]:
        if read_by_the_loaders(sibling["rfilename"]):
            lfs = sibling.get("lfs")
            files[sibling["rfilename"]] = {
                "algorithm": "sha256" if lfs else "git-blob-sha1",
                "digest": lfs["sha256"] if lfs else sibling["blobId"],
                "size": sibling["size"],
            }
    return {
        "repository": repository,
        "revision": revision,
        "answer_sha256": hashlib.sha256(answer).hexdigest(),
        "files": files,
    }


def main(paths: Sequence[str]) -> None:
    from tests.support.published_checkpoints import CHECKPOINTS

    rows = {row["repository"]: row for row in CHECKPOINTS}
    listing = {}
    for path in paths:
        answer = Path(path).read_bytes()
        row = rows[json.loads(answer)["id"]]
        entry = listing_entry(answer, row["repository"], row["revision"])
        listing[row["name"]] = entry
    print(json.dumps(dict(sorted(listing.items())), indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
