"""Access to the golden outputs of the earlier implementation (DLMKit v0.5.0).

Two families (``tests/golden/README.md`` describes both):

- ``tiny``: small models with seeded random weights, stored in this
  directory and checked into git. :func:`load_tiny_case` reads one case after
  checking the SHA-256 of its files against ``tiny/manifest.json``.
- ``published``: outputs of published weights, too large for git. Only
  ``published/manifest.json`` is stored here; the tensors live in a directory
  named by the environment variable ``DLMKIT_GOLDEN_PUBLISHED``.
  :func:`load_published` reads one model's file after checking its SHA-256.

:func:`assert_matches` compares a tensor with its golden value under the
rule the README states: bitwise with the torch the goldens were recorded
with, and within a stated tolerance with any other torch.
"""

import hashlib
import json
import os
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from torch import Tensor

GOLDEN = Path(__file__).resolve().parent
TINY = GOLDEN / "tiny"
PUBLISHED_MANIFEST = GOLDEN / "published" / "manifest.json"
PUBLISHED_ENVIRONMENT_VARIABLE = "DLMKIT_GOLDEN_PUBLISHED"
PUBLISHED_MARKER = "golden_published"

# The tolerance used when the running torch is not the recorded one: the
# largest absolute difference allowed, as a fraction of the largest finite
# magnitude of the golden tensor. Regenerating the goldens under other torch
# releases and thread counts moved values by at most 4.7e-6 of that
# magnitude (README, "Matching").
RELATIVE_TO_MAX = 1e-5

FILES = ("case.json", "state_dict.safetensors", "tensors.safetensors")


def file_sha256(path: Path) -> str:
    """SHA-256 of a file's bytes (hex digest)."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_sha256(tensor: Tensor) -> str:
    """SHA-256 of a tensor's values: the bytes of its contiguous CPU copy in
    its own dtype (little-endian), as the generator computes it."""
    data = tensor.detach().to("cpu").contiguous().reshape(-1).view(torch.uint8)
    return hashlib.sha256(data.numpy().tobytes()).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} does not hold a JSON object")
    return data


@cache
def tiny_manifest() -> dict[str, Any]:
    """The manifest of the tiny family (do not modify the returned object)."""
    return _read_json(TINY / "manifest.json")


def tiny_case_names() -> list[str]:
    """The names of the tiny cases, in the order they were generated."""
    return list(tiny_manifest()["cases"])


def recorded_torch() -> str:
    """The torch version the goldens were recorded with."""
    return str(tiny_manifest()["environment"]["torch"])


@dataclass(frozen=True)
class GoldenCase:
    """One tiny case: its metadata (``case.json``), the model's state dict,
    and the recorded inputs and outputs, keyed as ``case.json`` lists them
    under ``tensors``."""

    name: str
    meta: dict[str, Any]
    state_dict: dict[str, Tensor]
    tensors: dict[str, Tensor]

    def tensor(self, key: str) -> Tensor:
        """The recorded tensor ``key``; a ``KeyError`` names the case."""
        try:
            return self.tensors[key]
        except KeyError:
            raise KeyError(f"golden case {self.name!r} has no tensor {key!r}") from None

    def with_prefix(self, prefix: str) -> dict[str, Tensor]:
        """The tensors under ``prefix/``, keyed by the rest of their key."""
        start = prefix.rstrip("/") + "/"
        return {
            key.removeprefix(start): value
            for key, value in self.tensors.items()
            if key.startswith(start)
        }


def _check_files(directory: Path, relative: list[str], listed: dict[str, str]) -> None:
    for path in relative:
        if path not in listed:
            raise ValueError(f"{path} is not listed in the manifest")
        actual = file_sha256(directory / path)
        if actual != listed[path]:
            raise ValueError(
                f"{path} has SHA-256 {actual}, the manifest records {listed[path]}"
            )


def load_tiny_case(name: str) -> GoldenCase:
    """Read the tiny case ``name`` after checking its files' SHA-256.

    Raises:
        KeyError: If there is no such case.
        ValueError: If a file is not the one the manifest records.
    """
    manifest = tiny_manifest()
    if name not in manifest["cases"]:
        known = ", ".join(manifest["cases"])
        raise KeyError(f"no tiny golden case {name!r}; known: {known}")
    _check_files(TINY, [f"{name}/{file}" for file in FILES], manifest["files"])
    directory = TINY / name
    return GoldenCase(
        name=name,
        meta=_read_json(directory / "case.json"),
        state_dict=load_file(directory / "state_dict.safetensors"),
        tensors=load_file(directory / "tensors.safetensors"),
    )


@cache
def published_manifest() -> dict[str, Any]:
    """The manifest of the published family (do not modify the returned
    object)."""
    return _read_json(PUBLISHED_MANIFEST)


def published_directory() -> Path | None:
    """The directory named by ``DLMKIT_GOLDEN_PUBLISHED``, or ``None`` when the
    variable is unset or empty."""
    value = os.environ.get(PUBLISHED_ENVIRONMENT_VARIABLE, "")
    return Path(value).expanduser() if value else None


@dataclass(frozen=True)
class PublishedGolden:
    """The recorded outputs of one published model, with its manifest entry."""

    name: str
    entry: dict[str, Any]
    tensors: dict[str, Tensor]


def published_unavailable(name: str) -> str | None:
    """Why the published goldens of ``name`` cannot be read here, or ``None``."""
    entry = published_manifest()["models"].get(name)
    if entry is None:
        return f"no published golden {name!r} in the manifest"
    if "skipped" in entry:
        return f"the published golden {name!r} was not generated: {entry['skipped']}"
    directory = published_directory()
    if directory is None:
        return (
            f"{PUBLISHED_ENVIRONMENT_VARIABLE} is not set (the directory of the "
            "published-weight goldens)"
        )
    if not (directory / entry["file"]["name"]).is_file():
        return f"{entry['file']['name']} is not in {directory}"
    return None


def load_published(name: str) -> PublishedGolden:
    """Read the published golden ``name`` after checking its file's SHA-256.

    Raises:
        LookupError: If it cannot be read here (see
            :func:`published_unavailable`).
        ValueError: If the file is not the one the manifest records.
    """
    reason = published_unavailable(name)
    if reason is not None:
        raise LookupError(reason)
    directory = published_directory()
    assert directory is not None  # published_unavailable checked it
    entry = published_manifest()["models"][name]
    path = directory / entry["file"]["name"]
    actual = file_sha256(path)
    if actual != entry["file"]["sha256"]:
        raise ValueError(
            f"{path} has SHA-256 {actual}, the manifest records "
            f"{entry['file']['sha256']}"
        )
    return PublishedGolden(name=name, entry=entry, tensors=load_file(path))


def assert_matches(actual: Tensor, expected: Tensor, *, what: str = "tensor") -> None:
    """Assert that ``actual`` matches the golden ``expected``.

    Shapes and dtypes must be equal. With the torch the goldens were recorded
    with, the values must be equal bit for bit (NaN where the golden has NaN).
    With another torch, integer and boolean tensors must still be equal, the
    non-finite values must be at the same places with the same values, and
    each finite value may differ by at most ``RELATIVE_TO_MAX`` times the
    largest finite magnitude of ``expected``.
    """
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError(
            f"{what}: shape {tuple(actual.shape)} {actual.dtype}, golden "
            f"{tuple(expected.shape)} {expected.dtype}"
        )
    actual = actual.detach().to("cpu")
    if torch.equal(actual, expected):
        return
    if not expected.is_floating_point():
        mismatches = int((actual != expected).sum())
        raise AssertionError(f"{what}: {mismatches} of {expected.numel()} differ")
    nan = expected.isnan()
    finite = expected.isfinite()
    same_special = torch.equal(nan, actual.isnan()) and torch.equal(
        actual[~finite & ~nan], expected[~finite & ~nan]
    )
    if same_special and torch.equal(actual[finite], expected[finite]):
        return
    if not same_special:
        raise AssertionError(f"{what}: the NaN or infinite values differ")
    difference = (actual[finite].double() - expected[finite].double()).abs().max()
    if torch.__version__ == recorded_torch():
        raise AssertionError(
            f"{what}: not bitwise equal under the recorded torch "
            f"{recorded_torch()} (largest difference {difference.item():.3e})"
        )
    scale = expected[finite].double().abs().max()
    if difference > RELATIVE_TO_MAX * scale:
        raise AssertionError(
            f"{what}: largest difference {difference.item():.3e} exceeds "
            f"{RELATIVE_TO_MAX} x {scale.item():.3e} (torch {torch.__version__}, "
            f"goldens recorded with {recorded_torch()})"
        )
