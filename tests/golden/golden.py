"""Access to the golden outputs of the earlier implementation (DLMKit v0.5.0
of an earlier code base, not release 0.5.0 of this repository).

Two families (``tests/golden/README.md`` describes both):

- ``tiny``: small models with seeded random weights, stored in this
  directory and checked into git. :func:`load_tiny_case` reads one case after
  checking the SHA-256 of its files against ``tiny/manifest.json``.
- ``published``: outputs of published weights, too large for git. Only
  ``published/manifest.json`` is stored here; the tensors live in a directory
  named by the environment variable ``DLMKIT_GOLDEN_PUBLISHED``.
  :func:`load_published` reads one model's file after checking its SHA-256.

:func:`assert_matches` compares a tensor with its golden value under the
rule the README states: bitwise with the torch release the goldens were
recorded with and one intra-op thread, and within a stated tolerance
otherwise, or where ``DLMKIT_GOLDEN_TOLERANT=1`` asks for it.
"""

import hashlib
import json
import os
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file
from torch import Tensor

GOLDEN = Path(__file__).resolve().parent
TINY = GOLDEN / "tiny"
PUBLISHED_MANIFEST = GOLDEN / "published" / "manifest.json"
PUBLISHED_ENVIRONMENT_VARIABLE = "DLMKIT_GOLDEN_PUBLISHED"
PUBLISHED_MARKER = "golden_published"
# Not goldens: the checks of published files that have no recorded outputs
# (sizes, hashes, reading, a forward call), selected by their own marker and
# variable so that a directory set for the goldens does not select them.
FILES_ENVIRONMENT_VARIABLE = "DLMKIT_PUBLISHED_FILES"
FILES_MARKER = "published_files"

# The tolerance of the tolerant mode (another torch release, more than one
# intra-op thread, or another CPU): the largest absolute difference allowed, as
# a fraction of the largest finite magnitude of the golden tensor. Regenerating
# the goldens under other torch releases and thread counts moved values by at
# most 4.7e-6 of that magnitude (README, "Matching").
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


def _published_entry(name: str) -> dict[str, Any]:
    """The manifest entry of ``name``; a ``KeyError`` names the known ones."""
    models = published_manifest()["models"]
    if name not in models:
        known = ", ".join(models)
        raise KeyError(f"no published golden {name!r}; known: {known}")
    return models[name]


def published_unavailable(name: str) -> str | None:
    """Why the published goldens of ``name`` cannot be read here, or ``None``.

    Raises:
        KeyError: If the manifest has no model ``name`` (a misspelt name fails
            rather than skips).
    """
    entry = _published_entry(name)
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
        KeyError: If the manifest has no model ``name``.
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


def published_or_skip(name: str) -> PublishedGolden:
    """:func:`load_published`, skipping the test when the directory of the
    goldens is not configured or the model's golden was never generated. Once
    the directory is configured, a missing file fails the test (a typo in the
    setting must not pass as a run without comparisons). An unknown name
    raises ``KeyError``."""
    reason = published_unavailable(name)
    if reason is not None:
        configured = published_directory() is not None
        if configured and "skipped" not in _published_entry(name):
            pytest.fail(reason)
        pytest.skip(reason)
    return load_published(name)


def torch_release(version: str) -> str:
    """The public part of a torch version, without the local build suffix
    (``2.15.0+cu132`` -> ``2.15.0``). Builds of one release for different
    accelerators share the CPU kernels the goldens use, so the suffix is not
    compared."""
    return version.split("+", 1)[0]


TOLERANT_VARIABLE = "DLMKIT_GOLDEN_TOLERANT"
"""Set to ``1`` on a CPU whose kernels round otherwise than those of the CPU
the goldens were recorded on (README, "Matching")."""


def confidence_marked(parameters: Iterable[Any]) -> list[Any]:
    """The parameter sets of a comparison of recorded samples, with the marker
    ``recorded_cpu`` on those of the sampler ``confidence``. It commits the
    positions the model is most confident of, so the last bits of the
    probabilities can decide between positions and change the tokens, which the
    tolerant mode compares exactly."""
    sets = [p if isinstance(p, tuple) else (p,) for p in parameters]
    return [
        pytest.param(*p, marks=[pytest.mark.recorded_cpu] if "confidence" in p else [])
        for p in sets
    ]


def comparison_mode() -> str:
    """``"bitwise"`` when the running torch release is the recorded one and
    torch uses one intra-op thread, ``"tolerant"`` otherwise, and where
    ``TOLERANT_VARIABLE`` is ``1``."""
    if os.environ.get(TOLERANT_VARIABLE) == "1":
        return "tolerant"
    same_release = torch_release(torch.__version__) == torch_release(recorded_torch())
    if same_release and torch.get_num_threads() == 1:
        return "bitwise"
    return "tolerant"


def _bits(tensor: Tensor) -> Tensor:
    """The tensor's values as integers of the same width (its bit patterns)."""
    width = {2: torch.int16, 4: torch.int32, 8: torch.int64}[tensor.element_size()]
    return tensor.contiguous().view(width)


def assert_matches(
    actual: Tensor,
    expected: Tensor,
    *,
    what: str = "tensor",
    atol: float | None = None,
) -> None:
    """Assert that ``actual`` matches the golden ``expected``.

    Shapes and dtypes must be equal, and integer and boolean tensors equal.
    For floating-point tensors the rule depends on :func:`comparison_mode`:

    - ``bitwise`` (the recorded torch release, one thread): NaN exactly where
      the golden has NaN (its payload and sign are not compared), and every
      other value equal bit for bit, so ``-0.0`` does not match ``0.0``.
    - ``tolerant``: NaN at the same places, infinities equal, and each finite
      value within ``RELATIVE_TO_MAX`` times the largest finite magnitude of
      ``expected``, and also within ``atol`` when it is given (a caller that
      needs small entries checked tightly gives it: one large entry otherwise
      widens the tolerance for all).

    The failure message names the mode.
    """
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise AssertionError(
            f"{what}: shape {tuple(actual.shape)} {actual.dtype}, golden "
            f"{tuple(expected.shape)} {expected.dtype}"
        )
    actual = actual.detach().to("cpu")
    if not expected.is_floating_point():
        if not torch.equal(actual, expected):
            mismatches = int((actual != expected).sum())
            raise AssertionError(f"{what}: {mismatches} of {expected.numel()} differ")
        return
    mode = comparison_mode()
    context = (
        f"{mode} mode: torch {torch.__version__} with {torch.get_num_threads()} "
        f"thread(s), goldens recorded with {recorded_torch()} and one thread"
    )
    nan = expected.isnan()
    if not torch.equal(nan, actual.isnan()):
        raise AssertionError(f"{what}: the NaN positions differ ({context})")
    if mode == "bitwise":
        differ = (_bits(actual) != _bits(expected)) & ~nan
        if bool(differ.any()):
            count = int(differ.sum())
            raise AssertionError(
                f"{what}: {count} of {expected.numel()} values are not bitwise "
                f"equal ({context})"
            )
        return
    finite = expected.isfinite()
    special = ~finite & ~nan
    if not torch.equal(actual[special], expected[special]) or not bool(
        actual[finite].isfinite().all()
    ):
        raise AssertionError(f"{what}: the infinite values differ ({context})")
    if not bool(finite.any()):
        return
    difference = (actual[finite].double() - expected[finite].double()).abs().max()
    scale = expected[finite].double().abs().max()
    if difference > RELATIVE_TO_MAX * scale:
        raise AssertionError(
            f"{what}: largest difference {difference.item():.3e} exceeds "
            f"{RELATIVE_TO_MAX} x {scale.item():.3e} ({context})"
        )
    if atol is not None and difference > atol:
        raise AssertionError(
            f"{what}: largest difference {difference.item():.3e} exceeds the "
            f"absolute tolerance {atol} ({context})"
        )


EVALUATION = GOLDEN / "evaluation"
"""The evaluation family: the earlier implementation's metrics, scorer,
comparison rules and packing on fixed inputs (``generate_evaluation_v0_5_0.py``)."""
SCORER_WEIGHTS_VARIABLE = "DLMKIT_SCORER_WEIGHTS"
SCORER_WEIGHTS_MARKER = "scorer_weights"


@dataclass(frozen=True)
class EvaluationGolden:
    """One file pair of the evaluation family: ``<name>.json`` (numbers
    written with ``float.hex``) and ``<name>.safetensors``."""

    values: dict[str, Any]
    tensors: dict[str, Tensor]

    def number(self, key: str) -> float:
        """The recorded float ``key``, exactly."""
        return float.fromhex(self.values[key])


@cache
def evaluation_manifest() -> dict[str, Any]:
    """The manifest of the evaluation family (do not modify the result)."""
    return _read_json(EVALUATION / "manifest.json")


def load_evaluation(name: str) -> EvaluationGolden:
    """Read ``tiny`` or ``gpt2_large`` of the evaluation family after
    checking the SHA-256 of its files.

    Raises:
        KeyError: For another name.
    """
    if name not in ("tiny", "gpt2_large"):
        raise KeyError(f"no evaluation golden {name!r}")
    files = [f"{name}.json", f"{name}.safetensors"]
    _check_files(EVALUATION, files, evaluation_manifest()["files"])
    return EvaluationGolden(
        values=_read_json(EVALUATION / f"{name}.json"),
        tensors=load_file(EVALUATION / f"{name}.safetensors"),
    )


def scorer_weights_directory() -> Path | None:
    """The directory named by ``DLMKIT_SCORER_WEIGHTS`` (the pinned GPT-2
    Large files), or ``None`` when the variable is unset."""
    value = os.environ.get(SCORER_WEIGHTS_VARIABLE, "")
    return Path(value) if value else None
