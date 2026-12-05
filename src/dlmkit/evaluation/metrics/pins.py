"""Pins of scorer files: a repository, a commit and each file's size and
SHA-256."""

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType

import torch

SCORER_FILES = ("config.json", "model.safetensors", "tokenizer.json")
"""The files a scorer is loaded from, and the only ones it reads."""

_COMMIT = re.compile(r"[0-9a-f]{40}")
_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class ScorerPin:
    """The files of a Hugging Face model repository at one commit.

    ``files`` maps each of ``config.json``, ``model.safetensors`` and
    ``tokenizer.json`` to its size in bytes and its SHA-256 (lower-case hex);
    :func:`load_scorer` refuses any file that differs. ``revision`` is a
    full commit id, never a branch or tag.

    ``ignored_tensors`` names tensors that ``model.safetensors`` stores but
    that are not part of the model's state (for GPT-2 Large, the causal
    masks that older GPT-2 code stored in every block), each with its dtype
    and shape. The loader requires each of them to be stored exactly so, and
    requires every other stored tensor to be one of the model's, in both
    directions.

    Raises:
        ValueError: If a field does not have this form.
    """

    repository: str
    revision: str
    files: Mapping[str, tuple[int, str]]
    ignored_tensors: Mapping[str, tuple[torch.dtype, tuple[int, ...]]] = field(
        default_factory=dict
    )

    def __post_init__(self) -> None:
        if not isinstance(self.repository, str) or not self.repository:
            raise ValueError(
                f"repository must be a non-empty string, got {self.repository!r}"
            )
        if not isinstance(self.revision, str) or not _COMMIT.fullmatch(self.revision):
            raise ValueError(
                f"revision must be a full lower-case commit id, got {self.revision!r}"
            )
        if set(self.files) != set(SCORER_FILES):
            raise ValueError(
                f"files must pin exactly {list(SCORER_FILES)}, got {sorted(self.files)}"
            )
        for name, entry in self.files.items():
            size, digest = entry
            if isinstance(size, bool) or not isinstance(size, int) or size <= 0:
                raise ValueError(
                    f"the size of {name} must be a positive integer, got {size!r}"
                )
            if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
                raise ValueError(
                    f"the SHA-256 of {name} must be 64 lower-case hex digits, "
                    f"got {digest!r}"
                )
        for name, entry in self.ignored_tensors.items():
            dtype, shape = entry
            if not isinstance(name, str) or not name:
                raise ValueError(f"an ignored tensor needs a name, got {name!r}")
            if not isinstance(dtype, torch.dtype):
                raise ValueError(
                    f"the dtype of {name} must be a torch.dtype, got {dtype!r}"
                )
            if not all(
                isinstance(size, int) and not isinstance(size, bool) and size > 0
                for size in shape
            ):
                raise ValueError(
                    f"the shape of {name} must be positive integers, got {shape!r}"
                )
        files = {
            name: (int(size), str(digest))
            for name, (size, digest) in self.files.items()
        }
        ignored = {
            name: (dtype, tuple(shape))
            for name, (dtype, shape) in self.ignored_tensors.items()
        }
        object.__setattr__(self, "files", MappingProxyType(files))
        object.__setattr__(self, "ignored_tensors", MappingProxyType(ignored))


GPT2_LARGE = ScorerPin(
    repository="openai-community/gpt2-large",
    revision="32b71b12589c2f8d625668d2335a01cac3249519",
    files={
        "config.json": (
            666,
            "7fccdcfd6622055342a734c663ee0b61ff4fd697f42467595df0bf4448c8c170",
        ),
        "model.safetensors": (
            3_247_159_078,
            "5f47f3e12f91cd33b662ce7e433b6150ad5512b5884a2cee961b50e9c3bbebce",
        ),
        "tokenizer.json": (
            1_355_256,
            "8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6",
        ),
    },
    # Read from the header of the pinned model.safetensors: one stored causal
    # mask per block, which the current GPT-2 class computes instead.
    ignored_tensors={
        f"h.{block}.attn.bias": (torch.float32, (1, 1, 1024, 1024))
        for block in range(36)
    },
)
"""GPT-2 Large at a fixed commit of ``openai-community/gpt2-large``."""
