"""The verified published checkpoints, flattened for the tests, and reading a
local copy of one."""

import os
from types import SimpleNamespace
from typing import Any

from dlmkit.models import DiffusionLanguageModel
from dlmkit.models._published import known_checkpoint, published_formats


def checkpoints() -> dict[str, SimpleNamespace]:
    """Each verified checkpoint by name, with its format's fields."""
    return {
        checkpoint.name: SimpleNamespace(
            name=checkpoint.name,
            repository=checkpoint.repository,
            revision=checkpoint.revision,
            preset=checkpoint.preset,
            validated=checkpoint.validated,
            format=fmt.name,
            network_config=fmt.network_config,
            key_mapping=fmt.key_mapping,
            tokenizer_class=fmt.tokenizer_class,
        )
        for fmt in published_formats()
        for checkpoint in fmt.checkpoints
    }


def from_directory(
    name: str, path: str | os.PathLike[str], **options: Any
) -> DiffusionLanguageModel:
    """A local copy of the verified checkpoint ``name``, read with its
    preset."""
    _, checkpoint = known_checkpoint(name)
    return DiffusionLanguageModel.from_pretrained(
        path, preset=checkpoint.preset, **options
    )
