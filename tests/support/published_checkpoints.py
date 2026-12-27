"""The published checkpoints of the table in ``docs/models/loading.md``, in
machine-readable form (``tests/models/published_checkpoints.json``), and the
calls of the table: how they are written there, and what they return.

``loaded_with`` is ``"AutoModel"`` (``from_pretrained`` after ``import
dlmkit.models``), ``"convert_checkpoint"`` (with the row's name) or
``"DiffusionGemmaWrapper"`` (around transformers' own class).
``composed_output_validated`` is about the composed model only, and is null for
a checkpoint that ``DiffusionLanguageModel.from_pretrained`` does not read. An
argument that is a string is read from the loaded model."""

import json
from pathlib import Path
from typing import Any

import dlmkit.methods

DATA = Path(__file__).resolve().parents[1] / "models" / "published_checkpoints.json"
CHECKPOINTS: list[dict[str, Any]] = json.loads(DATA.read_text(encoding="utf-8"))

FROM_MODEL = {"model.time_range()": lambda model: model.time_range()}
"""The arguments that are read from the loaded model."""


def written(call: dict[str, Any]) -> str:
    """The Python expression of a row's method or sampler."""
    arguments = ", ".join(f"{k}={v}" for k, v in call["arguments"].items())
    return f"{call['function']}({arguments})"


def made(call: dict[str, Any], model: Any) -> Any:
    """What a row's method or sampler expression returns, with ``model`` as
    the loaded model."""
    assert call["function"] in dlmkit.methods.__all__
    arguments = {
        key: FROM_MODEL[value](model) if isinstance(value, str) else value
        for key, value in call["arguments"].items()
    }
    return getattr(dlmkit.methods, call["function"])(**arguments)
