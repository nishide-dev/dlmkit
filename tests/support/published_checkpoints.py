"""The published checkpoints of the table in ``docs/models/loading.md``, in
machine-readable form (``tests/models/published_checkpoints.json``), the calls
of the table (how they are written there, and what they return), and reading a
local copy of a checkpoint as the table says.

``loaded_with`` is ``"AutoModel"`` (``from_pretrained`` after ``import
dlmkit.models``), ``"convert_checkpoint"`` (with the row's name) or
``"DiffusionGemmaForBlockDiffusion"`` (``from_pretrained`` of DLMKit's class).
An argument of a method or a sampler that is a string is read from the loaded
model. ``generate`` holds the arguments that the model's ``generate`` is given
besides ``input_ids``, ``"N"`` being the number of new tokens, and is null for a
class that has no ``generate``.

``status`` says what is known of the checkpoint's published weights in the class
of the row, and ``evidence`` is the section of the documentation that shows it,
relative to ``docs``. Both are statements about recorded runs, not results that
a test here computes.

``files``, where a row has it, holds the SHA-256 of the publisher's files that
were read, once and by hand, and values read from them. ``not_read`` names a
file that a row's settings would be compared with and that was not read."""

import json
import os
from pathlib import Path
from typing import Any

from transformers import AutoModel

import dlmkit.methods
from dlmkit.methods.method import DiffusionMethod
from dlmkit.models import DiffusionGemmaForBlockDiffusion
from dlmkit.models._convert_checkpoint import convert_checkpoint

DATA = Path(__file__).resolve().parents[1] / "models" / "published_checkpoints.json"
CHECKPOINTS: list[dict[str, Any]] = json.loads(DATA.read_text(encoding="utf-8"))

FROM_MODEL = {"model.time_range()": lambda model: model.time_range()}
"""The arguments that are read from the loaded model."""


def written(call: dict[str, Any]) -> str:
    """The Python expression of a row's method or sampler."""
    arguments = ", ".join(f"{k}={v}" for k, v in call["arguments"].items())
    return f"{call['function']}({arguments})"


def written_generate(row: dict[str, Any]) -> str:
    """The call of ``generate`` of a row as the table writes it."""
    if row["generate"] is None:
        return "none"
    arguments = [f"{key}={value}" for key, value in row["generate"].items()]
    return f"generate({', '.join(['input_ids', *arguments])})"


def generate_arguments(row: dict[str, Any], new_tokens: int) -> dict[str, Any]:
    """What ``generate`` is given for a row besides ``input_ids``, with
    ``new_tokens`` as the table's ``N``."""
    return {
        key: new_tokens if value == "N" else value
        for key, value in row["generate"].items()
    }


def made(call: dict[str, Any], model: Any) -> Any:
    """What a row's method or sampler expression returns, with ``model`` as
    the loaded model."""
    assert call["function"] in dlmkit.methods.__all__
    arguments = {
        key: FROM_MODEL[value](model) if isinstance(value, str) else value
        for key, value in call["arguments"].items()
    }
    return getattr(dlmkit.methods, call["function"])(**arguments)


def _row(name: str) -> dict[str, Any]:
    (row,) = [row for row in CHECKPOINTS if row["name"] == name]
    return row


def read(name: str, path: str | os.PathLike[str], **options: Any) -> Any:
    """The model of a local copy of the checkpoint ``name``, read by the entry
    that its row names, to which ``options`` go."""
    entry = _row(name)["loaded_with"]
    if entry == "convert_checkpoint":
        return convert_checkpoint(name, path, **options)
    if entry == "DiffusionGemmaForBlockDiffusion":
        return DiffusionGemmaForBlockDiffusion.from_pretrained(path, **options)
    return AutoModel.from_pretrained(path, **options)


def method_of(name: str, model: Any) -> DiffusionMethod:
    """The method of the checkpoint's row, for ``model``."""
    return made(_row(name)["method"], model)
