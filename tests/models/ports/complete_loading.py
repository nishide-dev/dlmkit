"""Reading a checkpoint only if it is complete.

``from_pretrained`` of the publisher-named classes reports a missing or an
unexpected tensor and returns the model, as transformers does for any model. A
comparison with the publisher's records must not go on with such a model, so
the tests on the published weights and the hand-run comparison tools read
through this module, which refuses it."""

import os
from collections.abc import Mapping
from typing import Any

LISTS = ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")


class IncompleteCheckpoint(ValueError):
    """The files and the model do not hold the same tensors."""


def check_complete(info: Mapping[str, Any]) -> None:
    """Refuse transformers' loading information unless each of ``LISTS`` is
    present and empty.

    Raises:
        IncompleteCheckpoint: Otherwise, naming the lists and what they hold.
    """
    problems = {
        kind: "absent" if kind not in info else sorted(map(str, info[kind]))
        for kind in LISTS
        if kind not in info or info[kind]
    }
    if problems:
        raise IncompleteCheckpoint(f"the checkpoint is not complete: {problems}")


def read_complete(name: str, path: str | os.PathLike[str], **options: Any) -> Any:
    """The model of a local copy of the checkpoint ``name``, read by the entry
    that its row of ``docs/models/loading.md`` names, to which ``options`` go.

    ``from_pretrained`` (of ``AutoModel``, or of transformers' own class inside
    ``DiffusionGemmaWrapper``) is asked for its loading information, which is
    checked. ``convert_checkpoint`` gives none: it compares the names and the
    shapes itself and refuses a file that does not fit.

    Raises:
        IncompleteCheckpoint: If ``from_pretrained`` found a tensor missing,
            unexpected or mismatched.
        ValueError: If ``convert_checkpoint`` did, or if ``name`` has no row or
            its row names another entry.
    """
    # Here, so that a script of this directory can use the check alone.
    from transformers import AutoModel, DiffusionGemmaForBlockDiffusion

    from dlmkit.models import DiffusionGemmaWrapper, convert_checkpoint
    from tests.support.published_checkpoints import CHECKPOINTS

    entries = {row["name"]: row["loaded_with"] for row in CHECKPOINTS}
    if name not in entries:
        raise ValueError(f"{name!r} is not a checkpoint of the table")
    entry = entries[name]
    if entry == "convert_checkpoint":
        return convert_checkpoint(name, path, **options)
    if entry not in ("AutoModel", "DiffusionGemmaWrapper"):
        raise ValueError(f"{name!r} is read with {entry!r}, which is not checked here")
    wrapped = entry == "DiffusionGemmaWrapper"
    loader: Any = DiffusionGemmaForBlockDiffusion if wrapped else AutoModel
    model, info = loader.from_pretrained(path, output_loading_info=True, **options)
    check_complete(info)
    return DiffusionGemmaWrapper(model) if wrapped else model
