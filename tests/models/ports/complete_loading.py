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
    of its row (``from_pretrained``, not ``convert_checkpoint``).

    Raises:
        IncompleteCheckpoint: If a tensor is missing, unexpected or mismatched.
    """
    # Here, so that a script of this directory can use the check alone.
    from tests.support.published_checkpoints import read

    model, info = read(name, path, output_loading_info=True, **options)
    check_complete(info)
    return model
