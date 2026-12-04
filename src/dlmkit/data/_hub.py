"""Reading a dataset from the Hugging Face Hub at a fixed revision (extra
``datasets``)."""

import re
from typing import Any

from dlmkit._optional import import_optional

_COMMIT = re.compile(r"[0-9a-f]{40}")


def load_hub_dataset(repo_id: str, *, revision: str, split: str, **kwargs: Any) -> Any:
    """``datasets.load_dataset(repo_id, revision=revision, split=split,
    **kwargs)``, with the revision required.

    DLMKit does not hold or redistribute datasets: a dataset is named by its
    Hub id and a revision, and read with ``datasets`` (extra ``datasets``).
    The revision must be a full commit id, so that the rows do not change
    when the repository does. Everything else (caching, streaming, data
    files, the token) is ``datasets``' own and is passed through ``kwargs``.

    Raises:
        ValueError: If ``revision`` is not a full lower-case commit id.
        ImportError: If ``datasets`` is not installed (naming the extra).
    """
    if not isinstance(revision, str) or not _COMMIT.fullmatch(revision):
        raise ValueError(
            f"revision must be a full lower-case commit id, got {revision!r}"
        )
    datasets = import_optional("datasets")
    return datasets.load_dataset(repo_id, revision=revision, split=split, **kwargs)
