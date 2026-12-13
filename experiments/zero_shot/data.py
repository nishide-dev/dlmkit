"""The texts of each dataset of the zero-shot suite, read from the Hub at the
commit pinned in config.json.

PTB is read only when ``enable_ptb`` is given: the dataset card describes it
as LDC material offered for research purposes only, and whoever enables it is
responsible for being entitled to use it (``docs/licensing.md``).
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

CONFIG = json.loads(Path(__file__).with_name("config.json").read_text())


def load_texts(
    name: str,
    *,
    enable_ptb: bool = False,
    load: Callable[..., Any] | None = None,
) -> list[str]:
    """The texts of the dataset's split, in its order.

    ``load`` reads a dataset as ``load(repository, revision=..., split=...,
    **options)``; the default is ``dlmkit.data.load_hub_dataset`` (extra
    ``datasets``).

    Raises:
        ValueError: If the dataset is not one of config.json's.
        PermissionError: For PTB without ``enable_ptb``, before anything is
            read.
    """
    datasets = CONFIG["datasets"]
    if name not in datasets:
        raise ValueError(f"unknown dataset {name!r}; expected one of {list(datasets)}")
    spec = datasets[name]
    if spec["opt_in"] and not enable_ptb:
        raise PermissionError(
            f"{name} is read only when enabled explicitly (enable_ptb=True): "
            f"{spec['opt_in_note']}"
        )
    if load is None:
        from dlmkit.data import load_hub_dataset

        load = load_hub_dataset
    rows = load(
        spec["repository"],
        revision=spec["revision"],
        split=spec["split"],
        **spec["options"],
    )
    return [row[spec["column"]] for row in rows]
