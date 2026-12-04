"""The tests of the extra ``lightning``, skipped when Lightning is missing (the
root conftest fails such a skip where the extra is meant to be installed).

Fixtures: ``make_trainer`` (a quiet CPU ``lightning.Trainer``) and
``make_loader`` (a sized iterable of ready-made batches).
"""

from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("lightning")

import lightning as L


class Loader:
    """A sized iterable of ready-made batches.

    Lightning would read a plain list as a list of dataloaders, and warns
    about a ``DataLoader`` without workers.
    """

    def __init__(self, batches: Sequence[Any]) -> None:
        self.batches = list(batches)

    def __iter__(self) -> Iterator[Any]:
        return iter(self.batches)

    def __len__(self) -> int:
        return len(self.batches)


@pytest.fixture
def make_loader() -> Callable[[Sequence[Any]], Loader]:
    return Loader


@pytest.fixture
def make_trainer(tmp_path: Path) -> Callable[..., L.Trainer]:
    """Return a quiet CPU ``Trainer`` factory; keywords override the defaults."""

    def make(**kwargs: Any) -> L.Trainer:
        options: dict[str, Any] = {
            "accelerator": "cpu",
            "devices": 1,
            "default_root_dir": tmp_path,
            "logger": False,
            "enable_checkpointing": False,
            "enable_progress_bar": False,
            "enable_model_summary": False,
            "num_sanity_val_steps": 0,
            "log_every_n_steps": 1,
        }
        options.update(kwargs)
        return L.Trainer(**options)

    return make
