"""The validation-training experiment reads its training batches in the order
of the loader it used before ``dlmkit.data.ShuffledBatches`` existed: the
expected index sequences below were computed with that loader (the
permutation of epoch ``e`` drawn from ``derive_seed("data", seed, e)``),
so the batches of a run with the same seed are the same."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest
import torch

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "validation_training"


@pytest.fixture(scope="module")
def common() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "validation_training_common", EXPERIMENT / "common.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _epochs(common: ModuleType, n: int, batch_size: int, count: int) -> list:
    """Row ``i`` holds ``i`` (as uint8 rows hold tokens); the first column
    of a batch shows which rows it took."""
    rows = torch.arange(n).unsqueeze(1)
    loader = common.train_batches(rows, batch_size, 0)
    epochs = []
    for _ in range(count):
        batches = []
        for batch in loader:
            assert set(batch) == {"input_ids"}
            assert batch["input_ids"].dtype == torch.long
            batches.append(batch["input_ids"][:, 0].tolist())
        epochs.append(batches)
    return epochs


def test_a_small_order_is_the_earlier_loaders(common: ModuleType) -> None:
    assert _epochs(common, 10, 3, 2) == [
        [[5, 3, 2], [4, 1, 7], [9, 8, 0]],
        [[3, 1, 4], [0, 8, 6], [9, 7, 5]],
    ]


def test_the_order_of_the_text8_training_split_is_the_earlier_loaders(
    common: ModuleType,
) -> None:
    # The training split of text8 cut at 256 tokens: 351,562 sequences, in
    # batches of 256 with the configured seed 0.
    first, second = _epochs(common, 351_562, 256, 2)
    assert len(first) == len(second) == 1373
    assert first[0][:8] == [42465, 158193, 50890, 298314, 47350, 3747, 218353, 208997]
    assert first[-1][:8] == [
        168180, 261793, 308853, 176953, 62681, 241575, 203190, 196118,
    ]  # fmt: skip
    assert second[0][:8] == [
        147057, 345607, 2484, 164824, 139688, 181880, 291733, 77542,
    ]  # fmt: skip
