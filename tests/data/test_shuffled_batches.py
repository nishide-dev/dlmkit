"""ShuffledBatches: a seeded order per epoch, and a position that can be saved
and restored to continue the same sequence of batches."""

import itertools

import pytest
import torch

from dlmkit.data import ShuffledBatches
from dlmkit.training import derive_seed


def _rows(n: int) -> torch.Tensor:
    """Row ``i`` holds ``i``, so a batch shows which rows it took."""
    return torch.arange(n).unsqueeze(1)


def _ids(batch: torch.Tensor) -> list[int]:
    return batch[:, 0].tolist()


def _epochs(loader: ShuffledBatches, count: int) -> list[list[list[int]]]:
    return [[_ids(batch) for batch in loader] for _ in range(count)]


def test_the_order_of_an_epoch_is_the_seeded_permutation() -> None:
    loader = ShuffledBatches(_rows(10), 3, seed=5)
    for epoch, batches in enumerate(_epochs(loader, 3)):
        generator = torch.Generator().manual_seed(derive_seed("data", 5, epoch))
        order = torch.randperm(10, generator=generator).tolist()
        assert batches == [order[0:3], order[3:6], order[6:9]]


def test_the_same_seed_gives_the_same_batches_and_another_seed_others() -> None:
    a = _epochs(ShuffledBatches(_rows(20), 4, seed=1), 2)
    b = _epochs(ShuffledBatches(_rows(20), 4, seed=1), 2)
    c = _epochs(ShuffledBatches(_rows(20), 4, seed=2), 2)
    assert a == b
    assert a != c


def test_each_epoch_takes_every_row_once_in_a_new_order() -> None:
    first, second = _epochs(ShuffledBatches(_rows(12), 4, seed=0), 2)
    assert sorted(itertools.chain(*first)) == list(range(12))
    assert sorted(itertools.chain(*second)) == list(range(12))
    assert first != second


def test_the_last_partial_batch_is_dropped_or_kept() -> None:
    dropped = ShuffledBatches(_rows(10), 4, seed=3)
    kept = ShuffledBatches(_rows(10), 4, seed=3, drop_last=False)
    assert len(dropped) == 2
    assert len(kept) == 3
    (a,) = _epochs(dropped, 1)
    (b,) = _epochs(kept, 1)
    assert [len(batch) for batch in a] == [4, 4]
    assert [len(batch) for batch in b] == [4, 4, 2]
    assert b[:2] == a
    assert sorted(itertools.chain(*b)) == list(range(10))


def test_batches_are_made_by_the_collate_function() -> None:
    examples = [{"input_ids": torch.tensor([i, i])} for i in range(6)]
    seen: list[int] = []

    def collate(rows: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
        seen.append(len(rows))
        return {"input_ids": torch.stack([row["input_ids"] for row in rows])}

    batch = next(iter(ShuffledBatches(examples, 3, seed=0, collate_fn=collate)))
    assert seen == [3]
    assert set(batch) == {"input_ids"}
    assert batch["input_ids"].shape == (3, 2)


def test_without_a_collate_function_examples_are_stacked() -> None:
    examples = [{"input_ids": torch.tensor([i, i])} for i in range(4)]
    (batch, _) = ShuffledBatches(examples, 2, seed=0)
    assert batch["input_ids"].shape == (2, 2)


def _continuation(stop_after: int) -> tuple[list[list[int]], list[list[int]]]:
    """The batches after the first ``stop_after`` of three epochs, read
    without interruption, and read by a new loader given the state of one
    that stopped there."""
    rows = _rows(11)
    uninterrupted = list(itertools.chain(*_epochs(ShuffledBatches(rows, 3, seed=4), 3)))
    stopped = ShuffledBatches(rows, 3, seed=4)
    batches = iter(stopped)
    taken = 0
    while taken < stop_after:
        try:
            next(batches)
            taken += 1
        except StopIteration:
            batches = iter(stopped)
    state = stopped.state_dict()
    resumed = ShuffledBatches(rows, 3, seed=4)
    resumed.load_state_dict(state)
    remaining = len(uninterrupted) - stop_after
    read: list[list[int]] = []
    while len(read) < remaining:
        read.extend(_ids(batch) for batch in resumed)
    return uninterrupted[stop_after:], read[:remaining]


@pytest.mark.parametrize("stop_after", [1, 2, 4, 5])
def test_a_restored_state_continues_in_the_middle_of_an_epoch(stop_after: int) -> None:
    expected, read = _continuation(stop_after)
    assert read == expected


@pytest.mark.parametrize("stop_after", [3, 6])
def test_a_restored_state_continues_at_the_end_of_an_epoch(stop_after: int) -> None:
    # Stopped after the last batch of an epoch, before the loop asked for the
    # next one: the state is the epoch with its position at the end.
    expected, read = _continuation(stop_after)
    assert read == expected


def test_the_state_is_the_epoch_and_the_position() -> None:
    loader = ShuffledBatches(_rows(6), 2, seed=0)
    assert loader.state_dict() == {"epoch": 0, "position": 0}
    batches = iter(loader)
    next(batches)
    assert loader.state_dict() == {"epoch": 0, "position": 1}
    list(batches)
    assert loader.state_dict() == {"epoch": 1, "position": 0}


@pytest.mark.parametrize("batch_size", [0, -1])
def test_a_batch_size_below_one_is_refused(batch_size: int) -> None:
    with pytest.raises(ValueError, match="batch_size"):
        ShuffledBatches(_rows(4), batch_size, seed=0)


def test_a_batch_whose_collation_raised_is_not_counted_as_read() -> None:
    # A retry, or a state saved after the failure, reads that batch again.
    expected = _epochs(ShuffledBatches(_rows(6), 2, seed=0), 1)[0]
    calls = 0

    def collate(rows: list[torch.Tensor]) -> torch.Tensor:
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("collation failed")
        return torch.stack(rows)

    loader = ShuffledBatches(_rows(6), 2, seed=0, collate_fn=collate)
    batches = iter(loader)
    assert _ids(next(batches)) == expected[0]
    with pytest.raises(RuntimeError, match="collation failed"):
        next(batches)
    assert loader.state_dict() == {"epoch": 0, "position": 1}
    restored = ShuffledBatches(_rows(6), 2, seed=0)
    restored.load_state_dict(loader.state_dict())
    assert [_ids(batch) for batch in restored] == expected[1:]
    assert [_ids(batch) for batch in loader] == expected[1:]
