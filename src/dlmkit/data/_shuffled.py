"""Shuffled training batches whose position can be saved and restored."""

from collections.abc import Callable, Iterator
from typing import Any, Protocol

import torch
from torch.utils.data import default_collate

from dlmkit.training._seeds import derive_seed


class _Indexable(Protocol):
    def __len__(self) -> int: ...

    def __getitem__(self, index: int, /) -> Any: ...


class ShuffledBatches:
    """Batches of a map-style dataset in a seeded random order, epoch after
    epoch, with the position in its state.

    The order of epoch ``e`` is ``torch.randperm(len(dataset))`` drawn from a
    CPU generator seeded with ``derive_seed("data", seed, e)``; each batch is
    ``collate_fn`` applied to the list of its examples (``dataset[i]``, in
    the order of the permutation). Iterating reads the rest of the current
    epoch and then moves to the next one, so ``for batch in loader`` in a
    loop over epochs reads a new order each time.

    The state (:meth:`state_dict`) is the epoch and the number of batches of
    it already read. A new instance over the same dataset with the same
    ``batch_size``, ``seed`` and ``drop_last``, given that state, continues
    with the batches the first would have read next, provided that reading
    an example and ``collate_fn`` give the same result again: the state
    holds nothing of the dataset or the collator. A batch whose reading or
    collation raised is not counted as read. Lightning saves and
    restores the state of a training loader that has ``state_dict`` and
    ``load_state_dict`` in its checkpoints, so pass the instance itself to
    ``Trainer.fit`` as the training loader for a resumed run to read the
    batches of an uninterrupted one (the tests check this on the CPU, with
    a mid-epoch and an end-of-epoch checkpoint).

    It runs in the calling process, without workers, and it does not split
    the data between processes: under distributed training every process
    reads the same batches.

    Args:
        dataset: A map-style dataset: ``len(dataset)`` and ``dataset[i]``
            for each ``i`` below it (a tensor of rows, a list, a
            ``torch.utils.data.Dataset``).
        batch_size: The examples per batch.
        seed: The seed of the order.
        collate_fn: Makes a batch from the list of its examples; by default
            ``torch.utils.data.default_collate``, as in a ``DataLoader``.
        drop_last: Whether the last batch of an epoch is left out when it
            would be smaller than ``batch_size``.

    Raises:
        ValueError: If ``batch_size`` is below 1.
    """

    def __init__(
        self,
        dataset: _Indexable,
        batch_size: int,
        *,
        seed: int,
        collate_fn: Callable[[list[Any]], Any] | None = None,
        drop_last: bool = True,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}")
        self.dataset = dataset
        self.batch_size = batch_size
        self.seed = seed
        self.collate_fn = default_collate if collate_fn is None else collate_fn
        self.drop_last = drop_last
        self.epoch = 0
        self.position = 0

    def __len__(self) -> int:
        """The batches per epoch."""
        if self.drop_last:
            return len(self.dataset) // self.batch_size
        return -(-len(self.dataset) // self.batch_size)

    def __iter__(self) -> Iterator[Any]:
        generator = torch.Generator().manual_seed(
            derive_seed("data", self.seed, self.epoch)
        )
        order = torch.randperm(len(self.dataset), generator=generator).tolist()
        while self.position < len(self):
            start = self.position * self.batch_size
            examples = [self.dataset[i] for i in order[start : start + self.batch_size]]
            batch = self.collate_fn(examples)
            # Counted as read only once it is made, so a batch whose reading
            # or collation raised is read again.
            self.position += 1
            yield batch
        self.epoch += 1
        self.position = 0

    def state_dict(self) -> dict[str, int]:
        """The epoch and the number of its batches already read."""
        return {"epoch": self.epoch, "position": self.position}

    def load_state_dict(self, state: dict[str, int]) -> None:
        """Continue from a state given by :meth:`state_dict`."""
        self.epoch = state["epoch"]
        self.position = state["position"]
