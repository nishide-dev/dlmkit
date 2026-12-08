"""The SEDD zero-shot experiment cuts its rows as ``datasets.map`` with
``num_proc=8`` and batches does: one batch of lines at a time within each of
eight contiguous shards, each batch's remainder dropped. Synthetic lines and a
toy encoder, CPU only."""

import importlib.util
from itertools import chain
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from datasets import Dataset

EXPERIMENT = Path(__file__).resolve().parents[3] / "experiments" / "sedd_zero_shot"
EOS = 7


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"sedd_{name}", EXPERIMENT / name)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _encode(texts: list[str]) -> list[list[int]]:
    return [[100 + len(word) for word in text.split()] for text in texts]


@pytest.mark.parametrize(("count", "batch"), [(37, 3), (4358, 1000), (9, 1000)])
def test_rows_equal_the_batched_map(count: int, batch: int) -> None:
    run = _load("run.py")
    detokenize = _load("detokenize.py").wikitext_detokenize
    lines = [
        "" if i % 5 == 0 else f" = = word {i} @-@ x , y ( z ) " + "w " * (i % 11)
        for i in range(count)
    ]

    def encode(texts: list[str]) -> list[list[int]]:
        return _encode([detokenize(t) for t in texts])

    rows, _ = run.build_rows(
        lines, encode, eos=EOS, length=6, shards=8, lines_per_batch=batch
    )

    def tokenize(example: dict[str, Any]) -> dict[str, Any]:
        return {"ids": [[*ids, EOS] for ids in encode(example["text"])]}

    def group(example: dict[str, Any]) -> dict[str, Any]:
        stream = list(chain(*example["ids"]))
        keep = len(stream) // 6 * 6
        return {"ids": [stream[i : i + 6] for i in range(0, keep, 6)]}

    dataset = Dataset.from_dict({"text": lines})
    tokenized = dataset.map(
        tokenize, batched=True, batch_size=batch, num_proc=8, remove_columns=["text"]
    )
    grouped = tokenized.map(group, batched=True, batch_size=batch, num_proc=8)
    assert rows.tolist() == grouped["ids"]
