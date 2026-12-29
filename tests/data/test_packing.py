"""The packing functions: properties on small inputs, and the earlier
implementation's packing rules reproduced exactly."""

import random

import pytest
import torch

from dlmkit.data import Packed, pack_documents, tokenize_documents, truncate_and_pad
from tests.golden import golden

DOCUMENTS = [[5, 6, 7], [], [8, 9, 10, 11, 12, 13, 14], [15], list(range(16, 27))]


def _random_documents(seed: int) -> list[list[int]]:
    rng = random.Random(seed)
    return [
        [rng.randrange(3, 1000) for _ in range(rng.randrange(0, 40))]
        for _ in range(rng.randrange(1, 30))
    ]


CONVENTIONS = {
    "mdlm": {"separator_id": 2, "bos_id": 1, "eos_id": 2},
    "sedd": {"separator_id": 2},
    "none": {},
    "bos_only": {"bos_id": 1},
}


@pytest.mark.parametrize("convention", sorted(CONVENTIONS))
@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("block_size", [3, 8, 33])
def test_no_token_is_lost_or_repeated(
    convention: str, seed: int, block_size: int
) -> None:
    ids = CONVENTIONS[convention]
    documents = _random_documents(seed)
    packed = pack_documents(documents, block_size, **ids)
    head = 1 if ids.get("bos_id") is not None else 0
    tail = 1 if ids.get("eos_id") is not None else 0
    stream = [
        token
        for document in documents
        for token in [
            *document,
            *([ids["separator_id"]] if "separator_id" in ids else []),
        ]
    ]
    bodies = [
        token for row in packed.sequences for token in row[head : block_size - tail]
    ]
    # The bodies are the stream's prefix; the rest is dropped and counted.
    assert bodies == stream[: len(bodies)]
    assert packed.tokens == len(stream)
    assert packed.dropped == len(stream) - len(bodies)
    assert 0 <= packed.dropped < block_size - head - tail
    assert packed.documents == len(documents)
    for row in packed.sequences:
        assert len(row) == block_size
        if head:
            assert row[0] == ids["bos_id"]
        if tail:
            assert row[-1] == ids["eos_id"]


def test_deterministic_and_pure() -> None:
    documents = _random_documents(7)
    copy = [list(d) for d in documents]
    first = pack_documents(documents, 16, separator_id=2)
    second = pack_documents(iter(documents), 16, separator_id=2)
    assert first == second
    assert documents == copy


def test_by_hand() -> None:
    packed = pack_documents([[5, 6], [7]], 3, separator_id=0, bos_id=9, eos_id=8)
    # Stream 5 6 0 7 0, pieces of one token framed by 9 and 8.
    assert packed == Packed(
        sequences=[[9, 5, 8], [9, 6, 8], [9, 0, 8], [9, 7, 8], [9, 0, 8]],
        documents=2,
        tokens=5,
        dropped=0,
    )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"block_size": 2, "bos_id": 1, "eos_id": 2}, "framing"),
        ({"block_size": 0}, "framing"),
        ({"block_size": 4, "separator_id": -1}, "separator_id"),
        ({"block_size": 4, "bos_id": True}, "bos_id"),
        ({"block_size": 4.0}, "integer"),
    ],
)
def test_invalid_arguments(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        pack_documents([[1, 2, 3]], **kwargs)


def test_invalid_documents() -> None:
    with pytest.raises(ValueError, match="no document"):
        pack_documents([], 4)
    with pytest.raises(ValueError, match="document 1 has a negative"):
        pack_documents([[1], [-1]], 4)


@pytest.mark.parametrize("block_size", [3, 4, 8])
def test_the_earlier_packing_rules(block_size: int) -> None:
    recorded = golden.load_evaluation("tiny")
    documents = recorded.values["packing/documents"]
    rules = {
        "mdlm": {"separator_id": 2, "bos_id": 1, "eos_id": 2},
        "separator": {"separator_id": 2},
        "no_separator": {},
    }
    for name, ids in rules.items():
        packed = pack_documents(documents, block_size, **ids)
        expected = recorded.tensors[f"packing/{name}/{block_size}"]
        assert (
            torch.tensor(packed.sequences, dtype=torch.int32)
            .reshape(expected.shape)
            .equal(expected)
        ), name
        tokens, dropped = recorded.values[f"packing/{name}/{block_size}"]
        assert (packed.tokens, packed.dropped) == (tokens, dropped), name


def test_truncate_and_pad() -> None:
    batch = truncate_and_pad([[4, 5, 6, 1], [7], [1, 2, 3, 4, 5, 6]], 5, pad_id=0)
    assert batch["input_ids"] == [[4, 5, 6, 1, 0], [7, 0, 0, 0, 0], [1, 2, 3, 4, 5]]
    assert batch["attention_mask"] == [[1, 1, 1, 1, 0], [1, 0, 0, 0, 0], [1] * 5]


@pytest.mark.parametrize(
    ("rows", "max_length", "message"),
    [([[1]], 0, "max_length"), ([[]], 3, "row 0 is empty"), ([[1, -2]], 3, "negative")],
)
def test_truncate_and_pad_rejects(rows: list, max_length: int, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        truncate_and_pad(rows, max_length)


class _Encoding:
    def __init__(self, ids: list[int]) -> None:
        self.ids = ids


class _FastTokenizer:
    """The ``tokenizers.Tokenizer`` call."""

    def encode_batch(self, texts: list[str], add_special_tokens: bool) -> list:
        assert add_special_tokens is False
        return [_Encoding([ord(c) for c in text]) for text in texts]


class _TransformersTokenizer:
    """The call of a transformers tokenizer."""

    def __call__(self, texts: list[str], add_special_tokens: bool) -> dict:
        assert add_special_tokens is False
        return {"input_ids": [[ord(c) for c in text] for text in texts]}


@pytest.mark.parametrize("tokenizer", [_FastTokenizer(), _TransformersTokenizer()])
def test_tokenize_documents(tokenizer: object) -> None:
    assert tokenize_documents(tokenizer, ["ab", ""]) == [[97, 98], []]
    with pytest.raises(TypeError):
        tokenize_documents(tokenizer, "ab")


def test_with_a_real_tokenizer() -> None:
    from tokenizers import Tokenizer, models, pre_tokenizers

    tokenizer = Tokenizer(models.WordLevel({"a": 0, "b": 1, "[UNK]": 2}, "[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    ids = tokenize_documents(tokenizer, ["a b a", "b"])
    assert ids == [[0, 1, 0], [1]]
    assert pack_documents(ids, 3, separator_id=2).sequences == [[0, 1, 0], [2, 1, 2]]


def test_without_datasets_the_error_names_the_extra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys

    from dlmkit.data import load_hub_dataset

    monkeypatch.setitem(sys.modules, "datasets", None)
    with pytest.raises(ImportError, match=r"dlmkit-torch\[datasets\]"):
        load_hub_dataset("org/name", revision="0" * 40, split="test")
