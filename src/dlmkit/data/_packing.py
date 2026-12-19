"""Turning tokenised documents into fixed-length training and evaluation
sequences, by the conventions of the methods DLMKit reproduces.

The functions are pure (lists of token ids in, lists of token ids out), add
no noise, and import nothing beyond the standard library, so that they can be
used inside ``datasets.Dataset.map`` (:func:`packing_map`) and tested on small
inputs. ``docs/concepts/data-and-training.md`` ("Packing per method") says
which method uses which convention;
``docs/validation/reference-outputs.md`` ("Packing rules per method") says
what was checked and what is not verified.
"""

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Packed:
    """Sequences cut from a stream of documents, and the counts of the cut.

    Attributes:
        sequences: The sequences, each of ``block_size`` token ids.
        documents: The number of documents read.
        tokens: The number of tokens of the stream: every document's tokens
            and the separators added after them (not the framing tokens).
        dropped: The tokens of the stream after the last full piece, which
            are dropped.
    """

    sequences: list[list[int]]
    documents: int
    tokens: int
    dropped: int


def _ids(index: int, document: Sequence[int]) -> list[int]:
    ids = [int(token) for token in document]
    if any(token < 0 for token in ids):
        raise ValueError(f"document {index} has a negative token id")
    return ids


def _id(name: str, value: int | None) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def pack_documents(
    documents: Iterable[Sequence[int]],
    block_size: int,
    *,
    separator_id: int | None = None,
    bos_id: int | None = None,
    eos_id: int | None = None,
) -> Packed:
    """Join documents into one stream and cut it into sequences of
    ``block_size`` tokens.

    In order: each document is followed by ``separator_id`` (if given); the
    documents are joined in order into one stream; the stream is cut into
    pieces of ``block_size`` minus the number of framing tokens; each piece is
    put after ``bos_id`` and before ``eos_id`` (each if given). The tokens
    after the last full piece are dropped and counted. No token is lost or
    repeated otherwise, and the result depends on the input only.

    The conventions (``docs/concepts/data-and-training.md``, "Packing per
    method"):

    - MDLM (OpenWebText, Sahoo et al., 2024): ``separator_id=eos``,
      ``bos_id=eos``, ``eos_id=eos`` with GPT-2's end-of-text id 50256 and
      ``block_size=1024``: pieces of 1,022 tokens framed by 50256.
    - SEDD (Lou et al., 2024): ``separator_id=eos`` only, cut at 1,024.
    - Without any added token (the validation rule of BD3-LM's no-EOS SEDD):
      no ids.

    Args:
        documents: Token ids of each document, in order.
        block_size: The length of every sequence; larger than the number of
            framing tokens.
        separator_id: Added after every document.
        bos_id: Put before every piece.
        eos_id: Put after every piece.

    Raises:
        ValueError: If ``block_size`` leaves no room for a piece, an id is not
            a non-negative integer, or there is no document.
    """
    separator = _id("separator_id", separator_id)
    bos = _id("bos_id", bos_id)
    eos = _id("eos_id", eos_id)
    framing = (bos is not None) + (eos is not None)
    if isinstance(block_size, bool) or not isinstance(block_size, int):
        raise ValueError(f"block_size must be an integer, got {block_size!r}")
    body = block_size - framing
    if body < 1:
        raise ValueError(
            f"block_size must be larger than the {framing} framing tokens, got "
            f"{block_size}"
        )
    stream: list[int] = []
    count = 0
    for index, document in enumerate(documents):
        stream.extend(_ids(index, document))
        if separator is not None:
            stream.append(separator)
        count += 1
    if count == 0:
        raise ValueError("there is no document to pack")
    pieces = len(stream) // body
    head = [] if bos is None else [bos]
    tail = [] if eos is None else [eos]
    sequences = [head + stream[i * body : (i + 1) * body] + tail for i in range(pieces)]
    return Packed(
        sequences=sequences,
        documents=count,
        tokens=len(stream),
        dropped=len(stream) - pieces * body,
    )


def truncate_and_pad(
    rows: Iterable[Sequence[int]], max_length: int, *, pad_id: int = 0
) -> dict[str, list[list[int]]]:
    """Each row as stored, cut to ``max_length`` and padded on the right.

    No token is added. The result has ``input_ids`` (each row's first
    ``max_length`` ids, then ``pad_id``) and ``attention_mask`` (1 at the
    row's ids, 0 at padding), as transformers' tokenizers give them. This is
    ELF's convention (Hu et al., 2026): rows of its tokenised OpenWebText as
    stored, with T5's end-of-sequence token where the stored row has one,
    cut to 1,024 and padded with id 0.

    Raises:
        ValueError: If ``max_length`` is not positive, ``pad_id`` is negative,
            or a row is empty or has a negative id.
    """
    if (
        isinstance(max_length, bool)
        or not isinstance(max_length, int)
        or max_length < 1
    ):
        raise ValueError(f"max_length must be a positive integer, got {max_length!r}")
    pad = _id("pad_id", pad_id)
    assert pad is not None
    input_ids: list[list[int]] = []
    attention_mask: list[list[int]] = []
    for index, row in enumerate(rows):
        ids = _ids(index, row)[:max_length]
        if not ids:
            raise ValueError(f"row {index} is empty")
        padding = max_length - len(ids)
        input_ids.append(ids + [pad] * padding)
        attention_mask.append([1] * len(ids) + [0] * padding)
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def packing_map(
    block_size: int,
    *,
    column: str = "input_ids",
    separator_id: int | None = None,
    bos_id: int | None = None,
    eos_id: int | None = None,
) -> Callable[[Mapping[str, Sequence[Any]]], dict[str, list[list[int]]]]:
    """A function for ``dataset.map(..., batched=True)`` that packs a batch.

    It reads the documents of ``column`` of one batch, packs them with
    :func:`pack_documents` and returns ``{"input_ids": sequences}``; map with
    ``remove_columns=dataset.column_names``, since the number of rows changes.
    Each batch is packed alone: its remainder is dropped, so the result
    depends on ``batch_size`` (as in MDLM's own pipeline, which drops a
    remainder per group of documents). A batch whose stream is shorter than
    one sequence gives no row.
    """

    def pack(batch: Mapping[str, Sequence[Any]]) -> dict[str, list[list[int]]]:
        packed = pack_documents(
            batch[column],
            block_size,
            separator_id=separator_id,
            bos_id=bos_id,
            eos_id=eos_id,
        )
        return {"input_ids": packed.sequences}

    return pack


def tokenize_documents(tokenizer: Any, texts: Sequence[str]) -> list[list[int]]:
    """The token ids of each text, without special tokens, in order.

    ``tokenizer`` is a transformers tokenizer (called on the list) or a
    ``tokenizers.Tokenizer`` (``encode_batch``). The methods DLMKit
    reproduces add their own tokens with the packing functions, never
    through the tokenizer.
    """
    if isinstance(texts, str):
        raise TypeError("texts must be a sequence of strings, not a string")
    encode_batch = getattr(tokenizer, "encode_batch", None)
    if callable(encode_batch):
        return [e.ids for e in encode_batch(list(texts), add_special_tokens=False)]
    return [
        list(ids)
        for ids in tokenizer(list(texts), add_special_tokens=False)["input_ids"]
    ]
