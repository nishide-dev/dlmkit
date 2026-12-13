"""The rows of the zero-shot suite, as pure functions.

Each dataset is one stream: its documents (detokenized, then encoded with
GPT-2's tokenizer without special tokens) are joined in order and cut into
pieces of ``length - 2`` tokens, each framed by EOS on both sides, and only
the tokens after the last full piece are dropped. Two variants:

- ``"bd3lms"``, the registered rows: the loader of the BD3-LMs zero-shot
  script (``kuleshov-group/bd3lms``, commit
  1c3e8f43d88dfbcee5ff2aa6932a9e74b31ae1d7; ``+data.insert_valid_eos=False``)
  adds nothing between documents, and that script evaluates MDLM with
  ``algo.ignore_bos`` true, so position 0 is context: never masked and
  never scored.
- ``"mdlm"``, the descriptive rows: MDLM's public code
  (``kuleshov-group/mdlm``, commit 22cd7e54c2f27c21971297ca6186c26896de8bb8)
  adds EOS after every document, which its paper (Suppl. D.5) says is not
  done, and scores every position.

The publishers' loaders drop a remainder per batch of a batched
``datasets.map`` in each process; one stream per dataset is the rule chosen
here instead, so that the rows do not depend on a machine's processor count.
"""

from collections.abc import Callable, Sequence
from typing import Any

from dlmkit.data import pack_documents

VARIANTS = ("bd3lms", "mdlm")


def document_ids(
    texts: Sequence[str],
    encode: Callable[[list[str]], list[list[int]]],
    detokenize: Callable[[str], str],
) -> list[list[int]]:
    """Each text detokenized, then encoded; ``encode`` takes the list of
    texts and returns their token ids without special tokens."""
    return encode([detokenize(text) for text in texts])


def zero_shot_rows(
    documents: Sequence[Sequence[int]], *, variant: str, eos: int, length: int
) -> dict[str, Any]:
    """The rows of one dataset, their target masks and the counts of the cut.

    Returns:
        ``input_ids`` (rows of ``length`` ids), ``target_mask`` (True where a
        position is scored) and ``counts`` (``documents``, ``stream_tokens``:
        the tokens of the stream including any EOS between documents but not
        the framing, ``dropped_tokens`` and ``rows``).

    Raises:
        ValueError: If the variant is unknown, or as ``pack_documents``.
    """
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
    separator = eos if variant == "mdlm" else None
    packed = pack_documents(
        documents, length, separator_id=separator, bos_id=eos, eos_id=eos
    )
    mask = [variant == "mdlm"] + [True] * (length - 1)
    return {
        "input_ids": packed.sequences,
        "target_mask": [list(mask) for _ in packed.sequences],
        "counts": {
            "documents": packed.documents,
            "stream_tokens": packed.tokens,
            "dropped_tokens": packed.dropped,
            "rows": len(packed.sequences),
        },
    }
