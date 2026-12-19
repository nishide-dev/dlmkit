"""The two LM1B row rules (bert-base-uncased, length 128), as pure functions
on the token ids of each sentence without special tokens.

- Padded, one sentence per row (MDLM, arXiv:2406.07524v2, Suppl. D.4): what
  MDLM's code (``kuleshov-group/mdlm``, commit
  22cd7e54c2f27c21971297ca6186c26896de8bb8, ``data=lm1b``) gets from the
  tokenizer with ``max_length=128, padding="max_length", truncation=True``:
  ``[CLS]``, the sentence cut to ``length - 2`` ids, ``[SEP]``, then
  ``[PAD]``; the attention mask marks ``[CLS]``, the sentence and ``[SEP]``.
  In MDLM's code the padding positions are noised and seen by the network
  but not scored; DLMKit's likelihood estimate neither attends to nor scores
  padding, so a padded value from DLMKit is a different quantity.
- Packed (BD3-LMs, arXiv:2503.09573v3, Suppl. C.1): ``[SEP]`` after every
  sentence, the sentences joined into one stream and cut into pieces of
  ``length - 2`` ids, each framed by ``[CLS]`` and ``[SEP]`` (MDLM's code's
  wrapping with BERT's ``[CLS]`` and ``[SEP]`` as its BOS and EOS), and only
  the tokens after the last full piece dropped.

These rules are the data side of the convention
(``docs/concepts/evaluation/benchmarks.md``, "LM1B"); the padded rule builds
the rows of ``experiments/udlm_lm1b_bound``.
"""

from collections.abc import Sequence
from typing import Any

from dlmkit.data import pack_documents

CLS_ID = 101
SEP_ID = 102
PAD_ID = 0
LENGTH = 128


def padded_rows(
    sentences: Sequence[Sequence[int]],
    *,
    length: int = LENGTH,
    cls: int = CLS_ID,
    sep: int = SEP_ID,
    pad: int = PAD_ID,
) -> dict[str, Any]:
    """One row per sentence: ``input_ids``, ``attention_mask`` and
    ``truncated``, the number of sentences cut.

    Raises:
        ValueError: If ``length`` leaves no room for a token besides
            ``[CLS]`` and ``[SEP]``.
    """
    if isinstance(length, bool) or not isinstance(length, int) or length < 3:
        raise ValueError(f"length must be an integer of at least 3, got {length!r}")
    body = length - 2
    input_ids: list[list[int]] = []
    attention_mask: list[list[int]] = []
    truncated = 0
    for sentence in sentences:
        ids = [int(token) for token in sentence]
        truncated += len(ids) > body
        row = [cls, *ids[:body], sep]
        padding = length - len(row)
        input_ids.append(row + [pad] * padding)
        attention_mask.append([1] * len(row) + [0] * padding)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "truncated": truncated,
    }


def packed_rows(
    sentences: Sequence[Sequence[int]],
    *,
    length: int = LENGTH,
    cls: int = CLS_ID,
    sep: int = SEP_ID,
) -> dict[str, Any]:
    """The packed rows: ``input_ids`` and ``counts`` (``documents``,
    ``stream_tokens`` including the ``[SEP]`` after each sentence,
    ``dropped_tokens`` and ``rows``).

    Raises:
        ValueError: As ``dlmkit.data.pack_documents``.
    """
    packed = pack_documents(sentences, length, separator_id=sep, bos_id=cls, eos_id=sep)
    return {
        "input_ids": packed.sequences,
        "counts": {
            "documents": packed.documents,
            "stream_tokens": packed.tokens,
            "dropped_tokens": packed.dropped,
            "rows": len(packed.sequences),
        },
    }
