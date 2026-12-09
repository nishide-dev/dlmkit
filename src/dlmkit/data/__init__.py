"""Data for diffusion language models: the preprocessing that is part of a
method's definition, as pure functions.

- :func:`pack_documents` (:class:`Packed`): documents joined into a stream and
  cut into fixed-length sequences, with optional separator and framing
  tokens (the MDLM and SEDD conventions).
- :func:`truncate_and_pad`: rows as stored, cut and padded with an attention
  mask (the ELF convention).
- :func:`packing_map`: :func:`pack_documents` as a batched
  ``datasets.Dataset.map`` function.
- :func:`tokenize_documents`: token ids without special tokens.
- :class:`DiffusionLanguageModelCollator`: pads examples into a training batch of the
  composed model (also reachable as ``dlmkit.training.DiffusionLanguageModelCollator``).
- :class:`ShuffledBatches`: training batches in a seeded order per epoch,
  whose position is saved and restored (exact resumption with Lightning).
- :func:`load_hub_dataset` (extra ``datasets``): a Hub dataset at a fixed
  revision.
- text8: :func:`text8_sequences` cuts a split of the corpus into sequences,
  :func:`encode_text8` and :func:`decode_text8` map characters and token ids,
  and the ``TEXT8_*`` constants give the vocabulary, the splits and the
  file's SHA-256.
- :func:`sudoku_symmetry`, :func:`balanced_subset`, :class:`SudokuCollator`:
  Sudoku training data (the symmetry augmentation, a difficulty-balanced
  subset, and batches whose givens are context).

DLMKit does not hold or redistribute datasets, and nothing here adds noise
(the model's objective does, with an explicit generator). Each name is
imported when it is first used, so ``import dlmkit.data`` needs no extra.
"""

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    # The redundant aliases mark the names as re-exported.
    from dlmkit.data._collator import (
        DiffusionLanguageModelCollator as DiffusionLanguageModelCollator,
    )
    from dlmkit.data._hub import load_hub_dataset as load_hub_dataset
    from dlmkit.data._packing import Packed as Packed
    from dlmkit.data._packing import pack_documents as pack_documents
    from dlmkit.data._packing import packing_map as packing_map
    from dlmkit.data._packing import tokenize_documents as tokenize_documents
    from dlmkit.data._packing import truncate_and_pad as truncate_and_pad
    from dlmkit.data._shuffled import ShuffledBatches as ShuffledBatches
    from dlmkit.data._sudoku import SudokuCollator as SudokuCollator
    from dlmkit.data._sudoku import balanced_subset as balanced_subset
    from dlmkit.data._sudoku import sudoku_symmetry as sudoku_symmetry
    from dlmkit.data._text8 import TEXT8_ALPHABET as TEXT8_ALPHABET
    from dlmkit.data._text8 import TEXT8_MASK_TOKEN_ID as TEXT8_MASK_TOKEN_ID
    from dlmkit.data._text8 import TEXT8_NUM_CHARACTERS as TEXT8_NUM_CHARACTERS
    from dlmkit.data._text8 import TEXT8_SHA256 as TEXT8_SHA256
    from dlmkit.data._text8 import TEXT8_SPLITS as TEXT8_SPLITS
    from dlmkit.data._text8 import TEXT8_VOCAB_SIZE as TEXT8_VOCAB_SIZE
    from dlmkit.data._text8 import decode_text8 as decode_text8
    from dlmkit.data._text8 import encode_text8 as encode_text8
    from dlmkit.data._text8 import text8_sequences as text8_sequences

_DEFINED_IN = {
    "DiffusionLanguageModelCollator": "dlmkit.data._collator",
    "Packed": "dlmkit.data._packing",
    "ShuffledBatches": "dlmkit.data._shuffled",
    "SudokuCollator": "dlmkit.data._sudoku",
    "balanced_subset": "dlmkit.data._sudoku",
    "load_hub_dataset": "dlmkit.data._hub",
    "pack_documents": "dlmkit.data._packing",
    "packing_map": "dlmkit.data._packing",
    "sudoku_symmetry": "dlmkit.data._sudoku",
    "tokenize_documents": "dlmkit.data._packing",
    "truncate_and_pad": "dlmkit.data._packing",
    **{
        name: "dlmkit.data._text8"
        for name in (
            "TEXT8_ALPHABET",
            "TEXT8_MASK_TOKEN_ID",
            "TEXT8_NUM_CHARACTERS",
            "TEXT8_SHA256",
            "TEXT8_SPLITS",
            "TEXT8_VOCAB_SIZE",
            "decode_text8",
            "encode_text8",
            "text8_sequences",
        )
    },
}
"""The module that defines each public name, imported on first use."""

__all__ = sorted(_DEFINED_IN)


def __getattr__(name: str) -> Any:
    module = _DEFINED_IN.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
