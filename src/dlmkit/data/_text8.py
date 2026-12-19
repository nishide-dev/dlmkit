"""text8, the character-level benchmark of discrete diffusion: its vocabulary
and the way its corpus is split and cut into sequences.

text8 is the first 100,000,000 characters of an English Wikipedia dump,
reduced to the 26 lowercase letters and the space (Mahoney, "Large Text
Compression Benchmark", http://mattmahoney.net/dc/textdata.html). The
convention, the one of the recorded text8 validation results
(``docs/validation/by-use.md``):

- Vocabulary: character ``i`` of :data:`TEXT8_ALPHABET` is token id ``i``
  (27 characters); the mask of absorbing diffusion is id 27, which never
  occurs in the data (28 ids).
- Splits: the corpus in order, the first 90M characters for training, the
  next 5M for validation and the last 5M for test (Mikolov et al., 2012,
  "Subword Language Modeling with Neural Networks", Sec. 2.2; reused by
  Hoogeboom et al., 2021, and Austin et al., 2021, D3PM, with sequences of
  256 characters).
- Sequences: each split cut into non-overlapping pieces of ``seq_len``
  characters, nothing added, the trailing partial piece dropped; that is
  :func:`~dlmkit.data.pack_documents` with the split as one document and no
  added token.

Only the standard library is used. Encoded ids are ``bytes`` (one byte per
id), which index and iterate as integers and are cheap for the 100M
characters of the corpus.
"""

from collections.abc import Iterable

from dlmkit.data._packing import Packed, pack_documents

TEXT8_ALPHABET = "abcdefghijklmnopqrstuvwxyz "
"""The 27 characters of text8; character ``i`` is token id ``i``."""

TEXT8_MASK_TOKEN_ID = 27
"""The mask token of absorbing diffusion; it never occurs in the data."""

TEXT8_VOCAB_SIZE = 28
"""The 27 characters and the mask."""

TEXT8_NUM_CHARACTERS = 100_000_000
"""The size of the ``text8`` file, one byte per character."""

TEXT8_SHA256 = "6e890197040d37d85beb962ae1f041ff1d9a9ca8d20c7d99c85027eebf51dca7"
"""SHA-256 of the unpacked ``text8`` file (``text8.zip`` from
http://mattmahoney.net/dc/text8.zip)."""

TEXT8_SPLITS: dict[str, tuple[int, int]] = {
    "train": (0, 90_000_000),
    "validation": (90_000_000, 95_000_000),
    "test": (95_000_000, 100_000_000),
}
"""The characters ``[start, stop)`` of each split, in corpus order."""

_INVALID = 255
_ENCODE_TABLE = bytes(
    TEXT8_ALPHABET.index(chr(byte)) if chr(byte) in TEXT8_ALPHABET else _INVALID
    for byte in range(256)
)
_DECODE_CHARACTERS = TEXT8_ALPHABET + "?"


def _not_in_alphabet(character: str, position: int) -> ValueError:
    return ValueError(
        f"character {character!r} at position {position} is not in the text8 "
        "alphabet (a-z and space)"
    )


def encode_text8(text: str | bytes) -> bytes:
    """The token ids of ``text``, one byte per character (``bytes`` index and
    iterate as integers).

    Raises:
        ValueError: If ``text`` has a character other than ``a``-``z`` and the
            space.
    """
    if isinstance(text, str):
        try:
            data = text.encode("ascii")
        except UnicodeEncodeError as error:
            raise _not_in_alphabet(text[error.start], error.start) from error
    else:
        data = bytes(text)
    encoded = data.translate(_ENCODE_TABLE)
    position = encoded.find(_INVALID)
    if position != -1:
        raise _not_in_alphabet(chr(data[position]), position)
    return encoded


def decode_text8(ids: Iterable[int]) -> str:
    """The text of token ids; the mask is shown as ``?``.

    Raises:
        ValueError: If an id is outside ``[0, TEXT8_VOCAB_SIZE)``.
    """
    characters = []
    for position, token in enumerate(ids):
        index = int(token)
        if not 0 <= index < TEXT8_VOCAB_SIZE:
            raise ValueError(
                f"token id {index} at position {position} is outside "
                f"[0, {TEXT8_VOCAB_SIZE})"
            )
        characters.append(_DECODE_CHARACTERS[index])
    return "".join(characters)


def text8_sequences(corpus: str | bytes, split: str, *, seq_len: int = 256) -> Packed:
    """The sequences of one split of the text8 corpus.

    The split's characters (:data:`TEXT8_SPLITS`) are encoded and cut by
    :func:`~dlmkit.data.pack_documents` as one document with no added token:
    non-overlapping pieces of ``seq_len`` ids, in order, the trailing partial
    piece dropped (``Packed.dropped``). With ``seq_len=256`` the splits give
    351,562, 19,531 and 19,531 sequences.

    The corpus is checked for its size only; compare the file with
    :data:`TEXT8_SHA256` to know it is text8.

    Args:
        corpus: The whole ``text8`` file, as text or bytes.
        split: ``"train"``, ``"validation"`` or ``"test"``.
        seq_len: Characters per sequence.

    Raises:
        ValueError: If the corpus does not have
            :data:`TEXT8_NUM_CHARACTERS` characters, the split is unknown,
            ``seq_len`` is not positive, or a character is outside the
            alphabet.
    """
    if split not in TEXT8_SPLITS:
        raise ValueError(f"split must be one of {sorted(TEXT8_SPLITS)}, got {split!r}")
    if len(corpus) != TEXT8_NUM_CHARACTERS:
        raise ValueError(
            f"the text8 corpus has {TEXT8_NUM_CHARACTERS} characters, got {len(corpus)}"
        )
    start, stop = TEXT8_SPLITS[split]
    return pack_documents([encode_text8(corpus[start:stop])], seq_len)
