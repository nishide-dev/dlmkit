"""The text8 convention: the character vocabulary with the mask, the corpus
split in order, and the split cut into fixed-length sequences."""

import pytest

from dlmkit.data import (
    TEXT8_ALPHABET,
    TEXT8_MASK_TOKEN_ID,
    TEXT8_NUM_CHARACTERS,
    TEXT8_SPLITS,
    TEXT8_VOCAB_SIZE,
    decode_text8,
    encode_text8,
    text8_sequences,
)


def test_the_vocabulary_is_the_alphabet_then_the_mask() -> None:
    assert TEXT8_ALPHABET == "abcdefghijklmnopqrstuvwxyz "
    assert TEXT8_MASK_TOKEN_ID == 27
    assert TEXT8_VOCAB_SIZE == 28


def test_each_character_is_its_place_in_the_alphabet() -> None:
    ids = encode_text8("az b")
    assert list(ids) == [0, 25, 26, 1]
    assert list(encode_text8(b"az b")) == [0, 25, 26, 1]
    assert list(encode_text8(TEXT8_ALPHABET)) == list(range(27))


def test_decoding_inverts_encoding_and_shows_the_mask() -> None:
    text = "the quick brown fox"
    assert decode_text8(encode_text8(text)) == text
    assert decode_text8([0, TEXT8_MASK_TOKEN_ID, 1]) == "a?b"


@pytest.mark.parametrize("text", ["abC", "a.b", "naïve", "a\nb"])
def test_a_character_outside_the_alphabet_is_rejected(text: str) -> None:
    with pytest.raises(ValueError, match="not in the text8 alphabet"):
        encode_text8(text)


@pytest.mark.parametrize("ids", [[28], [-1], [0, 300]])
def test_an_id_outside_the_vocabulary_is_rejected(ids: list[int]) -> None:
    with pytest.raises(ValueError, match="outside"):
        decode_text8(ids)


def test_the_splits_are_the_corpus_in_order() -> None:
    assert TEXT8_NUM_CHARACTERS == 100_000_000
    assert TEXT8_SPLITS == {
        "train": (0, 90_000_000),
        "validation": (90_000_000, 95_000_000),
        "test": (95_000_000, 100_000_000),
    }


def _corpus() -> bytes:
    """A corpus of text8's size whose splits hold different letters, and whose
    validation split counts through the alphabet, so that every sequence's
    place in the split is visible."""
    pattern = TEXT8_ALPHABET.encode("ascii")
    size = 5_000_000
    validation_part = (pattern * (size // 27 + 1))[:size]
    return b"a" * 90_000_000 + validation_part + b"c" * 5_000_000


def test_a_split_is_cut_into_non_overlapping_sequences_in_order() -> None:
    corpus = _corpus()
    packed = text8_sequences(corpus, "validation", seq_len=256)
    # 5,000,000 characters: 19,531 full sequences, the last 64 dropped.
    assert len(packed.sequences) == 19_531
    assert packed.dropped == 64
    assert packed.tokens == 5_000_000
    assert packed.documents == 1
    expected = list(encode_text8(corpus[90_000_000 : 90_000_000 + 19_531 * 256]))
    assert [token for row in packed.sequences for token in row] == expected
    test = text8_sequences(corpus, "test", seq_len=1000)
    assert len(test.sequences) == 5_000
    assert all(token == 2 for token in test.sequences[0])


def test_text_and_bytes_give_the_same_sequences() -> None:
    corpus = _corpus()
    a = text8_sequences(corpus, "test", seq_len=4096)
    b = text8_sequences(corpus.decode("ascii"), "test", seq_len=4096)
    assert a == b


def test_a_corpus_of_another_size_or_an_unknown_split_is_rejected() -> None:
    with pytest.raises(ValueError, match="100000000 characters"):
        text8_sequences(b"abc", "train", seq_len=2)
    with pytest.raises(ValueError, match="split"):
        text8_sequences(_corpus(), "valid", seq_len=2)
