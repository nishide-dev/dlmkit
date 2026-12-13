"""The two LM1B row rules: one padded sentence per row, and sentences packed
into framed rows. Synthetic token ids, CPU only."""

import importlib.util
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "experiments" / "lm1b" / "rows.py"
CLS, SEP, PAD = 101, 102, 0


@pytest.fixture(scope="module")
def rows() -> ModuleType:
    spec = importlib.util.spec_from_file_location("lm1b_rows", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_bert_ids_are_the_defaults(rows: ModuleType) -> None:
    assert (rows.CLS_ID, rows.SEP_ID, rows.PAD_ID, rows.LENGTH) == (101, 102, 0, 128)


def test_padded_rows_frame_each_sentence_and_pad_on_the_right(
    rows: ModuleType,
) -> None:
    built = rows.padded_rows([[5, 6], [7, 8, 9, 10], []], length=6)
    assert built["input_ids"] == [
        [CLS, 5, 6, SEP, PAD, PAD],
        [CLS, 7, 8, 9, 10, SEP],
        [CLS, SEP, PAD, PAD, PAD, PAD],
    ]
    # [CLS] and [SEP] are scored; padding is not.
    assert built["attention_mask"] == [
        [1, 1, 1, 1, 0, 0],
        [1, 1, 1, 1, 1, 1],
        [1, 1, 0, 0, 0, 0],
    ]


def test_a_long_sentence_is_cut_and_keeps_its_sep(rows: ModuleType) -> None:
    built = rows.padded_rows([[1, 2, 3, 4, 5, 6, 7]], length=6)
    assert built["input_ids"] == [[CLS, 1, 2, 3, 4, SEP]]
    assert built["truncated"] == 1


def test_packed_rows_put_sep_after_each_sentence_and_frame_each_piece(
    rows: ModuleType,
) -> None:
    built = rows.packed_rows([[5, 6], [7, 8, 9], [10]], length=6)
    # Stream 5 6 SEP 7 8 9 SEP 10 SEP: two pieces of four, one token left.
    assert built["input_ids"] == [[CLS, 5, 6, SEP, 7, SEP], [CLS, 8, 9, SEP, 10, SEP]]
    assert built["counts"] == {
        "documents": 3,
        "stream_tokens": 9,
        "dropped_tokens": 1,
        "rows": 2,
    }


def test_the_lengths_must_leave_room(rows: ModuleType) -> None:
    with pytest.raises(ValueError, match="length"):
        rows.padded_rows([[1]], length=2)
    with pytest.raises(ValueError):
        rows.packed_rows([[1]], length=2)
