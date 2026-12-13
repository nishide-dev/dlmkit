"""The data of the zero-shot comparison: the detokenizers, the rows of the
two code variants, and the dataset sources with PTB read only on request.
Fixed strings, synthetic token ids and a stand-in loader, CPU only."""

import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "zero_shot"
ORDER = ["ptb", "wikitext", "lm1b", "lambada", "ag_news", "pubmed", "arxiv"]


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        f"zero_shot_{name}", EXPERIMENT / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def detokenize() -> ModuleType:
    return _load("detokenize")


@pytest.fixture(scope="module")
def rows() -> ModuleType:
    return _load("rows")


@pytest.fixture(scope="module")
def data() -> ModuleType:
    return _load("data")


# The detokenizers.


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("the company 's shares", "the company's shares"),
        ("they were n't sold", "they weren't sold"),
        ("the boys ' toys", "the boys' toys"),
        ("a \\/ b", "a / b"),
        ("rose N N to $ N .", "rose 1 1 to $1 ."),
        ("item # N here", "item #1 here"),
        ("an <unk> plant", "an ? plant"),
        ("a \n b", "a\nb"),
        ("", ""),
    ],
)
def test_the_ptb_rules(detokenize: ModuleType, text: str, expected: str) -> None:
    assert detokenize.DETOKENIZERS["ptb"](text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("see http : / / www.x.com now", "see http://www.x.com now"),
        ("see https : / / x.org now", "see https://x.org now"),
        ("He 's here .", "He's here."),
        ("Is it ? Yes ! Done , ok : fine ; end", "Is it? Yes! Done, ok: fine; end"),
        ('he said " hi there " and ( a b ) [ c ]', 'he said "hi there" and (a b) [c]'),
        ("' quoted words ' here", "'quoted words' here"),
        ("costs $ 5 or £ 3 .", "costs $5 or £3."),
        ("a / b", "a/b"),
        ("end ?", "end?"),
        ("wow !", "wow!"),
        ("", ""),
    ],
)
def test_the_lm1b_rules(detokenize: ModuleType, text: str, expected: str) -> None:
    assert detokenize.DETOKENIZERS["lm1b"](text) == expected


def test_the_lambada_rule(detokenize: ModuleType) -> None:
    rule = detokenize.DETOKENIZERS["lambada"]
    assert rule("  “Hi,” she said.  ") == '\n"Hi," she said.'
    assert rule("") == "\n"


def test_the_wikitext_rules_are_the_sedd_experiments(detokenize: ModuleType) -> None:
    assert detokenize.DETOKENIZERS["wikitext"]("a 3 @-@ year deal") == "a 3-year deal"
    assert detokenize.DETOKENIZERS["wikitext"](" = = Heading = = \n") == (
        " == Heading ==\n"
    )


def test_scientific_papers_take_the_wikitext_then_the_lm1b_rules(
    detokenize: ModuleType,
) -> None:
    rule = detokenize.DETOKENIZERS["scientific_papers"]
    # WikiText joins "3 @-@ year" and ", "; LM1B then attaches the final ".".
    assert rule("a 3 @-@ year deal , and so .") == "a 3-year deal, and so."


def test_ag_news_has_no_detokenizer(detokenize: ModuleType, data: ModuleType) -> None:
    # The registered rows follow the BD3-LMs loader, which applies none to
    # AG News (the papers say the WikiText and LM1B rules are applied).
    assert data.CONFIG["datasets"]["ag_news"]["detokenizer"] is None
    assert detokenize.detokenizer_for(None)("a , b") == "a , b"


def test_each_dataset_names_its_registered_detokenizer(
    detokenize: ModuleType, data: ModuleType
) -> None:
    names = {key: spec["detokenizer"] for key, spec in data.CONFIG["datasets"].items()}
    assert names == {
        "ptb": "ptb",
        "wikitext": "wikitext",
        "lm1b": "lm1b",
        "lambada": "lambada",
        "ag_news": None,
        "pubmed": "scientific_papers",
        "arxiv": "scientific_papers",
    }
    for name in names.values():
        assert callable(detokenize.detokenizer_for(name))


def test_an_unknown_detokenizer_is_refused(detokenize: ModuleType) -> None:
    with pytest.raises(ValueError, match="unknown detokenizer"):
        detokenize.detokenizer_for("c4")


# The rows.


def _encode(texts: list[str]) -> list[list[int]]:
    return [[100 + len(word) for word in text.split()] for text in texts]


def test_documents_are_detokenized_then_encoded(rows: ModuleType) -> None:
    ids = rows.document_ids(["a , b", "ccc"], _encode, lambda t: t.replace(" ,", ","))
    assert ids == [[102, 101], [103]]


def test_the_bd3lms_rows_frame_each_piece_and_add_nothing_between_documents(
    rows: ModuleType,
) -> None:
    built = rows.zero_shot_rows(
        [[1, 2, 3], [4, 5], [], [6, 7, 8, 10]], variant="bd3lms", eos=9, length=6
    )
    assert built["input_ids"] == [[9, 1, 2, 3, 4, 9], [9, 5, 6, 7, 8, 9]]
    # Position 0 is context: never masked and never scored.
    assert built["target_mask"] == [[False] + [True] * 5] * 2
    assert built["counts"] == {
        "documents": 4,
        "stream_tokens": 9,
        "dropped_tokens": 1,
        "rows": 2,
    }


def test_the_mdlm_rows_put_eos_after_every_document(rows: ModuleType) -> None:
    built = rows.zero_shot_rows(
        [[1, 2, 3], [4, 5], [], [6, 7, 8, 10]], variant="mdlm", eos=9, length=6
    )
    assert built["input_ids"] == [
        [9, 1, 2, 3, 9, 9],
        [9, 4, 5, 9, 9, 9],
        [9, 6, 7, 8, 10, 9],
    ]
    # Every position is scored.
    assert built["target_mask"] == [[True] * 6] * 3
    assert built["counts"] == {
        "documents": 4,
        "stream_tokens": 13,
        "dropped_tokens": 1,
        "rows": 3,
    }


def test_one_stream_drops_only_its_final_remainder(rows: ModuleType) -> None:
    # Many short documents: a per-batch cut would drop several remainders.
    documents = [[i, i + 1, i + 2] for i in range(1, 300, 3)]
    built = rows.zero_shot_rows(documents, variant="bd3lms", eos=0, length=10)
    assert built["counts"]["stream_tokens"] == 300
    assert built["counts"]["dropped_tokens"] == 300 % 8
    assert len(built["input_ids"]) == 300 // 8
    flat = [token for row in built["input_ids"] for token in row[1:-1]]
    assert flat == list(range(1, 300))[: 37 * 8]


def test_a_stream_shorter_than_one_row_gives_no_row(rows: ModuleType) -> None:
    built = rows.zero_shot_rows([[1, 2]], variant="bd3lms", eos=9, length=6)
    assert built["input_ids"] == []
    assert built["target_mask"] == []
    assert built["counts"]["dropped_tokens"] == 2


def test_an_unknown_variant_is_refused(rows: ModuleType) -> None:
    with pytest.raises(ValueError, match="unknown variant"):
        rows.zero_shot_rows([[1]], variant="duo", eos=9, length=6)


def test_the_registered_rows_are_gpt2_rows_of_1024(data: ModuleType) -> None:
    assert data.CONFIG["rows"] == {
        "variant": "bd3lms",
        "descriptive_variant": "mdlm",
        "sequence_length": 1024,
        "eos_token_id": 50256,
        "tokenizer": "openai-community/gpt2",
        "tokenizer_revision": "607a30d783dfa663caf39e06633721c8d4cfcd7e",
    }


# The sources.


class _Fetch:
    """A stand-in for the Hub download: writes the given text as the file
    and returns its path."""

    def __init__(self, directory: Path, content: bytes) -> None:
        self.directory = directory
        self.content = content
        self.calls: list[tuple[str, str, str]] = []

    def __call__(self, repository: str, filename: str, revision: str) -> Path:
        self.calls.append((repository, filename, revision))
        path = self.directory / filename.replace("/", "_")
        path.write_bytes(self.content)
        return path


def _jsonl(texts: list[str], column: str = "text") -> bytes:
    return "".join(json.dumps({column: t}) + "\n" for t in texts).encode()


def _spec(data: ModuleType, name: str, content: bytes, rows: int) -> dict[str, Any]:
    spec = dict(data.CONFIG["datasets"][name])
    spec.update(
        file_sha256=hashlib.sha256(content).hexdigest(), format="jsonl", rows=rows
    )
    return spec


def test_the_datasets_are_the_seven_of_the_suite_in_order(data: ModuleType) -> None:
    assert list(data.CONFIG["datasets"]) == ORDER


# Each source, pinned independently of the configuration: repository,
# commit, file, its SHA-256, format, column and rows.
PINNED = {
    "ptb": (
        "ptb-text-only/ptb_text_only",
        "6407078f2e6eef147f4a2f2a81ef599f24fc5dfb",
        "penn_treebank/validation/0000.parquet",
        "9787220efe21c65cb730635963e7398933f23889c37cfcb50d728f2e59ac7c8f",
        "parquet",
        "sentence",
        3370,
    ),
    "wikitext": (
        "Salesforce/wikitext",
        "b08601e04326c79dfdd32d625aee71d232d685c3",
        "wikitext-103-raw-v1/validation-00000-of-00001.parquet",
        "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
        "parquet",
        "text",
        3760,
    ),
    "lm1b": (
        "billion-word-benchmark/lm1b",
        "8d52bfd3cc2819fc1166dbb8144c328e2690de3e",
        "plain_text/test/0000.parquet",
        "d3c7b4b2a48c24e9ae8353d6316dbac1453b08f2d870da9fa096c941e8f4cc8a",
        "parquet",
        "text",
        306688,
    ),
    "lambada": (
        "EleutherAI/lambada_openai",
        "900124bf3b8235c6daf21033af9948b3f07346c4",
        "data/lambada_test.jsonl",
        "4aa8d02cd17c719165fc8a7887fddd641f43fcafa4b1c806ca8abc31fabdb226",
        "jsonl",
        "text",
        5153,
    ),
    "ag_news": (
        "fancyzhx/ag_news",
        "eb185aade064a813bc0b7f42de02595523103ca4",
        "data/test-00000-of-00001.parquet",
        "71de87ec66bc5737752a2502204dfa6d7fe9856ade3ea444dc6317789a4f13fb",
        "parquet",
        "text",
        7600,
    ),
    "pubmed": (
        "armanc/scientific_papers",
        "7f5bfeb7a71b609db0e95221fde3a149a227dd11",
        "pubmed/validation/0000.parquet",
        "670bccf56f105ef70dc1c2c6765a27e890d9b016aada363a39eacbe37633cecf",
        "parquet",
        "article",
        6633,
    ),
    "arxiv": (
        "armanc/scientific_papers",
        "7f5bfeb7a71b609db0e95221fde3a149a227dd11",
        "arxiv/partial-validation/0000.parquet",
        "5bec8c3b8afc055d08ffa3cd4e6336351538eb3fbeae4077b551c0236d6f70f7",
        "parquet",
        "article",
        6436,
    ),
}


@pytest.mark.parametrize("name", ORDER)
def test_every_source_is_pinned(data: ModuleType, name: str) -> None:
    spec = data.CONFIG["datasets"][name]
    keys = ("repository", "revision", "file", "file_sha256", "format", "column")
    assert (*(spec[k] for k in keys), spec["rows"]) == PINNED[name]


@pytest.mark.parametrize("name", [n for n in ORDER if n != "ptb"])
def test_a_source_is_read_at_its_commit(
    data: ModuleType, name: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    content = _jsonl(["x", "y"], data.CONFIG["datasets"][name]["column"])
    monkeypatch.setitem(data.CONFIG["datasets"], name, _spec(data, name, content, 2))
    fetch = _Fetch(tmp_path, content)
    assert data.load_texts(name, fetch=fetch) == ["x", "y"]
    spec = data.CONFIG["datasets"][name]
    assert fetch.calls == [(spec["repository"], spec["file"], spec["revision"])]


def test_another_file_is_refused(
    data: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    content = _jsonl(["x"])
    monkeypatch.setitem(
        data.CONFIG["datasets"], "lambada", _spec(data, "lambada", content, 1)
    )
    with pytest.raises(ValueError, match="SHA-256"):
        data.load_texts("lambada", fetch=_Fetch(tmp_path, _jsonl(["z"])))


def test_another_number_of_rows_is_refused(
    data: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    content = _jsonl(["x", "y"])
    monkeypatch.setitem(
        data.CONFIG["datasets"], "lambada", _spec(data, "lambada", content, 3)
    )
    with pytest.raises(ValueError, match="rows"):
        data.load_texts("lambada", fetch=_Fetch(tmp_path, content))


def test_a_parquet_source_is_read_by_its_column(
    data: ModuleType, tmp_path: Path
) -> None:
    pyarrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    path = tmp_path / "rows.parquet"
    parquet.write_table(pyarrow.table({"article": ["a", "b"], "other": [1, 2]}), path)
    assert data.read_texts(path, "parquet", "article") == ["a", "b"]


def test_ptb_is_refused_unless_enabled(
    data: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    content = _jsonl(["x"], "sentence")
    monkeypatch.setitem(data.CONFIG["datasets"], "ptb", _spec(data, "ptb", content, 1))
    fetch = _Fetch(tmp_path, content)
    with pytest.raises(PermissionError, match="enable_ptb"):
        data.load_texts("ptb", fetch=fetch)
    assert fetch.calls == []
    assert data.load_texts("ptb", enable_ptb=True, fetch=fetch) == ["x"]


def test_ptb_is_the_only_source_that_needs_enabling(data: ModuleType) -> None:
    flags = {name: spec["opt_in"] for name, spec in data.CONFIG["datasets"].items()}
    assert flags == {name: name == "ptb" for name in ORDER}


def test_an_unknown_dataset_is_refused(data: ModuleType, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown dataset"):
        data.load_texts("c4", fetch=_Fetch(tmp_path, b""))
