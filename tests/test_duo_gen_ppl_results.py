"""The committed records of the registered Duo generative-perplexity
comparison.

The chunk records are those of every registered chunk of the main run and of
the float32 pair, made under the committed registration and the pilot's code
digest, by one invocation; the committed judgement is the one recomputed
from them; and every figure of the result on the documentation pages, and
the environment they state, is the one these records give (the environment
is the same in every chunk record). The tokens files are not committed
(each chunk record names their SHA-256), so the recomputation leaves out
every check of them; the judgement made those checks when it was written.
The values in the records are not recomputed (that would mean generating and
scoring again). CPU only; no network, no git."""

import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiments" / "duo_gen_ppl"
REGISTERED = EXPERIMENT / "registered"
RESULTS = REGISTERED / "results"
DOCS = ROOT / "docs"
BENCHMARKS = DOCS / "concepts" / "evaluation" / "benchmarks.md"
VALIDATION = DOCS / "validation.md"
MODEL_PAGE = DOCS / "models" / "udlm-and-duo.md"
RELEASE_NOTE = DOCS / "releases" / "unreleased.md"
README = ROOT / "experiments" / "README.md"
BENCHMARKS_RESULT = "### Result of the registered run (Duo, 128 steps)"
VALIDATION_SECTION = (
    "## Duo against its paper's Table 5 with 128 steps "
    "(generative perplexity and entropy)"
)
RELEASE_ITEM = (
    "**The registered comparison of Duo's generative perplexity and entropy "
    "at `T = 128` with its paper, and its result.**"
)
RUNS = ("main", "pair")


def _json(path: Path) -> Any:
    return json.loads(path.read_text())


@pytest.fixture
def rule() -> ModuleType:
    # Loaded afresh for each test, so that a patched function stays local.
    spec = importlib.util.spec_from_file_location(
        "duo_gen_ppl_results_rule", EXPERIMENT / "rule.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def registration() -> tuple[dict[str, Any], str]:
    content = (REGISTERED / "registration.json").read_bytes()
    return json.loads(content), hashlib.sha256(content).hexdigest()


@pytest.fixture(scope="module")
def chunks() -> dict[str, dict[int, Any]]:
    return {
        run: {
            int(path.stem.removeprefix("chunk-")): _json(path)
            for path in (RESULTS / run).glob("chunk-*.json")
        }
        for run in RUNS
    }


@pytest.fixture(scope="module")
def judgement() -> dict[str, Any]:
    return _json(RESULTS / "judgement.json")


def test_the_results_hold_only_the_expected_records(
    registration: tuple[dict[str, Any], str],
) -> None:
    registered, _ = registration
    names = sorted(
        path.relative_to(RESULTS).as_posix()
        for path in RESULTS.rglob("*")
        if path.is_file()
    )
    expected = ["invocation-1.json", "judgement.json"]
    for run in RUNS:
        sizes = registered["runs"][run]["chunk_sizes"]
        expected += [f"{run}/chunk-{b}.json" for b in range(len(sizes))]
    assert names == sorted(expected)


def test_every_chunk_was_made_under_the_registration_and_the_pilots_code(
    registration: tuple[dict[str, Any], str], chunks: dict[str, dict[int, Any]]
) -> None:
    registered, digest = registration
    pilot = _json(REGISTERED / "pilot.json")
    records = [record for run in chunks.values() for record in run.values()]
    assert {record["registration_sha256"] for record in records} == {digest}
    assert {record["code_digest"] for record in records} == {pilot["code_digest"]}
    assert registered["code_digest"] == pilot["code_digest"]
    assert {r["precision"] for r in chunks["main"].values()} == {"publisher_bf16"}
    assert {r["precision"] for r in chunks["pair"].values()} == {"fp32"}


def test_one_invocation_completed_both_runs(
    registration: tuple[dict[str, Any], str],
) -> None:
    _, digest = registration
    invocation = _json(RESULTS / "invocation-1.json")
    assert invocation["registration_sha256"] == digest
    assert invocation["attempted"] == invocation["completed"] == list(RUNS)
    assert invocation["kept"] == []
    assert invocation["raised"] == {}
    assert invocation["notes"] == {}
    assert invocation["temporaries_ignored"] == []


def test_the_judgement_is_the_one_recomputed_from_the_records(
    rule: ModuleType,
    registration: tuple[dict[str, Any], str],
    chunks: dict[str, dict[int, Any]],
    judgement: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registered, digest = registration
    # The tokens files are not committed: every check of them is left out.
    monkeypatch.setattr(rule, "tokens_mismatches", lambda *args: [])
    found = rule.judge(registered, digest, chunks, {}, {})
    assert rule.normalized({**found, "notes": []}) == judgement
    assert judgement["statuses"] == {
        "duo/gen_ppl": "no verdict",
        "duo/entropy": "consistent",
    }
    gen_ppl = judgement["verdicts"]["gen_ppl"]
    assert gen_ppl["reason"] == "estimated relative standard error above the gate"
    assert gen_ppl["pair"] is None and gen_ppl["category_main"] is None


def _percent(value: float, *, sign: bool = False) -> str:
    return f"{value * 100:+.3f}%" if sign else f"{value * 100:.3f}%"


def _figures(
    judgement: dict[str, Any], registration: tuple[dict[str, Any], str]
) -> dict[str, str]:
    registered, _ = registration
    gen_ppl = judgement["verdicts"]["gen_ppl"]
    entropy = judgement["verdicts"]["entropy"]
    pair = entropy["pair"]
    predicted = registered["runs"]["main"]["predicted"]["gen_ppl"]
    runs = judgement["runs"]
    difference = entropy["precision_difference"]
    return {
        "g_samples": str(gen_ppl["samples"]),
        "g_value": f"{gen_ppl['value']:.2f}",
        "g_rse": _percent(gen_ppl["relative_standard_error"]),
        "g_published": f"{gen_ppl['published']:g}",
        "g_d": _percent(gen_ppl["d"], sign=True),
        "g_status": f"**{gen_ppl['status']}**",
        "g_gate": f"gate of {registered['bands']['gen_ppl']['gate'] * 100:g}%",
        "g_predicted": f"predicted {_percent(predicted['relative_standard_error'])}",
        "g_tokens": f"{gen_ppl['scored_tokens']:,} scored tokens",
        "e_samples": str(entropy["samples"]),
        "e_value": f"{entropy['value']:.4f}",
        "e_rse": _percent(entropy["relative_standard_error"]),
        "e_published": f"{entropy['published']:g}",
        "e_d": _percent(entropy["d"], sign=True),
        "e_category": entropy["category_main"],
        "e_status": f"**{entropy['status']}**",
        "e_gate": f"gate of {registered['bands']['entropy']['gate'] * 100:g}%",
        "e_band": f"band of {_percent(entropy['bands']['consistent'])}",
        "e_band_short": f"band of {entropy['bands']['consistent'] * 100:g}%",
        "p_samples": str(pair["samples"]),
        "p_value": f"{pair['value']:.4f}",
        "p_rse": _percent(pair["relative_standard_error"]),
        "p_d": _percent(entropy["d_pair"], sign=True),
        "p_category": entropy["category_pair"],
        "difference": _percent(difference["relative"], sign=True),
        "difference_se": f"standard error of {_percent(difference['standard_error'])}",
        "truncated": (
            f"{runs['main']['truncated_texts']} of the main run's samples "
            f"({runs['main']['dropped_tokens']} tokens dropped) and "
            f"{runs['pair']['truncated_texts']} of the pair's "
            f"({runs['pair']['dropped_tokens']} tokens dropped)"
        ),
        "main_chunks": f"{len(registered['runs']['main']['chunk_sizes'])} chunks",
        "pair_chunks": f"{len(registered['runs']['pair']['chunk_sizes'])} chunks",
        "summary": judgement["summary"],
    }


def _section(path: Path, heading: str) -> str:
    text = path.read_text()
    assert heading in text, f"{path.name}: no {heading!r}"
    level = len(heading.split(" ", 1)[0])
    body = text.split(heading, 1)[1]
    for depth in range(2, level + 1):
        body = body.split(f"\n{'#' * depth} ", 1)[0]
    return body


def _item(path: Path, start: str) -> str:
    text = path.read_text()
    assert start in text, f"{path.name}: no {start!r}"
    return text.split(start, 1)[1].split("\n- **", 1)[0]


def _benchmarks() -> str:
    return _section(BENCHMARKS, BENCHMARKS_RESULT)


def _validation() -> str:
    return _section(VALIDATION, VALIDATION_SECTION)


def _table_rows(text: str) -> list[str]:
    lines = [line for line in text.splitlines() if line.startswith("| ")]
    return [line for line in lines[1:] if not line.startswith("|---")]


def test_the_benchmarks_table_holds_exactly_the_judged_rows(
    judgement: dict[str, Any], registration: tuple[dict[str, Any], str]
) -> None:
    f = _figures(judgement, registration)
    rows = [
        f"| Gen PPL | main | {f['g_samples']} | {f['g_value']} | {f['g_rse']} | "
        f"{f['g_published']} | {f['g_d']} | none (above the gate) | {f['g_status']} |",
        f"| Entropy | main | {f['e_samples']} | {f['e_value']} | {f['e_rse']} | "
        f"{f['e_published']} | {f['e_d']} | {f['e_category']} | {f['e_status']} |",
        f"| Entropy | pair | {f['p_samples']} | {f['p_value']} | {f['p_rse']} | "
        f"{f['e_published']} | {f['p_d']} | {f['p_category']} | {f['e_status']} |",
    ]
    assert _table_rows(_benchmarks()) == rows


def test_the_validation_table_holds_exactly_the_judged_rows(
    judgement: dict[str, Any], registration: tuple[dict[str, Any], str]
) -> None:
    f = _figures(judgement, registration)
    rows = [
        f"| Gen PPL | {f['g_value']} | {f['g_rse']} | {f['g_published']} | "
        f"{f['g_d']} | {f['g_status']} |",
        f"| Entropy | {f['e_value']} | {f['e_rse']} | {f['e_published']} | "
        f"{f['e_d']} | {f['e_status']} |",
    ]
    assert _table_rows(_validation()) == rows


PAGES = {
    "benchmarks": (
        _benchmarks,
        [
            "g_gate",
            "g_predicted",
            "g_tokens",
            "g_rse",
            "g_d",
            "e_rse",
            "e_gate",
            "e_band",
            "difference",
            "difference_se",
            "truncated",
            "main_chunks",
            "pair_chunks",
            "summary",
        ],
    ),
    "validation": (
        _validation,
        [
            "g_rse",
            "g_gate",
            "g_predicted",
            "p_value",
            "p_d",
            "e_band_short",
            "summary",
        ],
    ),
    "model page": (
        lambda: MODEL_PAGE.read_text().split("\n## ", 1)[0],
        [
            "e_status",
            "e_value",
            "e_d",
            "e_band_short",
            "g_status",
            "g_rse",
            "g_gate",
            "g_value",
        ],
    ),
    "release note": (
        lambda: _item(RELEASE_NOTE, RELEASE_ITEM),
        [
            "e_status",
            "e_value",
            "e_d",
            "e_band_short",
            "g_status",
            "g_rse",
            "g_gate",
            "g_value",
        ],
    ),
}


@pytest.mark.parametrize("page", sorted(PAGES))
def test_the_pages_state_the_judged_figures(
    page: str, judgement: dict[str, Any], registration: tuple[dict[str, Any], str]
) -> None:
    read, keys = PAGES[page]
    text = read()
    figures = _figures(judgement, registration)
    missing = [f"{key}: {figures[key]}" for key in keys if figures[key] not in text]
    assert not missing, f"{page}: {missing}"


@pytest.mark.parametrize("page", sorted(PAGES))
def test_no_page_gives_the_generative_perplexity_a_category(page: str) -> None:
    read, _ = PAGES[page]
    text = read().lower()
    for claim in (
        "gen ppl is consistent",
        "generative perplexity is consistent",
        "generative perplexity is close",
        "generative perplexity agrees",
    ):
        assert claim not in text, f"{page}: {claim!r}"


def test_the_pages_state_that_nothing_was_rerun_or_changed() -> None:
    sentence = "No rerun was made and nothing in the rule was changed"
    assert sentence in _benchmarks()
    assert sentence in _validation()
    assert "no rerun or change of the rule followed" in _item(
        RELEASE_NOTE, RELEASE_ITEM
    )


def _environment(chunks: dict[str, dict[int, Any]]) -> dict[str, Any]:
    environments = [
        json.dumps(record["environment"], sort_keys=True)
        for run in chunks.values()
        for record in run.values()
    ]
    assert len(environments) == 96
    assert len(set(environments)) == 1
    return json.loads(environments[0])


@pytest.mark.parametrize("page", ["benchmarks", "validation"])
def test_the_pages_state_the_recorded_environment(
    page: str, chunks: dict[str, dict[int, Any]]
) -> None:
    environment = _environment(chunks)
    versions = environment["versions"]
    assert set(environment) == {"versions", "gpu", "cuda"}
    text = _benchmarks() if page == "benchmarks" else _validation()
    expected = [
        f"one {environment['gpu']} GPU",
        f"Python {versions['python']}",
        f"torch {versions['torch']} (CUDA {environment['cuda']})",
        f"transformers {versions['transformers']}",
        f"DLMKit at {versions['dlmkit']} plus later development code",
    ]
    if page == "benchmarks":
        expected.append(f"tokenizers {versions['tokenizers']}")
        # TF32 is set by the script, not recorded: the page says so.
        assert "the records do not hold that setting" in text
    missing = [item for item in expected if item not in text]
    assert not missing, f"{page}: {missing}"


def test_the_pages_name_the_code_by_its_digest_not_by_a_run_commit() -> None:
    assert "the records name the code by that digest, not by a commit" in _benchmarks()
    assert "the records name the digest, not a commit" in _validation()


def test_the_experiments_table_states_the_result() -> None:
    row = next(
        line
        for line in README.read_text().splitlines()
        if line.startswith("| `duo_gen_ppl/`")
    )
    assert "the generative perplexity has no verdict" in row
    assert "the entropy is consistent" in row
    assert "`registered/results/`" in row
