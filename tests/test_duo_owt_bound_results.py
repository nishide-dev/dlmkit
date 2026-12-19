"""The committed records of the registered Duo OpenWebText bound comparison.

The chunk records are those of every registered chunk of the main run and of
the float32 pair, made under the committed registration and the pilot's code
digest; the committed judgement is the one recomputed from them; and every
figure of the result on the documentation pages is the one these records
give. The values in the records are not recomputed (that would mean running
the network again). CPU only; no network, no git."""

import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiments" / "duo_owt_bound"
REGISTERED = EXPERIMENT / "registered"
RESULTS = REGISTERED / "results"
DOCS = ROOT / "docs"
BENCHMARKS = DOCS / "concepts" / "evaluation" / "benchmarks.md"
VALIDATION = DOCS / "validation.md"
MODEL_PAGE = DOCS / "models" / "udlm-and-duo.md"
RELEASE_NOTE = DOCS / "releases" / "unreleased.md"
BENCHMARKS_SECTION = "## OpenWebText likelihood bound of Duo"
VALIDATION_SECTION = (
    "## Duo against its paper's Table 1 (the OpenWebText likelihood bound)"
)
RELEASE_ITEM = "**The registered comparison of Duo's OpenWebText likelihood bound"


def _json(path: Path) -> Any:
    return json.loads(path.read_text())


@pytest.fixture(scope="module")
def rule() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "duo_owt_bound_results_rule", EXPERIMENT / "rule.py"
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
        for run in ("main", "pair")
    }


@pytest.fixture(scope="module")
def judgement() -> dict[str, Any]:
    return _json(RESULTS / "judgement.json")


def test_the_results_hold_only_the_expected_records() -> None:
    names = sorted(
        path.relative_to(RESULTS).as_posix()
        for path in RESULTS.rglob("*")
        if path.is_file()
    )
    registered = _json(REGISTERED / "registration.json")
    expected = sorted(
        ["invocation-1.json", "judgement.json"]
        + [f"main/chunk-{b}.json" for b in range(len(registered["chunks"]))]
        + [f"pair/chunk-{b}.json" for b in registered["pair_chunks"]]
    )
    assert names == expected


def test_every_chunk_was_made_under_the_registration_and_the_pilots_code(
    registration: tuple[dict[str, Any], str], chunks: dict[str, dict[int, Any]]
) -> None:
    registered, digest = registration
    pilot = _json(REGISTERED / "pilot.json")
    records = [record for run in chunks.values() for record in run.values()]
    assert {record["registration_sha256"] for record in records} == {digest}
    assert {record["code_digest"] for record in records} == {pilot["code_digest"]}
    assert registered["code_digest"] == pilot["code_digest"]
    assert {record["precision"] for record in chunks["main"].values()} == {"bf16"}
    assert {record["precision"] for record in chunks["pair"].values()} == {"fp32"}


def test_one_invocation_completed_both_runs(
    registration: tuple[dict[str, Any], str],
) -> None:
    _, digest = registration
    invocation = _json(RESULTS / "invocation-1.json")
    assert invocation["registration_sha256"] == digest
    assert invocation["attempted"] == invocation["completed"] == ["main", "pair"]
    assert invocation["raised"] == {}


def test_the_judgement_is_the_one_recomputed_from_the_records(
    rule: ModuleType,
    registration: tuple[dict[str, Any], str],
    chunks: dict[str, dict[int, Any]],
    judgement: dict[str, Any],
) -> None:
    registered, digest = registration
    found = rule.judge(registered, digest, chunks, {})
    assert rule.normalized({**found, "notes": []}) == judgement
    assert judgement["status"] == "consistent"
    assert judgement["summary"] == rule.summary("consistent")


def _percent(value: float, *, sign: bool = False) -> str:
    return f"{value * 100:+.3f}%" if sign else f"{value * 100:.3f}%"


def _figures(judgement: dict[str, Any]) -> dict[str, str]:
    comparison = judgement["comparison"]
    precision = comparison["precision"]
    return {
        "status": f"**{judgement['status']}**",
        "value": f"{comparison['value']:.3f}",
        "diffusion": f"{comparison['diffusion']:.6f}",
        "standard_error": f"{comparison['standard_error']:.6f}",
        "relative_standard_error": _percent(comparison["relative_standard_error"]),
        "d": _percent(comparison["d"], sign=True),
        "band": _percent(comparison["bands"]["consistent"]),
        "pair_rows": f"{precision['rows']:,}",
        "pair_mean": f"{precision['mean']:.6f}",
        "pair_standard_error": f"{precision['standard_error']:.6f}",
        "pair_effect": _percent(precision["relative_effect"], sign=True),
        "adjusted": f"{comparison['value_pair_adjusted']:.3f}",
        "d_adjusted": _percent(comparison["d_pair_adjusted"], sign=True),
        "rows": f"{comparison['rows']:,}",
        "summary": judgement["summary"],
    }


def _section(path: Path, heading: str) -> str:
    text = path.read_text()
    assert heading in text, f"{path.name}: no {heading!r}"
    level = heading.split(" ", 1)[0]
    return text.split(heading, 1)[1].split(f"\n{level} ", 1)[0]


def _item(path: Path, start: str) -> str:
    text = path.read_text()
    assert start in text, f"{path.name}: no {start!r}"
    return text.split(start, 1)[1].split("\n- **", 1)[0]


PAGES = {
    "benchmarks": (
        lambda: _section(BENCHMARKS, BENCHMARKS_SECTION),
        [
            "status",
            "value",
            "diffusion",
            "standard_error",
            "relative_standard_error",
            "d",
            "band",
            "pair_rows",
            "pair_mean",
            "pair_standard_error",
            "pair_effect",
            "adjusted",
            "d_adjusted",
            "rows",
            "summary",
        ],
    ),
    "validation": (
        lambda: _section(VALIDATION, VALIDATION_SECTION),
        [
            "status",
            "value",
            "relative_standard_error",
            "d",
            "band",
            "pair_rows",
            "pair_effect",
            "adjusted",
            "d_adjusted",
            "summary",
        ],
    ),
    "model page": (
        lambda: MODEL_PAGE.read_text().split("\n## ", 1)[0],
        ["status", "value", "d", "band"],
    ),
    "release note": (
        lambda: _item(RELEASE_NOTE, RELEASE_ITEM),
        ["status", "value", "d", "band", "pair_effect"],
    ),
}


@pytest.mark.parametrize("page", sorted(PAGES))
def test_the_pages_state_the_judged_figures(
    page: str, judgement: dict[str, Any]
) -> None:
    read, keys = PAGES[page]
    text = read()
    figures = _figures(judgement)
    missing = [f"{key}: {figures[key]}" for key in keys if figures[key] not in text]
    assert not missing, f"{page}: {missing}"
