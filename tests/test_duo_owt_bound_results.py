"""The records of the registered Duo OpenWebText bound comparison.

The repository keeps the registration, the pilot record, the judgement and
the manifest of the moved records. From these alone: the manifest lists the
records of every registered chunk of the main run and of the float32 pair
and one invocation record, and every figure of the result on the
documentation pages is the one the judgement and the registration give.

With the records (marker ``experiment_records``): the chunk records were
made under the committed registration and the pilot's code digest; one
invocation completed both runs; the committed judgement is the one
recomputed from the chunk records; and the environment the pages state is
the one every chunk record holds. The values in the records are not
recomputed (that would mean running the network again). CPU only; no
network, no git."""

import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from experiment_records import manifest, records

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiments" / "duo_owt_bound"
REGISTERED = EXPERIMENT / "registered"
RESULTS = REGISTERED / "results"
RESULTS_PATH = "registered/results"
DOCS = ROOT / "docs"
BENCHMARKS = DOCS / "concepts" / "evaluation" / "benchmarks.md"
VALIDATION = DOCS / "validation" / "published-numbers.md"
MODEL_PAGE = DOCS / "models" / "udlm-and-duo.md"
RELEASE_NOTE = DOCS / "releases" / "unreleased.md"
BENCHMARKS_RESULT = "### Result of the registered run (Duo)"
VALIDATION_SECTION = (
    "## Duo against its paper's Table 1 (the OpenWebText likelihood bound)"
)
RELEASE_ITEM = "**The registered comparison of Duo's OpenWebText likelihood bound"
# The environment is held only by the chunk records, which are kept outside
# the repository.
ENVIRONMENT_CAVEAT = (
    "the repository's current files do not hold the chunk records, so they "
    "cannot show this environment"
)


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


def _stored() -> Path:
    """The comparison's results directory in the records."""
    return records(EXPERIMENT, RESULTS_PATH) / RESULTS_PATH


@pytest.fixture(scope="module")
def chunks() -> dict[str, dict[int, Any]]:
    return {
        run: {
            int(path.stem.removeprefix("chunk-")): _json(path)
            for path in (_stored() / run).glob("chunk-*.json")
        }
        for run in ("main", "pair")
    }


@pytest.fixture(scope="module")
def judgement() -> dict[str, Any]:
    return _json(RESULTS / "judgement.json")


def test_the_repository_keeps_the_judgement_and_the_manifest() -> None:
    names = sorted(
        path.relative_to(RESULTS).as_posix()
        for path in RESULTS.rglob("*")
        if path.is_file()
    )
    assert names == ["judgement.json", "records-manifest.json"]


def test_the_manifest_lists_the_expected_records() -> None:
    registered = _json(REGISTERED / "registration.json")
    expected = sorted(
        f"{RESULTS_PATH}/{name}"
        for name in ["invocation-1.json"]
        + [f"main/chunk-{b}.json" for b in range(len(registered["chunks"]))]
        + [f"pair/chunk-{b}.json" for b in registered["pair_chunks"]]
    )
    listed = sorted(e["path"] for e in manifest(EXPERIMENT, RESULTS_PATH)["files"])
    assert listed == expected


@pytest.mark.experiment_records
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


@pytest.mark.experiment_records
def test_one_invocation_completed_both_runs(
    registration: tuple[dict[str, Any], str],
) -> None:
    _, digest = registration
    invocation = _json(_stored() / "invocation-1.json")
    assert invocation["registration_sha256"] == digest
    assert invocation["attempted"] == invocation["completed"] == ["main", "pair"]
    assert invocation["raised"] == {}


@pytest.mark.experiment_records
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


def _figures(
    judgement: dict[str, Any], registration: tuple[dict[str, Any], str]
) -> dict[str, str]:
    registered, _ = registration
    comparison = judgement["comparison"]
    precision = comparison["precision"]
    k = registered["num_time_samples"]
    predicted = registered["predicted"][str(k)]["relative_standard_error"]
    return {
        "status": f"**{judgement['status']}**",
        "value": f"{comparison['value']:.3f}",
        "diffusion": f"{comparison['diffusion']:.6f}",
        "standard_error": f"{comparison['standard_error']:.6f}",
        "relative_standard_error": _percent(comparison["relative_standard_error"]),
        "published": f"{registered['target']['perplexity']:g}",
        "d": _percent(comparison["d"], sign=True),
        "band": _percent(comparison["bands"]["consistent"]),
        "gate": f"gate of {registered['bands']['gate'] * 100:g}%",
        "predicted": f"predicted {_percent(predicted)} at `K = {k}`",
        "main_chunks": f"{len(registered['chunks'])} chunks of the main run",
        "pair_chunks": f"{len(registered['pair_chunks'])} pair chunks",
        "pair_rows": f"{precision['rows']:,} rows",
        "pair_mean": f"{precision['mean']:.6f}",
        "pair_standard_error": f"{precision['standard_error']:.6f}",
        "pair_effect": _percent(precision["relative_effect"], sign=True),
        "adjusted": f"{comparison['value_pair_adjusted']:.3f}",
        "d_adjusted": _percent(comparison["d_pair_adjusted"], sign=True),
        "rows": f"{comparison['rows']:,}",
        "summary": judgement["summary"],
    }


def _row(figures: dict[str, str], keys: list[str]) -> str:
    return "| " + " | ".join(figures[key] for key in keys) + " |"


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


TABLE_ROWS = {
    "benchmarks": (
        _benchmarks,
        [
            "rows",
            "diffusion",
            "standard_error",
            "value",
            "relative_standard_error",
            "published",
            "d",
            "band",
            "status",
        ],
    ),
    "validation": (
        _validation,
        ["value", "relative_standard_error", "published", "d", "band", "status"],
    ),
}

PAGES = {
    "benchmarks": (
        _benchmarks,
        [
            "gate",
            "predicted",
            "main_chunks",
            "pair_chunks",
            "pair_rows",
            "pair_mean",
            "pair_standard_error",
            "pair_effect",
            "adjusted",
            "d_adjusted",
            "summary",
        ],
    ),
    "validation": (
        _validation,
        ["pair_rows", "pair_effect", "adjusted", "d_adjusted", "summary"],
    ),
    "model page": (
        lambda: MODEL_PAGE.read_text().split("\n## ", 1)[0],
        ["status", "published", "value", "d", "band"],
    ),
    "release note": (
        lambda: _item(RELEASE_NOTE, RELEASE_ITEM),
        ["status", "published", "value", "d", "band", "pair_effect"],
    ),
}


@pytest.mark.parametrize("page", sorted(TABLE_ROWS))
def test_the_result_tables_hold_the_judged_row(
    page: str, judgement: dict[str, Any], registration: tuple[dict[str, Any], str]
) -> None:
    read, keys = TABLE_ROWS[page]
    row = _row(_figures(judgement, registration), keys)
    assert row in read().splitlines(), f"{page}: no row {row!r}"


@pytest.mark.parametrize("page", sorted(PAGES))
def test_the_pages_state_the_judged_figures(
    page: str, judgement: dict[str, Any], registration: tuple[dict[str, Any], str]
) -> None:
    read, keys = PAGES[page]
    text = read()
    figures = _figures(judgement, registration)
    missing = [f"{key}: {figures[key]}" for key in keys if figures[key] not in text]
    assert not missing, f"{page}: {missing}"


def _environment(chunks: dict[str, dict[int, Any]]) -> dict[str, Any]:
    environments = [
        json.dumps(record["environment"], sort_keys=True)
        for run in chunks.values()
        for record in run.values()
    ]
    assert len(environments) == 232
    assert len(set(environments)) == 1
    return json.loads(environments[0])


@pytest.mark.parametrize("page", ["benchmarks", "validation"])
def test_the_pages_say_the_environment_cannot_be_checked_here(page: str) -> None:
    text = _benchmarks() if page == "benchmarks" else _validation()
    assert ENVIRONMENT_CAVEAT in text, page


@pytest.mark.experiment_records
@pytest.mark.parametrize("page", ["benchmarks", "validation"])
def test_the_pages_state_the_recorded_environment(
    page: str, chunks: dict[str, dict[int, Any]]
) -> None:
    environment = _environment(chunks)
    versions = environment["versions"]
    text = _benchmarks() if page == "benchmarks" else _validation()
    expected = [
        # The records hold the model and the device type, not a number of
        # GPUs: the count is the maintainers' statement.
        f"an {environment['gpu']} GPU",
        "the maintainers state that one GPU was used",
        f"Python {versions['python']}",
        f"torch {versions['torch']} (CUDA {environment['cuda']})",
        f"transformers {versions['transformers']}",
        f"DLMKit at {versions['dlmkit']} plus later development code",
    ]
    missing = [item for item in expected if item not in text]
    assert not missing, f"{page}: {missing}"
    if page == "benchmarks":
        assert environment["tf32_matmul"] is False
        assert environment["tf32_cudnn"] is False
        assert "TF32 off" in text
