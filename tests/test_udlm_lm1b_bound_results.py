"""The registration and the result of the UDLM LM1B bound comparison.

The repository keeps the registration, the pilot record, the judgement and
the manifest of the records, which were never committed. From these alone:
the registration is the one recomputed from the pilot record and
config.json, the registered commit holds exactly the two registered files,
the manifest lists the records of every registered chunk of the main run
and of the float32 pair and one invocation record, and every figure of the
registration and of the result on the documentation pages is the one the
registration and the judgement give.

With the records (marker ``experiment_records``): the chunk records were
made under the committed registration and the pilot's code digest; one
invocation completed both runs; the committed judgement is the one
recomputed from the chunk records; and the environment the pages state is
the one every chunk record holds. The values in the records are not
recomputed (that would mean running the network again). CPU only; no
network."""

import functools
import hashlib
import importlib.util
import json
import math
import shutil
import subprocess
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from experiment_records import manifest, records

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiments" / "udlm_lm1b_bound"
REGISTERED = EXPERIMENT / "registered"
RESULTS = REGISTERED / "results"
RESULTS_PATH = "registered/results"
DOCS = ROOT / "docs"
BENCHMARKS = DOCS / "concepts" / "evaluation" / "benchmarks.md"
VALIDATION = DOCS / "validation" / "published-numbers.md"
MODEL_PAGE = DOCS / "models" / "udlm-and-duo.md"
RELEASE_NOTE = DOCS / "releases" / "unreleased.md"
SECTION = "## LM1B likelihood bound of UDLM"
BENCHMARKS_RESULT = "### Result of the registered run (UDLM, LM1B)"
BENCHMARKS_REGISTERED = "### Registered values (UDLM, LM1B)"
VALIDATION_SECTION = "## UDLM against its paper's Table 1 (the LM1B likelihood bound)"
RELEASE_ITEM = "**The registered comparison of UDLM's LM1B likelihood bound"
REGISTRATION_COMMIT = "29c5118"
# The other records the run's commands wrote, kept with the chunk records.
OTHER_RECORDS = [
    "outputs/data/rows.json",
    "outputs/judge-stdout.log",
    "outputs/pilot/memory.json",
    "outputs/run-stdout.log",
]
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
        "udlm_lm1b_bound_results_rule", EXPERIMENT / "rule.py"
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
def judgement() -> dict[str, Any]:
    return _json(RESULTS / "judgement.json")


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


def _table(text: str) -> dict[str, str]:
    rows = [
        [cell.strip() for cell in line.split("|")[1:-1]]
        for line in text.splitlines()
        if line.startswith("| ")
    ]
    return {row[0]: row[1] for row in rows[1:] if row and not row[0].startswith("---")}


def _percent(value: float, *, sign: bool = False) -> str:
    return f"{value * 100:+.3f}%" if sign else f"{value * 100:.3f}%"


# The registration.


def test_the_registration_is_recomputed_from_the_pilot_record(
    rule: ModuleType,
) -> None:
    pilot = (REGISTERED / "pilot.json").read_bytes()
    config = (EXPERIMENT / "config.json").read_bytes()
    recomputed = rule.build_registration(
        json.loads(pilot),
        json.loads(config),
        config_sha256=hashlib.sha256(config).hexdigest(),
        pilot_sha256=hashlib.sha256(pilot).hexdigest(),
    )
    assert recomputed == _json(REGISTERED / "registration.json")
    assert rule.RULE["provisional"] is False


def test_the_page_names_the_registered_files_by_their_hashes() -> None:
    status = _section(BENCHMARKS, SECTION).split("\n### ", 1)[0]
    assert f"`{REGISTRATION_COMMIT}`" in status
    for name in ("registration.json", "pilot.json"):
        digest = hashlib.sha256((REGISTERED / name).read_bytes()).hexdigest()
        assert f"`{name}`: `{digest}`" in status, name


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_the_registered_commit_holds_exactly_these_files() -> None:
    # A shallow clone does not hold the commit; the hashes above still bind
    # the files.
    found = subprocess.run(
        ["git", "cat-file", "-e", f"{REGISTRATION_COMMIT}^{{commit}}"],
        cwd=ROOT,
        capture_output=True,
        check=False,
    )
    if found.returncode != 0:
        pytest.skip("the registered commit is not in this clone's history")
    changed = subprocess.run(
        ["git", "show", "--name-only", "--format=", REGISTRATION_COMMIT],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    relative = REGISTERED.relative_to(ROOT).as_posix()
    assert sorted(changed) == [
        f"{relative}/pilot.json",
        f"{relative}/registration.json",
    ]
    for name in ("registration.json", "pilot.json"):
        committed = subprocess.run(
            ["git", "show", f"{REGISTRATION_COMMIT}:{relative}/{name}"],
            cwd=ROOT,
            capture_output=True,
            check=True,
        ).stdout
        assert committed == (REGISTERED / name).read_bytes(), name


def test_the_page_states_the_registered_values(
    registration: tuple[dict[str, Any], str],
) -> None:
    registered, _ = registration
    k = registered["num_time_samples"]
    predicted = registered["predicted"]
    precision = registered["pilot_precision_difference"]
    standard_error = precision["standard_error"] / (1 - registered["t_min"])
    menu = registered["rule"]["num_time_samples_menu"]
    assert _table(_section(BENCHMARKS, BENCHMARKS_REGISTERED)) == {
        "Time samples per row `K`": str(k),
        "Predicted relative standard error at `K`": (
            _percent(predicted[str(k)]["relative_standard_error"])
        ),
        "Predicted relative standard error at `K` = 1, 2, 4": ", ".join(
            _percent(predicted[str(m)]["relative_standard_error"]) for m in menu
        ),
        "Publisher's Monte Carlo error `s_pub`": (
            _percent(registered["publisher_relative_standard_error"])
        ),
        "Consistent band `c`": _percent(registered["bands"]["consistent"]),
        "Inconclusive band": _percent(registered["bands"]["inconclusive"]),
        "Pair chunks": (
            f"{len(registered['pair_chunks'])} of {len(registered['chunks'])}"
        ),
        "Pilot's float32 pair: relative effect of bfloat16 on `P`": (
            f"{_percent(precision['relative_effect'], sign=True)} "
            f"(standard error {_percent(standard_error)})"
        ),
    }


def test_no_time_samples_of_the_menu_met_the_target(
    registration: tuple[dict[str, Any], str],
) -> None:
    # The pages say that the target was out of reach and why.
    registered, _ = registration
    rule = registered["rule"]
    target = rule["target_relative_standard_error"]
    menu = rule["num_time_samples_menu"]
    predicted = registered["predicted"]
    assert all(predicted[str(m)]["relative_standard_error"] > target for m in menu)
    assert registered["num_time_samples"] == max(menu)
    variance = predicted[str(max(menu))]["variance"]
    assert 1 / 7 < variance["monte_carlo"] / variance["total"] < 1 / 5
    text = _section(BENCHMARKS, BENCHMARKS_REGISTERED)
    assert (
        f"Monte Carlo part of a row value's variance ({variance['monte_carlo']:.3f})"
        in text
    )
    assert f"its total variance ({variance['total']:.3f})" in text


# The judgement's own arithmetic, and the counts the pages state.


def test_the_judgements_fields_follow_from_one_another(
    judgement: dict[str, Any], registration: tuple[dict[str, Any], str]
) -> None:
    registered, _ = registration
    c = judgement["comparison"]
    scale = 1 - registered["t_min"]
    published = registered["target"]["perplexity"]
    close = functools.partial(pytest.approx, rel=1e-12)
    assert c["published"] == published
    assert c["rows"] == registered["data"]["rows"]
    assert c["log_value"] == close(c["diffusion"] / scale)
    assert c["value"] == close(math.exp(c["log_value"]))
    assert c["relative_standard_error"] == close(c["standard_error"] / scale)
    assert c["d"] == close(c["value"] / published - 1)
    adjusted = math.exp((c["diffusion"] - c["precision"]["mean"]) / scale)
    assert c["value_pair_adjusted"] == close(adjusted)
    assert c["d_pair_adjusted"] == close(adjusted / published - 1)
    assert c["bands"] == registered["bands"]
    assert c["relative_standard_error"] <= registered["bands"]["gate"]
    assert abs(c["d"]) <= c["bands"]["consistent"]
    assert abs(c["d_pair_adjusted"]) <= c["bands"]["consistent"]


def test_the_pages_state_the_counts_of_the_configuration_and_registration(
    registration: tuple[dict[str, Any], str],
) -> None:
    registered, _ = registration
    config = _json(EXPERIMENT / "config.json")
    rule = registered["rule"]
    k = registered["num_time_samples"]
    menu = rule["num_time_samples_menu"]
    pilot_rows = rule["pilot_rows"]
    pilot = registered["batch_size"] * menu[0] + 2 * pilot_rows * sum(menu) + pilot_rows
    pair_rows = sum(
        stop - start
        for start, stop in (registered["chunks"][b] for b in registered["pair_chunks"])
    )
    main = k * registered["data"]["rows"]
    section = _section(BENCHMARKS, SECTION)
    cost = _section(BENCHMARKS, "### Cost (UDLM, LM1B)")
    assert f"{config['data']['scored_tokens']:,} positions are scored" in section
    assert f"The pilot made {pilot:,} such calls" in cost
    assert (
        f"made {main + k * pair_rows:,} ({main:,} for the main run and "
        f"{k * pair_rows:,} for the float32 pair" in cost
    )


# The records and the judgement.


def _stored() -> Path:
    """The comparison's directory in the records."""
    return records(EXPERIMENT, RESULTS_PATH)


@pytest.fixture(scope="module")
def chunks() -> dict[str, dict[int, Any]]:
    return {
        run: {
            int(path.stem.removeprefix("chunk-")): _json(path)
            for path in (_stored() / RESULTS_PATH / run).glob("chunk-*.json")
        }
        for run in ("main", "pair")
    }


def test_the_repository_keeps_the_judgement_and_the_manifest() -> None:
    names = sorted(
        path.relative_to(RESULTS).as_posix()
        for path in RESULTS.rglob("*")
        if path.is_file()
    )
    assert names == ["judgement.json", "records-manifest.json"]


def test_the_manifest_lists_the_expected_records(
    registration: tuple[dict[str, Any], str],
) -> None:
    registered, _ = registration
    expected = sorted(
        [
            f"{RESULTS_PATH}/{name}"
            for name in ["invocation-1.json"]
            + [f"main/chunk-{b}.json" for b in range(len(registered["chunks"]))]
            + [f"pair/chunk-{b}.json" for b in registered["pair_chunks"]]
        ]
        + OTHER_RECORDS
    )
    listed = sorted(e["path"] for e in manifest(EXPERIMENT, RESULTS_PATH)["files"])
    assert listed == expected
    assert manifest(EXPERIMENT, RESULTS_PATH)["code_commit"].startswith(
        REGISTRATION_COMMIT
    )


@pytest.mark.experiment_records
def test_every_chunk_was_made_under_the_registration_and_the_pilots_code(
    registration: tuple[dict[str, Any], str], chunks: dict[str, dict[int, Any]]
) -> None:
    registered, digest = registration
    pilot = _json(REGISTERED / "pilot.json")
    found = [record for run in chunks.values() for record in run.values()]
    assert {record["registration_sha256"] for record in found} == {digest}
    assert {record["code_digest"] for record in found} == {pilot["code_digest"]}
    assert registered["code_digest"] == pilot["code_digest"]
    assert {record["precision"] for record in chunks["main"].values()} == {"bf16"}
    assert {record["precision"] for record in chunks["pair"].values()} == {"fp32"}


@pytest.mark.experiment_records
def test_one_invocation_completed_both_runs(
    registration: tuple[dict[str, Any], str],
) -> None:
    _, digest = registration
    invocation = _json(_stored() / RESULTS_PATH / "invocation-1.json")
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


# The figures on the pages.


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
        "target": (
            f"target of {registered['rule']['target_relative_standard_error'] * 100:g}%"
        ),
        "k": f"`K = {k}`",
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
            "target",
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
        [
            "gate",
            "target",
            "k",
            "pair_rows",
            "pair_effect",
            "adjusted",
            "d_adjusted",
            "summary",
        ],
    ),
    "model page": (
        lambda: MODEL_PAGE.read_text().split("\n## ", 1)[0],
        ["status", "published", "value", "d", "band"],
    ),
    "release note": (
        lambda: _item(RELEASE_NOTE, RELEASE_ITEM),
        [
            "status",
            "published",
            "value",
            "d",
            "band",
            "k",
            "relative_standard_error",
            "pair_effect",
        ],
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
    assert len(environments) == 316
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
