"""The committed registration of the Duo OpenWebText bound comparison: it is
the one recomputed from the committed pilot record and config.json, and the
benchmarks page states the configuration's constants and the registered
values. CPU only, no git."""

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
PAGE = ROOT / "docs" / "concepts" / "evaluation" / "benchmarks.md"
SECTION = "## OpenWebText likelihood bound of Duo"


@pytest.fixture(scope="module")
def rule() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "duo_owt_bound_rule", EXPERIMENT / "rule.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _registration() -> dict[str, Any]:
    return json.loads((REGISTERED / "registration.json").read_text())


def _subsection(title: str) -> str:
    section = PAGE.read_text().split(SECTION, 1)[1].split("\n## ", 1)[0]
    return section.split(f"### {title}", 1)[1].split("\n### ", 1)[0]


def _table(text: str) -> dict[str, str]:
    rows = [
        [cell.strip() for cell in line.split("|")[1:-1]]
        for line in text.splitlines()
        if line.startswith("| ")
    ]
    return {row[0]: row[1] for row in rows[1:] if row and not row[0].startswith("---")}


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
    assert recomputed == _registration()
    assert rule.RULE["provisional"] is False


def test_the_page_states_the_configured_constants(rule: ModuleType) -> None:
    rows = {
        key.strip("`"): value
        for key, value in _table(_subsection("The comparison rule")).items()
        if key.startswith("`rule.")
    }
    r = rule.RULE
    target = r["target_relative_standard_error"]
    assert rows == {
        "rule.gate": f"{r['gate']:.1%}",
        "rule.target_relative_standard_error": f"{target:.2%}",
        "rule.consistent_floor": f"{r['consistent_floor']:.0%}",
        "rule.interval_multiplier": f"{r['interval_multiplier']:g}",
        "rule.inconclusive_margin": f"{r['inconclusive_margin']:.0%}",
        "rule.pilot_rows": f"{r['pilot_rows']:,}",
        "rule.pair_chunks": str(r["pair_chunks"]),
        "rule.seed_constant": str(r["seed_constant"]),
    }


def test_the_page_states_the_registered_values() -> None:
    registration = _registration()
    k = registration["num_time_samples"]
    precision = registration["pilot_precision_difference"]
    standard_error = precision["standard_error"] / (1 - registration["t_min"])
    assert _table(_subsection("Registered values")) == {
        "Time samples per row `K`": str(k),
        "Predicted relative standard error at `K`": (
            f"{registration['predicted'][str(k)]['relative_standard_error']:.3%}"
        ),
        "Publisher's Monte Carlo error `s_pub`": (
            f"{registration['publisher_relative_standard_error']:.3%}"
        ),
        "Consistent band `c`": f"{registration['bands']['consistent']:.3%}",
        "Inconclusive band": f"{registration['bands']['inconclusive']:.3%}",
        "Pair chunks": (
            f"{len(registration['pair_chunks'])} of {len(registration['chunks'])}"
        ),
        "Pilot's float32 pair: relative effect of bfloat16 on `P`": (
            f"{precision['relative_effect']:+.3%} (standard error {standard_error:.3%})"
        ),
    }


def test_the_page_states_that_no_result_exists_until_one_is_committed() -> None:
    status = PAGE.read_text().split(SECTION, 1)[1].split("\n### ", 1)[0]
    if not (REGISTERED / "results").exists():
        assert "no result exists yet" in status
