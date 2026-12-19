"""The committed registration of the Duo OpenWebText bound comparison: it is
the one recomputed from the committed pilot record and config.json, and the
benchmarks page states the configuration's constants and the registered
values. CPU only; the one test that reads the registration commit skips
without git or without that commit."""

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


def test_the_page_states_whether_a_result_is_committed() -> None:
    status = _status()
    committed = (REGISTERED / "results" / "judgement.json").exists()
    assert ("no result exists yet" in status) is not committed


# The registered commit and the hashes of the registered files.

REGISTRATION_COMMIT = "d7f532c"
CROSS_CHECK = ROOT / "experiments" / "publisher_agreement" / "results" / "duo_bound"


def _status() -> str:
    return PAGE.read_text().split(SECTION, 1)[1].split("\n### ", 1)[0]


def test_the_page_names_the_registered_files_by_their_hashes() -> None:
    status = _status()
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


# The CPU cross-check with the publisher's loss code.


def _cross_check() -> dict[str, Any]:
    return json.loads((CROSS_CHECK / "cross_check.json").read_text())


def _mean_and_error(values: list[float]) -> tuple[float, float]:
    n = len(values)
    mean = sum(values) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
    return mean, sd / math.sqrt(n)


def test_the_cross_check_summaries_are_those_of_its_values() -> None:
    record = _cross_check()
    for part in ("fixed_batch", "shuffled_batch"):
        entry = record[part]
        for side in ("publisher", "dlmkit"):
            mean, error = _mean_and_error(entry[side]["values"])
            assert entry[side]["mean"] == pytest.approx(mean, rel=1e-12)
            assert entry[side]["standard_error"] == pytest.approx(error, rel=1e-12)
        assert entry["dlmkit"]["count"] == 64
        difference = entry["dlmkit"]["mean"] - entry["publisher"]["mean"]
        error = math.hypot(
            entry["dlmkit"]["standard_error"], entry["publisher"]["standard_error"]
        )
        assert entry["difference"] == pytest.approx(difference, rel=1e-12)
        assert entry["z"] == pytest.approx(difference / error, rel=1e-12)
    assert record["fixed_batch"]["publisher"]["count"] == 256
    assert record["shuffled_batch"]["publisher"]["count"] == 1024
    assert record["environment"]["publisher_revision"].startswith("9604c0b")


def test_the_cross_check_names_the_files_it_used() -> None:
    record = _cross_check()
    config = json.loads((EXPERIMENT / "config.json").read_text())
    assert record["checkpoint_sha256"] == config["checkpoint"]["model_sha256"]
    assert record["rows_sha256"] == config["data"]["rows_sha256"]
    blobs = record["environment"]["publisher_files"]
    assert sorted(blobs) == ["algo.py", "trainer_base.py"]
    assert all(len(blob) == 40 for blob in blobs.values())


def _largest_relative_difference(record: dict[str, Any]) -> float:
    return max(
        abs(difference) / total
        for call in record["identical_inputs"]["calls"]
        for difference, total in zip(
            call["publisher_float32_minus_dlmkit"],
            call["dlmkit_row_sum_nats"],
            strict=True,
        )
    )


def test_the_page_states_the_cross_check_figures() -> None:
    record = _cross_check()
    section = PAGE.read_text().split(SECTION, 1)[1].split("\n## ", 1)[0]
    largest = _largest_relative_difference(record)
    mantissa, exponent = f"{largest:.1e}".split("e")
    assert f"`{mantissa}·10^{int(exponent)}`" in section
    shuffled, fixed = record["shuffled_batch"], record["fixed_batch"]

    def figure(entry: dict[str, Any]) -> str:
        return f"{entry['mean']:.4f} ± {entry['standard_error']:.4f}"

    assert figure(shuffled["publisher"]) in section
    assert figure(shuffled["dlmkit"]) in section
    assert figure(fixed["publisher"]) in section
    assert f"z = {shuffled['z']:.2f}" in section
    assert "support" in section and "do not prove" in section
