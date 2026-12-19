"""The committed registration of the Duo generative-perplexity comparison:
it is the one recomputed from the committed pilot record and config.json,
and the benchmarks page states the configuration's constants, the
registered values and the hashes of the registered files. CPU only; the one
test that reads the registration commit skips without git or without that
commit."""

import hashlib
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiments" / "duo_gen_ppl"
REGISTERED = EXPERIMENT / "registered"
PAGE = ROOT / "docs" / "concepts" / "evaluation" / "benchmarks.md"
SECTION = "## Unconditional generation of Duo with 128 steps"
REGISTRATION_COMMIT = "ca17630"


@pytest.fixture(scope="module")
def rule() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "duo_gen_ppl_rule", EXPERIMENT / "rule.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _config() -> dict[str, Any]:
    return json.loads((EXPERIMENT / "config.json").read_text())


def _registration() -> dict[str, Any]:
    return json.loads((REGISTERED / "registration.json").read_text())


def _section() -> str:
    return PAGE.read_text().split(SECTION, 1)[1].split("\n## ", 1)[0]


def _status() -> str:
    return _section().split("\n### ", 1)[0]


def _subsection(title: str) -> str:
    return _section().split(f"### {title}\n", 1)[1].split("\n### ", 1)[0]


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
    assert _config()["rule"]["provisional"] is False


def test_the_page_states_the_configured_constants() -> None:
    r = _config()["rule"]
    rows = {
        key.strip("`"): value
        for key, value in _table(_subsection("The comparison rule")).items()
        if key.startswith("`rule.")
    }
    assert rows == {
        "rule.num_samples.main": str(r["num_samples"]["main"]),
        "rule.num_samples.pair": str(r["num_samples"]["pair"]),
        "rule.pilot_samples": str(r["pilot_samples"]),
        "rule.gen_ppl.gate": f"{r['gen_ppl']['gate']:.1%}",
        "rule.entropy.gate": f"{r['entropy']['gate']:.1%}",
        "rule.gen_ppl.consistent_floor": f"{r['gen_ppl']['consistent_floor']:.0%}",
        "rule.entropy.consistent_floor": f"{r['entropy']['consistent_floor']:.1%}",
        "rule.gen_ppl.inconclusive_margin": (
            f"{r['gen_ppl']['inconclusive_margin']:.0%}"
        ),
        "rule.entropy.inconclusive_margin": (
            f"{r['entropy']['inconclusive_margin']:.1%}"
        ),
        "rule.published_samples": str(r["published_samples"]),
        "rule.interval_multiplier": f"{r['interval_multiplier']:g}",
        "rule.seed_constant": str(r["seed_constant"]),
    }


def _widened(entry: dict[str, Any]) -> str:
    return "widened" if entry["widened"] else "not widened"


def test_the_page_states_the_registered_values() -> None:
    registration = _registration()
    runs = registration["runs"]
    bands = registration["bands"]
    expected = {}
    for name, label in (("main", "Main run"), ("pair", "Pair")):
        entry = runs[name]
        assert entry["status"] == "registered"
        expected[f"{label}: samples, seed, precision"] = (
            f"{entry['num_samples']}, {entry['seed']}, `{entry['precision']}`"
        )
    for name, label in (("main", "Main run"), ("pair", "Pair")):
        for metric, word in (("gen_ppl", "Gen PPL"), ("entropy", "entropy")):
            value = runs[name]["predicted"][metric]["relative_standard_error"]
            expected[f"{label}: predicted relative standard error of the {word}"] = (
                f"{value:.3%}"
            )
    for metric, word in (("gen_ppl", "Gen PPL"), ("entropy", "entropy")):
        value = bands[metric]["publisher_relative_standard_error"]
        expected[f"Publisher's sampling error `s_pub`, {word}"] = f"{value:.3%}"
    for metric, word in (("gen_ppl", "Gen PPL"), ("entropy", "Entropy")):
        entry = bands[metric]
        expected[f"{word} bands (consistent, inconclusive)"] = (
            f"{entry['consistent']:.3%}, {entry['inconclusive']:.3%} "
            f"({_widened(entry)})"
        )
    expected["Pilot: generated ids equal to 50257, main and pair"] = (
        f"{runs['main']['pilot_special_ids']}, {runs['pair']['pilot_special_ids']}"
    )
    expected["Pilot: truncated texts, main and pair"] = (
        f"{runs['main']['pilot_truncated_texts']}, "
        f"{runs['pair']['pilot_truncated_texts']}"
    )
    assert _table(_subsection("Registered values")) == expected


def test_the_page_states_what_the_registration_flags() -> None:
    registration = _registration()
    text = _subsection("Registered values")
    assert not any(registration["bands"][m]["widened"] for m in ("gen_ppl", "entropy"))
    assert "Neither band was widened" in text
    main = registration["runs"]["main"]["predicted"]
    assert not any(main[m]["expected_no_verdict"] for m in ("gen_ppl", "entropy"))
    assert "The main run's predicted standard errors meet both gates" in text
    pair = registration["runs"]["pair"]["predicted"]
    assert pair["gen_ppl"]["expected_no_verdict"] is True
    assert pair["entropy"]["expected_no_verdict"] is False
    assert "The pair's predicted Gen PPL standard error is above 1.5%" in text


def test_the_page_states_whether_a_result_is_committed() -> None:
    committed = (REGISTERED / "results" / "judgement.json").exists()
    assert ("No result exists yet" in _status()) is not committed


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
