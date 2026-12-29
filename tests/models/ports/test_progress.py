"""``progress.py``: what is judged is on the disk before anything else happens, and
only a comparison that judged nothing may start afresh."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch

from tests.models.ports.progress import ProgressLog, progress_path

ROOT = Path(__file__).resolve().parents[3]
STARTED: dict[str, Any] = {
    "schema": 1,
    "name": "a",
    "code": {"commit": "a", "clean": True},
    "references": {"cpu": "b"},
    "planned": ["one", "two", "three"],
}
FAILED = {"verdict": "fail"}


def _events(path: Path) -> list[str]:
    return [json.loads(line)["event"] for line in path.read_text().splitlines()]


def _verdicts(report: dict[str, Any]) -> list[str]:
    return [item["verdict"] for item in report["items"]]


def test_a_killed_process_leaves_what_it_judged_and_is_final(tmp_path: Path) -> None:
    path = progress_path(tmp_path / "new" / "result.json")
    code = f"""
import os, pathlib
from tests.models.ports.progress import ProgressLog
log = ProgressLog(pathlib.Path({str(path)!r}), {STARTED!r})
log.judged({{"one": {FAILED!r}}})
os._exit(9)
"""
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=False)
    assert done.returncode == 9
    assert _events(path) == ["started", "item"]
    kept = path.read_bytes()
    # Naming an external failure does not reopen it.
    for cause in (None, "a full disk"):
        log = ProgressLog(path, STARTED, cause)
        log.close()
        assert "an item was judged" in log.final
        report = log.report(["more"])
        assert _verdicts(report) == ["fail", "not_run", "not_run"]
        assert report["items"][1]["reason"] == "interrupted"
        assert (report["verdict"], report["missing"]) == ("fail", ["more"])
    assert path.read_bytes() == kept


def test_a_log_with_every_item_passed_does_not_make_a_pass(tmp_path: Path) -> None:
    log = ProgressLog(tmp_path / "p.jsonl", STARTED)
    log.judged({name: {"verdict": "pass"} for name in STARTED["planned"]})
    log.close()
    report = ProgressLog(tmp_path / "p.jsonl", STARTED).report([])
    assert _verdicts(report) == ["pass"] * 3
    assert report["verdict"] == "not_run"


@pytest.mark.parametrize(
    "end",
    [
        lambda log: None,
        lambda log: log.failed("item", {"type": "torch.OutOfMemoryError"}, ["one"]),
        lambda log: log.failed("preflight", {"type": "builtins.SystemExit"}),
    ],
)
def test_a_start_that_judged_nothing_is_kept_as_an_attempt(
    tmp_path: Path, end: Any
) -> None:
    path = tmp_path / "r.json.progress.jsonl"
    for number in range(3):
        log = ProgressLog(path, STARTED)
        end(log)
        log.close()
        assert not log.final
        files = [attempt["file"] for attempt in log.attempts]
        assert files == [f"r.json.progress.{n + 1}.jsonl" for n in range(number)]
    assert _events(path)[0] == "started" and len(_events(path)) <= 2


def test_an_error_of_the_code_is_final(tmp_path: Path) -> None:
    path = tmp_path / "p.jsonl"
    log = ProgressLog(path, STARTED)
    # A failed allocation on the CPU is not recognised as a lack of memory.
    with pytest.raises(RuntimeError), log.during("other"), log.during("item"):
        raise RuntimeError("DefaultCPUAllocator: /a/path")
    log.close()
    assert _events(path) == ["started", "exception"]
    assert "/a/path" not in path.read_text()
    for cause in (None, "no memory"):
        log = ProgressLog(path, STARTED, cause)
        log.close()
        assert log.final and _verdicts(log.report([])) == ["not_run"] * 3


def test_a_lack_of_memory_is_recognised_as_it_is_raised(tmp_path: Path) -> None:
    log = ProgressLog(tmp_path / "p.jsonl", STARTED)
    with pytest.raises(torch.OutOfMemoryError), log.during("loading"):
        raise torch.OutOfMemoryError
    log.close()
    assert not ProgressLog(tmp_path / "p.jsonl", STARTED).final


def test_a_loading_error_is_final_unless_it_is_named_external(tmp_path: Path) -> None:
    path = tmp_path / "p.jsonl"
    log = ProgressLog(path, STARTED)
    log.failed("loading", {"type": "builtins.OSError"}, ["one"])
    log.close()
    log = ProgressLog(path, STARTED)
    log.close()
    report = log.report([])
    assert report["items"][0]["error"] == {"type": "builtins.OSError"}
    log = ProgressLog(path, STARTED, "the disk was not mounted")
    log.close()
    assert not log.final
    (attempt,) = log.attempts
    assert attempt["named_external_by_the_operator"] == ["the disk was not mounted"]
    assert attempt["exceptions"][0]["phase"] == "loading"
    with pytest.raises(SystemExit, match="no loading error"):
        ProgressLog(path, STARTED, "again")


@pytest.mark.parametrize("left", [0, 5, -3])
def test_a_log_that_cannot_be_read_is_final(tmp_path: Path, left: int) -> None:
    path = tmp_path / "p.jsonl"
    log = ProgressLog(path, STARTED)
    log.judged({"one": FAILED})
    log.judged({"two": FAILED})
    log.close()
    path.write_bytes(path.read_bytes()[:left])
    log = ProgressLog(path, STARTED)
    log.close()
    assert "cannot be read" in log.final
    first = "fail" if left < 0 else "not_run"
    assert _verdicts(log.report([])) == [first, "not_run", "not_run"]


def test_another_comparison_or_a_running_one_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "p.jsonl"
    log = ProgressLog(path, STARTED)
    with pytest.raises(SystemExit, match="holds the progress log"):
        ProgressLog(path, STARTED)
    log.close()
    for field, value in (
        ("code", {"commit": "c", "clean": True}),
        ("references", {"cpu": "c"}),
        ("planned", ["one"]),
    ):
        with pytest.raises(SystemExit, match="another comparison"):
            ProgressLog(path, {**STARTED, field: value})
