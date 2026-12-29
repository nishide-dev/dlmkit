"""``progress.py``: what is judged is on the disk before anything else happens, and
an earlier attempt is kept and listed."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from tests.models.ports.progress import ProgressLog, progress_path

ROOT = Path(__file__).resolve().parents[3]
STARTED = {"code": {"commit": "a"}, "planned": ["one", "two"]}


def test_a_killed_process_leaves_what_it_judged(tmp_path: Path) -> None:
    output = tmp_path / "new" / "result.json"
    code = f"""
import os, pathlib
from tests.models.ports.progress import ProgressLog
log = ProgressLog(pathlib.Path({str(output)!r}), {STARTED!r})
log.judged({{"one": {{"verdict": "fail"}}}})
os._exit(9)
"""
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=False)
    assert done.returncode == 9
    before = progress_path(output).read_bytes()
    log = ProgressLog(output, {**STARTED, "code": {"commit": "b"}})
    log.close()
    (attempt,) = log.attempts
    assert attempt["judged"] == {"one": "fail"}
    assert attempt["started"]["code"] == {"commit": "a"}
    kept = output.with_name("result.json.progress.jsonl.1")
    assert kept.read_bytes() == before
    assert len(progress_path(output).read_text().splitlines()) == 1


def test_every_attempt_is_kept_with_its_result(tmp_path: Path) -> None:
    output = tmp_path / "r.json"
    output.write_text("0")  # A result whose log is lost.
    for number in range(1, 4):
        log = ProgressLog(output, STARTED)
        log.judged({"one": {"verdict": "pass"}})
        log.close()
        assert [attempt["attempt"] for attempt in log.attempts] == [
            *range(1, number + 1)
        ]
        assert (tmp_path / f"r.json.{number}").read_text() == str(number - 1)
        output.write_text(str(number))
    assert log.attempts[0]["log"] is None
    assert log.attempts[2]["judged"] == {"one": "pass"}


def test_a_cut_log_is_listed_as_far_as_it_can_be_read(tmp_path: Path) -> None:
    output = tmp_path / "r.json"
    log = ProgressLog(output, STARTED)
    log.judged({"one": {"verdict": "fail"}, "two": {"verdict": "fail"}})
    log.close()
    path = progress_path(output)
    path.write_bytes(path.read_bytes()[:-3])
    log = ProgressLog(output, STARTED)
    log.close()
    (attempt,) = log.attempts
    assert (attempt["readable"], attempt["judged"]) == (False, {"one": "fail"})


def test_an_exception_is_kept_once_and_without_its_message(tmp_path: Path) -> None:
    output = tmp_path / "r.json"
    log = ProgressLog(output, STARTED)
    with pytest.raises(OSError), log.during("other"), log.during("loading"):
        raise OSError("/a/path")
    log.close()
    text = progress_path(output).read_text()
    (line,) = [json.loads(line) for line in text.splitlines()[1:]]
    assert (line["phase"], line["error"]["type"]) == ("loading", "builtins.OSError")
    assert "/a/path" not in text


def test_a_running_comparison_keeps_its_output(tmp_path: Path) -> None:
    log = ProgressLog(tmp_path / "r.json", STARTED)
    with pytest.raises(SystemExit, match="running comparison"):
        ProgressLog(tmp_path / "r.json", STARTED)
    log.close()
    ProgressLog(tmp_path / "r.json", STARTED).close()
