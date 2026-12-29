"""``progress.py``: what is judged is on the disk before the next item, and a
comparison that is started again does not judge it again."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from tests.models.ports.progress import Progress, progress_path

ROOT = Path(__file__).resolve().parents[3]
SUBJECT = {"commit": "a", "target": "b"}


def _item(verdict: str = "pass", **details: Any) -> dict[str, Any]:
    return {"verdict": verdict, **details}


def _never() -> dict[str, Any]:
    raise AssertionError("judged again")


def test_a_killed_process_leaves_what_it_judged(tmp_path: Path) -> None:
    path = progress_path(tmp_path / "new" / "result.json")
    code = f"""
import os, pathlib
from tests.models.ports.progress import Progress
progress = Progress(pathlib.Path({str(path)!r}), {SUBJECT!r})
progress.judge("one", lambda: {{"verdict": "fail"}})
progress.judge("two", lambda: os._exit(9))
"""
    done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=False)
    assert done.returncode == 9
    events = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(e["event"], e.get("name")) for e in events] == [
        ("subject", None),
        ("opened", None),
        ("begun", "one"),
        ("item", "one"),
        ("begun", "two"),
    ]
    again = Progress(path, SUBJECT)
    assert again.starts == 2
    assert again.judge("one", _never) == _item("fail")
    assert again.judge("two", _item) == _item()
    again.close()
    assert set(Progress(path, SUBJECT).items) == {"one", "two"}


def test_only_a_lack_of_memory_may_be_computed_again(tmp_path: Path) -> None:
    path = tmp_path / "p"
    progress = Progress(path, SUBJECT)
    memory = _item("not_run", error={"type": "torch.OutOfMemoryError"})
    other = _item("not_run", error={"type": "builtins.RuntimeError"})
    assert progress.judge("memory", lambda: memory) == memory
    assert progress.judge("other", lambda: other) == other
    progress.close()
    again = Progress(path, SUBJECT)
    assert again.judge("other", _never) == other
    assert again.judge("memory", _item) == _item()
    with pytest.raises(RuntimeError, match="twice"):
        again.record("memory", _item())


def test_a_file_that_cannot_be_trusted_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "p"
    progress = Progress(path, SUBJECT)
    with pytest.raises(SystemExit, match="holds it"):
        Progress(path, SUBJECT)
    progress.judge("one", _item)
    progress.close()
    with pytest.raises(SystemExit, match="another comparison"):
        Progress(path, {**SUBJECT, "commit": "c"})
    whole = path.read_text()
    path.write_text(whole[:-3])
    with pytest.raises(SystemExit, match="middle of a line"):
        Progress(path, SUBJECT)
    # Cut in the first line: nothing was judged.
    path.write_text(whole[:5])
    assert Progress(path, SUBJECT).items == {}
    link = tmp_path / "link"
    link.symlink_to(path)
    with pytest.raises(SystemExit, match="cannot be opened"):
        Progress(link, SUBJECT)
