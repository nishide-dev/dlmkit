"""The launcher the tests that start processes share
(``tests/support/sessions.py``): each run in a session of its own, its output
in a file, one deadline for all runs, and every process group it started
sent SIGTERM and then SIGKILL before it returns or fails.

The runs here are small Python commands: a leader that leaves a child behind
it, holding the output the leader was given, and a run that does not end,
whose child ignores SIGTERM.
"""

import os
import sys
import time
from pathlib import Path

import pytest

from tests.support.sessions import run_sessions

CHILD_SLEEPS = "import time; time.sleep(600)"
CHILD_IGNORES_SIGTERM = (
    "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
    "print('child ready', flush=True); time.sleep(600)"
)


def _leader(child: str, *, then: str) -> list[str]:
    """A leader that starts ``child`` (inheriting its output), writes its
    group id to ``group`` in the working directory, and runs ``then``."""
    code = (
        "import os, subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, '-c', {child!r}])\n"
        "open('group', 'w').write(str(os.getpgid(0)))\n"
        f"{then}\n"
    )
    return [sys.executable, "-c", code]


def _group_alive(group: int) -> bool:
    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        return False
    return True


def test_a_child_left_holding_the_output_neither_hangs_the_run_nor_survives_it(
    tmp_path: Path,
) -> None:
    commands = {
        "ends": _leader(CHILD_SLEEPS, then="print('leader done'); sys.exit(3)"),
    }
    start = time.monotonic()
    ended = run_sessions(
        commands,
        output=tmp_path,
        seconds=60.0,
        env=os.environ,
        cwd=tmp_path,
        stop_seconds=1.0,
    )
    elapsed = time.monotonic() - start

    assert ended["ends"].returncode == 3
    assert "leader done" in ended["ends"].output
    # The run's own session: its group is the leader's, not the test's.
    group = ended["ends"].group
    assert group == int((tmp_path / "group").read_text())
    assert group != os.getpgid(0)
    # The child that slept on was ended with the group, within the bound
    # (one wait for the group to end by itself, then SIGTERM).
    assert not _group_alive(group)
    assert elapsed < 30.0, elapsed


def test_a_run_past_the_deadline_fails_near_it_and_leaves_no_process(
    tmp_path: Path,
) -> None:
    seconds, stop_seconds = 3.0, 1.0
    commands = {
        "hangs": _leader(CHILD_IGNORES_SIGTERM, then="time.sleep(600)"),
    }
    message = r"the hangs run did not end within 3\.0 s"
    start = time.monotonic()
    with pytest.raises(pytest.fail.Exception, match=message):
        run_sessions(
            commands,
            output=tmp_path,
            seconds=seconds,
            env=os.environ,
            cwd=tmp_path,
            stop_seconds=stop_seconds,
        )
    elapsed = time.monotonic() - start

    group = int((tmp_path / "group").read_text())
    assert group != os.getpgid(0)
    # The child ignored SIGTERM: SIGKILL ended it with the leader.
    assert not _group_alive(group)
    assert "child ready" in (tmp_path / "hangs.log").read_text()
    # Near the deadline: the run's time, then at most SIGTERM's and
    # SIGKILL's waits, with room for a loaded machine.
    assert seconds <= elapsed < seconds + 2 * stop_seconds + 10.0, elapsed
