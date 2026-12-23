"""The launcher the tests that start processes share
(``tests/support/sessions.py``): each run in a session of its own, its output
in files, one deadline, and what is still running in each process group it
started sent SIGTERM and then SIGKILL before it returns or fails, the
leaders reaped only after the last signal.

The runs here are small Python commands: a leader that leaves a child behind
it, holding the output the leader was given; a run that does not end, whose
child ignores SIGTERM; and a run started before another fails to start.
``os.killpg`` is wrapped to record every signal the launcher sends, and
whether the group's leader was still unreaped then (``os.waitid`` with
``WNOWAIT`` fails for a process that is no longer an unreaped child).

Holding back an interruption while a run starts is tested on its own. Not
covered here: a deadline shared by several runs, an interruption while the
runs are waited for (and a second one during the cleanup), and a timeout
that ends the test's process.
"""

import os
import signal
import sys
import time
from pathlib import Path

import pytest

from tests.support.sessions import _signals_held, run_sessions, running_members

UNBOUNDED_SECONDS = 120.0
"""A bound on waits that load may stretch, far above their usual length."""

CHILD_SLEEPS = "import time; time.sleep(600)"
CHILD_IGNORES_SIGTERM = (
    "import pathlib, signal, time\n"
    "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    "pathlib.Path('child-ready').write_text('')\n"
    "try:\n"
    "    time.sleep(600)\n"
    "finally:\n"
    "    pathlib.Path('child-exited').write_text('')\n"
)


def _leader(child: str, *, then: str) -> list[str]:
    """A leader that starts ``child`` (inheriting its output), writes its
    group id to ``group`` in the working directory, and runs ``then``."""
    code = (
        "import os, pathlib, subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, '-c', {child!r}])\n"
        "pathlib.Path('group').write_text(str(os.getpgid(0)))\n"
        f"{then}\n"
    )
    return [sys.executable, "-c", code]


def _unreaped(pid: int) -> bool:
    """Whether ``pid`` is a child of this process not reaped yet (running,
    or exited and waiting)."""
    try:
        os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT | os.WNOHANG)
    except ChildProcessError:
        return False
    return True


@pytest.fixture
def signals(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int, bool]]:
    """Every ``os.killpg`` call: the group, the signal, and whether the
    group's leader was still unreaped."""
    sent: list[tuple[int, int, bool]] = []
    killpg = os.killpg

    def recorded(group: int, signal_number: int) -> None:
        sent.append((group, signal_number, _unreaped(group)))
        killpg(group, signal_number)

    monkeypatch.setattr(os, "killpg", recorded)
    return sent


def _until_no_running_member(group: int) -> list[int]:
    """Wait (bounded) for the group to have no running process; those left.
    A zombie (ended, waiting for its new parent to reap it) is not running."""
    end = time.monotonic() + UNBOUNDED_SECONDS
    while (running := running_members(group)) and time.monotonic() < end:
        time.sleep(0.1)
    return running


def test_a_child_left_holding_the_output_neither_hangs_the_run_nor_survives_it(
    tmp_path: Path, signals: list[tuple[int, int, bool]]
) -> None:
    then = "print('to stdout'); print('to stderr', file=sys.stderr); sys.exit(3)"
    start = time.monotonic()
    ended = run_sessions(
        {"ends": _leader(CHILD_SLEEPS, then=then)},
        output=tmp_path,
        seconds=UNBOUNDED_SECONDS,
        env=os.environ,
        cwd=tmp_path,
        stop_seconds=1.0,
    )
    elapsed = time.monotonic() - start

    run = ended["ends"]
    assert run.returncode == 3
    assert run.stdout == "to stdout\n"
    assert run.stderr == "to stderr\n"
    # The run's own session: its group is the leader's, not the test's.
    group = run.group
    assert group == int((tmp_path / "group").read_text())
    assert group != os.getpgid(0)
    # The child slept on past the wait for the group to end by itself: the
    # group was sent SIGTERM, which ended it, and nothing else; the leader
    # was unreaped then, and is reaped now.
    assert signals == [(group, signal.SIGTERM, True)]
    assert not _unreaped(group)
    assert _until_no_running_member(group) == []
    # Well within the run's deadline: the child was not waited for.
    assert elapsed < UNBOUNDED_SECONDS / 2, elapsed


def test_a_run_past_the_deadline_fails_after_it_and_leaves_no_process_running(
    tmp_path: Path, signals: list[tuple[int, int, bool]]
) -> None:
    # The leader waits (bounded) for its child to ignore SIGTERM, then hangs.
    then = (
        "end = time.monotonic() + 60\n"
        "while not pathlib.Path('child-ready').exists() and time.monotonic() < end:\n"
        "    time.sleep(0.05)\n"
        "time.sleep(600)"
    )
    seconds, stop_seconds = 10.0, 1.0
    start = time.monotonic()
    with pytest.raises(
        pytest.fail.Exception, match=r"the hangs run did not end within 10\.0 s"
    ):
        run_sessions(
            {"hangs": _leader(CHILD_IGNORES_SIGTERM, then=then)},
            output=tmp_path,
            seconds=seconds,
            env=os.environ,
            cwd=tmp_path,
            stop_seconds=stop_seconds,
        )
    elapsed = time.monotonic() - start

    group = int((tmp_path / "group").read_text())
    assert group != os.getpgid(0)
    # The child had set SIGTERM aside before the deadline, so SIGTERM ended
    # the leader only; SIGKILL then ended the child, which never reached its
    # own exit (a SIGKILL runs no ``finally``). The leader was unreaped at
    # both signals, and is reaped now.
    assert (tmp_path / "child-ready").exists()
    assert signals == [(group, signal.SIGTERM, True), (group, signal.SIGKILL, True)]
    assert not _unreaped(group)
    assert _until_no_running_member(group) == []
    assert not (tmp_path / "child-exited").exists()
    # Not before the deadline; after it, the waits and room for load.
    assert seconds <= elapsed < seconds + UNBOUNDED_SECONDS, elapsed


def test_a_run_that_cannot_start_stops_those_already_started(
    tmp_path: Path, signals: list[tuple[int, int, bool]]
) -> None:
    commands = {
        "started": _leader(CHILD_SLEEPS, then="time.sleep(600)"),
        "missing": [str(tmp_path / "no-such-program")],
    }
    with pytest.raises(FileNotFoundError):
        run_sessions(
            commands,
            output=tmp_path,
            seconds=UNBOUNDED_SECONDS,
            env=os.environ,
            cwd=tmp_path,
            stop_seconds=1.0,
        )

    # The started run's group was sent SIGTERM (and SIGKILL only if
    # something in it outlived SIGTERM), its leader unreaped each time, and
    # nothing else was signalled.
    groups = {group for group, _, _ in signals}
    assert len(groups) == 1
    group = groups.pop()
    assert group != os.getpgid(0)
    assert signals[0][1] == signal.SIGTERM
    assert all(unreaped for _, _, unreaped in signals)
    assert not _unreaped(group)
    assert _until_no_running_member(group) == []


class _Interrupted(Exception):
    pass


def test_an_interruption_while_a_run_starts_waits_until_it_is_registered() -> None:
    def interrupt(number: int, frame: object) -> None:
        raise _Interrupted(number)

    previous = signal.signal(signal.SIGINT, interrupt)
    try:
        registered = False
        with pytest.raises(_Interrupted), _signals_held():
            signal.raise_signal(signal.SIGINT)
            registered = True
        # The block ran to its end; the handler ran after it, and is back.
        assert registered
        assert signal.getsignal(signal.SIGINT) is interrupt
    finally:
        signal.signal(signal.SIGINT, previous)
