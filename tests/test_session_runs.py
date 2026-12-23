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
``WNOWAIT`` fails for a process that is no longer an unreaped child). That a
child the tests start has ended is read from its own ``/proc`` entry, apart
from the launcher's observation of the group.

Not covered here: a deadline shared by several runs, an interruption between
a run's start and its registration, an interruption while the runs are
waited for or during the cleanup, and a timeout that ends the test's
process.
"""

import os
import signal
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pytest

from tests.support.sessions import run_sessions, running_members

UNBOUNDED_SECONDS = 120.0
"""A bound on waits that load may stretch, far above their usual length."""

CHILD = (
    "import pathlib, time\n"
    "try:\n"
    "    time.sleep(600)\n"
    "finally:\n"
    "    pathlib.Path('child-exited').write_text('')\n"
)


def _leader(*, then: str, child_ignores_sigterm: bool = False) -> list[str]:
    """A leader that starts :data:`CHILD` (inheriting its output, and SIGTERM
    ignored from its start if asked: an ignored signal stays ignored across
    ``exec``), writes the child's process id to ``child`` and its own group
    id to ``group`` in the working directory, and runs ``then``."""
    ignore = "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    code = (
        "import os, pathlib, signal, subprocess, sys, time\n"
        f"{ignore if child_ignores_sigterm else ''}"
        f"child = subprocess.Popen([sys.executable, '-c', {CHILD!r}])\n"
        "signal.signal(signal.SIGTERM, signal.SIG_DFL)\n"
        "pathlib.Path('child').write_text(str(child.pid))\n"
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


def _ended(pid: int) -> bool:
    """Whether the process ``pid`` has ended: gone, or a zombie waiting for
    its parent (here not this process) to reap it."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return True
    return stat[stat.rindex(")") + 2] in ("Z", "X")


def _until(check: Callable[[], bool]) -> bool:
    """Wait (bounded) until ``check()`` holds; whether it does."""
    end = time.monotonic() + UNBOUNDED_SECONDS
    while not check() and time.monotonic() < end:
        time.sleep(0.1)
    return bool(check())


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


def _assert_stopped(group: int, signals: list[tuple[int, int, bool]]) -> None:
    """Only ``group`` was signalled, SIGTERM first, each time with its leader
    unreaped; the leader is reaped now and nothing in the group runs."""
    assert {g for g, _, _ in signals} == {group}
    assert all(unreaped for _, _, unreaped in signals), signals
    assert not _unreaped(group)
    assert _until(lambda: not running_members(group))


def test_a_child_left_holding_the_output_neither_hangs_the_run_nor_survives_it(
    tmp_path: Path, signals: list[tuple[int, int, bool]]
) -> None:
    then = "print('to stdout'); print('to stderr', file=sys.stderr); sys.exit(3)"
    start = time.monotonic()
    ended = run_sessions(
        {"ends": _leader(then=then)},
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
    # group was sent SIGTERM (and SIGKILL only if the child was still seen
    # running after the wait that follows), and the child has ended.
    assert [s for _, s, _ in signals] in (
        [signal.SIGTERM],
        [signal.SIGTERM, signal.SIGKILL],
    )
    _assert_stopped(group, signals)
    child = int((tmp_path / "child").read_text())
    assert _until(lambda: _ended(child))
    # Well within the run's deadline: the child was not waited for.
    assert elapsed < UNBOUNDED_SECONDS / 2, elapsed


def test_a_run_past_the_deadline_fails_after_it_and_leaves_no_process_running(
    tmp_path: Path, signals: list[tuple[int, int, bool]]
) -> None:
    # The child ignores SIGTERM from its start, so no handler has to be in
    # place by the deadline; the scenario needs only the leader to have
    # started its child and written the files within the deadline.
    seconds = 20.0
    start = time.monotonic()
    with pytest.raises(
        pytest.fail.Exception, match=r"the hangs run did not end within 20\.0 s"
    ):
        run_sessions(
            {"hangs": _leader(then="time.sleep(600)", child_ignores_sigterm=True)},
            output=tmp_path,
            seconds=seconds,
            env=os.environ,
            cwd=tmp_path,
            stop_seconds=1.0,
        )
    elapsed = time.monotonic() - start

    group = int((tmp_path / "group").read_text())
    assert group != os.getpgid(0)
    # SIGTERM ended the leader only; the child, which ignores it, was still
    # running, so SIGKILL followed and ended it: it never reached its own
    # exit (a SIGKILL runs no ``finally``).
    assert [s for _, s, _ in signals] == [signal.SIGTERM, signal.SIGKILL]
    _assert_stopped(group, signals)
    child = int((tmp_path / "child").read_text())
    assert _until(lambda: _ended(child))
    assert not (tmp_path / "child-exited").exists()
    # Not before the deadline; after it, the waits and room for load.
    assert seconds <= elapsed < seconds + UNBOUNDED_SECONDS, elapsed


def test_a_run_that_cannot_start_stops_those_already_started(
    tmp_path: Path, signals: list[tuple[int, int, bool]]
) -> None:
    commands = {
        "started": _leader(then="time.sleep(600)"),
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

    # The started run's group, and only it, was stopped. (The leader may
    # have been stopped before it started its child or wrote its files.)
    assert signals, "nothing was signalled"
    group = signals[0][0]
    assert signals[0][1] == signal.SIGTERM
    assert group != os.getpgid(0)
    _assert_stopped(group, signals)
