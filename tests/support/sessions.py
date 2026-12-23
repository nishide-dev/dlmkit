"""Run commands that start processes of their own (a DDP launcher, a script
whose Lightning starts a second process) so that a test ends within a
bounded wait whatever they do.

Each run starts in a session of its own, so its process group holds the
command (the group's leader, whose process id is the group's id) and every
process it starts that does not leave the group. Its stdout and stderr go to
two files: no pipe that a process left behind could keep open. All runs share
one deadline. Whatever happens (a failure, the deadline passing, an error
starting a run, an interruption), the launcher stops the groups it started
before it returns or raises: SIGTERM to each group that still has a running
process, then SIGKILL to each group that still has one after the wait. A
group whose processes have all ended by then is sent neither signal, and
one that ends after SIGTERM is not sent SIGKILL.

Only the groups it started are signalled, by construction: the launcher
observes a leader's exit without reaping it (``os.waitid`` with
``WNOWAIT``), and reaps the leaders only after it has finished signalling.
Until a leader is reaped, its process id, and so its group id, cannot be
given to another process; so a group id the launcher signals is still the
group it started.

The cleanup is bounded, not a guarantee that every process stopped: a
process still running after the wait that follows SIGKILL (one in
uninterruptible sleep, for example), or one that left its group, is left
running, and a leader still running then is left unreaped. A second
interruption during the cleanup ends it early, and a timeout that ends the
test's process without unwinding (a hard pytest timeout) skips it.

Linux only: it reads ``/proc`` and uses ``os.waitid``.
"""

import contextlib
import os
import signal
import subprocess
import threading
import time
from collections.abc import Generator, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest

STOP_SECONDS = 10.0
"""How long the groups get to end by themselves once their commands have
ended, then after SIGTERM, then after SIGKILL."""

POLL_SECONDS = 0.1

_DEFERRED_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGALRM)
"""The signals a test's process may turn into an exception (an interruption,
a signal-based pytest timeout); held back while a run starts."""


@dataclass(frozen=True)
class Ended:
    """A run that ended before the deadline."""

    returncode: int
    stdout: str
    stderr: str
    group: int
    """The id of the process group (and session) the run started in."""


def running_members(group: int) -> list[int]:
    """The processes of a process group that have not ended: every member
    but the zombies (ended, waiting for their parent to reap them)."""
    members = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue  # It ended in the meantime, or is not readable.
        # "pid (command) state ppid pgrp ...": the command may hold spaces
        # and parentheses, so split after its last closing parenthesis.
        state, _, pgrp = stat[stat.rindex(")") + 2 :].split()[:3]
        if int(pgrp) == group and state not in ("Z", "X"):
            members.append(int(entry.name))
    return members


def _exited(process: subprocess.Popen[bytes]) -> bool:
    """Whether the run's command has exited, leaving it unreaped (a zombie
    keeps its process id, and so its group's id, from being reused)."""
    flags = os.WEXITED | os.WNOWAIT | os.WNOHANG
    return os.waitid(os.P_PID, process.pid, flags) is not None


def _wait_until_ended(
    processes: Sequence[subprocess.Popen[bytes]], seconds: float
) -> bool:
    """Wait at most ``seconds`` for every group to have no running process."""
    end = time.monotonic() + seconds
    while any(running_members(process.pid) for process in processes):
        if time.monotonic() >= end:
            return False
        time.sleep(POLL_SECONDS)
    return True


def stop(
    processes: Iterable[subprocess.Popen[bytes]], stop_seconds: float = STOP_SECONDS
) -> None:
    """End the process groups of the unreaped runs ``processes`` started
    (each one's session): SIGTERM to every group that still has a running
    process, then, after at most ``stop_seconds``, SIGKILL to those that
    still have one, waiting at most that long again. A process still running
    after that is left. The callers must not have reaped the leaders."""
    processes = list(processes)
    for signal_number in (signal.SIGTERM, signal.SIGKILL):
        living = [process for process in processes if running_members(process.pid)]
        if not living:
            return
        for process in living:
            # The group's processes may have ended in the meantime.
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal_number)
        if _wait_until_ended(living, stop_seconds):
            return


@contextlib.contextmanager
def _signals_held() -> Generator[None]:
    """Hold back the deferred signals' handlers in the block, then run them:
    a run that has started is registered for the cleanup before an
    interruption can unwind the test. Only in the main thread (the only one
    whose handlers can be replaced), and only for handlers set from Python."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    received: list[int] = []
    previous = {}
    for signal_number in _DEFERRED_SIGNALS:
        handler = signal.getsignal(signal_number)
        if handler is None:
            continue  # Not set from Python: it cannot be restored.
        previous[signal_number] = handler
        signal.signal(signal_number, lambda number, frame: received.append(number))
    try:
        yield
    finally:
        for signal_number, handler in previous.items():
            signal.signal(signal_number, handler)
        for signal_number in received:
            signal.raise_signal(signal_number)


def run_sessions(
    commands: Mapping[str, Sequence[str]],
    *,
    output: Path,
    seconds: float,
    env: Mapping[str, str],
    cwd: Path | None = None,
    stop_seconds: float = STOP_SECONDS,
) -> dict[str, Ended]:
    """Start every command at once, each in a session of its own, its stdout
    in ``output / f"{name}.out"`` and its stderr in ``output /
    f"{name}.err"``, and wait for all of them within ``seconds`` together;
    how each ended.

    The test fails if a command has not exited by the deadline. Once all
    have exited, their groups get ``stop_seconds`` to end by themselves (a
    process a command started may finish just after it); then, as on a
    failure or when the deadline passes, the groups are stopped
    (:func:`stop`), and last the commands are reaped. The waits add up to
    about ``seconds + 3 * stop_seconds``; this is a budget of the waits, not
    a strict bound of the time taken: starting the processes, scheduling and
    polling delays, and reading the output files are outside it."""
    deadline = time.monotonic() + seconds
    processes: dict[str, subprocess.Popen[bytes]] = {}
    try:
        for name, command in commands.items():
            with (
                (output / f"{name}.out").open("wb") as out,
                (output / f"{name}.err").open("wb") as err,
                _signals_held(),
            ):
                processes[name] = subprocess.Popen(
                    list(command),
                    env=dict(env),
                    cwd=cwd,
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=err,
                    start_new_session=True,
                )
        while not all(_exited(process) for process in processes.values()):
            if time.monotonic() >= deadline:
                late = ", ".join(n for n, p in processes.items() if not _exited(p))
                pytest.fail(f"the {late} run did not end within {seconds} s")
            time.sleep(POLL_SECONDS)
        _wait_until_ended(list(processes.values()), stop_seconds)
    finally:
        try:
            stop(processes.values(), stop_seconds)
        finally:
            for process in processes.values():
                # Reap the leaders only now that no group is signalled any
                # more; a leader still running is left.
                with contextlib.suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=0)
    ended = {}
    for name, process in processes.items():
        assert process.returncode is not None, name
        ended[name] = Ended(
            returncode=process.returncode,
            stdout=(output / f"{name}.out").read_text(errors="replace"),
            stderr=(output / f"{name}.err").read_text(errors="replace"),
            group=process.pid,
        )
    return ended
