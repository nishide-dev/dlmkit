"""Run commands that start processes of their own (a DDP launcher, a script
whose Lightning starts a second process) so that a test ends within a bound
whatever they do.

Each run starts in a session of its own, so its process group holds the
command and every process it starts that does not leave the group. Its
output (stdout and stderr together) goes to a file: no pipe that a process
left behind could keep open. All runs share one deadline. Whatever happens
(a failure, the deadline passing, an error starting a run), every group the
launcher started, and only those, is sent SIGTERM and then SIGKILL before it
returns or raises.

The cleanup is bounded, not a guarantee that every process stopped: a
process still there after the wait that follows SIGKILL (one in
uninterruptible sleep, for example), or one that left its group, is left
running.
"""

import contextlib
import os
import signal
import subprocess
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest

STOP_SECONDS = 10.0
"""How long the groups get to end by themselves once their commands have
ended, then after SIGTERM, then after SIGKILL."""


@dataclass(frozen=True)
class Ended:
    """A run that ended before the deadline."""

    returncode: int
    output: str
    """Its stdout and stderr together."""
    group: int
    """The id of the process group (and session) the run started in."""


def _alive(process: subprocess.Popen[bytes]) -> bool:
    """Whether the run's group still has a process. Polling reaps the command
    itself, which would otherwise stay in its group until it is waited for."""
    process.poll()
    try:
        os.killpg(process.pid, 0)
    except ProcessLookupError:
        return False
    return True


def _wait_until_ended(
    processes: Sequence[subprocess.Popen[bytes]], seconds: float
) -> bool:
    end = time.monotonic() + seconds
    while any(_alive(process) for process in processes):
        if time.monotonic() >= end:
            return False
        time.sleep(0.1)
    return True


def stop(
    processes: Iterable[subprocess.Popen[bytes]], stop_seconds: float = STOP_SECONDS
) -> None:
    """End the process groups of the runs ``processes`` started (each one's
    session): SIGTERM to every group still there, then, after at most
    ``stop_seconds``, SIGKILL to those left, waiting at most that long again.
    A process still there after that is left."""
    processes = list(processes)
    for signal_number in (signal.SIGTERM, signal.SIGKILL):
        living = [process for process in processes if _alive(process)]
        if not living:
            return
        for process in living:
            # The group may have ended in the meantime.
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal_number)
        if _wait_until_ended(living, stop_seconds):
            return


def run_sessions(
    commands: Mapping[str, Sequence[str]],
    *,
    output: Path,
    seconds: float,
    env: Mapping[str, str],
    cwd: Path | None = None,
    stop_seconds: float = STOP_SECONDS,
) -> dict[str, Ended]:
    """Start every command at once, each in a session of its own with its
    output in ``output / f"{name}.log"``, and wait for all of them within
    ``seconds`` together; how each ended.

    The test fails if a command has not ended by the deadline. Once all have
    ended, their groups get ``stop_seconds`` to end by themselves (a process
    a command started may finish just after it); then, as on a failure or
    when the deadline passes, every group is stopped (:func:`stop`). So this
    takes at most about ``seconds + 3 * stop_seconds``; the cleanup is
    bounded, not a guarantee that every process stopped."""
    deadline = time.monotonic() + seconds
    processes: dict[str, subprocess.Popen[bytes]] = {}
    try:
        for name, command in commands.items():
            with (output / f"{name}.log").open("wb") as log:
                processes[name] = subprocess.Popen(
                    list(command),
                    env=dict(env),
                    cwd=cwd,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
        for name, process in processes.items():
            remaining = max(deadline - time.monotonic(), 0.0)
            try:
                process.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                pytest.fail(f"the {name} run did not end within {seconds} s")
        _wait_until_ended(list(processes.values()), stop_seconds)
    finally:
        stop(processes.values(), stop_seconds)
    return {
        name: Ended(
            returncode=process.returncode,
            output=(output / f"{name}.log").read_text(errors="replace"),
            group=process.pid,
        )
        for name, process in processes.items()
    }
