"""Hooks for every test run of the repository: this file is loaded by every run
inside the repository, whatever paths it is given, and in the controlling
process of pytest-xdist as well as in its workers.

Threads of the pytest-xdist workers
-----------------------------------

The tests run in parallel, in pytest-xdist worker processes (``-n``). Left
alone, torch starts one thread per core in every worker, so a few dozen
workers would start hundreds of threads on a machine that other work shares.
Each worker therefore uses ``THREAD_BUDGET // workers`` threads, at least one,
and fewer if ``OMP_NUM_THREADS`` or ``MKL_NUM_THREADS`` already asks for fewer.
The limit is written to those variables too, so the processes the tests start
inherit it. A run in one process (``-n 0`` or no ``-n``), including one
started by a test inside a worker, keeps the environment as it is.

The CPU only
------------

The tests run on the CPU. When ``CUDA_VISIBLE_DEVICES`` is not set, this file
sets it to the empty string before anything can initialise CUDA, for the
whole run and the processes it starts: otherwise a test that calls no CUDA
function still creates a CUDA context (some 400 MiB) on the first visible GPU
of every worker that takes an optimizer step (torch's optimizers check
whether a CUDA graph is being captured), and from then on every
``torch.manual_seed`` of that worker also seeds every visible GPU. A run that
sets the variable (to give a test a GPU on purpose) keeps it.

Guard of the extras' tests
--------------------------

The tests that need an optional library live in ``tests/extras/<name>/``,
one directory per extra (or test-only dependency group) ``<name>``; each
directory's ``conftest.py`` skips its tests when the library is missing.
Where the libraries are meant to be installed (CI), the environment variable
``DLMKIT_TEST_EXTRAS`` names those directories, comma-separated. A run then
fails if, under a named directory, a module was skipped while collected, a
test was skipped or was an expected failure, or no test ran at all. The
controlling process judges: it receives every report, also from the
pytest-xdist workers (which forward skipped collection reports too). It
removes the variable from its environment once read, so that the pytest runs
that tests start are not judged by it.

Temporary directories
---------------------

pytest removes the ``tmp_path`` of a passed test at its teardown
(``tmp_path_retention_policy = "failed"`` in ``pyproject.toml``) and the whole
base directory after a passed run, but it ignores what it cannot remove: a
directory without write or search permission keeps its entries, and so its
ancestors, on disk. The ``tmp_path`` fixture below and a session-wide
finalizer give the owner back read, write and search permission on every
directory under each test's ``tmp_path`` and under the base directory, after
the test, whether it passed or failed. The modes of a failed test's kept
directory are therefore not the ones the test left.
"""

import os
import stat
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

EXTRAS_TESTS = Path(__file__).resolve().parent / "tests" / "extras"
"""Holds one directory of tests per optional dependency."""
EXTRAS_VARIABLE = "DLMKIT_TEST_EXTRAS"
"""Names the directories of ``EXTRAS_TESTS`` whose libraries are installed."""


class _Guard:
    """The state of the guard in the controlling process (or the only one)."""

    def __init__(self, config: pytest.Config, names: list[str]) -> None:
        self.rootpath = config.rootpath
        self.problems: dict[str, list[str]] = {name: [] for name in names}
        self.ran: set[str] = set()

    def directory(self, nodeid: str) -> str | None:
        """The guarded directory that holds the test or module ``nodeid``."""
        path = (self.rootpath / nodeid.split("::")[0]).resolve()
        if not path.is_relative_to(EXTRAS_TESTS):
            return None
        parts = path.relative_to(EXTRAS_TESTS).parts
        if len(parts) < 2 or parts[0] not in self.problems:
            return None
        return parts[0]

    def all_problems(self) -> list[str]:
        return [
            problem
            for name, found in sorted(self.problems.items())
            for problem in (
                found if name in self.ran else [*found, f"no test of {name} ran"]
            )
        ]


_guard: list[_Guard] = []  # one guard while a run judges, else none


def _start_guard(config: pytest.Config) -> None:
    # Removed once read, so that the pytest runs that tests start (with their
    # own trees) are not judged by it.
    names = [n.strip() for n in os.environ.pop(EXTRAS_VARIABLE, "").split(",")]
    names = [name for name in names if name]
    for name in names:
        if not (EXTRAS_TESTS / name).is_dir():
            raise pytest.UsageError(
                f"{EXTRAS_VARIABLE} names {name!r}, which is not a directory of "
                "tests/extras"
            )
    if names:
        _guard.append(_Guard(config, names))


def pytest_collectreport(report: pytest.CollectReport) -> None:
    name = _guard[0].directory(report.nodeid) if _guard else None
    if name is not None and report.skipped:
        _guard[0].problems[name].append(f"{report.nodeid} was skipped while collected")


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    name = _guard[0].directory(report.nodeid) if _guard else None
    if name is None:
        return
    # An expected failure is reported as skipped too.
    if report.skipped:
        _guard[0].problems[name].append(f"{report.nodeid} was skipped")
    elif report.when == "call":
        _guard[0].ran.add(name)


@pytest.hookimpl(trylast=True)
def pytest_sessionfinish(session: pytest.Session) -> None:
    problems = _guard[0].all_problems() if _guard else []
    reporter = session.config.pluginmanager.get_plugin("terminalreporter")
    for problem in problems:
        if reporter is not None:
            reporter.write_line(
                f"error: {problem} (tests/extras), but {EXTRAS_VARIABLE} says its "
                "libraries are installed",
                red=True,
            )
    if problems:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def restore_write_permission(root: Path) -> None:
    """Give the owner read, write and search permission on ``root`` and on
    every directory under it, without following symbolic links, so that the
    tree can be removed. Files keep their modes: removing a file needs write
    permission on its directory only. Entries that disappear meanwhile, or
    whose mode cannot be changed, are left as they are."""
    pending = [root]
    while pending:
        directory = pending.pop()
        try:
            mode = os.lstat(directory).st_mode
            if not stat.S_ISDIR(mode):
                continue
            if stat.S_IMODE(mode) & 0o700 != 0o700:
                os.chmod(directory, stat.S_IMODE(mode) | 0o700)
            with os.scandir(directory) as entries:
                for entry in entries:
                    if entry.is_dir(follow_symlinks=False):
                        pending.append(Path(entry.path))
        except OSError:
            continue


@pytest.fixture
def tmp_path(tmp_path: Path) -> Iterator[Path]:
    """pytest's ``tmp_path``, with write permission restored in teardown
    (before pytest's own teardown removes the directory)."""
    yield tmp_path
    restore_write_permission(tmp_path)


@pytest.fixture(scope="session", autouse=True)
def _restore_write_permission_in_basetemp(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[None]:
    """After the last test of this process: restore write permission under
    the base directory, which also holds the directories of
    ``tmp_path_factory.mktemp`` that module and session fixtures use."""
    yield
    restore_write_permission(tmp_path_factory.getbasetemp())


THREAD_BUDGET = 24
"""The threads of all the workers of one run together, when there are at most
this many workers."""

_THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS")


def worker_threads(workers: int, environment: dict[str, str]) -> int:
    """The threads of one of ``workers`` workers, given the environment."""
    threads = max(1, THREAD_BUDGET // workers)
    for name in _THREAD_VARIABLES:
        value = environment.get(name, "")
        if value.isdigit() and int(value) > 0:
            threads = min(threads, int(value))
    return threads


def pytest_configure(config: pytest.Config) -> None:
    worker_input: dict[str, Any] | None = getattr(config, "workerinput", None)
    if worker_input is None:
        # The controlling process (or the only one) judges the guard.
        _start_guard(config)
        return
    threads = worker_threads(int(worker_input["workercount"]), dict(os.environ))
    for name in _THREAD_VARIABLES:
        os.environ[name] = str(threads)
    # Plugins loaded before this hook may have imported torch already.
    import torch

    torch.set_num_threads(threads)
