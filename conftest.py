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
        return
    threads = worker_threads(int(worker_input["workercount"]), dict(os.environ))
    for name in _THREAD_VARIABLES:
        os.environ[name] = str(threads)
    # Plugins loaded before this hook may have imported torch already.
    import torch

    torch.set_num_threads(threads)
