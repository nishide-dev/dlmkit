"""The threads of the pytest-xdist workers, bounded by the repository's
conftest.py so that one parallel run uses a fixed number of threads in all."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]


def _root_conftest() -> ModuleType:
    spec = importlib.util.spec_from_file_location("root_conftest", ROOT / "conftest.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("workers", "environment", "threads"),
    [
        (12, {}, 2),
        (8, {}, 3),
        (16, {}, 1),
        # Above the budget's number of workers, one thread each.
        (48, {}, 1),
        (1, {}, 24),
        # A smaller request in the environment wins; a larger one does not.
        (4, {"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4"}, 4),
        (12, {"OMP_NUM_THREADS": "4"}, 2),
        (2, {"MKL_NUM_THREADS": "3"}, 3),
        (12, {"OMP_NUM_THREADS": "1"}, 1),
        # Values that are not a positive number are ignored.
        (12, {"OMP_NUM_THREADS": "0", "MKL_NUM_THREADS": "many"}, 2),
    ],
)
def test_worker_threads_share_the_budget(
    workers: int, environment: dict[str, str], threads: int
) -> None:
    conftest = _root_conftest()

    assert conftest.THREAD_BUDGET == 24
    assert conftest.worker_threads(workers, environment) == threads


def test_this_worker_uses_its_share() -> None:
    workers = os.environ.get("PYTEST_XDIST_WORKER_COUNT")
    if workers is None:
        # One process: the environment is left as it is.
        return
    threads = _root_conftest().worker_threads(int(workers), {})
    assert torch.get_num_threads() <= threads
    assert int(os.environ["OMP_NUM_THREADS"]) <= threads
    assert int(os.environ["MKL_NUM_THREADS"]) <= threads


PROBE = """
import os
import subprocess
import sys

import pytest


@pytest.mark.parametrize("index", range(6))
def test_probe(index: int) -> None:
    import torch

    child = subprocess.run(
        [sys.executable, "-c", "import torch; print(torch.get_num_threads())"],
        capture_output=True, text=True, check=True,
    )
    print(f"probe {torch.get_num_threads()} {child.stdout.strip()} "
          f"{os.environ['OMP_NUM_THREADS']}")
"""


def _probes(tmp_path: Path, arguments: list[str], **environment: str) -> list[str]:
    """Run six probes, each of which reports its threads, those of a process
    it starts and its OMP_NUM_THREADS; return the reports."""
    (tmp_path / "test_probe.py").write_text(PROBE, encoding="utf-8")
    (tmp_path / "conftest.py").write_text(
        (ROOT / "conftest.py").read_text(encoding="utf-8"), encoding="utf-8"
    )
    base = {k: v for k, v in os.environ.items() if not k.startswith("PYTEST_XDIST_")}
    # By default MKL, and with it a new torch process, uses no more threads than
    # the machine has physical cores, whatever the variables ask for.
    base["MKL_DYNAMIC"] = "FALSE"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            "-rP",
            # Inside this test's tmp_path, not in the base directory every
            # run of the user shares.
            f"--basetemp={tmp_path / 'basetemp'}",
            *arguments,
            str(tmp_path),
        ],
        cwd=tmp_path,
        env={**base, **environment},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    probes = [line for line in result.stdout.splitlines() if line.startswith("probe ")]
    assert len(probes) == 6, result.stdout
    return probes


def test_the_processes_of_a_parallel_run_inherit_the_share(tmp_path: Path) -> None:
    # Three workers; the run's own environment asks for more.
    probes = _probes(tmp_path, ["-n", "3"], OMP_NUM_THREADS="16", MKL_NUM_THREADS="16")

    assert probes == ["probe 8 8 8"] * 6


def test_a_run_in_one_process_inside_a_worker_keeps_its_environment(
    tmp_path: Path,
) -> None:
    # A run in one process started by a test that runs in a worker inherits
    # the worker's variables, pytest-xdist's among them; it is not a worker,
    # and keeps the limit it inherits through OMP_NUM_THREADS.
    probes = _probes(
        tmp_path,
        [],
        PYTEST_XDIST_WORKER="gw0",
        PYTEST_XDIST_WORKER_COUNT="12",
        OMP_NUM_THREADS="5",
        MKL_NUM_THREADS="5",
    )

    assert probes == ["probe 5 5 5"] * 6
