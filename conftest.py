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

Strict baseline comparisons
---------------------------

``tests/plain/test_baseline.py`` compares the current classes with the
records made at a pinned commit, and skips a case when the environment
differs from the recorded one. Where the comparisons are required, the
environment variable ``DLMKIT_BASELINE_STRICT=1`` makes the controlling
process fail the run unless every required baseline test ran and passed
(none skipped, deselected, not collected or failed): the checks of the
records' integrity (the parts against the manifest, the retirements, the
set of cases, each part's provenance and environment, each case's procedure
hash) and the comparison of each required case. The parts and cases come
from the manifest ``tests/plain/baseline/baseline.json`` alone (every listed
case that is not retired), never from the record files it protects. The
manifest also lists, under ``comparisons``, tests elsewhere that compare
another code path with a case's records; those of the required cases are
required too. The second record set, whose initial weights need no composed
model, has its own manifest there, ``weighted.json``, and its own tests,
``tests/plain/test_weighted_baseline.py``: every one that its manifest implies
is required as well. That manifest cannot list ``comparisons``: the other tests
that compare with its records are named in ``WEIGHTED_COMPARISONS``
below, and those of its required cases are required too. A missing or unreadable
manifest of either set stops the run. Like
the extras' variable, it is removed from the environment once read.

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

import json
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


BASELINE_VARIABLE = "DLMKIT_BASELINE_STRICT"
"""Set to ``1`` to require every baseline test to run and pass."""
BASELINE_DIRECTORY = Path(__file__).resolve().parent / "tests" / "plain" / "baseline"
BASELINE_TESTS = "tests/plain/test_baseline.py::"
WEIGHTED_TESTS = "tests/plain/test_weighted_baseline.py::"

WEIGHTED_COMPARISONS = {
    "collator": [
        "tests/extras/accelerate/test_plain_trainer.py"
        f"::test_the_batches_reach_the_method_as_recorded[{model}-{form}]"
        for model in ("llada", "transformer")
        for form in ("dataset", "list")
    ],
    **{
        case: [f"{WEIGHTED_TESTS}{test}_the_weighted_baseline[{case}]"]
        for test, cases in {
            "test_the_step_form_matches": (
                "transformer_mdlm_sampler",
                "llada_sampler",
                "llada_sampler_more",
            ),
            "test_the_checkpointed_losses_match": (
                "llada_block",
                "nemotron_block",
                "nemotron_block_causal",
            ),
            "test_sedd_in_bd3lms_layout_matches": (
                "sedd",
                "sedd_sampler",
                "sedd_bound",
            ),
        }.items()
        for case in cases
    },
}
"""The tests that compare with the second record set beside the one comparison of
each case, by its case: what the trainer passes on, and the outputs of a case
computed by another path. They are named here because its manifest describes the
records only."""


def _required_cases(manifest: dict[str, Any]) -> list[str]:
    retired = {entry.get("case") for entry in manifest["retired"]}
    return [
        case
        for part in manifest["parts"]
        for case in part["cases"]
        if case not in retired
    ]


def _manifest(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise pytest.UsageError(
            f"{BASELINE_VARIABLE}=1 needs the manifest {path}: {error}"
        ) from error


def required_weighted_tests(directory: Path) -> set[str]:
    """The node ids of the tests of the second record set that a strict run
    requires, from its manifest: the integrity checks, the comparison of each
    required case, and the tests that ``WEIGHTED_COMPARISONS`` names for those
    cases. That manifest cannot list other comparisons."""
    manifest = _manifest(directory / "weighted.json")
    if "comparisons" in manifest:
        raise pytest.UsageError("weighted.json cannot list comparisons")
    cases = _required_cases(manifest)
    names = [
        "test_the_weighted_records_match_their_manifest",
        "test_every_case_has_a_weighted_record",
    ]
    names += [f"test_the_outputs_match_the_weighted_baseline[{case}]" for case in cases]
    others = [id for case in cases for id in WEIGHTED_COMPARISONS.get(case, [])]
    return {WEIGHTED_TESTS + name for name in names} | set(others)


def required_baseline_tests(directory: Path) -> set[str]:
    """The node ids of the baseline tests that a strict run requires, from
    the manifest: the integrity checks, per listed part and per required
    case, and the comparison of each required case."""
    manifest = _manifest(directory / "baseline.json")
    parts = [part["name"] for part in manifest["parts"]]
    cases = _required_cases(manifest)
    names = [
        "test_the_record_parts_match_the_manifest",
        "test_retirements_are_justified",
        "test_every_case_is_recorded_once_and_compared_unless_retired",
    ]
    names += [f"test_a_record_file_names_its_commit_and_tensors[{p}]" for p in parts]
    names += [f"test_a_record_file_holds_the_environment[{p}]" for p in parts]
    names += [f"test_the_procedure_of_a_case_is_the_recorded_one[{c}]" for c in cases]
    names += [f"test_the_current_classes_match_the_baseline[{c}]" for c in cases]
    return {BASELINE_TESTS + name for name in names} | set(
        required_comparisons(manifest)
    )


def required_comparisons(manifest: dict[str, Any]) -> list[str]:
    """The node ids that the manifest lists under ``comparisons`` (tests
    elsewhere that compare another code path with a case's records) for
    the cases that are not retired."""
    comparisons = manifest.get("comparisons", {})
    if not isinstance(comparisons, dict) or not all(
        isinstance(ids, list) and all(isinstance(i, str) for i in ids)
        for ids in comparisons.values()
    ):
        raise ValueError(
            f"comparisons in {BASELINE_DIRECTORY.name}/baseline.json must map "
            "cases to lists of node ids"
        )
    retired = {entry.get("case") for entry in manifest["retired"]}
    return [
        node_id
        for case, node_ids in comparisons.items()
        if case not in retired
        for node_id in node_ids
    ]


class _BaselineGuard:
    """The state of the strict baseline check in the controlling process."""

    def __init__(self, required: set[str]) -> None:
        self.required = required
        self.passed: set[str] = set()
        self.skipped: list[str] = []

    def problems(self) -> list[str]:
        missing = sorted(self.required - self.passed)
        return [*self.skipped, *(f"{test} did not pass" for test in missing)]


_baseline: list[_BaselineGuard] = []  # one guard in a strict run, else none


def _start_baseline_guard() -> None:
    value = os.environ.pop(BASELINE_VARIABLE, "")
    if value not in ("", "0", "1"):
        raise pytest.UsageError(f"{BASELINE_VARIABLE} must be 0 or 1, got {value!r}")
    if value == "1":
        required = required_baseline_tests(BASELINE_DIRECTORY)
        required |= required_weighted_tests(BASELINE_DIRECTORY)
        _baseline.append(_BaselineGuard(required))


def pytest_collectreport(report: pytest.CollectReport) -> None:
    name = _guard[0].directory(report.nodeid) if _guard else None
    if name is not None and report.skipped:
        _guard[0].problems[name].append(f"{report.nodeid} was skipped while collected")


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    if _baseline and report.nodeid in _baseline[0].required:
        if report.skipped:
            _baseline[0].skipped.append(f"{report.nodeid} was skipped")
        elif report.when == "call" and report.passed:
            _baseline[0].passed.add(report.nodeid)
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
    baseline = _baseline[0].problems() if _baseline else []
    for problem in baseline:
        if reporter is not None:
            reporter.write_line(
                f"error: the baseline test {problem}, but {BASELINE_VARIABLE}=1 "
                "requires it to run and pass",
                red=True,
            )
    if problems or baseline:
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
        # The controlling process (or the only one) judges the guards.
        _start_guard(config)
        _start_baseline_guard()
        return
    threads = worker_threads(int(worker_input["workercount"]), dict(os.environ))
    for name in _THREAD_VARIABLES:
        os.environ[name] = str(threads)
    # Plugins loaded before this hook may have imported torch already.
    import torch

    torch.set_num_threads(threads)
