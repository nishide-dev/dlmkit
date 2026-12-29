"""The workflows: what the shards of the tests run, where the jobs run, and
what a run may do, also one for a pull request from a fork."""

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
NAMES = ["ci.yml", "release.yml"]


def _text(name: str) -> str:
    return (WORKFLOWS / name).read_text(encoding="utf-8")


def _workflow(name: str) -> dict[Any, Any]:
    return yaml.safe_load(_text(name))


def _tests_under(directory: Path, patterns: list[str]) -> set[Path]:
    """The files under ``directory`` that pytest collects, given its setting
    ``python_files``."""
    return {file for pattern in patterns for file in directory.rglob(pattern)}


def _files(paths: str, patterns: list[str]) -> list[str]:
    """The test files of a shard's ``paths``: directories, files and patterns,
    less those under a directory named by ``--ignore``. A file named twice is
    there twice."""
    words = paths.split()
    ignored = [w.removeprefix("--ignore=") for w in words if w.startswith("--")]
    assert all(f"--ignore={path}" in words for path in ignored), paths
    found = []
    for word in words:
        if word.startswith("--"):
            continue
        matches = sorted(ROOT.glob(word))
        assert matches, f"{word} names nothing"
        for match in matches:
            found += _tests_under(match, patterns) if match.is_dir() else [match]
    names = [file.relative_to(ROOT).as_posix() for file in found]
    return [n for n in names if not any(n.startswith(f"{i}/") for i in ignored)]


def test_every_test_file_is_in_one_shard(pytestconfig: pytest.Config) -> None:
    # The setting of pyproject.toml, or pytest's default where it has none.
    patterns = pytestconfig.getini("python_files")
    jobs = _workflow("ci.yml")["jobs"]
    shards = [shard["paths"] for shard in jobs["test"]["strategy"]["matrix"]["include"]]
    # The job for the extras names its directory in the command.
    (command,) = [
        step["run"] for step in jobs["extras"]["steps"] if step.get("name") == "Pytest"
    ]
    assert command.endswith(" tests/extras")
    run = [
        name for paths in [*shards, "tests/extras"] for name in _files(paths, patterns)
    ]
    files = _tests_under(ROOT / "tests", patterns)
    assert sorted(run) == sorted(p.relative_to(ROOT).as_posix() for p in files)


def test_the_test_job_runs_the_paths_of_its_shard() -> None:
    (step,) = [
        step
        for step in _workflow("ci.yml")["jobs"]["test"]["steps"]
        if step.get("name") == "Pytest"
    ]
    assert step["env"]["PATHS"] == "${{ matrix.paths }}"
    # The shard's paths are the command's only ones, unquoted: the shell splits them.
    assert re.fullmatch(
        r'uv run --no-sync pytest -n "\$\{TEST_WORKERS\}" -m "[^"]+" \$\{PATHS\}',
        step["run"],
    )


def test_ci_leaves_out_what_needs_the_recorded_machine() -> None:
    # The runners' CPUs and the CPU build of torch are not the recorded ones:
    # a strict run would fail there. The release procedure asks for it instead.
    assert "DLMKIT_BASELINE_STRICT" not in _text("ci.yml")
    workflow = _workflow("ci.yml")
    assert workflow["env"]["DLMKIT_GOLDEN_TOLERANT"] == "1"
    (command,) = [
        step["run"]
        for step in workflow["jobs"]["test"]["steps"]
        if step.get("name") == "Pytest"
    ]
    assert '-m "not recorded_cpu"' in command
    procedure = (ROOT / "docs" / "releases" / "README.md").read_text(encoding="utf-8")
    assert "DLMKIT_BASELINE_STRICT=1 uv run pytest -n 24" in procedure


@pytest.mark.parametrize("name", NAMES)
def test_every_job_runs_on_a_github_hosted_runner(name: str) -> None:
    # Code of a pull request from anyone must not reach a machine of ours.
    jobs = _workflow(name)["jobs"]
    assert {job["runs-on"] for job in jobs.values()} == {"ubuntu-latest"}


@pytest.mark.parametrize("name", NAMES)
def test_every_action_is_pinned_by_its_commit(name: str) -> None:
    uses = re.findall(r"^\s*(?:- )?uses: (.*)$", _text(name), re.MULTILINE)
    assert uses
    for line in uses:
        assert re.fullmatch(r"[\w-]+/[\w./-]+@[0-9a-f]{40} # v\d+\.\d+\.\d+", line), (
            line
        )


def test_a_pull_request_gets_no_secret_no_write_permission_and_saves_no_cache() -> None:
    text = _text("ci.yml")
    assert not re.search(r"\$\{\{[^}]*secrets", text)
    workflow = _workflow("ci.yml")
    # YAML 1.1 reads the key `on` as true.
    assert workflow[True] == {"push": {"branches": ["main"]}, "pull_request": None}
    assert workflow["permissions"] == {"contents": "read"}
    on_main = "github.ref == 'refs/heads/main'"
    for name, job in workflow["jobs"].items():
        if "write" in job.get("permissions", {}).values():
            assert name == "deploy"
            assert "github.event_name == 'push'" in job["if"] and on_main in job["if"]
        for step in job["steps"]:
            options = step.get("with", {})
            if options.get("enable-cache"):
                assert options["save-cache"] in (False, f"${{{{ {on_main} }}}}")


def test_only_the_job_that_uploads_reads_a_secret() -> None:
    # An environment's secret reaches only a job that names the environment, and
    # `pypi` admits only version tags, after the owner's approval.
    for path in sorted(WORKFLOWS.iterdir()):
        workflow = _workflow(path.name)
        jobs = workflow.pop("jobs")
        assert "secrets" not in str(workflow), path.name
        for name, job in jobs.items():
            uploads = (path.name, name) == ("release.yml", "publish")
            read = re.findall(r"\bsecrets\b[^\s}]*", str(job))
            assert read == (["secrets.PYPI_API_TOKEN"] if uploads else []), name
            assert ("pypi" in str(job.get("environment"))) == uploads, name


def test_the_last_check_waits_for_every_job() -> None:
    jobs = _workflow("ci.yml")["jobs"]
    assert set(jobs["passed"]["needs"]) == set(jobs) - {"passed", "deploy"}
    assert jobs["deploy"]["needs"] == "passed"
