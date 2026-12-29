"""The workflows: what the shards of the tests run, where the jobs run, and
what a run may do, also one for a pull request from a fork."""

import re
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
NAMES = sorted(path.name for path in WORKFLOWS.iterdir())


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


def _check_pins(text: str) -> None:
    """Every action is named by a full commit, with its version in a comment."""
    lines = re.findall(r"^\s*(?:- )?uses: (.*)$", text, re.MULTILINE)
    for line in lines:
        assert re.fullmatch(r"[\w-]+/[\w./-]+@[0-9a-f]{40} # v\d+\.\d+\.\d+", line), (
            line
        )
    # The lines are all there is: YAML has other ways to write the same key.
    jobs = yaml.safe_load(text)["jobs"].values()
    parts = [*jobs, *(step for job in jobs for step in job.get("steps", []))]
    used = [part["uses"] for part in parts if "uses" in part]
    assert used
    assert sorted(used) == sorted(line.split(" # ")[0] for line in lines)


@pytest.mark.parametrize("name", NAMES)
def test_every_action_is_pinned_by_its_commit(name: str) -> None:
    _check_pins(_text(name))


def test_a_pull_request_gets_no_secret_no_write_permission_and_saves_no_cache() -> None:
    text = _text("ci.yml")
    assert not re.search(r"\$\{\{[^}]*secrets", text, re.IGNORECASE)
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


def _check_no_other_secret(name: str, text: str) -> None:
    """Nothing in the workflow but the upload reads a secret or names the
    environment that holds it."""
    workflow = yaml.safe_load(text)
    if name == "release.yml":
        del workflow["jobs"]["publish"]
    # GitHub reads the names of contexts and environments in any case.
    assert "secrets" not in str(workflow).lower()
    for job in workflow["jobs"].values():
        assert "pypi" not in str(job.get("environment")).lower()


@pytest.mark.parametrize("name", NAMES)
def test_no_job_but_the_upload_reads_a_secret(name: str) -> None:
    # An environment's secret reaches only a job that names the environment, and
    # `pypi` admits only version tags, after the owner's approval.
    _check_no_other_secret(name, _text(name))


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize(
    "job",
    [
        "environment: pypi",
        "environment: PyPI",
        "environment: {name: PyPI}",
        "env: {TOKEN: '${{ secrets.PYPI_API_TOKEN }}'}",
        "env: {TOKEN: '${{ Secrets.PYPI_API_TOKEN }}'}",
        "env: {TOKEN: '${{ toJSON(SECRETS) }}'}",
    ],
)
def test_another_job_with_the_environment_or_a_secret_is_refused(
    name: str, job: str
) -> None:
    text = _text(name).replace("\njobs:\n", f"\njobs:\n  other:\n    {job}\n", 1)
    assert "other" in yaml.safe_load(text)["jobs"]
    with pytest.raises(AssertionError):
        _check_no_other_secret(name, text)


def _check_upload(text: str) -> None:
    """The job that receives the token takes the checked files and uploads them,
    and nothing else, in actions named by their commit."""
    _check_pins(text)
    job = yaml.safe_load(text)["jobs"]["publish"]
    # No variables, container or services, which other steps could be hidden in.
    assert set(job) == {
        "needs",
        "if",
        "runs-on",
        "timeout-minutes",
        "permissions",
        "environment",
        "steps",
    }
    assert job["environment"] == {
        "name": "pypi",
        "url": "https://pypi.org/project/dlmkit-torch/",
    }
    assert not any("run" in step for step in job["steps"])
    steps = [{**step, "uses": step["uses"].split("@")[0]} for step in job["steps"]]
    # The token is the password of the upload only. The action makes attestations
    # with Trusted Publishing only. Its option skip-existing, which would pass
    # over a file with other contents, is not set.
    assert steps == [
        {
            "uses": "actions/download-artifact",
            "with": {"name": "dist", "path": "dist/"},
        },
        {
            "uses": "pypa/gh-action-pypi-publish",
            "with": {
                "password": "${{ secrets.PYPI_API_TOKEN }}",
                "attestations": False,
            },
        },
    ]


def test_the_job_with_the_token_only_uploads_the_checked_files() -> None:
    _check_upload(_text("release.yml"))


UPLOAD = "      - uses: pypa/gh-action-pypi-publish@"
OTHER = f"someone/other@{'0' * 40} # v1.0.0"


@pytest.mark.parametrize(
    ("pattern", "replacement"),
    [
        (r"(gh-action-pypi-publish)@.*", r"\1@main"),
        (r"(gh-action-pypi-publish)@\S+", r"\1@v1.14.3"),
        (r"(download-artifact)@[0-9a-f]{40}", r"\1@9000827"),
        (UPLOAD, f"      - uses: {OTHER}\n{UPLOAD}"),
        (UPLOAD, f"      - {{uses: someone/other@main}}\n{UPLOAD}"),
        (UPLOAD, f"      - run: env\n{UPLOAD}"),
        (r"pypa/gh-action-pypi-publish@", "someone/gh-action-pypi-publish@"),
        (r"(          path: dist/)", r"\1\n          token: ${{ secrets.OTHER }}"),
        (r"(          attestations: false)", r"\1\n          skip-existing: true"),
        (
            r"(    permissions: \{\}\n    environment:)",
            r"    env: {TOKEN: '${{ secrets.PYPI_API_TOKEN }}'}\n\1",
        ),
    ],
    ids=[
        "branch",
        "tag",
        "short commit",
        "another action",
        "another action in flow style",
        "a command",
        "another owner",
        "a secret for another step",
        "skip-existing",
        "the token in a variable",
    ],
)
def test_a_weaker_upload_job_is_refused(pattern: str, replacement: str) -> None:
    text, changed = re.subn(pattern, replacement, _text("release.yml"))
    assert changed == 1
    assert yaml.safe_load(text)["jobs"]["publish"]
    with pytest.raises(AssertionError):
        _check_upload(text)


def test_the_last_check_waits_for_every_job() -> None:
    jobs = _workflow("ci.yml")["jobs"]
    assert set(jobs["passed"]["needs"]) == set(jobs) - {"passed", "deploy"}
    assert jobs["deploy"]["needs"] == "passed"
