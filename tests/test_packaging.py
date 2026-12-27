"""The distribution's metadata, its claims about Python against what CI tests,
the optional libraries against the extras, and the contents of the wheel."""

import re
import subprocess
import tarfile
import tomllib
import zipfile
from email.parser import Parser
from pathlib import Path

import pytest

import dlmkit
from dlmkit import _optional

ROOT = Path(__file__).resolve().parents[1]
NOTICES = "THIRD_PARTY_NOTICES.md"
CI = ROOT / ".github" / "workflows" / "ci.yml"


def _pyproject() -> dict:
    with (ROOT / "pyproject.toml").open("rb") as file:
        return tomllib.load(file)


def _project() -> dict:
    return _pyproject()["project"]


def _name(requirement: str) -> str:
    match = re.match(r"[A-Za-z0-9_.-]+", requirement)
    assert match is not None, requirement
    return match.group().lower().replace("_", "-")


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def _tested_pythons() -> set[str]:
    """The Python versions CI checks: the project environment's
    (.python-version) and those the wheel check names with ``--python``."""
    default = (ROOT / ".python-version").read_text().strip()
    named = re.findall(r"check_wheel\.sh --python (\S+)", CI.read_text())
    return {default, *named}


def test_metadata() -> None:
    project = _project()

    assert (ROOT / project["readme"]).is_file()
    assert set(project["urls"]) == {"Repository", "Issues", "Changelog"}
    assert all(
        url.startswith("https://github.com/nishide-dev/dlmkit")
        for url in project["urls"].values()
    )
    pythons = {
        classifier.rsplit(" :: ", 1)[1]
        for classifier in project["classifiers"]
        if re.fullmatch(r"Programming Language :: Python :: 3\.\d+", classifier)
    }
    assert pythons == _tested_pythons()
    assert project["requires-python"] == f">={min(pythons, key=_version_key)}"


def test_ci_checks_the_lower_bounds() -> None:
    assert re.search(r"check_wheel\.sh --lowest$", CI.read_text(), re.MULTILINE)


def test_ci_runs_the_plain_models_tests_at_the_lower_bounds() -> None:
    assert re.search(
        r"check_wheel\.sh --lowest --tests --workers \"\$\{TEST_WORKERS\}\"$",
        CI.read_text(),
        re.MULTILINE,
    )


def test_the_extras_of_the_tests_at_the_lower_bounds_each_have_one_lower_bound() -> (
    None
):
    # The wheel check's --lowest --tests installs exactly these bounds too.
    script = (ROOT / "scripts" / "check_wheel.sh").read_text()
    match = re.search(r'^TEST_EXTRAS="([^"]+)"$', script, re.MULTILINE)
    assert match is not None
    extras = _project()["optional-dependencies"]
    for extra in match[1].split(","):
        for requirement in extras[extra]:
            assert re.fullmatch(r"[A-Za-z0-9_.-]+>=[^,;\s]+", requirement), requirement


# The plain test files left out of the run at the lower bounds, each with its
# reason. torchao is a dependency group, not an extra, and is not installed in
# that run; its declared lowest version (0.18.0) cannot be imported with the
# lowest torch declared (2.7). CI runs the file in its separate torchao step.
#
# The files named test_plain_gate*.py test the harnesses of the comparisons with
# published weights.
# Before loading, each harness compares the installed torch and transformers
# with the versions in uv.lock, and on a difference it loads nothing and gives
# every comparison as `not_run`. The tests replace the references (and the
# versions registered for a generation set) with ones recorded here, not the
# lock file's versions, so those that expect a comparison to be made fail at
# the lower bounds. Two files have a second reason there:
# - test_plain_gate.py records torch's version with its build label
#   (`2.7.0+cpu`), and the harness compares it with the version without one.
# - test_plain_gate_families.py has a test that needs dlmkit imported from the
#   repository's files, not from an installed wheel.
#
# test_plain_published_ddit.py needs the published weights of MDLM and BD3-LM,
# test_plain_published_score_ddit.py those of SEDD, UDLM and Duo, and
# test_plain_published_elf.py those of ELF-B and T5-small, which are not
# distributed: without them their tests skip, and that run fails on a skipped
# test.
NOT_AT_THE_LOWER_BOUNDS = {
    "tests/extras/torchao/test_plain_torchao.py",
    "tests/models/ports/test_plain_gate.py",
    "tests/models/ports/test_plain_gate_diffusion_gemma.py",
    "tests/models/ports/test_plain_gate_families.py",
    "tests/models/ports/test_plain_gate_gpu.py",
    "tests/models/ports/test_plain_published_ddit.py",
    "tests/models/ports/test_plain_published_elf.py",
    "tests/models/ports/test_plain_published_score_ddit.py",
}


def test_the_tests_at_the_lower_bounds_name_every_plain_test_file() -> None:
    script = (ROOT / "scripts" / "check_wheel.sh").read_text()
    match = re.search(r"^TESTS=\(\n(.*?)^\)$", script, re.MULTILINE | re.DOTALL)
    assert match is not None
    named = {line.strip().strip('"') for line in match[1].splitlines()}
    plain = {
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "tests").rglob("test_plain_*.py")
    }
    # An exception names a file that exists and that the run leaves out.
    assert plain >= NOT_AT_THE_LOWER_BOUNDS
    assert not NOT_AT_THE_LOWER_BOUNDS & named
    assert plain - NOT_AT_THE_LOWER_BOUNDS <= named
    # The entries that the pattern test_plain_*.py does not find.
    assert {
        "tests/test_installed_package.py",
        "tests/plain",
        # The plain BD3LM's time_range() reads its stored scalars with it.
        "tests/test_shortest_decimal.py",
        # The plain models' comparisons give each side its inputs with it.
        "tests/test_copies.py",
        # The checks of ELF's representation, which the plain ELFConfig shares.
        "tests/models/test_elf_configuration.py",
    } <= named
    for entry in named:
        assert (ROOT / entry.split("::")[0]).exists(), entry


def test_required_dependencies_each_have_one_lower_bound() -> None:
    # The wheel check's --lowest installs exactly these bounds.
    for dependency in _project()["dependencies"]:
        assert re.fullmatch(r"[A-Za-z0-9_.-]+>=[^,;\s]+", dependency), dependency


def test_an_alias_extra_installs_its_target() -> None:
    extras = _project()["optional-dependencies"]
    assert _optional.EXTRA_ALIASES == {"eval": "lm-eval"}
    for alias, target in _optional.EXTRA_ALIASES.items():
        assert target in extras
        assert extras[alias] == [f"dlmkit[{target}]"]


def test_optional_libraries_match_the_extras() -> None:
    extras = _project()["optional-dependencies"]
    declared = {
        (_name(requirement), extra)
        for extra, requirements in extras.items()
        if extra not in _optional.EXTRA_ALIASES
        for requirement in requirements
    }
    registered = {
        (library.distribution, library.extra)
        for library in _optional.OPTIONAL_LIBRARIES
    }
    assert registered == declared
    required = {_name(requirement) for requirement in _project()["dependencies"]}
    assert required.isdisjoint(name for name, _ in registered)


def test_version_agrees_with_the_package() -> None:
    assert dlmkit.__version__ == _project()["version"]


@pytest.fixture(scope="module")
def wheel(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("dist")
    subprocess.run(
        ["uv", "build", "--quiet", "--wheel", "--out-dir", str(out), str(ROOT)],
        check=True,
    )
    (path,) = out.glob("dlmkit-*.whl")
    return path


def test_wheel_contents(wheel: Path) -> None:
    version = _project()["version"]
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
        metadata = Parser().parsestr(
            archive.read(f"dlmkit-{version}.dist-info/METADATA").decode()
        )

    modules = {name for name in names if not name.startswith("dlmkit-")}
    assert all(name.startswith("dlmkit/") for name in modules), modules
    expected = {
        "dlmkit/__init__.py",
        "dlmkit/_optional.py",
        "dlmkit/py.typed",
        *(f"dlmkit/{name}/__init__.py" for name in dlmkit.SUBPACKAGES),
    }
    assert expected <= modules
    assert f"dlmkit-{version}.dist-info/licenses/LICENSE" in names
    # Third-party material in the package is attributed in a file that ships
    # with it, like the licence.
    assert f"dlmkit-{version}.dist-info/licenses/{NOTICES}" in names

    assert metadata["Version"] == version
    assert metadata["License-Expression"] == "Apache-2.0"
    required = [
        requirement
        for requirement in metadata.get_all("Requires-Dist") or []
        if "extra ==" not in requirement
    ]
    assert sorted(required) == sorted(_project()["dependencies"])
    assert set(metadata.get_all("Provides-Extra") or []) == set(
        _project()["optional-dependencies"]
    )


@pytest.fixture(scope="module")
def sdist(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("sdist")
    subprocess.run(
        ["uv", "build", "--quiet", "--sdist", "--out-dir", str(out), str(ROOT)],
        check=True,
    )
    (path,) = out.glob("dlmkit-*.tar.gz")
    return path


def test_sdist_holds_the_licence_and_the_notices(sdist: Path) -> None:
    version = _project()["version"]
    with tarfile.open(sdist) as archive:
        names = set(archive.getnames())
    top = f"dlmkit-{version}"
    assert {f"{top}/LICENSE", f"{top}/{NOTICES}", f"{top}/pyproject.toml"} <= names


def test_notices_name_each_file_with_third_party_material() -> None:
    # Each source file that holds third-party material says so next to it, and
    # the notices file lists it.
    notices = (ROOT / NOTICES).read_text(encoding="utf-8")
    # The experiment scripts are not distributed, but the licences of the
    # material they adapt still ask for the notice.
    marked = sorted(
        str(path.relative_to(ROOT))
        for top in ("src", "experiments")
        for path in (ROOT / top).rglob("*.py")
        if "Third-party material:" in path.read_text(encoding="utf-8")
    )
    assert marked
    missing = [path for path in marked if f"`{path}`" not in notices]
    assert not missing, f"not listed in {NOTICES}: {missing}"
