"""Release notes and the package version.

The release workflow (.github/workflows/release.yml) publishes
docs/releases/<tag>.md for a pushed tag that equals ``v`` plus the package
version, so a released version without its note cannot be published.
"""

import re
import tomllib
from pathlib import Path

import pytest

import dlmkit

ROOT = Path(__file__).resolve().parents[1]
RELEASES = ROOT / "docs" / "releases"
# The sections of a note, in order; a note leaves out those it has nothing for.
SECTIONS = (
    "Highlights",
    "Added",
    "Changed",
    "Fixed",
    "Supported versions",
    "Validation",
    "Known limitations",
    "Compatibility",
)
NOTES = sorted([*RELEASES.glob("v*.md"), RELEASES / "unreleased.md"])


def _version() -> str:
    with (ROOT / "pyproject.toml").open("rb") as file:
        return tomllib.load(file)["project"]["version"]


def test_version_is_a_release_or_a_development_version() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+(\.dev\d+)?", _version())


def test_a_released_version_has_its_note() -> None:
    version = _version()
    note = RELEASES / f"v{version}.md"
    # A development version is published by no tag, so it has no note yet.
    assert note.is_file() or ".dev" in version, f"{note.relative_to(ROOT)} is missing"


def test_package_version_agrees() -> None:
    assert dlmkit.__version__ == _version()


def test_workflow_reads_the_version_line() -> None:
    # release.yml takes the version from the one line of this form.
    lines = re.findall(
        r'^version = "(.*)"$', (ROOT / "pyproject.toml").read_text(), re.MULTILINE
    )
    assert lines == [_version()]
    workflow = (ROOT / ".github" / "workflows" / "release.yml").read_text()
    assert """sed -n 's/^version = "\\(.*\\)"$/\\1/p' pyproject.toml""" in workflow


def _check_sections(text: str, *, unreleased: bool) -> None:
    assert text.strip(), "a note is not empty"
    assert not text.startswith("#"), "the GitHub Release supplies the title"
    headings = re.findall(r"^(#+) (.*)$", text, re.MULTILINE)
    assert all(level == "##" for level, _ in headings), headings
    names = [name for _, name in headings]
    # Only unreleased.md may be its opening paragraph alone.
    assert names or unreleased, "a release note has at least one section"
    assert all(name in SECTIONS for name in names), names
    assert names == sorted(names, key=SECTIONS.index)


@pytest.mark.parametrize("note", NOTES, ids=lambda path: path.name)
def test_note_sections_are_in_order(note: Path) -> None:
    text = note.read_text(encoding="utf-8")
    _check_sections(text, unreleased=note.name == "unreleased.md")


def test_documented_start_of_unreleased_is_valid() -> None:
    # The procedure recreates unreleased.md from this block after a release.
    index = (RELEASES / "README.md").read_text(encoding="utf-8")
    blocks = re.findall(r"^```markdown\n(.*?)^```", index, re.MULTILINE | re.DOTALL)
    assert len(blocks) == 1
    start = blocks[0].replace("<version>", "0.1.0")
    _check_sections(start, unreleased=True)
    with pytest.raises(AssertionError, match="at least one section"):
        _check_sections(start, unreleased=False)


@pytest.mark.parametrize("note", NOTES, ids=lambda path: path.name)
def test_notes_are_listed(note: Path) -> None:
    index = (RELEASES / "README.md").read_text(encoding="utf-8")
    assert f"]({note.name})" in index


INSTALL = """```bash
uv add dlmkit-torch                          # in a uv project
pip install dlmkit-torch                     # or with pip
pip install "dlmkit-torch[accelerate,peft]"  # with extras
```
"""


@pytest.mark.parametrize("name", ["README.md", "docs/README-ja.md", "docs/index.md"])
def test_the_install_commands_name_no_version(name: str) -> None:
    # They install the latest release, so a release does not change them.
    text = (ROOT / name).read_text(encoding="utf-8")
    assert text.count(INSTALL) == 1
    git = re.findall(r"git\+https://\S+?\.git(\S*)\"", text)
    # Only the page of the site shows how to install unreleased changes.
    assert git == (["@main"] if name == "docs/index.md" else [])
