"""The documentation site (zensical.toml) lists every document.

The site's navigation is written out by hand, so a document added under docs/
(a release note, most often) is on the site only once it has an entry. The
Japanese README stays out of the site, which is in English only. Every code
block of a page renders as code on the site, as it does on GitHub.
"""

import re
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
FENCE_INFO = re.compile(r"^[ \t]*```(.*)$", re.MULTILINE)
# A language name as SuperFences reads it at the start of an info string.
LANGUAGE = r"[\w#.+-]+"


def _config() -> dict:
    with (ROOT / "zensical.toml").open("rb") as file:
        return tomllib.load(file)["project"]


def _pages(entries: list) -> list[str]:
    """The file of every page of a navigation, in order."""
    pages = []
    for entry in entries:
        if isinstance(entry, str):
            pages.append(entry)
        elif isinstance(entry, dict):
            for value in entry.values():
                pages += [value] if isinstance(value, str) else _pages(value)
        else:
            raise TypeError(f"unexpected navigation entry {entry!r}")
    return pages


def _excluded() -> set[str]:
    patterns = _config().get("exclude_docs", "").split()
    assert all(pattern.startswith("/") for pattern in patterns), patterns
    return {pattern.removeprefix("/") for pattern in patterns}


def test_docs_dir_is_docs() -> None:
    assert _config()["docs_dir"] == "docs"


def test_every_document_is_in_the_navigation_once() -> None:
    pages = _pages(_config()["nav"])
    assert len(pages) == len(set(pages)), pages
    documents = {
        str(path.relative_to(DOCS)) for path in DOCS.rglob("*.md")
    } - _excluded()
    assert set(pages) == documents


def test_every_release_note_is_on_the_site() -> None:
    pages = set(_pages(_config()["nav"]))
    notes = [
        f"releases/{path.name}"
        for path in (DOCS / "releases").glob("*.md")
        if path.name != "README.md"
    ]
    assert notes
    assert set(notes) <= pages


def test_the_japanese_readme_is_not_on_the_site() -> None:
    assert "README-ja.md" in _excluded()


def _fence_infos(text: str) -> list[str]:
    """The info strings of the opening fences of ``text``, indented ones (in
    lists) included."""
    fences = FENCE_INFO.findall(text)
    assert len(fences) % 2 == 0, "a code fence is not closed"
    return fences[::2]


def test_fence_infos_are_paired() -> None:
    text = "```python downloads\nx = 1\n```\n\n- item\n\n  ```\n  plain\n  ```\n"
    assert _fence_infos(text) == ["python downloads", ""]


def _relaxed_headers() -> bool:
    extensions = _config()["markdown_extensions"]
    return (
        extensions.get("pymdownx", {})
        .get("superfences", {})
        .get("relaxed_headers", False)
    )


def test_every_code_block_of_the_site_renders_as_code() -> None:
    # SuperFences rejects a fence whose info string has words after the
    # language that are not its own options (``python downloads``), and the
    # page then shows the code as prose, its comments as headings. With
    # relaxed headers it reads the language and ignores the rest, as GitHub
    # does.
    word = re.compile(rf"(?:{LANGUAGE})?")
    marked = re.compile(rf"(?:{LANGUAGE}(?: .*)?)?")
    accepted = marked if _relaxed_headers() else word
    pages = set(_pages(_config()["nav"]))
    rejected = {
        page: infos
        for page in sorted(pages)
        if (
            infos := [
                info
                for info in _fence_infos((DOCS / page).read_text(encoding="utf-8"))
                if not accepted.fullmatch(info)
            ]
        )
    }
    assert not rejected, f"fences the site renders as prose: {rejected}"
