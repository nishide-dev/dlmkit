"""The documentation site (zensical.toml) lists every document.

The site's navigation is written out by hand, so a document added under docs/
(a release note, most often) is on the site only once it has an entry. The
Japanese README stays out of the site, which is in English only.
"""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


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
