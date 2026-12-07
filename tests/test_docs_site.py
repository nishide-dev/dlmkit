"""The documentation site (zensical.toml) lists every document.

The site's navigation is written out by hand, so a document added under docs/
is on the site only once it has an entry. The Japanese README stays out of the
site, which is in English only, and so do the release notes, which are
published as GitHub releases. Every code block of a page renders as code on
the site, as it does on GitHub. The addresses of pages that moved redirect to
where their content now is.
"""

import re
import tomllib
from pathlib import Path

from tests.test_docs import _anchors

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
    """The excluded paths relative to docs/ (a directory ends with /)."""
    patterns = _config().get("exclude_docs", "").split()
    assert all(pattern.startswith("/") for pattern in patterns), patterns
    return {pattern.removeprefix("/") for pattern in patterns}


def _is_excluded(page: str) -> bool:
    return any(
        page == pattern or (pattern.endswith("/") and page.startswith(pattern))
        for pattern in _excluded()
    )


def test_docs_dir_is_docs() -> None:
    assert _config()["docs_dir"] == "docs"


def test_every_document_is_in_the_navigation_once() -> None:
    pages = _pages(_config()["nav"])
    assert len(pages) == len(set(pages)), pages
    documents = {
        page
        for path in DOCS.rglob("*.md")
        if not _is_excluded(page := str(path.relative_to(DOCS)))
    }
    assert set(pages) == documents


def test_exclusion_patterns_match_files_and_directories() -> None:
    assert _is_excluded("README-ja.md")
    assert _is_excluded("releases/v0.1.0.md")
    assert not _is_excluded("releases.md")
    assert not _is_excluded("index.md")


def test_the_release_notes_are_not_on_the_site() -> None:
    # The notes are the bodies of the GitHub releases, which is where readers
    # find them; the site links there instead.
    assert "releases/" in _excluded()
    assert list((DOCS / "releases").glob("*.md"))
    assert not [p for p in _pages(_config()["nav"]) if p.startswith("releases/")]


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


def _redirects() -> dict[str, str]:
    return _config()["plugins"]["redirects"]["redirect_maps"]


def test_the_former_design_document_redirects() -> None:
    # The single design document was split into the concept and model pages;
    # its address and every anchor of its headings were mapped when it was
    # split (the document no longer changes, so the set of sources is fixed).
    redirects = _redirects()
    assert not (DOCS / "architecture.md").exists()
    assert redirects["architecture.md"] == "concepts/index.md"
    anchors = [s for s in redirects if s.startswith("architecture.md#")]
    assert len(anchors) == 79
    assert "architecture.md#5-ports-of-published-models" in anchors


def test_redirects_lead_to_existing_pages_and_anchors() -> None:
    pages = set(_pages(_config()["nav"]))
    broken = {}
    for source, target in _redirects().items():
        page, _, anchor = target.partition("#")
        old = source.partition("#")[0]
        if target.startswith("https://"):
            # A page that left the site for GitHub (the release notes): the
            # file stays in the repository, outside the site.
            if not _is_excluded(old):
                broken[source] = "an outside target for a page of the site"
        elif (DOCS / old).exists():
            broken[source] = "a document still exists at the old address"
        elif page not in pages:
            broken[source] = f"{page} is not a page of the site"
        elif anchor and anchor not in _anchors(DOCS / page):
            broken[source] = f"{page} has no heading with the anchor {anchor}"
    assert not broken, broken
