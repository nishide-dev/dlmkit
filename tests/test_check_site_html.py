"""The check of the built documentation site (scripts/check_site_html.py),
on small HTML fixtures: it needs neither the site nor the docs dependencies."""

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "check_site_html.py"


def _load():
    spec = importlib.util.spec_from_file_location("check_site_html", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


check = _load()


def _page(content: str) -> str:
    """A page as the theme writes it: navigation and a table of contents
    around the content in ``<article>``."""
    return (
        "<html><body><nav><ul><li>- not content</li></ul>"
        '<h2 id="__nav">Navigation</h2></nav>'
        f'<main><article class="md-content__inner">{content}</article></main>'
        '<nav class="md-toc"><h2 id="__toc">Table of contents</h2></nav>'
        "</body></html>"
    )


def _findings(content: str) -> list[str]:
    return check.html_findings(_page(content))[0]


@pytest.mark.parametrize(
    "content",
    [
        # A list after a paragraph in a list item, without a blank line.
        "<ul><li><p>First.</p><p>More text.\n- Second item</p></li></ul>",
        # A nested list indented by four spaces where two are expected.
        "<ul><li>Item\n- nested</li></ul>",
        "<p>- starts with a marker</p>",
        "<p>* starts with a marker</p>",
        "<p>Text\n1. a numbered item</p>",
        "<p>Text\n2) a numbered item</p>",
        "<table><tr><td>- in a cell</td></tr></table>",
        "<p>- <code>code</code> after the marker</p>",
    ],
)
def test_a_list_marker_shown_as_text_is_found(content: str) -> None:
    findings = _findings(content)
    assert len(findings) == 1
    assert "list marker" in findings[0]


@pytest.mark.parametrize(
    "content",
    [
        "<ul><li>An item</li><li>Another</li></ul>",
        "<p>A sentence - with a dash in it.</p>",
        "<p><code>- x</code> is code.</p>",
        "<p>Text\n<code>- x</code> continues.</p>",
        "<p><strong>1. A heading in bold.</strong> Text.</p>",
        "<p><a href='#'>- a link</a></p>",
        "<pre><code>- a line of code\n1. another\n```\n</code></pre>",
        "<p>Version 1.2 and -1 are numbers.</p>",
    ],
)
def test_text_that_is_written_so_is_not_found(content: str) -> None:
    assert _findings(content) == []


def test_a_code_fence_shown_as_text_is_found() -> None:
    findings = _findings("<p>```python\nx = 1\n```</p>")
    assert len(findings) == 2
    assert all("code fence" in finding for finding in findings)


@pytest.mark.parametrize(
    "content",
    [
        "<p>Three backticks: <code>```</code>.</p>",
        "<div class='highlight'><pre><code>```python\n```</code></pre></div>",
    ],
)
def test_backticks_in_code_are_not_found(content: str) -> None:
    assert _findings(content) == []


def test_only_the_content_is_read() -> None:
    findings, code_blocks, headings = check.html_findings(_page("<p>Text.</p>"))
    assert findings == []
    assert code_blocks == 0
    assert headings == 0


def test_code_blocks_and_headings_are_counted() -> None:
    html = _page(
        '<h1 id="title">Title</h1><h2 id="a">A</h2><h3>no id</h3>'
        '<div class="highlight"><pre><span></span><code>x</code></pre></div>'
        "<pre><code>y</code></pre>"
    )
    assert check.html_findings(html)[1:] == (2, 2)


def test_source_counts_skip_fenced_content() -> None:
    markdown = (
        "# Title\n\nText.\n\n```python\n# a comment, not a heading\n```\n\n"
        "- item\n\n  ```text\n  ## not a heading\n  ```\n\n"
        "````markdown\n```\n# inside\n````\n\n~~~\n# tilde\n~~~\n\n## Section\n"
    )
    assert check.source_counts(markdown) == (4, 2)


def test_an_unclosed_fence_is_reported() -> None:
    assert check.page_findings("# T\n\n```\nx\n", _page('<h1 id="t">T</h1>')) == [
        "a code fence is not closed"
    ]


def test_counts_that_differ_are_reported() -> None:
    markdown = "# Title\n\n```python\n# comment\n```\n"
    # The fence was not recognised: no code block, its comment a heading.
    html = _page('<h1 id="title">Title</h1><p>```python</p><h1 id="comment">c</h1>')
    findings = check.page_findings(markdown, html)
    assert "0 code blocks in the HTML, 1 fenced blocks in the source" in findings
    assert "2 headings with an id in the HTML, 1 headings in the source" in findings


def test_counts_are_not_compared_on_api_reference_pages() -> None:
    markdown = "# Models\n\n::: dlmkit.models\n"
    html = _page('<h1 id="models">Models</h1><h2 id="x">X</h2><pre>x</pre>')
    assert check.page_findings(markdown, html) == []


def test_matching_counts_give_no_findings() -> None:
    markdown = "# Title\n\n```python\nx = 1\n```\n\n## Next\n"
    html = _page(
        '<h1 id="title">Title</h1><div class="highlight"><pre><code>x = 1'
        '</code></pre></div><h2 id="next">Next</h2>'
    )
    assert check.page_findings(markdown, html) == []


@pytest.mark.parametrize(
    ("page", "built"),
    [
        ("index.md", "index.html"),
        ("concepts/index.md", "concepts/index.html"),
        ("concepts/model.md", "concepts/model/index.html"),
        ("validation.md", "validation/index.html"),
    ],
)
def test_built_page(page: str, built: str) -> None:
    assert check.built_page(Path("site"), page) == Path("site") / built


def test_nav_pages() -> None:
    nav = [{"Home": "index.md"}, {"A": ["a/index.md", {"B": "a/b.md"}]}]
    assert check.nav_pages(nav) == ["index.md", "a/index.md", "a/b.md"]


def _site(root: Path, markdown: str, html: str) -> None:
    (root / "docs").mkdir()
    (root / "docs" / "index.md").write_text(markdown, encoding="utf-8")
    (root / "site").mkdir()
    (root / "site" / "index.html").write_text(html, encoding="utf-8")
    (root / "zensical.toml").write_text(
        '[project]\ndocs_dir = "docs"\nsite_dir = "site"\n'
        'nav = [{ "Home" = "index.md" }]\n',
        encoding="utf-8",
    )


def test_main_passes_a_clean_site(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _site(tmp_path, "# Home\n", _page('<h1 id="home">Home</h1>'))
    assert check.main(["--root", str(tmp_path)]) == 0
    assert "checked 1 pages" in capsys.readouterr().out


def test_main_fails_on_findings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _site(tmp_path, "# Home\n", _page('<h1 id="home">Home</h1><p>- x</p>'))
    assert check.main(["--root", str(tmp_path)]) == 1
    assert capsys.readouterr().out.startswith("index.md: a <p> shows a list marker")


def test_main_fails_on_a_missing_page(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _site(tmp_path, "# Home\n", "")
    (tmp_path / "site" / "index.html").unlink()
    assert check.main(["--root", str(tmp_path)]) == 1
    assert "not built" in capsys.readouterr().out
