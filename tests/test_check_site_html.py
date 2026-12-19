"""The check of the built documentation site (scripts/check_site_html.py),
on small HTML fixtures: it needs neither the site nor the docs dependencies."""

import importlib.util
import sys
import tomllib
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
        "<p>Text<br>- item</p>",
        # Meant literally (an escaped marker): reported, with the remedy.
        "<p>- 1 is negative</p>",
    ],
)
def test_a_list_marker_shown_as_text_is_found(content: str) -> None:
    findings = _findings(content)
    assert len(findings) == 1
    assert "list marker" in findings[0]
    assert findings[0].endswith(check.MARKER_REMEDY)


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
        '<h2 id="one">1. A numbered heading</h2>',
    ],
)
def test_text_that_is_written_so_is_not_found(content: str) -> None:
    assert _findings(content) == []


def test_a_code_fence_shown_as_text_is_found() -> None:
    findings = _findings("<p>```python\nx = 1\n```</p>")
    assert len(findings) == 2
    assert all("code fence" in finding for finding in findings)
    assert all(finding.endswith(check.FENCE_REMEDY) for finding in findings)


@pytest.mark.parametrize(
    "content",
    [
        "<p>Text<br>~~~</p>",
        "<h2 id='x'>Title</h2>\n```python",
        "<li>  ````text</li>",
    ],
)
def test_fence_like_lines_are_found(content: str) -> None:
    findings = _findings(content)
    assert len(findings) == 1
    assert "code fence" in findings[0]


@pytest.mark.parametrize(
    "content",
    [
        "<p>Three backticks: <code>```</code>.</p>",
        "<div class='highlight'><pre><code>```python\n```</code></pre></div>",
        # Backticks or tildes that do not start a line are prose.
        "<p>Approximately ~~~ or ``` in the middle of a sentence.</p>",
        "<p>Text <em>```</em> in emphasis.</p>",
    ],
)
def test_text_that_is_not_a_fence_line_is_not_found(content: str) -> None:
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


def test_a_page_without_an_article_is_reported() -> None:
    findings = check.html_findings("<html><body><p>- x</p></body></html>")[0]
    assert len(findings) == 1
    assert "no <article>" in findings[0]
    assert findings[0].endswith("with the site's theme")


def test_source_counts_skip_fenced_content() -> None:
    markdown = (
        "# Title\n\nText.\n\n```python\n# a comment, not a heading\n```\n\n"
        "- item\n\n  ```text\n  ## not a heading\n  ```\n\n"
        "````markdown\n```\n# inside\n````\n\n~~~\n# tilde\n~~~\n\n## Section\n"
    )
    assert check.source_counts(markdown) == (4, 2, False)


def test_directives_count_only_outside_fences() -> None:
    assert check.source_counts("# A\n\n::: dlmkit.models\n")[2]
    assert not check.source_counts("# A\n\n```text\n::: dlmkit.models\n```\n")[2]


def test_an_unclosed_fence_is_reported() -> None:
    findings = check.page_findings("# T\n\n```\nx\n", _page('<h1 id="t">T</h1>'))
    assert len(findings) == 1
    assert findings[0].startswith("a code fence is not closed; close it")


def test_counts_that_differ_are_reported() -> None:
    markdown = "# Title\n\n```python\n# comment\n```\n"
    # The fence was not recognised: no code block, its comment a heading.
    html = _page('<h1 id="title">Title</h1><p>```python</p><h1 id="comment">c</h1>')
    findings = check.page_findings(markdown, html)
    assert findings[1:] == [
        "0 code blocks in the HTML, 1 fenced blocks in the source; "
        + check.COUNT_REMEDY,
        "2 headings with an id in the HTML, 1 headings in the source; "
        + check.COUNT_REMEDY,
    ]


def test_counts_are_not_compared_on_api_reference_pages() -> None:
    markdown = "# Models\n\n::: dlmkit.models\n"
    html = _page('<h1 id="models">Models</h1><h2 id="x">X</h2><pre>x</pre>')
    assert check.page_findings(markdown, html) == []


def test_counts_are_compared_when_a_directive_is_only_in_a_fence() -> None:
    markdown = "# Models\n\n```text\n::: dlmkit.models\n```\n"
    html = _page('<h1 id="models">Models</h1><h2 id="x">X</h2><pre>x</pre>')
    assert check.page_findings(markdown, html) == [
        "2 headings with an id in the HTML, 1 headings in the source; "
        + check.COUNT_REMEDY
    ]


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
        ("validation/overview.md", "validation/overview/index.html"),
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
    assert capsys.readouterr().out.startswith("index.md: a list marker shown as text")


def test_main_fails_on_a_missing_page(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _site(tmp_path, "# Home\n", "")
    (tmp_path / "site" / "index.html").unlink()
    assert check.main(["--root", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "not built" in out
    assert "run `zensical build --clean` first" in out


@pytest.mark.parametrize(
    ("markdown", "found"),
    [
        ("Title\n=====\n", ["line 2: a setext heading (underlined title)"]),
        ("Title\n---\n", ["line 2: a setext heading (underlined title)"]),
        (
            "> ```python\n> x\n> ```\n",
            ["line 1: a fence in a blockquote", "line 3: a fence in a blockquote"],
        ),
        ("<h2>Title</h2>\n", ["line 1: a heading written as raw HTML"]),
        # Not those constructs: a rule after a blank line, a table, a list
        # item before a rule, an HTML heading in code, fenced content.
        ("Text\n\n---\n", []),
        ("| a |\n|---|\n| 1 |\n", []),
        ("- item\n---\n", []),
        ("Write `<h2>` in code.\n", []),
        ("```markdown\nTitle\n=====\n<h1>x</h1>\n> ```\n```\n", []),
    ],
)
def test_unsupported_constructs(markdown: str, found: list[str]) -> None:
    assert check.unsupported_constructs(markdown) == found


def test_site_documents_avoid_what_the_counter_does_not_understand() -> None:
    # The check of the built site compares counts from a small source
    # scanner; a construct it does not understand would show there as a
    # confusing count mismatch, so it is refused here instead.
    with (ROOT / "zensical.toml").open("rb") as file:
        project = tomllib.load(file)["project"]
    docs = ROOT / project["docs_dir"]
    found = {
        page: lines
        for page in check.nav_pages(project["nav"])
        if (
            lines := check.unsupported_constructs(
                (docs / page).read_text(encoding="utf-8")
            )
        )
    }
    assert not found, (
        "constructs that scripts/check_site_html.py does not count (use an "
        f"ATX heading, '# Title', and fences outside blockquotes): {found}"
    )


def test_front_matter_is_skipped() -> None:
    markdown = "---\ntitle: Home\nhide:\n  - toc\n---\n\n# Home\n\nText\n---\n"
    assert check.unsupported_constructs(markdown) == [
        "line 10: a setext heading (underlined title)"
    ]
    assert check.source_counts(markdown) == (0, 1, False)
    assert check.source_counts("---\n# not front matter\n") == (0, 1, False)


def test_a_setext_heading_in_a_blockquote_is_not_detected() -> None:
    # Outside the defects the check is for; documented as not detected.
    assert check.unsupported_constructs("> Title\n> ---\n") == []
