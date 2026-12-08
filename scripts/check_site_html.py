"""Check the built documentation site for Markdown that rendered wrongly.

The strict build passes when a document's Markdown is read differently from
how GitHub reads it, as long as no link breaks: a code fence that is not
recognised becomes prose (its comments headings), and a nested list that is
indented differently, or a list that follows a paragraph inside a list item,
becomes a paragraph that shows its markers as text. This script is a
tripwire for these two defects, not a Markdown parser. It reads the HTML the
build wrote and fails on:

- a line of a paragraph, list item, table cell or definition that starts
  with a list marker (``- ``, ``* ``, ``+ ``, ``1. ``, ``1) ``) as plain
  text (not inside a code span, a link or emphasis; ``<br>`` starts a line);
- a line of text outside ``<code>`` and ``<pre>`` that starts with three or
  more backticks or tildes (a fence shown as text);
- a page with fewer or more code blocks (``<pre>``) than its source has
  fenced blocks;
- a page with fewer or more headings with an id than its source has
  headings;
- a page without the ``<article>`` element that holds the content.

Known false positive: prose that is meant to start a line with a marker (an
escaped ``\\- 1 is negative``) is reported too. Each finding says what to do:
put such text in a code span or rephrase it.

The source counter understands ATX headings (``# Title``) outside fences,
and fences of backticks or tildes, indented ones in list items included,
and skips a front-matter block (between ``---`` lines at the top of the
file). It does not understand fences inside blockquotes, setext headings (a
line underlined with ``===`` or ``---``), headings written as raw HTML
(``<h2>``) or indented code blocks: they make the counts differ. The
documents avoid them, and :func:`unsupported_constructs` finds the first
three (the repository's tests run it on every page of the site), except a
setext heading inside a blockquote, which neither it nor the counter
detects.

Only the pages of the navigation in ``zensical.toml`` are read, and only
their content (the theme's navigation, header and table of contents are not).
The counts are not compared on pages whose source has an API reference
directive (a line ``::: module`` outside fences), whose headings and code
blocks come from the docstrings: on those pages only the text is checked.

The check reads whatever is in the site directory, so run it right after a
fresh ``zensical build --clean``; it does not detect a stale site.

Usage: python scripts/check_site_html.py [--root DIR] [--site DIR]

  --root DIR  the repository, with zensical.toml and the documents
              (default: the parent of this script's directory)
  --site DIR  the site, freshly built with ``zensical build --clean``
              (default: the site_dir of zensical.toml under the repository)

Needs only the standard library. Exits with 1 and prints one line per
finding (``<page>: <finding>``) when anything is found.
"""

from __future__ import annotations

import argparse
import re
import sys
import tomllib
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path

# A line of prose that begins as a list item would in Markdown.
LIST_MARKER = re.compile(r"^[ \t]*(?:[-*+]|\d{1,9}[.)])[ \t]+\S", re.MULTILINE)
# A line of prose that begins as a code fence would in Markdown.
FENCE_LINE = re.compile(r"^[ \t]*(?:`{3,}|~{3,})", re.MULTILINE)
# An opening or closing fence of the source, indented ones (in lists)
# included; a closing fence has no info string.
FENCE = re.compile(r"^[ \t]*(`{3,}|~{3,})(.*)$")
HEADING = re.compile(r"^#{1,6}[ \t]+\S")
DIRECTIVE = re.compile(r"^::: ")
# Constructs the source counter does not understand.
SETEXT_UNDERLINE = re.compile(r"^ {0,3}(?:=+|-+)[ \t]*$")
QUOTED_FENCE = re.compile(r"^[ \t]*>[ \t>]*(?:`{3,}|~{3,})")
RAW_HEADING = re.compile(r"<h[1-6][\s>]", re.IGNORECASE)
CODE_SPAN = re.compile(r"(`+).*?\1")
LIST_ITEM = re.compile(r"^[ \t]*(?:[-*+]|\d{1,9}[.)])[ \t]")

MARKER_REMEDY = (
    "if the text is meant literally, put it in a code span or rephrase it; "
    "if it is a list, add a blank line before it and indent nested items by "
    "two spaces"
)
FENCE_REMEDY = (
    "if the text is meant literally, put it in a code span; if it is a code "
    "block, check its info string and its indentation"
)
COUNT_REMEDY = (
    "a fence or heading rendered wrongly, or the source uses a construct the "
    "counter does not understand (a fence in a blockquote, a setext or raw "
    "HTML heading, an indented code block), which the documents avoid"
)

# Elements whose text is the document's prose.
BLOCKS = {"p", "li", "td", "th", "dd", "dt"}
# Elements whose text is shown as written.
LITERAL = {"code", "pre", "kbd", "samp", "script", "style"}
VOID = {
    "area",
    "base",
    "br",
    "col",
    "embed",
    "hr",
    "img",
    "input",
    "link",
    "meta",
    "source",
    "track",
    "wbr",
}
HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
# Stands in for the start of an element in a block's text (a code span, a
# link, emphasis), so that a line which starts with markup does not start
# with the markup's text: a paragraph opening with a bold "1. " is written
# as such, while a marker that Markdown did not read is plain text.
MARKUP = "\N{OBJECT REPLACEMENT CHARACTER}"


@dataclass
class _Block:
    tag: str
    text: list[str] = field(default_factory=list)


class PageParser(HTMLParser):
    """Collects, from the content of one page (the ``<article>`` element),
    the text of each prose block, the text outside blocks and literal
    elements, the number of code blocks (``<pre>``) and the ids of the
    headings."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.articles = 0
        self.blocks: list[tuple[str, str]] = []
        self.loose: list[str] = []
        self.code_blocks = 0
        self.heading_ids: list[str] = []
        self._article_depth = 0
        self._stack: list[str] = []
        self._open: list[_Block] = []
        self._literal_depth = 0

    def _text(self, text: str) -> None:
        if self._open:
            self._open[-1].text.append(text)
        else:
            self.loose.append(text)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "article":
            self._article_depth += 1
            self.articles += 1
        if not self._article_depth:
            return
        if tag in VOID:
            if tag == "br" and not self._literal_depth:
                self._text("\n")
            return
        self._stack.append(tag)
        if self._literal_depth:
            if tag in LITERAL:
                self._literal_depth += 1
            return
        if tag not in BLOCKS and self._open:
            self._open[-1].text.append(MARKUP)
        if tag in LITERAL:
            self._literal_depth = 1
            if tag == "pre":
                self.code_blocks += 1
            return
        if tag in BLOCKS:
            self._open.append(_Block(tag))
        else:
            # Text of different elements outside blocks is not one line.
            self.loose.append("\n")
        if tag in HEADINGS:
            heading_id = dict(attrs).get("id")
            if heading_id:
                self.heading_ids.append(heading_id)

    def handle_endtag(self, tag: str) -> None:
        if tag in VOID or not self._article_depth:
            return
        if tag not in self._stack:  # A stray end tag: ignored, as browsers do.
            return
        while self._stack:
            open_tag = self._stack.pop()
            self._close(open_tag)
            if open_tag == tag:
                break

    def _close(self, tag: str) -> None:
        if self._literal_depth:
            if tag in LITERAL:
                self._literal_depth -= 1
            return
        if tag in BLOCKS and self._open and self._open[-1].tag == tag:
            block = self._open.pop()
            self.blocks.append((tag, "".join(block.text)))
        if tag == "article":
            self._article_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._article_depth and not self._literal_depth:
            self._text(data)


def _line_at(text: str, start: int) -> str:
    return text[start:].split("\n", 1)[0].strip()[:60]


def html_findings(html: str) -> tuple[list[str], int, int]:
    """The findings of one page that need no source, the number of its code
    blocks and the number of its headings with an id."""
    parser = PageParser()
    parser.feed(html)
    parser.close()
    if not parser.articles:
        return (
            [
                "no <article> element with the content; run the check on the "
                "pages of a fresh `zensical build --clean` with the site's theme"
            ],
            0,
            0,
        )
    findings = []
    for tag, text in parser.blocks:
        for match in LIST_MARKER.finditer(text):
            line = _line_at(text, match.start())
            findings.append(
                f"a list marker shown as text in <{tag}>: {line!r}; {MARKER_REMEDY}"
            )
    # Fences are looked for outside blocks too (a heading made of a fence's
    # line), list markers are not (a numbered heading is written so).
    for tag, text in [*parser.blocks, ("text", "".join(parser.loose))]:
        for match in FENCE_LINE.finditer(text):
            line = _line_at(text, match.start())
            findings.append(
                f"a code fence shown as text in <{tag}>: {line!r}; {FENCE_REMEDY}"
            )
    return findings, parser.code_blocks, len(parser.heading_ids)


def _scan(markdown: str) -> tuple[list[tuple[str, bool]], int]:
    """Each line of a document with whether it is left out of the prose (a
    fenced block, fence lines included, or a leading front-matter block), and
    the number of fenced blocks.

    Raises:
        ValueError: If a fence is not closed.
    """
    lines: list[tuple[str, bool]] = []
    fences = 0
    inside: str | None = None
    source = markdown.splitlines()
    front_matter = _front_matter_length(source)
    lines += [(line, True) for line in source[:front_matter]]
    for line in source[front_matter:]:
        match = FENCE.match(line)
        if inside is None and match:
            inside = match.group(1)
            fences += 1
            lines.append((line, True))
            continue
        lines.append((line, inside is not None))
        # Closed by a fence of the same character, at least as long.
        if (
            inside is not None
            and match
            and match.group(1)[0] == inside[0]
            and len(match.group(1)) >= len(inside)
            and not match.group(2).strip()
        ):
            inside = None
    if inside is not None:
        raise ValueError(
            "a code fence is not closed; close it with a line of the same "
            "character, at least as long, and nothing after it"
        )
    return lines, fences


def _front_matter_length(lines: list[str]) -> int:
    """The number of lines of a front-matter block at the top of a document
    (from a ``---`` line to the next ``---`` or ``...`` line), or 0."""
    if not lines or lines[0].rstrip() != "---":
        return 0
    for number, line in enumerate(lines[1:], start=1):
        if line.rstrip() in ("---", "..."):
            return number + 1
    return 0


def source_counts(markdown: str) -> tuple[int, int, bool]:
    """The number of fenced blocks of a document, of its headings outside
    them, and whether it has an API reference directive outside them."""
    lines, fences = _scan(markdown)
    prose = [line for line, fenced in lines if not fenced]
    headings = sum(1 for line in prose if HEADING.match(line))
    directive = any(DIRECTIVE.match(line) for line in prose)
    return fences, headings, directive


def unsupported_constructs(markdown: str) -> list[str]:
    """The lines of a document that use a construct the source counter does
    not understand: a fence in a blockquote, a setext heading, a heading
    written as raw HTML (outside fences and code spans)."""
    found = []
    previous = ""
    for number, (line, fenced) in enumerate(_scan(markdown)[0], start=1):
        if fenced:
            previous = ""
            continue
        if QUOTED_FENCE.match(line):
            found.append(f"line {number}: a fence in a blockquote")
        if (
            SETEXT_UNDERLINE.match(line)
            and previous.strip()
            and not LIST_ITEM.match(previous)
            and not previous.lstrip().startswith(("|", "#", ">"))
        ):
            found.append(f"line {number}: a setext heading (underlined title)")
        if RAW_HEADING.search(CODE_SPAN.sub("", line)):
            found.append(f"line {number}: a heading written as raw HTML")
        previous = line
    return found


def page_findings(markdown: str, html: str) -> list[str]:
    """Every finding of one page, from its source and its built HTML."""
    findings, code_blocks, headings = html_findings(html)
    try:
        fenced, source_headings, directive = source_counts(markdown)
    except ValueError as error:
        return [*findings, str(error)]
    if directive:
        return findings
    if code_blocks != fenced:
        findings.append(
            f"{code_blocks} code blocks in the HTML, {fenced} fenced blocks "
            f"in the source; {COUNT_REMEDY}"
        )
    if headings != source_headings:
        findings.append(
            f"{headings} headings with an id in the HTML, {source_headings} "
            f"headings in the source; {COUNT_REMEDY}"
        )
    return findings


def nav_pages(entries: list) -> list[str]:
    """The documents of a navigation, in order."""
    pages = []
    for entry in entries:
        values = entry.values() if isinstance(entry, dict) else [entry]
        for value in values:
            pages += nav_pages(value) if isinstance(value, list) else [value]
    return pages


def built_page(site: Path, page: str) -> Path:
    """The HTML file a document is built to, with directory URLs."""
    stem = page.removesuffix(".md")
    if stem == "index" or stem.endswith("/index"):
        return site / stem.removesuffix("index") / "index.html"
    return site / stem / "index.html"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).parent.parent)
    parser.add_argument(
        "--site", type=Path, help="freshly built with zensical build --clean"
    )
    args = parser.parse_args(argv)
    with (args.root / "zensical.toml").open("rb") as file:
        project = tomllib.load(file)["project"]
    docs = args.root / project.get("docs_dir", "docs")
    site = args.site or args.root / project.get("site_dir", "site")
    found = 0
    pages = nav_pages(project["nav"])
    for page in pages:
        html = built_page(site, page)
        if not html.is_file():
            print(
                f"{page}: not built (no {html}); run `zensical build --clean` "
                "first, or pass the site with --site"
            )
            found += 1
            continue
        for finding in page_findings(
            (docs / page).read_text(encoding="utf-8"),
            html.read_text(encoding="utf-8"),
        ):
            print(f"{page}: {finding}")
            found += 1
    if found:
        print(f"{found} findings in the built site", file=sys.stderr)
        return 1
    print(f"checked {len(pages)} pages of the built site")
    return 0


if __name__ == "__main__":
    sys.exit(main())
