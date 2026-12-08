"""Check the built documentation site for Markdown that rendered wrongly.

The strict build passes when a document's Markdown is read differently from
how GitHub reads it, as long as no link breaks: a code fence that is not
recognised becomes prose (its comments headings), and a nested list that is
indented differently, or a list that follows a paragraph inside a list item,
becomes a paragraph that shows its markers as text. This script reads the
HTML the build wrote and fails on such output:

- a paragraph, list item, table cell or definition whose text has a line
  starting with a list marker (``- ``, ``* ``, ``+ ``, ``1. ``, ``1) ``)
  as plain text (not inside a code span, a link or emphasis);
- three backticks or tildes in text outside ``<code>`` and ``<pre>``;
- a page with fewer or more code blocks than its source has fenced blocks;
- a page with fewer or more headings with an id than its source has
  headings outside fenced blocks.

Only the pages of the navigation in ``zensical.toml`` are read, and only
their content (the theme's navigation, header and table of contents are not).
The counts are not compared on pages whose source has an API reference
directive (``::: module``), whose headings and code blocks come from the
docstrings; the other checks apply to them.

Usage: python scripts/check_site_html.py [--root DIR] [--site DIR]

  --root DIR  the repository, with zensical.toml and the documents
              (default: the parent of this script's directory)
  --site DIR  the built site (default: the site_dir of zensical.toml under
              the repository)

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
CODE_FENCE = re.compile(r"```|~~~")
# An opening or closing fence, indented ones (in lists) included; a closing
# fence has no info string.
FENCE = re.compile(r"^[ \t]*(`{3,}|~{3,})(.*)$")
HEADING = re.compile(r"^#{1,6}[ \t]+\S")
DIRECTIVE = re.compile(r"^::: ", re.MULTILINE)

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
    the text of each prose block, the text outside literal elements, the
    number of code blocks (``<pre>``) and the ids of the headings."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[tuple[str, str]] = []
        self.loose_text: list[str] = []
        self.code_blocks = 0
        self.heading_ids: list[str] = []
        self._article_depth = 0
        self._stack: list[str] = []
        self._open: list[_Block] = []
        self._literal_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in VOID:
            return
        if tag == "article":
            self._article_depth += 1
        if not self._article_depth:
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
        if not self._article_depth or self._literal_depth:
            return
        self.loose_text.append(data)
        if self._open:
            self._open[-1].text.append(data)


def html_findings(html: str) -> tuple[list[str], int, int]:
    """The findings of the content of one page that need no source, the
    number of its code blocks and the number of its headings with an id."""
    parser = PageParser()
    parser.feed(html)
    parser.close()
    findings = []
    for tag, text in parser.blocks:
        for match in LIST_MARKER.finditer(text):
            line = text[match.start() :].split("\n", 1)[0].strip()
            findings.append(f"a <{tag}> shows a list marker as text: {line[:60]!r}")
    for text in parser.loose_text:
        for match in CODE_FENCE.finditer(text):
            line = text[max(0, match.start() - 20) : match.end() + 40].strip()
            findings.append(f"a code fence is shown as text: {line!r}")
    return findings, parser.code_blocks, len(parser.heading_ids)


def source_counts(markdown: str) -> tuple[int, int]:
    """The number of fenced blocks of a document and of its headings outside
    them."""
    fences = 0
    headings = 0
    inside: str | None = None
    for line in markdown.splitlines():
        match = FENCE.match(line)
        if inside is None and match:
            inside = match.group(1)
            fences += 1
        elif inside is not None:
            # Closed by a fence of the same character, at least as long.
            if (
                match
                and match.group(1)[0] == inside[0]
                and len(match.group(1)) >= len(inside)
                and not match.group(2).strip()
            ):
                inside = None
        elif HEADING.match(line):
            headings += 1
    if inside is not None:
        raise ValueError("a code fence is not closed")
    return fences, headings


def page_findings(markdown: str, html: str) -> list[str]:
    """Every finding of one page, from its source and its built HTML."""
    findings, code_blocks, headings = html_findings(html)
    if DIRECTIVE.search(markdown):
        return findings
    try:
        fenced, source_headings = source_counts(markdown)
    except ValueError as error:
        return [*findings, str(error)]
    if code_blocks != fenced:
        findings.append(
            f"{code_blocks} code blocks in the HTML, {fenced} fenced blocks "
            "in the source"
        )
    if headings != source_headings:
        findings.append(
            f"{headings} headings with an id in the HTML, {source_headings} "
            "headings in the source"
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
    parser.add_argument("--site", type=Path)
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
            print(f"{page}: not built (no {html})")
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
