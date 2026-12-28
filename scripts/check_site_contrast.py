"""Check the contrast of the documentation site's colours.

Reads the colours of the two schemes from docs/stylesheets/extra.css (the
custom properties ``--dlm-...``) and computes the WCAG 2 contrast ratio of
each pair of a text or mark colour and a ground that the site uses. Body text,
links and code need 4.5:1, lines and icons that carry meaning 3:1.

The pairs are listed below, by hand: which colour lies on which is not read
from the rules of the stylesheet. So that a new colour is not forgotten, a
colour that a scheme declares and no pair names is an error. ``rule`` is only
checked as a ground: as a line it separates, and is below 3:1. What the
script does not see: text on an image (the site puts none on a pattern), a
colour with an opacity, and the colours that are the theme's own (the search
dialog).

Usage: python scripts/check_site_contrast.py [--css FILE]

  --css FILE  the stylesheet (default: docs/stylesheets/extra.css)

Prints a Markdown table of every pair in both schemes; the ratios are rounded
down. Needs only the standard library. Exits with 1 when a pair is below its
minimum or a colour is missing or not covered.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import NamedTuple

TEXT = 4.5
MARK = 3.0

SCHEMES = {"light": "default", "dark": "slate"}
GROUNDS = ("bg", "surface", "muted")
CODE_GROUNDS = ("muted", "code-line", "code-ins", "code-del")
CODE_INKS = (
    "code-keyword",
    "code-function",
    "code-string",
    "code-special",
    "code-number",
    "code-operator",
    "code-comment",
)

# (ink, ground, minimum), each by its name without --dlm-.
PAIRS: tuple[tuple[str, str, float], ...] = (
    # Text, secondary text and links on the page, on raised surfaces, and on
    # the ground of inline code and of the search button.
    *(
        (ink, ground, TEXT)
        for ink in ("fg", "muted-fg", "link", "link-hover", "accent")
        for ground in GROUNDS
    ),
    # An entry of the navigation, or the search button, under the pointer.
    ("fg", "rule", TEXT),
    # The current page in the navigation, and the first link of the home page.
    ("on-accent", "accent", TEXT),
    # Outlines of controls and icons at rest.
    *(("border", ground, MARK) for ground in GROUNDS),
    # Titles of admonitions.
    ("cream", "blue", TEXT),
    ("ink", "orange", TEXT),
    ("ink", "red", TEXT),
    ("bg", "fg", TEXT),
    # Code, on its own ground, a highlighted line and the lines of a diff.
    *(("fg", ground, TEXT) for ground in CODE_GROUNDS[1:]),
    *((ink, ground, TEXT) for ink in CODE_INKS for ground in CODE_GROUNDS),
)
COMMENT = re.compile(r"/\*.*?\*/", re.DOTALL)
PROPERTY = re.compile(r"--dlm-([\w-]+)\s*:\s*([^;]+);")
REFERENCE = re.compile(r"var\(--dlm-([\w-]+)\)")
HEX = re.compile(r"#[0-9a-fA-F]{6}")


class Result(NamedTuple):
    scheme: str
    ink: str
    ground: str
    ratio: float
    minimum: float


def _block(css: str, selector: str) -> dict[str, str]:
    """The ``--dlm-`` properties of the rule whose selector is exactly
    ``selector``."""
    match = re.search(rf"(?:^|[}};])\s*{re.escape(selector)}\s*\{{([^{{}}]*)\}}", css)
    if match is None:
        raise ValueError(f"no rule {selector!r} in the stylesheet")
    return {name: value.strip() for name, value in PROPERTY.findall(match.group(1))}


def scheme_colours(css: str, scheme: str) -> tuple[dict[str, str], set[str]]:
    """Every colour a scheme can use, as ``#rrggbb`` by name, and the names
    that the scheme itself declares."""
    css = COMMENT.sub("", css)
    shared = _block(css, ":root")
    own = _block(css, f'[data-md-color-scheme="{SCHEMES[scheme]}"]')
    values = shared | own

    def resolve(name: str, seen: tuple[str, ...] = ()) -> str | None:
        if name in seen:
            raise ValueError(f"--dlm-{name} refers to itself")
        if name not in values:
            raise ValueError(f"--dlm-{name} is not declared ({scheme} scheme)")
        value = values[name]
        if reference := REFERENCE.fullmatch(value):
            return resolve(reference.group(1), (*seen, name))
        if HEX.fullmatch(value):
            return value.lower()
        if name in own and not value.startswith("url("):
            raise ValueError(f"--dlm-{name}: {value} is not a #rrggbb colour")
        return None

    colours = {name: colour for name in values if (colour := resolve(name))}
    return colours, own.keys() & colours.keys()


def _luminance(colour: str) -> float:
    def linear(channel: int) -> float:
        value = channel / 255
        return value / 12.92 if value <= 0.04045 else ((value + 0.055) / 1.055) ** 2.4

    red, green, blue = (linear(int(colour[i : i + 2], 16)) for i in (1, 3, 5))
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def contrast(first: str, second: str) -> float:
    """The WCAG 2 contrast ratio of two ``#rrggbb`` colours."""
    low, high = sorted((_luminance(first), _luminance(second)))
    return (high + 0.05) / (low + 0.05)


def check(css: str) -> tuple[list[Result], list[str]]:
    """The ratio of every pair in both schemes, and every problem found."""
    results = []
    problems = []
    named = {name for ink, ground, _ in PAIRS for name in (ink, ground)}
    for scheme in SCHEMES:
        colours, own = scheme_colours(css, scheme)
        for name in sorted(own - named):
            problems.append(f"--dlm-{name} is in no pair ({scheme} scheme)")
        for ink, ground, minimum in PAIRS:
            if missing := {ink, ground} - colours.keys():
                names = ", ".join(sorted(missing))
                problems.append(f"no colour {names} ({scheme} scheme)")
                continue
            ratio = contrast(colours[ink], colours[ground])
            results.append(Result(scheme, ink, ground, ratio, minimum))
            if ratio < minimum:
                problems.append(
                    f"{ink} on {ground} is {_shown(ratio)}:1, below "
                    f"{minimum}:1 ({scheme} scheme)"
                )
    return results, problems


def _shown(ratio: float) -> str:
    """Two decimals, rounded down, so that no failing ratio looks passing."""
    return f"{int(ratio * 100) / 100:.2f}"


def table(results: list[Result]) -> str:
    """The ratios as a Markdown table, a column for each scheme."""
    ratios = {(r.scheme, r.ink, r.ground): r.ratio for r in results}
    lines = [
        "| Colour | On | Minimum | " + " | ".join(SCHEMES) + " |",
        "|---|---|---|" + "---|" * len(SCHEMES),
    ]
    for ink, ground, minimum in PAIRS:
        shown = " | ".join(
            _shown(ratios[scheme, ink, ground])
            if (scheme, ink, ground) in ratios
            else "missing"
            for scheme in SCHEMES
        )
        lines.append(f"| `{ink}` | `{ground}` | {minimum} | {shown} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument(
        "--css",
        type=Path,
        default=Path(__file__).parent.parent / "docs/stylesheets/extra.css",
    )
    args = parser.parse_args(argv)
    try:
        results, problems = check(args.css.read_text(encoding="utf-8"))
    except ValueError as error:
        print(error, file=sys.stderr)
        return 1
    print(table(results))
    for problem in problems:
        print(problem, file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
