"""Check the contrast of the documentation site's colours.

Reads the colours of the two schemes from docs/stylesheets/extra.css (the
custom properties ``--dlm-...``) and computes the WCAG 2 contrast ratio of
each pair of a text or mark colour and a ground that the site uses. Body text,
links and code need 4.5:1, lines and icons that carry meaning 3:1.

The pairs are listed below, by hand: which colour lies on which is not read
from the rules of the stylesheet, so a rule that puts a listed colour on a
new ground is not noticed. What is noticed is a new ``--dlm-`` colour: one that
``:root`` or a scheme declares and no pair names is an error, and so is one
written as a value in any other rule, which may only refer to another
property. ``rule`` is only checked as a ground: as a line it separates, and is
below 3:1.

The value of a ``--dlm-`` property is a six-digit ``#rrggbb`` colour (only in
``:root`` and the schemes), exactly ``var(--dlm-name)``, a ``url(...)``, or one
number or length. Anything else is an error, since its colour would not be
read: ``rgba()``, ``color-mix()``, a gradient, a named colour,
``transparent``, ``currentColor``, ``inherit`` or a three-digit ``#rgb``.

Not covered: a value written directly in a property such as ``color`` or in
a property without the ``--dlm-`` prefix, the colours that are the theme's own
(the search dialog), a colour with an opacity, and the colours of images (the
logo and the patterns).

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
    # The figures: noise on a token. Their other pairs are listed above; a
    # token's own square ("rule") is below 3:1 on the page and only holds its
    # letter.
    ("accent", "rule", MARK),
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
RULE = re.compile(r"([^{};]+)\{([^{}]*)\}")
PROPERTY = re.compile(r"--dlm-([\w-]+)\s*:\s*([^;]+)")
REFERENCE = re.compile(r"var\(--dlm-([\w-]+)\)")
HEX = re.compile(r"#[0-9a-fA-F]{6}")
# A value that is no colour: an image, a number or a length.
NO_COLOUR = re.compile(r"url\([^)]*\)|[\d.]+[a-z%]*")


class Result(NamedTuple):
    scheme: str
    ink: str
    ground: str
    ratio: float
    minimum: float


def _rules(css: str) -> list[tuple[str, dict[str, str]]]:
    """The selector and the ``--dlm-`` properties of each rule, rules inside
    ``@media`` included."""
    return [
        (selector.strip(), {n: v.strip() for n, v in PROPERTY.findall(body)})
        for selector, body in RULE.findall(COMMENT.sub("", css))
    ]


def _block(css: str, selector: str) -> dict[str, str]:
    """The ``--dlm-`` properties of the only rule with this selector."""
    found = [properties for name, properties in _rules(css) if name == selector]
    if len(found) != 1:
        raise ValueError(f"{len(found)} rules {selector!r}, expected one")
    return found[0]


def _scheme_selector(scheme: str) -> str:
    return f'[data-md-color-scheme="{SCHEMES[scheme]}"]'


def _colours(values: dict[str, str], scheme: str) -> dict[str, str]:
    """The properties that are colours, as ``#rrggbb`` by name, with the
    references resolved."""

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
        if NO_COLOUR.fullmatch(value):
            return None
        raise ValueError(f"--dlm-{name}: {value} is not a #rrggbb colour")

    return {name: colour for name in values if (colour := resolve(name))}


def scheme_colours(css: str, scheme: str) -> dict[str, str]:
    """Every colour that ``:root`` and a scheme declare, as ``#rrggbb`` by
    name. The scheme's declarations replace those of ``:root``."""
    shared = _block(css, ":root")
    return _colours(shared | _block(css, _scheme_selector(scheme)), scheme)


def _shared_colours(css: str) -> set[str]:
    """The names of the colours that ``:root`` declares, also where a scheme
    replaces them."""
    shared = _block(css, ":root")
    return {
        name
        for scheme in SCHEMES
        for name in _colours(_block(css, _scheme_selector(scheme)) | shared, scheme)
        if name in shared
    }


def _misplaced(css: str) -> list[str]:
    """The ``--dlm-`` properties outside ``:root`` and the schemes that are
    neither a reference nor an image, number or length."""
    declaring = {":root", *map(_scheme_selector, SCHEMES)}
    return [
        f"--dlm-{name}: {value} in the rule {selector!r}; declare the colour in "
        ":root or in the schemes and refer to it"
        for selector, properties in _rules(css)
        if selector not in declaring
        for name, value in properties.items()
        if not REFERENCE.fullmatch(value) and not NO_COLOUR.fullmatch(value)
    ]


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
    problems = _misplaced(css)
    named = {name for ink, ground, _ in PAIRS for name in (ink, ground)}
    shared = _shared_colours(css)
    for name in sorted(shared - named):
        problems.append(f"--dlm-{name} is in no pair (:root)")
    for scheme in SCHEMES:
        colours = scheme_colours(css, scheme)
        for name in sorted(colours.keys() - named - shared):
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
