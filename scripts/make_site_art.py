"""Draw the logo and the dithered patterns of the documentation site.

Every picture is a set of unit squares at integer coordinates, coloured with
the five colours of the palette; where two colours meet, an ordered dither
(a 4x4 Bayer matrix) decides which square takes which. A run of equal squares
in a row is one rectangle of a path, one path per colour. There are no random
numbers, no fonts and no raster sources, so the same script writes the same
bytes every time.

Written under docs/assets/:

- ``logo/wordmark-<ground>.svg``: the word, 99x20 squares. For large sizes,
  from about three pixels a square.
- ``logo/wordmark.svg``: the same word for both grounds in one file, for the
  READMEs. It has the colours for a light ground, and a style that changes
  them where the viewer's system asks for a dark scheme.
- ``logo/header-<ground>.svg``: the small cut, 49x12 squares, for the header.
  At one or two pixels a square a dither blurs into a mixed colour, so each
  letter has one flat colour, in the order of the large word's gradient. Use
  it at a whole multiple of 12 pixels high.
- ``logo/mark-<ground>.svg``: the letter D in a square of 24x24 squares.
- ``logo/favicon.svg`` and ``favicon.png``: a D drawn for 16x16 pixels, on a
  tile of its own, since a browser's tab bar may be light or dark.
- ``readme/``: the badges and the band of the READMEs' header, each one file for
  both grounds like ``logo/wordmark.svg``. A badge is for two pixels a square.
- ``patterns/``: the wave of the home page, the bands under the header and
  above the footer, the strip above a section heading and the lower edge of an
  admonition's title. Each repeats without a seam: its width is a multiple of
  the matrix's.

``<ground>`` is ``dark`` or ``light``: what the picture is put on. A gradient
leaves out the colour of its ground, which would not be seen there.

Usage: python scripts/make_site_art.py [--root DIR]

  --root DIR  the repository (default: the parent of this script's directory)

Needs only the standard library.
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
import zlib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

CREAM = "#FFF0DC"
ORANGE = "#FF8F2B"
RED = "#E8382C"
BLUE = "#1F4BFF"
INK = "#07080F"

# The colour of each square; an absent square is transparent.
Cells = dict[tuple[int, int], str]
# The colours of a gradient, in order; None is transparent.
Stops = Sequence[str | None]

# --- Dither ----------------------------------------------------------------

BAYER = ((0, 8, 2, 10), (12, 4, 14, 6), (3, 11, 1, 9), (15, 7, 13, 5))
PERIOD = len(BAYER)


def threshold(x: int, y: int) -> float:
    """The threshold of a square, in (0, 1)."""
    return (BAYER[y % PERIOD][x % PERIOD] + 0.5) / PERIOD**2


def ramp(value: float, stops: Stops, x: int, y: int, width: float) -> str | None:
    """The colour of the square ``(x, y)`` at ``value`` in [0, 1] of a gradient.

    ``width`` is the share of each step between two colours that is dithered;
    the rest of the step is flat.
    """
    position = min(max(value, 0.0), 1.0) * (len(stops) - 1)
    index = min(int(position), len(stops) - 2)
    share = (position - index - 0.5) / width + 0.5
    return stops[index + (share > threshold(x, y))]


# --- Letterforms -----------------------------------------------------------

# The large cut: capitals 20 squares high, stems 5 wide, drawn by rules. Each
# function says whether a square of the letter's box is filled.
CAP = 20
STEM = 5


def _d(x: int, y: int) -> bool:
    edge = min(y, CAP - 1 - y)
    if x >= 16 - ((5, 3, 2, 1, 1)[edge] if edge < 5 else 0):
        return False
    return x < STEM or edge < STEM or x >= 16 - STEM - (edge == STEM)


def _l(x: int, y: int) -> bool:
    return x < STEM or y >= CAP - STEM


def _m(x: int, y: int) -> bool:
    distance = min(x, 20 - x)
    top = distance - STEM + 1
    return distance < STEM or top <= y < top + 7


def _k(x: int, y: int) -> bool:
    # Two arms that meet at the stem, one square across per square down.
    left = 12 - y if y < CAP // 2 else y - 7
    return x < STEM or left <= x < left + 7


def _i(x: int, y: int) -> bool:
    return y < 4 or y >= 6


def _t(x: int, y: int) -> bool:
    bar = 6 <= y < 10
    stem = 3 <= x < 3 + STEM and y >= 1 and (x, y) != (3, CAP - 1)
    foot = x >= 8 and y >= CAP - 4
    return bar or stem or foot


# Each letter of the word with its width, in order.
LARGE: tuple[tuple[Callable[[int, int], bool], int], ...] = (
    (_d, 16),
    (_l, 13),
    (_m, 21),
    (_k, 17),
    (_i, 5),
    (_t, 12),
)
LARGE_GAP = 3

# The small cut: capitals 10 squares high, stems 2 wide.
SMALL = (
    "######..  ##.....  ##.....##  ##...###  ##  .##..",
    "#######.  ##.....  ###...###  ##..###.  ##  .##..",
    "##...###  ##.....  ####.####  ##.###..  ..  .##..",
    "##....##  ##.....  #########  #####...  ##  #####",
    "##....##  ##.....  ##.###.##  ####....  ##  #####",
    "##....##  ##.....  ##..#..##  ####....  ##  .##..",
    "##....##  ##.....  ##.....##  #####...  ##  .##..",
    "##...###  ##.....  ##.....##  ##.###..  ##  .##..",
    "#######.  #######  ##.....##  ##..###.  ##  .####",
    "######..  #######  ##.....##  ##...###  ##  ..###",
)

# The favicon's letter: one square is one pixel at 16 pixels.
FAVICON_D = (
    "##########....",
    "############..",
    "#############.",
    "#############.",
    "####.....#####",
    "####......####",
    "####......####",
    "####......####",
    "####......####",
    "####.....#####",
    "#############.",
    "#############.",
    "############..",
    "##########....",
)

# --- Logo ------------------------------------------------------------------

LOGO_STOPS = {
    "dark": (BLUE, CREAM, ORANGE, RED),
    "light": (BLUE, INK, RED, ORANGE),
}


def _coloured(cells: Mapping[tuple[int, int], str | None]) -> Cells:
    return {point: colour for point, colour in cells.items() if colour}


def wordmark(ground: str) -> tuple[Cells, int, int]:
    """The word, with the gradient running from its lower left to its upper
    right."""
    word = []
    left = 0
    for inside, width in LARGE:
        word += [
            (left + x, y) for y in range(CAP) for x in range(width) if inside(x, y)
        ]
        left += width + LARGE_GAP
    width = left - LARGE_GAP
    stops = LOGO_STOPS[ground]
    return (
        _coloured(
            {
                (x, y): ramp((x + CAP - y) / (width + CAP), stops, x, y, 0.7)
                for x, y in word
            }
        ),
        width,
        CAP,
    )


def header(ground: str) -> tuple[Cells, int, int]:
    """The small cut: a flat colour for each letter, in the gradient's order."""
    first, second, third, last = LOGO_STOPS[ground]
    colours = (first, second, second, third, third, last)
    cells: Cells = {}
    for y, row in enumerate(SMALL, start=1):
        left = 0
        for letter, colour in zip(row.split("  "), colours, strict=True):
            cells |= {(left + x, y): colour for x, c in enumerate(letter) if c == "#"}
            left += len(letter) + 2
    return cells, len(SMALL[0]), len(SMALL) + 2


def mark(ground: str) -> tuple[Cells, int, int]:
    """The D of the word, in a square, with the whole gradient."""
    stops = LOGO_STOPS[ground]
    cells = {
        (x + 4, y + 2): ramp((x + CAP - 1 - y) / 34, stops, x, y, 0.8)
        for y in range(CAP)
        for x in range(16)
        if _d(x, y)
    }
    return _coloured(cells), 24, 24


def favicon() -> tuple[Cells, int, int]:
    """The D on a tile. Flat areas with one row of teeth between the first
    two, since a dither is not seen at this size."""
    cells = {(x, y): INK for y in range(16) for x in range(16)}
    for y, row in enumerate(FAVICON_D, start=1):
        for x, square in enumerate(row, start=1):
            if square == "#":
                diagonal = x - y + 15
                blue = diagonal < 12 or (diagonal < 14 and x % 2 == 0)
                cells[x, y] = BLUE if blue else CREAM if diagonal < 21 else ORANGE
    return cells, 16, 16


# --- Header of the READMEs -------------------------------------------------

# Capitals five squares high, for the badges and the figures
# (scripts/make_figures.py).
GLYPHS = {
    "A": (".##.", "#..#", "####", "#..#", "#..#"),
    "B": ("###.", "#..#", "###.", "#..#", "###."),
    "C": (".###", "#...", "#...", "#...", ".###"),
    "D": ("###.", "#..#", "#..#", "#..#", "###."),
    "E": ("####", "#...", "###.", "#...", "####"),
    "F": ("####", "#...", "###.", "#...", "#..."),
    "G": (".###", "#...", "#.##", "#..#", ".###"),
    "H": ("#..#", "#..#", "####", "#..#", "#..#"),
    "I": ("#", "#", "#", "#", "#"),
    "K": ("#..#", "#.#.", "##..", "#.#.", "#..#"),
    "L": ("#...", "#...", "#...", "#...", "####"),
    "M": ("#...#", "##.##", "#.#.#", "#...#", "#...#"),
    "N": ("#...#", "##..#", "#.#.#", "#..##", "#...#"),
    "O": (".##.", "#..#", "#..#", "#..#", ".##."),
    "P": ("###.", "#..#", "###.", "#...", "#..."),
    "R": ("###.", "#..#", "###.", "#.#.", "#..#"),
    "S": (".###", "#...", ".##.", "...#", "###."),
    "T": ("#####", "..#..", "..#..", "..#..", "..#.."),
    "U": ("#..#", "#..#", "#..#", "#..#", ".##."),
    "V": ("#...#", "#...#", ".#.#.", ".#.#.", "..#.."),
    "X": ("#...#", ".#.#.", "..#..", ".#.#.", "#...#"),
    "Y": ("#...#", ".#.#.", "..#..", "..#..", "..#.."),
    "0": (".##.", "#..#", "#..#", "#..#", ".##."),
    "1": (".#.", "##.", ".#.", ".#.", "###"),
    "2": ("###.", "...#", ".##.", "#...", "####"),
    "3": ("###.", "...#", ".##.", "...#", "###."),
    ".": (".", ".", ".", ".", "#"),
    "-": ("...", "...", "###", "...", "..."),
    "+": ("...", ".#.", "###", ".#.", "..."),
    " ": ("..", "..", "..", "..", ".."),
}
BADGE_ROWS = 11
# The columns over which a badge's two halves dissolve into each other.
BADGE_SEAM = 6

# The badges: the label, the value, and the colours of the value's ground and
# text. Only facts that a release does not change.
BADGES = {
    "python": ("Python", "3.11+", BLUE, CREAM),
    "built-on": ("Built on", "PyTorch + transformers", BLUE, CREAM),
    "license": ("License", "Apache-2.0", ORANGE, INK),
    "status": ("Status", "alpha", RED, INK),
}


def letters(text: str, left: int, top: int) -> tuple[list[tuple[int, int]], int]:
    """The squares of a line of text, and the column after it."""
    squares = []
    for character in text.upper():
        glyph = GLYPHS[character]
        squares += [
            (left + x, top + y)
            for y, row in enumerate(glyph)
            for x, square in enumerate(row)
            if square == "#"
        ]
        left += len(glyph[0]) + 1
    return squares, left - 1


def badge(name: str, ground: str) -> tuple[Cells, int, int]:
    """A label and its value. The label is the inverse of the ground."""
    label, value, colour, ink = BADGES[name]
    paper, text = (INK, CREAM) if ground == "light" else (CREAM, INK)
    first, seam = letters(label, 4, 3)
    seam += 2
    second, end = letters(value, seam + BADGE_SEAM + 1, 3)
    width = end + 4
    cells: Cells = {}
    for y in range(BADGE_ROWS):
        for x in range(width):
            share = (x - seam + 0.5) / BADGE_SEAM
            cells[x, y] = colour if share > threshold(x, y) else paper
    for corner in ((0, 0), (width - 1, 0), (0, 10), (width - 1, 10)):
        del cells[corner]
    cells |= dict.fromkeys(first, text) | dict.fromkeys(second, ink)
    return cells, width, BADGE_ROWS


def readme_band(ground: str) -> tuple[Cells, int, int]:
    """The site's band as one wide picture, since a README cannot repeat a
    small one."""
    tile, period, rows = strip(BAND_STOPS[ground], 8, 0.85)
    width = 176
    cells = {
        (x, y): tile[x % period, y]
        for y in range(rows)
        for x in range(width)
        if (x % period, y) in tile
    }
    return cells, width, rows


# --- Patterns --------------------------------------------------------------

WAVE_STOPS = {
    "dark": (None, BLUE, CREAM, ORANGE, RED),
    "light": (None, ORANGE, RED, BLUE, INK),
}
BAND_STOPS = {
    "dark": (BLUE, CREAM, ORANGE, RED, None),
    "light": (INK, BLUE, RED, ORANGE, None),
}
RULE_STOPS = {"dark": (ORANGE, None), "light": (BLUE, None)}
EDGE_COLOURS = {
    "blue": BLUE,
    "orange": ORANGE,
    "red": RED,
    "cream": CREAM,
    "ink": INK,
}


def strip(stops: Stops, rows: int, width: float) -> tuple[Cells, int, int]:
    """A gradient from top to bottom that repeats sideways."""
    cells = {
        (x, y): ramp((y + 0.5) / rows, stops, x, y, width)
        for y in range(rows)
        for x in range(PERIOD)
    }
    return _coloured(cells), PERIOD, rows


def wave(ground: str) -> tuple[Cells, int, int]:
    """Bands of colour under a wave whose period is the picture's width."""
    width, height = 160, 34
    stops = WAVE_STOPS[ground]
    cells: dict[tuple[int, int], str | None] = {}
    for x in range(width):
        angle = 2 * math.pi * x / width - 4.9
        top = 13.6 - 10.6 * math.cos(angle) - 1.8 * math.cos(2 * angle)
        for y in range(height):
            # The last rows dissolve into the ground at any height of the wave.
            if y >= top and (height - y - 0.5) / 5 > threshold(x, y):
                value = (y - top) / (height - 3 - top)
                cells[x, y] = ramp(value, stops, x, y, 0.72)
    return _coloured(cells), width, height


# --- Files -----------------------------------------------------------------


def _class(colour: str) -> str:
    """The class of the squares that have ``colour`` in a light scheme only."""
    return f"dlm-{colour[1:].lower()}"


def svg(
    cells: Cells,
    width: int,
    height: int,
    title: str = "",
    dark: Cells | None = None,
) -> bytes:
    """The picture as an SVG. With a title it is an image with that name;
    without one it is decoration. ``dark`` is the same picture, square for
    square, in the colours it has in a dark colour scheme."""
    other = cells if dark is None else dark
    if other.keys() != cells.keys():
        raise ValueError("the two schemes do not have the same squares")
    # The squares of one colour in each scheme.
    paths: dict[tuple[str, str], list[str]] = {}
    for y in range(height):
        x = 0
        while x < width:
            pair = cells.get((x, y)), other.get((x, y))
            end = x + 1
            while end < width and (cells.get((end, y)), other.get((end, y))) == pair:
                end += 1
            light, night = pair
            if light and night:
                paths.setdefault((light, night), []).append(
                    f"M{x} {y}h{end - x}v1H{x}z"
                )
            x = end
    changed = {light: night for light, night in sorted(paths) if light != night}
    if len(changed) != sum(light != night for light, night in paths):
        raise ValueError("a colour becomes two different colours")
    body = "".join(
        "<path"
        + (f' class="{_class(light)}"' if light != night else "")
        + f' fill="{light}" d="{"".join(parts)}"/>'
        for (light, night), parts in sorted(paths.items())
    )
    if changed:
        rules = "".join(
            f".{_class(light)}{{fill:{night}}}" for light, night in changed.items()
        )
        body = f"<style>@media (prefers-color-scheme:dark){{{rules}}}</style>{body}"
    name = f' role="img" aria-label="{title}"><title>{title}</title>' if title else ">"
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}" '
        f'shape-rendering="crispEdges"{name}{body}</svg>\n'
    ).encode()


def png(cells: Cells, width: int, height: int, scale: int) -> bytes:
    """The picture, which has no transparent square, as a PNG with ``scale``
    pixels a square. The data is stored without compression: what a compressor
    writes depends on the version of zlib."""
    palette = sorted(set(cells.values()))
    rows = b""
    for y in range(height):
        indices = [
            palette.index(cells[x, y]) for x in range(width) for _ in range(scale)
        ]
        # Filter type 0, then two pixels a byte.
        row = bytes([0]) + bytes(
            high << 4 | low
            for high, low in zip(indices[::2], indices[1::2], strict=True)
        )
        rows += row * scale
    # One stored block holds at most 65535 bytes.
    length = struct.pack("<HH", len(rows), len(rows) ^ 0xFFFF)
    data = b"\x78\x01\x01" + length + rows + struct.pack(">I", zlib.adler32(rows))

    def chunk(kind: bytes, body: bytes) -> bytes:
        check = struct.pack(">I", zlib.crc32(kind + body))
        return struct.pack(">I", len(body)) + kind + body + check

    size = struct.pack(">IIBBBBB", width * scale, height * scale, 4, 3, 0, 0, 0)
    colours = b"".join(bytes.fromhex(colour[1:]) for colour in palette)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", size)
        + chunk(b"PLTE", colours)
        + chunk(b"IDAT", data)
        + chunk(b"IEND", b"")
    )


def files() -> dict[str, bytes]:
    """Every file, by its path under docs/assets/."""
    pictures = {
        "logo/wordmark.svg": svg(
            *wordmark("light"), "DLMKit", dark=wordmark("dark")[0]
        ),
        "readme/band.svg": svg(*readme_band("light"), dark=readme_band("dark")[0]),
        "logo/favicon.svg": svg(*favicon(), "DLMKit"),
        "favicon.png": png(*favicon(), scale=4),
    }
    for ground in ("dark", "light"):
        pictures |= {
            f"logo/wordmark-{ground}.svg": svg(*wordmark(ground), "DLMKit"),
            f"logo/header-{ground}.svg": svg(*header(ground), "DLMKit"),
            f"logo/mark-{ground}.svg": svg(*mark(ground), "DLMKit"),
            f"patterns/wave-{ground}.svg": svg(*wave(ground)),
            f"patterns/band-top-{ground}.svg": svg(
                *strip(BAND_STOPS[ground], 12, 0.85)
            ),
            f"patterns/band-bottom-{ground}.svg": svg(
                *strip(BAND_STOPS[ground][::-1], 24, 0.8)
            ),
            f"patterns/rule-{ground}.svg": svg(*strip(RULE_STOPS[ground], 3, 0.95)),
        }
    for name, (label, value, _, _) in BADGES.items():
        pictures[f"readme/{name}.svg"] = svg(
            *badge(name, "light"), f"{label}: {value}", dark=badge(name, "dark")[0]
        )
    for name, colour in EDGE_COLOURS.items():
        pictures[f"patterns/edge-{name}.svg"] = svg(*strip((colour, None), 4, 1.0))
    return pictures


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).parent.parent)
    args = parser.parse_args(argv)
    for name, content in files().items():
        path = args.root / "docs" / "assets" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        print(f"{len(content):6d} bytes  docs/assets/{name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
