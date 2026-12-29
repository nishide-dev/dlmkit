"""Draw the figures of the documentation site.

A figure is drawn like the site's logo and patterns: unit squares at integer
coordinates, the ordered dither and the pixel letters of
scripts/make_site_art.py. Pixel letters are for tokens and titles; every other
label is text in the site's own typeface. The colours are the custom
properties of docs/stylesheets/extra.css (``var(--dlm-fg)``), so a figure
follows the colour scheme chosen on the site. There are no random numbers:
which token changes when is written down here, and the same script writes the
same bytes every time.

Written under docs/assets/figures/:

- ``forward-process.svg``: eight tokens at five times under masked, uniform
  and Gaussian diffusion.
- ``block-sampling.svg``: what the model calls of the block-diffusion sampler
  are given, for three blocks of four tokens.
- ``model-method-sampler.svg``: what a model, a method and a sampler hold, and
  which of them the loss, a generation and an evaluation are given.

A page includes the SVG itself, not a link to it (a snippet, ``--8<--``, in a
``<figure class="dlm-figure">``): as an ``<img>`` it would have neither the
site's typeface nor its colours. A figure is 172 squares wide. The stylesheet
shows it at two or at three pixels a square and sets the size of the text for
each: at a broken number of pixels the dither would shimmer.

Usage: python scripts/make_figures.py [--root DIR]

  --root DIR  the repository (default: the parent of this script's directory)

Needs only the standard library.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import NamedTuple

import make_site_art as art

WIDTH = 172


class Figure:
    """Squares coloured by role (``fg``: ``--dlm-fg``) and lines of text.
    Drawing outside the picture is an error."""

    def __init__(self, title: str, height: int) -> None:
        self.title = title
        self.height = height
        self.cells: dict[tuple[int, int], str] = {}
        self.texts: list[str] = []

    def put(self, x: int, y: int, role: str) -> None:
        if not (0 <= x < WIDTH and 0 <= y < self.height):
            raise ValueError(f"({x}, {y}) is outside the figure {self.title!r}")
        self.cells[x, y] = role

    def rect(self, x: int, y: int, width: int, height: int, role: str) -> None:
        for row in range(y, y + height):
            for column in range(x, x + width):
                self.put(column, row, role)

    def frame(self, x: int, y: int, width: int, height: int, role: str) -> None:
        """An outline of one square."""
        self.rect(x, y, width, 1, role)
        self.rect(x, y + height - 1, width, 1, role)
        self.rect(x, y, 1, height, role)
        self.rect(x + width - 1, y, 1, height, role)

    def arrow(self, x: int, start: int, end: int, role: str) -> None:
        """A vertical arrow, one square wide, from row ``start`` to its tip in
        row ``end``, above or below."""
        back = 1 if end < start else -1
        self.rect(x, min(start, end), 1, abs(end - start) + 1, role)
        for distance in (1, 2, 3):
            row = end + distance * back
            self.rect(x - distance, row, 2 * distance + 1, 1, role)

    def letters(self, text: str, x: int, y: int, width: int, role: str) -> None:
        """Pixel letters from ``x`` on, which must fit into ``width``."""
        squares, end = art.letters(text, x, y)
        if end - x > width:
            raise ValueError(f"{text!r} is {end - x} squares wide, not {width}")
        for column, row in squares:
            self.put(column, row, role)

    def title_line(self, text: str, x: int, y: int, width: int) -> None:
        """A title in pixel letters over a line."""
        self.letters(text, x, y, width, "fg")
        self.rect(x, y + 7, width, 1, "fg")

    def text(
        self, text: str, x: int, y: int, role: str = "fg", anchor: str = "start"
    ) -> None:
        """A label in the site's typeface, level with pixel letters at ``y``."""
        self.texts.append(
            f'<text x="{x}" y="{y + 4.5}" fill="var(--dlm-{role})" '
            f'text-anchor="{anchor}">{text}</text>'
        )

    def svg(self) -> bytes:
        cells = {point: f"var(--dlm-{role})" for point, role in self.cells.items()}
        picture = art.svg(cells, WIDTH, self.height, self.title).decode()
        return picture.replace("</svg>", "".join(self.texts) + "</svg>").encode()


# --- Tokens ----------------------------------------------------------------


def token(
    figure: Figure,
    x: int,
    y: int,
    width: int,
    height: int,
    letter: str,
    state: str,
) -> None:
    """One token: ``clean``, ``mask``, ``redrawn`` or ``unseen``. The states
    differ in lightness and in what is on the square, not only in hue."""
    if state == "unseen":
        figure.rect(x + width // 2 - 1, y + height // 2 - 1, 2, 2, "border")
        return
    ground, ink = {
        "clean": ("rule", "fg"),
        "mask": ("fg", None),
        "redrawn": ("accent", "on-accent"),
    }[state]
    figure.rect(x, y, width, height, ground)
    if ink:
        left = x + (width - len(art.GLYPHS[letter][0])) // 2
        figure.letters(letter, left, y + (height - 5) // 2, width, ink)


def noised(
    figure: Figure, x: int, y: int, width: int, height: int, letter: str, level: float
) -> None:
    """A token under noise of a level in [0, 1]: half of ``level`` of the
    squares are noise, and ``1 - level`` of the letter is left."""
    token(figure, x, y, width, height, letter, "clean")
    for row in range(y, y + height):
        for column in range(x, x + width):
            threshold = art.threshold(column, row)
            if level / 2 > threshold:
                figure.put(column, row, "accent")
            elif level > threshold:
                figure.put(column, row, "rule")


# --- The forward process ---------------------------------------------------

WORD = "LANGUAGE"
TIMES = (0, 0.25, 0.5, 0.75, 1)
# The first of TIMES at which each token is replaced. At time t, the share t of
# the tokens is, which is the expected share under alpha(t) = 1 - t.
REPLACED_AT = (1, 0.5, 0.75, 0.25, 1, 0.5, 0.75, 0.25)
# What the uniform process draws instead. A redraw takes any token of the
# vocabulary, the token itself included: the fifth comes back as U.
REDRAWN = "RESTUPOK"


def replaced(position: int, time: float) -> bool:
    return time >= REPLACED_AT[position]


def forward_process() -> Figure:
    figure = Figure(
        "Eight tokens at five times under masked, uniform and Gaussian diffusion", 146
    )
    width, height, column, row = 7, 9, 8, 11
    left, right, below = 24, 104, 74
    line = len(WORD) * column - 1

    for x, top, name in (
        (left, 0, "masked"),
        (right, 0, "uniform"),
        (left, below, "Gaussian"),
    ):
        figure.title_line(name, x, top, line)
        for index, time in enumerate(TIMES):
            y = top + 10 + index * row
            if x == left:
                figure.text(f"{time:g}", 18, y + 2, anchor="end")
            for position, letter in enumerate(WORD):
                box = (x + position * column, y, width, height)
                if name == "Gaussian":
                    noised(figure, *box, letter, time)
                elif not replaced(position, time):
                    token(figure, *box, letter, "clean")
                elif name == "masked":
                    token(figure, *box, letter, "mask")
                else:
                    token(figure, *box, REDRAWN[position], "redrawn")
    for top in (0, below):
        figure.text("time", 0, top, "muted-fg")

    figure.title_line("key", right, below, line)
    for index, name in enumerate(("original", "mask", "redrawn", "noise added")):
        y = below + 10 + index * row
        if index == 3:
            noised(figure, right, y, width, height, "A", 0.5)
        else:
            state = ("clean", "mask", "redrawn")[index]
            token(figure, right, y, width, height, "AAR"[index], state)
        figure.text(name, right + width + 4, y + 2)
    return figure


# --- Block sampling --------------------------------------------------------

BLOCK_SIZE = 4
TEXT = "DIFFUSESTEXT"
# The call of its block, from 1, that reveals each position: one order of the
# many that the sampler can draw.
REVEALED_BY = (2, 1, 4, 3, 1, 3, 2, 4, 3, 1, 2, 4)
# The model calls shown: all of the first block, the first and the last of the
# others.
CALLS = (1, 2, 3, 4, 5, 8, 9, 12)


def call_input(call: int) -> list[str]:
    """The state of every position when the model is called for the
    ``call``-th time, from 1: ``clean``, ``mask``, or ``unseen`` for a position
    that the model is not given. After the last call every position is
    clean."""
    block, step = divmod(call - 1, BLOCK_SIZE)
    states = []
    for position, revealed_by in enumerate(REVEALED_BY):
        of = position // BLOCK_SIZE
        if of < block or (of == block and revealed_by <= step):
            states.append("clean")
        else:
            states.append("mask" if of == block else "unseen")
    return states


def block_sampling() -> Figure:
    blocks = len(TEXT) // BLOCK_SIZE
    left, stride, cell, row = 30, 48, 11, 14
    legend = 13 + (len(CALLS) + 1) * row
    figure = Figure(
        "What each model call is given when three blocks of four tokens are sampled",
        legend + 10,
    )
    figure.text("call", 0, 0, "muted-fg")
    for block in range(blocks):
        figure.title_line(
            f"block {block + 1}", left + block * stride, 0, BLOCK_SIZE * cell - 1
        )
    for index, call in enumerate((*CALLS, len(TEXT) + 1)):
        y = 11 + index * row
        if call > len(TEXT):
            figure.text("output", 22, y + 3, anchor="end")
        else:
            figure.text(str(call), 22, y + 3, anchor="end")
            x = left + (call - 1) // BLOCK_SIZE * stride
            figure.frame(x - 1, y - 1, BLOCK_SIZE * cell + 1, 13, "accent")
        for position, state in enumerate(call_input(call)):
            block, place = divmod(position, BLOCK_SIZE)
            x = left + block * stride + place * cell
            token(figure, x, y, 10, 11, TEXT[position], state)
    for x, state, name in (
        (0, "clean", "clean"),
        (36, "mask", "mask"),
        (71, "unseen", "not given"),
        (117, "", "current block"),
    ):
        if state:
            token(figure, x, legend, 9, 9, "A", state)
        else:
            figure.frame(x, legend, 9, 9, "accent")
        figure.text(name, x + 12, legend + 2)
    return figure


# --- Model, method and sampler ---------------------------------------------


class Part(NamedTuple):
    """One of the three objects: its box, from the column ``x`` on."""

    x: int
    width: int
    holds: tuple[str, ...]
    kept: str


PARTS = {
    "model": Part(0, 50, ("weights", "configuration"), "saved"),
    "method": Part(
        54, 64, ("process", "parameterization", "objective"), "built in code"
    ),
    "sampler": Part(122, 50, ("sampling loop", "its settings"), "built in code"),
}


class Use(NamedTuple):
    """A call, in the lines it is drawn in, and the parts it is given. The
    ``...`` at its end stands for arguments that are not drawn."""

    call: tuple[str, ...]
    given: tuple[str, ...]


USES = {
    "training loss": Use(("method.loss(model, batch)",), ("model", "method")),
    "generation": Use(
        ("sampler.sample(model, method=method, ...)",), ("model", "method", "sampler")
    ),
    "evaluation": Use(
        ("evaluate(model, task,", "method=method, sampler=sampler, ...)"),
        ("model", "method", "sampler"),
    ),
}


def model_method_sampler() -> Figure:
    figure = Figure(
        "The model, the method and the sampler, and the calls they are given to", 159
    )
    pad, line = 4, 9
    parts, below, bottom = 35, 101, 158

    def use(name: str, y: int) -> None:
        figure.letters(name, pad, y, WIDTH - 2 * pad, "fg")
        for index, text in enumerate(USES[name].call):
            figure.text(text, pad, y + 10 + index * line)

    def arrows(name: str, start: int, end: int) -> None:
        for part in USES[name].given:
            box = PARTS[part]
            figure.arrow(box.x + box.width // 2, start, end, "fg")

    # The loss is above the parts and as wide as the two it is given.
    last = PARTS[USES["training loss"].given[-1]]
    figure.frame(0, 0, last.x + last.width, 24, "border")
    use("training loss", pad)
    arrows("training loss", parts - 2, 25)

    for name, part in PARTS.items():
        # What is saved differs in the word at the foot too, not only in hue.
        saved = part.kept == "saved"
        role, ink = ("accent", "on-accent") if saved else ("border", "fg")
        figure.frame(part.x, parts, part.width, below - parts - 11, role)
        figure.rect(part.x, parts, part.width, 11, "accent" if saved else "rule")
        figure.letters(name, part.x + pad, parts + 3, part.width - 2 * pad, ink)
        for index, text in enumerate(part.holds):
            figure.text(text, part.x + pad, parts + 15 + index * line)
        figure.rect(part.x + pad, parts + 42, part.width - 2 * pad, 1, "rule")
        figure.text(part.kept, part.x + pad, parts + 46, "muted-fg")

    # Generation and evaluation are given all three, and share a box.
    arrows("generation", below - 10, below - 2)
    figure.frame(0, below, WIDTH, bottom - below + 1, "border")
    use("generation", below + pad)
    figure.rect(0, below + 24, WIDTH, 1, "border")
    use("evaluation", below + 24 + pad)
    return figure


# --- Files -----------------------------------------------------------------

FIGURES = {
    "block-sampling": block_sampling,
    "forward-process": forward_process,
    "model-method-sampler": model_method_sampler,
}


def files() -> dict[str, bytes]:
    """Every file, by its name under docs/assets/figures/."""
    return {f"{name}.svg": draw().svg() for name, draw in FIGURES.items()}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).parent.parent)
    args = parser.parse_args(argv)
    folder = args.root / "docs" / "assets" / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    for name, content in files().items():
        (folder / name).write_bytes(content)
        print(f"{len(content):6d} bytes  docs/assets/figures/{name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
