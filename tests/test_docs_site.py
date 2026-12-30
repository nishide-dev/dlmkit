"""The documentation site (zensical.toml) lists every document.

The site's navigation is written out by hand, so a document added under docs/
is on the site only once it has an entry. The Japanese README stays out of the
site, which is in English only, and so do the release notes, which are
published as GitHub releases. Every code block of a page renders as code on
the site, as it does on GitHub. The addresses of pages that moved redirect to
where their content now is. The logo and the patterns are what
scripts/make_site_art.py draws, the figures are what scripts/make_figures.py
draws and say what the library does, and the colours of the stylesheet pass
scripts/check_site_contrast.py.
"""

import importlib.util
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from types import ModuleType
from xml.etree import ElementTree

import pytest
import torch

from dlmkit.evaluation import UnconditionalGeneration, evaluate
from dlmkit.methods import mdlm_method
from dlmkit.samplers import BlockDiffusionSampler, MaskedAncestralSampler
from dlmkit.schedules import LinearTimeGrid
from dlmkit.types import DiffusionState, Prediction
from tests.samplers.networks import bd3lm, ddit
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


# The anchors of every heading of the former single design document
# (docs/architecture.md, which was split into the concept and model pages),
# sorted: each needs a redirect, since links to them may be anywhere.
FORMER_DESIGN_ANCHORS = [
    "1-goals-and-non-goals",
    "10-agreement-with-the-earlier-implementations-outputs",
    "11-correspondence-with-the-ecosystem",
    "2-components",
    "3-model-structure",
    "4-samplers",
    "5-ports-of-published-models",
    "6-data",
    "7-evaluation",
    "8-training-and-integrations",
    "9-dependency-rules",
    "adding-a-port",
    "agreement-with-the-earlier-implementation",
    "agreement-with-the-publishers-networks",
    "attention-structure-position-ids-and-a-time-per-position",
    "batches-and-the-collator",
    "bd3-lms",
    "block-diffusion-bd3-lms",
    "built-in-samplers",
    "calling-a-network",
    "calling-convention",
    "code-infilling",
    "comparison-rules",
    "configuration",
    "countdown",
    "dependence-on-transformers-internals",
    "design",
    "device_map-and-quantization",
    "dtypes",
    "generation",
    "lightning-extra-lightning",
    "likelihood-bound",
    "loading",
    "loading-the-earlier-implementations-weights-and-published-weights",
    "metrics",
    "modelgenerate",
    "names-for-lengths-and-prompts",
    "nemotron-labs-diffusion-network-only",
    "not-verified",
    "objectives-and-transformers-loss",
    "one-generator",
    "packing-per-method",
    "padding",
    "parameterizations-and-prediction_type",
    "peft",
    "peft-quantization-device_map",
    "prediction-and-loss",
    "presets",
    "presets-and-the-training-objective",
    "processes-and-diffusers-add_noise-and-step",
    "prompts",
    "published-models-that-share-a-network",
    "randomness",
    "randomness-rules",
    "reading-a-publishers-checkpoint-with-from_pretrained",
    "registration-and-the-default-sampler",
    "registration-contract-components-and-tasks",
    "registry",
    "running-and-records",
    "sampling",
    "saving-and-loading",
    "scorer",
    "sudoku",
    "swapping",
    "tasks",
    "the-arguments-of-the-llada-and-dream-samplers",
    "the-diffusers-bridge-extra-diffusers",
    "the-lm-evaluation-harness-exit-extra-lm-eval",
    "the-registration-format-_class_name-and-_target_",
    "the-shape-of-a-time",
    "the-step-form-protocol",
    "time-and-diffusers-integer-timestep",
    "time-sampler-and-sampler",
    "training-utilities-and-their-namesakes-in-lightning-and-torch",
    "what-a-port-is",
    "what-an-objective-requires-of-the-model",
    "why-build-on-the-hugging-face-ecosystem",
    "why-components-are-nnmodules",
    "why-the-collator-is-in-dlmkitdata",
]


# The anchors of every heading of the former single validation page
# (docs/validation.md, which was split into the pages under docs/validation/),
# sorted: each needs a redirect, since links to them may be anywhere.
FORMER_VALIDATION_ANCHORS = [
    "agreement-with-recorded-reference-outputs",
    "agreement-with-the-publishers-networks-and-routines",
    "bd3-lms-a-missed-criterion-its-cause-and-a-re-run-that-met-it",
    "bd3-lms-a-one-hour-fine-tune-to-block-size-16-trend-only",
    "bd3-lms-against-the-papers-table-4-a-subset-of-the-validation-split",
    "behavioural-tests-of-the-mechanisms",
    "block-diffusion-against-other-methods",
    "duo-against-its-papers-table-1-the-openwebtext-likelihood-bound",
    "duo-against-its-papers-table-5-with-128-steps-generative-perplexity-and-entropy",
    "elfs-projections-and-heads-in-bfloat16",
    "ending-rows-at-eos-in-the-block-sampler",
    "evaluation-during-training-with-lightning",
    "evaluation-during-training-with-transformers-trainer",
    "how-agreement-is-judged",
    "limits",
    "mdlm-against-the-bd3-lms-papers-table-4-the-whole-openwebtext-validation-split",
    "mdlm-on-text8-both-training-paths",
    "mdlm-on-the-zero-shot-suite-against-the-bd3-lms-papers-table-5",
    "not-verified",
    "other-recorded-runs",
    "packing-rules-per-method",
    "qlora-fine-tuning-of-llada-8b-instruct",
    "re-run-for-the-structured-masks-and-positions-of-021",
    "re-run-through-the-014-entry-points",
    "sedd-small-absorbing-against-its-zero-shot-wikitext-103-value-descriptive-no-verdict",
    "structured-attention-and-positions",
    "sudoku-extreme-against-published-numbers",
    "the-autoregressive-mode-through-the-ports-causal-call",
    "the-cache-of-a-clean-prefix",
    "the-diffusers-bridge",
    "the-discrete-time-likelihood-bound",
    "the-held-out-batch-one-loss",
    "the-likelihood-bound",
    "the-likelihood-bound-when-alpha1-is-positive",
    "the-lm-evaluation-harness-exit",
    "the-mdlm-and-remdm-samplers-against-the-remdm-papers-table-1-with-128-steps",
    "the-order-of-the-time-strata",
    "the-prompted-tasks-against-d1",
    "the-references-and-tests-of-the-llada-and-dream-ports",
    "the-score-entropy-likelihood-bound",
    "training-fine-tuning-and-integrations",
    "udlm-against-its-papers-table-1-the-lm1b-likelihood-bound",
    "validation",
    "validation-by-use",
]


def _redirects() -> dict[str, str]:
    return _config()["plugins"]["redirects"]["redirect_maps"]


def test_the_former_design_document_redirects() -> None:
    # The single design document was split into the concept and model pages;
    # its address and every anchor of its headings were mapped when it was
    # split (the document no longer changes, so the set of sources is fixed).
    redirects = _redirects()
    assert not (DOCS / "architecture.md").exists()
    assert redirects["architecture.md"] == "concepts/index.md"
    anchors = sorted(
        s.removeprefix("architecture.md#")
        for s in redirects
        if s.startswith("architecture.md#")
    )
    assert anchors == FORMER_DESIGN_ANCHORS


def test_the_former_validation_page_redirects() -> None:
    # The single validation page was split into the pages under validation/;
    # its address and every anchor of its headings were mapped when it was
    # split (the page no longer changes, so the set of sources is fixed).
    redirects = _redirects()
    assert not (DOCS / "validation.md").exists()
    assert redirects["validation.md"] == "validation/overview.md"
    anchors = sorted(
        s.removeprefix("validation.md#")
        for s in redirects
        if s.startswith("validation.md#")
    )
    assert anchors == FORMER_VALIDATION_ANCHORS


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


def test_the_repository_link_shows_the_github_mark() -> None:
    # The icon is one of the theme's bundled icons, named by its path under
    # the theme's .icons directory; the theme's default is the generic git
    # icon.
    assert _config()["theme"]["icon"]["repo"] == "fontawesome/brands/github"


def test_the_header_and_the_footer_have_no_line() -> None:
    # The theme draws a hairline under the header (a box shadow in the divider
    # colour) and a border above the footer; the stylesheet turns both off and
    # adds none of its own. The dithered band of the inner pages is an element
    # below the header (overrides/main.html), not a rule of the header: it
    # scrolls away. The header's background is then all that parts it from the
    # text scrolled under it, so it must be the opaque page background.
    css = (DOCS / "stylesheets" / "extra.css").read_text(encoding="utf-8")
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)
    lines: dict[str, list[tuple[str, str]]] = {".md-header": [], ".md-footer": []}
    grounds: dict[str, list[str]] = {".md-header": [], ".md-footer": []}
    for selectors, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
        for selector in {s.strip() for s in selectors.split(",")} & lines.keys():
            lines[selector] += re.findall(r"(border[\w-]*|box-shadow): (.*);", body)
            grounds[selector] += re.findall(r"background-color: (.*);", body)
    assert lines == {
        ".md-header": [("box-shadow", "none")],
        ".md-footer": [("border-top", "0")],
    }
    assert grounds == {
        ".md-header": ["var(--dlm-bg)"],
        ".md-footer": ["var(--dlm-bg)"],
    }


def test_the_footer_holds_the_page_links_only() -> None:
    # The stylesheet hides the bar of the copyright and the generator's name,
    # so nothing may be configured that would be shown there. The licence is
    # on the home page.
    project = _config()
    assert "navigation.footer" in project["theme"]["features"]
    assert "copyright" not in project
    assert project["extra"] == {"generator": False}
    css = (DOCS / "stylesheets" / "extra.css").read_text(encoding="utf-8")
    assert ".md-footer-meta {\n  display: none;\n}" in css
    home = (ROOT / "overrides" / "main.html").read_text(encoding="utf-8")
    assert "Apache-2.0" in home


def test_only_the_page_links_leave_room_for_the_contents_button() -> None:
    # The theme writes the element of the links (.md-footer__inner) only on a
    # page that has a previous or a next one, and the footer on every page.
    # The room belongs to the links: a page without them has none.
    css = re.sub(r"/\*.*?\*/", "", _css(), flags=re.DOTALL)
    room = [
        (selector.strip(), declaration)
        for selectors, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css)
        for selector in selectors.split(",")
        if ".md-footer" in selector
        for declaration in re.findall(r"\b((?:padding|margin|height)[^;]*);", body)
    ]
    assert room == [(".md-footer__inner", "padding-bottom: 3.6rem")]
    narrow = "@media (max-width: 59.984375em) {\n  .md-footer__inner {"
    assert narrow in css


def test_the_top_of_the_home_page_fills_the_first_screen() -> None:
    # A minimum and not a height: on a low window the content is higher than
    # the screen and is not cut off. The maximum is inside the minimum, for
    # very tall windows. The plain viewport unit comes first, for browsers
    # that do not know the small one.
    css = (DOCS / "stylesheets" / "extra.css").read_text(encoding="utf-8")
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)
    hero = re.search(r"\n\.dlm-hero \{([^{}]*)\}", css)
    assert hero is not None
    assert re.findall(r"^\s*([\w-]*height): (.*);$", hero.group(1), re.MULTILINE) == [
        ("min-height", "min(100vh - 2.4rem, 60rem)"),
        ("min-height", "min(100svh - 2.4rem, 60rem)"),
    ]


def _load(name: str) -> ModuleType:
    """A script of scripts/, which is not a package, as a module."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


art = _load("make_site_art")
contrast = _load("check_site_contrast")
figures = _load("make_figures")  # Imports make_site_art, loaded above.


def _css() -> str:
    return (DOCS / "stylesheets" / "extra.css").read_text(encoding="utf-8")


def test_the_logo_and_the_patterns_are_what_the_script_draws() -> None:
    # An edited, missing or left-over picture fails; to change one, change
    # the script and run it.
    drawn = art.files()
    assets = DOCS / "assets"
    committed = {
        str(path.relative_to(assets)): path.read_bytes()
        for path in assets.rglob("*")
        if path.is_file()
        and (
            path.parent.name in {"logo", "patterns", "readme"} or path.parent == assets
        )
    }
    assert committed.keys() == drawn.keys()
    differing = [name for name in drawn if committed[name] != drawn[name]]
    assert not differing, f"run python scripts/make_site_art.py: {differing}"


def test_the_drawing_script_writes_the_same_bytes_each_time(tmp_path: Path) -> None:
    written = []
    for name in ("first", "second"):
        root = tmp_path / name
        subprocess.run(
            [sys.executable, ROOT / "scripts" / "make_site_art.py", "--root", root],
            check=True,
            capture_output=True,
        )
        assets = root / "docs" / "assets"
        written.append(
            {
                str(path.relative_to(assets)): path.read_bytes()
                for path in assets.rglob("*")
                if path.is_file()
            }
        )
    assert written[0] == written[1] == art.files()


def test_the_logo_of_the_readmes_holds_both_schemes() -> None:
    # With its style left out, it is the word for a light ground; with the
    # colours of the style, it is the word for a dark one.
    drawn = art.files()
    text = drawn["logo/wordmark.svg"].decode()
    style = re.search(
        r"<style>@media \(prefers-color-scheme:dark\)\{(.+)\}</style>", text
    )
    assert style is not None
    rules = dict(re.findall(r"\.(dlm-\w+)\{fill:(#\w{6})\}", style.group(1)))
    path = re.compile(r'<path(?: class="([\w-]+)")? fill="(#\w{6})" d="([^"]+)"/>')
    paths = path.findall(text)
    assert len(paths) == text.count("<path") == 4
    assert {name for name, _, _ in paths if name} == rules.keys()
    light = {(fill, shape) for _, fill, shape in paths}
    dark = {(rules.get(name, fill), shape) for name, fill, shape in paths}
    for ground, shapes in (("light", light), ("dark", dark)):
        expected = path.findall(drawn[f"logo/wordmark-{ground}.svg"].decode())
        assert shapes == {(fill, shape) for _, fill, shape in expected}


def test_the_badges_say_what_their_alternative_text_says() -> None:
    header = (ROOT / "README.md").read_text(encoding="utf-8").partition("</div>")[0]
    named = dict(re.findall(r'/readme/([\w-]+)\.svg" alt="([^"]+)"', header))
    assert named == {
        name: f"{label}: {value}" for name, (label, value, *_) in art.BADGES.items()
    }
    # Two pixels a square, in both directions.
    for name in named:
        width, height = art.badge(name, "light")[1:]
        assert f'{name}.svg" alt="{named[name]}" width="{2 * width}"' in header
        assert header.count(f'height="{2 * height}"') == len(named)


PICTURE_ATTRIBUTES = {
    "svg": {
        "aria-label",
        "height",
        "role",
        "shape-rendering",
        "viewBox",
        "width",
    },
    "title": set(),
    "style": set(),
    "path": {"class", "d", "fill"},
    "text": {"fill", "text-anchor", "x", "y"},
}
"""The attributes that the generated pictures use, by element. None loads
anything, runs anything or sets a style."""


def _loads_from_css(content: bytes) -> bool:
    """Whether a style in the picture refers to something outside it. CSS
    names have no case."""
    return re.search(rb"url\s*\(|@import", content, re.IGNORECASE) is not None


@pytest.mark.parametrize(
    "style", [b"url(a.png)", b"fill:URL (#a)", b"@import 'a.css'", b"@IMPORT 'a.css'"]
)
def test_a_reference_in_a_style_is_found_in_any_case(style: bytes) -> None:
    assert _loads_from_css(style)


def test_the_pictures_stand_alone() -> None:
    # A picture shown by an <img> loads nothing and runs nothing.
    for name, content in art.files().items():
        if name.endswith(".svg"):
            for element in ElementTree.fromstring(content).iter():
                tag = element.tag.rpartition("}")[2]
                assert tag in {"svg", "title", "style", "path"}, name
                assert element.attrib.keys() <= PICTURE_ATTRIBUTES[tag], name
            assert not _loads_from_css(content), name


def test_the_figures_are_what_the_script_draws(tmp_path: Path) -> None:
    drawn = figures.files()
    folder = DOCS / "assets" / "figures"
    committed = {path.name: path.read_bytes() for path in folder.iterdir()}
    assert committed.keys() == drawn.keys()
    differing = [name for name in drawn if committed[name] != drawn[name]]
    assert not differing, f"run python scripts/make_figures.py: {differing}"
    # The same bytes in another process.
    script = ROOT / "scripts" / "make_figures.py"
    subprocess.run(
        [sys.executable, script, "--root", tmp_path], check=True, capture_output=True
    )
    written = tmp_path / "docs" / "assets" / "figures"
    assert {path.name: path.read_bytes() for path in written.iterdir()} == drawn


def test_each_figure_is_on_a_page_with_a_name_and_a_caption() -> None:
    included = re.compile(
        r'^<figure class="dlm-figure">\n--8<-- "([\w.-]+)"\n'
        r"<figcaption>.+</figcaption>\n</figure>$",
        re.MULTILINE,
    )
    used = []
    for page in _pages(_config()["nav"]):
        text = (DOCS / page).read_text(encoding="utf-8")
        names = included.findall(text)
        lines = re.findall(r"^\s*;*--8<--", text, re.MULTILINE)
        assert len(names) == len(lines), page
        used += names
    assert sorted(used) == sorted(figures.files())
    for name, content in figures.files().items():
        svg = ElementTree.fromstring(content)
        title = svg.find("{*}title")
        assert title is not None and title.text, name
        assert svg.get("role") == "img" and svg.get("aria-label") == title.text, name


def test_the_figures_are_safe_and_follow_the_colour_scheme() -> None:
    # The SVG becomes part of the page: it loads and runs nothing, its style
    # reaches nothing else, and its only colours are those of the stylesheet.
    colours = contrast.scheme_colours(_css(), "light").keys()
    for name, content in figures.files().items():
        assert not _loads_from_css(content) and b"\n\n" not in content, name
        for element in ElementTree.fromstring(content).iter():
            tag = element.tag.rpartition("}")[2]
            assert tag in {"svg", "title", "path", "text"}, name
            allowed = PICTURE_ATTRIBUTES[tag] - {"class"}
            assert element.attrib.keys() <= allowed, name
            if tag in {"path", "text"}:
                role = re.fullmatch(r"var\(--dlm-([\w-]+)\)", element.attrib["fill"])
                assert role is not None and role.group(1) in colours, name


def test_the_figures_are_shown_at_whole_pixels_a_square() -> None:
    rules = re.findall(r"\.dlm-figure > svg \{([^{}]*)\}", _css())
    widths = [int(w) for r in rules for w in re.findall(r"\bwidth: (\d+)px;", r)]
    assert widths == [2 * figures.WIDTH, 3 * figures.WIDTH]
    for name, content in figures.files().items():
        assert f'viewBox="0 0 {figures.WIDTH} '.encode() in content, name


def test_a_figure_refuses_what_does_not_fit() -> None:
    figure = figures.Figure("test", 10)
    with pytest.raises(ValueError, match="outside the figure"):
        figure.rect(figures.WIDTH - 1, 0, 2, 1, "fg")
    with pytest.raises(ValueError, match="squares wide"):
        figure.letters("mask", 0, 0, 10, "fg")
    with pytest.raises(KeyError):  # No such pixel letter.
        figure.letters("?", 0, 0, 10, "fg")


def test_the_forward_process_figure_replaces_the_expected_share() -> None:
    positions = range(len(figures.WORD))
    for time in figures.TIMES:
        share = sum(figures.replaced(p, time) for p in positions) / len(positions)
        assert share == time
    # A redraw can return the token itself, which the caption points out.
    kept = [a for a, b in zip(figures.WORD, figures.REDRAWN, strict=True) if a == b]
    assert kept == ["U"]


def test_the_block_sampling_figure_shows_what_the_sampler_passes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    vocab_size, length = 8, len(figures.TEXT)
    model = bd3lm(vocab_size, figures.BLOCK_SIZE)
    model.model.eval()
    states: list[torch.Tensor] = []
    predict = type(model).predict

    def record(self: object, state: DiffusionState, **options: object) -> Prediction:
        states.append(state.x[0])
        return predict(self, state, **options)  # ty: ignore[invalid-argument-type]

    monkeypatch.setattr(type(model), "predict", record)
    out = BlockDiffusionSampler(figures.BLOCK_SIZE).sample_bound(
        model, batch_size=1, seq_len=length, generator=torch.Generator().manual_seed(0)
    )
    assert out.nfe == len(states) == length

    # The positions are revealed in an order drawn at random, so what is
    # compared is what does not depend on it: which positions are given, that
    # the earlier blocks are clean, and the number of masks in the block.
    def summary(given: list[str]) -> tuple[int, int, int]:
        start = len(given) - figures.BLOCK_SIZE
        return len(given), given[:start].count("mask"), given[start:].count("mask")

    mask = vocab_size - 1
    for call, x in enumerate(states, start=1):
        drawn = figures.call_input(call)
        given = [state for state in drawn if state != "unseen"]
        assert drawn == given + ["unseen"] * (length - len(given))
        passed = ["mask" if token == mask else "clean" for token in x.tolist()]
        assert summary(passed) == summary(given), call
    assert figures.call_input(length + 1) == ["clean"] * length
    assert mask not in out.tokens
    # Within a block, a revealed position stays revealed, one more at each call.
    for start in range(0, length, figures.BLOCK_SIZE):
        order = figures.REVEALED_BY[start : start + figures.BLOCK_SIZE]
        assert sorted(order) == [1, 2, 3, 4]


def test_an_arrow_points_from_its_start_to_its_end() -> None:
    up, down = figures.Figure("up", 10), figures.Figure("down", 10)
    up.arrow(5, 8, 1, "fg")
    down.arrow(5, 1, 8, "fg")
    shaft = {(5, y) for y in range(1, 9)}
    assert up.cells.keys() == shaft | {
        (x, y)
        for y, half in ((2, 1), (3, 2), (4, 3))
        for x in range(5 - half, 6 + half)
    }
    assert down.cells.keys() == {(x, 9 - y) for x, y in up.cells}


def _squares(svg: ElementTree.Element) -> dict[tuple[int, int], str]:
    """The role of every square that a figure's paths fill."""
    squares = {}
    for path in svg.iterfind("{*}path"):
        role = path.attrib["fill"].removeprefix("var(--dlm-").removesuffix(")")
        runs = re.findall(r"M(\d+) (\d+)h(\d+)v1H\d+z", path.attrib["d"])
        assert len(runs) == path.attrib["d"].count("M")
        for x, y, width in runs:
            for column in range(int(x), int(x) + int(width)):
                squares[column, int(y)] = role
    return squares


def _arrows(squares: dict[tuple[int, int], str]) -> list[tuple[int, int, int]]:
    """The column, the first row and the row of the tip of every vertical
    arrow, found by its head: a tip with rows of three, five and seven squares
    behind it, and nothing beside them."""
    found = []
    for x, tip in squares:
        for back in (1, -1):
            if (x, tip - back) not in squares and all(
                ((x + side, tip + distance * back) in squares)
                == (abs(side) <= distance)
                for distance in range(4)
                for side in range(-distance - 1, distance + 2)
            ):
                start = tip + 3 * back
                while (x, start + back) in squares:
                    start += back
                found.append((x, start, tip))
    return sorted(found)


def test_the_arrows_drawn_lead_from_the_parts_to_the_calls() -> None:
    # Read from the picture and not from the table of the calls alone: a table
    # that is right does not show that its arrows were drawn.
    svg = ElementTree.fromstring(figures.files()["model-method-sampler.svg"])
    squares = _squares(svg)
    labels = {text.text: float(text.attrib["y"]) for text in svg.iterfind("{*}text")}

    def edge(x: int, row: int, step: int) -> tuple[int, int, int]:
        """The row, the first column and the width of the edge that is two
        rows beyond the end of an arrow, with an empty row between them."""
        assert (x, row + step) not in squares
        row += 2 * step
        left = right = x
        assert (x, row) in squares, f"nothing at ({x}, {row})"
        while (left - 1, row) in squares:
            left -= 1
        while (right + 1, row) in squares:
            right += 1
        return row, left, right - left + 1

    parts = {(part.x, part.width): name for name, part in figures.PARTS.items()}
    drawn = []
    for x, start, tip in _arrows(squares):
        step = 1 if tip > start else -1
        # In the colour of the text: one in the colour of the page, say, would
        # be drawn and not seen.
        shaft = {(x, row) for row in range(start, tip + step, step)}
        head = {
            (x + side, tip - distance * step)
            for distance in range(4)
            for side in range(-distance, distance + 1)
        }
        assert {squares[square] for square in shaft | head} == {"fg"}, (x, start, tip)
        part_row, *part_box = edge(x, start, -step)
        call_row, left, width = edge(x, tip, step)
        part = parts[part_box[0], part_box[1]]
        # The arrow starts at the edge of the part that faces the call.
        held = [labels[text] for text in figures.PARTS[part].holds]
        assert all((y - part_row) * step < 0 for y in held), part
        # The calls on the far side of the edge that the tip points to.
        calls = {
            use
            for use, (lines, _) in figures.USES.items()
            if (labels[lines[0]] - call_row) * step > 0
        }
        drawn += [(use, part, left, width) for use in calls]

    # The loss has a box over the parts it is given; the other two share one.
    method = figures.PARTS["method"]
    boxes = {
        "training loss": (0, method.x + method.width),
        "generation": (0, figures.WIDTH),
        "evaluation": (0, figures.WIDTH),
    }
    assert sorted(drawn) == sorted(
        (use, part, *boxes[use])
        for use, (_, given) in figures.USES.items()
        for part in given
    )


def test_the_model_method_sampler_figure_writes_calls_that_run() -> None:
    model = ddit(8, hidden_size=16, num_layers=1, num_heads=2, cond_dim=8)
    method = mdlm_method(mask_token_id=7)
    parts = {
        "model": model,
        "method": method,
        "sampler": MaskedAncestralSampler(LinearTimeGrid(2)),
    }
    assert figures.PARTS.keys() == parts.keys()
    # What the boxes say: the components of the method, and what is saved.
    assert figures.PARTS["method"].holds == tuple(
        name for name, _ in method.named_children()
    )
    for name, part in figures.PARTS.items():
        saved = hasattr(parts[name], "save_pretrained")
        assert (part.kept == "saved") == saved, name

    # The calls run as they are written, with these arguments for the "...".
    rest = {
        "training loss": "",
        "generation": "batch_size=1, seq_len=4",
        "evaluation": "generator=torch.Generator().manual_seed(0)",
    }
    names = {
        **parts,
        "batch": {"input_ids": torch.zeros(1, 4, dtype=torch.long)},
        "evaluate": evaluate,
        "task": UnconditionalGeneration(num_samples=1, seq_len=4),
        "torch": torch,
    }
    results = {}
    for use, (lines, given) in figures.USES.items():
        call = " ".join(lines)
        assert ("..." in call) == bool(rest[use]), use
        code = compile(call.replace("...", rest[use]), use, "eval")
        # The arrows lead from the objects that the call names.
        assert set(given) == parts.keys() & set(code.co_names), use
        results[use] = eval(code, names)
    # These two share a box, and so their arrows.
    assert figures.USES["generation"].given == figures.USES["evaluation"].given
    assert results["training loss"].loss.isfinite()
    assert results["generation"].tokens.shape == (1, 4)
    assert results["evaluation"].metrics


def test_the_patterns_repeat_without_a_seam() -> None:
    # The dither has a period of four squares, so a picture that repeats
    # sideways has a width of a multiple of four.
    for name, content in art.files().items():
        if name.startswith("patterns/"):
            width = re.search(rb'viewBox="0 0 (\d+) ', content)
            assert width is not None
            assert int(width.group(1)) % art.PERIOD == 0, name


def test_the_stylesheet_and_the_pictures_share_the_palette() -> None:
    colours = contrast.scheme_colours(_css(), "light")
    palette = {
        "cream": art.CREAM,
        "orange": art.ORANGE,
        "red": art.RED,
        "blue": art.BLUE,
        "ink": art.INK,
    }
    assert {name: colours[name] for name in palette} == {
        name: colour.lower() for name, colour in palette.items()
    }


def test_the_pictures_of_the_stylesheet_and_the_templates_exist() -> None:
    missing = [
        target
        for target in re.findall(r'url\("(\.\./[^"]+)"\)', _css())
        if not (DOCS / "stylesheets" / target).is_file()
    ]
    templates = [
        path.read_text(encoding="utf-8")
        for path in sorted((ROOT / "overrides").rglob("*.html"))
    ]
    pictures = {
        name.replace("' ~ ground ~ '", ground)
        for text in templates
        for name in re.findall(r"'(assets/.+?\.svg)'", text)
        for ground in ("light", "dark")
    }
    assert len(pictures) == 5, pictures  # Two logos in two schemes, the icon.
    missing += [name for name in pictures if not (DOCS / name).is_file()]
    assert (DOCS / _config()["theme"]["favicon"]).is_file()
    assert not missing, missing


def test_the_links_of_the_home_page_template_lead_somewhere() -> None:
    # The strict build checks the links of the documents, not of a template.
    text = (ROOT / "overrides" / "main.html").read_text(encoding="utf-8")
    pages = re.findall(r"""<a [^>]*href="\{\{ '([^']+)/' \| url \}\}\"""", text)
    anchors = re.findall(r'<a [^>]*href="#([^"]+)"', text)
    assert len(pages) + len(anchors) == text.count("<a ") > 0
    assert {f"{page}.md" for page in pages} <= set(_pages(_config()["nav"]))
    assert set(anchors) <= set(_anchors(DOCS / "index.md"))


def test_the_logo_names_the_site() -> None:
    # The header's link to the home page and the logo of the home page hold
    # images only: their alternative text is what a screen reader says and
    # what is shown when an image does not load.
    for name in ("main.html", "partials/header.html"):
        text = (ROOT / "overrides" / name).read_text(encoding="utf-8")
        images = re.findall(r'<img class="dlm-logo[^>]*>', text)
        assert images, name
        assert all('alt="{{ config.site_name }}"' in image for image in images)


def test_the_colours_of_the_site_have_enough_contrast() -> None:
    results, problems = contrast.check(_css())
    assert not problems, problems
    assert len(results) == len(contrast.SCHEMES) * len(contrast.PAIRS)


def test_the_contrast_ratio_is_the_one_of_wcag() -> None:
    assert contrast.contrast("#ffffff", "#000000") == pytest.approx(21)
    # A well-known boundary: this grey on white is just above 4.5:1.
    assert contrast.contrast("#767676", "#ffffff") == pytest.approx(4.54, abs=0.005)


@pytest.mark.parametrize(
    ("old", "new", "problem"),
    [
        ("--dlm-muted-fg: #5a5249;", "--dlm-muted-fg: #a09080;", "muted-fg on bg is"),
        ("--dlm-link: var(--dlm-blue);", "--dlm-link: var(--dlm-orange);", "link on"),
        ("--dlm-surface: #fff8ee;", "", "no colour surface"),
        (
            "--dlm-rule: #e3cba8;",
            "--dlm-rule: #e3cba8; --dlm-x: #000000;",
            "--dlm-x is in no pair (light scheme)",
        ),
        (
            "--dlm-red: #e8382c;",
            "--dlm-red: #e8382c; --dlm-x: #000000;",
            "--dlm-x is in no pair (:root)",
        ),
        ("--dlm-red: #e8382c;", "--dlm-red: #a01010;", "ink on red is"),
        (
            "--dlm-kind: var(--dlm-red);",
            "--dlm-kind: #a01010;",
            "--dlm-kind: #a01010 in the rule",
        ),
        (
            "--dlm-kind: var(--dlm-red);",
            "--dlm-kind: var(--dlm-red); --dlm-x: rgb(0 0 0);",
            "--dlm-x: rgb(0 0 0) in the rule",
        ),
    ],
    ids=[
        "too light",
        "orange text on cream",
        "missing",
        "not covered in a scheme",
        "not covered in :root",
        "too dark in :root",
        "a value in another rule",
        "another notation in another rule",
    ],
)
def test_the_contrast_check_finds_a_bad_colour(
    old: str, new: str, problem: str
) -> None:
    css = _css()
    assert css.count(old) == 1
    problems = contrast.check(css.replace(old, new))[1]
    assert any(problem in found for found in problems), problems


@pytest.mark.parametrize(
    ("extra", "message"),
    [
        ("@media print { :root { --dlm-bg: #ffffff; } }", "2 rules ':root'"),
        ('[data-md-color-scheme="slate"] { --dlm-bg: #000000; }', "2 rules"),
    ],
    ids=["in a media query", "a second rule of a scheme"],
)
def test_the_contrast_check_refuses_a_second_declaring_rule(
    extra: str, message: str
) -> None:
    # Only one rule is read for each, so another one could change a colour
    # unseen.
    with pytest.raises(ValueError, match=re.escape(message)):
        contrast.check(_css() + extra)


def test_the_contrast_check_sees_a_shared_colour_that_the_schemes_replace() -> None:
    # What a scheme declares hides the shared value there, but not from a rule
    # outside the schemes.
    css = _css()
    for old, new in (
        ("--dlm-red: #e8382c;", "--dlm-red: #e8382c; --dlm-x: #000000;"),
        ("--dlm-rule: #e3cba8;", "--dlm-rule: #e3cba8; --dlm-x: 0;"),
        ("--dlm-rule: #2b3045;", "--dlm-rule: #2b3045; --dlm-x: 0;"),
    ):
        assert css.count(old) == 1
        css = css.replace(old, new)
    assert contrast.check(css)[1] == ["--dlm-x is in no pair (:root)"]


@pytest.mark.parametrize(
    "value",
    [
        "rgb(232 56 44)",
        "#e33",
        "red",
        "transparent",
        "color-mix(in srgb, var(--dlm-ink), #ffffff)",
        "var(--dlm-ink, #000000)",
    ],
)
def test_the_contrast_check_reads_one_notation(value: str) -> None:
    css = _css()
    assert css.count("--dlm-red: #e8382c;") == 1
    with pytest.raises(ValueError, match="is not a #rrggbb colour"):
        contrast.check(css.replace("--dlm-red: #e8382c;", f"--dlm-red: {value};"))
