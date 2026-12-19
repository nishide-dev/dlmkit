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


def test_the_header_has_no_rule_of_its_own() -> None:
    # The theme already draws a hairline under the header (a box shadow in
    # the divider colour); a border of the site's own on the header stacked
    # with it into a line twice as thick.
    css = (DOCS / "stylesheets" / "extra.css").read_text(encoding="utf-8")
    css = re.sub(r"/\*.*?\*/", "", css, flags=re.DOTALL)
    for selectors, body in re.findall(r"([^{}]+)\{([^{}]*)\}", css):
        if ".md-header" in [s.strip() for s in selectors.split(",")]:
            assert "border" not in body, body
