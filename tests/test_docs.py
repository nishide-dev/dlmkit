"""The code examples in the documentation run against the implementation, and
the English README and its Japanese version stay in step.

A block fenced as ``python`` runs; the blocks of one document run in order in
one namespace, like a notebook. A block fenced as ``python planned`` shows an
API that is not implemented yet: it is compiled (so its syntax stays valid)
and then reported as skipped, so that every planned example is visible in the
test summary until it is implemented and its fence becomes ``python``. A
block fenced as ``python downloads`` shows an implemented API that needs files
the tests do not have (published weights from the Hub): it is compiled and
reported as skipped. A block fenced as ``python extra=<name>`` needs the
libraries of ``tests/extras/<name>``: it is compiled here, and the tests of
that directory run the blocks of each document in order in one namespace
(:func:`run_extra_examples`), so that the guard of the extras' tests covers
them.
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
README_JA = ROOT / "docs" / "README-ja.md"
RELEASE_NOTE = re.compile(r"docs/releases/(v\d+\.\d+\.\d+|unreleased)\.md")


def _example_documents() -> list[str]:
    """The documents whose code examples are tested: the README and every
    Markdown file under docs/ except the release notes, which describe a
    release as it was and are not kept in step with the implementation. They
    are found rather than listed, so that the examples of a new page are tested
    without anyone remembering to add the page here."""
    found = (
        path.relative_to(ROOT).as_posix() for path in (ROOT / "docs").rglob("*.md")
    )
    return ["README.md", *sorted(n for n in found if not RELEASE_NOTE.fullmatch(n))]


DOCUMENTS = _example_documents()
# Documents that must keep at least one running example, and a lower bound on
# the running blocks of all documents: with the documents found rather than
# listed, examples lost to a moved file or a mistyped fence would otherwise go
# unnoticed. Lower the bound only when examples are removed on purpose.
DOCUMENTS_WITH_EXAMPLES = [
    "README.md",
    "docs/README-ja.md",
    "docs/index.md",
    "docs/architecture.md",
    "docs/discrete-diffusion.md",
]
MINIMUM_RUNNING_BLOCKS = 23
PYTHON_BLOCK = re.compile(r"^```python\n(.*?)^```$", re.MULTILINE | re.DOTALL)
PLANNED_BLOCK = re.compile(r"^```python planned\n(.*?)^```$", re.MULTILINE | re.DOTALL)
DOWNLOAD_BLOCK = re.compile(
    r"^```python downloads\n(.*?)^```$", re.MULTILINE | re.DOTALL
)
EXTRA_BLOCK = re.compile(
    r"^```python extra=([a-z]+)\n(.*?)^```$", re.MULTILINE | re.DOTALL
)
EXTRAS = sorted(p.name for p in (ROOT / "tests" / "extras").iterdir() if p.is_dir())
FENCED_BLOCK = re.compile(r"^```[^\n]*\n.*?^```$", re.MULTILINE | re.DOTALL)
HEADING = re.compile(r"^(#{1,6}) (.*)$", re.MULTILINE)
LINK_TARGET = re.compile(r"\]\(([^)\s]+)\)")

# The READMEs' sections, in order: (level, English heading, Japanese heading).
# A section added, removed or moved in only one of the two files fails.
README_SECTIONS = [
    ("#", "DLMKit", "DLMKit"),
    ("##", "Status", "現在の状態"),
    ("##", "Installation", "インストール"),
    ("##", "Quick start", "使い方の例"),
    ("##", "Supported versions and validation", "対応する版と検証"),
    ("##", "Limitations", "制限"),
    ("##", "Documentation", "文書"),
    ("##", "Development", "開発"),
    ("##", "License", "ライセンス"),
]


def _read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def _prose(text: str) -> str:
    """``text`` without its fenced code blocks, whose lines may start with #."""
    return FENCED_BLOCK.sub("", text)


def _planned() -> list[tuple[str, int, str]]:
    return [
        (name, index, block)
        for name in DOCUMENTS
        for index, block in enumerate(PLANNED_BLOCK.findall(_read(name)))
    ]


def test_example_documents_are_found() -> None:
    assert DOCUMENTS[0] == "README.md"
    assert set(DOCUMENTS_WITH_EXAMPLES) <= set(DOCUMENTS)
    assert not [name for name in DOCUMENTS if RELEASE_NOTE.fullmatch(name)]


def test_documents_keep_their_examples() -> None:
    without = [
        name for name in DOCUMENTS_WITH_EXAMPLES if not PYTHON_BLOCK.search(_read(name))
    ]
    assert not without, f"documents without running examples: {without}"
    running = sum(len(PYTHON_BLOCK.findall(_read(name))) for name in DOCUMENTS)
    assert running >= MINIMUM_RUNNING_BLOCKS, running


@pytest.mark.parametrize("name", DOCUMENTS)
def test_documented_examples_run(name: str) -> None:
    namespace: dict[str, object] = {}
    for block in PYTHON_BLOCK.findall(_read(name)):
        exec(compile(block, f"{name} example", "exec"), namespace)


@pytest.mark.parametrize(
    ("name", "index", "block"),
    _planned(),
    ids=[f"{name}-{index}" for name, index, _ in _planned()],
)
def test_planned_examples_are_valid_python(name: str, index: int, block: str) -> None:
    compile(block, f"{name} planned example {index}", "exec")
    pytest.skip(f"{name}: planned example {index} shows an API not implemented yet")


def _downloading() -> list[tuple[str, int, str]]:
    return [
        (name, index, block)
        for name in DOCUMENTS
        for index, block in enumerate(DOWNLOAD_BLOCK.findall(_read(name)))
    ]


@pytest.mark.parametrize(
    ("name", "index", "block"),
    _downloading(),
    ids=[f"{name}-{index}" for name, index, _ in _downloading()],
)
def test_downloading_examples_are_valid_python(
    name: str, index: int, block: str
) -> None:
    compile(block, f"{name} downloading example {index}", "exec")
    pytest.skip(f"{name}: example {index} needs published weights from the Hub")


def test_every_python_block_is_runnable_or_planned() -> None:
    # A typo in the fence (``python plan``, ``py``) would hide a block.
    allowed = {"python", "python planned", "python downloads"}
    allowed |= {f"python extra={extra}" for extra in EXTRAS}
    for name in DOCUMENTS:
        fences = re.findall(r"^```(py\S*.*)$", _read(name), re.MULTILINE)
        assert set(fences) <= allowed, (name, fences)


@pytest.mark.parametrize("name", DOCUMENTS)
def test_examples_of_extras_are_valid_python(name: str) -> None:
    for index, (_, block) in enumerate(EXTRA_BLOCK.findall(_read(name))):
        compile(block, f"{name} example of an extra {index}", "exec")


def run_extra_examples(extra: str) -> int:
    """Run the blocks fenced ``python extra=<extra>`` of every document, in
    order, one namespace per document; return how many ran."""
    count = 0
    for name in DOCUMENTS:
        namespace: dict[str, object] = {}
        for block_extra, block in EXTRA_BLOCK.findall(_read(name)):
            if block_extra == extra:
                exec(compile(block, f"{name} example ({extra})", "exec"), namespace)
                count += 1
    return count


@pytest.mark.parametrize(
    ("path", "column"), [(README, 1), (README_JA, 2)], ids=["en", "ja"]
)
def test_readme_sections(path: Path, column: int) -> None:
    headings = HEADING.findall(_prose(path.read_text(encoding="utf-8")))
    assert headings == [(row[0], row[column]) for row in README_SECTIONS]


def test_readmes_have_identical_code() -> None:
    # Code, including its comments, is identical: comments stay in English.
    english = FENCED_BLOCK.findall(README.read_text(encoding="utf-8"))
    assert english
    assert english == FENCED_BLOCK.findall(README_JA.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("path", "other"),
    [(README, "docs/README-ja.md"), (README_JA, "../README.md")],
    ids=["README.md", "README-ja.md"],
)
def test_readmes_link_to_each_other_first(path: Path, other: str) -> None:
    first_link = LINK_TARGET.search(path.read_text(encoding="utf-8"))
    assert first_link is not None
    assert first_link.group(1) == other


@pytest.mark.parametrize("path", [README, README_JA], ids=lambda path: path.name)
def test_readme_relative_links_resolve(path: Path) -> None:
    targets = LINK_TARGET.findall(_prose(path.read_text(encoding="utf-8")))
    relative = [t for t in targets if not re.match(r"[a-z]+:|#", t)]
    assert relative
    missing = [t for t in relative if not (path.parent / t.split("#")[0]).exists()]
    assert not missing, f"{path.name} links to missing files: {missing}"


def _tracked() -> list[str]:
    """The tracked files (empty when git or the work tree is unavailable), so
    that git-ignored files such as run outputs never become test inputs."""
    if shutil.which("git") is None:
        return []
    listing = subprocess.run(
        ["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True
    )
    if listing.returncode != 0:
        return []
    return [path for path in listing.stdout.split("\0") if path]


TRACKED = _tracked()
RELEASED_NOTE = re.compile(r"docs/releases/v\d+\.\d+\.\d+\.md")
# Tag-pinned references to this repository (URLs and git's <tag>:<path>):
# they open a file as it was at a release.
PINNED_URL = re.compile(
    r"https://github\.com/nishide-dev/dlmkit/blob/v\d+\.\d+\.\d+/[^)\s>`]*"
    r"|\bv\d+\.\d+\.\d+:[^)\s>`]*"
)


def _documents() -> list[Path]:
    """Every tracked Markdown document except the released notes, whose links
    are absolute URLs pinned to their tags (docs/releases/README.md) and stay as
    they were released."""
    return [
        ROOT / path
        for path in TRACKED
        if path.endswith(".md") and not RELEASED_NOTE.fullmatch(path)
    ]


def test_tracked_documents_are_found() -> None:
    if not TRACKED:
        pytest.skip("git is not available, so the tracked documents are unknown")
    names = {str(path.relative_to(ROOT)) for path in _documents()}
    assert {"README.md", "CLAUDE.md", "docs/validation.md"} <= names


def _slug(heading: str) -> str:
    """The anchor GitHub gives a heading: the text without markup, lower case,
    without characters other than letters, digits, spaces, hyphens and
    underscores, spaces made hyphens."""
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading)
    text = text.replace("`", "").strip().lower()
    return re.sub(r"[^\w\- ]", "", text).replace(" ", "-")


def _anchors(path: Path) -> set[str]:
    """The anchors of a document's headings (repeated ones numbered)."""
    seen: dict[str, int] = {}
    anchors = set()
    for _, heading in HEADING.findall(_prose(path.read_text(encoding="utf-8"))):
        slug = _slug(heading)
        count = seen.get(slug, 0)
        anchors.add(slug if count == 0 else f"{slug}-{count}")
        seen[slug] = count + 1
    return anchors


@pytest.mark.parametrize(
    "path", _documents(), ids=lambda path: str(path.relative_to(ROOT))
)
def test_document_relative_links_resolve(path: Path) -> None:
    targets = LINK_TARGET.findall(_prose(path.read_text(encoding="utf-8")))
    broken = []
    for target in targets:
        if re.match(r"[a-z]+:", target):
            continue
        file, _, fragment = target.partition("#")
        linked = path if not file else (path.parent / file)
        missing_anchor = (
            linked.exists()
            and bool(fragment)
            and linked.suffix == ".md"
            and fragment not in _anchors(linked)
        )
        if not linked.exists() or missing_anchor:
            broken.append(target)
    assert not broken, f"{path.relative_to(ROOT)} has broken links: {broken}"


def test_slug_follows_github() -> None:
    assert _slug("QLoRA fine-tuning of LLaDA-8B-Instruct") == (
        "qlora-fine-tuning-of-llada-8b-instruct"
    )
    assert _slug("5. Ports of published models") == "5-ports-of-published-models"
    assert _slug("対応する版と検証") == "対応する版と検証"
    assert _slug("The `swap` method, and [links](x.md)") == "the-swap-method-and-links"


def test_detailed_records_are_not_cited_as_repository_files() -> None:
    # The detailed validation records (the former results directory under
    # docs/) are kept by the maintainers; the repository keeps the summary in
    # docs/validation.md. Links pinned to a release tag open the records as
    # they were at that release and are allowed; released notes are not
    # checked.
    if not TRACKED:
        pytest.skip("git is not available, so the tracked files are unknown")
    removed = "docs/" + "results"
    assert not (ROOT / removed).exists()
    citing = [
        path
        for path in TRACKED
        if not RELEASED_NOTE.fullmatch(path)
        and path.endswith((".md", ".py", ".json", ".toml", ".yml", ".sh"))
        and (ROOT / path).is_file()
        and removed in PINNED_URL.sub("", (ROOT / path).read_text(encoding="utf-8"))
    ]
    assert not citing, f"files citing {removed}: {citing}"
