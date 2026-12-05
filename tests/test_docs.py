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
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
README_JA = ROOT / "docs" / "README-ja.md"
DOCUMENTS = [
    "README.md",
    "docs/README-ja.md",
    "docs/architecture.md",
    "docs/discrete-diffusion.md",
]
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


@pytest.mark.parametrize("name", DOCUMENTS)
def test_documented_examples_run(name: str) -> None:
    text = _read(name)
    blocks = PYTHON_BLOCK.findall(text)
    assert blocks or PLANNED_BLOCK.search(text), f"{name} has no python examples"
    namespace: dict[str, object] = {}
    for block in blocks:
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


def _documents() -> list[Path]:
    """Every Markdown document of the repository except the released notes,
    whose links are absolute URLs pinned to their tags (docs/releases/README.md)
    and stay as they were released."""
    released = re.compile(r"v\d+\.\d+\.\d+\.md")
    return [
        path
        for path in sorted(ROOT.rglob("*.md"))
        if not any(part.startswith(".") for part in path.relative_to(ROOT).parts)
        and not (path.parent.name == "releases" and released.fullmatch(path.name))
    ]


@pytest.mark.parametrize(
    "path", _documents(), ids=lambda path: str(path.relative_to(ROOT))
)
def test_document_relative_links_resolve(path: Path) -> None:
    targets = LINK_TARGET.findall(_prose(path.read_text(encoding="utf-8")))
    relative = [t for t in targets if not re.match(r"[a-z]+:|#", t)]
    missing = [t for t in relative if not (path.parent / t.split("#")[0]).exists()]
    assert not missing, f"{path.relative_to(ROOT)} links to missing files: {missing}"


def test_detailed_records_are_not_cited_as_repository_files() -> None:
    # The detailed validation records (the former results directory under
    # docs/) are kept by the maintainers; the repository keeps the summary in
    # docs/validation.md. Released notes keep their tag-pinned links, and
    # CLAUDE.md, the repository owner's instructions, changes only as they decide.
    removed = "docs/" + "results"
    assert not (ROOT / removed).exists()
    citing = [
        str(path.relative_to(ROOT))
        for path in [
            *_documents(),
            *sorted(ROOT.glob("experiments/**/*")),
            *sorted(ROOT.glob("src/**/*.py")),
            *sorted(ROOT.glob("tests/**/*.py")),
        ]
        if path.is_file()
        and path != ROOT / "CLAUDE.md"
        and path.suffix in {".md", ".py", ".json"}
        and removed in path.read_text(encoding="utf-8")
    ]
    assert not citing, f"files citing {removed}: {citing}"
