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
that directory run the blocks of each document in order in one namespace,
after the document's earlier ``python`` blocks (:func:`run_extra_examples`),
so that the guard of the extras' tests covers them.
"""

import importlib
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pytest

import dlmkit.methods
from tests.support.auto_registry import restored_auto_registry

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
README_JA = ROOT / "docs" / "README-ja.md"
RELEASE_NOTE = re.compile(r"docs/releases/(v\d+\.\d+\.\d+|unreleased)\.md")
# The documents that readers start from: each keeps at least one running
# example.
ENTRY_POINTS = ["README.md", "docs/README-ja.md", "docs/index.md"]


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


def _regular_files(root: Path, names: list[str]) -> list[str]:
    """The names that are regular files under ``root`` reached without a
    symbolic link (in the file or in any directory above it, up to ``root``);
    files deleted from the work tree are left out."""
    resolved = root.resolve()
    return [
        name
        for name in names
        if (resolved / name).is_file()
        and (resolved / name).resolve() == resolved / name
    ]


def _candidates(root: Path, tracked: list[str]) -> list[str]:
    """The files that may hold examples: the tracked files, so that untracked
    or generated files never run as examples."""
    # Without a list of tracked files (no git, or not a work tree) only the
    # fixed entry points run, so that nothing unknown on disk becomes test input.
    return _regular_files(root, tracked if tracked else ENTRY_POINTS)


def example_documents(names: list[str]) -> list[str]:
    """The documents among ``names`` (paths relative to the repository root)
    whose code examples are tested: the README first, then every Markdown file
    under docs/ in path order, except the release notes, which describe a
    release as it was and are not kept in step with the implementation."""
    found = sorted(
        name
        for name in names
        if name.startswith("docs/")
        and name.endswith(".md")
        and not RELEASE_NOTE.fullmatch(name)
    )
    return (["README.md"] if "README.md" in names else []) + found


# Found rather than listed, so that the examples of a new page are tested
# without anyone remembering to add the page here.
DOCUMENTS = example_documents(_candidates(ROOT, TRACKED))
PYTHON_BLOCK = re.compile(r"^```python\n(.*?)^```$", re.MULTILINE | re.DOTALL)
PLANNED_BLOCK = re.compile(r"^```python planned\n(.*?)^```$", re.MULTILINE | re.DOTALL)
DOWNLOAD_BLOCK = re.compile(
    r"^```python downloads\n(.*?)^```$", re.MULTILINE | re.DOTALL
)
EXTRA_BLOCK = re.compile(
    r"^```python extra=([a-z]+)\n(.*?)^```$", re.MULTILINE | re.DOTALL
)
# A block that runs: ``python`` (an empty group) or ``python extra=<name>``.
RUNNABLE_BLOCK = re.compile(
    r"^```python(?: extra=([a-z]+))?\n(.*?)^```$", re.MULTILINE | re.DOTALL
)
EXTRAS = sorted(p.name for p in (ROOT / "tests" / "extras").iterdir() if p.is_dir())
FENCED_BLOCK = re.compile(r"^```[^\n]*\n.*?^```$", re.MULTILINE | re.DOTALL)
HEADING = re.compile(r"^(#{1,6}) (.*)$", re.MULTILINE)
LINK_TARGET = re.compile(r"\]\(([^)\s]+)\)")

# The READMEs' sections, in order: (level, English heading, Japanese heading).
# A section added, removed or moved in only one of the two files fails.
README_SECTIONS = [
    ("##", "Highlights", "特徴"),
    ("##", "Installation", "インストール"),
    ("##", "Quick start", "クイックスタート"),
    ("##", "Documentation", "ドキュメント"),
    ("##", "Supported versions", "対応バージョン"),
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


def test_example_documents_are_selected() -> None:
    names = [
        "CLAUDE.md",
        "docs/releases/README.md",
        "docs/releases/unreleased.md",
        "docs/releases/v0.1.0.md",
        "docs/b.md",
        "docs/a/page.md",
        "docs/style.css",
        "examples/README.md",
        "README.md",
    ]
    assert example_documents(names) == [
        "README.md",
        "docs/a/page.md",
        "docs/b.md",
        "docs/releases/README.md",
    ]


def test_only_regular_listed_files_are_candidates(tmp_path: Path) -> None:
    (tmp_path / "docs").mkdir()
    for name in ("listed.md", "untracked.md"):
        (tmp_path / "docs" / name).write_text("text", encoding="utf-8")
    (tmp_path / "docs" / "link.md").symlink_to(tmp_path / "docs" / "listed.md")
    (tmp_path / "docs" / "linked").symlink_to(tmp_path / "docs")
    listed = [
        "docs/listed.md",
        "docs/link.md",
        "docs/linked/listed.md",
        "docs/deleted.md",
    ]
    assert _candidates(tmp_path, listed) == ["docs/listed.md"]


def test_without_tracked_files_only_entry_points_are_candidates(
    tmp_path: Path,
) -> None:
    (tmp_path / "docs").mkdir()
    for name in [*ENTRY_POINTS, "docs/other.md"]:
        (tmp_path / name).write_text("text", encoding="utf-8")
    assert example_documents(_candidates(tmp_path, [])) == [
        "README.md",
        "docs/README-ja.md",
        "docs/index.md",
    ]


def test_blocks_are_told_apart() -> None:
    text = (
        "```python\nrun()\n```\n"
        "```python planned\nplanned()\n```\n"
        "```python downloads\ndownload()\n```\n"
        "```python extra=peft\nadapt()\n```\n"
        "```text\nshown()\n```\n"
    )
    assert PYTHON_BLOCK.findall(text) == ["run()\n"]
    assert PLANNED_BLOCK.findall(text) == ["planned()\n"]
    assert DOWNLOAD_BLOCK.findall(text) == ["download()\n"]
    assert EXTRA_BLOCK.findall(text) == [("peft", "adapt()\n")]


def test_entry_points_keep_their_examples() -> None:
    missing = [name for name in ENTRY_POINTS if name not in DOCUMENTS]
    assert not missing, (
        f"{missing} are not found as documents; if an entry point moved, update"
        " ENTRY_POINTS"
    )
    without = [n for n in ENTRY_POINTS if not PYTHON_BLOCK.search(_read(n))]
    assert not without, (
        f"{without} have no running python example; readers start from these"
        " documents, so keep one there"
    )
    assert sum(len(PYTHON_BLOCK.findall(_read(name))) for name in DOCUMENTS) > 0


def run_blocks(blocks: list[tuple[str, str]]) -> None:
    """Run the ``(label, code)`` blocks of one document in order in one
    namespace, restoring the Auto classes' registrations afterwards: a
    document may register its own classes, and the
    registration tables are process-wide, shared with the later documents
    and tests of the same worker.

    DLMKit's models are imported first: ``import dlmkit.models`` registers
    its classes once per process, and a registration made inside the
    restored region would be undone after the first document that imports
    them, for the rest of the process."""
    importlib.import_module("dlmkit.models")
    namespace: dict[str, object] = {}
    with restored_auto_registry():
        for label, block in blocks:
            exec(compile(block, label, "exec"), namespace)


def run_document_examples(name: str, text: str) -> None:
    """Run the blocks fenced ``python`` of the document ``name`` (``text``)."""
    run_blocks([(f"{name} example", block) for block in PYTHON_BLOCK.findall(text)])


@pytest.mark.parametrize("name", DOCUMENTS)
def test_documented_examples_run(name: str) -> None:
    run_document_examples(name, _read(name))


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


def extra_examples(text: str, extra: str) -> list[tuple[bool, str]]:
    """The blocks of one document that the tests of ``extra`` run, in order:
    its blocks fenced ``python`` and ``python extra=<extra>`` up to the last
    of the latter (none when it has none), each with whether it is one of
    the latter. So a block of an extra builds on the document's earlier
    blocks, as a notebook cell does."""
    blocks = [
        (block_extra == extra, block)
        for block_extra, block in RUNNABLE_BLOCK.findall(text)
        if block_extra in ("", extra)
    ]
    last = max((i for i, (own, _) in enumerate(blocks) if own), default=-1)
    return blocks[: last + 1]


def test_an_extra_runs_the_earlier_blocks_of_its_document() -> None:
    text = (
        "```python\nfirst()\n```\n"
        "```python extra=peft\nadapt()\n```\n"
        "```python extra=lightning\nfit()\n```\n"
        "```python\nsecond()\n```\n"
        "```python extra=peft\nmerge()\n```\n"
        "```python\nafter()\n```\n"
    )
    assert extra_examples(text, "peft") == [
        (False, "first()\n"),
        (True, "adapt()\n"),
        (False, "second()\n"),
        (True, "merge()\n"),
    ]
    assert extra_examples(text, "datasets") == []


def run_extra_examples(extra: str) -> int:
    """Run, for every document with blocks fenced ``python extra=<extra>``,
    those blocks and the document's earlier ``python`` blocks
    (:func:`extra_examples`), in order, one namespace per document; return
    how many blocks of the extra ran."""
    return sum(run_extra_document(name, _read(name), extra) for name in DOCUMENTS)


def run_extra_document(name: str, text: str, extra: str) -> int:
    """Run the blocks of the document ``name`` (``text``) that the tests of
    ``extra`` run (:func:`extra_examples`); return how many blocks of the
    extra ran."""
    blocks = extra_examples(text, extra)
    run_blocks(
        [
            (f"{name} example ({extra})" if own else f"{name} example", block)
            for own, block in blocks
        ]
    )
    return sum(own for own, _ in blocks)


# A document that registers classes with the Auto classes, in a block that
# every run takes and in a block of an extra.
REGISTERING_DOCUMENT = (
    "```python\n"
    "from transformers import AutoConfig, PreTrainedConfig\n"
    "class ProbeConfig(PreTrainedConfig):\n"
    "    model_type = 'documented_probe'\n"
    "AutoConfig.register('documented_probe', ProbeConfig)\n"
    "```\n"
    "```python extra=lightning\n"
    "class OtherConfig(PreTrainedConfig):\n"
    "    model_type = 'documented_probe_of_extra'\n"
    "AutoConfig.register('documented_probe_of_extra', OtherConfig)\n"
    "```\n"
)


def _probes_registered() -> bool:
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING

    return any(name.startswith("documented_probe") for name in CONFIG_MAPPING)


# Run in a new process, where DLMKit's models are first imported by the
# document: their registrations, made when dlmkit.models is imported, belong
# to the process and must outlive the document's run.
IMPORTING_RUN = """
from transformers import AutoConfig

from tests.test_docs import run_document_examples

run_document_examples("importing.md", "```python\\nimport dlmkit.models\\n```\\n")
assert type(AutoConfig.for_model("mdlm")).__name__ == "MDLMConfig"
"""


def test_the_registrations_of_importing_dlmkit_outlive_a_document() -> None:
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    run = subprocess.run(
        [sys.executable, "-c", IMPORTING_RUN],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
    )
    assert run.returncode == 0, run.stderr


@pytest.mark.parametrize("runner", ["python", "extra"])
def test_a_documents_registration_does_not_reach_later_documents(runner: str) -> None:
    # The documents of a worker run in one process, and the Auto classes'
    # tables are process-wide: each document's run restores them, so that a
    # registration in one document reaches no later document or test.
    assert not _probes_registered()
    # The outer restore removes a leaked registration from this worker.
    with restored_auto_registry():
        if runner == "python":
            run_document_examples("registering.md", REGISTERING_DOCUMENT)
        else:
            assert (
                run_extra_document("registering.md", REGISTERING_DOCUMENT, "lightning")
                == 1
            )
        assert not _probes_registered()


@pytest.mark.parametrize(
    ("path", "column"), [(README, 1), (README_JA, 2)], ids=["en", "ja"]
)
def test_readme_sections(path: Path, column: int) -> None:
    headings = HEADING.findall(_prose(path.read_text(encoding="utf-8")))
    # The title is the logo; test_readmes_start_with_the_logo checks it.
    assert headings == [(row[0], row[column]) for row in README_SECTIONS]


def test_readmes_have_identical_code() -> None:
    # Code, including its comments, is identical: comments stay in English.
    english = FENCED_BLOCK.findall(README.read_text(encoding="utf-8"))
    assert english
    assert english == FENCED_BLOCK.findall(README_JA.read_text(encoding="utf-8"))


def _readme_header(path: Path) -> str:
    """The centred block at the start of a README."""
    text = path.read_text(encoding="utf-8")
    assert text.startswith('<div align="center">\n\n')
    return text.partition("\n</div>\n")[0]


@pytest.mark.parametrize("path", [README, README_JA], ids=lambda path: path.name)
def test_readmes_start_with_the_logo(path: Path) -> None:
    # The logo is the title, so its alternative text is the title where the
    # image does not load. Plain images with relative paths: a <source> of a
    # <picture> is not shown by every renderer of the README. One file holds
    # both schemes.
    text = path.read_text(encoding="utf-8")
    assert "<picture" not in text
    assert "srcset" not in text
    titles = re.findall(r"<h1.*", text)
    assert len(titles) == 1
    logo = re.fullmatch(
        r'<h1 align="center"><img src="([^"]+)" alt="DLMKit" width="495"></h1>',
        titles[0],
    )
    assert logo is not None
    assert _readme_header(path).split("\n")[2] == titles[0]
    picture = (path.parent / logo.group(1)).resolve()
    assert picture == ROOT / "docs" / "assets" / "logo" / "wordmark.svg"


def test_the_headers_of_the_readmes_are_the_same() -> None:
    # The same links, in the same order, and the same images; only the last
    # of the links in words differs, which leads to the other README.
    links, images = [], []
    for path in (README, README_JA):
        header = _readme_header(path)
        targets = LINK_TARGET.findall(header)
        links.append(
            [
                target
                if re.match(r"https:|#", target)
                else str((path.parent / target).resolve().relative_to(ROOT))
                for target in targets
            ]
        )
        found = re.findall(r'<img src="([^"]+)"( alt="[^"]*" width=[^>]+)>', header)
        assert len(found) == header.count("<img")
        assert all((path.parent / source).is_file() for source, _ in found)
        images.append(
            [
                ((path.parent / source).resolve().relative_to(ROOT), attributes)
                for source, attributes in found
            ]
        )
    assert images[0] == images[1]
    # Where each link leads. The first is the site of the documentation.
    assert [link for link in links[0] if not link.startswith("#")] == [
        "https://nishide-dev.github.io/dlmkit/",
        "docs/index.md",
        "docs/models/index.md",
        "docs/validation/overview.md",
        "docs/README-ja.md",
        "LICENSE",
        "docs/releases/README.md",
    ]
    assert links[0][4] == "docs/README-ja.md"
    assert links[1][4] == "README.md"
    # The badges on Python and the libraries lead to a section, whose heading
    # is in the README's own language.
    for column, targets in enumerate(links, start=1):
        section = next(row for row in README_SECTIONS if row[1] == "Supported versions")
        assert targets.count(f"#{_slug(section[column])}") == 2
    assert [
        link
        for link in links[0]
        if not link.startswith("#") and "README-ja" not in link
    ] == [link for link in links[1] if not link.startswith("#") and link != "README.md"]


@pytest.mark.parametrize(
    ("path", "docs", "root", "column", "other"),
    [
        (README, "docs/", "", 1, "docs/README-ja.md"),
        (README_JA, "", "../", 2, "../README.md"),
    ],
    ids=["en", "ja"],
)
def test_the_header_of_a_readme_leads_where_it_is_meant_to(
    path: Path, docs: str, root: str, column: int, other: str
) -> None:
    # Written out for each file as it stands there, so that the two cannot
    # change together to a wrong target. A badge is named by its picture: a
    # target that moves to another badge fails, which a list of the targets
    # alone does not show.
    header = _readme_header(path)
    section = next(row for row in README_SECTIONS if row[1] == "Supported versions")
    versions = f"#{_slug(section[column])}"
    words = re.findall(r"\[([^\]<]+)\]\(([^)]+)\)", header)
    assert [target for _, target in words] == [
        "https://nishide-dev.github.io/dlmkit/",
        f"{docs}index.md",
        f"{docs}models/index.md",
        f"{docs}validation/overview.md",
        other,
    ]
    # With the order above, what each link is called. The Japanese names are
    # not written here, so only the one in English is compared there.
    names = [name for name, _ in words]
    if path == README:
        assert names[:4] == ["Documentation", "Get started", "Models", "Validation"]
    else:
        assert names[4] == "English"
    assert re.findall(r'\[<img src="([^"]+)"[^>]*>\]\(([^)]+)\)', header) == [
        (f"{docs}assets/readme/python.svg", versions),
        (f"{docs}assets/readme/built-on.svg", versions),
        (f"{docs}assets/readme/license.svg", f"{root}LICENSE"),
        (f"{docs}assets/readme/status.svg", f"{docs}releases/README.md"),
    ]
    # The pictures that are no links: the logo and the band.
    assert re.findall(r'(?<!\[)<img src="([^"]+)"', header) == [
        f"{docs}assets/logo/wordmark.svg",
        f"{docs}assets/readme/band.svg",
    ]


def test_the_badges_of_the_readme_state_what_the_package_declares() -> None:
    with (ROOT / "pyproject.toml").open("rb") as file:
        project = tomllib.load(file)["project"]
    badges = dict(re.findall(r'alt="([^":]+): ([^"]+)"', _readme_header(README)))
    assert badges.keys() == {"Python", "Built on", "License", "Status"}
    assert project["requires-python"] == f">={badges['Python'].removesuffix('+')}"
    assert badges["License"] == project["license"]
    status = next(c for c in project["classifiers"] if c.startswith("Development"))
    assert status.lower().endswith(f"- {badges['Status']}")
    required = {re.split(r"[^\w-]", name)[0] for name in project["dependencies"]}
    assert badges["Built on"] == "PyTorch + transformers"
    assert {"torch", "transformers"} <= required


@pytest.mark.parametrize("path", [README, README_JA], ids=lambda path: path.name)
def test_readme_relative_links_resolve(path: Path) -> None:
    targets = LINK_TARGET.findall(_prose(path.read_text(encoding="utf-8")))
    relative = [t for t in targets if not re.match(r"[a-z]+:|#", t)]
    assert relative
    missing = [t for t in relative if not (path.parent / t.split("#")[0]).exists()]
    assert not missing, f"{path.name} links to missing files: {missing}"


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
    assert {"README.md", "CLAUDE.md", "docs/validation/overview.md"} <= names


def _slug(heading: str) -> str:
    """The anchor GitHub gives a heading: the text without markup, lower case,
    without characters other than letters, digits, spaces, hyphens and
    underscores, spaces made hyphens."""
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", heading)
    text = text.replace("`", "").strip().lower()
    return re.sub(r"[^\w\- ]", "", text).replace(" ", "-")


def test_the_tables_of_the_presets_are_the_code() -> None:
    """Every function of ``dlmkit.methods`` is in a table of its page once,
    with the names, the kinds and the defaults of its parameters."""
    text = (ROOT / "docs/concepts/methods.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| `(\w+)(\(.*?\))` \|", text, re.MULTILINE)
    coded = []
    for name in dlmkit.methods.__all__:
        function = getattr(dlmkit.methods, name)
        if not inspect.isfunction(function):
            continue
        signature = inspect.signature(function)
        parameters = [
            parameter.replace(annotation=inspect.Parameter.empty)
            for parameter in signature.parameters.values()
        ]
        bare = signature.replace(
            parameters=parameters, return_annotation=inspect.Signature.empty
        )
        coded.append((name, str(bare).replace("'", '"')))
    assert sorted(rows) == sorted(coded)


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
    # the pages under docs/validation/. Links pinned to a release tag open the
    # records as they were at that release and are allowed; released notes are
    # not checked.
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


LOADING_PAGE = ROOT / "docs" / "models" / "loading.md"


CHECKPOINT_COLUMNS = (
    "Name",
    "Repository",
    "Pinned revision",
    "Loaded with",
    "Model",
    "Method",
    "Sampler",
    "`generate`",
    "Status",
)
STATUS_CELL = re.compile(r"\[([^\[\]]+)\]\(\.\./([^()\s]+)\)")


def _checkpoint_rows(text: str) -> list[tuple[str, ...]]:
    """The rows of the table under "Known checkpoints" in the text of the
    loading page, with the code quotes removed. No cell holds an escaped pipe,
    and none but the last a link: a line with one is refused, not split
    wrongly. The last cell is one link and nothing else, and gives two values:
    its text and its target, relative to ``docs``."""
    section = text.split("### Known checkpoints", 1)[1].split("\n#", 1)[0]
    lines = [line for line in section.splitlines() if line.startswith("|")]
    header, separator, *rows = lines
    assert header == f"| {' | '.join(CHECKPOINT_COLUMNS)} |"
    columns = len(CHECKPOINT_COLUMNS)
    assert re.fullmatch(rf"\|(?: *:?-+:? *\|){{{columns}}}", separator), (
        f"not the separator of {columns} columns: {separator}"
    )
    parsed = []
    for line in rows:
        assert "\\|" not in line, f"an escaped pipe is not read in this table: {line}"
        assert line.endswith("|"), f"the row does not end with a pipe: {line}"
        cells = line[1:-1].split("|")
        assert len(cells) == columns, f"{len(cells)} cells, not {columns}: {line}"
        *values, status = (cell.strip() for cell in cells)
        assert not any("](" in value for value in values), (
            f"a link is read in the last column only: {line}"
        )
        linked = STATUS_CELL.fullmatch(status)
        assert linked, f"the status is not one link to its evidence: {line}"
        parsed.append((*(value.strip("`") for value in values), *linked.groups()))
    return parsed


def test_the_table_of_published_checkpoints_is_the_data() -> None:
    from tests.support.published_checkpoints import (
        CHECKPOINTS,
        written,
        written_generate,
    )

    expected = [
        (
            row["name"],
            row["repository"],
            row["revision"],
            row["loaded_with"],
            row["model"],
            written(row["method"]),
            written(row["sampler"]),
            written_generate(row),
            row["status"],
            row["evidence"],
        )
        for row in CHECKPOINTS
    ]
    assert _checkpoint_rows(LOADING_PAGE.read_text(encoding="utf-8")) == expected


EVIDENCE_PAGE = "validation/published-ports.md"
STATUSES = ("validated", "loading checked", "not verified")


def _evidence() -> dict[str, tuple[list[str], str, str]]:
    """The evidence sections of the page, by link target: the checkpoints and
    the status that the section's first line names, and the section's text."""
    page = (ROOT / "docs" / EVIDENCE_PAGE).read_text(encoding="utf-8")
    sections = {}
    for section in re.split(r"^#{1,6} ", page, flags=re.MULTILINE)[1:]:
        heading, _, text = section.partition("\n")
        if not heading.startswith("Evidence: "):
            continue
        first = text.strip().splitlines()[0]
        named = re.fullmatch(
            r"Checkpoints: (`[^`]+`(?:, `[^`]+`)*)\. Status: \*\*([^*]+)\*\*\.", first
        )
        assert named, f"{heading}: not the checkpoints and their status: {first}"
        sections[f"{EVIDENCE_PAGE}#{_slug(heading)}"] = (
            re.findall(r"`([^`]+)`", named[1]),
            named[2],
            text,
        )
    return sections


def test_the_records_manifest_of_the_registered_run_agrees_with_its_page() -> None:
    """The form of the manifest, and its commit and counts against the page.
    The records are outside the repository: their digests are not checked."""
    page = ROOT / "docs/validation/registration-0.5.0.md"
    manifest = json.loads(page.with_suffix(".records-manifest.json").read_text())
    assert set(manifest) == {"code_commit", "description", "summary", "files"}
    text = page.read_text(encoding="utf-8")
    results = text.split("\n## The results\n")[1]
    assert re.findall(r"commit `([0-9a-f]{40})`", results) == [manifest["code_commit"]]
    summary = manifest["summary"]
    assert list(summary) == list("ABCDEFGH")
    paths = [file["path"] for file in manifest["files"]]
    assert paths and len(set(paths)) == len(paths)
    assert {path.split("/")[0] for path in paths} == {*"abcdefgh", "setup"}
    for file in manifest["files"]:
        assert set(file) == {"path", "role", "sha256", "size"}
        assert not file["path"].startswith("/") and ".." not in file["path"]
        assert re.fullmatch(r"[0-9a-f]{64}", file["sha256"]) and file["size"] > 0

    counts: dict[str, list[tuple[int, int]]] = {}
    for group, result in re.findall(r"^\| ([A-H]) \|.*\| ([^|]+) \|$", results, re.M):
        found = re.findall(r"(\d+) of (\d+)", result)
        counts.setdefault(group, []).extend((int(a), int(b)) for a, b in found)

    def recorded(entry: dict[str, Any]) -> list[tuple[int, int]]:
        if "passed" in entry:
            assert entry["failed"] == 0 and entry.get("skipped", 0) == 0
            return [(entry["passed"], entry.get("tests", entry.get("judged")))]
        nested = [value for value in entry.values() if isinstance(value, dict)]
        return [pair for value in nested for pair in recorded(value)]

    assert {g: recorded(entry) for g, entry in summary.items()} == counts


def test_the_loading_page_names_the_rows_with_a_file_that_was_not_read() -> None:
    """In the note under the table, apart from the status."""
    from tests.support.published_checkpoints import CHECKPOINTS

    text = LOADING_PAGE.read_text(encoding="utf-8")
    (note,) = re.findall(
        r"^- \*\*Generation configuration not read\.\*\* .*$", text, re.M
    )
    unread = [row for row in CHECKPOINTS if row.get("not_read")]
    assert all(row["not_read"] == ["generation_config.json"] for row in unread)
    names = {row["name"] for row in CHECKPOINTS}
    named = [name for name in re.findall(r"`([^`]+)`", note) if name in names]
    assert named == [row["name"] for row in unread]
    assert all("generation_config.json" not in row.get("files", {}) for row in unread)


def test_every_status_of_a_published_checkpoint_has_its_evidence() -> None:
    """The section a row links to names the row and its status, and names no
    checkpoint that does not link to it. The statuses are those that the two
    pages define."""
    from tests.support.published_checkpoints import CHECKPOINTS

    found = {
        (name, status, target)
        for target, (names, status, _) in _evidence().items()
        for name in names
    }
    assert found == {(r["name"], r["status"], r["evidence"]) for r in CHECKPOINTS}
    assert {row["status"] for row in CHECKPOINTS} == set(STATUSES)
    loading = LOADING_PAGE.read_text(encoding="utf-8")
    evidence = (ROOT / "docs" / EVIDENCE_PAGE).read_text(encoding="utf-8")
    assert tuple(re.findall(r"^  - \*\*(.+?)\*\*: ", loading, re.M)) == STATUSES
    assert tuple(re.findall(r"^\| \*\*(.+?)\*\* \| ", evidence, re.M)) == STATUSES


def _named_tests(text: str) -> list[str]:
    """The tests that a text names in backticks as ``tests/file::test``. Every
    path under ``tests`` that it names must exist and define the test named
    with it; any other form, such as one parametrized case or a helper, is
    refused."""
    tests = []
    for cited in re.findall(r"`(tests/[^`]*)`", text):
        named = re.fullmatch(r"(tests/[^:\s]+)(?:::(test_\w+))?", cited)
        assert named, f"neither a file nor file::test: {cited}"
        file, test = named.groups()
        assert (ROOT / file).is_file(), f"no file {file}"
        if test:
            source = (ROOT / file).read_text(encoding="utf-8")
            assert re.search(rf"^def {test}\(", source, re.M), f"no test {cited}"
            tests.append(cited)
    return tests


def test_the_evidence_names_existing_tests() -> None:
    """Whether a test shows what the section says is not checked."""
    assert any([_named_tests(text) for _, _, text in _evidence().values()])


@pytest.mark.parametrize(
    ("cited", "message"),
    [
        ("tests/test_docs.py::test_x[case]", "neither a file nor file::test"),
        ("tests/test_docs.py::TestX::test_x", "neither a file nor file::test"),
        ("tests/test_docs.py::", "neither a file nor file::test"),
        ("tests/test_docs.py::_named_tests", "neither a file nor file::test"),
        ("tests/test_docs.py::test_x", "no test"),
        ("tests/no_such_file.py::test_x", "no file"),
    ],
)
def test_a_citation_that_is_not_an_existing_test_is_refused(
    cited: str, message: str
) -> None:
    with pytest.raises(AssertionError, match=message):
        _named_tests(f"Shown by `{cited}`.")


STATUS = " [s](../p.md#e) |"


@pytest.mark.parametrize(
    ("separator", "row", "message"),
    [
        ("| a |" + " b |" * 8, None, "not the separator"),
        ("|" + "---|" * 8, None, "not the separator"),
        (None, "| a |" + " b |" * 6 + STATUS, "8 cells, not 9"),
        (None, "| a |" + " b |" * 8 + STATUS, "10 cells, not 9"),
        (None, "| a |" + " b |" * 7 + STATUS[:-1], "does not end with a pipe"),
        (None, "| a \\| a |" + " b |" * 6 + STATUS, "an escaped pipe"),
        (None, "| [a](b) |" + " b |" * 7 + STATUS, "in the last column only"),
        (None, "| a |" + " b |" * 8, "not one link to its evidence"),
        (None, "| a |" + " b |" * 7 + STATUS[:-1] + "x |", "not one link"),
        (None, "| a |" + " b |" * 7 + STATUS[:-1] + STATUS, "not one link"),
        (None, "| a |" + " b |" * 7 + " [s](#e) |", "not one link"),
    ],
)
def test_a_malformed_table_of_checkpoints_is_refused_with_its_line(
    separator: str | None, row: str | None, message: str
) -> None:
    good = "| a |" + " b |" * 7 + STATUS
    lines = [
        f"| {' | '.join(CHECKPOINT_COLUMNS)} |",
        separator or "|" + "---|" * 9,
        row or good,
    ]
    text = "### Known checkpoints\n\n" + "\n".join(lines)
    with pytest.raises(AssertionError, match=message) as raised:
        _checkpoint_rows(text)
    assert str(separator or row) in str(raised.value)


def test_a_status_is_read_with_its_link() -> None:
    lines = [
        f"| {' | '.join(CHECKPOINT_COLUMNS)} |",
        "|" + "---|" * 9,
        "| `a` |" + " b |" * 7 + STATUS,
    ]
    rows = _checkpoint_rows("### Known checkpoints\n\n" + "\n".join(lines))
    assert rows == [("a", *"bbbbbbb", "s", "p.md#e")]
