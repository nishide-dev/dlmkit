"""The distribution's metadata, its claims about Python against what CI tests,
the optional libraries against the extras, and the contents of the wheel."""

import re
import subprocess
import tarfile
import tomllib
import zipfile
from email.parser import Parser
from html.parser import HTMLParser
from pathlib import Path

import pytest
import yaml
from markdown_it import MarkdownIt

import dlmkit
from dlmkit import _optional

ROOT = Path(__file__).resolve().parents[1]
NOTICES = "THIRD_PARTY_NOTICES.md"
CI = ROOT / ".github" / "workflows" / "ci.yml"
RELEASE = ROOT / ".github" / "workflows" / "release.yml"


def _pyproject() -> dict:
    with (ROOT / "pyproject.toml").open("rb") as file:
        return tomllib.load(file)


def _project() -> dict:
    return _pyproject()["project"]


def _name(requirement: str) -> str:
    match = re.match(r"[A-Za-z0-9_.-]+", requirement)
    assert match is not None, requirement
    return match.group().lower().replace("_", "-")


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in version.split("."))


def _tested_pythons() -> set[str]:
    """The Python versions CI checks: the project environment's
    (.python-version) and those the wheel check names with ``--python``."""
    default = (ROOT / ".python-version").read_text().strip()
    named = re.findall(r"check_wheel\.sh --python (\S+)", CI.read_text())
    return {default, *named}


def test_metadata() -> None:
    project = _project()

    # The README is rewritten at the build (tested on the built metadata below).
    assert project["dynamic"] == ["readme"]
    urls = dict(project["urls"])
    assert urls.pop("Documentation") == "https://nishide-dev.github.io/dlmkit/"
    assert set(urls) == {"Repository", "Issues", "Changelog"}
    assert all(
        url.startswith("https://github.com/nishide-dev/dlmkit") for url in urls.values()
    )
    pythons = {
        classifier.rsplit(" :: ", 1)[1]
        for classifier in project["classifiers"]
        if re.fullmatch(r"Programming Language :: Python :: 3\.\d+", classifier)
    }
    assert pythons == _tested_pythons()
    assert project["requires-python"] == f">={min(pythons, key=_version_key)}"


def test_ci_checks_the_lower_bounds() -> None:
    assert re.search(r"check_wheel\.sh --lowest$", CI.read_text(), re.MULTILINE)


def test_ci_runs_the_model_and_method_tests_at_the_lower_bounds() -> None:
    assert re.search(
        r"check_wheel\.sh --lowest --tests --workers \"\$\{TEST_WORKERS\}\"$",
        CI.read_text(),
        re.MULTILINE,
    )


def test_the_extras_of_the_tests_at_the_lower_bounds_each_have_one_lower_bound() -> (
    None
):
    # The wheel check's --lowest --tests installs exactly these bounds too.
    script = (ROOT / "scripts" / "check_wheel.sh").read_text()
    match = re.search(r'^TEST_EXTRAS="([^"]+)"$', script, re.MULTILINE)
    assert match is not None
    extras = _project()["optional-dependencies"]
    for extra in match[1].split(","):
        for requirement in extras[extra]:
            assert re.fullmatch(r"[A-Za-z0-9_.-]+>=[^,;\s]+", requirement), requirement


# The test files left out of the run at the lower bounds, each with its
# reason. torchao is a dependency group, not an extra, and is not installed in
# that run; its declared lowest version (0.18.0) cannot be imported with the
# lowest torch declared (2.7). CI runs the file in its separate torchao step.
#
# The files named test_gate*.py test the harnesses of the comparisons with
# published weights.
# Before loading, each harness compares the installed torch and transformers
# with the versions in uv.lock, and on a difference it loads nothing and gives
# every comparison as `not_run`. The tests replace the references (and the
# versions registered for a generation set) with ones recorded here, not the
# lock file's versions, so those that expect a comparison to be made fail at
# the lower bounds. test_gate_families.py has a second reason: one of its tests
# needs dlmkit imported from the repository's files, not from an installed wheel.
#
# test_published_ddit.py needs the published weights of MDLM and BD3-LM,
# test_published_score_ddit.py those of SEDD, UDLM and Duo, and
# test_published_elf.py those of ELF-B and T5-small, which are not
# distributed: without them their tests skip, and that run fails on a skipped
# test.
NOT_AT_THE_LOWER_BOUNDS = {
    "tests/extras/torchao/test_torchao.py",
    "tests/models/ports/test_gate.py",
    "tests/models/ports/test_gate_diffusion_gemma.py",
    "tests/models/ports/test_gate_diffusion_gemma_cpu.py",
    "tests/models/ports/test_gate_families.py",
    "tests/models/ports/test_gate_gpu.py",
    "tests/models/ports/test_published_ddit.py",
    "tests/models/ports/test_published_elf.py",
    "tests/models/ports/test_published_score_ddit.py",
    # Their extra is not installed in that run.
    "tests/extras/mauve/test_documented_examples.py",
    "tests/extras/mauve/test_mauve.py",
    "tests/extras/mauve/test_remdm_mauve.py",
    # They need published weights, the outputs recorded from them, the records of
    # the registered comparisons or a file of the local Hub cache, which are not
    # in the repository: without them some or all of their tests skip.
    "tests/evaluation/test_golden_metrics.py",
    "tests/models/ports/test_diffusion_gemma_published.py",
    "tests/models/ports/test_diffusion_gemma_validation.py",
    "tests/models/ports/test_published_bd3lm.py",
    "tests/models/ports/test_published_generation.py",
    "tests/models/ports/test_published_nemotron_diffusion.py",
    "tests/models/ports/test_published_nemotron_generation.py",
    "tests/models/ports/test_published_nemotron_objective.py",
    "tests/models/ports/test_published_ports.py",
    "tests/models/test_golden_published.py",
    "tests/models/test_udlm_duo.py",
    "tests/samplers/test_golden_published_samples.py",
    # Both reasons above and below: they need the records of the registered
    # comparisons, and compare with the publishers' outputs bit for bit. The Sigma
    # tool also refuses versions other than those of uv.lock.
    "tests/models/ports/test_flung_8b_validation.py",
    "tests/models/ports/test_sigma_8b_validation.py",
    # It runs the tool that uses these two on the publishers' tiny outputs.
    "tests/models/ports/test_compare_generate.py",
    # They compare bit for bit with outputs recorded from the publishers' code
    # under another torch release; some of these comparisons fail with torch 2.7.
    "tests/models/ports/test_flung.py",
    "tests/models/ports/test_flung_generation.py",
    "tests/models/ports/test_flung_published.py",
    "tests/models/ports/test_nemotron_sigma.py",
    "tests/models/ports/test_nemotron_sigma_generation.py",
    "tests/models/ports/test_nemotron_sigma_published.py",
    # They compare bit for bit a structure passed without a mask with the additive
    # bias, or with outputs pinned under the locked torch release. With torch 2.7
    # `scaled_dot_product_attention` rounds differently when it keeps grouped key
    # and value heads, and eight of these comparisons fail
    # (docs/validation/training.md).
    "tests/models/test_backbone_attention_arguments.py",
    "tests/models/test_structured_attention.py",
}


# The other test files of the directories in LISTED_BY_FILE: they pass at the
# lower bounds, and were left out because what they use of torch, transformers,
# the other required dependencies and the extras is also used by a file that the
# run has, or is only torch's arithmetic. A new file of these directories is
# decided on: it is named in the script, in NOT_AT_THE_LOWER_BOUNDS with its
# reason, or here.
NOT_CHOSEN_FOR_THE_LOWER_BOUNDS = {
    # Tasks, metrics and records: arithmetic, sampling loops and argument checks.
    # The tasks that score text do it with the scorer of test_scorer.py.
    "tests/evaluation/test_block_likelihood.py",
    "tests/evaluation/test_comparison.py",
    "tests/evaluation/test_conditioned_likelihood.py",
    "tests/evaluation/test_countdown.py",
    "tests/evaluation/test_discrete_time_likelihood.py",
    "tests/evaluation/test_entropy.py",
    "tests/evaluation/test_held_out_loss.py",
    "tests/evaluation/test_infilling.py",
    "tests/evaluation/test_likelihood.py",
    "tests/evaluation/test_mauve_arguments.py",
    "tests/evaluation/test_output_lengths.py",
    "tests/evaluation/test_perplexity.py",
    "tests/evaluation/test_records.py",
    "tests/evaluation/test_score_entropy_likelihood.py",
    "tests/evaluation/test_sequence_entropy.py",
    "tests/evaluation/test_sudoku4x4.py",
    "tests/evaluation/test_sweep.py",
    "tests/evaluation/test_tasks.py",
    "tests/evaluation/test_words.py",
    # Training, loading and adapters of more models through the paths that the
    # chosen files of the same directories take (test_trainer.py,
    # test_device_map.py, test_module.py, test_lora.py), and the grouping of an
    # experiment's rows.
    "tests/extras/accelerate/test_block_diffusion.py",
    "tests/extras/accelerate/test_conditioning.py",
    "tests/extras/accelerate/test_published_device_map.py",
    "tests/extras/datasets/test_sedd_zero_shot_grouping.py",
    "tests/extras/lightning/test_block_diffusion.py",
    "tests/extras/lightning/test_conditioning.py",
    "tests/extras/lightning/test_ema.py",
    "tests/extras/peft/test_documented_examples.py",
    # The maintainers' tools for comparisons with published weights.
    "tests/models/ports/test_complete_loading.py",
    "tests/models/ports/test_progress.py",
    "tests/models/ports/test_nemotron_generation_cached_bitwise.py",
    "tests/models/ports/test_nemotron_generation_comparison.py",
    # The families' networks, which the chosen loading and configuration tests of
    # each family and tests/methods read, save, call and cache.
    "tests/models/ports/test_diffusion_gemma.py",
    "tests/models/ports/test_diffusion_gemma_experts.py",
    "tests/models/ports/test_nemotron_diffusion.py",
    "tests/models/ports/test_ports.py",
    # Calls and transformers' DynamicCache through the networks and `predict`,
    # which tests/methods and test_cache_under_checkpointing.py use; the checks of
    # the state's fields; DLMKit's own networks, whose loading, initialisation and
    # attention setting test_initialisation.py, test_network_contracts.py and
    # test_user_network.py check.
    "tests/models/test_bound_training.py",
    "tests/models/test_clean_tokens_and_log_snr.py",
    "tests/models/test_embedding_representation.py",
    "tests/models/test_embedding_unit_init.py",
    "tests/models/test_flung_preset.py",
    "tests/models/test_golden_tiny.py",
    "tests/models/test_module_calls.py",
    "tests/models/test_network_self_condition.py",
    "tests/models/test_networks.py",
    "tests/models/test_prediction_errors.py",
    "tests/models/test_prefix_cache.py",
    "tests/models/test_prefix_cache_llada.py",
    "tests/models/test_prefix_cache_ports.py",
    "tests/models/test_prefix_cache_self_condition.py",
    "tests/models/test_quantized_layers.py",
    "tests/models/test_self_condition.py",
    "tests/models/test_single_query_attention.py",
    "tests/models/test_state_to_logits.py",
    "tests/models/test_target_time.py",
    "tests/models/test_targets.py",
    "tests/models/test_tied_embeddings.py",
    "tests/models/test_training_inputs.py",
    # The samplers' rules, options and refusals. tests/methods runs the samplers.
    "tests/samplers/test_block_diffusion_cache.py",
    "tests/samplers/test_block_diffusion_eos.py",
    "tests/samplers/test_block_diffusion_sampler.py",
    "tests/samplers/test_check_canvas.py",
    "tests/samplers/test_diffusion_gemma_sampler.py",
    "tests/samplers/test_flung_block_sampler.py",
    "tests/samplers/test_flung_sampler.py",
    "tests/samplers/test_golden_samples.py",
    "tests/samplers/test_interpolating_options.py",
    "tests/samplers/test_llada_eos_confidence.py",
    "tests/samplers/test_llada_recorded.py",
    "tests/samplers/test_masked_ancestral_top_p.py",
    "tests/samplers/test_nemotron_diffusion_cache.py",
    "tests/samplers/test_nemotron_diffusion_routine.py",
    "tests/samplers/test_nemotron_diffusion_sampler.py",
    "tests/samplers/test_nemotron_sigma_sampler.py",
    "tests/samplers/test_nucleus_masked_rows.py",
    "tests/samplers/test_output_lengths.py",
    "tests/samplers/test_padding.py",
    "tests/samplers/test_prompt.py",
    "tests/samplers/test_published_samplers.py",
    "tests/samplers/test_remdm_sampler.py",
    "tests/samplers/test_samplers.py",
    "tests/samplers/test_steps.py",
}
LISTED_BY_FILE = (
    "tests/evaluation",
    "tests/extras",
    "tests/models",
    "tests/samplers",
)
"""The directories whose test files the script names one by one."""
LISTED_WHOLE = ("tests/baseline", "tests/methods")
"""The directories that the script names, with every test file in them."""


def _undecided(files: set[str], named: set[str]) -> set[str]:
    """The test files that no entry of ``named`` runs, neither the file, nor
    one of its tests, nor its directory, and that are not listed as left out."""
    entries = {entry.split("::")[0] for entry in named}
    return {
        name
        for name in files - NOT_AT_THE_LOWER_BOUNDS - NOT_CHOSEN_FOR_THE_LOWER_BOUNDS
        if name not in entries
        and not any(name.startswith(f"{entry}/") for entry in entries)
    }


def _test_files(root: Path) -> set[str]:
    """The test files under ``root`` that the lower-bounds run must be decided on."""
    return {
        path.relative_to(root).as_posix()
        for directory in (*LISTED_BY_FILE, *LISTED_WHOLE)
        for path in (root / directory).rglob("test_*.py")
    }


def _named_at_the_lower_bounds() -> set[str]:
    script = (ROOT / "scripts" / "check_wheel.sh").read_text()
    match = re.search(r"^TESTS=\(\n(.*?)^\)$", script, re.MULTILINE | re.DOTALL)
    assert match is not None
    return {line.strip().strip('"') for line in match[1].splitlines()}


def test_every_test_file_is_decided_on_for_the_lower_bounds() -> None:
    named = _named_at_the_lower_bounds()
    files = _test_files(ROOT)
    # An exception names a file that exists and that the run leaves out.
    left_out = NOT_AT_THE_LOWER_BOUNDS | NOT_CHOSEN_FOR_THE_LOWER_BOUNDS
    assert files >= left_out
    assert not left_out & {entry.split("::")[0] for entry in named}
    assert not NOT_AT_THE_LOWER_BOUNDS & NOT_CHOSEN_FOR_THE_LOWER_BOUNDS
    assert not _undecided(files, named)
    # The entries in other directories, and those that are directories.
    assert {
        "tests/test_installed_package.py",
        *LISTED_WHOLE,
        "tests/evaluation/test_evaluation.py",
        "tests/evaluation/test_model_entries.py",
        "tests/evaluation/test_task_registry_isolation.py",
        "tests/samplers/test_model_entries.py",
        "tests/samplers/test_sampler_contracts.py",
        # BD3LM's time_range() reads its stored scalars with it.
        "tests/test_shortest_decimal.py",
        # The models' comparisons give each side its inputs with it.
        "tests/test_copies.py",
        # The checks of ELF's representation, which ELFConfig shares.
        "tests/models/test_elf_configuration.py",
    } <= named
    for entry in named:
        assert (ROOT / entry.split("::")[0]).exists(), entry


@pytest.mark.parametrize(
    ("name", "undecided"),
    [
        ("tests/models/test_new_family_loading.py", True),
        ("tests/models/ports/test_new_family.py", True),
        ("tests/extras/peft/test_new_adapters.py", True),
        ("tests/evaluation/test_new_task.py", True),
        ("tests/samplers/test_new_sampler.py", True),
        ("tests/baseline/test_new_records.py", False),
        ("tests/methods/test_new_method.py", False),
    ],
)
def test_a_new_test_file_is_decided_on_or_in_a_directory_that_runs_whole(
    tmp_path: Path, name: str, undecided: bool
) -> None:
    file = tmp_path / name
    file.parent.mkdir(parents=True)
    file.touch()
    files = _test_files(tmp_path)
    assert files == {name}
    assert _undecided(files, _named_at_the_lower_bounds()) == (
        {name} if undecided else set()
    )


def test_required_dependencies_each_have_one_lower_bound() -> None:
    # The wheel check's --lowest installs exactly these bounds.
    for dependency in _project()["dependencies"]:
        assert re.fullmatch(r"[A-Za-z0-9_.-]+>=[^,;\s]+", dependency), dependency


def test_an_alias_extra_installs_its_target() -> None:
    extras = _project()["optional-dependencies"]
    assert _optional.EXTRA_ALIASES == {"eval": "lm-eval"}
    for alias, target in _optional.EXTRA_ALIASES.items():
        assert target in extras
        assert extras[alias] == [f"dlmkit[{target}]"]


def test_optional_libraries_match_the_extras() -> None:
    extras = _project()["optional-dependencies"]
    declared = {
        (_name(requirement), extra)
        for extra, requirements in extras.items()
        if extra not in _optional.EXTRA_ALIASES
        for requirement in requirements
    }
    registered = {
        (library.distribution, library.extra)
        for library in _optional.OPTIONAL_LIBRARIES
    }
    assert registered == declared
    required = {_name(requirement) for requirement in _project()["dependencies"]}
    assert required.isdisjoint(name for name, _ in registered)


def test_version_agrees_with_the_package() -> None:
    assert dlmkit.__version__ == _project()["version"]


@pytest.fixture(scope="module")
def wheel(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("dist")
    subprocess.run(
        ["uv", "build", "--quiet", "--wheel", "--out-dir", str(out), str(ROOT)],
        check=True,
    )
    (path,) = out.glob("dlmkit-*.whl")
    return path


def test_wheel_contents(wheel: Path) -> None:
    version = _project()["version"]
    with zipfile.ZipFile(wheel) as archive:
        names = set(archive.namelist())
        metadata = Parser().parsestr(
            archive.read(f"dlmkit-{version}.dist-info/METADATA").decode()
        )

    modules = {name for name in names if not name.startswith("dlmkit-")}
    assert all(name.startswith("dlmkit/") for name in modules), modules
    expected = {
        "dlmkit/__init__.py",
        "dlmkit/_optional.py",
        "dlmkit/py.typed",
        *(f"dlmkit/{name}/__init__.py" for name in dlmkit.SUBPACKAGES),
    }
    assert expected <= modules
    assert f"dlmkit-{version}.dist-info/licenses/LICENSE" in names
    # Third-party material in the package is attributed in a file that ships
    # with it, like the licence.
    assert f"dlmkit-{version}.dist-info/licenses/{NOTICES}" in names

    assert metadata["Version"] == version
    assert metadata["License-Expression"] == "Apache-2.0"
    required = [
        requirement
        for requirement in metadata.get_all("Requires-Dist") or []
        if "extra ==" not in requirement
    ]
    assert sorted(required) == sorted(_project()["dependencies"])
    assert set(metadata.get_all("Provides-Extra") or []) == set(
        _project()["optional-dependencies"]
    )


@pytest.fixture(scope="module")
def sdist(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("sdist")
    subprocess.run(
        ["uv", "build", "--quiet", "--sdist", "--out-dir", str(out), str(ROOT)],
        check=True,
    )
    (path,) = out.glob("dlmkit-*.tar.gz")
    return path


def test_sdist_holds_the_licence_and_the_notices(sdist: Path) -> None:
    version = _project()["version"]
    with tarfile.open(sdist) as archive:
        names = set(archive.getnames())
    top = f"dlmkit-{version}"
    assert {f"{top}/LICENSE", f"{top}/{NOTICES}", f"{top}/pyproject.toml"} <= names


def _long_description(metadata: str) -> str:
    message = Parser().parsestr(metadata)
    assert message["Description-Content-Type"] == "text/markdown"
    description = message.get_payload()
    assert isinstance(description, str)
    return description


class _Destinations(HTMLParser):
    """The destination of each link, image and other reference of a page."""

    def __init__(self) -> None:
        super().__init__()
        self.found: list[tuple[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        for name, value in attrs:
            if name in ("href", "src", "poster"):
                self.found.append((tag, value or ""))
            elif name == "srcset":
                candidates = (value or "").split(",")
                self.found += [
                    (tag, one.split()[0]) for one in candidates if one.split()
                ]


def _destinations(markdown: str) -> list[tuple[str, str]]:
    """(tag, destination) of every reference in the rendered Markdown, so in
    whatever form it was written; code is text and holds none."""
    parser = _Destinations()
    parser.feed(MarkdownIt("commonmark").enable("table").render(markdown))
    return parser.found


def _relative(markdown: str) -> list[str]:
    return [
        target
        for _, target in _destinations(markdown)
        if not re.match(r"https?://|mailto:|#", target)
    ]


def _code(markdown: str) -> list[str]:
    tokens = MarkdownIt("commonmark").enable("table").parse(markdown)
    inline = [child for token in tokens for child in token.children or []]
    return [
        t.content for t in (*tokens, *inline) if t.type.startswith(("fence", "code"))
    ]


@pytest.mark.parametrize(
    ("form", "expected"),
    [
        ("[a](docs/a.md)", ["docs/a.md"]),
        ('[a](docs/a.md "title")', ["docs/a.md"]),
        ("[a](<docs/a b.md>)", ["docs/a%20b.md"]),
        ("[a][b]\n\n[b]: docs/a.md", ["docs/a.md"]),
        ("![a](docs/a.svg)", ["docs/a.svg"]),
        ('<a href="docs/a.md">a</a>', ["docs/a.md"]),
        ("<p><img alt='' src='docs/a.svg'></p>", ["docs/a.svg"]),
        (
            '<source srcset="docs/a.svg 1x, docs/b.svg 2x">',
            ["docs/a.svg", "docs/b.svg"],
        ),
        ("| a |\n|---|\n| [a](/a.md) |", ["/a.md"]),
        ("[a](//host/a)", ["//host/a"]),
        ("[a](https://host/a) [b](#b) <https://host/a>", []),
        ("`[a](docs/a.md)`\n\n```\n[a](docs/a.md)\n```", []),
    ],
)
def test_a_relative_destination_is_found_in_every_form(
    form: str, expected: list[str]
) -> None:
    assert _relative(form) == expected


def test_no_link_or_image_of_the_long_description_is_relative(
    wheel: Path, sdist: Path
) -> None:
    # A package index resolves no relative link or image. The build rewrites
    # the forms README.md uses; a form it does not rewrite is found here.
    version = _project()["version"]
    with zipfile.ZipFile(wheel) as archive:
        name = f"dlmkit-{version}.dist-info/METADATA"
        description = _long_description(archive.read(name).decode())
    with tarfile.open(sdist) as archive:
        file = archive.extractfile(f"dlmkit-{version}/PKG-INFO")
        assert file is not None
        assert _long_description(file.read().decode()) == description

    assert _relative(description) == []

    # The rewritten ones name files of the repository: the images on the host
    # that serves files, the links on the one that shows pages.
    pages = f"https://github.com/nishide-dev/dlmkit/blob/v{version}/"
    files = f"https://raw.githubusercontent.com/nishide-dev/dlmkit/v{version}/"
    for tag, base in (("a", pages), ("img", files)):
        targets = [t for name, t in _destinations(description) if name == tag]
        rewritten = [t.removeprefix(base) for t in targets if t.startswith(base)]
        assert rewritten
        missing = [t for t in rewritten if not (ROOT / t.partition("#")[0]).is_file()]
        assert not missing, missing
        other = files if tag == "a" else pages
        assert not any(t.startswith(other) for t in targets)

    # Nothing else of the README changes, its code included.
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert _code(description) == _code(readme)
    for base in (pages, files):
        description = description.replace(base, "")
    assert description.strip() == readme.strip()


def test_the_package_is_published_from_a_checked_tag() -> None:
    workflow = yaml.safe_load(RELEASE.read_text(encoding="utf-8"))
    # YAML 1.1 reads the key `on` as true.
    assert workflow[True] == {"push": {"tags": ["v*"]}}
    jobs = workflow["jobs"]
    # The tag, the version and the note are checked before the files are
    # built, and the files before they are uploaded.
    assert jobs["build"]["needs"] == "release"
    assert jobs["publish"]["needs"] == "build"
    # Skipped in a fork, until the owner sets the variable, and in a private
    # repository.
    for name in ("build", "publish"):
        condition = jobs[name]["if"].removeprefix("${{").removesuffix("}}")
        assert [part.strip() for part in condition.split("&&")] == [
            "github.repository == 'nishide-dev/dlmkit'",
            "vars.PYPI_PUBLISH == 'true'",
            "!github.event.repository.private",
        ]
    # The job that uploads needs no permission on the repository, and runs
    # nothing of it.
    assert workflow["permissions"] == {}
    assert jobs["build"]["permissions"] == {"contents": "read"}
    assert jobs["publish"]["permissions"] == {}
    assert not any("run" in step for step in jobs["publish"]["steps"])
    # It uploads with the token of the environment `pypi`. The action makes
    # attestations with Trusted Publishing only. Its option skip-existing, which
    # would pass over a file with other contents, is not set.
    assert jobs["publish"]["environment"]["name"] == "pypi"
    (upload,) = [
        step
        for step in jobs["publish"]["steps"]
        if step["uses"].startswith("pypa/gh-action-pypi-publish@")
    ]
    assert upload["with"] == {
        "password": "${{ secrets.PYPI_API_TOKEN }}",
        "attestations": False,
    }
    # The uv of CI.
    version = yaml.safe_load(CI.read_text(encoding="utf-8"))["env"]["UV_VERSION"]
    assert workflow["env"]["UV_VERSION"] == version


def test_notices_name_each_file_with_third_party_material() -> None:
    # Each file that holds third-party material says so next to it, and the
    # notices file lists it.
    notices = (ROOT / NOTICES).read_text(encoding="utf-8")
    # The experiment scripts and the site's templates are not distributed, but
    # the licences of the material they adapt still ask for the notice.
    marked = sorted(
        str(path.relative_to(ROOT))
        for top, suffix in (("src", "py"), ("experiments", "py"), ("overrides", "html"))
        for path in (ROOT / top).rglob(f"*.{suffix}")
        if "Third-party material:" in path.read_text(encoding="utf-8")
    )
    assert marked
    missing = [path for path in marked if f"`{path}`" not in notices]
    assert not missing, f"not listed in {NOTICES}: {missing}"
