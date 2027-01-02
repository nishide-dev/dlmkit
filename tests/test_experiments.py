"""The experiment scripts write their records to the git-ignored outputs/
directory by default, never into the tracked documents.

The scripts import GPU-only libraries at module level, so they are read, not
imported: a module-level location is a constant built as
``ROOT / "part" / ...`` (or from such a constant), and the locations checked
are the constants named in LOCATION_NAMES.
"""

import ast
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path, PurePosixPath
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
LOCATION_NAMES = {"OUT", "RECORDS", "RESULT"}
# The scripts that write records (and so must define where).
WRITERS = [
    "experiments/bd3lm_table4/run.py",
    "experiments/duo_gen_ppl/run.py",
    "experiments/duo_owt_bound/run.py",
    "experiments/udlm_lm1b_bound/run.py",
    "experiments/mdlm_owt_bound/run.py",
    "experiments/sedd_zero_shot/run.py",
    "experiments/zero_shot/run.py",
    "experiments/remdm_mauve/run.py",
    "experiments/recorded_publisher_outputs/run.py",
    "experiments/espo_adapters/run.py",
    "experiments/rl_countdown/run.py",
    "experiments/sudoku_validation/run.py",
]

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def _path(node: ast.expr, known: dict[str, PurePosixPath]) -> PurePosixPath | None:
    """The repository-relative path an expression builds, or None."""
    if isinstance(node, ast.Name):
        return known.get(node.id)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        left = _path(node.left, known)
        right = node.right
        if (
            left is not None
            and isinstance(right, ast.Constant)
            and isinstance(right.value, str)
        ):
            return left / right.value
    return None


def _locations(path: Path) -> dict[str, PurePosixPath]:
    """The module-level location constants of a script, relative to the
    repository root (``ROOT`` is the root, as in every script)."""
    known = {"ROOT": PurePosixPath()}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and (value := _path(node.value, known)) is not None
        ):
            known[node.targets[0].id] = value
    return {name: p for name, p in known.items() if name in LOCATION_NAMES}


def _ignored(relative: PurePosixPath) -> bool:
    """Whether git ignores a path (it need not exist)."""
    result = subprocess.run(
        ["git", "check-ignore", "--quiet", "--no-index", str(relative)],
        cwd=ROOT,
        check=False,
    )
    assert result.returncode in (0, 1), result
    return result.returncode == 0


def _all_locations() -> list[tuple[str, str, PurePosixPath]]:
    return [
        (str(path.relative_to(ROOT)), name, location)
        for path in sorted(EXPERIMENTS.rglob("*.py"))
        for name, location in _locations(path).items()
    ]


@pytest.mark.parametrize("script", WRITERS)
def test_writers_name_their_record_location(script: str) -> None:
    assert set(_locations(ROOT / script)) & {"RECORDS", "RESULT"}, script


def test_record_locations_are_under_ignored_outputs() -> None:
    locations = _all_locations()
    assert locations
    wrong = [
        (script, name, str(location))
        for script, name, location in locations
        if location.parts[:1] != ("outputs",) or not _ignored(location)
    ]
    assert not wrong, f"locations outside the git-ignored outputs/: {wrong}"


def _comparison_output_default() -> PurePosixPath:
    """The default of model_comparison.py's ``--output``."""
    tree = ast.parse((EXPERIMENTS / "model_comparison.py").read_text(encoding="utf-8"))
    defaults = [
        keyword.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "add_argument"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "--output"
        for keyword in node.keywords
        if keyword.arg == "default"
    ]
    assert len(defaults) == 1
    (default,) = defaults
    assert isinstance(default, ast.Call) and isinstance(default.args[0], ast.Constant)
    value = default.args[0].value
    assert isinstance(value, str)
    return PurePosixPath(value)


def test_model_comparison_writes_to_ignored_outputs_by_default() -> None:
    output = _comparison_output_default()
    assert output == PurePosixPath("outputs/comparison")
    assert _ignored(output)


@pytest.fixture
def model_comparison(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """model_comparison.py, which imports only torch at module level."""
    spec = importlib.util.spec_from_file_location(
        "model_comparison", EXPERIMENTS / "model_comparison.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Its dataclasses look their module up by name.
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def test_model_comparison_names_its_files_by_the_plan(
    model_comparison: ModuleType, tmp_path: Path
) -> None:
    model_comparison.write(tmp_path, "d1-llada-128", {"runs": []}, {})
    names = sorted(path.name for path in tmp_path.iterdir())
    assert names == ["d1-llada-128.json", "d1-llada-128.md"]


@pytest.mark.parametrize("length", [128, 256, 512])
def test_model_comparison_runs_both_d1_tasks_for_a_length(
    model_comparison: ModuleType, length: int
) -> None:
    runs = model_comparison.plan(f"d1-llada-{length}")
    assert [(run.model, run.task) for run in runs] == [
        ("llada-8b-instruct", "sudoku_4x4_prompted"),
        ("llada-8b-instruct", "countdown_prompted"),
    ]
    assert all(run.setting.startswith(f"d1: length {length},") for run in runs)
