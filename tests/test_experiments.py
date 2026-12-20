"""The experiment scripts write their records to the git-ignored outputs/
directory by default, never into the tracked documents.

The scripts import GPU-only libraries at module level, so they are read, not
imported: a module-level location is a constant built as
``ROOT / "part" / ...`` (or from such a constant), and the locations checked
are the constants named in LOCATION_NAMES.
"""

import ast
import json
import shutil
import subprocess
from pathlib import Path, PurePosixPath

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
LOCATION_NAMES = {"OUT", "RECORDS", "RESULT"}
# The scripts that write records (and so must define where).
WRITERS = [
    "experiments/bd3lm_finetune/run.py",
    "experiments/bd3lm_table4/run.py",
    "experiments/duo_gen_ppl/run.py",
    "experiments/duo_owt_bound/run.py",
    "experiments/flung_mdlm_owt/run.py",
    "experiments/udlm_lm1b_bound/run.py",
    "experiments/mdlm_owt_bound/run.py",
    "experiments/sedd_zero_shot/run.py",
    "experiments/zero_shot/run.py",
    "experiments/remdm_mauve/run.py",
    "experiments/llada_qlora/run.py",
    "experiments/sudoku_validation/run.py",
    "experiments/validation_training/summarize.py",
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


def test_qlora_baseline_is_what_model_comparison_writes() -> None:
    # The QLoRA summary compares with the zero-shot record that the plan
    # d1-llada-128 of model_comparison.py writes, as <output>/<plan>.json.
    source = (EXPERIMENTS / "model_comparison.py").read_text(encoding="utf-8")
    assert 'output / f"{name}.json"' in source
    assert 'r"d1-llada-(128|256|512)"' in source
    config = json.loads(
        (EXPERIMENTS / "llada_qlora" / "config.json").read_text(encoding="utf-8")
    )
    record = PurePosixPath(config["baseline"]["record"])
    assert record == _comparison_output_default() / "d1-llada-128.json"
    assert _ignored(record)
