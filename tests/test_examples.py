"""The scripts under examples/ run, with every warning an error, and import
only DLMKit's public API.

The public API, for this check, follows docs/concepts/index.md, "Components"
(see PACKAGE_ONLY below); imports and attribute chains rooted in imported
DLMKit names are both checked. An example's own
exactness is tested in its own file (tests/test_set_diffusion_example.py).
"""

import ast
import importlib
import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
SCRIPTS = ["set_diffusion.py"]


def _run(name: str) -> str:
    """Run ``python -W error examples/<name>`` from the repository root and
    return its standard output; a warning or an exception fails."""
    result = subprocess.run(
        [sys.executable, "-W", "error", str(EXAMPLES / name)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=600,
    )
    assert result.returncode == 0, result.stderr
    assert result.stderr == "", result.stderr
    return result.stdout


def _number(pattern: str, text: str) -> float:
    match = re.search(pattern, text)
    assert match, (pattern, text)
    return float(match.group(1))


def test_every_script_is_tested() -> None:
    assert sorted(p.name for p in EXAMPLES.glob("*.py")) == sorted(SCRIPTS)


def test_set_diffusion() -> None:
    out = _run("set_diffusion.py")

    losses = [float(v) for v in re.findall(r"step +\d+: loss ([\d.]+)", out)]
    assert len(losses) == 3, out
    # The model trains towards the data's entropy per token (ln 8 / 16, about
    # 0.130), which bounds the loss in expectation from below.
    assert losses[-1] < 0.3 < losses[0], out
    assert _number(r"sampled with NFE (\d+)", out) == 16, out
    assert _number(r"pairs following the cycle ([\d.]+)", out) > 0.8, out
    # The reduction to block diffusion at t = 1: equal within float32 rounding.
    assert _number(r"relative difference ([\d.e+-]+)", out) < 1e-5, out
    assert "MaskedAncestralSampler refused: the model's objective" in out, out


# The public surface, after docs/concepts/index.md, "Components" ("Module
# naming"): a module or name whose dotted path has a part that starts with an
# underscore is private; and `data`, `training`, `evaluation` and `methods` expose their
# public names from the package only, their implementation modules and the
# internal subpackages `evaluation/tasks` and `evaluation/metrics` being
# internal; `integrations` exposes them from each integration's package
# (`dlmkit.integrations.diffusers`), not from deeper modules.
PACKAGE_ONLY = ("dlmkit.data", "dlmkit.training", "dlmkit.evaluation", "dlmkit.methods")
INTEGRATIONS = "dlmkit.integrations"


def _private_reason(path: str) -> str | None:
    """Why the dotted path ``path`` (a module, or a module followed by
    attributes) is not public, or None."""
    parts = path.split(".")
    for part in parts:
        if part.startswith("_") and not (part.startswith("__") and part.endswith("__")):
            return f"{path} is private"
    for package in PACKAGE_ONLY:
        if path.startswith(package + "."):
            inner = path[len(package) + 1 :].split(".")[0]
            if _is_module(f"{package}.{inner}"):
                return f"{path} is in an internal module of {package}"
    if path.startswith(INTEGRATIONS + "."):
        rest = path[len(INTEGRATIONS) + 1 :].split(".")
        if len(rest) > 1 and _is_module(f"{INTEGRATIONS}.{rest[0]}.{rest[1]}"):
            return f"{path} is in an internal module of {INTEGRATIONS}.{rest[0]}"
    return None


def _is_module(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:
        return False


def _dlmkit_imports(path: Path) -> list[tuple[str, str | None]]:
    """Each ``(module, name)`` imported from dlmkit; ``name`` is None for
    ``import module``."""
    imports: list[tuple[str, str | None]] = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            if node.module.split(".")[0] == "dlmkit":
                imports.extend((node.module, alias.name) for alias in node.names)
        elif isinstance(node, ast.Import):
            imports.extend(
                (alias.name, None)
                for alias in node.names
                if alias.name.split(".")[0] == "dlmkit"
            )
    return imports


def _bindings(tree: ast.AST) -> dict[str, str]:
    """The local names bound to DLMKit modules or names, and their dotted
    paths: ``import dlmkit.x`` binds ``dlmkit``, ``import dlmkit.x as m``
    binds ``m`` to ``dlmkit.x``, ``from dlmkit.x import y as z`` binds ``z``
    to ``dlmkit.x.y``."""
    bound: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] != "dlmkit":
                    continue
                if alias.asname:
                    bound[alias.asname] = alias.name
                else:
                    bound["dlmkit"] = "dlmkit"
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module
            and node.level == 0
            and node.module.split(".")[0] == "dlmkit"
        ):
            for alias in node.names:
                bound[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return bound


def _attribute_paths(tree: ast.AST, bound: dict[str, str]) -> list[str]:
    """The dotted path of each outermost attribute chain rooted in a name
    bound to DLMKit (``dlmkit.x._y.z``, ``alias._y``)."""
    inner = {
        id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Attribute)
    }
    paths = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute) or id(node) in inner:
            continue
        attributes: list[str] = []
        current: ast.expr = node
        while isinstance(current, ast.Attribute):
            attributes.append(current.attr)
            current = current.value
        if isinstance(current, ast.Name) and current.id in bound:
            paths.append(".".join([bound[current.id], *reversed(attributes)]))
    return paths


def _violations(path: Path) -> list[str]:
    """Each import or attribute access of ``path`` that reaches a private
    module or name, or a name the module does not have."""
    problems: list[str] = []
    for module_name, name in _dlmkit_imports(path):
        full = module_name if name is None else f"{module_name}.{name}"
        reason = _private_reason(full)
        if reason is not None:
            problems.append(reason)
        elif name is not None and not hasattr(
            importlib.import_module(module_name), name
        ):
            problems.append(f"{module_name} has no {name}")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for dotted in _attribute_paths(tree, _bindings(tree)):
        reason = _private_reason(dotted)
        if reason is not None:
            problems.append(reason)
    return problems


@pytest.mark.parametrize("name", SCRIPTS)
def test_examples_use_only_the_public_api(name: str) -> None:
    path = EXAMPLES / name
    assert _dlmkit_imports(path), f"{name} imports nothing from dlmkit"
    assert _violations(path) == []


def test_private_imports_are_detected(tmp_path: Path) -> None:
    # Negative controls for the check above: imports, and attribute access
    # through a module imported directly and through aliases.
    example = tmp_path / "example.py"
    example.write_text(
        "import dlmkit._optional\n"
        "import dlmkit.protocols\n"
        "import dlmkit.functional as F\n"
        "from dlmkit import evaluation as ev\n"
        "from dlmkit.functional._categorical import race_choice\n"
        "from dlmkit.protocols import _fields, check_capabilities\n"
        "from dlmkit.objectives import NoSuchObjective\n"
        "from dlmkit.evaluation.tasks import prompted\n"
        "from dlmkit.integrations.diffusers import DLMKitScheduler\n"
        "dlmkit.protocols._fields(None)\n"
        "F._categorical.race_choice(None, None)\n"
        "ev.metrics\n"
        "dlmkit.protocols.check_capabilities.__name__\n",
        encoding="utf-8",
    )

    assert sorted(_violations(example)) == sorted(
        [
            "dlmkit._optional is private",
            "dlmkit.functional._categorical.race_choice is private",
            "dlmkit.protocols._fields is private",
            "dlmkit.objectives has no NoSuchObjective",
            "dlmkit.evaluation.tasks.prompted is in an internal module of "
            "dlmkit.evaluation",
            "dlmkit.protocols._fields is private",
            "dlmkit.functional._categorical.race_choice is private",
            "dlmkit.evaluation.metrics is in an internal module of dlmkit.evaluation",
        ]
    )
