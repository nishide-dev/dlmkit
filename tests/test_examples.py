"""The scripts under examples/ run, with every warning an error, and import
only DLMKit's public API.

The public API, for this check: modules whose dotted path has no component
that starts with an underscore, and names that do not start with one (the
module naming rule of docs/architecture.md, section 2). An example's own
exactness is tested in its own file (tests/test_set_diffusion_example.py).
"""

import ast
import importlib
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


def _violations(path: Path) -> list[str]:
    """Each import of ``path`` that reaches a private module or name, or a
    name the module does not have."""
    problems: list[str] = []
    for module_name, name in _dlmkit_imports(path):
        if any(part.startswith("_") for part in module_name.split(".")):
            problems.append(f"{module_name} is a private module")
            continue
        if name is None:
            continue
        if name.startswith("_"):
            problems.append(f"{module_name}.{name} is private")
        elif not hasattr(importlib.import_module(module_name), name):
            problems.append(f"{module_name} has no {name}")
    return problems


@pytest.mark.parametrize("name", SCRIPTS)
def test_examples_use_only_the_public_api(name: str) -> None:
    path = EXAMPLES / name
    assert _dlmkit_imports(path), f"{name} imports nothing from dlmkit"
    assert _violations(path) == []


def test_private_imports_are_detected(tmp_path: Path) -> None:
    # Negative control for the check above.
    example = tmp_path / "example.py"
    example.write_text(
        "import dlmkit._optional\n"
        "from dlmkit.functional._categorical import race_choice\n"
        "from dlmkit.protocols import _guarantees, check_capabilities\n"
        "from dlmkit.objectives import NoSuchObjective\n",
        encoding="utf-8",
    )

    assert _violations(example) == [
        "dlmkit._optional is a private module",
        "dlmkit.functional._categorical is a private module",
        "dlmkit.protocols._guarantees is private",
        "dlmkit.objectives has no NoSuchObjective",
    ]
