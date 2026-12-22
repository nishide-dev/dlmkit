"""The baseline's cases and procedure run at the pinned commit, and the
comparison must not take its expected values from code that later changes
add. ``tests/plain/baseline/cases.py`` and ``record.py`` therefore import
only torch, safetensors, transformers, the standard library, the cases
module itself and public DLMKit modules (no module or name that starts with
an underscore, which is where new private code goes), and nothing from the
private modules that the rebuilt foundation adds.
"""

import ast
import sys
from pathlib import Path

import pytest

BASELINE = Path(__file__).resolve().parent / "baseline"
FILES = ("cases.py", "record.py")
LIBRARIES = {"torch", "safetensors", "transformers", "lightning"}
NEW_PRIVATE = ("_methods", "_prediction", "_plain_")
"""Parts of module names that only the new code has."""


def _imports(path: Path) -> list[tuple[str, list[str]]]:
    """Every import of the file: the module, and the names taken from it."""
    found = []
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            found.extend((alias.name, []) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"{path.name}: a relative import"
            assert node.module is not None
            found.append((node.module, [alias.name for alias in node.names]))
    return found


def _problems(module: str, names: list[str]) -> list[str]:
    parts = module.split(".")
    if any(marker in part for part in parts for marker in NEW_PRIVATE):
        return [f"{module}: new private code"]
    if parts[0] == "dlmkit":
        private = [part for part in parts if part.startswith("_")]
        private += [name for name in names if name.startswith("_")]
        return [f"{module}: private {private}"] if private else []
    if module == "tests.plain.baseline":
        return [] if names == ["cases"] else [f"{module}: {names}"]
    if parts[0] in LIBRARIES or parts[0] in sys.stdlib_module_names:
        return []
    return [f"{module}: not an allowed library"]


@pytest.mark.parametrize("name", FILES)
def test_the_baseline_imports_only_public_names(name: str) -> None:
    problems = [
        problem
        for module, names in _imports(BASELINE / name)
        for problem in _problems(module, names)
    ]
    assert not problems


@pytest.mark.parametrize(
    ("module", "names", "allowed"),
    [
        ("dlmkit.models", ["llada_config"], True),
        ("dlmkit.models._methods", [], False),
        ("dlmkit.models._prediction", [], False),
        ("dlmkit.models.llada._plain_modeling", [], False),
        ("dlmkit._optional", [], False),
        ("dlmkit.models", ["_loading"], False),
        ("tests.plain.baseline", ["cases"], True),
        ("tests.support.auto_registry", [], False),
        ("numpy", [], False),
        ("torch.nn", ["Module"], True),
    ],
)
def test_the_check_tells_allowed_imports_apart(
    module: str, names: list[str], allowed: bool
) -> None:
    assert (not _problems(module, names)) is allowed
