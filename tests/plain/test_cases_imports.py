"""The spelling of the imports of the baseline's cases and procedure.

``tests/plain/baseline/cases.py`` and ``record.py``, and the modules they share
with the second record set, run at the pinned commit, so they should use only
names that existed there, and the comparison should not route its expected
values through code that later changes add.
This test checks a convention on the import statements only: each module
imported is torch, safetensors, transformers, lightning, the standard
library, one of those four modules (not ``weighted``), the test helper that
restores the task registry (which changes no output), or a DLMKit module
without a part or imported name that starts with an underscore or names the
private modules the rebuilt foundation adds (``_methods``, ``_prediction``,
``_plain_*``). It does not check that the names existed at the pinned
commit (recording there fails if not), attribute access, ``getattr`` or
dynamic imports; and a public name may itself route through new shared
code, which the comparison with the recorded values still checks.
"""

import ast
import sys
from pathlib import Path

import pytest

BASELINE = Path(__file__).resolve().parent / "baseline"
FILES = ("cases.py", "inputs.py", "procedures.py", "record.py")
SHARED = {"cases", "inputs", "procedures"}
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
        return [] if set(names) <= SHARED else [f"{module}: {names}"]
    if module in {f"tests.plain.baseline.{name}" for name in SHARED}:
        return []
    if module == "tests.support.task_registry":
        return [] if names == ["restored_task_registry"] else [f"{module}: {names}"]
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
        ("tests.plain.baseline", ["weighted"], False),
        ("tests.support.auto_registry", [], False),
        ("tests.support.task_registry", ["restored_task_registry"], True),
        ("tests.support.task_registry", ["_tasks"], False),
        ("numpy", [], False),
        ("torch.nn", ["Module"], True),
    ],
)
def test_the_check_tells_allowed_imports_apart(
    module: str, names: list[str], allowed: bool
) -> None:
    assert (not _problems(module, names)) is allowed
