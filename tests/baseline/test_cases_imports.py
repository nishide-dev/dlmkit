"""The spelling of the imports of the baseline's inputs and procedures.

``tests/baseline/inputs.py`` and ``procedures.py`` run at the pinned
commit too, so they should use only names that existed there, and the comparison
should not route its expected values through code that later changes add.
This test checks a convention on the import statements only: each module
imported is torch, safetensors, transformers, the standard library, one of
these two modules (not ``weighted``, which builds the models), the test helper
that restores the task registry (which changes no output), or a DLMKit module
without a part or imported name that starts with an underscore or names a
module of the models and their methods (``methods``, ``_prediction``,
``configuration_*``, ``conversion_*``, ``modeling_*``). It does not check
that the names existed at the pinned commit (recording there fails if not),
attribute access, ``getattr`` or dynamic imports; and a public name may itself
route through new shared code, which the comparison with the recorded values
still checks.
"""

import ast
import sys
from pathlib import Path

import pytest

BASELINE = Path(__file__).resolve().parent
FILES = ("inputs.py", "procedures.py")
SHARED = {"inputs", "procedures"}
LIBRARIES = {"torch", "safetensors", "transformers"}
MODEL_MODULES = ("configuration_", "conversion_", "modeling_")
"""The beginnings of the names of the modules that hold the models."""
NEW_MODULES = ("methods", "_prediction", *MODEL_MODULES)
"""Parts of the names of the modules that hold the models and their methods."""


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
    if parts[0] == "dlmkit":
        if any(marker in part for part in parts for marker in NEW_MODULES):
            return [f"{module}: a model or a method"]
        models = [name for name in names if name.startswith(MODEL_MODULES)]
        if models:
            return [f"{module}: a model's module {models}"]
        private = [part for part in parts if part.startswith("_")]
        private += [name for name in names if name.startswith("_")]
        return [f"{module}: private {private}"] if private else []
    if module == "tests.baseline":
        return [] if set(names) <= SHARED else [f"{module}: {names}"]
    if module in {f"tests.baseline.{name}" for name in SHARED}:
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
        ("dlmkit.models", ["TransformerConfig"], True),
        ("dlmkit.methods", [], False),
        ("dlmkit.models._prediction", [], False),
        ("dlmkit.models.llada.modeling_llada", [], False),
        ("dlmkit.models.llada", ["modeling_llada"], False),
        ("dlmkit._optional", [], False),
        ("dlmkit.models", ["_loading"], False),
        ("tests.baseline", ["inputs"], True),
        ("tests.baseline", ["weighted"], False),
        ("tests.baseline.weighted", [], False),
        ("tests", ["baseline"], False),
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
