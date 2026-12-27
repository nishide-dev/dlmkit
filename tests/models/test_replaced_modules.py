"""The model classes with the publishers' names and the methods stand without
the modules they replace.

The composed model, its presets and formats, and the networks and
configurations that the classes with the publishers' names replaced are to be
removed. What the new side still imports of them, directly or through a module
that stays, is listed in ``STILL_IMPORTED`` as pairs of the importing module
and the replaced one: a pair that is not listed fails here, and so does a
listed pair that no longer exists. A pair says nothing about the names: another
name imported within a listed pair passes.

The imports are read from the source, those inside functions and under
``TYPE_CHECKING`` included, and not from what an import loads: importing any
module of ``dlmkit.models`` runs the package, which loads replaced modules.
Relative imports are rejected in every module followed, since they are not
resolved. A module named in a string (``importlib.import_module``) is not seen.
"""

import ast
from functools import cache
from pathlib import Path

import dlmkit.models

SOURCE = Path(dlmkit.models.__file__).parents[1]

FAMILIES = (
    "diffusion_gemma",
    "dream",
    "elf",
    "flung",
    "llada",
    "nemotron_diffusion",
    "nemotron_sigma",
)
REPLACED = {
    "dlmkit.models._published",
    "dlmkit.models.conversion",
    "dlmkit.models.presets",
    "dlmkit.models.ddit.published",
    *(
        f"dlmkit.models.{family}.{name}"
        for family in FAMILIES
        for name in ("published", f"configuration_{family}", f"modeling_{family}")
        # ELF had no format: its checkpoint is converted.
        if (family, name) != ("elf", "published")
    ),
}
COMPOSED = "dlmkit.models.diffusion_language_model"

STILL_IMPORTED: set[tuple[str, str]] = {
    (
        "dlmkit._methods.method",
        "dlmkit.models.diffusion_language_model",
    ),
    (
        "dlmkit._methods.method",
        "dlmkit.models.diffusion_language_model.configuration_diffusion_language_model",
    ),
    (
        "dlmkit._methods.method",
        "dlmkit.models.diffusion_language_model.modeling_diffusion_language_model",
    ),
    (
        "dlmkit.models.diffusion_gemma._plain_modeling",
        "dlmkit.models.diffusion_gemma.configuration_diffusion_gemma",
    ),
    (
        "dlmkit.models.elf._plain_configuration",
        "dlmkit.models.elf.configuration_elf",
    ),
    (
        "dlmkit.models.elf._plain_conversion",
        "dlmkit.models.elf.configuration_elf",
    ),
    (
        "dlmkit.models.elf._plain_modeling",
        "dlmkit.models.elf.modeling_elf",
    ),
    (
        "dlmkit.models.flung._plain_configuration",
        "dlmkit.models.flung.configuration_flung",
    ),
    (
        "dlmkit.models.llada._plain_modeling",
        "dlmkit.models.llada.modeling_llada",
    ),
    (
        "dlmkit.models.nemotron_sigma._network_call",
        "dlmkit.models.nemotron_sigma.configuration_nemotron_sigma",
    ),
    (
        "dlmkit.models.nemotron_sigma._plain_configuration",
        "dlmkit.models.nemotron_sigma.configuration_nemotron_sigma",
    ),
}


def _file(module: str) -> Path | None:
    path = SOURCE.joinpath(*module.split(".")[1:])
    for file in (path.with_suffix(".py"), path / "__init__.py"):
        if module != "dlmkit" and file.is_file():
            return file
    return None


@cache
def _tree(module: str) -> ast.Module:
    file = _file(module)
    assert file is not None, module
    return ast.parse(file.read_text())


@cache
def _public_models() -> dict[str, str]:
    """The names ``dlmkit.models`` takes from its modules, and the modules."""
    return {
        alias.asname or alias.name: node.module
        for node in _tree("dlmkit.models").body
        if isinstance(node, ast.ImportFrom) and node.module
        for alias in node.names
    }


def _imports(module: str) -> set[str]:
    """The modules of DLMKit that ``module`` imports, with the packages that
    hold them. A public name of ``dlmkit.models`` stands for the module that
    defines it: the package itself imports replaced modules."""
    found: set[str] = set()
    for node in ast.walk(_tree(module)):
        if isinstance(node, ast.Import):
            found |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, f"{module} has a relative import"
            assert node.module is not None
            for alias in node.names:
                name = f"{node.module}.{alias.name}"
                if node.module.split(".")[0] == "dlmkit" and _file(name):
                    found.add(name)
                elif node.module == "dlmkit.models":
                    found.add(_public_models()[alias.name])
                else:
                    found.add(node.module)
    found = {name for name in found if name.split(".")[0] == "dlmkit"}
    parts = [name.split(".") for name in found]
    found |= {".".join(p[:end]) for p in parts for end in range(1, len(p))}
    return found - {"dlmkit", "dlmkit.models", module}


def _is_replaced(module: str) -> bool:
    return module in REPLACED or f"{module}.".startswith(f"{COMPOSED}.")


def _new_side() -> set[str]:
    files = [*SOURCE.rglob("_plain_*.py"), *(SOURCE / "_methods").rglob("*.py")]
    names = {file.relative_to(SOURCE).with_suffix("").parts for file in files}
    return {".".join(("dlmkit", *name)).removesuffix(".__init__") for name in names}


def _reached() -> set[tuple[str, str]]:
    """The imports of a replaced module by the new side and by the modules
    that stay and that it reaches, as (importer, replaced module)."""
    waiting, seen, found = sorted(_new_side()), set(_new_side()), set()
    while waiting:
        module = waiting.pop()
        for name in _imports(module):
            if _is_replaced(name):
                found.add((module, name))
            elif name not in seen:
                seen.add(name)
                waiting.append(name)
    return found


def test_the_replaced_modules_and_the_new_side_exist() -> None:
    # A renamed module would leave the check below without its subject.
    assert {name for name in REPLACED | {COMPOSED} if _file(name) is None} == set()
    assert "dlmkit._methods.method" in _new_side()
    assert "dlmkit.models.dream._plain_configuration" in _new_side()


def test_the_new_side_imports_only_the_listed_replaced_modules() -> None:
    reached = _reached()

    assert reached - STILL_IMPORTED == set(), (
        "new pairs of an importer and a replaced module"
    )
    assert STILL_IMPORTED - reached == set(), "listed pairs that no longer exist"
