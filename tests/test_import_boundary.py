"""What ``import dlmkit`` loads, and the lazy access to its subpackages.

``import dlmkit`` stays cheap: transformers alone takes several seconds to
import its model classes, and the optional libraries may not be installed.
"""

import json
import subprocess
import sys

import pytest

import dlmkit

OPTIONAL = ("lightning", "diffusers", "peft", "datasets")
HEAVY = ("torch", "transformers", "safetensors", "huggingface_hub")


def _loaded_modules_after(statement: str) -> set[str]:
    """Run ``statement`` in a fresh interpreter; return its module names."""
    code = f"{statement}\nimport json, sys\nprint(json.dumps(sorted(sys.modules)))"
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    return set(json.loads(result.stdout))


def _roots(modules: set[str]) -> set[str]:
    return {name.partition(".")[0] for name in modules}


def test_import_dlmkit_loads_no_heavy_or_optional_library() -> None:
    modules = _loaded_modules_after("import dlmkit")
    roots = _roots(modules)

    assert "dlmkit" in modules
    assert roots.isdisjoint(OPTIONAL + HEAVY), roots & set(OPTIONAL + HEAVY)
    # No subpackage is imported before it is accessed.
    assert not any(name.startswith("dlmkit.") for name in modules)


def test_importing_every_module_loads_no_optional_library() -> None:
    statement = (
        "import importlib, pkgutil, dlmkit\n"
        "for info in pkgutil.walk_packages(dlmkit.__path__, 'dlmkit.'):\n"
        "    importlib.import_module(info.name)"
    )
    modules = _loaded_modules_after(statement)

    assert {f"dlmkit.{name}" for name in dlmkit.SUBPACKAGES} <= modules
    assert {f"dlmkit.{name}" for name in dlmkit.MODULES} <= modules
    assert _roots(modules).isdisjoint(OPTIONAL)


COMPONENT_PACKAGES = (
    "functional",
    "processes",
    "schedules",
    "parameterizations",
    "objectives",
)


def test_the_components_need_torch_only() -> None:
    # The mathematics and the components without weights do not depend on
    # transformers, so that they can be used, and nested in a model's
    # configuration, independently of it.
    statement = "\n".join(
        f"import dlmkit.{name}" for name in (*COMPONENT_PACKAGES, *dlmkit.MODULES)
    )
    loaded = _roots(_loaded_modules_after(statement))

    assert "torch" in loaded
    assert loaded.isdisjoint({"transformers", "safetensors", "huggingface_hub"})
    assert loaded.isdisjoint(OPTIONAL)


def test_subpackages_load_on_attribute_access() -> None:
    loaded = _loaded_modules_after("import dlmkit\ndlmkit.samplers")

    assert "dlmkit.samplers" in loaded
    assert "dlmkit.objectives" not in loaded


def test_every_subpackage_directory_is_listed() -> None:
    from importlib.resources import files

    directories = {
        entry.name
        for entry in files("dlmkit").iterdir()
        if entry.is_dir() and entry.joinpath("__init__.py").is_file()
    }
    assert directories == set(dlmkit.SUBPACKAGES)


def test_every_public_top_level_module_is_listed() -> None:
    from importlib.resources import files

    modules = {
        entry.name.removesuffix(".py")
        for entry in files("dlmkit").iterdir()
        if entry.is_file()
        and entry.name.endswith(".py")
        and not entry.name.startswith("_")
    }
    assert modules == set(dlmkit.MODULES)


def test_attribute_access_and_dir() -> None:
    assert dlmkit.functional.__name__ == "dlmkit.functional"
    assert set(dlmkit.SUBPACKAGES) <= set(dir(dlmkit))
    with pytest.raises(AttributeError, match="no attribute 'missing'"):
        _ = dlmkit.missing


def test_data_and_evaluation_import_without_heavy_libraries() -> None:
    # Their names are imported on first use: the packages themselves load
    # neither torch nor transformers, nor any optional library.
    loaded = _roots(_loaded_modules_after("import dlmkit.data, dlmkit.evaluation"))

    assert loaded.isdisjoint(OPTIONAL + HEAVY)
