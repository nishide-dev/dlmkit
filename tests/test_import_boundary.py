"""What ``import dlmkit`` loads, and the lazy access to its subpackages.

``import dlmkit`` stays cheap: transformers alone takes several seconds to
import its model classes, and the optional libraries may not be installed.
"""

import json
import subprocess
import sys

import pytest

import dlmkit
from dlmkit._optional import MODULES_WITH_EXTRAS, OPTIONAL_LIBRARIES

OPTIONAL = ("lightning", "diffusers", "peft", "datasets", "lm_eval")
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
    # Except the modules listed with the extra they need, which their package
    # imports only when one of its names is used, and the module that imports
    # transformers' Trainer callbacks: transformers itself imports PEFT there
    # when it is installed (the wheel check imports that module without
    # extras).
    skipped = {*MODULES_WITH_EXTRAS, "dlmkit.training._trainer"}
    statement = (
        "import importlib, pkgutil, dlmkit\n"
        "for info in pkgutil.walk_packages(dlmkit.__path__, 'dlmkit.'):\n"
        f"    if info.name not in {sorted(skipped)!r}:\n"
        "        importlib.import_module(info.name)"
    )
    modules = _loaded_modules_after(statement)

    assert {f"dlmkit.{name}" for name in dlmkit.SUBPACKAGES} <= modules
    assert {f"dlmkit.{name}" for name in dlmkit.MODULES} <= modules
    assert _roots(modules).isdisjoint(OPTIONAL)


def test_the_modules_with_extras_exist_and_need_only_their_library() -> None:
    import importlib.util

    for module, extra in MODULES_WITH_EXTRAS.items():
        assert importlib.util.find_spec(module) is not None, module
        library = next(lib for lib in OPTIONAL_LIBRARIES if lib.extra == extra)
        # Without the library, the import names the extra to install.
        code = (
            "import sys\n"
            f"sys.modules[{library.import_root!r}] = None\n"
            "try:\n"
            f"    import {module}\n"
            "except ImportError as error:\n"
            "    print(error)\n"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        )
        assert f"pip install 'dlmkit[{extra}]'" in result.stdout, result.stdout


def test_import_dlmkit_training_needs_no_optional_library() -> None:
    modules = _loaded_modules_after("import dlmkit.training")

    assert _roots(modules).isdisjoint((*OPTIONAL, "transformers"))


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
    # The samplers import the components they work with (processes,
    # schedules, parameterizations, the ELF state beside the ELF objective),
    # not the subpackages that hold models, data, evaluation or training.
    for name in ("models", "data", "evaluation", "training", "integrations"):
        assert f"dlmkit.{name}" not in loaded, name


def test_every_subpackage_directory_is_listed() -> None:
    """Every public subpackage is listed; a private one (its name starts
    with an underscore) is not, as a private top-level module is not."""
    from importlib.resources import files

    directories = {
        entry.name
        for entry in files("dlmkit").iterdir()
        if entry.is_dir()
        and entry.joinpath("__init__.py").is_file()
        and not entry.name.startswith("_")
    }
    assert directories == set(dlmkit.SUBPACKAGES)
    assert not any(name.startswith("_") for name in dlmkit.SUBPACKAGES)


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
