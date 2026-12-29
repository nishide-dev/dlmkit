"""Importing optional libraries: a missing one names the extra to install."""

import sys
from pathlib import Path

import pytest

from dlmkit import _optional


@pytest.fixture
def fake_library(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> str:
    """Register an importable package, ``dlmkit_fake_optional``, with a
    submodule ``present``, as an optional library of the extra ``fake``."""
    package = tmp_path / "dlmkit_fake_optional"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "present.py").write_text("VALUE = 1\n")
    (package / "broken.py").write_text("import dlmkit_fake_dependency\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    library = _optional.OptionalLibrary(
        "dlmkit-fake-optional", "dlmkit_fake_optional", "fake"
    )
    monkeypatch.setattr(
        _optional, "OPTIONAL_LIBRARIES", (*_optional.OPTIONAL_LIBRARIES, library)
    )
    for name in list(sys.modules):
        if name.startswith("dlmkit_fake_optional"):
            monkeypatch.delitem(sys.modules, name)
    return library.import_root


def test_an_installed_library_is_imported(fake_library: str) -> None:
    module = _optional.import_optional(f"{fake_library}.present")

    assert module.VALUE == 1


def test_a_missing_library_names_its_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    # None in sys.modules makes the import fail as if peft were not installed.
    monkeypatch.setitem(sys.modules, "peft", None)

    with pytest.raises(
        ImportError, match=r"pip install 'dlmkit-torch\[peft\]'"
    ) as caught:
        _optional.import_optional("peft")

    assert isinstance(caught.value.__cause__, ModuleNotFoundError)
    assert type(caught.value) is ImportError


def test_a_missing_submodule_is_not_reported_as_a_missing_extra(
    fake_library: str,
) -> None:
    with pytest.raises(ModuleNotFoundError) as caught:
        _optional.import_optional(f"{fake_library}.absent")

    assert caught.value.name == f"{fake_library}.absent"


def test_a_broken_dependency_of_the_library_propagates(fake_library: str) -> None:
    with pytest.raises(ModuleNotFoundError) as caught:
        _optional.import_optional(f"{fake_library}.broken")

    assert caught.value.name == "dlmkit_fake_dependency"


def test_an_unregistered_library_is_refused() -> None:
    with pytest.raises(KeyError, match="not a registered optional library"):
        _optional.import_optional("json")


def test_lm_eval_is_named_by_its_own_extra(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "lm_eval", None)

    with pytest.raises(ImportError, match=r"pip install 'dlmkit-torch\[lm-eval\]'"):
        _optional.import_optional("lm_eval")
