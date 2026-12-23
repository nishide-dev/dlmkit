"""Optional libraries and the extras that install them (private).

Code that uses an optional library imports it through :func:`import_optional`
when the feature is used, never at module import time, so that ``import
dlmkit`` and its subpackages work without any extra installed. A missing
library then fails with an ``ImportError`` that names the extra to install.

The table is written as literals and this module imports the standard library
only; the packaging tests check the table against the extras that
``pyproject.toml`` declares.
"""

import importlib
from dataclasses import dataclass
from types import ModuleType


@dataclass(frozen=True)
class OptionalLibrary:
    """A library that one extra of ``dlmkit`` installs.

    Attributes:
        distribution: The name it is installed under.
        import_root: The top-level module it is imported as.
        extra: The extra of ``dlmkit`` that installs it.
    """

    distribution: str
    import_root: str
    extra: str


OPTIONAL_LIBRARIES = (
    OptionalLibrary("accelerate", "accelerate", "accelerate"),
    OptionalLibrary("lightning", "lightning", "lightning"),
    OptionalLibrary("diffusers", "diffusers", "diffusers"),
    OptionalLibrary("peft", "peft", "peft"),
    OptionalLibrary("datasets", "datasets", "datasets"),
    OptionalLibrary("lm-eval", "lm_eval", "lm-eval"),
    OptionalLibrary("mauve-text", "mauve", "mauve"),
)

EXTRA_ALIASES = {"eval": "lm-eval"}
"""Extras that install another extra and nothing else, by the extra they
install: ``eval`` is the earlier name of ``lm-eval``, kept so that existing
installations still resolve."""


MODULES_WITH_EXTRAS = {
    "dlmkit.training._lightning": "lightning",
    "dlmkit.training._plain_trainer": "accelerate",
    "dlmkit.integrations.diffusers._scheduler": "diffusers",
    "dlmkit.integrations.lm_eval._harness": "lm-eval",
}
"""The private modules that import an optional library when they are
imported (a class derives from one of its classes), with the extra they need.
Their package imports each only when one of its names is first used; every
other module of ``dlmkit`` imports without any extra."""


def _library(import_root: str) -> OptionalLibrary:
    for library in OPTIONAL_LIBRARIES:
        if library.import_root == import_root:
            return library
    raise KeyError(f"{import_root} is not a registered optional library")


def import_optional(module: str) -> ModuleType:
    """Import ``module`` of an optional library, naming its extra if missing.

    Only a ``ModuleNotFoundError`` for the library's top-level module itself
    means that the library is not installed; it becomes an ``ImportError``
    that names the extra, chained to the original. Any other failure (a
    missing submodule of an installed library, a library that fails to import
    one of its own dependencies) propagates unchanged: installing the extra
    would not fix it.

    Args:
        module: A module of a registered optional library, such as
            ``"peft"`` or ``"lightning.pytorch"``.

    Returns:
        The imported module.

    Raises:
        KeyError: If the top-level module is not a registered optional library.
        ImportError: If the library is not installed.
    """
    library = _library(module.partition(".")[0])
    try:
        return importlib.import_module(module)
    except ModuleNotFoundError as error:
        if error.name != library.import_root:
            raise
        raise ImportError(
            f"this feature of dlmkit needs {library.distribution}, which is not "
            f"installed; install the extra '{library.extra}': "
            f"pip install 'dlmkit[{library.extra}]'"
        ) from error
