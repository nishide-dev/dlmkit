"""Where the tests import dlmkit from.

The project environment installs the package from the source tree (``src/``).
``scripts/check_wheel.sh --tests`` runs tests against the wheel installed in a
fresh environment instead, and sets ``DLMKIT_TEST_INSTALLED_WHEEL=1``: there
the package must come from that environment, not from the source tree, or
the run would test the source tree under the environment's dependencies."""

import os
import sys
from pathlib import Path

import dlmkit

ROOT = Path(__file__).resolve().parents[1]


def test_dlmkit_is_imported_from_the_expected_place() -> None:
    location = Path(dlmkit.__file__).resolve()
    if os.environ.get("DLMKIT_TEST_INSTALLED_WHEEL") == "1":
        assert location.is_relative_to(Path(sys.prefix).resolve()), location
        assert not location.is_relative_to(ROOT), location
    else:
        assert location.is_relative_to(ROOT / "src"), location
