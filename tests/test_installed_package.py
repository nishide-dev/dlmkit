"""Where the tests, and the Python processes they start, import dlmkit from.

``scripts/check_wheel.sh --tests`` runs tests against the wheel installed in a
fresh environment and sets ``DLMKIT_TEST_INSTALLED_WHEEL=1``: there the
package must come from that environment, not from the source tree, or the
run would test the source tree under the environment's dependencies. The
processes that tests start (the DDP runs, the registry checks) do not get
the test process's isolated path, so a child is checked too.

Without the variable the package may be installed either way (the project
environment installs the source tree); only a copy inside the repository
other than ``src/dlmkit`` is refused."""

import os
import subprocess
import sys
from pathlib import Path

import dlmkit

ROOT = Path(__file__).resolve().parents[1]


def check(location: Path) -> None:
    if os.environ.get("DLMKIT_TEST_INSTALLED_WHEEL") == "1":
        assert location.is_relative_to(Path(sys.prefix).resolve()), location
        assert not location.is_relative_to(ROOT), location
    elif location.is_relative_to(ROOT):
        assert location == ROOT / "src" / "dlmkit" / "__init__.py", location


def test_dlmkit_is_imported_from_the_expected_place() -> None:
    check(Path(dlmkit.__file__).resolve())


def test_a_child_process_imports_dlmkit_from_the_expected_place() -> None:
    # As the tests start their processes: the same interpreter and
    # environment, from the repository's root.
    result = subprocess.run(
        [sys.executable, "-c", "import dlmkit; print(dlmkit.__file__)"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    check(Path(result.stdout.strip()).resolve())
