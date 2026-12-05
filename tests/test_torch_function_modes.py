"""No test leaves a torch function mode active for the tests after it.

``torch.set_default_device`` (with any device, ``"cpu"`` included) pushes a
torch function mode that stays active until ``set_default_device(None)``.
While a mode is active, ``torch.nn.functional.cross_entropy`` dispatches
through the mode back to the module attribute ``cross_entropy``, so a test
that replaces that attribute to record its calls sees each call twice. The
tests that record calls then fail only when such a test ran before them in
the same process, which pytest-xdist decides anew on every run.

These tests run pytest in a child process with the repository's
configuration and conftest files.
"""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CASE = ROOT / "tests" / "torch_function_mode_case.py"
DEFAULT_DEVICE_TEST = (
    "tests/schedules/test_time_grids.py::"
    "test_linear_grid_ending_at_zero_ignores_the_default_device"
)
RECORDING_TESTS = [
    "tests/test_low_precision.py::"
    "test_the_rounding_cross_entropy_is_computed_in_float32",
    "tests/test_low_precision.py::test_float64_rounding_logits_keep_float64",
]


def _pytest(basetemp: Path, *arguments: str) -> str:
    """Run pytest in one child process from the repository root; return its
    exit code and output."""
    environment = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("PYTEST_") and k != "DLMKIT_TEST_EXTRAS"
    }
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-p",
            "no:cacheprovider",
            f"--basetemp={basetemp}",
            *arguments,
        ],
        cwd=ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    return f"exit {result.returncode}\n{result.stdout}{result.stderr}"


def test_the_recording_tests_pass_after_the_default_device_test(
    tmp_path: Path,
) -> None:
    # The order in which they failed in CI, in one process.
    output = _pytest(tmp_path / "basetemp", DEFAULT_DEVICE_TEST, *RECORDING_TESTS)

    assert output.startswith("exit 0\n") and "3 passed" in output, output


def test_a_test_that_leaves_a_default_device_errors(tmp_path: Path) -> None:
    output = _pytest(tmp_path / "basetemp", str(CASE))

    assert output.startswith("exit 1\n"), output
    # The call phase passes; the teardown reports the leaked mode.
    assert "2 passed, 1 error" in output, output
    assert "ERROR at teardown of test_leaves_a_default_device" in output, output
    assert "left a torch function mode active" in output, output
