"""The root conftest hides the GPUs from a test run that does not choose them,
so that tests (which run on the CPU) create no CUDA context on a shared GPU."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHECK = """
import os

import torch


def test_no_gpu_is_visible() -> None:
    assert os.environ["CUDA_VISIBLE_DEVICES"] == ""
    assert torch.cuda.device_count() == 0
"""


@pytest.mark.parametrize("workers", [0, 2])
def test_a_run_without_the_variable_sees_no_gpu(tmp_path: Path, workers: int) -> None:
    shutil.copy(ROOT / "conftest.py", tmp_path / "conftest.py")
    (tmp_path / "test_check.py").write_text(CHECK)
    environment = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-n",
         str(workers), "--rootdir", str(tmp_path), str(tmp_path)],
        cwd=tmp_path, env=environment, capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert result.returncode == 0, result.stdout


def test_this_run_sees_the_variable() -> None:
    assert "CUDA_VISIBLE_DEVICES" in os.environ
