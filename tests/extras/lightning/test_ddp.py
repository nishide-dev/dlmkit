"""DDP on the CPU (gloo, two processes): the two processes draw different
numbers, and their gradients are synchronised, because the loss is computed
inside the model's ``forward``, which DDP wraps.

The run starts processes; deselect it with ``-m "not ddp"`` on a platform
that cannot start them.
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest
import torch

from dlmkit.training._seeds import seeded_step

SCRIPT = Path(__file__).with_name("ddp_script.py")


def _script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("ddp_script", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _local_gradients(script: ModuleType, rank: int) -> dict[str, torch.Tensor]:
    """The gradient of one process's loss alone, at the first step."""
    model = script.build().train()
    parts = ("train", script.SEED, 0, rank, 0)
    with seeded_step(parts, torch.device("cpu")) as generator:
        loss = model(**script.batch(), generator=generator).loss
    loss.backward()
    return {n: p.grad for n, p in model.named_parameters() if p.grad is not None}


@pytest.mark.ddp
def test_ddp_synchronises_the_gradients_of_processes_that_draw_differently(
    tmp_path: Path,
) -> None:
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    for name in ("MASTER_ADDR", "MASTER_PORT", "LOCAL_RANK", "NODE_RANK"):
        environment.pop(name, None)
    result = subprocess.run(
        [sys.executable, str(SCRIPT), str(tmp_path)],
        env=environment,
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    steps = [torch.load(tmp_path / f"step-rank{r}.pt") for r in (0, 1)]
    weights = [torch.load(tmp_path / f"weights-rank{r}.pt") for r in (0, 1)]

    # The processes drew different times and noise: their losses differ.
    assert not torch.equal(steps[0]["loss"], steps[1]["loss"])
    # The gradients are the same in both, the mean of each process's own.
    script = _script()
    local = [_local_gradients(script, rank) for rank in (0, 1)]
    assert steps[0]["grads"].keys() == steps[1]["grads"].keys() == local[0].keys()
    differ = False
    for name, grad in steps[0]["grads"].items():
        assert torch.equal(grad, steps[1]["grads"][name]), name
        mean = (local[0][name] + local[1][name]) / 2
        torch.testing.assert_close(grad, mean, rtol=1e-5, atol=1e-7)
        differ = differ or not torch.equal(local[0][name], local[1][name])
    assert differ
    # And the weights after the step are the same.
    assert all(torch.equal(weights[0][k], weights[1][k]) for k in weights[0])
