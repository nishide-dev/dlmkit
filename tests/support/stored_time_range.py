"""The range of training times that a published BD3-LM file stores.

A model carries the two scalars in buffers and gives them to whoever builds
its method, so another value in the file loads with nothing missing,
unexpected or mismatched, and trains another distribution of times. A test of
a known file checks the values, here, on the file.
"""

from pathlib import Path

import torch
from safetensors import safe_open

NAMES = ("sampling_eps_min", "sampling_eps_max")

PUBLISHED_RANGES = {4: (0.45, 0.95), 8: (0.35, 0.85), 16: (0.3, 0.8), 1024: (0.001, 1)}
"""The ranges of the four published files, by block size, as
``docs/models/bd3lm.md`` lists them."""


def check_stored_time_range(file: Path, expected: tuple[float, float]) -> None:
    """Check that the safetensors ``file`` holds the two scalars in float32
    with exactly the float32 values of ``expected``.

    Raises:
        ValueError: If a scalar is missing, or its dtype, shape or value
            differs.
    """
    with safe_open(file, framework="pt") as opened:
        present = set(opened.keys())
        stored = {name: opened.get_tensor(name) for name in NAMES if name in present}
    for name, value in zip(NAMES, expected, strict=True):
        if name not in stored:
            raise ValueError(f"{file.name} has no {name}")
        tensor = stored[name]
        if tensor.dtype != torch.float32:
            raise ValueError(f"{name} is {tensor.dtype}, expected torch.float32")
        if tensor.shape != ():
            raise ValueError(f"{name} has shape {tuple(tensor.shape)}, expected ()")
        if not torch.equal(tensor, torch.tensor(value, dtype=torch.float32)):
            raise ValueError(f"{name} is {tensor.item()}, expected {value} in float32")
