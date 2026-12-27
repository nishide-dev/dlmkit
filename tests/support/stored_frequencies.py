"""The values of the rotary frequencies that a published DDiT file stores.

A model that carries them in a buffer reads and saves whatever the file
holds, and computes the rotation from the formula: a file whose values
deviate loads with nothing missing, unexpected or mismatched, and predicts as
one whose values do not. A test of a known file checks the values, here, with
the rule and the tolerance of the conversion of the published checkpoints.
"""

from pathlib import Path

import torch
from safetensors import safe_open

from dlmkit.models.ddit._network_call import _check_rotary


def check_stored_frequencies(file: Path, name: str, head_dim: int) -> None:
    """Check that the tensor ``name`` of the safetensors ``file`` is float32
    and holds ``1 / 10000^(2j / head_dim)`` for ``j = 0 .. head_dim / 2 - 1``
    within a relative ``2^-20``, which both float32 expressions of the
    frequencies are.

    Raises:
        ValueError: If the tensor is missing, or its dtype, shape or a value
            differs.
    """
    with safe_open(file, framework="pt") as opened:
        if name not in opened.keys():  # noqa: SIM118 - not a dictionary
            raise ValueError(f"{file.name} has no {name}")
        values = opened.get_tensor(name)
    if values.dtype != torch.float32:
        raise ValueError(f"{name} is {values.dtype}, expected torch.float32")
    _check_rotary(name, values, head_dim)
