"""The values of a checkpoint's tensors that a model does not hold.

transformers drops the tensors named in ``_keys_to_ignore_on_load_unexpected``
from the loading information and never looks at their values, so a load with
nothing missing or unexpected says nothing about them. A test of a known file
checks them against the values it expects, here.
"""

from collections.abc import Mapping
from pathlib import Path

import torch
from safetensors import safe_open
from torch import Tensor


def check_ignored_tensors(
    file: Path, held: set[str], expected: Mapping[str, Tensor]
) -> None:
    """Check that the tensors of the safetensors ``file`` that the model does
    not hold (``held``: the names it does) are exactly those of ``expected``,
    with the same dtype, shape and values, bit for bit.

    Raises:
        AssertionError: If a name, dtype, shape or value differs.
    """
    with safe_open(file, framework="pt") as opened:
        names = set(opened.keys()) - held
        if names != set(expected):
            raise AssertionError(
                f"the tensors the model does not hold are {sorted(names)}, "
                f"expected {sorted(expected)}"
            )
        for name, value in expected.items():
            found = opened.get_tensor(name)
            if found.dtype != value.dtype or found.shape != value.shape:
                raise AssertionError(
                    f"{name} is {found.dtype} {tuple(found.shape)}, expected "
                    f"{value.dtype} {tuple(value.shape)}"
                )
            # The bytes: torch.equal takes 0.0 and -0.0 as equal.
            if not torch.equal(found.view(torch.uint8), value.view(torch.uint8)):
                raise AssertionError(f"{name} does not have the expected values")
