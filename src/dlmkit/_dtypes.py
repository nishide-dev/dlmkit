"""The dtype boundary between the components and the modules that hold weights
(private).

States reach a module that holds weights (the network, a representation's
``decode_logits`` or ``unembed_logits``) in the clean state's dtype when that
dtype is a low precision (bf16, fp16); the arithmetic of the components stays
in float32 or higher. float32 and float64 values are never changed here.
"""

import torch
from torch import Tensor

LOW_PRECISION = (torch.bfloat16, torch.float16)
"""The floating-point dtypes below float32 that the boundary handles."""


def to_module_input(value: Tensor, state_dtype: torch.dtype) -> Tensor:
    """``value`` in ``state_dtype`` when that is a low precision, else unchanged.

    For a module whose input is the clean state's dtype: a float32 (or
    higher) intermediate of the components' arithmetic is rounded to a bf16 or
    fp16 state's dtype before the module is called.
    """
    if state_dtype in LOW_PRECISION and value.dtype != state_dtype:
        return value.to(state_dtype)
    return value


def at_least_float32(value: Tensor) -> Tensor:
    """``value`` in float32 when it is a low precision, else unchanged."""
    return value.float() if value.dtype in LOW_PRECISION else value
