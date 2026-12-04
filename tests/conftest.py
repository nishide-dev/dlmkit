"""Fixtures shared by the tests of the components."""

from collections.abc import Callable

import pytest
import torch
from torch import nn


@pytest.fixture
def randomize_parameters() -> Callable[[nn.Module], nn.Module]:
    """Return a function that overwrites every parameter with seeded noise.

    The stand-in networks start with a zero output layer, so a fresh one
    predicts uniformly. Tests that need an informative prediction randomize
    the parameters, so that they check how inputs are wired, independent of
    initialization.
    """

    def randomize(module: nn.Module) -> nn.Module:
        generator = torch.Generator().manual_seed(0)
        with torch.no_grad():
            for param in module.parameters():
                param.copy_(0.2 * torch.randn(param.shape, generator=generator))
        return module

    return randomize
