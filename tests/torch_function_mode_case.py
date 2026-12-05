"""A test that leaves a default device set, run in a child pytest by
``test_torch_function_modes.py`` with the repository's configuration and
conftest files. The suite does not collect this file (its name does not
match ``test_*.py``); the child names it explicitly."""

import torch


def test_leaves_a_default_device() -> None:
    torch.set_default_device("cpu")


def test_scopes_a_default_device() -> None:
    with torch.device("cpu"):
        assert torch.zeros(1).device == torch.device("cpu")
