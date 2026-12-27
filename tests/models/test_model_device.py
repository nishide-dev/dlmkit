"""The device on which samplers and evaluation create a model's inputs when
the first parameter is on the meta device: the execution device of the first
Accelerate hook that has a usable one, in the order of ``modules()``.

The hooks here are stand-ins that hold the attributes read; Accelerate is not
imported. Its own hooks are used in ``tests/extras/accelerate``.
"""

from types import SimpleNamespace
from typing import Any

import pytest
import torch
from torch import nn
from torch.nn.parallel import DataParallel

from dlmkit._devices import model_device
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods.presets import mdlm_method
from dlmkit.models import TransformerModel
from tests.plain.baseline import inputs


def hooked(*devices: Any) -> nn.Sequential:
    """Layers on the meta device, each with a hook of one of ``devices``."""
    layers = [nn.Linear(1, 1, device="meta") for _ in devices]
    for layer, device in zip(layers, devices, strict=True):
        hook(layer, device)
    return nn.Sequential(*layers)


def hook(module: nn.Module, device: Any) -> None:
    vars(module)["_hf_hook"] = SimpleNamespace(execution_device=device)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("cpu", torch.device("cpu")),
        ("cuda:1", torch.device("cuda:1")),
        (torch.device("cuda", 1), torch.device("cuda:1")),
    ],
)
def test_a_string_and_a_device_are_taken(value: Any, expected: torch.device) -> None:
    assert model_device(hooked(value)) == expected


@pytest.mark.parametrize(
    "value", [None, "meta", torch.device("meta"), "disk", -1, 1.5], ids=repr
)
def test_a_value_that_is_no_device_to_run_on_is_passed_over(value: Any) -> None:
    assert model_device(hooked(value, "cpu")) == torch.device("cpu")
    with pytest.raises(IncompatibleComponentsError, match="no device to run"):
        model_device(hooked(value))


def test_an_integer_is_an_index_of_the_accelerator(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """As Accelerate's device maps mean it; without an accelerator it names
    no device, and a later hook answers."""
    model = hooked(1, "cpu")
    monkeypatch.setattr(
        torch.accelerator, "current_accelerator", lambda **_: torch.device("cuda")
    )
    assert model_device(model) == torch.device("cuda:1")
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda **_: None)
    assert model_device(model) == torch.device("cpu")


def test_a_hook_on_the_parent_alone_is_found() -> None:
    model = nn.Sequential(nn.Linear(1, 1, device="meta"))
    hook(model, "cpu")
    assert model_device(model) == torch.device("cpu")


def test_the_first_hook_in_the_order_of_modules_answers() -> None:
    """The parent before its children, the children as registered; the order
    in which ``forward`` calls them is not known here."""
    model = hooked("cuda:1", "cuda:0")
    assert model_device(model) == torch.device("cuda:1")
    hook(model, "cpu")
    assert model_device(model) == torch.device("cpu")


def test_a_hook_on_a_wrapper_alone_is_found_by_the_bound_model() -> None:
    wrapper = DataParallel(TransformerModel(inputs.transformer_network()).to("meta"))
    hook(wrapper, "cpu")
    bound = mdlm_method(mask_token_id=inputs.MASK).bind(wrapper)
    assert bound.device == torch.device("cpu")
