"""Which device to compute on (private): where a model takes its inputs, and
where to compute float64 values."""

from collections.abc import Iterator

import torch
from torch import nn

from dlmkit.exceptions import IncompatibleComponentsError


def _hooks(hook: object) -> Iterator[object]:
    """An Accelerate hook, or those of a ``SequentialHook``, which may nest."""
    for one in getattr(hook, "hooks", ()):
        yield from _hooks(one)
    yield hook


def model_device(model: nn.Module) -> torch.device:
    """The device on which to create the inputs of ``model``: its ``device``,
    or that of its first parameter, or the CPU.

    transformers gives the first parameter's device as the model's, which is
    ``meta`` while Accelerate offloads that parameter: the parameter is a
    placeholder between calls. The device is then the execution device of the
    first Accelerate hook that has one, in the order of ``model.modules()``
    (the rule by which a Diffusers pipeline finds its execution device under
    sequential offloading): the device to which the hook moves a call's
    inputs, and the weights it loads.

    Raises:
        IncompatibleComponentsError: If the device is ``meta`` and no hook
            names another.
    """
    device = getattr(model, "device", None)
    if not isinstance(device, torch.device):
        first = next(model.parameters(), None)
        device = torch.device("cpu") if first is None else first.device
    if device.type != "meta":
        return device
    for module in model.modules():
        for hook in _hooks(getattr(module, "_hf_hook", None)):
            found = getattr(hook, "execution_device", None)
            if found is not None and torch.device(found).type != "meta":
                return torch.device(found)
    raise IncompatibleComponentsError(
        f"no device to run {type(model).__name__} on: its first parameter is on "
        "the meta device, which holds no values, and no Accelerate hook names the "
        "device its calls run on. Load the model's weights (from_pretrained, with "
        "a device_map to offload some of them)"
    )


def float64_device(device: torch.device) -> torch.device:
    """The device on which to compute float64 values for tensors on ``device``.

    MPS has no float64: there the values are computed on the CPU, and the
    caller moves the float32 result (or the rounded state) back. Every other
    device computes in place.
    """
    return torch.device("cpu") if device.type == "mps" else device
