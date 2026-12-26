"""Which device to compute on (private): where a model takes its inputs, and
where to compute float64 values."""

from collections.abc import Iterator

import torch
from torch import nn

from dlmkit.exceptions import IncompatibleComponentsError


def accelerate_hooks(hook: object) -> Iterator[object]:
    """An Accelerate hook, or those of a ``SequentialHook``, which may nest."""
    for one in getattr(hook, "hooks", ()):
        yield from accelerate_hooks(one)
    yield hook


def _usable(value: object) -> torch.device | None:
    """A hook's execution device, or None when it names no device to run on.

    An integer is an index of the current accelerator, as in Accelerate's
    device maps, and names nothing where there is none.
    """
    try:
        if isinstance(value, int):
            accelerator = torch.accelerator.current_accelerator(check_available=True)
            if accelerator is None:
                return None
            device = torch.device(accelerator.type, value)
        elif isinstance(value, str | torch.device):
            device = torch.device(value)
        else:
            return None
    except RuntimeError:  # not the name of a device, or a negative index
        return None
    return None if device.type == "meta" else device


def model_device(model: nn.Module, wrapper: nn.Module | None = None) -> torch.device:
    """The device on which to create the inputs of ``model``: its ``device``,
    or that of its first parameter, or the CPU.

    transformers gives the first parameter's device as the model's, which is
    ``meta`` while Accelerate offloads that parameter: the parameter is a
    placeholder between calls. The device is then the execution device of the
    first Accelerate hook that has a usable one, in the order of ``modules()``
    of ``wrapper`` (the model as it is called, by default ``model``).

    This is a rule of thumb, the one by which a Diffusers pipeline finds its
    execution device under sequential offloading. It suits a model that
    Accelerate dispatched, whose own hook names the main device, or one
    offloaded to a single device. It is not the input device in general:
    ``modules()`` is the order of registration, not of the calls, and the
    hooks of a model on several devices can name different ones. Pass a
    ``device`` to the sampler where the rule does not hold.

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
    for module in (model if wrapper is None else wrapper).modules():
        for hook in accelerate_hooks(getattr(module, "_hf_hook", None)):
            found = _usable(getattr(hook, "execution_device", None))
            if found is not None:
                return found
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
