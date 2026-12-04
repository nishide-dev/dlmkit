"""Where to compute float64 values for a device (private)."""

import torch


def float64_device(device: torch.device) -> torch.device:
    """The device on which to compute float64 values for tensors on ``device``.

    MPS has no float64: there the values are computed on the CPU, and the
    caller moves the float32 result (or the rounded state) back. Every other
    device computes in place.
    """
    return torch.device("cpu") if device.type == "mps" else device
