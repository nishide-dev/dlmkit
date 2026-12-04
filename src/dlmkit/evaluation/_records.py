"""Turning evaluation records into JSON values, and the hashes that identify
what produced a number."""

import hashlib
import json
import math
from collections.abc import Mapping
from typing import Any

import torch


def to_json_value(value: Any, path: str = "$") -> Any:
    """``value`` as JSON values, recursively.

    Mappings with string keys become objects, lists and tuples become arrays;
    ``None``, booleans, integers and strings are kept; a float is kept when
    finite and written as the string ``"nan"``, ``"inf"`` or ``"-inf"``
    otherwise (JSON has no such numbers). A tensor becomes its value (a
    number for one element, nested lists otherwise; floats as above), and a
    NumPy scalar its Python value (``.item()``), without importing NumPy.

    Raises:
        TypeError: For any other value, or a mapping key that is not a
            string, naming the path of the offending value (``$`` is the
            root, ``.key`` a mapping entry, ``[i]`` a list entry).
    """
    if value is None or isinstance(value, bool | str):
        return value
    if isinstance(value, int):
        return int(value)
    if isinstance(value, float):
        return float(value) if math.isfinite(value) else repr(float(value))
    if isinstance(value, torch.Tensor):
        return to_json_value(value.detach().to("cpu").tolist(), path)
    if type(value).__module__ == "numpy" and hasattr(value, "item"):
        return to_json_value(value.item(), path)
    if isinstance(value, Mapping):
        result = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{path}: a mapping key must be a string, got {key!r}")
            result[key] = to_json_value(item, f"{path}.{key}")
        return result
    if isinstance(value, list | tuple):
        return [to_json_value(item, f"{path}[{i}]") for i, item in enumerate(value)]
    raise TypeError(
        f"{path}: {type(value).__name__} is not a JSON value (a number, a "
        "string, a boolean, None, a tensor, or a list or mapping of these)"
    )


def json_sha256(value: Any) -> str:
    """The SHA-256 of the canonical JSON of ``value`` (:func:`to_json_value`,
    sorted keys, no spaces): equal for equal content, whatever the order of
    mapping entries."""
    text = json.dumps(
        to_json_value(value), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def generator_state_sha256(generator: torch.Generator) -> str:
    """The SHA-256 of a generator's state: differs once it has drawn."""
    state = generator.get_state().detach().to("cpu").contiguous()
    return hashlib.sha256(state.numpy().tobytes()).hexdigest()


def weights_sha256(model: torch.nn.Module) -> str:
    """The SHA-256 of a model's ``state_dict()``.

    What it covers, exactly: the entries of ``model.state_dict()`` in sorted
    order of their names; for each, the name (UTF-8), a zero byte, the dtype
    and the shape as text, a zero byte, and the raw bytes of the tensor
    copied contiguously to the CPU. Parameters and persistent buffers are
    included; non-persistent buffers (not in the state dict) are not; a tied
    tensor counts under each of its names. The order in which modules
    register their tensors does not matter. The cost is one read (and a CPU
    copy) of every entry: for a model of several GB, seconds to minutes.
    """
    digest = hashlib.sha256()
    state = model.state_dict()
    for name in sorted(state):
        tensor = state[name].detach().to("cpu").contiguous()
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(f"{tensor.dtype}{tuple(tensor.shape)}".encode() + b"\0")
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()
