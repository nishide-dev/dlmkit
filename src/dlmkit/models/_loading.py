"""What the overridden ``from_pretrained`` methods and the conversions of
published checkpoints share (private)."""

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file

HUB_OPTIONS = ("cache_dir", "token", "local_files_only", "proxies")
"""Options of ``from_pretrained`` passed on to the reading of a referenced
pretrained part. ``revision`` is not among them: it names the revision of the
outer checkpoint, and a referenced part has its own pinned revision."""


def hub_options(kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """The Hub options among the keyword arguments of ``from_pretrained``."""
    return {key: kwargs[key] for key in HUB_OPTIONS if key in kwargs}


def load_with_info(
    load: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]
) -> tuple[Any, dict[str, Any]]:
    """Call transformers' ``from_pretrained`` asking for the loading info, so
    that the caller can see the missing keys; returns ``(model, info)``. The
    caller returns the info only when its own caller asked for it."""
    model, info = load(*args, **{**kwargs, "output_loading_info": True})
    return model, info


def _read(path: Path) -> dict[str, Any]:
    if path.suffix == ".safetensors":
        return dict(load_file(path))
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(loaded, Mapping):
        raise ValueError(f"{path} does not hold a mapping of tensors")
    return dict(loaded)
