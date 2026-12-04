"""What the overridden ``from_pretrained`` methods share (private)."""

from collections.abc import Callable, Mapping
from typing import Any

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
