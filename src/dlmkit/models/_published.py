"""Published formats: how a publisher's checkpoint of a ported family is read.

A published format describes how a publisher's repository of a family that
DLMKit ports is read: how its ``config.json`` is recognised (by content: the
``model_type`` and the ``architectures``; ``auto_map`` is never followed and no
publisher code runs), how that configuration becomes the port's network
configuration, how the safetensors' names map to the network's
(``key_mapping``), which presets give the method around the network, and
which repositories at which revisions were checked against the publishers'
outputs.

The formats are listed in ``dlmkit.models._PUBLISHED_FORMATS`` (module
names, next to the list of model classes) and imported the first time a
checkpoint that is not DLMKit's is read, so that ``import dlmkit.models`` does
not import them.
"""

import importlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from transformers import PreTrainedConfig

if TYPE_CHECKING:
    from dlmkit.models.diffusion_language_model import DiffusionLanguageModelConfig

Preset = Callable[..., "DiffusionLanguageModelConfig"]
"""A preset: called with ``network=`` (the network configuration), returns the
composed model's configuration."""


@dataclass(frozen=True)
class KnownCheckpoint:
    """A published repository at the revision whose files were checked
    against the publishers' outputs.

    Attributes:
        name: Its name for :func:`dlmkit.models.load_published`.
        repository: The Hub repository.
        revision: The full commit hash that was checked.
        preset: The name of the preset (in the format's ``presets``) that
            gives this checkpoint's method.
    """

    name: str
    repository: str
    revision: str
    preset: str


@dataclass(frozen=True)
class PublishedFormat:
    """How a publisher's checkpoint of a ported family is read.

    Attributes:
        name: The format's name.
        model_types: The ``model_type`` values of the publisher's
            ``config.json``.
        architectures: The ``architectures`` entries of the publisher's
            ``config.json``; a configuration is recognised when its
            ``model_type`` is one of ``model_types`` and its
            ``architectures`` contain one of these.
        network_config: The port's network configuration of a publisher's
            ``config.json`` (read as a dict); it raises ``ValueError`` for
            options the port does not implement.
        key_mapping: The publisher's tensor names (regular expressions) and the
            network's, for transformers' ``key_mapping``.
        presets: The presets of the methods the family's checkpoints are
            trained with, by name; the first is the format's default. Preset
            names are unique across formats.
        tokenizer_class: The transformers tokenizer class that reads the
            publisher's tokenizer without the publisher's code.
        checkpoints: The checked repositories and revisions.
    """

    name: str
    model_types: tuple[str, ...]
    architectures: tuple[str, ...]
    network_config: Callable[[Mapping[str, Any]], PreTrainedConfig]
    key_mapping: Mapping[str, str]
    presets: Mapping[str, Preset]
    tokenizer_class: str
    checkpoints: tuple[KnownCheckpoint, ...] = ()

    def __post_init__(self) -> None:
        if not self.presets:
            raise ValueError(f"the published format {self.name!r} has no preset")
        for checkpoint in self.checkpoints:
            if checkpoint.preset not in self.presets:
                raise ValueError(
                    f"{checkpoint.name} names the preset {checkpoint.preset!r}, "
                    f"which the format {self.name!r} does not have"
                )

    def matches(self, config: Mapping[str, Any]) -> bool:
        """Whether a publisher's ``config.json`` (as a dict) is of this
        format."""
        architectures = config.get("architectures") or ()
        return config.get("model_type") in self.model_types and any(
            a in self.architectures for a in architectures
        )

    @property
    def default_preset(self) -> str:
        """The name of the format's default preset (the first)."""
        return next(iter(self.presets))

    def describe(self) -> str:
        return (
            f"{self.name} (model_type {' or '.join(map(repr, self.model_types))}, "
            f"architectures {' or '.join(map(repr, self.architectures))})"
        )


def published_formats() -> tuple[PublishedFormat, ...]:
    """The published formats listed in ``dlmkit.models._PUBLISHED_FORMATS``,
    imported on the first call.

    Raises:
        ValueError: If two formats share a name or a preset name.
    """
    global _FORMATS
    if _FORMATS is None:
        names = importlib.import_module("dlmkit.models")._PUBLISHED_FORMATS
        formats = tuple(importlib.import_module(name).FORMAT for name in names)
        _check_unique(formats)
        _FORMATS = formats
    return _FORMATS


_FORMATS: tuple[PublishedFormat, ...] | None = None


def _check_unique(formats: tuple[PublishedFormat, ...]) -> None:
    seen: dict[str, str] = {}
    for fmt in formats:
        for name, kind in [(fmt.name, "format")] + [(p, "preset") for p in fmt.presets]:
            key = f"{kind} {name!r}"
            if key in seen:
                raise ValueError(
                    f"the published formats {seen[key]!r} and {fmt.name!r} both "
                    f"define the {key}"
                )
            seen[key] = fmt.name


def known_checkpoint(name: str) -> tuple[PublishedFormat, KnownCheckpoint]:
    """The format and the known checkpoint of a name.

    Raises:
        KeyError: If no format knows the name.
    """
    for fmt in published_formats():
        for checkpoint in fmt.checkpoints:
            if checkpoint.name == name:
                return fmt, checkpoint
    raise KeyError(name)


def check_published(
    config: Mapping[str, Any],
    read: frozenset[str],
    refused: Mapping[str, object],
    ignored: frozenset[str],
) -> None:
    """Refuse a publisher's configuration with a field that is neither read,
    nor at the value the port implements, nor known to be irrelevant."""
    for key, expected in refused.items():
        value = config.get(key, expected)
        if value != expected:
            raise ValueError(
                f"the published configuration has {key} = {value!r}; the port "
                f"implements only {expected!r}"
            )
    unknown = sorted(set(config) - read - set(refused) - ignored)
    if unknown:
        raise ValueError(
            f"the published configuration has fields the port does not know: "
            f"{unknown}; they may change the network"
        )


def check_loading_info(source: str, name: str, info: Mapping[str, Any]) -> None:
    """Refuse a checkpoint that left parameters missing (transformers
    initialises them at random with only a warning), held unexpected tensors or
    tensors of another shape."""
    problems = {
        kind: sorted(info.get(kind) or ())
        for kind in ("missing_keys", "unexpected_keys", "mismatched_keys")
    }
    if any(problems.values()):
        raise ValueError(
            f"{source} does not fit {name}: "
            + ", ".join(f"{kind} {keys}" for kind, keys in problems.items())
        )


# The network's top-level modules in every port, under the composed model;
# transformers applies the renamings in turn, so the network's names come
# first and this prefix last.
NETWORK_PREFIX = {r"^model\.": "network.model.", r"^lm_head\.": "network.lm_head."}

# Options of from_pretrained that say where the files come from; they are
# used for reading config.json too.
FILE_OPTIONS = (
    "revision",
    "cache_dir",
    "token",
    "local_files_only",
    "proxies",
    "force_download",
    "subfolder",
)
