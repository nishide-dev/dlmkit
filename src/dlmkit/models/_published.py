"""Published formats: reading a publisher's checkpoint with
``DiffusionLanguageModel.from_pretrained``.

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
import logging
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from transformers import PreTrainedConfig

if TYPE_CHECKING:
    from dlmkit.models.diffusion_language_model import DiffusionLanguageModelConfig

logger = logging.getLogger("dlmkit.models")

Preset = Callable[..., "DiffusionLanguageModelConfig"]
"""A preset: called with ``network=`` (the network configuration), returns the
composed model's configuration."""

Method = Literal["config", "preset", "repository", "format_default"]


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


@dataclass(frozen=True)
class CheckpointOrigin:
    """Where a model read from a publisher's checkpoint came from, and how
    its method was chosen (``model.checkpoint_origin`` and
    ``loading_info["checkpoint_origin"]``).

    Attributes:
        format: The published format's name.
        source: What was passed to ``from_pretrained`` (a Hub repository or a
            local path), as a string.
        revision: The revision passed to ``from_pretrained``; None when none
            was.
        commit: The commit whose files were read, when the source is a Hub
            repository and the revision could be resolved; None otherwise
            (a local directory, for instance).
        verified: True when the source is a Hub repository and the commit read
            is the revision of one of the format's known checkpoints of that
            repository: the files are the ones checked against the
            publishers' outputs. It says nothing about the method.
        verified_name: That known checkpoint's name; None when not verified.
        method: How the method was chosen: ``"config"`` (a configuration was
            passed), ``"preset"`` (a preset was passed), ``"repository"``
            (the preset of a known repository) or ``"format_default"`` (the
            format's default preset, a guess).
        preset: The name of the preset used; None for ``"config"`` and for a
            preset passed as a function without a registered name.
    """

    format: str
    source: str
    revision: str | None
    commit: str | None
    verified: bool
    verified_name: str | None
    method: Method
    preset: str | None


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


@dataclass(frozen=True)
class PublishedLoad:
    """What ``from_pretrained`` passes to transformers for a publisher's
    checkpoint, and the origin it records."""

    format: PublishedFormat
    config: "DiffusionLanguageModelConfig"
    key_mapping: dict[str, str]
    revision: str | None
    origin: CheckpointOrigin


def _resolve_revision(source: str, options: Mapping[str, Any]) -> str | None:
    """The revision of a Hub repository resolved to its commit, as transformers'
    ``from_pretrained`` resolves it (falling back on the requested revision
    when it cannot be resolved; the loading itself then reports why)."""
    from huggingface_hub import resolve_revision

    try:
        return resolve_revision(
            source,
            revision=options.get("revision"),
            local_files_only=bool(options.get("local_files_only", False)),
            cache_dir=options.get("cache_dir"),
            token=options.get("token"),
        )
    except Exception:
        return options.get("revision")


def plan(
    source: str | os.PathLike[str],
    kwargs: dict[str, Any],
    preset: "str | Preset | None",
    own_model_type: str,
) -> PublishedLoad | None:
    """How to read ``source``: None for a DLMKit checkpoint (or anything
    whose ``config.json`` has no ``model_type``, which transformers handles as
    usual), or the load of a publisher's checkpoint.

    Raises:
        TypeError: For ``preset`` with a DLMKit checkpoint, or ``key_mapping``
            with a publisher's checkpoint.
        ValueError: For a ``model_type`` that is neither DLMKit's nor a
            published format's, a configuration two formats claim, or a
            preset the format does not have.
    """
    path = os.fspath(source)
    local = os.path.exists(path)
    file_options = {key: kwargs[key] for key in FILE_OPTIONS if key in kwargs}
    requested = file_options.get("revision")
    revision = requested if local else _resolve_revision(path, file_options)
    if revision is not None:
        file_options["revision"] = revision
    try:
        raw, _ = PreTrainedConfig.get_config_dict(path, **file_options)
    except OSError:
        # No readable config.json: transformers' own loading decides (a
        # configuration may be passed, and it reports a missing file itself).
        if preset is not None:
            raise
        return None
    model_type = raw.get("model_type")
    if model_type is None or model_type == own_model_type:
        if preset is not None:
            raise TypeError(
                f"preset applies to publishers' checkpoints, and {path} is not one "
                f"(model_type {model_type!r}); a DLMKit checkpoint holds its "
                "method: load it and use model.swap(...) or set "
                "model.config.sampler"
            )
        return None
    fmt = _recognise(raw, path, preset)
    if "key_mapping" in kwargs:
        raise TypeError(
            f"{path} is a published {fmt.name} checkpoint, whose key_mapping is "
            "the format's; do not pass key_mapping"
        )
    network = fmt.network_config(raw)
    config = kwargs.get("config")
    checkpoint = None if local else _checkpoint_of(fmt, path)
    method: Method
    name: str | None
    if config is not None:
        from dlmkit.models.diffusion_language_model import (
            DiffusionLanguageModelConfig,
        )

        if not isinstance(config, DiffusionLanguageModelConfig):
            raise TypeError(
                f"config must be a DiffusionLanguageModelConfig, got "
                f"{type(config).__name__}"
            )
        method, name = "config", None
    else:
        if preset is not None:
            method = "preset"
            name, build = _preset(fmt, preset)
        elif checkpoint is not None:
            method, name = "repository", checkpoint.preset
            build = fmt.presets[name]
        else:
            method, name = "format_default", fmt.default_preset
            build = fmt.presets[name]
        config = build(network=network)
    commit = getattr(revision, "resolved", None) if not local else None
    verified = (
        checkpoint is not None and commit is not None and commit == checkpoint.revision
    )
    origin = CheckpointOrigin(
        format=fmt.name,
        source=path,
        revision=requested,
        commit=commit,
        verified=verified,
        verified_name=checkpoint.name if verified and checkpoint else None,
        method=method,
        preset=name,
    )
    return PublishedLoad(
        fmt, config, {**fmt.key_mapping, **NETWORK_PREFIX}, revision, origin
    )


def _recognise(
    raw: Mapping[str, Any], source: str, preset: "str | Preset | None"
) -> PublishedFormat:
    formats = published_formats()
    found = [fmt for fmt in formats if fmt.matches(raw)]
    if len(found) > 1 and isinstance(preset, str):
        found = [fmt for fmt in found if preset in fmt.presets] or found
    if len(found) == 1:
        return found[0]
    if found:
        presets = sorted(p for fmt in found for p in fmt.presets)
        raise ValueError(
            f"{source}: config.json is claimed by the published formats "
            f"{', '.join(fmt.name for fmt in found)}; choose one with preset= "
            f"(one of {', '.join(presets)})"
        )
    raise ValueError(
        f"{source}: config.json has model_type {raw.get('model_type')!r} and "
        f"architectures {raw.get('architectures')!r}, which DLMKit does not read. "
        "DiffusionLanguageModel.from_pretrained reads DLMKit checkpoints "
        "(model_type 'dlmkit_diffusion_language_model') and the published "
        f"formats: {'; '.join(fmt.describe() for fmt in formats)}"
    )


def _checkpoint_of(fmt: PublishedFormat, repository: str) -> KnownCheckpoint | None:
    for checkpoint in fmt.checkpoints:
        if checkpoint.repository == repository:
            return checkpoint
    return None


def _preset(fmt: PublishedFormat, preset: "str | Preset") -> tuple[str | None, Preset]:
    if isinstance(preset, str):
        if preset not in fmt.presets:
            raise ValueError(
                f"the published format {fmt.name} has no preset {preset!r}; its "
                f"presets: {', '.join(fmt.presets)}"
            )
        return preset, fmt.presets[preset]
    for name, known in fmt.presets.items():
        if known is preset:
            return name, preset
    return None, preset


def log_origin(origin: CheckpointOrigin) -> None:
    """One INFO line when the files are not verified or the method was
    guessed."""
    if origin.verified and origin.method != "format_default":
        return
    files = (
        f"verified as {origin.verified_name}"
        if origin.verified
        else "not a verified checkpoint"
    )
    method = (
        f"method from the format's default preset {origin.preset!r} (pass preset= "
        "to choose another)"
        if origin.method == "format_default"
        else f"method from {origin.method}"
    )
    logger.info(
        "Read %s as a published %s checkpoint (%s); %s",
        origin.source,
        origin.format,
        files,
        method,
    )
