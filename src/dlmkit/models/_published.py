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
        verified: True when the source is a Hub repository, the commit read is
            the revision of one of the format's known checkpoints of that
            repository, and the files read are the ones that were checked: the
            safetensors at the repository's root, without a variant (no
            ``subfolder``, ``variant`` or ``use_safetensors=False``). It says
            nothing about the method.
        verified_name: That known checkpoint's name; None when not verified.
        method: How the method was chosen: ``"config"`` (a configuration was
            passed), ``"preset"`` (a preset was passed), ``"repository"``
            (the preset of a known repository) or ``"format_default"`` (the
            format's default preset, a guess).
        preset: The name of the preset used; None for ``"config"`` and for a
            preset passed as a function without a registered name.
        subfolder: The ``subfolder`` passed to ``from_pretrained`` (``""``
            when none was).
        variant: The ``variant`` passed to ``from_pretrained``; None when none
            was.
    """

    format: str
    source: str
    revision: str | None
    commit: str | None
    verified: bool
    verified_name: str | None
    method: Method
    preset: str | None
    subfolder: str = ""
    variant: str | None = None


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


# The keyword arguments that ``PreTrainedModel.from_pretrained`` consumes
# itself (its named parameters and the options it takes out of ``**kwargs``
# before reading the configuration, transformers 5.26
# ``modeling_utils.py:3952-3967`` and ``:4198-4231``). When no configuration
# object is given, transformers passes the others to
# ``config_class.from_pretrained(..., return_unused_kwargs=True)``, which
# applies those naming configuration attributes to the configuration and
# returns the rest for the model's constructor (``modeling_utils.py:4331-4347``,
# ``configuration_utils.py:1077-1118``). ``attn_implementation`` and
# ``experts_implementation`` are also left to transformers, which reads them
# from the keyword arguments after the configuration (``:4357-4361``).
FROM_PRETRAINED_OPTIONS = frozenset(
    {
        "config",
        "cache_dir",
        "ignore_mismatched_sizes",
        "force_download",
        "local_files_only",
        "token",
        "revision",
        "use_safetensors",
        "weights_only",
        "fusion_config",
        "disable_mmap",
        "state_dict",
        "proxies",
        "tqdm_class",
        "output_loading_info",
        "_from_pipeline",
        "_from_auto",
        "dtype",
        "torch_dtype",
        "device_map",
        "max_memory",
        "offload_folder",
        "offload_buffers",
        "quantization_config",
        "subfolder",
        "_commit_hash",
        "variant",
        "adapter_kwargs",
        "adapter_name",
        "generation_config",
        "gguf_file",
        "distributed_config",
        "device_mesh",
        "tp_plan",
        "tp_size",
        "trust_remote_code",
        "allow_all_kernels",
        "use_kernels",
        "kernel_config",
        "kernels_mode",
        "key_mapping",
        "mirror",
        "_fast_init",
        "low_cpu_mem_usage",
        "from_tf",
        "from_flax",
        "offload_state_dict",
        "attn_implementation",
        "experts_implementation",
    }
)


@dataclass(frozen=True)
class PublishedLoad:
    """What ``from_pretrained`` passes to transformers for a publisher's
    checkpoint, and the origin it records.

    Attributes:
        format: The published format.
        options: The keyword arguments for transformers' ``from_pretrained``:
            the caller's, with the configuration (an object, or the caller's
            path), the format's ``key_mapping``, the resolved revision and,
            when no configuration was given, the configuration overrides
            taken out (they are applied to the configuration, as transformers
            applies them).
        origin: The recorded origin.
    """

    format: PublishedFormat
    options: dict[str, Any]
    origin: CheckpointOrigin


def _resolve_revision(source: str, options: Mapping[str, Any]) -> str:
    """The revision of a Hub repository resolved to its commit
    (``huggingface_hub.resolve_revision``: the Hub, or the local cache when the
    Hub cannot be reached or ``local_files_only`` is set). Its errors are
    raised."""
    from huggingface_hub import resolve_revision

    return resolve_revision(
        source,
        revision=options.get("revision"),
        local_files_only=bool(options.get("local_files_only", False)),
        cache_dir=options.get("cache_dir"),
        token=options.get("token"),
    )


def _is_adapter(source: str, options: Mapping[str, Any]) -> bool:
    """Whether transformers would read ``source`` as a PEFT adapter (it does so
    only when peft is installed, ``integrations/peft.py:661-680``)."""
    from transformers.utils import is_peft_available

    if not is_peft_available():
        return False
    from transformers.utils.peft_utils import find_adapter_config_file

    keys = ("cache_dir", "proxies", "subfolder", "revision", "token")
    return (
        find_adapter_config_file(
            source,
            force_download=bool(options.get("force_download", False)),
            local_files_only=bool(options.get("local_files_only", False)),
            **{key: options[key] for key in keys if key in options},
        )
        is not None
    )


def plan(
    source: str | os.PathLike[str],
    kwargs: dict[str, Any],
    preset: "str | Preset | None",
    own_model_type: str,
) -> PublishedLoad | None:
    """How to read ``source``: None when transformers reads it as it would
    without DLMKit (a DLMKit checkpoint, a PEFT adapter, a configuration
    given for a checkpoint that is not of a published format, a
    ``config.json`` without ``model_type``, a Hub revision that cannot be
    resolved), or the load of a publisher's checkpoint.

    A preset's name chooses its format: the checkpoint is then converted with
    that format whatever its ``model_type`` and ``architectures`` say (the
    configuration conversion still refuses what the port does not implement).
    Without one, the format is recognised from ``config.json``.

    Raises:
        TypeError: For ``preset`` with a DLMKit checkpoint or a PEFT adapter,
            ``key_mapping`` with a publisher's checkpoint, or a ``config`` that
            is neither a configuration, a path nor None.
        ValueError: For a ``model_type`` that is neither DLMKit's nor a
            published format's (when no configuration is given), a
            configuration two formats claim, a preset no format has, or a
            preset function that does not return the converted network.
    """
    from dlmkit.models.diffusion_language_model import DiffusionLanguageModelConfig

    path = os.fspath(source)
    local = os.path.exists(path)
    config = kwargs.get("config")
    if config is not None and not isinstance(
        config, (PreTrainedConfig, str, os.PathLike)
    ):
        raise TypeError(
            "config must be a configuration, a path or an identifier, got "
            f"{type(config).__name__}"
        )
    file_options = {key: kwargs[key] for key in FILE_OPTIONS if key in kwargs}
    requested = file_options.get("revision")
    revision: str | None = requested
    if not local:
        try:
            revision = _resolve_revision(path, file_options)
        except Exception:
            if preset is not None:
                raise
            # Nothing is read at an unresolved revision: transformers reads
            # the checkpoint as it would without DLMKit (and reports why).
            return None
        file_options["revision"] = revision
    if _is_adapter(path, file_options):
        if preset is not None:
            raise TypeError(
                f"{path} is a PEFT adapter; preset applies to a publisher's "
                "checkpoint itself, and reading a publisher's checkpoint as the "
                "base model of an adapter is not supported: load the base with "
                "from_pretrained(..., preset=...) and the adapter with peft"
            )
        return None
    try:
        raw, _ = PreTrainedConfig.get_config_dict(path, **file_options)
    except OSError:
        if preset is not None:
            raise
        return None
    model_type = raw.get("model_type")
    if model_type == own_model_type:
        if preset is not None:
            raise TypeError(
                f"preset applies to publishers' checkpoints, and {path} is a DLMKit "
                "checkpoint, which holds its method: load it and use "
                "model.swap(...) or set model.config.sampler"
            )
        return None
    if isinstance(preset, str):
        fmt = _format_of_preset(preset, raw)
    elif model_type is None or (
        config is not None and not any(f.matches(raw) for f in published_formats())
    ):
        # Left to transformers as without DLMKit: no model_type, or a
        # configuration given for a checkpoint of no published format.
        if preset is not None:
            raise ValueError(
                f"{path}: config.json is of no published format "
                f"(model_type {model_type!r}); a preset function needs one: "
                "pass a preset's name to choose the format"
            )
        return None
    else:
        fmt = _recognise(raw, path)
    if "key_mapping" in kwargs:
        raise TypeError(
            f"{path} is read as a published {fmt.name} checkpoint, whose "
            "key_mapping is the format's; do not pass key_mapping"
        )
    try:
        network = fmt.network_config(raw)
    except ValueError as error:
        if isinstance(preset, str) and not fmt.matches(raw):
            raise ValueError(
                f"{path} was read as the published {fmt.name} format, chosen by "
                f"preset {preset!r} (its config.json has model_type "
                f"{model_type!r} and architectures {raw.get('architectures')!r}): "
                f"{error}"
            ) from error
        raise
    checkpoint = None if local else _checkpoint_of(fmt, path)
    options = dict(kwargs)
    method: Method
    name: str | None
    if config is not None:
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
        built = build(network=network)
        _check_preset_result(built, network, name or getattr(preset, "__name__", ""))
        overrides = {
            key: value
            for key, value in kwargs.items()
            if key not in FROM_PRETRAINED_OPTIONS
        }
        built, unused = DiffusionLanguageModelConfig.from_dict(
            built.to_dict(), return_unused_kwargs=True, **overrides
        )
        for key in overrides:
            if key not in unused:
                del options[key]
        options["config"] = built
    options["key_mapping"] = {**fmt.key_mapping, **NETWORK_PREFIX}
    if revision is not None:
        options["revision"] = revision
    options.setdefault("use_safetensors", True)
    commit = None if local else getattr(revision, "resolved", None)
    subfolder = kwargs.get("subfolder") or ""
    variant = kwargs.get("variant")
    checked_files = (
        not subfolder
        and variant is None
        and kwargs.get("use_safetensors") is not False
        and kwargs.get("gguf_file") is None
    )
    verified = (
        checkpoint is not None
        and commit is not None
        and commit == checkpoint.revision
        and checked_files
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
        subfolder=subfolder,
        variant=variant,
    )
    return PublishedLoad(fmt, options, origin)


def _check_preset_result(built: object, network: PreTrainedConfig, name: str) -> None:
    """A preset decides the method, never the network: refuse a result that is
    not a composed model's configuration around the converted network."""
    from dlmkit.models.diffusion_language_model import DiffusionLanguageModelConfig

    if not isinstance(built, DiffusionLanguageModelConfig):
        raise TypeError(
            f"the preset {name!r} returned {type(built).__name__}, not a "
            "DiffusionLanguageModelConfig"
        )
    got = built.network.to_dict() if built.network is not None else {}
    expected = network.to_dict()
    differing = sorted(
        key for key in set(got) | set(expected) if got.get(key) != expected.get(key)
    )
    if differing:
        raise ValueError(
            f"the preset {name!r} changed the network configuration converted "
            f"from the publisher's config.json (fields {differing}); a preset "
            "chooses the method and must use the network it is given"
        )


def _format_of_preset(preset: str, raw: Mapping[str, Any]) -> PublishedFormat:
    formats = published_formats()
    owners = [fmt for fmt in formats if preset in fmt.presets]
    if not owners:
        raise ValueError(
            f"no published format has the preset {preset!r}; the presets: "
            + ", ".join(p for fmt in formats for p in fmt.presets)
        )
    del raw
    return owners[0]


def _recognise(raw: Mapping[str, Any], source: str) -> PublishedFormat:
    formats = published_formats()
    found = [fmt for fmt in formats if fmt.matches(raw)]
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
        f"formats: {'; '.join(fmt.describe() for fmt in formats)}; a checkpoint "
        "of one of them whose model_type or architectures were changed is read "
        "with preset= naming one of its presets"
    )


def _checkpoint_of(fmt: PublishedFormat, repository: str) -> KnownCheckpoint | None:
    for checkpoint in fmt.checkpoints:
        if checkpoint.repository == repository:
            return checkpoint
    return None


def _preset(fmt: PublishedFormat, preset: "str | Preset") -> tuple[str | None, Preset]:
    if isinstance(preset, str):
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
