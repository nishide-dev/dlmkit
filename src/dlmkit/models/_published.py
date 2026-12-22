"""Published formats: reading a publisher's checkpoint with
``DiffusionLanguageModel.from_pretrained``.

A published format describes how a publisher's repository of a family that
DLMKit ports is read: how its ``config.json`` is recognised (by content: the
``model_type`` and the ``architectures``; ``auto_map`` is never followed and no
publisher code runs), how that configuration becomes the port's network
configuration, how the safetensors' names map to the network's
(``key_mapping``), which presets give the method around the network, and
which repositories are known, at pinned revisions, with whether they are
output-validated: compared with the publishers' and meeting the comparison's
criterion (``KnownCheckpoint.validated``).

The formats are listed in ``dlmkit.models._PUBLISHED_FORMATS`` (module
names, next to the list of model classes) and imported the first time a
checkpoint that is not DLMKit's is read, so that ``import dlmkit.models`` does
not import them.
"""

import copy
import importlib
import logging
import os
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from torch import Tensor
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
    """A known published repository, pinned to a full commit, with the preset
    of its method.

    Attributes:
        name: Its name, recorded in ``CheckpointOrigin.checkpoint``.
        repository: The Hub repository.
        revision: The pinned full commit hash (the files that were read when
            the port was written or checked).
        preset: The name of the preset (in the format's ``presets``) that
            gives this checkpoint's method.
        validated: Whether this checkpoint's files, at ``revision``, are
            output-validated: their outputs were compared with the
            publisher's and met the comparison's criterion
            (``docs/validation/published-ports.md``). A checkpoint whose
            outputs were not compared, whose comparison did not meet its
            criterion, or whose files were only compared with a validated
            sibling's (the same network code and configuration) is not
            validated.
    """

    name: str
    repository: str
    revision: str
    preset: str
    validated: bool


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
        key_mapping: The publisher's tensor names (regular expressions) and
            their names in the composed model (or in the port's network,
            which ``NETWORK_PREFIX`` then moves under the composed model's
            ``network``), for transformers' ``key_mapping``. A tensor may be
            renamed into any part of the composed model, its representation
            included.
        presets: The presets of the methods the family's checkpoints are
            trained with, by name; the first is the format's default. Preset
            names are unique across formats.
        tokenizer_class: The transformers tokenizer class that reads the
            publisher's tokenizer without the publisher's code.
        checkpoints: The known repositories at pinned revisions.
        ignored_keys: Names of the publisher's tensors that are not part of
            the network and are left out at loading (each name exactly as it
            is in the checkpoint, untouched by ``key_mapping``); any other
            tensor that the network does not hold is refused. Empty by
            default.
        checkpoint_tensors: Names of the publisher's tensors read from the
            checkpoint's ``model.safetensors`` before loading (only those
            tensors), for ``check_checkpoint`` and ``method_options``: tensors
            that are not weights (a stored setting of the method, a buffer to
            check before it is ignored). A name the checkpoint does not hold
            is left out. A format that declares them reads that one file at
            the revision and ``subfolder`` of the load, the file transformers
            then loads; every load that would make transformers load another
            file is refused before anything is loaded: a ``variant``,
            ``use_safetensors=False``, a ``gguf_file``, a
            ``transformers_weights`` in the caller's configuration (object,
            path or keyword argument; in the publisher's ``config.json`` the
            format's conversion refuses it as an unknown field), a checkpoint
            without ``model.safetensors`` (sharded behind an index), and a
            local directory holding a distributed checkpoint. Empty by
            default.
        check_checkpoint: Given the publisher's ``config.json`` (as a dict)
            and the tensors of ``checkpoint_tensors`` the checkpoint holds,
            raise ``ValueError`` for a checkpoint the format refuses (an
            ignored tensor whose value the network does not reproduce). It
            runs on every load of the format, whatever chooses the method
            (``config=``, a preset's name or function, the repository, the
            format's default). None (the default): no check.
        method_options: Given the same, the keyword arguments passed, besides
            ``network=``, to the format's presets (by name, by repository or
            as the default; not to a preset function of the caller's, nor when
            a configuration is given). None (the default): no options.
    """

    name: str
    model_types: tuple[str, ...]
    architectures: tuple[str, ...]
    network_config: Callable[[Mapping[str, Any]], PreTrainedConfig]
    key_mapping: Mapping[str, str]
    presets: Mapping[str, Preset]
    tokenizer_class: str
    checkpoints: tuple[KnownCheckpoint, ...] = ()
    ignored_keys: tuple[str, ...] = ()
    checkpoint_tensors: tuple[str, ...] = ()
    check_checkpoint: (
        Callable[[Mapping[str, Any], Mapping[str, Tensor]], None] | None
    ) = None
    method_options: (
        Callable[[Mapping[str, Any], Mapping[str, Tensor]], dict[str, Any]] | None
    ) = None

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
        verified: True when the files read are those of a known checkpoint
            (see ``checkpoint``) that is output-validated
            (``KnownCheckpoint.validated``). It says nothing about the
            method.
        checkpoint: The name of the known checkpoint whose files were read:
            the source is its Hub repository, the commit read is its pinned
            revision, and the files are the repository's root safetensors
            without a variant (no ``subfolder``, ``variant`` or
            ``use_safetensors=False``); None otherwise (a local directory,
            another commit, an unknown repository).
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
    checkpoint: str | None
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


def check_loading_info(
    source: str,
    name: str,
    info: dict[str, Any],
    ignored: tuple[str, ...] = (),
) -> None:
    """Refuse a checkpoint that left parameters missing (transformers
    initialises them at random with only a warning), held unexpected tensors or
    tensors of another shape. The unexpected tensors named exactly in
    ``ignored`` (a format's ``ignored_keys``) are first removed from the
    information."""
    if ignored and info.get("unexpected_keys"):
        unexpected = info["unexpected_keys"]
        kept = [key for key in unexpected if key not in ignored]
        info["unexpected_keys"] = type(unexpected)(kept)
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
    checkpoint, and the origin it records.

    Attributes:
        format: The published format.
        options: The keyword arguments for transformers' ``from_pretrained``:
            the caller's, with the configuration (the caller's object or path,
            or the one built from the preset), the format's ``key_mapping`` and
            the resolved revision.
        origin: The recorded origin.
    """

    format: PublishedFormat
    options: dict[str, Any]
    origin: CheckpointOrigin


@dataclass(frozen=True)
class Unresolved:
    """The revision of a Hub source could not be resolved, so nothing was
    inspected; transformers reads the checkpoint as it would without DLMKit,
    and the error, if its loading fails, is explained with this cause."""

    source: str
    error: Exception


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
    own_model_types: Collection[str],
) -> PublishedLoad | Unresolved | None:
    """How to read ``source``: None or :class:`Unresolved` when transformers
    reads it as it would without DLMKit (a DLMKit checkpoint, whose
    ``model_type`` is one of ``own_model_types``, a PEFT adapter
    directory, an explicit adapter selection with a non-empty ``adapter_kwargs``, a
    configuration given for a checkpoint that is not of a published format,
    a ``config.json`` without ``model_type``; :class:`Unresolved` for a Hub
    revision that cannot be resolved), or the load of a publisher's
    checkpoint.

    A preset's name chooses its format: the checkpoint is then converted with
    that format whatever its ``model_type`` and ``architectures`` say (the
    configuration conversion still refuses what the port does not implement),
    with one exception: a checkpoint whose ``model_type`` is DLMKit's own
    already holds its method, and ``preset`` is refused for it. Without a
    preset, the format is recognised from ``config.json``.

    Raises:
        TypeError: For ``preset`` with a DLMKit checkpoint or a PEFT adapter,
            ``key_mapping`` with a publisher's checkpoint, or a ``config`` that
            is neither a configuration, a path nor None.
        ValueError: For a ``model_type`` that is neither DLMKit's nor a
            published format's (when no configuration is given), a
            configuration two formats claim, a preset no format has, or a
            preset function that does not return the converted network.
    """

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
    if kwargs.get("adapter_kwargs"):
        # An explicit adapter selection: transformers selects the adapter and
        # its base model; nothing is inspected here.
        if preset is not None:
            raise TypeError(
                "preset applies to a publisher's checkpoint itself; with "
                "adapter_kwargs, transformers selects an adapter and its base "
                "model, and reading a publisher's checkpoint as the base model "
                "of an adapter is not supported"
            )
        return None
    file_options = {key: kwargs[key] for key in FILE_OPTIONS if key in kwargs}
    requested = file_options.get("revision")
    revision: str | None = requested
    if not local:
        try:
            revision = _resolve_revision(path, file_options)
        except Exception as error:
            if preset is not None:
                raise
            # Nothing is read at an unresolved revision: transformers reads
            # the checkpoint as it would without DLMKit.
            return Unresolved(path, error)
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
    if model_type in own_model_types:
        if preset is not None:
            raise TypeError(
                f"{path} is a DLMKit checkpoint (model_type {model_type!r}), "
                "which holds its method, so preset is refused for it (the one "
                "exception to a preset choosing the format): load it and use "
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
    tensors: dict[str, Tensor] = {}
    if fmt.checkpoint_tensors:
        tensors = _checkpoint_tensors(fmt, path, local, file_options, kwargs)
    if fmt.check_checkpoint is not None:
        fmt.check_checkpoint(raw, tensors)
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
        # The format's own presets get the options it reads from the
        # checkpoint; a preset function of the caller's gets the network only.
        extra = (
            fmt.method_options(raw, tensors)
            if name is not None and fmt.method_options is not None
            else {}
        )
        # The preset receives a copy, and its result is compared with the
        # network as converted, before the call.
        converted = network.to_dict()
        built = build(network=copy.deepcopy(network), **extra)
        _check_preset_result(built, converted, name or getattr(preset, "__name__", ""))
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
    known = (
        checkpoint is not None
        and commit is not None
        and commit == checkpoint.revision
        and checked_files
    )
    verified = known and checkpoint is not None and checkpoint.validated
    origin = CheckpointOrigin(
        format=fmt.name,
        source=path,
        revision=requested,
        commit=commit,
        verified=verified,
        checkpoint=checkpoint.name if known and checkpoint is not None else None,
        method=method,
        preset=name,
        subfolder=subfolder,
        variant=variant,
    )
    return PublishedLoad(fmt, options, origin)


def _checkpoint_tensors(
    fmt: PublishedFormat,
    path: str,
    local: bool,
    file_options: Mapping[str, Any],
    kwargs: Mapping[str, Any],
) -> dict[str, Tensor]:
    """The format's ``checkpoint_tensors`` that ``model.safetensors`` holds,
    read from the file transformers then loads (the same revision and
    subfolder); loads that would read other files are refused."""
    from safetensors import safe_open

    reason = None
    if kwargs.get("variant") is not None:
        reason = f"variant {kwargs['variant']!r}"
    elif kwargs.get("use_safetensors") is False:
        reason = "use_safetensors=False"
    elif kwargs.get("gguf_file") is not None:
        reason = "gguf_file"
    elif _names_weights_file(kwargs, file_options):
        reason = "a configuration's transformers_weights"
    if reason is not None:
        raise ValueError(
            f"the published {fmt.name} format reads tensors of model.safetensors "
            f"before loading, and a load with {reason} would load other files; "
            "read the checkpoint's model.safetensors"
        )
    subfolder = file_options.get("subfolder") or ""
    if local and _is_distributed_checkpoint(os.path.join(path, subfolder)):
        raise ValueError(
            f"{path} holds a distributed checkpoint "
            "(shard-*-model-*-of-*.safetensors), which transformers loads instead "
            "of model.safetensors; the published "
            f"{fmt.name} format reads its tensors from model.safetensors"
        )
    file: str | None = None
    if local:
        file = os.path.join(path, subfolder, "model.safetensors")
        if not os.path.isfile(file):
            file = None
    else:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import EntryNotFoundError

        keys = ("revision", "cache_dir", "token", "local_files_only", "proxies")
        try:
            file = hf_hub_download(
                path,
                "model.safetensors",
                subfolder=subfolder or None,
                force_download=bool(file_options.get("force_download", False)),
                **{key: file_options[key] for key in keys if key in file_options},
            )
        except EntryNotFoundError:
            file = None
    if file is None:
        raise ValueError(
            f"{path} has no model.safetensors (a sharded checkpoint, for "
            f"instance); the published {fmt.name} format reads its tensors from "
            "that one file, which transformers then loads"
        )
    with safe_open(file, "pt") as stored:
        names = set(stored.keys())
        return {
            key: stored.get_tensor(key)
            for key in fmt.checkpoint_tensors
            if key in names
        }


def _names_weights_file(
    kwargs: Mapping[str, Any], file_options: Mapping[str, Any]
) -> bool:
    """Whether the load names another weights file through a configuration's
    ``transformers_weights`` (which transformers' ``from_pretrained`` reads,
    ``modeling_utils.py``): the caller's configuration object or path, or a
    keyword argument that would set it."""
    if kwargs.get("transformers_weights") is not None:
        return True
    config = kwargs.get("config")
    if isinstance(config, PreTrainedConfig):
        return getattr(config, "transformers_weights", None) is not None
    if isinstance(config, (str, os.PathLike)):
        options = {k: v for k, v in file_options.items() if k != "subfolder"}
        raw, _ = PreTrainedConfig.get_config_dict(config, **options)
        return raw.get("transformers_weights") is not None
    return False


def _is_distributed_checkpoint(directory: str) -> bool:
    """Whether transformers would read ``directory`` as a distributed
    checkpoint (``transformers.distributed.checkpoint.is_sharded_checkpoint``:
    files ``shard-NNNNN-model-NNNNN-of-NNNNN.safetensors``), which it loads in
    place of ``model.safetensors``."""
    import re

    pattern = re.compile(r"^shard-[0-9]{5}-model-[0-9]{5}-of-[0-9]{5}\.safetensors$")
    return os.path.isdir(directory) and any(
        pattern.match(name) for name in os.listdir(directory)
    )


def _check_preset_result(built: object, expected: dict[str, Any], name: str) -> None:
    """A preset decides the method, never the network: refuse a result that is
    not a composed model's configuration around the converted network."""
    from dlmkit.models.diffusion_language_model import DiffusionLanguageModelConfig

    if not isinstance(built, DiffusionLanguageModelConfig):
        raise TypeError(
            f"the preset {name!r} returned {type(built).__name__}, not a "
            "DiffusionLanguageModelConfig"
        )
    got = built.network.to_dict() if built.network is not None else {}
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
    if origin.verified:
        files = f"verified as {origin.checkpoint}"
    elif origin.checkpoint is not None:
        files = (
            f"the known checkpoint {origin.checkpoint} at its pinned revision, "
            "not output-validated (docs/validation/published-ports.md)"
        )
    else:
        files = "not a known checkpoint at its pinned revision"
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
