"""Reading weights saved under other names: the earlier implementation's state
dicts, the published checkpoints of the validated methods, and the published
models that DLMKit ports (LLaDA, Dream, Nemotron-Labs-Diffusion).

All are converted on load into DLMKit's names, so a model saved afterwards
with ``save_pretrained`` holds DLMKit's names and is read back with
``from_pretrained`` alone. Nothing here runs code from a checkpoint:
safetensors files are read with safetensors, pickle-based files with
``torch.load(weights_only=True)``, which rebuilds only tensors and plain
containers, and a published ``config.json`` is read as JSON (its ``auto_map``
is never followed). Only the ports download, and only when no local
directory is given.
"""

import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast, overload

import torch
from safetensors.torch import load_file
from torch import Tensor
from transformers import Ministral3ForCausalLM, PreTrainedConfig

from dlmkit.models._published import (
    FILE_OPTIONS,
    NETWORK_PREFIX,
    check_loading_info,
    known_checkpoint,
    published_formats,
)
from dlmkit.models.diffusion_language_model import (
    DiffusionLanguageModel,
    DiffusionLanguageModelConfig,
)
from dlmkit.models.elf.modeling_elf import ELFRepresentation

_LEGACY_PREFIXES = {"denoiser.": "network.", "representation.": "representation."}


def convert_legacy_state_dict(state_dict: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """The state dict of an earlier-implementation model (DLMKit v0.5.0) under
    the names of :class:`~dlmkit.models.DiffusionLanguageModel`.

    The networks keep the earlier modules' names, so only the prefixes
    change: ``denoiser.`` becomes ``network.``, and ``representation.`` stays.
    The values are the same tensor objects.

    Raises:
        ValueError: If a name has neither prefix.
    """
    converted: dict[str, Tensor] = {}
    for name, tensor in state_dict.items():
        for old, new in _LEGACY_PREFIXES.items():
            if name.startswith(old):
                converted[new + name.removeprefix(old)] = tensor
                break
        else:
            raise ValueError(f"{name!r} is not a name of the earlier implementation")
    return converted


# --- the published checkpoints -------------------------------------------------

_ROTARY_BASE = 10_000.0
_ROTARY_TOLERANCE = 2.0**-20
"""Relative tolerance of the published rotary frequencies (computed by the
publishers in float32) against ``1 / 10000^(2j / d)``."""


def _check_rotary(name: str, values: Tensor, head_dim: int) -> None:
    exponents = torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim
    expected = 1.0 / _ROTARY_BASE**exponents
    if values.shape != expected.shape:
        raise ValueError(
            f"{name} has shape {tuple(values.shape)}, expected {(head_dim // 2,)}"
        )
    relative = ((values.double() - expected).abs() / expected).max().item()
    if not relative <= _ROTARY_TOLERANCE:
        raise ValueError(
            f"{name} deviates from 1 / 10000^(2j / {head_dim}) by {relative} "
            f"(relative), more than {_ROTARY_TOLERANCE}; the network computes the "
            "rotation from that formula"
        )


def _ddit_key(prefix: str) -> Callable[[str], str | None]:
    """The renaming of a published DDiT checkpoint whose keys start with
    ``prefix`` (``"backbone."`` for MDLM's layout, ``""`` for SEDD's)."""

    def rename(key: str) -> str | None:
        if not key.startswith(prefix):
            raise ValueError(f"{key!r} is not a key of the DDiT checkpoint")
        rest = key.removeprefix(prefix)
        if rest == "rotary_emb.inv_freq":
            return None
        if rest == "vocab_embed.embedding":
            return "network.embedding.weight"
        if rest.startswith("output_layer.linear."):
            return "network.head." + rest.removeprefix("output_layer.linear.")
        return "network.backbone." + rest

    return rename


# The ELF network's tensors whose names differ from the publishers'
# checkpoint, as (name here) -> (name there), in the same layout.
_ELF_RENAMED = {
    "backbone.time_tokens": "t_emb_tokens",
    "backbone.guidance_tokens": "self_cond_cfg_tokens",
    "backbone.mode_tokens": "mode_tokens",
    "backbone.time_embedder.mlp.0.weight": "t_embedder.mlp_0.weight",
    "backbone.time_embedder.mlp.0.bias": "t_embedder.mlp_0.bias",
    "backbone.time_embedder.mlp.2.weight": "t_embedder.mlp_2.weight",
    "backbone.time_embedder.mlp.2.bias": "t_embedder.mlp_2.bias",
    "backbone.guidance_embedder.mlp.0.weight": "self_cond_cfg_embedder.mlp_0.weight",
    "backbone.guidance_embedder.mlp.0.bias": "self_cond_cfg_embedder.mlp_0.bias",
    "backbone.guidance_embedder.mlp.2.weight": "self_cond_cfg_embedder.mlp_2.weight",
    "backbone.guidance_embedder.mlp.2.bias": "self_cond_cfg_embedder.mlp_2.bias",
    "final_layer.norm.weight": "final_layer.norm_final.weight",
    "decode_proj.bias": "proj_bias",
}
# Matrices that the checkpoint stores (in, out) and nn.Linear holds (out, in).
_ELF_TRANSPOSED = {
    "network.decode_proj.weight": "proj_kernel",
    "representation.unembedding.weight": "unembed_kernel",
}
_ELF_BLOCK = re.compile(r"blocks\.(0|[1-9][0-9]*)\.(.+)")
# The publishers' checkpoint holds the training state besides the moving
# average of the weights, which their evaluation uses and which is read.
_ELF_AVERAGE = "ema_params1"


def _elf_key(key: str) -> tuple[str, bool]:
    """The name here of a key of the ELF checkpoint, and whether it is stored
    transposed."""
    for name, stored in _ELF_TRANSPOSED.items():
        if key == stored:
            return name, True
    if key == "unembed_bias":
        return "representation.unembedding.bias", False
    for name, stored in _ELF_RENAMED.items():
        if key == stored:
            return "network." + name, False
    if _ELF_BLOCK.fullmatch(key):
        return "network.backbone." + key, False
    return "network." + key, False


@dataclass(frozen=True)
class _Published:
    filename: str
    config: Callable[[], DiffusionLanguageModelConfig]
    convert: Callable[[dict[str, Any], DiffusionLanguageModelConfig], dict[str, Tensor]]


def _read(path: Path) -> dict[str, Any]:
    if path.suffix == ".safetensors":
        return dict(load_file(path))
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(loaded, Mapping):
        raise ValueError(f"{path} does not hold a mapping of tensors")
    return dict(loaded)


def _convert_ddit(
    prefix: str, scalars: tuple[str, ...] = ()
) -> Callable[[dict[str, Any], DiffusionLanguageModelConfig], dict[str, Tensor]]:
    rename = _ddit_key(prefix)

    def convert(
        source: dict[str, Any], config: DiffusionLanguageModelConfig
    ) -> dict[str, Tensor]:
        network = config.network
        assert network is not None
        head_dim = network.hidden_size // network.num_heads
        converted: dict[str, Tensor] = {}
        for key, tensor in source.items():
            if key in scalars:
                continue
            target = rename(key)
            if target is None:
                _check_rotary(key, tensor, head_dim)
                continue
            converted[target] = tensor
        return converted

    return convert


def _convert_elf(
    source: dict[str, Any], config: DiffusionLanguageModelConfig
) -> dict[str, Tensor]:
    del config
    weights = source.get(_ELF_AVERAGE)
    if not isinstance(weights, Mapping):
        raise ValueError(
            f"the ELF checkpoint has no {_ELF_AVERAGE} (the moving average)"
        )
    converted: dict[str, Tensor] = {}
    for key, tensor in weights.items():
        name, transposed = _elf_key(key)
        converted[name] = tensor.t() if transposed else tensor
    return converted


def _mdlm() -> DiffusionLanguageModelConfig:
    from dlmkit.models.presets import mdlm_config

    return mdlm_config()


def _sedd() -> DiffusionLanguageModelConfig:
    from dlmkit.models.presets import sedd_config

    return sedd_config()


def _elf() -> DiffusionLanguageModelConfig:
    from dlmkit.models.presets import elf_config

    return elf_config()


PUBLISHED: dict[str, _Published] = {
    "mdlm-owt": _Published("model.safetensors", _mdlm, _convert_ddit("backbone.")),
    "sedd-small": _Published("pytorch_model.bin", _sedd, _convert_ddit("")),
    "sedd-noeos-owt": _Published(
        "model.safetensors",
        _sedd,
        _convert_ddit("backbone.", ("sampling_eps_min", "sampling_eps_max")),
    ),
    "elf-b": _Published("checkpoint_95085", _elf, _convert_elf),
}
"""The published checkpoints :func:`load_published` reads, by name."""


# --- the published models that DLMKit ports -------------------------------------
#
# Each family's published format (recognition, configuration, renaming,
# presets, checked repositories) lives in its model subpackage's
# ``published.py`` and is listed in ``dlmkit.models._PUBLISHED_FORMATS``.


@dataclass(frozen=True)
class PublishedPort:
    """A published model that :func:`load_published` reads into a port: one
    known checkpoint of a published format, flattened.

    Attributes:
        repository: Its Hub repository.
        revision: The revision whose files were checked against the
            publishers' outputs; :func:`load_published` downloads it when no
            local directory is given.
        network_config: The network configuration of a published
            ``config.json``.
        preset: The composed model's configuration of a network
            configuration.
        key_mapping: The published names (regular expressions) and the
            network's names.
        tokenizer_class: The transformers tokenizer class that reads the
            published tokenizer without the publishers' code.
        causal_lm_config: For a model whose weights also run causally (an
            autoregressive mode), transformers' configuration of that model
            from a published ``config.json``
            (:func:`load_published_causal_lm`); None otherwise.
        preset_name: The name of the preset in its published format.
    """

    repository: str
    revision: str
    network_config: Callable[[Mapping[str, Any]], PreTrainedConfig]
    preset: Callable[..., DiffusionLanguageModelConfig]
    key_mapping: Mapping[str, str]
    tokenizer_class: str
    causal_lm_config: Callable[[Mapping[str, Any]], PreTrainedConfig] | None = None
    preset_name: str = ""


def _ports() -> dict[str, PublishedPort]:
    from dlmkit.models.nemotron_diffusion import published as nemotron

    def causal(published: Mapping[str, Any]) -> PreTrainedConfig:
        return nemotron.nemotron_diffusion_causal_lm_config(
            nemotron.nemotron_diffusion_config_from_published(published)
        )

    ports: dict[str, PublishedPort] = {}
    for fmt in published_formats():
        for checkpoint in fmt.checkpoints:
            build = fmt.presets[checkpoint.preset]
            ports[checkpoint.name] = PublishedPort(
                checkpoint.repository,
                checkpoint.revision,
                fmt.network_config,
                lambda network, build=build: build(network=network),
                fmt.key_mapping,
                fmt.tokenizer_class,
                causal if fmt is nemotron.FORMAT else None,
                checkpoint.preset,
            )
    return ports


def _port_table() -> dict[str, PublishedPort]:
    # Built from the published formats on first use, so that importing
    # dlmkit.models does not import them.
    ports = globals().get("PORTS")
    if ports is None:
        ports = _ports()
        globals()["PORTS"] = ports
    return ports


def __getattr__(name: str) -> Any:
    if name == "PORTS":
        return _port_table()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _published_config(
    name: str, weights: str | os.PathLike[str] | None, options: dict[str, Any]
) -> tuple[str, dict[str, Any]]:
    """Where the files of a port come from, and its published config.json."""
    spec = _port(name)
    if weights is None:
        source = spec.repository
        options.setdefault("revision", spec.revision)
    else:
        source = os.fspath(weights)
    file_options = {key: options[key] for key in FILE_OPTIONS if key in options}
    published, _ = PreTrainedConfig.get_config_dict(source, **file_options)
    options.setdefault("use_safetensors", True)
    return source, published


def _port(name: str) -> PublishedPort:
    return _port_table()[name]


def _is_port(name: str) -> bool:
    try:
        known_checkpoint(name)
    except KeyError:
        return False
    return True


def _load_port(
    name: str, weights: str | os.PathLike[str] | None, options: dict[str, Any]
) -> tuple[DiffusionLanguageModel, dict[str, Any]]:
    spec = _port(name)
    source, published = _published_config(name, weights, options)
    config = spec.preset(spec.network_config(published))
    # transformers applies the renamings in turn: the network's names first,
    # then the composed model's prefix.
    key_mapping = {**spec.key_mapping, **NETWORK_PREFIX}
    model, info = DiffusionLanguageModel.from_pretrained(
        source,
        config=config,
        key_mapping=key_mapping,
        output_loading_info=True,
        **options,
    )
    check_loading_info(source, name, info)
    return model, info


@overload
def load_published_causal_lm(
    name: str,
    weights: str | os.PathLike[str] | None = None,
    *,
    output_loading_info: Literal[False] = False,
    **options: Any,
) -> Ministral3ForCausalLM: ...


@overload
def load_published_causal_lm(
    name: str,
    weights: str | os.PathLike[str] | None = None,
    *,
    output_loading_info: Literal[True],
    **options: Any,
) -> tuple[Ministral3ForCausalLM, dict[str, Any]]: ...


def load_published_causal_lm(
    name: str,
    weights: str | os.PathLike[str] | None = None,
    *,
    output_loading_info: bool = False,
    **options: Any,
) -> Ministral3ForCausalLM | tuple[Ministral3ForCausalLM, dict[str, Any]]:
    """Read the weights of a published model that also runs causally into
    transformers' causal language model: the autoregressive mode of the
    Nemotron-Labs-Diffusion ports, transformers' ``Ministral3ForCausalLM``.

    The same published files as :func:`load_published` (the pinned revision
    of ``PORTS[name].repository``, or ``weights``) are read with the same
    renaming; the configuration is transformers' ``Ministral3Config`` of the
    network (:func:`nemotron_diffusion_causal_lm_config`), with causal
    attention. The model is transformers' own, so its ``generate`` (with its
    cache) works as for any causal language model; DLMKit adds nothing to
    it. ``options`` go to ``from_pretrained`` (``dtype``, ``device_map``,
    ``revision``, ...); the model is returned in eval mode. Every parameter
    receives exactly one tensor, as in :func:`load_published`.

    transformers records the renaming, and its ``save_pretrained`` writes the
    published names by default; pass ``save_original_format=False`` to save
    under ``Ministral3ForCausalLM``'s names.

    Raises:
        KeyError: If ``name`` is not a port with a causal mode.
        ValueError: If the checkpoint does not fit (missing, unexpected or
            misshapen tensors) or its configuration is refused.
    """
    ports = _port_table()
    spec = ports.get(name)
    if spec is None or spec.causal_lm_config is None:
        causal = [n for n, s in ports.items() if s.causal_lm_config is not None]
        raise KeyError(
            f"{name!r} is not a port with a causal mode; known: {', '.join(causal)}"
        )
    source, published = _published_config(name, weights, options)
    # With output_loading_info, transformers returns (model, info); its
    # annotation names the model alone.
    model, info = cast(
        tuple[Ministral3ForCausalLM, dict[str, Any]],
        Ministral3ForCausalLM.from_pretrained(
            source,
            config=spec.causal_lm_config(published),
            key_mapping=dict(spec.key_mapping),
            output_loading_info=True,
            **options,
        ),
    )
    check_loading_info(source, name, info)
    model.eval()
    return (model, info) if output_loading_info else model


@overload
def load_published(
    name: str,
    weights: str | os.PathLike[str] | None = None,
    *,
    encoder: str | os.PathLike[str] | None = None,
    output_loading_info: Literal[False] = False,
    **options: Any,
) -> DiffusionLanguageModel: ...


@overload
def load_published(
    name: str,
    weights: str | os.PathLike[str] | None = None,
    *,
    encoder: str | os.PathLike[str] | None = None,
    output_loading_info: Literal[True],
    **options: Any,
) -> tuple[DiffusionLanguageModel, dict[str, Any]]: ...


def load_published(
    name: str,
    weights: str | os.PathLike[str] | None = None,
    *,
    encoder: str | os.PathLike[str] | None = None,
    output_loading_info: bool = False,
    **options: Any,
) -> DiffusionLanguageModel | tuple[DiffusionLanguageModel, dict[str, Any]]:
    """Read a published checkpoint into a DLMKit model.

    The names fall into two groups with different contracts:

    - **Checkpoints of the earlier implementation's validated methods**
      (``"mdlm-owt"``, ``"sedd-small"``, ``"sedd-noeos-owt"``, ``"elf-b"``):
      ``weights`` names a local checkpoint file or directory, no
      loading options are taken (``"elf-b"`` takes those of its T5
      encoder), and the model is returned on the CPU in float32.
    - **Ports of published models** (:data:`PORTS`: ``"llada-8b-base"``,
      ``"llada-8b-instruct"``, ``"llada-1.5"``, ``"dream-v0-base-7b"``,
      ``"dream-v0-instruct-7b"``, ``"diffucoder-7b-base"``,
      ``"diffucoder-7b-instruct"``, ``"diffucoder-7b-cpgrpo"``,
      ``"nemotron-labs-diffusion-<size>-<kind>"``
      for the sizes 3b, 8b, 14b and the kinds base, instruct): the files come
      from the Hub (at the
      pinned revision) or from ``weights``, and ``options`` are transformers'
      loading options (``dtype``, ``device_map``, ``quantization_config``,
      ``revision``, ``token``, ...), passed to ``from_pretrained``.

    The model is built from the method's preset (:mod:`dlmkit.models.presets`)
    and the checkpoint's tensors are renamed into it: every parameter of the
    model (a referenced encoder aside) receives exactly one tensor of its
    shape, and every tensor of the checkpoint is used or dropped by the rule
    below. ``save_pretrained`` then writes DLMKit's names, and the saved
    model is read back with ``DiffusionLanguageModel.from_pretrained`` alone.

    **Validated methods** (the earlier implementation's outputs are
    reproduced; ``weights`` is required; the model is returned in eval mode on
    the CPU in float32):

    - ``"mdlm-owt"``: ``model.safetensors`` of ``kuleshov-group/mdlm-owt``
      (``mdlm_config()``).
    - ``"sedd-small"``: ``pytorch_model.bin`` of ``louaaron/sedd-small``
      (``sedd_config()``; read with ``torch.load(weights_only=True)``).
    - ``"sedd-noeos-owt"``: ``model.safetensors`` of
      ``kuleshov-group/sedd-noeos-owt`` (``sedd_config()``; its two scalar
      buffers ``sampling_eps_min`` and ``sampling_eps_max``, which nothing
      reads, are dropped).
    - ``"elf-b"``: ``checkpoint_95085`` of
      ``embedded-language-flows/ELF-B-owt-torch`` (``elf_config()``; the moving
      average ``ema_params1`` is read, the training state ignored; read with
      ``torch.load(weights_only=True)``). The T5-small encoder is referenced
      by ``google-t5/t5-small`` at its pinned revision and read from
      ``encoder`` when given (a local copy), otherwise from that source.

    The rotary frequencies the DDiT checkpoints store are checked against
    their formula and dropped (the network computes them).

    **Ports of published models** (:data:`PORTS`; the publishers' logits are
    reproduced, see ``docs/validation.md``): the published repository's
    ``config.json`` is read as JSON and converted into the port's network
    configuration (options the port does not support are refused), the
    preset (:func:`~dlmkit.models.llada_config`,
    :func:`~dlmkit.models.dream_config`,
    :func:`~dlmkit.models.diffucoder_config`,
    :func:`~dlmkit.models.nemotron_diffusion_config`) is built around it, and the
    safetensors are read by ``DiffusionLanguageModel.from_pretrained`` with the
    port's renaming (``key_mapping``); the publishers' code is never run and
    nothing is read with pickle. ``options`` go to ``from_pretrained``:
    ``dtype`` (``"auto"`` keeps each checkpoint's stored precision, bfloat16
    for every port but DiffuCoder-7B-Base, which is stored in float16;
    ``torch.bfloat16`` converts to bfloat16, the precision the publishers'
    networks run in; transformers' default is float32), ``device_map``,
    ``quantization_config``, ``revision``, ``token``, ``cache_dir``,
    ``local_files_only``, ... The model is returned in eval mode.

    - ``"llada-8b-base"``, ``"llada-8b-instruct"``, ``"llada-1.5"``:
      ``GSAI-ML/LLaDA-8B-Base``, ``GSAI-ML/LLaDA-8B-Instruct`` and
      ``GSAI-ML/LLaDA-1.5`` (:class:`~dlmkit.models.LLaDAModel`).
    - ``"dream-v0-base-7b"``, ``"dream-v0-instruct-7b"``:
      ``Dream-org/Dream-v0-Base-7B`` and ``Dream-org/Dream-v0-Instruct-7B``
      (:class:`~dlmkit.models.DreamModel`).
    - ``"diffucoder-7b-base"``, ``"diffucoder-7b-instruct"``,
      ``"diffucoder-7b-cpgrpo"``: ``apple/DiffuCoder-7B-Base``,
      ``-Instruct`` and ``-cpGRPO`` (:class:`~dlmkit.models.DreamModel`, with
      :func:`~dlmkit.models.diffucoder_config`, whose default sampler is that
      of DiffuCoder's routine). The publishers' outputs are reproduced for
      cpGRPO; Base and Instruct, whose network code and configuration are the
      same, were not downloaded (``docs/validation.md``). Their weights are
      licensed for non-commercial research only.
    - ``"nemotron-labs-diffusion-{3b,8b,14b}-{base,instruct}"``:
      ``nvidia/Nemotron-Labs-Diffusion-{3B,8B,14B}`` (Instruct) and
      ``nvidia/Nemotron-Labs-Diffusion-{3B,8B,14B}-Base``
      (:class:`~dlmkit.models.NemotronDiffusionModel`, the diffusion mode's
      bidirectional network; :func:`load_published_causal_lm` reads the
      autoregressive mode). The publishers' logits are reproduced for the 8B
      Instruct model; the other sizes are unverified (``docs/validation.md``).
      The preset names no default sampler: the publishers' block decoding is
      not reproduced.

    Without ``weights`` the files are downloaded from the repository at the
    revision the port was checked against (``PORTS[name].revision``) unless
    ``revision`` is given. Read the tokenizer with the class in
    ``PORTS[name].tokenizer_class`` (``PreTrainedTokenizerFast`` for LLaDA and
    Nemotron-Labs-Diffusion, ``Qwen2Tokenizer`` for Dream), whose
    ``apply_chat_template`` applies the published chat template;
    ``AutoTokenizer`` would ask to run the publishers' code.

    Args:
        name: One of the names above.
        weights: For the validated methods, the checkpoint file, or the
            directory that holds it under its published file name (a Hub
            snapshot, for instance: ``huggingface_hub.snapshot_download(
            repository, revision=...)``). For the ports, a local directory
            with the published files, a Hub repository, or ``None`` for the
            published repository.
        encoder: For ``"elf-b"``, where to read the T5 encoder from instead
            of its configured source.
        output_loading_info: For the ports, return ``(model, info)`` as
            transformers' ``from_pretrained`` does (``info`` has the keys
            ``missing_keys``, ``unexpected_keys``, ``mismatched_keys`` and
            ``error_msgs``; the first three are empty, since anything else
            is refused). Refused for the other names.
        **options: For ``"elf-b"``, passed to ``T5EncoderModel.from_pretrained``
            (``local_files_only``, ...); for the ports, passed to
            ``DiffusionLanguageModel.from_pretrained``; refused for the others.

    Returns:
        The model, or for a port with ``output_loading_info=True`` the model
        and its loading information.

    Raises:
        KeyError: If ``name`` is not known.
        TypeError: If ``weights`` is missing for a validated method, or
            options (``output_loading_info`` included) are given where none
            are read.
        ValueError: If the checkpoint's names, shapes or rotary frequencies do
            not fit the model (missing or unexpected tensors included), or a
            published configuration sets an option a port does not support.
    """
    if _is_port(name):
        if encoder is not None:
            raise TypeError(f"{name} has no encoder")
        model, info = _load_port(name, weights, options)
        return (model, info) if output_loading_info else model
    if output_loading_info:
        raise TypeError(
            f"{name} takes no option output_loading_info: it is not read with "
            "from_pretrained (only the ports are)"
        )
    if name not in PUBLISHED:
        raise KeyError(
            f"no published checkpoint {name!r}; known: "
            f"{', '.join([*PUBLISHED, *_port_table()])}"
        )
    if weights is None:
        raise TypeError(f"{name} needs weights: the checkpoint file or its directory")
    if options and name != "elf-b":
        raise TypeError(f"{name} takes no options; got {', '.join(sorted(options))}")
    spec = PUBLISHED[name]
    path = Path(weights)
    if path.is_dir():
        path = path / spec.filename
    config = spec.config()
    model = DiffusionLanguageModel(config)
    converted = spec.convert(_read(path), config)
    expected = set(model.state_dict()) - set(model._keys_to_ignore_on_save or ())
    missing = sorted(expected - set(converted))
    unexpected = sorted(set(converted) - expected)
    if missing or unexpected:
        raise ValueError(
            f"{path} does not fit {name}: missing {missing}, unexpected {unexpected}"
        )
    shapes = model.state_dict()
    for key, tensor in converted.items():
        if tuple(tensor.shape) != tuple(shapes[key].shape):
            raise ValueError(
                f"{path}: {key} has shape {tuple(tensor.shape)}, the model's is "
                f"{tuple(shapes[key].shape)}"
            )
    model.load_state_dict(converted, strict=False)
    if name == "elf-b":
        representation = model.representation
        assert isinstance(representation, ELFRepresentation)
        if encoder is None:
            representation.load_referenced_weights(**options)
        else:
            representation.load_encoder(os.fspath(encoder), **options)
    model.eval()
    return model
