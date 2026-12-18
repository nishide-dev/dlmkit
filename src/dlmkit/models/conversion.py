"""Reading weights saved under other names: the published checkpoints of
MDLM, SEDD and ELF, which are not in transformers' layout
(:func:`convert_checkpoint`), and the known published checkpoints of the
ported families by name (:func:`load_published`, :func:`load_published_causal_lm`;
any publisher's checkpoint of these families is read with
``DiffusionLanguageModel.from_pretrained``).

All are converted on load into DLMKit's names, so a model saved afterwards
with ``save_pretrained`` holds DLMKit's names and is read back with
``from_pretrained`` alone. Nothing here runs code from a checkpoint:
safetensors files are read with safetensors, pickle-based files with
``torch.load(weights_only=True)``, which rebuilds only tensors and plain
containers, and a published ``config.json`` is read as JSON (its ``auto_map``
is never followed).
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
    check_loading_info,
    known_checkpoint,
    published_formats,
)
from dlmkit.models.diffusion_language_model import (
    DiffusionLanguageModel,
    DiffusionLanguageModelConfig,
)
from dlmkit.models.elf.modeling_elf import ELFRepresentation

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
        rotary = False
        for key, tensor in source.items():
            if key in scalars:
                continue
            target = rename(key)
            if target is None:
                _check_rotary(key, tensor, head_dim)
                rotary = True
                continue
            converted[target] = tensor
        if not rotary:
            # Every published DDiT checkpoint stores its rotary frequencies;
            # without them the network's own could not be checked.
            raise ValueError(
                f"the checkpoint has no {prefix}rotary_emb.inv_freq (the rotary "
                "frequencies, checked against the network's formula)"
            )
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


def _udlm() -> DiffusionLanguageModelConfig:
    from dlmkit.models.presets import udlm_config

    return udlm_config()


def _duo() -> DiffusionLanguageModelConfig:
    from dlmkit.models.presets import duo_config

    return duo_config()


def _elf() -> DiffusionLanguageModelConfig:
    from dlmkit.models.presets import elf_config

    return elf_config()


_CHECKPOINTS: dict[str, _Published] = {
    "mdlm-owt": _Published("model.safetensors", _mdlm, _convert_ddit("backbone.")),
    "sedd-small": _Published("pytorch_model.bin", _sedd, _convert_ddit("")),
    "sedd-noeos-owt": _Published(
        "model.safetensors",
        _sedd,
        _convert_ddit("backbone.", ("sampling_eps_min", "sampling_eps_max")),
    ),
    "elf-b": _Published("checkpoint_95085", _elf, _convert_elf),
    "udlm-lm1b": _Published("model.safetensors", _udlm, _convert_ddit("backbone.")),
    "duo": _Published("model.safetensors", _duo, _convert_ddit("backbone.")),
    "duo-distilled": _Published("model.safetensors", _duo, _convert_ddit("backbone.")),
}
"""The checkpoints :func:`convert_checkpoint` reads, by name."""


# --- the published models that DLMKit ports -------------------------------------
#
# Each family's published format (recognition, configuration, renaming,
# presets, known repositories) lives in its model subpackage's
# ``published.py`` and is listed in ``dlmkit.models._PUBLISHED_FORMATS``.

_REMOVED_ARGUMENTS = (
    "load_published reads a known checkpoint from the Hub at its pinned "
    "revision and takes no local files: read a local copy with "
    "DiffusionLanguageModel.from_pretrained(path, preset=...), and the "
    "checkpoints that are not in transformers' layout (MDLM, SEDD, ELF, UDLM, "
    "Duo) with convert_checkpoint(name, path)"
)


def _known_names() -> list[str]:
    return [c.name for fmt in published_formats() for c in fmt.checkpoints]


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
    Nemotron-Labs-Diffusion checkpoints, transformers' ``Ministral3ForCausalLM``.

    ``name`` is one of the Nemotron-Labs-Diffusion names of
    :func:`load_published`. The files are its repository's at the pinned
    revision (unless ``revision`` is given), or those of ``weights`` (a local
    directory or another Hub repository with the published layout), read with
    the same renaming; the configuration is transformers' ``Ministral3Config``
    of the network, with causal attention. The model is transformers' own, so
    its ``generate`` (with its cache) works as for any causal language model;
    DLMKit adds nothing to it. ``options`` go to ``from_pretrained``
    (``dtype``, ``device_map``, ``revision``, ...); the model is returned in
    eval mode. Every parameter receives exactly one tensor.

    transformers records the renaming, and its ``save_pretrained`` writes the
    published names by default; pass ``save_original_format=False`` to save
    under ``Ministral3ForCausalLM``'s names.

    Raises:
        KeyError: If ``name`` is not a checkpoint with a causal mode.
        ValueError: If the checkpoint does not fit (missing, unexpected or
            misshapen tensors) or its configuration is refused.
    """
    from dlmkit.models.nemotron_diffusion import published as nemotron

    causal = [c.name for c in nemotron.FORMAT.checkpoints]
    if name not in causal:
        raise KeyError(
            f"{name!r} is not a checkpoint with a causal mode; known: "
            f"{', '.join(causal)}"
        )
    _, checkpoint = known_checkpoint(name)
    if weights is None:
        source = checkpoint.repository
        options.setdefault("revision", checkpoint.revision)
    else:
        source = os.fspath(weights)
    file_options = {key: options[key] for key in FILE_OPTIONS if key in options}
    published, _ = PreTrainedConfig.get_config_dict(source, **file_options)
    options.setdefault("use_safetensors", True)
    config = nemotron.nemotron_diffusion_causal_lm_config(
        nemotron.nemotron_diffusion_config_from_published(published)
    )
    # With output_loading_info, transformers returns (model, info); its
    # annotation names the model alone.
    model, info = cast(
        tuple[Ministral3ForCausalLM, dict[str, Any]],
        Ministral3ForCausalLM.from_pretrained(
            source,
            config=config,
            key_mapping=dict(nemotron.FORMAT.key_mapping),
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
    *args: Any,
    output_loading_info: Literal[False] = False,
    **options: Any,
) -> DiffusionLanguageModel: ...


@overload
def load_published(
    name: str,
    *args: Any,
    output_loading_info: Literal[True],
    **options: Any,
) -> tuple[DiffusionLanguageModel, dict[str, Any]]: ...


def load_published(
    name: str,
    *args: Any,
    output_loading_info: bool = False,
    **options: Any,
) -> DiffusionLanguageModel | tuple[DiffusionLanguageModel, dict[str, Any]]:
    """Read a known published checkpoint by name: its Hub repository at its
    pinned revision, with its preset.

    ``load_published(name, **options)`` is
    ``DiffusionLanguageModel.from_pretrained(repository, revision=<pinned
    revision>, preset=<the checkpoint's preset>, **options)``. ``revision`` in
    ``options`` replaces the pinned one (``checkpoint_origin.verified`` is then
    true only if the commit read is still the pinned one); ``preset`` may not
    be given (use ``from_pretrained(repository, preset=...)`` for another
    method). The outputs of LLaDA-8B-Base, LLaDA-8B-Instruct, LLaDA 1.5,
    Dream-v0-Base-7B, Dream-v0-Instruct-7B, DiffuCoder-7B-cpGRPO,
    Nemotron-Labs-Diffusion 8B Instruct and the four BD3-LM checkpoints at
    their pinned revisions were compared with the publishers'
    (``KnownCheckpoint.validated``; ``docs/validation.md``); the others are
    known, pinned and read with the same ports, but they are not
    output-validated (their outputs were not compared), so their
    ``checkpoint_origin.verified`` is False. The names
    and their repositories:

    - ``"llada-8b-base"``, ``"llada-8b-instruct"``, ``"llada-1.5"``:
      ``GSAI-ML/LLaDA-8B-Base``, ``GSAI-ML/LLaDA-8B-Instruct`` and
      ``GSAI-ML/LLaDA-1.5`` (:class:`~dlmkit.models.LLaDAModel`,
      :func:`~dlmkit.models.llada_config`).
    - ``"dream-v0-base-7b"``, ``"dream-v0-instruct-7b"``:
      ``Dream-org/Dream-v0-Base-7B`` and ``Dream-org/Dream-v0-Instruct-7B``
      (:class:`~dlmkit.models.DreamModel`, :func:`~dlmkit.models.dream_config`).
    - ``"diffucoder-7b-base"``, ``"diffucoder-7b-instruct"``,
      ``"diffucoder-7b-cpgrpo"``: ``apple/DiffuCoder-7B-Base``, ``-Instruct``
      and ``-cpGRPO`` (:class:`~dlmkit.models.DreamModel`,
      :func:`~dlmkit.models.diffucoder_config`, whose default sampler is that
      of DiffuCoder's routine). Their weights are licensed for non-commercial
      research only.
    - ``"nemotron-labs-diffusion-{3b,8b,14b}-{base,instruct}"``:
      ``nvidia/Nemotron-Labs-Diffusion-{3B,8B,14B}`` (Instruct) and
      ``nvidia/Nemotron-Labs-Diffusion-{3B,8B,14B}-Base``
      (:class:`~dlmkit.models.NemotronDiffusionModel`, the diffusion mode's
      bidirectional network, :func:`~dlmkit.models.nemotron_diffusion_config`;
      :func:`load_published_causal_lm` reads the autoregressive mode).
    - ``"bd3lm-owt-block-size4"``, ``"bd3lm-owt-block-size8"``,
      ``"bd3lm-owt-block-size16"``, ``"bd3lm-owt-block-size1024-pretrain"``:
      ``kuleshov-group/bd3lm-owt-block_size4``, ``_size8``, ``_size16`` and
      ``_size1024-pretrain`` (:class:`~dlmkit.models.DDiTModel`,
      :func:`~dlmkit.models.bd3lm_config` at the block size and time range
      each stores).

    ``options`` go to ``from_pretrained`` (``dtype``, ``device_map``,
    ``quantization_config``, ``revision``, ``token``, ``cache_dir``,
    ``local_files_only``, ...); without ``dtype``, transformers' default
    ``"auto"`` reads each checkpoint in its stored precision. The model is
    returned in eval mode, with ``checkpoint_origin`` set
    (:class:`~dlmkit.models.CheckpointOrigin`). Read the tokenizer with the
    transformers class that reads the publisher's files without their code
    (``PreTrainedTokenizerFast`` for LLaDA and Nemotron-Labs-Diffusion,
    ``Qwen2Tokenizer`` for Dream and DiffuCoder; ``AutoTokenizer`` would ask
    to run the publishers' code). The BD3-LM checkpoints ship no tokenizer:
    read GPT-2's (``GPT2TokenizerFast``, ``openai-community/gpt2``).

    A local copy of the files is read with
    ``DiffusionLanguageModel.from_pretrained(path, preset=...)``; the
    checkpoints that are not in transformers' layout (MDLM, SEDD, ELF, UDLM,
    Duo) with :func:`convert_checkpoint`.

    Raises:
        KeyError: If ``name`` is not a known checkpoint.
        ValueError: If ``name`` is one of the checkpoints that are not in
            transformers' layout (read with :func:`convert_checkpoint`).
        TypeError: For a positional argument after ``name``, ``weights`` or
            ``encoder`` (removed: see above), or ``preset``.
    """
    if args or "weights" in options or "encoder" in options:
        raise TypeError(_REMOVED_ARGUMENTS)
    if "preset" in options:
        raise TypeError(
            "load_published reads a known checkpoint with its own preset; for "
            "another method, use DiffusionLanguageModel.from_pretrained("
            "repository, preset=...)"
        )
    if name in _CHECKPOINTS:
        raise ValueError(
            f"{name} is a checkpoint that is not in transformers' layout: "
            "read it with convert_checkpoint(name, path)"
        )
    try:
        _, checkpoint = known_checkpoint(name)
    except KeyError:
        raise KeyError(
            f"no known checkpoint {name!r}; known: {', '.join(_known_names())}"
        ) from None
    options.setdefault("revision", checkpoint.revision)
    model, info = DiffusionLanguageModel.from_pretrained(
        checkpoint.repository,
        preset=checkpoint.preset,
        output_loading_info=True,
        **options,
    )
    return (model, info) if output_loading_info else model


def convert_checkpoint(
    name: str,
    path: str | os.PathLike[str],
    *,
    encoder: str | os.PathLike[str] | None = None,
    **encoder_options: Any,
) -> DiffusionLanguageModel:
    """Read a published checkpoint that is not in transformers' layout into a
    DLMKit model: the published checkpoints of MDLM, SEDD and ELF, whose
    outputs DLMKit reproduces (``docs/validation.md``), and those of UDLM and
    Duo. Of these, the ``udlm-lm1b`` and ``duo`` networks were compared with
    the publishers' networks on the CPU in float32, with flash-attn's GPU
    kernels replaced by PyTorch computations, and ``duo-distilled`` was not
    (``docs/models/udlm-and-duo.md``).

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
    - ``"udlm-lm1b"``: ``model.safetensors`` of ``kuleshov-group/udlm-lm1b``
      (``udlm_config()``).
    - ``"duo"``, ``"duo-distilled"``: ``model.safetensors`` of ``s-sahoo/duo``
      and of ``s-sahoo/duo-distilled`` (``duo_config()``; the second holds
      weights after a distillation whose round and algorithm the publisher
      does not state).

    The model is built from the method's preset (:mod:`dlmkit.models.presets`)
    and the checkpoint's tensors are renamed into it: every parameter of the
    model (the referenced encoder aside) receives exactly one tensor of its
    shape, and every tensor of the checkpoint is used or dropped by the rules
    above; the rotary frequencies the DDiT checkpoints store are required,
    checked against their formula and dropped (the network computes them). Nothing
    runs code from the checkpoint. The model is returned in eval mode, on the
    CPU in float32. ``save_pretrained`` then writes DLMKit's names, and the
    saved model is read back with ``DiffusionLanguageModel.from_pretrained``
    (with its loading options).

    Args:
        name: One of the names above.
        path: The checkpoint file, or the directory that holds it under its
            published file name (a Hub snapshot, for instance:
            ``huggingface_hub.snapshot_download(repository, revision=...)``).
        encoder: For ``"elf-b"``, where to read the T5 encoder from instead
            of its configured source.
        **encoder_options: For ``"elf-b"``, passed to
            ``T5EncoderModel.from_pretrained`` (``local_files_only``, ...);
            refused for the others.

    Raises:
        KeyError: If ``name`` is not one of these checkpoints.
        TypeError: If options or ``encoder`` are given where none are read.
        ValueError: If the checkpoint's names, shapes or rotary frequencies do
            not fit the model (missing or unexpected tensors included, and a
            DDiT checkpoint without its rotary frequencies).
    """
    if name not in _CHECKPOINTS:
        hint = (
            " (a known published checkpoint: read it with load_published or "
            "DiffusionLanguageModel.from_pretrained)"
            if name in _known_names()
            else ""
        )
        raise KeyError(
            f"no checkpoint {name!r} to convert{hint}; known: {', '.join(_CHECKPOINTS)}"
        )
    if name != "elf-b" and (encoder is not None or encoder_options):
        given = sorted([*encoder_options, *(["encoder"] if encoder else [])])
        raise TypeError(f"{name} takes no options; got {', '.join(given)}")
    spec = _CHECKPOINTS[name]
    file = Path(path)
    if file.is_dir():
        file = file / spec.filename
    config = spec.config()
    model = DiffusionLanguageModel(config)
    converted = spec.convert(_read(file), config)
    expected = set(model.state_dict()) - set(model._keys_to_ignore_on_save or ())
    missing = sorted(expected - set(converted))
    unexpected = sorted(set(converted) - expected)
    if missing or unexpected:
        raise ValueError(
            f"{file} does not fit {name}: missing {missing}, unexpected {unexpected}"
        )
    shapes = model.state_dict()
    for key, tensor in converted.items():
        if tuple(tensor.shape) != tuple(shapes[key].shape):
            raise ValueError(
                f"{file}: {key} has shape {tuple(tensor.shape)}, the model's is "
                f"{tuple(shapes[key].shape)}"
            )
    model.load_state_dict(converted, strict=False)
    if name == "elf-b":
        representation = model.representation
        assert isinstance(representation, ELFRepresentation)
        if encoder is None:
            representation.load_referenced_weights(**encoder_options)
        else:
            representation.load_encoder(os.fspath(encoder), **encoder_options)
    model.eval()
    return model
