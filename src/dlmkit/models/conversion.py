"""Reading weights saved under other names: the earlier implementation's state
dicts, and the published checkpoints of the validated methods.

Both are converted on load into DLMKit's names, so a model saved afterwards
with ``save_pretrained`` holds DLMKit's names and is read back with
``from_pretrained`` alone. Nothing here downloads or runs code from a
checkpoint: safetensors files are read with safetensors, pickle-based files
with ``torch.load(weights_only=True)``, which rebuilds only tensors and plain
containers.
"""

import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file
from torch import Tensor

from dlmkit.models.diffusion_lm.configuration_diffusion_lm import DiffusionLMConfig
from dlmkit.models.diffusion_lm.modeling_diffusion_lm import DiffusionLMModel
from dlmkit.models.elf.modeling_elf import ELFRepresentation

_LEGACY_PREFIXES = {"denoiser.": "network.", "representation.": "representation."}


def convert_legacy_state_dict(state_dict: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """The state dict of an earlier-implementation model (DLMKit v0.5.0) under
    the names of :class:`~dlmkit.models.DiffusionLMModel`.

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
    config: Callable[[], DiffusionLMConfig]
    convert: Callable[[dict[str, Any], DiffusionLMConfig], dict[str, Tensor]]


def _read(path: Path) -> dict[str, Any]:
    if path.suffix == ".safetensors":
        return dict(load_file(path))
    loaded = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(loaded, Mapping):
        raise ValueError(f"{path} does not hold a mapping of tensors")
    return dict(loaded)


def _convert_ddit(
    prefix: str, scalars: tuple[str, ...] = ()
) -> Callable[[dict[str, Any], DiffusionLMConfig], dict[str, Tensor]]:
    rename = _ddit_key(prefix)

    def convert(source: dict[str, Any], config: DiffusionLMConfig) -> dict[str, Tensor]:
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
    source: dict[str, Any], config: DiffusionLMConfig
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


def _mdlm() -> DiffusionLMConfig:
    from dlmkit.models.presets import mdlm_config

    return mdlm_config()


def _sedd() -> DiffusionLMConfig:
    from dlmkit.models.presets import sedd_config

    return sedd_config()


def _elf() -> DiffusionLMConfig:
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


def load_published(
    name: str,
    weights: str | os.PathLike[str],
    *,
    encoder: str | os.PathLike[str] | None = None,
    **encoder_options: Any,
) -> DiffusionLMModel:
    """Read a published checkpoint into a DLMKit model.

    The model is built from the method's preset (:mod:`dlmkit.models.presets`)
    and the checkpoint's tensors are renamed into it: every parameter of the
    model (a referenced encoder aside) receives exactly one tensor of its
    shape, and every tensor of the checkpoint is used or dropped by the rule
    below. The model is returned in eval mode on the CPU in float32;
    ``save_pretrained`` then writes DLMKit's names.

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

    Args:
        name: One of the names above.
        weights: The checkpoint file, or the directory that holds it under
            its published file name (a Hub snapshot, for instance:
            ``huggingface_hub.snapshot_download(repository, revision=...)``).
        encoder: For ``"elf-b"``, where to read the T5 encoder from instead
            of its configured source.
        **encoder_options: For ``"elf-b"``, passed to
            ``T5EncoderModel.from_pretrained`` (``local_files_only``, ...).

    Raises:
        KeyError: If ``name`` is not known.
        ValueError: If the checkpoint's names, shapes or rotary frequencies do
            not fit the model (missing or unexpected tensors included).
    """
    if name not in PUBLISHED:
        raise KeyError(
            f"no published checkpoint {name!r}; known: {', '.join(PUBLISHED)}"
        )
    spec = PUBLISHED[name]
    path = Path(weights)
    if path.is_dir():
        path = path / spec.filename
    config = spec.config()
    model = DiffusionLMModel(config)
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
            representation.load_referenced_weights(**encoder_options)
        else:
            representation.load_encoder(os.fspath(encoder), **encoder_options)
    model.eval()
    return model
