"""The one-time conversion of ELF's published training checkpoint into the
plain :class:`~dlmkit.models.elf._plain_modeling.ELF` (private).

``embedded-language-flows/ELF-B-owt-torch`` holds a dump of the training
settings (``config.yml``) and a training checkpoint (``checkpoint_95085``: the
weights, their moving average, the optimizer's state), so transformers cannot
read it as it is. The moving average is read. The names are kept, but for the
two kernels stored as ``(in, out)``. The checkpoint is read with
``torch.load(weights_only=True)``, which rebuilds only tensors and plain
containers.
"""

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import yaml
from torch import Tensor

from dlmkit.models._config import check_published
from dlmkit.models._loading import _read
from dlmkit.models.elf._plain_configuration import ELFConfig
from dlmkit.models.elf._plain_modeling import ELF
from dlmkit.models.elf.configuration_elf import (
    T5_SMALL_ENCODER,
    T5_SMALL_REVISION,
    T5_SMALL_SOURCE,
)

CHECKPOINT = "checkpoint_95085"
"""The name of the published checkpoint's file."""

# The publishers' checkpoint holds the training state besides the moving
# average of the weights, which their evaluation uses and which is read.
_ELF_AVERAGE = "ema_params1"

TRANSPOSED = {
    "proj_kernel": "decode_proj.weight",
    "unembed_kernel": "unembedding.weight",
}
"""The two tensors stored as ``(in, out)``, and the weights of the linear
layers that hold them transposed. Every other name is kept."""

_MODELS: dict[str, dict[str, Any]] = {
    "ELF-B": {"hidden_size": 768, "num_layers": 12, "num_heads": 12},
}
"""The sizes behind the publisher's name of a network (``model``), which the
settings do not state: those of the published checkpoint's tensors."""

_ENCODERS: dict[str, dict[str, Any]] = {
    "t5-small": {
        "encoder": T5_SMALL_ENCODER,
        "encoder_source": T5_SMALL_SOURCE,
        "encoder_revision": T5_SMALL_REVISION,
        # The tokens of the T5 tokenizer, which the settings do not state.
        "vocab_size": 32100,
    },
}
"""The encoder behind ``encoder_model_name``, and the unembedding's tokens."""

_READ_AS = {
    "max_length": "max_position_embeddings",
    "bottleneck_dim": "bottleneck_dim",
    "latent_mean": "latent_mean",
    "latent_std": "latent_std",
}
"""The publisher's fields taken as they are, and the configuration's."""

_REQUIRED: dict[str, object] = {
    # The prefix the network implements.
    "num_time_tokens": 4,
    "num_self_cond_cfg_tokens": 4,
    "num_model_mode_tokens": 4,
    # The model does not record these; the values of the composed preset
    # (elf_config), which a method built for the model assumes.
    "denoiser_p_mean": -1.5,
    "denoiser_p_std": 0.8,
    "denoiser_noise_scale": 2.0,
    "t_eps": 0.05,
    "time_schedule": "logit_normal",
    "decoder_prob": 0.2,
    "decoder_noise_scale": 5.0,
    "decoder_p_mean": 0.8,
    "decoder_p_std": 0.8,
    "self_cond_prob": 0.5,
}

_IGNORED = frozenset(
    {
        # The data, the optimization, the logging and the evaluation of the run.
        "data_path",
        "epochs",
        "global_batch_size",
        "blr",
        "weight_decay",
        "warmup_epochs",
        "warmup_steps",
        "optimizer",
        "ema_decay1",
        "sampling_configs_path",
        "num_samples",
        "log_freq",
        "save_freq",
        "save_last_freq",
        "eval_freq",
        "output_dir",
        "resume",
        "use_wandb",
        "wandb_project",
        "wandb_entity",
        "wandb_run_name",
        "seed",
        "hf_repo_id",
    }
)


def _named(table: Mapping[str, dict[str, Any]], field: str, name: Any) -> Any:
    if not isinstance(name, str) or name not in table:
        raise ValueError(
            f"the published configuration has {field} = {name!r}; the conversion "
            f"knows only {sorted(table)}"
        )
    return table[name]


def elf_config_from_published(settings: Mapping[str, Any]) -> ELFConfig:
    """The :class:`~dlmkit.models.elf._plain_configuration.ELFConfig` of a
    ``config.yml`` in the layout of ``embedded-language-flows/ELF-B-owt-torch``
    (read as a dict).

    Every field is accounted for:

    - read: ``model`` (only ``"ELF-B"``: the file does not state the width,
      the layers and the heads, which are those of the published tensors),
      ``encoder_model_name`` (only ``"t5-small"``: referenced as
      ``google-t5/t5-small`` at the revision the composed preset pins, with
      32,100 tokens in the unembedding, which the file does not state either),
      ``max_length``, ``bottleneck_dim``, ``latent_mean`` and ``latent_std``;
    - required at the published value: the three numbers of prefix tokens
      (``num_time_tokens``, ``num_self_cond_cfg_tokens``,
      ``num_model_mode_tokens``), and the settings of the process and the
      objective, which the model does not record: ``denoiser_p_mean``,
      ``denoiser_p_std``, ``denoiser_noise_scale``, ``t_eps``,
      ``time_schedule``, ``decoder_prob``, ``decoder_noise_scale``,
      ``decoder_p_mean``, ``decoder_p_std`` and ``self_cond_prob``;
    - ignored, their values not checked: the settings of the run's data,
      optimization, logging and evaluation (``_IGNORED``).

    Raises:
        TypeError: If a size is not an integer or a scalar not a number.
        ValueError: If a field is unknown, a read or required field is absent
            or has a value that is not implemented.
    """
    read = frozenset({"model", "encoder_model_name", *_READ_AS})
    absent = sorted((read | set(_REQUIRED)) - set(settings))
    if absent:
        raise ValueError(f"the published configuration has no {', '.join(absent)}")
    check_published(settings, read, _REQUIRED, _IGNORED)
    return ELFConfig(
        **_named(_MODELS, "model", settings["model"]),
        **_named(_ENCODERS, "encoder_model_name", settings["encoder_model_name"]),
        **{name: settings[key] for key, name in _READ_AS.items()},
    )


def convert_elf_checkpoint(
    directory: str | os.PathLike[str],
    *,
    encoder: str | os.PathLike[str] | None = None,
    **encoder_options: Any,
) -> ELF:
    """Read the published ELF checkpoint (``config.yml`` and
    ``checkpoint_95085`` in ``directory``, a snapshot of
    ``embedded-language-flows/ELF-B-owt-torch``) into the plain model.

    Of the checkpoint, the moving average ``ema_params1`` is read; the other
    entries (``params``, the optimizer's state and the rest) are loaded with
    the file and not looked at. 165 of its 167 tensors keep their published
    names and their bits; ``proj_kernel`` and ``unembed_kernel`` become
    ``decode_proj.weight`` and ``unembedding.weight``, transposed.

    The T5 encoder is not in the checkpoint. It is read from
    ``google-t5/t5-small`` at its pinned revision, or from ``encoder``, a local
    copy of it, which does not change the source the configuration names.

    ``save_pretrained`` of the result writes the converted tensors, without
    the encoder's, as a model that ``from_pretrained`` reads (and
    ``AutoModel`` after ``register_plain_models()``), with the encoder from
    its source.

    Args:
        directory: The directory of the two files.
        encoder: Where to read the encoder from instead of its source.
        **encoder_options: Passed to the reading of the encoder (``token``,
            ``cache_dir``, ``local_files_only``, ...).

    Returns:
        The model, in eval mode, on the CPU in float32.

    Raises:
        OSError: If the encoder cannot be read.
        TypeError: As :func:`elf_config_from_published`.
        ValueError: As :func:`elf_config_from_published`; or if the
            checkpoint has no ``ema_params1``, a tensor of it is missing,
            unknown, not float32 or of another shape, or the encoder's source
            lacks weights.
    """
    source = Path(directory)
    settings = yaml.safe_load((source / "config.yml").read_text(encoding="utf-8"))
    if not isinstance(settings, Mapping):
        raise ValueError(f"{source / 'config.yml'} does not hold a mapping")
    config = elf_config_from_published(settings)
    file = source / CHECKPOINT
    average = _read(file).get(_ELF_AVERAGE)
    if not isinstance(average, Mapping):
        raise ValueError(f"{file} has no {_ELF_AVERAGE} (the moving average)")
    model = ELF(config)
    model.load_state_dict(_converted(file, average, model), strict=False)
    if encoder is None:
        model.load_referenced_weights(**encoder_options)
    else:
        model.load_encoder(os.fspath(encoder), **encoder_options)
    return model.eval()


def _converted(file: Path, source: Mapping[str, Any], model: ELF) -> dict[str, Tensor]:
    """The tensors of ``source`` under the model's names, after checking that
    they are exactly the model's but for the encoder's."""
    expected = {
        name: tuple(value.shape)
        for name, value in model.state_dict().items()
        if not name.startswith("encoder.")
    }
    held = {name: key for key, name in TRANSPOSED.items()}
    # Compared under the publisher's names: a file that has a tensor under
    # the name used here does not fit.
    published = {held.get(name, name): name for name in expected}
    missing = sorted(set(published) - set(source))
    unexpected = sorted(set(source) - set(published))
    if missing or unexpected:
        raise ValueError(
            f"{file} does not fit ELF: missing {missing}, unexpected {unexpected}"
        )
    converted: dict[str, Tensor] = {}
    for key, name in published.items():
        found = source[key]
        if not isinstance(found, Tensor) or found.dtype != torch.float32:
            kind = found.dtype if isinstance(found, Tensor) else type(found).__name__
            raise ValueError(f"{file}: {key} is {kind}, expected torch.float32")
        shape = expected[name][::-1] if key in TRANSPOSED else expected[name]
        if tuple(found.shape) != shape:
            raise ValueError(
                f"{file}: {key} has shape {tuple(found.shape)}, expected {shape}"
            )
        converted[name] = found.t() if key in TRANSPOSED else found
    return converted
