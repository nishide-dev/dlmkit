"""The published Nemotron-Labs-Sigma format (``nvidia/Nemotron-Labs-Sigma-*``),
read into :class:`~dlmkit.models.NemotronSigmaModel` and the composed model of
:func:`~dlmkit.models.nemotron_sigma_config`.

The publisher's checkpoints hold its own model class (its code is neither run
nor read by this module): the backbone (``encoder``), the output layer
(``diffusion_head``), the projections into the backbone, the embedding table
and the learned ends of the noise level, all renamed into the composed
model's ``network``; the increments of the noise schedule, which the
publisher's generation does not read, and the autoregressive head of the
distilled checkpoints, which it does not evaluate, are ignored
(``NEMOTRON_SIGMA_IGNORED_KEYS``)."""

from collections.abc import Mapping
from typing import Any

from dlmkit.models._published import KnownCheckpoint, PublishedFormat
from dlmkit.models.nemotron_sigma._network_configuration import _check_generation
from dlmkit.models.nemotron_sigma._plain_configuration import network_fields
from dlmkit.models.nemotron_sigma._plain_modeling import NEMOTRON_SIGMA_IGNORED_KEYS
from dlmkit.models.nemotron_sigma.configuration_nemotron_sigma import (
    NemotronSigmaConfig,
)
from dlmkit.models.presets import nemotron_sigma_config
from dlmkit.samplers import NemotronSigmaSampler

NEMOTRON_SIGMA_KEY_MAPPING: dict[str, str] = {
    r"^encoder\.": "model.",
    r"^diffusion_head\.": "lm_head.",
    r"^replaid_": "network.replaid_",
    r"^gamma_bounds\.": "network.gamma_bounds.",
}
"""The names of the published Nemotron-Labs-Sigma checkpoints (regular
expressions) and their names in the composed model: the backbone ``encoder``
becomes the network's ``model`` and the output layer ``diffusion_head`` its
``lm_head`` (names inside the backbone are transformers' Ministral 3 names
already); the projections (``replaid_input_linear``,
``replaid_selfcond_linear``, ``replaid_gamma_linear``), the embedding table
(``replaid_embedding_matrix.matrix``) and the ends of the noise level
(``gamma_bounds.endpoint_values``) keep their names in the network."""


def nemotron_sigma_config_from_published(
    config: Mapping[str, Any],
) -> NemotronSigmaConfig:
    """The :class:`~dlmkit.models.NemotronSigmaConfig` of a published
    Nemotron-Labs-Sigma ``config.json`` (read as a dict), from the arguments
    that :func:`~dlmkit.models.nemotron_sigma._plain_configuration.network_fields`
    gives, which lists how every field is accounted for.

    Raises:
        TypeError, ValueError: As that function and the configuration.
    """
    return NemotronSigmaConfig(**network_fields(config))


def nemotron_sigma_method_options(
    config: Mapping[str, Any], tensors: Mapping[str, Any]
) -> dict[str, Any]:
    """The default sampler a published ``config.json`` (read as a dict, after
    :func:`nemotron_sigma_config_from_published`) sets for
    :func:`~dlmkit.models.nemotron_sigma_config`, from the fields the
    network's configuration keeps, as the publisher's generation takes its
    defaults from them:

    - a distilled checkpoint (``native_family`` "phased_dmd"):
      ``NemotronSigmaSampler(native_nfe, method="fresh_x0",
      block_length=block_size, score_temp=1.0)``, the settings its
      generation fixes (one guidance, the argmax readout and 128 new tokens
      as by default; the grid's ends are the configuration's
      ``sampling_gamma_bounds``, which the sampler reads from the network);
    - otherwise nothing (the preset's default sampler, the publisher's
      defaults; ``sampling_gamma_bounds``, when given, is read from the
      network as well).

    ``tensors`` is not read (the format reads none before loading).

    Raises:
        ValueError: If the generation fields are not as
            :class:`~dlmkit.models.NemotronSigmaConfig` takes them.
    """
    del tensors
    family, steps, _ = _check_generation(
        config.get("native_family"),
        config.get("native_nfe"),
        config.get("sampling_gamma_bounds"),
    )
    if family is None or steps is None:
        return {}
    return {
        "sampler": NemotronSigmaSampler(
            steps,
            method="fresh_x0",
            block_length=config.get("block_size", 32),
            score_temp=1.0,
        )
    }


def _checkpoint(
    suffix: str, revision: str, *, validated: bool = False
) -> KnownCheckpoint:
    return KnownCheckpoint(
        f"nemotron-labs-sigma-{suffix.lower()}",
        f"nvidia/Nemotron-Labs-Sigma-{suffix}",
        revision,
        "nemotron_sigma",
        validated=validated,
    )


FORMAT = PublishedFormat(
    name="nemotron_sigma",
    model_types=("nemotron_labs_sigma",),
    architectures=("NemotronLabsSigmaModel",),
    network_config=nemotron_sigma_config_from_published,
    key_mapping=NEMOTRON_SIGMA_KEY_MAPPING,
    presets={"nemotron_sigma": nemotron_sigma_config},
    tokenizer_class="PreTrainedTokenizerFast",
    # Two checkpoints were compared with the publisher's code on their
    # published weights on a GPU; the others are read by the same code but
    # their outputs were not compared.
    checkpoints=(
        _checkpoint("8B", "1ce07d33fb6af06b6d2bf8a60decd360f114caa8"),
        _checkpoint(
            "8B-instruct", "cd032e1bb5e3890d285b0e30ea189ebd1f889f12", validated=True
        ),
        _checkpoint("3B", "a1ce62ecb9fcc25e5cfba7eff81e3e6ee5173ebd"),
        _checkpoint("3B-instruct", "82ec3a7ae90ae4b9d50311ae9cc055202b7d0f30"),
        _checkpoint("distill-8B-nfe2", "22b79cc558b90af79c259b811a56f28ee52addb3"),
        _checkpoint(
            "distill-8B-nfe4",
            "a0d7c889d6087e293857748b5a18c7ce37ed2f10",
            validated=True,
        ),
        _checkpoint("distill-8B-nfe8", "f97bbf6d2d333296241a5587cb03568f6a0e944a"),
        _checkpoint("distill-8B-nfe16", "46fc66b26da987151c54697630c33d3ff4b8b4f9"),
        _checkpoint("distill-3B-nfe2", "851fe8c57132f57efd2c90e9f0c787558cb47eeb"),
        _checkpoint("distill-3B-nfe4", "c57bed9b80e3630c8f11f7c6e0df80884e9279b3"),
        _checkpoint("distill-3B-nfe8", "7aba5fd3190b026e21ac7864d27010ac2b4590cd"),
        _checkpoint("distill-3B-nfe16", "82add3b03306c79a5c339a51a8534abd3c96ab37"),
    ),
    ignored_keys=NEMOTRON_SIGMA_IGNORED_KEYS,
    method_options=nemotron_sigma_method_options,
)
