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

from dlmkit.models._published import KnownCheckpoint, PublishedFormat, check_published
from dlmkit.models.nemotron_sigma.configuration_nemotron_sigma import (
    ORIGINAL_MAX_POSITIONS,
    NemotronSigmaConfig,
    _check_generation,
    published_rope,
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

NEMOTRON_SIGMA_IGNORED_KEYS = ("noise_schedule.increment_values", "ar_head.weight")
"""The publisher's tensors that are not part of the network: the increments
of the learned noise schedule (the schedule of training; the publisher's
generation reads only the ends of the noise level), and the autoregressive
output layer of the distilled checkpoints, which the publisher's generation
does not evaluate. The network does not hold them, so a model saved with
``save_pretrained`` has neither."""

_PUBLISHED_ROPE: dict[str, object] = {
    "beta_fast": 32.0,
    "beta_slow": 1.0,
    "factor": 16.0,
    "llama_4_scaling_beta": 0.1,
    "mscale": 1.0,
    "mscale_all_dim": 1.0,
    "original_max_position_embeddings": ORIGINAL_MAX_POSITIONS,
    "rope_theta": 1000000.0,
    "rope_type": "yarn",
    "type": "yarn",
}

_READ = frozenset(
    {
        "vocab_size",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "max_position_embeddings",
        "rms_norm_eps",
        "embed_dim",
        "pad_token_id",
        "bos_token_id",
        "eos_token_id",
        # The distilled checkpoints' generation settings, which the network's
        # configuration keeps for the generation (checked below).
        "native_family",
        "native_nfe",
        "sampling_gamma_bounds",
    }
)
_REFUSED: dict[str, object] = {
    # The network the port implements: its activation, the self-conditioning
    # projection, the time conditioning and the output prior.
    "hidden_act": "silu",
    "replaid_selfcond": True,
    "replaid_disable_output_prior": False,
    "replaid_disable_time_conditioning": False,
    "tie_word_embeddings": False,
    # The rotary embedding: YaRN with the published parameters (its factor
    # replaced by the ratio of the two context lengths, as the publisher's
    # network computes it).
    "rope_parameters": _PUBLISHED_ROPE,
    "rope_scaling": _PUBLISHED_ROPE,
    "rope_theta": 1000000.0,
    # The learned schedule's degree (the shape of the ignored increments).
    "schedule_degree": 32,
    # The publisher's block length (the default of the distilled
    # checkpoints' generation).
    "block_size": 32,
}
# Fields of the distilled checkpoints, accepted at their published values.
# The first three set the publisher's generation and are kept in the
# network's configuration; the last two are not read.
_DISTILLED: dict[str, tuple[object, ...]] = {
    "native_family": ("phased_dmd",),
    "native_nfe": (2, 4, 8, 16),
    "include_ar_head": (True, False),
    "phased_dmd_training_config": (None,),
    "sampling_gamma_bounds": (None, [-3.0, 6.0]),
}
_IGNORED = frozenset(
    {
        # Not part of the network.
        "_name_or_path",
        "architectures",
        "auto_map",
        "model_type",
        "transformers_version",
        # The distributed precision; the dtype is chosen at loading.
        "dtype",
        "torch_dtype",
        # The publisher's clean positions read the backbone's token
        # embedding whatever its value (a setting of training).
        "replaid_clean_ar_embedding",
        # The initialisation of new weights, which loaded weights replace.
        "initializer_range",
        # Read separately (it must be present).
        "schedule_parameterization",
        # The autoregressive head (ignored) and a record of training.
        "include_ar_head",
        "phased_dmd_training_config",
    }
)


def nemotron_sigma_config_from_published(
    config: Mapping[str, Any],
) -> NemotronSigmaConfig:
    """The :class:`~dlmkit.models.NemotronSigmaConfig` of a published
    Nemotron-Labs-Sigma ``config.json`` (read as a dict).

    Every field is accounted for:

    - read (an absent field takes the publisher's default, the 8B Base
      value): ``vocab_size``, ``hidden_size``, ``intermediate_size``,
      ``num_hidden_layers``, ``num_attention_heads``,
      ``num_key_value_heads``, ``head_dim``, ``max_position_embeddings``
      (at most 16384, under which the query scaling of the published
      network and of transformers' Ministral 3 are both 1), ``rms_norm_eps``,
      ``embed_dim``, ``pad_token_id``, ``bos_token_id``, ``eos_token_id``;
      the rotary embedding is :func:`published_rope` of
      ``max_position_embeddings`` (YaRN with the factor
      ``max_position_embeddings / 16384``, as the publisher's network
      computes it in place of the nominal factor 16);
    - checked, and refused unless at the published value: ``hidden_act``
      ("silu"), ``replaid_selfcond`` (True), ``replaid_disable_output_prior``
      and ``replaid_disable_time_conditioning`` (False),
      ``tie_word_embeddings`` (False), ``rope_parameters`` and
      ``rope_scaling`` (the published YaRN parameters), ``rope_theta``
      (1,000,000), ``schedule_degree`` (32), ``block_size`` (32), and
      ``schedule_parameterization``, which must be present and
      "projected_bernstein" (the publisher's default when it is absent,
      "legacy", stores the ends of the noise level otherwise);
    - accepted at the values of the published distilled checkpoints and kept
      in the configuration, where the generation reads them (they do not
      change the network): ``native_family`` ("phased_dmd"), ``native_nfe``
      (2, 4, 8 or 16), ``sampling_gamma_bounds`` (null or ``[-3, 6]``);
    - accepted at those values and not read: ``include_ar_head`` (the
      autoregressive head is ignored), ``phased_dmd_training_config``
      (null);
    - ignored: ``_name_or_path``, ``architectures``, ``auto_map``,
      ``model_type``, ``transformers_version`` (not part of the network),
      ``dtype``, ``torch_dtype`` (the dtype is chosen at loading),
      ``replaid_clean_ar_embedding`` (a setting of training; the publisher's
      network reads the clean positions with the backbone's token embedding
      whatever its value) and ``initializer_range`` (the initialisation of
      new weights).

    Any other field is refused, since it may change the network.

    Raises:
        ValueError: If a checked field has another value, a field is
            unknown, ``schedule_parameterization`` is absent, or
            ``max_position_embeddings`` exceeds 16384.
    """
    check_published(config, _READ, _REFUSED, _IGNORED)
    parameterization = config.get("schedule_parameterization")
    if parameterization != "projected_bernstein":
        raise ValueError(
            "the published configuration has schedule_parameterization = "
            f"{parameterization!r}; the port implements only "
            "'projected_bernstein' (the ends of the noise level stored as one "
            "pair, gamma_bounds.endpoint_values)"
        )
    for key, accepted in _DISTILLED.items():
        if key in config and config[key] not in accepted:
            raise ValueError(
                f"the published configuration has {key} = {config[key]!r}; the "
                f"port accepts only {' or '.join(map(repr, accepted))}"
            )
    defaults = NemotronSigmaConfig()
    positions = config.get("max_position_embeddings", 4096)
    if positions > ORIGINAL_MAX_POSITIONS:
        raise ValueError(
            f"the published configuration has max_position_embeddings = "
            f"{positions!r}; the port implements at most {ORIGINAL_MAX_POSITIONS} "
            "(beyond it, the published network scales the queries by the "
            "position in its cache, and transformers' by the position id)"
        )
    return NemotronSigmaConfig(
        vocab_size=config.get("vocab_size", defaults.vocab_size),
        hidden_size=config.get("hidden_size", defaults.hidden_size),
        intermediate_size=config.get("intermediate_size", defaults.intermediate_size),
        num_hidden_layers=config.get("num_hidden_layers", defaults.num_hidden_layers),
        num_attention_heads=config.get(
            "num_attention_heads", defaults.num_attention_heads
        ),
        num_key_value_heads=config.get(
            "num_key_value_heads", defaults.num_key_value_heads
        ),
        head_dim=config.get("head_dim", defaults.head_dim),
        max_position_embeddings=positions,
        rms_norm_eps=config.get("rms_norm_eps", defaults.rms_norm_eps),
        embed_dim=config.get("embed_dim", defaults.embed_dim),
        rope_parameters=published_rope(positions),
        pad_token_id=config.get("pad_token_id"),
        bos_token_id=config.get("bos_token_id", 1),
        eos_token_id=config.get("eos_token_id", 2),
        native_family=config.get("native_family"),
        native_nfe=config.get("native_nfe"),
        sampling_gamma_bounds=config.get("sampling_gamma_bounds"),
    )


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
