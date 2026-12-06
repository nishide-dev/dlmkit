"""The published BD3-LM format: ``kuleshov-group/bd3lm-owt-block_size{4,8,16}``
and ``kuleshov-group/bd3lm-owt-block_size1024-pretrain`` (Arriola et al.,
2025), read into :class:`~dlmkit.models.DDiTModel` without time conditioning,
with the method of :func:`~dlmkit.models.bd3lm_config` at the block size and
the time range stored in each checkpoint."""

from collections.abc import Mapping
from typing import Any

import torch
from torch import Tensor

from dlmkit.models._published import KnownCheckpoint, PublishedFormat, check_published
from dlmkit.models.ddit.configuration_ddit import DDiTConfig
from dlmkit.models.presets import bd3lm_config

BD3LM_KEY_MAPPING: dict[str, str] = {
    r"^backbone\.vocab_embed\.embedding$": "network.embedding.weight",
    r"^backbone\.output_layer\.linear\.": "network.head.",
    r"^backbone\.(?!rotary_emb\.)": "network.backbone.",
}
"""The names of the published BD3-LM checkpoints (regular expressions) and
their names in the composed model: the token embedding and the output
projection move to the DDiT's ``embedding`` and ``head``, the other tensors
of the publisher's ``backbone`` (the time embedding, the blocks, the final
layer's norm and modulation) keep their names under the DDiT's
``backbone``. The stored rotary frequencies are not renamed (they are
ignored, see ``BD3LM_IGNORED_KEYS``)."""

BD3LM_IGNORED_KEYS = (
    "backbone.rotary_emb.inv_freq",
    "sampling_eps_min",
    "sampling_eps_max",
)
"""The publisher's tensors that are not weights of the network:

- ``backbone.rotary_emb.inv_freq``: the rotary frequencies, a buffer the
  publisher's network computes as ``1 / 10000^(2j / d)`` in float32 and
  saves; the DDiT read by this format computes its own with the same float32
  expression (``rotary_frequencies="reciprocal"``). On every load
  (``check_checkpoint``) the stored values are compared with the formula in
  float64: a buffer that deviates by more than a relative ``2^-20`` is
  refused; one within that tolerance is accepted and not used. The four
  published checkpoints' stored values are within it, and equal to the
  values the DDiT computes on the CPU.
- ``sampling_eps_min``, ``sampling_eps_max``: the clipping range the
  publisher's training tuned and stored as scalars (Sec. 5.3 of the paper);
  they are read as the method's time range (``method_options``), not weights;
  both bounds or neither must be stored.
"""

_READ = frozenset(
    {
        "vocab_size",
        "hidden_dim",
        "n_blocks",
        "n_heads",
        "cond_dim",
        "dropout",
        "model_length",
        "block_size",
        "cross_attn",
    }
)
_REFUSED: dict[str, object] = {
    # The modulated blocks and the bidirectional attention of the released
    # models; the time is replaced by 0, as in the DDiT without time
    # conditioning.
    "adaln": True,
    "causal": False,
    "time_conditioning": False,
}
_IGNORED = frozenset(
    {
        # Not part of the network.
        "_name_or_path",
        "architectures",
        "auto_map",
        "model_type",
        "transformers_version",
        "return_dict",
        # The training precision; the dtype is chosen at loading.
        "torch_dtype",
        # The attention kernel of the publisher's network (flex attention or
        # SDPA with the same mask), not its function.
        "attn_backend",
        # Whether the checkpoint stores its clipping range; when it does, the
        # stored tensors are read.
        "var_min",
        # The configuration's defaults of the clipping range, which the
        # stored tensors replace (the released checkpoints store the tuned
        # range).
        "sampling_eps_min",
        "sampling_eps_max",
    }
)


def bd3lm_network_from_published(config: Mapping[str, Any]) -> DDiTConfig:
    """The :class:`~dlmkit.models.DDiTConfig` of a published BD3-LM
    ``config.json`` (read as a dict).

    Every field is accounted for:

    - read: ``vocab_size``, ``hidden_dim`` (``hidden_size``), ``n_blocks``
      (``num_layers``), ``n_heads`` (``num_heads``), ``cond_dim``,
      ``dropout``, ``model_length`` (``max_position_embeddings``, the
      context the network was trained on), and, checked here and read by
      the method options, ``block_size`` (it must divide ``model_length``)
      and ``cross_attn`` (the two-stream training of blocks smaller than the
      context: True exactly when ``block_size < model_length``);
    - checked, and refused unless at the value of the released models:
      ``adaln`` (True), ``causal`` (False), ``time_conditioning`` (False);
    - ignored: ``_name_or_path``, ``architectures``, ``auto_map``,
      ``model_type``, ``transformers_version``, ``return_dict`` (not part of
      the network), ``torch_dtype`` (the dtype is chosen at loading),
      ``attn_backend`` (the kernel), ``var_min``, ``sampling_eps_min``,
      ``sampling_eps_max`` (the configuration's defaults of the clipping
      range; the checkpoint's stored range is read instead).

    Any other field is refused, since it may change the network. The DDiT
    computes its rotary frequencies with the publisher's float32 expression,
    ``1 / 10000^(2j / d)`` (``rotary_frequencies="reciprocal"``).

    Raises:
        ValueError: If a checked field has another value, a field is
            unknown, ``block_size`` does not divide ``model_length``, or
            ``cross_attn`` does not match the block size.
    """
    check_published(config, _READ, _REFUSED, _IGNORED)
    block_size, length = int(config["block_size"]), int(config["model_length"])
    if block_size < 1 or length % block_size != 0:
        raise ValueError(
            f"the published model_length {length} is not a whole number of blocks "
            f"of block_size {block_size}"
        )
    if bool(config["cross_attn"]) != (block_size < length):
        raise ValueError(
            f"the published cross_attn is {config['cross_attn']!r} with block_size "
            f"{block_size} and model_length {length}; the released models train "
            "blocks smaller than the context with the two-stream attention "
            "(cross_attn True) and one block over the context without it"
        )
    return DDiTConfig(
        vocab_size=config["vocab_size"],
        hidden_size=config["hidden_dim"],
        num_layers=config["n_blocks"],
        num_heads=config["n_heads"],
        cond_dim=config["cond_dim"],
        dropout=config["dropout"],
        time_conditioning=False,
        rotary_frequencies="reciprocal",
        max_position_embeddings=length,
    )


_ROTARY_TOLERANCE = 2.0**-20


def _decimal(value: float) -> float:
    """The shortest decimal whose float32 rounding is ``value`` (a float32
    stored scalar): 0.45 for float32's 0.449999988..."""
    for digits in range(1, 10):
        candidate = float(f"{value:.{digits}g}")
        if torch.tensor(candidate, dtype=torch.float32).item() == value:
            return candidate
    return value


def bd3lm_check_checkpoint(
    config: Mapping[str, Any], tensors: Mapping[str, Tensor]
) -> None:
    """Refuse a published BD3-LM checkpoint whose ignored tensors do not hold
    what the network assumes: stored rotary frequencies that deviate from
    ``1 / 10000^(2j / d)`` (computed in float64) by more than a relative
    ``2^-20``, or a clipping range stored with only one bound. Frequencies
    within the tolerance are accepted; they are then ignored, and the DDiT
    computes its own (``1 / 10000^(2j / d)`` in float32,
    ``rotary_frequencies="reciprocal"``). Runs on every load of the format.

    Raises:
        ValueError: If the rotary frequencies deviate beyond the tolerance or
            have another shape, or only one bound of the range is stored.
    """
    rotary = tensors.get("backbone.rotary_emb.inv_freq")
    if rotary is not None:
        head_dim = int(config["hidden_dim"]) // int(config["n_heads"])
        exponents = torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim
        expected = 1.0 / 10_000.0**exponents
        if rotary.shape != expected.shape:
            raise ValueError(
                f"backbone.rotary_emb.inv_freq has shape {tuple(rotary.shape)}, "
                f"expected {tuple(expected.shape)}"
            )
        relative = ((rotary.double() - expected).abs() / expected).max().item()
        if not relative <= _ROTARY_TOLERANCE:
            raise ValueError(
                f"backbone.rotary_emb.inv_freq deviates from 1 / 10000^(2j / "
                f"{head_dim}) by {relative} (relative), more than "
                f"{_ROTARY_TOLERANCE}; the network computes the rotation from "
                "that formula"
            )
    low, high = tensors.get("sampling_eps_min"), tensors.get("sampling_eps_max")
    if (low is None) != (high is None):
        raise ValueError(
            "the checkpoint stores only one of sampling_eps_min and sampling_eps_max"
        )


def bd3lm_method_options(
    config: Mapping[str, Any], tensors: Mapping[str, Tensor]
) -> dict[str, Any]:
    """The options of :func:`~dlmkit.models.bd3lm_config` stored in a
    published BD3-LM checkpoint (after :func:`bd3lm_check_checkpoint`):
    ``block_size`` from ``config.json``, and, when the checkpoint stores its
    clipping range, ``time_sampler`` = ``ClippedUniformTimeSampler(low,
    high)`` with each stored float32 scalar read as the shortest decimal
    that rounds to it. Without a stored range the preset's time distribution
    is kept.

    Raises:
        ValueError: If the range is refused by ``ClippedUniformTimeSampler``.
    """
    from dlmkit.schedules import ClippedUniformTimeSampler

    options: dict[str, Any] = {"block_size": int(config["block_size"])}
    low, high = tensors.get("sampling_eps_min"), tensors.get("sampling_eps_max")
    if low is not None and high is not None:
        options["time_sampler"] = ClippedUniformTimeSampler(
            _decimal(float(low)), _decimal(float(high))
        )
    return options


FORMAT = PublishedFormat(
    name="bd3lm",
    model_types=("bd3lm",),
    architectures=("BD3LM",),
    network_config=bd3lm_network_from_published,
    key_mapping=BD3LM_KEY_MAPPING,
    presets={"bd3lm": bd3lm_config},
    tokenizer_class="GPT2TokenizerFast",
    checkpoints=(
        KnownCheckpoint(
            "bd3lm-owt-block-size4",
            "kuleshov-group/bd3lm-owt-block_size4",
            "6c644588fb54b81052e5bb9f059408a16d6d63ec",
            "bd3lm",
            validated=True,
        ),
        KnownCheckpoint(
            "bd3lm-owt-block-size8",
            "kuleshov-group/bd3lm-owt-block_size8",
            "a3a72f0c67993b60a53fd09e85374b777b409f98",
            "bd3lm",
            validated=True,
        ),
        KnownCheckpoint(
            "bd3lm-owt-block-size16",
            "kuleshov-group/bd3lm-owt-block_size16",
            "70129eacd09fe73158c81e46e9f4041d1c521ef6",
            "bd3lm",
            validated=True,
        ),
        KnownCheckpoint(
            "bd3lm-owt-block-size1024-pretrain",
            "kuleshov-group/bd3lm-owt-block_size1024-pretrain",
            "745abdce30b29e338dc50467422cf70a4e69cfd0",
            "bd3lm",
            validated=True,
        ),
    ),
    ignored_keys=BD3LM_IGNORED_KEYS,
    checkpoint_tensors=BD3LM_IGNORED_KEYS,
    check_checkpoint=bd3lm_check_checkpoint,
    method_options=bd3lm_method_options,
)
