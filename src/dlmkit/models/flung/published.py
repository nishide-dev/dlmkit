"""The published FLUNG 8B format: ``black-forest-labs/flung-8b``, read into
:class:`~dlmkit.models.FLUNGModel` and the embedding representation of
:func:`~dlmkit.models.flung_8b_config`.

The publisher's checkpoint is one ``model.safetensors`` of the publisher's
own model class (its code, under a non-commercial licence, is neither run nor
read by this module): the network's tensors, renamed into the composed
model's ``network``; the embedding table, renamed into its
``representation``; and the velocity head, whose output never enters the
result of the publisher's generation with its fixed settings, ignored
(``FLUNG_IGNORED_KEYS``)."""

from collections.abc import Mapping
from typing import Any

from dlmkit.models._published import KnownCheckpoint, PublishedFormat, check_published
from dlmkit.models.flung.configuration_flung import FLUNGConfig
from dlmkit.models.presets import flung_8b_config

FLUNG_KEY_MAPPING: dict[str, str] = {
    r"^embed_table\.weight$": "representation.embedding.weight",
    r"^self_cond_proj\.": "network.self_condition_proj.",
    r"^time_embed\.mlp\.in_layer\.": "network.time_embedding.linear_in.",
    r"^time_embed\.mlp\.out_layer\.": "network.time_embedding.linear_out.",
    r"^ref_time_embed\.mlp\.in_layer\.": "network.target_time_embedding.linear_in.",
    r"^ref_time_embed\.mlp\.out_layer\.": "network.target_time_embedding.linear_out.",
    r"^blocks\.(\d+)\.mod1\.lin\.": r"network.blocks.\1.attention_modulation.",
    r"^blocks\.(\d+)\.attn\.qkv\.": r"network.blocks.\1.qkv.",
    r"^blocks\.(\d+)\.attn\.norm\.query_norm\.scale$": (
        r"network.blocks.\1.query_norm.weight"
    ),
    r"^blocks\.(\d+)\.attn\.norm\.key_norm\.scale$": (
        r"network.blocks.\1.key_norm.weight"
    ),
    r"^blocks\.(\d+)\.attn\.proj\.": r"network.blocks.\1.attention_out.",
    r"^blocks\.(\d+)\.mod2\.lin\.": r"network.blocks.\1.mlp_modulation.",
    r"^blocks\.(\d+)\.mlp\.0\.": r"network.blocks.\1.mlp_in.",
    r"^blocks\.(\d+)\.mlp\.2\.": r"network.blocks.\1.mlp_out.",
    r"^output_head\.proj\.": "network.head.",
}
"""The names of the published FLUNG 8B checkpoint (regular expressions) and
their names in the composed model: the embedding table moves to the
representation's ``embedding``; the self-conditioning projection, the two
time embeddings (``time_embed`` and ``ref_time_embed``, the target time's),
each block's modulations (``mod1`` of the attention, ``mod2`` of the MLP),
fused query-key-value projection, query and key norms (whose ``scale`` is
the weight), output projection and MLP layers, and the output head's linear
layer (``output_head.proj``) move to the network. The velocity head
(``flow_velocity_head.*``) is not renamed; it is ignored
(``FLUNG_IGNORED_KEYS``)."""

FLUNG_IGNORED_KEYS = ("flow_velocity_head.weight", "flow_velocity_head.bias")
"""The publisher's tensors that are not part of the model: the velocity head,
a linear layer that the publisher's generation computes but whose output it
uses only in an update reached when the next time of the grid is at most
0.001; the grid of the published generation settings ends at 0.01, a fixed
setting (``sampler_fixed``, checked at loading), so its output never enters
the result. The network does not hold it, so a model saved with
``save_pretrained`` has no velocity head."""

_SAMPLER_FIXED: dict[str, object] = {
    "block_size": 128,
    "eos_token_id": 151643,
    "eps_min": 0.001,
    "flow_residual_scale": 1.0,
    "noise": "fresh",
    "pad_token_id": 151643,
    "sde_gamma": 5.0,
    "self_cond_guidance": 1.0,
    "t_min": 0.01,
    "time_grid": "linear",
}
_GENERATION_DEFAULTS: dict[str, object] = {
    "max_new_tokens": 2048,
    "seed": 1973,
    "stable_stop": 4,
    "steps": 64,
    "temperature": 0.3,
    "top_p": 0.9,
}

_READ = frozenset({"vocab_size", "d_model", "depth", "n_heads", "swiglu_mult"})
_REFUSED: dict[str, object] = {
    # The representation, the input and the blocks the network implements: an
    # embedding table read as the state (no one-hot simplex), no input norm,
    # gated (SwiGLU) MLPs, linear layers without biases in the blocks.
    "rep_mode": "embedding",
    "input_norm": "none",
    "mlp_type": "swiglu",
    "linear_bias": False,
    # The self-conditioning input and the target time's embedding are part
    # of the network.
    "self_conditioning": True,
    "flow_map": True,
    "attn_backend": "sdpa",
    "dropout": 0.0,
    "tie_word_embeddings": False,
    # Constants of the network: 256 time features, the rotary base.
    "time_embed_dim": 256,
    "rope_theta": 10000.0,
    # The norm of the embedding rows, the preset's representation's.
    "embed_scale": 1.2,
    # The end-of-text and padding token of the publisher's generation.
    "eos_token_id": 151643,
    "pad_token_id": 151643,
    # The publisher's fixed generation settings, and its defaults of the
    # settings a caller may change.
    "sampler_fixed": _SAMPLER_FIXED,
    "generation_defaults": _GENERATION_DEFAULTS,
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
        # transformers' common fields, which the publisher's network does not
        # read.
        "chunk_size_feed_forward",
        "id2label",
        "label2id",
        "is_encoder_decoder",
        "output_attentions",
        "output_hidden_states",
        "problem_type",
        "return_dict",
        # The initialisation of new weights, which loaded weights replace.
        "embed_init",
        "trunk_init",
        "zero_init_head",
        # Training only.
        "freeze_embed",
        "gradient_checkpointing",
        # Read only with options refused above: the width of the MLP that is
        # not gated (mlp_type "gelu"), the scale of the one-hot simplex
        # (rep_mode "simplex").
        "mlp_ratio",
        "onehot_scale",
    }
)


def _intermediate_size(multiple: float, hidden_size: int) -> int:
    """The width of the gated MLP: ``multiple`` times the hidden size, rounded
    up to a multiple of 64 as ``((multiple * hidden_size + 63) // 64) * 64`` in
    floating point (9600 for 8/3 and 3584)."""
    return int((multiple * hidden_size + 63) // 64) * 64


def flung_config_from_published(config: Mapping[str, Any]) -> FLUNGConfig:
    """The :class:`~dlmkit.models.FLUNGConfig` of a published FLUNG 8B
    ``config.json`` (read as a dict).

    Every field is accounted for:

    - read (an absent field takes the publisher's default, the published
      value): ``vocab_size``, ``d_model`` (``hidden_size``), ``depth``
      (``num_layers``), ``n_heads`` (``num_heads``), ``swiglu_mult`` (the
      MLP width ``intermediate_size``: ``swiglu_mult`` times ``d_model``,
      rounded up to a multiple of 64 as ``((swiglu_mult * d_model + 63) //
      64) * 64`` in floating point), and ``embed_rep_dim`` (3584 when
      absent, the publisher's default whatever ``d_model`` is), which must
      equal ``d_model`` (the state is not projected);
    - checked, and refused unless at the published value: ``rep_mode``
      ("embedding"), ``input_norm`` ("none"), ``mlp_type`` ("swiglu"),
      ``linear_bias`` (False), ``self_conditioning`` and ``flow_map``
      (True), ``attn_backend`` ("sdpa"), ``dropout`` (0),
      ``tie_word_embeddings`` (False), ``time_embed_dim`` (256),
      ``rope_theta`` (10000), ``embed_scale`` (1.2, the row norm of the
      preset's representation), ``eos_token_id`` and ``pad_token_id``
      (151643), ``sampler_fixed`` (the publisher's fixed generation
      settings: blocks of 128, gamma 5, fresh noise, a linear grid ending at
      0.01, the cut-off 0.001, no self-conditioning guidance, the velocity
      residual's weight 1, the end-of-text and padding token 151643) and
      ``generation_defaults`` (64 steps, an early stop after 4 unchanged
      steps, temperature 0.3, top-p 0.9, 2048 new tokens, seed 1973); a
      field that is absent takes its published value, as do
      ``sampler_fixed`` and ``generation_defaults`` when null;
    - ignored: ``_name_or_path``, ``architectures``, ``auto_map``,
      ``model_type``, ``transformers_version`` (not part of the network),
      ``dtype``, ``torch_dtype`` (the dtype is chosen at loading),
      transformers' common fields that the publisher's network does not
      read (``chunk_size_feed_forward``, ``id2label``, ``label2id``,
      ``is_encoder_decoder``, ``output_attentions``,
      ``output_hidden_states``, ``problem_type``, ``return_dict``), the
      initialisation of new weights (``embed_init``, ``trunk_init``,
      ``zero_init_head``), training settings (``freeze_embed``,
      ``gradient_checkpointing``), and ``mlp_ratio`` and ``onehot_scale``,
      read by the publisher's network only with a ``mlp_type`` or
      ``rep_mode`` refused above.

    Any other field is refused, since it may change the network.

    Raises:
        ValueError: If a checked field has another value, a field is
            unknown, or ``embed_rep_dim`` differs from ``d_model``.
    """
    # The publisher's configuration takes null for these two as their
    # published values.
    config = {
        key: value
        for key, value in config.items()
        if not (key in ("sampler_fixed", "generation_defaults") and value is None)
    }
    check_published(config, _READ | {"embed_rep_dim"}, _REFUSED, _IGNORED)
    defaults = FLUNGConfig()
    hidden = config.get("d_model", defaults.hidden_size)
    # The publisher's configuration defaults the embedding width to 3584 on
    # its own, not to d_model.
    width = config.get("embed_rep_dim", defaults.hidden_size)
    if width != hidden:
        raise ValueError(
            f"the published configuration has embed_rep_dim = {width!r} and "
            f"d_model = {hidden!r}; the port implements only a state as wide as "
            "the hidden states (no input projection)"
        )
    return FLUNGConfig(
        vocab_size=config.get("vocab_size", defaults.vocab_size),
        hidden_size=hidden,
        num_layers=config.get("depth", defaults.num_layers),
        num_heads=config.get("n_heads", defaults.num_heads),
        intermediate_size=_intermediate_size(
            config.get("swiglu_mult", 8.0 / 3.0), hidden
        ),
    )


FORMAT = PublishedFormat(
    name="flung",
    model_types=("flung",),
    architectures=("FlungModel",),
    network_config=flung_config_from_published,
    key_mapping=FLUNG_KEY_MAPPING,
    presets={"flung_8b": flung_8b_config},
    tokenizer_class="Qwen2Tokenizer",
    checkpoints=(
        KnownCheckpoint(
            "flung-8b",
            "black-forest-labs/flung-8b",
            "38e2406e4850e04e78f2032a7ad4c07e57ce81fe",
            "flung_8b",
            validated=False,
        ),
    ),
    ignored_keys=FLUNG_IGNORED_KEYS,
)
