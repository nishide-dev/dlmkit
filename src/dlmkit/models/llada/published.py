"""The published LLaDA format: ``GSAI-ML/LLaDA-8B-Base``,
``GSAI-ML/LLaDA-8B-Instruct`` and ``GSAI-ML/LLaDA-1.5`` (one network code and
configuration, other weights), read into :class:`~dlmkit.models.LLaDAModel`."""

from collections.abc import Mapping
from typing import Any

from dlmkit.models._published import KnownCheckpoint, PublishedFormat, check_published
from dlmkit.models.llada.configuration_llada import LLaDAConfig
from dlmkit.models.presets import llada_config

_LLADA_BLOCK = r"^model\.transformer\.blocks\.(\d+)\."
# The parts of a published LLaDA block and their names in the port's block.
_LLADA_BLOCK_PARTS = {
    "q_proj": "self_attn.q_proj",
    "k_proj": "self_attn.k_proj",
    "v_proj": "self_attn.v_proj",
    "attn_out": "self_attn.o_proj",
    "attn_norm": "input_layernorm",
    "ff_norm": "post_attention_layernorm",
    "ff_proj": "mlp.gate_proj",
    "up_proj": "mlp.up_proj",
    "ff_out": "mlp.down_proj",
}
LLADA_KEY_MAPPING: dict[str, str] = {
    r"^model\.transformer\.wte\.": "model.embed_tokens.",
    r"^model\.transformer\.ln_f\.": "model.norm.",
    r"^model\.transformer\.ff_out\.": "lm_head.",
    **{
        _LLADA_BLOCK + part + r"\.": r"model.layers.\1." + target + "."
        for part, target in _LLADA_BLOCK_PARTS.items()
    },
}
"""The names of the published LLaDA checkpoint (as regular expressions) and
their names in :class:`~dlmkit.models.LLaDAModel`, for
``from_pretrained(..., key_mapping=...)``. The published Dream checkpoint has
the names of :class:`~dlmkit.models.DreamModel` and needs none."""

_LLADA_READ = frozenset(
    {
        "d_model",
        "embedding_size",
        "vocab_size",
        "mlp_hidden_size",
        "mlp_ratio",
        "n_layers",
        "n_heads",
        "n_kv_heads",
        "rms_norm_eps",
        "rope_theta",
        "max_sequence_length",
        "mask_token_id",
        "rope_full_precision",
        "init_std",
        "pad_token_id",
        "eos_token_id",
    }
)
_LLADA_REFUSED: dict[str, object] = {
    "activation_type": "silu",
    "alibi": False,
    "attention_layer_norm": False,
    "block_type": "llama",
    "block_group_size": 1,
    "include_bias": False,
    "include_qkv_bias": False,
    "input_emb_norm": False,
    "layer_norm_type": "rms",
    "layer_norm_with_affine": True,
    "bias_for_layer_norm": False,
    "multi_query_attention": None,
    "rope": True,
    "scale_logits": False,
    "weight_tying": False,
    "attention_dropout": 0.0,
    "residual_dropout": 0.0,
    "embedding_dropout": 0.0,
    "clip_qkv": None,
    # Also where the publishers' network builds its rotary table: on the
    # CPU for "meta", which the port reproduces.
    "init_device": "meta",
}
_LLADA_IGNORED = frozenset(
    {
        # Not part of the network.
        "_name_or_path",
        "architectures",
        "auto_map",
        "model_type",
        "transformers_version",
        # Without effect when ALiBi or the attention normalisation is off,
        # which the refused fields require.
        "alibi_bias_max",
        "attention_layer_norm_with_affine",
        # Initialisation of fresh weights, irrelevant to loaded ones
        # (init_std is read as initializer_range).
        "init_cutoff_factor",
        "init_fn",
        # The publishers' training precision; the dtype is chosen at loading.
        "precision",
        # A kernel library of the publishers' network, not its function.
        "flash_attention",
        # The publishers' network has no cache either.
        "use_cache",
    }
)


def llada_config_from_published(config: Mapping[str, Any]) -> LLaDAConfig:
    """The :class:`~dlmkit.models.LLaDAConfig` of a published LLaDA
    ``config.json`` (read as a dict).

    Every field is accounted for:

    - read: ``d_model``, ``embedding_size`` (else ``vocab_size``),
      ``mlp_hidden_size`` (else ``mlp_ratio`` times ``d_model``),
      ``n_layers``, ``n_heads``, ``n_kv_heads``, ``rms_norm_eps``,
      ``rope_theta``, ``max_sequence_length``, ``mask_token_id``,
      ``rope_full_precision``, ``init_std``, ``pad_token_id``,
      ``eos_token_id``;
    - checked, and refused unless at the value of the published LLaDA-8B
      models, which the port implements: ``activation_type`` ("silu"),
      ``alibi``, ``attention_layer_norm``, ``include_bias``,
      ``include_qkv_bias``, ``input_emb_norm``, ``bias_for_layer_norm``,
      ``scale_logits``, ``weight_tying`` (False), ``block_type`` ("llama"),
      ``block_group_size`` (1), ``layer_norm_type`` ("rms"),
      ``layer_norm_with_affine``, ``rope`` (True), ``multi_query_attention``,
      ``clip_qkv`` (None), ``init_device`` ("meta", which also makes the
      publishers' network build its rotary table on the CPU, as the port
      does), and the dropout rates ``attention_dropout``,
      ``residual_dropout``, ``embedding_dropout`` (0.0; the port has no
      dropout);
    - ignored, as irrelevant to the network: ``_name_or_path``,
      ``architectures``, ``auto_map``, ``model_type``,
      ``transformers_version`` (not part of the network), ``alibi_bias_max``
      and ``attention_layer_norm_with_affine`` (without effect when ALiBi and
      the attention normalisation are off), ``init_cutoff_factor``,
      ``init_fn`` (initialisation of fresh weights),
      ``precision`` (the training precision; the dtype is chosen at
      loading), ``flash_attention`` (a kernel library of the publishers'
      network), ``use_cache`` (the publishers' network has no cache; the port's
      cache is passed to each call).

    Any other field is refused, since it may change the network.

    Raises:
        ValueError: If a checked field has another value, or a field is
            unknown.
    """
    check_published(config, _LLADA_READ, _LLADA_REFUSED, _LLADA_IGNORED)
    d_model = config["d_model"]
    intermediate = config.get("mlp_hidden_size") or config["mlp_ratio"] * d_model
    return LLaDAConfig(
        vocab_size=config.get("embedding_size") or config["vocab_size"],
        hidden_size=d_model,
        intermediate_size=intermediate,
        num_hidden_layers=config["n_layers"],
        num_attention_heads=config["n_heads"],
        num_key_value_heads=config.get("n_kv_heads"),
        rms_norm_eps=config["rms_norm_eps"],
        rope_theta=config["rope_theta"],
        max_position_embeddings=config["max_sequence_length"],
        mask_token_id=config["mask_token_id"],
        rope_full_precision=config.get("rope_full_precision", True),
        initializer_range=config.get("init_std", 0.02),
        pad_token_id=config.get("pad_token_id"),
        eos_token_id=config.get("eos_token_id"),
    )


FORMAT = PublishedFormat(
    name="llada",
    model_types=("llada",),
    architectures=("LLaDAModelLM",),
    network_config=llada_config_from_published,
    key_mapping=LLADA_KEY_MAPPING,
    presets={"llada": llada_config},
    tokenizer_class="PreTrainedTokenizerFast",
    checkpoints=(
        KnownCheckpoint(
            "llada-8b-base",
            "GSAI-ML/LLaDA-8B-Base",
            "0f2787f2d87eac5eed8a087d5ecd24277e6255b2",
            "llada",
            validated=True,
        ),
        KnownCheckpoint(
            "llada-8b-instruct",
            "GSAI-ML/LLaDA-8B-Instruct",
            "08b83a6feb34df1a6011b80c3c00c7563e963b07",
            "llada",
            validated=True,
        ),
        # LLaDA-8B-Instruct's network code and configuration, other weights.
        KnownCheckpoint(
            "llada-1.5",
            "GSAI-ML/LLaDA-1.5",
            "84346fd91ba60252d260022201ad6fc5a3468fb2",
            "llada",
            validated=True,
        ),
    ),
)
