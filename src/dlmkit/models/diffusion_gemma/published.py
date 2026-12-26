"""The published DiffusionGemma format: ``google/diffusiongemma-26B-A4B-it``,
read into :class:`~dlmkit.models.DiffusionGemmaModel` (text only).

The publisher's checkpoint is transformers' ``DiffusionGemmaForBlockDiffusion``
saved as it is: the text layers once, under the decoder (the encoder's are
tied to them and the output layer to the decoder's input embedding), the
encoder's per-layer ``layer_scalar`` buffers, and a vision tower with its
embedding projection. The text tensors are renamed into the network; the
vision tensors are dropped by the network class itself (its
``_keys_to_ignore_on_load_unexpected``), on every load of that class, since
the port has no vision tower. The format's ``ignored_keys`` stay empty."""

from collections.abc import Mapping
from typing import Any

from transformers.models.diffusion_gemma.configuration_diffusion_gemma import (
    DiffusionGemmaTextConfig,
)

from dlmkit.models._config import check_published
from dlmkit.models._published import KnownCheckpoint, PublishedFormat
from dlmkit.models.diffusion_gemma.configuration_diffusion_gemma import (
    DiffusionGemmaConfig,
)
from dlmkit.models.presets import diffusion_gemma_config

DIFFUSION_GEMMA_KEY_MAPPING: dict[str, str] = {
    r"^model\.decoder\.": "network.decoder.",
    r"^model\.encoder\.language_model\.": "network.encoder.",
}
"""The names of the published DiffusionGemma checkpoint (as regular
expressions) and their names in the composed model: the decoder's tensors
move to the network's ``decoder``, the encoder's text model (in the
published file, only its layers' ``layer_scalar`` buffers) to its
``encoder``. The names inside are transformers' already. The vision tensors
(``model.encoder.vision_tower.*``, ``model.encoder.embed_vision.*``) are not
renamed here; the network class ignores them."""

_READ = frozenset(
    {
        "text_config",
        "canvas_length",
        "eos_token_id",
        "initializer_range",
    }
)
_REFUSED: dict[str, object] = {
    # The published encoder, decoder and output layer share their weights;
    # an untied checkpoint has another layout, which has not been read.
    "tie_word_embeddings": True,
}
_IGNORED = frozenset(
    {
        # Not part of the network.
        "_name_or_path",
        "architectures",
        "model_type",
        "transformers_version",
        # The distributed precision; the dtype is chosen at loading.
        "dtype",
        "torch_dtype",
        # The vision tower and its tokens: the port is text only.
        "vision_config",
        "boi_token_id",
        "eoi_token_id",
        "image_token_id",
        "vision_soft_tokens_per_image",
    }
)

_TEXT_READ = frozenset(
    {
        "vocab_size",
        "hidden_size",
        "intermediate_size",
        "num_hidden_layers",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "hidden_activation",
        "max_position_embeddings",
        "initializer_range",
        "rms_norm_eps",
        "pad_token_id",
        "eos_token_id",
        "bos_token_id",
        "rope_parameters",
        "attention_bias",
        "attention_dropout",
        "sliding_window",
        "layer_types",
        "final_logit_softcapping",
        "num_experts",
        "top_k_experts",
        "moe_intermediate_size",
        # The full-attention layers' sizes: in the published file as
        # global_head_dim and num_global_key_value_heads, in the file
        # transformers' save_pretrained writes as per_layer_config.
        "global_head_dim",
        "num_global_key_value_heads",
        "per_layer_config",
    }
)
_TEXT_REFUSED: dict[str, object] = {
    # Text tokens attend causally in the encoder; "all" makes it
    # bidirectional, which the port does not implement.
    "use_bidirectional_attention": "vision",
    "tie_word_embeddings": True,
}
_TEXT_IGNORED = frozenset(
    {
        "_name_or_path",
        "model_type",
        "dtype",
        "torch_dtype",
    }
)
_LEGACY_LAYER_FIELDS = ("global_head_dim", "num_global_key_value_heads")


def diffusion_gemma_config_from_published(
    config: Mapping[str, Any],
) -> DiffusionGemmaConfig:
    """The :class:`~dlmkit.models.DiffusionGemmaConfig` of a published
    DiffusionGemma ``config.json`` (read as a dict), text only.

    Every field is accounted for, at the top level and in ``text_config``:

    - read at the top level: ``text_config`` (below), ``canvas_length``,
      ``eos_token_id``, ``initializer_range``;
    - read in ``text_config`` (passed to transformers' text configuration,
      whose classes the network is): ``vocab_size``, ``hidden_size``,
      ``intermediate_size``, ``num_hidden_layers``,
      ``num_attention_heads``, ``num_key_value_heads``, ``head_dim``,
      ``hidden_activation``, ``max_position_embeddings``,
      ``initializer_range``, ``rms_norm_eps``, ``pad_token_id``,
      ``eos_token_id``, ``bos_token_id``, ``rope_parameters``,
      ``attention_bias``, ``attention_dropout``, ``sliding_window``,
      ``layer_types``, ``final_logit_softcapping``, ``num_experts``,
      ``top_k_experts``, ``moe_intermediate_size``, and the sizes of the
      full-attention layers in either of their two forms: ``global_head_dim``
      and ``num_global_key_value_heads`` (the published file) or
      ``per_layer_config`` (the file transformers' ``save_pretrained``
      writes), not both;
    - checked, and refused unless at the published value:
      ``tie_word_embeddings`` (True, at both levels),
      ``use_bidirectional_attention`` in ``text_config`` ("vision": text
      tokens attend causally in the encoder);
    - ignored: ``_name_or_path``, ``architectures``, ``model_type``,
      ``transformers_version`` (not part of the network), ``dtype``,
      ``torch_dtype`` (the dtype is chosen at loading), at both levels; and
      the vision settings ``vision_config``, ``boi_token_id``,
      ``eoi_token_id``, ``image_token_id``, ``vision_soft_tokens_per_image``
      (the port has no vision tower).

    Any other field is refused, since it may change the network.

    Raises:
        ValueError: If a checked field has another value, a field is
            unknown, ``text_config`` is missing or not a mapping, or it gives
            the full-attention layers' sizes in both forms.
    """
    check_published(config, _READ, _REFUSED, _IGNORED)
    text = config.get("text_config")
    if not isinstance(text, Mapping):
        raise ValueError(
            "the published configuration needs a text_config mapping; got "
            f"{type(text).__name__}"
        )
    check_published(text, _TEXT_READ, _TEXT_REFUSED, _TEXT_IGNORED)
    legacy = [key for key in _LEGACY_LAYER_FIELDS if key in text]
    if "per_layer_config" in text and legacy:
        raise ValueError(
            "the published text_config gives the full-attention layers' sizes "
            f"twice, as per_layer_config and as {', '.join(legacy)}; it must give "
            "one form"
        )
    fields = {key: text[key] for key in _TEXT_READ if key in text}
    # transformers writes the soft cap only when it is not its default; the
    # converted configuration always states it.
    fields.setdefault(
        "final_logit_softcapping", DiffusionGemmaTextConfig.final_logit_softcapping
    )
    if "use_bidirectional_attention" in text:
        fields["use_bidirectional_attention"] = text["use_bidirectional_attention"]
    options = {key: config[key] for key in _READ - {"text_config"} if key in config}
    return DiffusionGemmaConfig(text_config=fields, **options)


FORMAT = PublishedFormat(
    name="diffusion_gemma",
    model_types=("diffusion_gemma",),
    architectures=("DiffusionGemmaForBlockDiffusion",),
    network_config=diffusion_gemma_config_from_published,
    key_mapping=DIFFUSION_GEMMA_KEY_MAPPING,
    presets={"diffusion_gemma": diffusion_gemma_config},
    tokenizer_class="GemmaTokenizer",
    checkpoints=(
        KnownCheckpoint(
            "diffusiongemma-26b-a4b-it",
            "google/diffusiongemma-26B-A4B-it",
            "f7f5b7f5fa82ffc52addd066915886d497f5517b",
            "diffusion_gemma",
            validated=True,
        ),
    ),
)
