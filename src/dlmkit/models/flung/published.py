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

from dlmkit.models._published import KnownCheckpoint, PublishedFormat
from dlmkit.models.flung._plain_configuration import network_sizes
from dlmkit.models.flung._plain_modeling import FLUNG_IGNORED_KEYS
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


def flung_config_from_published(config: Mapping[str, Any]) -> FLUNGConfig:
    """The :class:`~dlmkit.models.FLUNGConfig` of a published FLUNG 8B
    ``config.json`` (read as a dict): the sizes that
    :func:`~dlmkit.models.flung._plain_configuration.network_sizes` gives,
    which lists how every field is accounted for.

    Raises:
        TypeError, ValueError: As that function.
    """
    return FLUNGConfig(**network_sizes(config))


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
            validated=True,
        ),
    ),
    ignored_keys=FLUNG_IGNORED_KEYS,
)
