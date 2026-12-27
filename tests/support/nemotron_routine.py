"""The composed Nemotron-Labs-Diffusion model for the bias and the reference of
``tests/support/nemotron_reference.py``."""

from typing import Any, cast

import torch
from torch.utils.hooks import RemovableHandle

from dlmkit.models import (
    DiffusionLanguageModel,
    NemotronDiffusionConfig,
    NemotronDiffusionModel,
    nemotron_diffusion_config,
)
from tests.support import nemotron_reference
from tests.support.nemotron_reference import (  # noqa: F401 - re-exported
    BIG,
    EOS,
    MASK,
    MAX_POSITIONS,
    PAD,
    VOCAB,
    Bias,
    Reference,
    Rule,
    install,
)


def network_config() -> NemotronDiffusionConfig:
    """A tiny Ministral 3 shape with the published rotary embedding (YaRN)
    and query scaling."""
    return NemotronDiffusionConfig(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=48,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_hidden_layers=2,
        max_position_embeddings=MAX_POSITIONS,
        mask_token_id=MASK,
        bos_token_id=1,
        eos_token_id=EOS,
        rope_parameters={
            "rope_type": "yarn",
            "rope_theta": 10000.0,
            "factor": 4.0,
            "original_max_position_embeddings": MAX_POSITIONS,
            "llama_4_scaling_beta": 0.1,
        },
    )


def model(dtype: torch.dtype = torch.float64, seed: int = 0) -> DiffusionLanguageModel:
    """The preset's composed model on the tiny network, every weight replaced
    by random values large enough for the attention to be far from
    uniform."""
    composed = DiffusionLanguageModel(
        nemotron_diffusion_config(network=network_config())
    )
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in composed.network.parameters():
            parameter.copy_(
                torch.randn(parameter.shape, generator=generator, dtype=parameter.dtype)
                * 0.3
            )
    composed.network.set_attn_implementation("sdpa")
    return composed.to(dtype).eval()


def network_of(composed: DiffusionLanguageModel) -> NemotronDiffusionModel:
    return cast(NemotronDiffusionModel, composed.network)


def reference(network: NemotronDiffusionModel, *args: Any, **options: Any) -> Reference:
    """The reference on the port's backbone and output layer."""
    return nemotron_reference.run_reference(
        network.model, network.lm_head, *args, **options
    )


def record_calls(composed: DiffusionLanguageModel) -> tuple[list[str], RemovableHandle]:
    return nemotron_reference.record_calls(network_of(composed))
