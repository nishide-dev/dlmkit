"""A small random DiffusionGemma: transformers' model bound to the method, and
the states it takes. The weights are moved away from their initial values by
seeded noise, so that every norm, scalar and expert is non-trivial."""

from typing import Any

import torch
from torch import Tensor, nn
from transformers import DiffusionGemmaConfig, DiffusionGemmaForBlockDiffusion

from dlmkit.methods import diffusion_gemma_method
from dlmkit.methods.method import BoundMethod
from dlmkit.models.diffusion_gemma.modeling_diffusion_gemma import DiffusionGemmaWrapper
from dlmkit.types import DiffusionState

V = 97


W = 8


C = 6


LAYER_TYPES = [
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "full_attention",
]


TEXT: dict[str, Any] = {
    "vocab_size": V,
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "global_head_dim": 16,
    "num_global_key_value_heads": 1,
    "sliding_window": W,
    "layer_types": LAYER_TYPES,
    "num_experts": 4,
    "top_k_experts": 2,
    "moe_intermediate_size": 16,
    "use_bidirectional_attention": "vision",
    "max_position_embeddings": 512,
}


# transformers' model holds a vision tower, which the port drops; its size
# does not enter any text computation.
VISION: dict[str, Any] = {
    "model_type": "gemma4_vision",
    "hidden_size": 16,
    "intermediate_size": 32,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "global_head_dim": 8,
}


def perturb(module: nn.Module, seed: int) -> None:
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _, parameter in sorted(module.named_parameters()):
            noise = torch.randn(parameter.shape, generator=generator)
            parameter.add_(0.05 * noise.to(parameter.dtype))


def structure(clean: int, length: int) -> Tensor:
    """Causal over the clean prefix, every key for the canvas rows."""
    rows = torch.arange(length)[:, None]
    columns = torch.arange(length)[None, :]
    return ((columns <= rows) | (rows >= clean))[None, None]


def time(clean: int, length: int, batch: int = 2, value: float = 0.5) -> Tensor:
    t = torch.full((batch, length), value, dtype=torch.float64)
    t[:, :clean] = 0.0
    return t


def tokens(batch: int, length: int, seed: int) -> Tensor:
    return torch.randint(
        0, V, (batch, length), generator=torch.Generator().manual_seed(seed)
    )


def state(
    tokens: Tensor, clean: int, self_condition: Tensor | None = None
) -> DiffusionState:
    batch, length = tokens.shape
    return DiffusionState(
        x=tokens,
        t=time(clean, length, batch, value=0.4),
        attention_structure=structure(clean, length),
        position_ids=torch.arange(length)[None],
        self_condition=self_condition,
    )


def upstream(
    dtype: torch.dtype = torch.float64, seed: int = 0, **text: Any
) -> DiffusionGemmaForBlockDiffusion:
    """transformers' model with the eager experts, which take float64; ``text``
    replaces fields of the text configuration."""
    config = DiffusionGemmaConfig(
        text_config={**TEXT, **text}, vision_config=dict(VISION), canvas_length=C
    )
    torch.manual_seed(seed)
    model = DiffusionGemmaForBlockDiffusion._from_config(
        config, attn_implementation="sdpa", experts_implementation="eager"
    )
    perturb(model, seed)
    return model.to(dtype).eval()


def bound(
    dtype: torch.dtype = torch.float64, seed: int = 0, **text: Any
) -> BoundMethod:
    model = DiffusionGemmaWrapper(upstream(dtype, seed, **text))
    return diffusion_gemma_method(vocab_size=V).bind(model).to(dtype).eval()
