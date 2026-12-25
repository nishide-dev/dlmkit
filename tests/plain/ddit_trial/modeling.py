"""TRIAL, not product code: one DDiT body under the publishers' parameter names.

This module exists to answer whether the published files of the DDiT family
(MDLM, BD3-LM, SEDD, UDLM, Duo) can be read and written without a renaming.
Nothing in ``src/`` uses it, nothing registers it on import, and its names
are not an interface: a class built for use may take another form.

The published names, after an optional leading ``backbone.``, are
``vocab_embed.embedding``, ``rotary_emb.inv_freq``, ``sigma_map.mlp.{0,2}``,
``blocks.N.*`` and ``output_layer.{norm_final, adaLN_modulation, linear}``.
Today's network has the same layers under other names at the two ends, so the
layers (the blocks, the time embedding, the norms, the final modulation) are
today's classes; only the arrangement and the two ends are written here.

- :class:`TrialDDiT` holds these modules directly: the layout without the
  prefix.
- :class:`TrialPrefixedDDiT` holds a :class:`TrialDDiT` as ``backbone``: the
  layout with the prefix, and, when the configuration says that the file
  stores them, the two scalars ``sampling_eps_min`` and ``sampling_eps_max``
  beside it.
- :class:`TrialMDLM` and :class:`TrialBD3LM` are the thin classes of the two
  published ``model_type`` values: a configuration class and nothing else.

The rotary frequencies are computed from the configuration's formula on
every call, as today. The stored buffer ``inv_freq`` is carried from the file
to the save and is not read by the computation.
"""

import math
from typing import Any, ClassVar

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import Cache, PreTrainedConfig
from transformers import initialization as init

from dlmkit.models._layers import (
    ZeroLinear,
    checked_position_ids,
    network_mask,
    rotary_angles,
)
from dlmkit.models._network import (
    DiffusionNetwork,
    NetworkOutput,
    SDPAAttention,
    check_inputs,
)
from dlmkit.models._prefix_cache import network_prefix_length
from dlmkit.models.ddit.modeling_ddit import (
    ROPE_BASE,
    DDiTBlock,
    _OutputLayer,
    _TimeEmbedding,
)

CLIPPING = ("sampling_eps_min", "sampling_eps_max")


class TrialDDiTConfig(PreTrainedConfig):
    """The publishers' field names, and two fields no published file has:
    ``rotary_frequencies`` (the float32 expression of the rotary
    frequencies) and ``stores_clipping`` (whether the file holds the two
    ``sampling_eps`` scalars), which the thin classes fix or derive."""

    model_type = "dlmkit_trial_ddit"
    attribute_map: ClassVar[dict[str, str]] = {
        "hidden_size": "hidden_dim",
        "num_hidden_layers": "n_blocks",
        "num_attention_heads": "n_heads",
        "max_position_embeddings": "model_length",
    }

    def __init__(
        self,
        vocab_size: int = 50258,
        hidden_dim: int = 768,
        n_blocks: int = 12,
        n_heads: int = 12,
        cond_dim: int = 128,
        dropout: float = 0.1,
        model_length: int = 1024,
        time_conditioning: bool = False,
        rotary_frequencies: str = "negative_power",
        stores_clipping: bool = False,
        sampling_eps_min: float = 1e-3,
        sampling_eps_max: float = 0.999,
        **kwargs: Any,
    ) -> None:
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.n_blocks = n_blocks
        self.n_heads = n_heads
        self.cond_dim = cond_dim
        self.dropout = dropout
        self.model_length = model_length
        self.time_conditioning = time_conditioning
        self.rotary_frequencies = rotary_frequencies
        self.stores_clipping = stores_clipping
        self.sampling_eps_min = sampling_eps_min
        self.sampling_eps_max = sampling_eps_max
        super().__init__(**kwargs)


class TrialPrefixedDDiTConfig(TrialDDiTConfig):
    """A file with the prefix and no thin class of its own here (UDLM, Duo,
    the SEDD file with the prefix)."""

    model_type = "dlmkit_trial_prefixed_ddit"

    # transformers gives a configuration class without an __init__ of its own
    # a generated one, which would not set the fields.
    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class TrialMDLMConfig(TrialDDiTConfig):
    """The published ``model_type`` of MDLM."""

    model_type = "mdlm"

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)


class TrialBD3LMConfig(TrialDDiTConfig):
    """The published ``model_type`` of BD3-LM: the reciprocal expression,
    and the clipping range when the file's ``var_min`` says it is stored."""

    model_type = "bd3lm"

    def __init__(
        self,
        block_size: int = 4,
        cross_attn: bool = True,
        var_min: bool = True,
        **kwargs: Any,
    ) -> None:
        self.block_size = block_size
        self.cross_attn = cross_attn
        self.var_min = var_min
        kwargs.setdefault("rotary_frequencies", "reciprocal")
        kwargs["stores_clipping"] = var_min
        super().__init__(**kwargs)


class VocabEmbedding(nn.Embedding):
    """A token embedding whose only parameter is named ``embedding``.

    It is an ``nn.Embedding`` (which PEFT and others recognise by its type),
    and ``weight`` reads the parameter. ``weight`` cannot be assigned: torch
    refuses to register a parameter over the property.
    """

    embedding: nn.Parameter

    def __init__(self, num_embeddings: int, embedding_dim: int) -> None:
        # Not nn.Embedding.__init__, which registers a parameter "weight".
        nn.Module.__init__(self)
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = None
        self.max_norm = None
        self.norm_type = 2.0
        self.scale_grad_by_freq = False
        self.sparse = False
        self.embedding = nn.Parameter(torch.empty(num_embeddings, embedding_dim))
        self.reset_parameters()

    @property
    # Read-only on purpose: torch would refuse the assignment anyway.
    def weight(self) -> nn.Parameter:  # ty: ignore[incompatible-property-override]
        return self.embedding

    def reset_parameters(self) -> None:
        bound = 1 / math.sqrt(self.embedding_dim)
        init.uniform_(self.embedding, -bound, bound)


class RotaryFrequencies(nn.Module):
    """The stored rotary frequencies (a persistent float32 buffer), and the
    float32 expression the network computes with."""

    inv_freq: Tensor

    def __init__(self, head_dim: int, expression: str) -> None:
        super().__init__()
        self.head_dim = head_dim
        self.expression = expression
        self.register_buffer("inv_freq", self.computed())

    def computed(self, device: torch.device | None = None) -> Tensor:
        half = self.head_dim // 2
        exponents = torch.arange(half, device=device, dtype=torch.float32) / half
        if self.expression == "reciprocal":
            return 1.0 / ROPE_BASE**exponents
        return ROPE_BASE ** (-exponents)

    def reset_parameters(self) -> None:
        init.copy_(self.inv_freq, self.computed(self.inv_freq.device))


class PublishedOutputLayer(_OutputLayer):
    """Today's final norm and modulation, and the projection to the
    vocabulary in the same module (``linear``)."""

    def __init__(self, hidden_size: int, cond_dim: int, vocab_size: int) -> None:
        super().__init__(hidden_size, cond_dim)
        self.linear = ZeroLinear(hidden_size, vocab_size)

    def forward(self, h: Tensor, cond: Tensor) -> Tensor:
        return self.linear(super().forward(h, cond))


class _TrialNetwork(SDPAAttention, DiffusionNetwork):
    """What the two arrangements share: the declarations."""

    config_class = TrialDDiTConfig
    config: TrialDDiTConfig
    base_model_prefix = "backbone"
    _no_split_modules = ["DDiTBlock"]  # noqa: RUF012 - transformers reads and replaces it
    # The stored values stay float32 whatever dtype the weights are read in.
    _keep_in_fp32_modules_strict = ["inv_freq", *CLIPPING]  # noqa: RUF012 - transformers reads and replaces it


class TrialDDiT(_TrialNetwork):
    """The body, and the published layout without the prefix."""

    def __init__(self, config: TrialDDiTConfig) -> None:
        super().__init__(config)
        self.vocab_size = config.vocab_size
        self.reads_time = config.time_conditioning
        width, cond = config.hidden_dim, config.cond_dim
        self.vocab_embed = VocabEmbedding(config.vocab_size, width)
        self.rotary_emb = RotaryFrequencies(
            width // config.n_heads, config.rotary_frequencies
        )
        self.sigma_map = _TimeEmbedding(cond)
        self.blocks = nn.ModuleList(
            DDiTBlock(width, config.n_heads, cond, config.dropout)
            for _ in range(config.n_blocks)
        )
        self.output_layer = PublishedOutputLayer(width, cond, config.vocab_size)
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.vocab_embed

    def get_output_embeddings(self) -> nn.Module:
        return self.output_layer.linear

    def forward(
        self,
        input_ids: Tensor | None = None,
        timestep: Tensor | None = None,
        attention_mask: Tensor | None = None,
        *,
        position_ids: Tensor | None = None,
        cache: Cache | None = None,
    ) -> NetworkOutput:
        tokens = check_inputs(self, input_ids, None)
        batch, length = tokens.shape
        if self.config.time_conditioning:
            if timestep is None or cache is not None:
                raise ValueError("time conditioning needs timestep and takes no cache")
        else:
            timestep = torch.zeros(batch, device=tokens.device)
        past = 0
        if cache is not None:
            past = network_prefix_length(cache, self.config.n_blocks, "TrialDDiT")
        mask = network_mask(attention_mask, tokens.shape, past)
        if mask is not None and mask.dim() == 2:
            mask = mask[:, None, None, :]
        positions = checked_position_ids(position_ids, tokens.shape)
        if positions is None:
            positions = torch.arange(past, past + length, device=tokens.device)
            positions = positions[None].expand(batch, length)
        frequencies = self.rotary_emb.computed(tokens.device)
        angles = rotary_angles(positions, frequencies)
        rotary = (torch.cos(angles), torch.sin(angles))
        h = self.vocab_embed(tokens)
        cond = F.silu(self.sigma_map(timestep))
        for index, block in enumerate(self.blocks):
            h = block(h, cond, rotary, mask, cache=cache, layer_index=index)
        return NetworkOutput(logits=self.output_layer(h, cond))


class TrialPrefixedDDiT(_TrialNetwork):
    """The body under ``backbone.``, and the published layout with it."""

    config_class = TrialPrefixedDDiTConfig
    sampling_eps_min: Tensor
    sampling_eps_max: Tensor

    def __init__(self, config: TrialDDiTConfig) -> None:
        super().__init__(config)
        self.vocab_size = config.vocab_size
        self.reads_time = config.time_conditioning
        self.backbone = TrialDDiT(config)
        if config.stores_clipping:
            for name in CLIPPING:
                value = torch.tensor(getattr(config, name), dtype=torch.float32)
                self.register_buffer(name, value)
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        super()._init_weights(module)
        # The scalars are registered on the network itself.
        if isinstance(module, TrialPrefixedDDiT) and module.config.stores_clipping:
            for name in CLIPPING:
                init.constant_(getattr(module, name), getattr(module.config, name))

    def get_input_embeddings(self) -> nn.Module:
        return self.backbone.get_input_embeddings()

    def get_output_embeddings(self) -> nn.Module:
        return self.backbone.get_output_embeddings()

    def forward(
        self,
        input_ids: Tensor | None = None,
        timestep: Tensor | None = None,
        attention_mask: Tensor | None = None,
        *,
        position_ids: Tensor | None = None,
        cache: Cache | None = None,
    ) -> NetworkOutput:
        return self.backbone(
            input_ids,
            timestep,
            attention_mask,
            position_ids=position_ids,
            cache=cache,
        )


class TrialMDLM(TrialPrefixedDDiT):
    config_class = TrialMDLMConfig


class TrialBD3LM(TrialPrefixedDDiT):
    config_class = TrialBD3LMConfig
