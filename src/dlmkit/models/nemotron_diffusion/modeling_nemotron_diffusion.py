"""DLMKit's port of the Nemotron-Labs-Diffusion network.

The published models are Ministral 3 networks whose diffusion mode attends
bidirectionally, so the port runs transformers' own ``Ministral3Model`` with
``config.is_causal = False`` and adds the untied output layer:

- the output at position ``i`` is the prediction for position ``i`` (no
  shift), as in the publishers' diffusion mode;
- without a mask, attention is bidirectional over the whole sequence: the
  publishers' diffusion-mode call on a sequence without a cache;
- a structured mask ``[B, 1, L, L]`` (True where the query may attend to the
  key) is given to the attention as an additive bias, with the positions
  ``0 .. L - 1`` unless ``position_ids`` are given; it needs the SDPA or
  eager attention. A causal prefix
  followed by a block that attends to every position is what the
  publishers' block decoding computes with a cache of the prefix;
- ``position_ids`` from the caller are used as given;
- a padding mask ``[B, L]`` hides the padded keys, and the positions are
  counted from each row's first valid token, so that a left-padded row gives
  the outputs of the sequence alone. The publishers' diffusion mode ignores
  padding masks, so there is no reference for padded inputs.

The autoregressive mode of the same weights is transformers'
``Ministral3ForCausalLM`` (:func:`dlmkit.models.load_published_causal_lm`).
The published checkpoint names the backbone ``encoder`` and the output layer
``diffusion_head``; they are renamed on loading (``NEMOTRON_DIFFUSION_KEY_MAPPING``
of the published format, ``dlmkit.models.nemotron_diffusion.published``). No
code of the publishers is copied (``docs/licensing.md``).
"""

from typing import ClassVar

import torch
from torch import Tensor, nn
from transformers.models.ministral3.modeling_ministral3 import (
    Ministral3Model,
    Ministral3PreTrainedModel,
)

from dlmkit.models._layers import checked_attention_mask, checked_position_ids
from dlmkit.models._network import NetworkOutput, check_inputs
from dlmkit.models._saving import OwnNamesOnSave
from dlmkit.models.nemotron_diffusion.configuration_nemotron_diffusion import (
    NemotronDiffusionConfig,
)
from dlmkit.types import DiffusionState


class NemotronDiffusionModel(OwnNamesOnSave, Ministral3PreTrainedModel):
    """DLMKit's port of the Nemotron-Labs-Diffusion network, a
    ``PreTrainedModel`` with the network call of
    :class:`~dlmkit.models.DiffusionNetwork`.

    It holds transformers' ``Ministral3Model`` (``model``) and an untied
    output layer (``lm_head``): the names of transformers'
    ``Ministral3ForCausalLM``, which reads the same weights as the
    autoregressive mode. The network is not conditioned on time:
    ``timestep`` is accepted, as by every network, and not read. Attention is
    computed by transformers' implementation chosen at loading
    (``attn_implementation``, SDPA by default); the agreement with the
    published network was established with SDPA. The module docstring lists
    the masks the network takes.
    """

    config_class = NemotronDiffusionConfig
    main_input_name = "input_ids"

    reads_tokens = True
    reads_time = False
    state_type: ClassVar[type[DiffusionState]] = DiffusionState
    state_inputs: ClassVar[dict[str, str]] = {}
    # The time is not read, so a time per position is accepted (and ignored).
    capabilities: tuple[str, ...] = (
        "attention_structure",
        "position_ids",
        "positionwise_time",
    )

    def __init__(self, config: NemotronDiffusionConfig) -> None:
        super().__init__(config)
        self.vocab_size = config.vocab_size
        self.model = Ministral3Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def _structured_bias(self, allowed: Tensor) -> Tensor:
        """The structured mask as the additive bias that transformers' SDPA
        and eager attention both apply as given: 0 where the query may
        attend, the most negative value of the activations' dtype elsewhere
        (eager attention adds a boolean mask to the scores rather than
        excluding its false entries). The dtype is the parameters' (the
        input embeddings'), as for transformers' own masks, also under
        autocast."""
        implementation = self.config._attn_implementation
        if implementation not in ("sdpa", "eager"):
            raise ValueError(
                f"a structured attention_mask needs the sdpa or eager attention; "
                f"the network uses {implementation!r}"
            )
        dtype = self.model.embed_tokens.weight.dtype
        bias = torch.zeros(allowed.shape, dtype=dtype, device=allowed.device)
        return bias.masked_fill(~allowed, torch.finfo(dtype).min)

    def forward(
        self,
        input_ids: Tensor | None = None,
        timestep: Tensor | None = None,
        attention_mask: Tensor | None = None,
        *,
        latents: Tensor | None = None,
        position_ids: Tensor | None = None,
    ) -> NetworkOutput:
        """Logits ``[B, L, V]`` for the tokens ``input_ids`` ``[B, L]``; the
        output at position ``i`` is the prediction for position ``i``.

        Args:
            input_ids: The tokens.
            timestep: Not read (the network has no time input).
            attention_mask: Either a padding mask ``[B, L]``, true at valid
                positions, or a structured mask ``[B, 1, L, L]``, true where
                the query may attend to the key; boolean, or integer or
                floating point with the values 0 and 1 only (a boolean mask
                skips the scan of its values, the form to prefer for a
                structured mask reused across many calls). A structured mask
                needs the SDPA or eager attention, and every query row must
                allow at least one key (itself, for instance): the output of
                a row that allows none is undefined, as with transformers'
                own additive masks.
            latents: Not accepted (the network reads tokens).
            position_ids: The positions to encode, ``[B, L]`` or ``[1, L]``
                integers of at least 0 (the query scaling of Ministral 3 takes
                their log), used as given (also with padding, where they replace
                the count from each row's first valid token). ``None`` keeps
                the network's own positions.

        Raises:
            ValueError: If ``latents`` is given, ``input_ids`` is missing, the
                mask has another shape or other values, a structured mask
                is given to another attention implementation, or the position
                ids have another shape or dtype.
        """
        del timestep
        tokens = check_inputs(self, input_ids, latents)
        mask = checked_attention_mask(attention_mask, tokens.shape)
        positions = checked_position_ids(position_ids, tokens.shape)
        if positions is not None and bool((positions < 0).any()):
            # Ministral 3's query scaling takes the log of the position, which
            # is not defined below 0.
            raise ValueError("position_ids must be at least 0 for this network")
        if mask is not None and mask.dim() == 4:
            mask = self._structured_bias(mask)
        elif mask is not None and bool(mask.all()):
            mask = None
        elif mask is not None and positions is None:
            # Valid tokens count 0, 1, ... from the row's first valid token,
            # as if the padding were absent; padding counts 0.
            positions = (mask.long().cumsum(-1) - 1).clamp(min=0)
        hidden = self.model(
            input_ids=tokens, attention_mask=mask, position_ids=positions
        ).last_hidden_state
        return NetworkOutput(logits=self.lm_head(hidden))
