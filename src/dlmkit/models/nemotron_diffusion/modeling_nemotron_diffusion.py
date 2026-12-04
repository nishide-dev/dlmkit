"""DLMKit's port of the Nemotron-Labs-Diffusion network.

The published models are Ministral 3 networks whose diffusion mode attends
bidirectionally, so the port runs transformers' own ``Ministral3Model`` with
``config.is_causal = False`` and adds the untied output layer:

- the output at position ``i`` is the prediction for position ``i`` (no
  shift), as in the publishers' diffusion mode;
- without a mask, attention is bidirectional over the whole sequence: the
  publishers' diffusion-mode call on a sequence without a cache;
- a structured mask ``[B, 1, L, L]`` (or ``[B, L, L]``, True where the query
  may attend to the key) is passed to the attention as given, with the
  positions ``0 .. L - 1``. A causal prefix followed by a block that attends
  to every position is what the publishers' block decoding computes with a
  cache of the prefix;
- a padding mask ``[B, L]`` hides the padded keys, and the positions are
  counted from each row's first valid token, so that a left-padded row gives
  the outputs of the sequence alone. The publishers' diffusion mode ignores
  padding masks, so there is no reference for padded inputs.

The autoregressive mode of the same weights is transformers'
``Ministral3ForCausalLM`` (:func:`dlmkit.models.conversion.load_published_causal_lm`).
The published checkpoint names the backbone ``encoder`` and the output layer
``diffusion_head``; they are renamed on loading
(``dlmkit.models.conversion.NEMOTRON_DIFFUSION_KEY_MAPPING``). No code of the
publishers is copied (``docs/licensing.md``).
"""

from typing import ClassVar

from torch import Tensor, nn
from transformers.models.ministral3.modeling_ministral3 import (
    Ministral3Model,
    Ministral3PreTrainedModel,
)

from dlmkit.models._layers import bool_mask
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
    ``timesteps`` is accepted, as by every network, and not read. Attention is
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

    def forward(
        self,
        input_ids: Tensor | None = None,
        timesteps: Tensor | None = None,
        attention_mask: Tensor | None = None,
        *,
        latents: Tensor | None = None,
    ) -> NetworkOutput:
        """Logits ``[B, L, V]`` for the tokens ``input_ids`` ``[B, L]``; the
        output at position ``i`` is the prediction for position ``i``.

        Args:
            input_ids: The tokens.
            timesteps: Not read (the network has no time input).
            attention_mask: Either ``[B, L]``, true (or 1) at valid positions,
                or a structured mask ``[B, 1, L, L]`` or ``[B, L, L]``, true
                (or 1) where the query may attend to the key.
            latents: Not accepted (the network reads tokens).

        Raises:
            ValueError: If ``latents`` is given, ``input_ids`` is missing, or
                the mask has another shape.
        """
        del timesteps
        tokens = check_inputs(self, input_ids, latents)
        mask = bool_mask(attention_mask)
        positions = None
        if mask is not None and mask.dim() == 3:
            mask = mask.unsqueeze(1)
        if mask is not None and mask.dim() == 4:
            batch, length = tokens.shape
            if mask.shape[1] != 1 or mask.shape[2:] != (length, length):
                raise ValueError(
                    f"a structured attention_mask has the shape [B, 1, L, L] with "
                    f"L = {length}; got {tuple(mask.shape)}"
                )
            if mask.shape[0] not in (1, batch):
                raise ValueError(
                    f"a structured attention_mask has 1 or {batch} rows; got "
                    f"{mask.shape[0]}"
                )
        elif mask is not None and bool(mask.all()):
            mask = None
        elif mask is not None:
            # Valid tokens count 0, 1, ... from the row's first valid token,
            # as if the padding were absent; padding counts 0.
            positions = (mask.long().cumsum(-1) - 1).clamp(min=0)
        hidden = self.model(
            input_ids=tokens, attention_mask=mask, position_ids=positions
        ).last_hidden_state
        return NetworkOutput(logits=self.lm_head(hidden))
