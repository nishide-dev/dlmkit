"""DLMKit's port of the Dream network.

Dream keeps the architecture of Qwen2.5 and attends bidirectionally, so the
port runs transformers' own ``Qwen2Model`` with ``config.is_causal = False``
and adds the output layer and the conventions of the published network:

- the published network's output at position ``i`` is its prediction for
  position ``i + 1``; with ``config.shift_logits`` the port shifts it so that
  position ``i`` holds the prediction for ``i``. Each row's first valid
  position keeps the network's own output there: position 0 without
  padding, as in the publishers' generation routine, and the first token
  after left padding, whose shifted output would otherwise come from a
  padded query that attends to nothing. The publishers' routine shifts
  every row by one physical position; the two agree wherever their routine
  reads the output (positions after the prompt), and the exactness tests
  compare the unshifted output;
- for a batch with padding, the attention mask is the ``[B, 1, L, L]``
  boolean mask of pairs of valid positions and the positions are counted
  from each row's first valid token (padded positions get position 1),
  which is what the publishers' generation routine passes to their network.
  Without padding, no mask and the default positions ``0 .. L - 1``.

The published checkpoint has transformers' Qwen2 names (``model.layers.N...``,
``lm_head``), which are the port's: nothing is renamed. No code of the
publishers is copied (``docs/licensing.md``).
"""

from typing import ClassVar, cast

import torch
from torch import Tensor, nn
from transformers.models.qwen2.modeling_qwen2 import Qwen2Model, Qwen2PreTrainedModel

from dlmkit.models._layers import bool_mask
from dlmkit.models._network import NetworkOutput, check_inputs
from dlmkit.models._saving import OwnNamesOnSave
from dlmkit.models.dream.configuration_dream import DreamConfig
from dlmkit.types import DiffusionState


class DreamModel(OwnNamesOnSave, Qwen2PreTrainedModel):
    """DLMKit's port of the Dream network, a ``PreTrainedModel`` with the
    network call of :class:`~dlmkit.models.DiffusionNetwork`.

    It holds transformers' ``Qwen2Model`` (``model``) and an untied output
    layer (``lm_head``), the layout and names of the published checkpoint.
    The network is not conditioned on time: ``timesteps`` is accepted, as by
    every network, and not read. Attention is computed by transformers'
    implementation chosen at loading (``attn_implementation``, SDPA by
    default); the exactness against the published network was established
    with SDPA. The module docstring lists the conventions of the published
    network that the port follows.
    """

    config_class = DreamConfig
    main_input_name = "input_ids"

    reads_tokens = True
    state_type: ClassVar[type[DiffusionState]] = DiffusionState
    state_inputs: ClassVar[dict[str, str]] = {}

    def __init__(self, config: DreamConfig) -> None:
        super().__init__(config)
        self.vocab_size = config.vocab_size
        self.model = Qwen2Model(config)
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
        """Logits ``[B, L, V]`` for the tokens ``input_ids`` ``[B, L]``,
        shifted to their positions when ``config.shift_logits``.

        Args:
            input_ids: The tokens.
            timesteps: Not read (the network has no time input).
            attention_mask: ``[B, L]``, true (or 1) at valid positions.
            latents: Not accepted (the network reads tokens).

        Raises:
            ValueError: If ``latents`` is given or ``input_ids`` is missing.
        """
        del timesteps
        tokens = check_inputs(self, input_ids, latents)
        valid = bool_mask(attention_mask)
        mask = positions = None
        padded = valid is not None and not bool(valid.all())
        if padded:
            assert valid is not None
            positions = (valid.long().cumsum(-1) - 1).masked_fill(~valid, 1)
            mask = valid[:, None, None, :] & valid[:, None, :, None]
        hidden = self.model(
            input_ids=tokens, attention_mask=mask, position_ids=positions
        ).last_hidden_state
        logits = self.lm_head(hidden)
        if cast(DreamConfig, self.config).shift_logits:
            shifted = torch.cat([logits[:, :1], logits[:, :-1]], dim=1)
            if padded:
                assert positions is not None
                # Each row's first valid position (position 0 there) keeps
                # its own output.
                first = (positions == 0) & valid
                shifted = torch.where(first[..., None], logits, shifted)
            logits = shifted
        return NetworkOutput(logits=logits)
