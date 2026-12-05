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
    The network is not conditioned on time: ``timestep`` is accepted, as by
    every network, and not read. Attention is computed by transformers'
    implementation chosen at loading (``attn_implementation``, SDPA by
    default); the exactness against the published network was established
    with SDPA. The module docstring lists the conventions of the published
    network that the port follows.
    """

    config_class = DreamConfig
    main_input_name = "input_ids"

    reads_tokens = True
    reads_time = False
    state_type: ClassVar[type[DiffusionState]] = DiffusionState
    state_inputs: ClassVar[dict[str, str]] = {}
    # The time is not read, so a time per position is accepted (and ignored).
    # No structured mask or external position ids: Dream was not trained with
    # them, and objectives or samplers that need them are refused when the
    # model is assembled.
    capabilities: tuple[str, ...] = ("positionwise_time",)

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
        timestep: Tensor | None = None,
        attention_mask: Tensor | None = None,
        *,
        latents: Tensor | None = None,
    ) -> NetworkOutput:
        """Logits ``[B, L, V]`` for the tokens ``input_ids`` ``[B, L]``,
        shifted to their positions when ``config.shift_logits``.

        Args:
            input_ids: The tokens.
            timestep: Not read (the network has no time input).
            attention_mask: ``[B, L]``, true (or 1) at valid positions.
            latents: Not accepted (the network reads tokens).

        Raises:
            ValueError: If ``latents`` is given or ``input_ids`` is missing.
        """
        del timestep
        tokens = check_inputs(self, input_ids, latents)
        valid = bool_mask(attention_mask)
        mask = positions = None
        # The positions that keep their own output when shifting: each row's
        # first valid position and the padding before it.
        own = torch.zeros_like(tokens, dtype=torch.bool)
        own[:, 0] = True
        if valid is not None and not bool(valid.all()):
            own = valid.long().cumsum(-1) <= 1
            # Valid tokens count 0, 1, ... from the row's first valid token;
            # padding gets position 1 (values fixed by agreement with the
            # published routine, whose padded rows the references cover).
            positions = torch.where(valid, valid.long().cumsum(-1) - 1, 1)
            # A query attends to a key when both are valid.
            mask = (valid.unsqueeze(-1) & valid.unsqueeze(-2)).unsqueeze(1)
        hidden = self.model(
            input_ids=tokens, attention_mask=mask, position_ids=positions
        ).last_hidden_state
        logits = self.lm_head(hidden)
        if cast(DreamConfig, self.config).shift_logits:
            # Position i takes the output at i - 1, but for ``own``.
            logits = torch.where(own.unsqueeze(-1), logits, logits.roll(1, dims=1))
        return NetworkOutput(logits=logits)
