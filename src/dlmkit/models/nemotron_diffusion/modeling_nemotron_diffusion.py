"""DLMKit's port of the Nemotron-Labs-Diffusion network.

The published models are Ministral 3 networks whose diffusion mode attends
bidirectionally, so the port runs transformers' own ``Ministral3Model`` with
``config.is_causal = False`` and adds the output layer (untied, as published;
tied to the input embedding when ``config.tie_word_embeddings`` is set, as in
transformers' ``Ministral3ForCausalLM``):

- the output at position ``i`` is the prediction for position ``i`` (no
  shift), as in the publishers' diffusion mode;
- without a mask, attention is bidirectional over the whole sequence: the
  publishers' diffusion-mode call on a sequence without a cache;
- a structured mask ``[B, 1, L, L]`` (True where the query may attend to the
  key) is given to the attention as an additive bias, with the positions
  ``0 .. L - 1`` unless ``position_ids`` are given; it needs the SDPA or
  eager attention. Two structures are given with transformers' own
  mechanisms instead, unless a sliding window or chunked attention is
  configured, under which no mask would let the backbone restrict attention
  by itself, or, for more than one query position, the configuration is
  causal by itself (``config.is_causal`` true; the port defines it as False,
  and its configuration refuses True), under which no mask would attend
  causally (``structured_backbone_arguments``): a structure that allows
  every key in every row is given as no mask (the bidirectional call), and
  a causal one, over more than one position with consecutive positions, as
  no mask with transformers' per-call ``is_causal=True``. A causal prefix
  followed by a block that attends to every position is what the
  publishers' block decoding computes with a cache of the prefix;
- ``position_ids`` from the caller are used as given;
- a padding mask ``[B, L]`` hides the padded keys, and the positions are
  counted from each row's first valid token, so that a left-padded row gives
  the outputs of the sequence alone. The publishers' diffusion mode ignores
  padding masks, so there is no reference for padded inputs;
- with a transformers ``DynamicCache`` holding the keys and values of ``p``
  earlier positions (``cache``), the call on the next ``q`` positions passes
  it to the backbone, whose attention appends theirs and attends to all
  ``p + q``: the mask is then ``[B, 1, q, p + q]`` (given as above: no mask
  when it allows every key, ``is_causal=True`` when its rows are causal,
  otherwise the additive bias) or ``[B, p + q]``, and the positions default
  to ``p .. p + q - 1``. Taken only under the rotary embeddings ``"default"`` and
  ``"yarn"`` (the published models use ``"yarn"``), whose frequencies the
  call does not change; the query scaling of Ministral 3 depends on the
  query's own position only, so it leaves the cached keys alone.

The autoregressive mode of the same weights is this network under a causal
attention structure (a causal ``attention_mask``), as the publishers switch the
attention of their one model.
The published checkpoint names the backbone ``encoder`` and the output layer
``diffusion_head``; they are renamed on loading (``NEMOTRON_DIFFUSION_KEY_MAPPING``
of the published format, ``dlmkit.models.nemotron_diffusion.published``). No
code of the publishers is copied (``docs/licensing.md``).
"""

from torch import nn
from transformers.models.ministral3.modeling_ministral3 import (
    Ministral3Model,
    Ministral3PreTrainedModel,
)

from dlmkit.models._network import DiffusionNetwork
from dlmkit.models.nemotron_diffusion._network_call import (
    NemotronDiffusionNetworkCall,
)
from dlmkit.models.nemotron_diffusion.configuration_nemotron_diffusion import (
    NemotronDiffusionConfig,
)


class NemotronDiffusionModel(
    NemotronDiffusionNetworkCall, DiffusionNetwork, Ministral3PreTrainedModel
):
    """DLMKit's port of the Nemotron-Labs-Diffusion network, a
    ``PreTrainedModel`` with the network call of
    :class:`~dlmkit.models.DiffusionNetwork`.

    It holds transformers' ``Ministral3Model`` (``model``) and an output
    layer (``lm_head``, untied unless ``config.tie_word_embeddings``): the
    names of transformers'
    ``Ministral3ForCausalLM``, which reads the same weights as the
    autoregressive mode. The network is not conditioned on time:
    ``timestep`` is accepted, as by every network, and not read. Attention is
    computed by transformers' implementation chosen at loading
    (``attn_implementation``, SDPA by default); the agreement with the
    published network was established with SDPA. The module docstring lists
    the masks the network takes.

    A structure given as transformers' per-call ``is_causal`` sets the
    configuration's ``is_causal`` for the duration of the call: do not call
    the network again, from another thread or from inside the call (a hook,
    a callback), while it runs, and do not share its configuration object
    with another network that is called meanwhile.
    """

    config_class = NemotronDiffusionConfig
    # Tied when config.tie_word_embeddings is set (False by default and in
    # every published checkpoint), as in transformers' causal language models.
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}  # noqa: RUF012 - transformers reads and replaces it

    # The initialisation of the published network's family, not
    # DiffusionNetwork's rule of the layers' reset_parameters.
    _init_weights = Ministral3PreTrainedModel._init_weights

    reads_time = False

    def __init__(self, config: NemotronDiffusionConfig) -> None:
        super().__init__(config)
        self.vocab_size = config.vocab_size
        self.model = Ministral3Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def _backbone_module(self) -> Ministral3Model:
        return self.model

    def _output_layer(self) -> nn.Linear:
        return self.lm_head

    # The call is shared with the other Nemotron-Labs-Diffusion network
    # classes; it is stated on this class, which declares the capabilities
    # for its own forward.
    capabilities = NemotronDiffusionNetworkCall.capabilities
    forward = NemotronDiffusionNetworkCall.forward
