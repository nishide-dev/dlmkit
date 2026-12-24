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
  compare the unshifted output. The padding the shift is meant for is
  contiguous: left padding (a prefix of invalid positions) or right padding
  (a suffix). After at least one valid position, if an invalid position
  is followed by a valid position, that valid position takes its output
  from the invalid position's hidden state. In small random models, this
  output changed when only the invalid token changed under both SDPA and
  eager attention; it is not a meaningful prediction and may differ between
  the two implementations. The first valid position after left padding
  instead keeps its own output;
- for a batch with padding, the attention mask is the ``[B, 1, L, L]``
  boolean mask of pairs of valid positions and the positions are counted
  from each row's first valid token (padded positions get position 1),
  which is what the publishers' generation routine passes to their network.
  Under eager attention, which adds a 4-dimensional mask to the scores, the
  same pairs are given as an additive bias, each padded query allowed its
  own key; at the valid positions of rows padded at either end the outputs
  then agree with SDPA's. Without padding, no mask and the default
  positions ``0 .. L - 1``.

Beyond the published network's call, the port takes a structured attention
mask and position ids (the capabilities ``"attention_structure"`` and
``"position_ids"``) when ``config.shift_logits`` is off, and declares them
only then. With the shift, the output at position ``i`` is the network's
output at the position before it in the sequence, which attends as row
``i - 1`` of a structure allows and encodes the position of ``i - 1``: a
structure or positions given for each position would not describe the
inputs the output at that position depends on (under the two-stream layout
of block diffusion, the first position of each block would be predicted by
the last query of the block before, without the clean tokens of that
block), so the shifting call refuses them. The published weights were not
trained with structured masks or explicit position ids. Their behaviour and
output quality under these inputs have not been validated; training may be
needed for a particular use (and these inputs need the shift off). Without the
shift:

- a structured mask ``[B, 1, L, L]`` (True where the query may attend to the
  key) is given to transformers' attention as an additive bias (0 where
  allowed, the most negative value of the parameters' dtype elsewhere), as by
  the Nemotron-Labs-Diffusion port, with the same two exceptions, unless
  sliding-window layers are configured or, for more than one query
  position, the configuration is causal by itself (``config.is_causal``
  true; the port defines it as False, and its configuration refuses True):
  no mask for a structure that allows
  every key in every row, and no mask with transformers' per-call
  ``is_causal=True`` for a causal one over more than one position with
  consecutive positions (``structured_backbone_arguments``); it needs the
  SDPA or eager attention. The positions are ``0 .. L - 1`` unless ``position_ids``
  are given;
- ``position_ids`` are used as given, also with a padding mask, where they
  replace the count from each row's first valid token;
- with a transformers ``DynamicCache`` holding the keys and values of ``p``
  earlier positions (``cache``), the call on the next ``q`` positions passes
  it to the backbone, whose attention appends theirs and attends to all
  ``p + q``: the mask is then ``[B, 1, q, p + q]`` (given as above) or
  ``[B, p + q]``, and the positions default to ``p .. p +
  q - 1``. Taken only under the rotary embeddings ``"default"`` (the
  published one) and ``"yarn"``, whose frequencies the call does not change.
  With the shift the cache is refused: the output at the first position
  after the cache would come from the cached position before it.

The published checkpoint has transformers' Qwen2 names (``model.layers.N...``,
``lm_head``), which are the port's: nothing is renamed. No code of the
publishers is copied (``docs/licensing.md``).
"""

from torch import nn
from transformers.models.qwen2.modeling_qwen2 import Qwen2Model, Qwen2PreTrainedModel

from dlmkit.models._network import DiffusionNetwork
from dlmkit.models.dream._network_call import DreamNetworkCall
from dlmkit.models.dream.configuration_dream import DreamConfig


class DreamModel(DreamNetworkCall, DiffusionNetwork, Qwen2PreTrainedModel):
    """DLMKit's port of the Dream network, a ``PreTrainedModel`` with the
    network call of :class:`~dlmkit.models.DiffusionNetwork`.

    It holds transformers' ``Qwen2Model`` (``model``) and an output layer
    (``lm_head``), the layout and names of the published checkpoint. The
    output layer is untied, as in the published checkpoints, unless
    ``config.tie_word_embeddings`` is set: it then shares its weight with
    the input embedding, as in transformers' ``Qwen2ForCausalLM`` (Qwen2.5
    models up to 3B tie them).
    The network is not conditioned on time: ``timestep`` is accepted, as by
    every network, and not read. Attention is computed by transformers'
    implementation chosen at loading (``attn_implementation``, SDPA by
    default); the exactness against the published network was established
    with SDPA. The module docstring lists the conventions of the published
    network that the port follows.

    A structure given as transformers' per-call ``is_causal`` sets the
    configuration's ``is_causal`` for the duration of the call: do not call
    the network again, from another thread or from inside the call (a hook,
    a callback), while it runs, and do not share its configuration object
    with another network that is called meanwhile.
    """

    config_class = DreamConfig
    # Tied when config.tie_word_embeddings is set (False by default and in
    # every published checkpoint), as in transformers' causal language models.
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}  # noqa: RUF012 - transformers reads and replaces it

    # The initialisation of the published network's family, not
    # DiffusionNetwork's rule of the layers' reset_parameters.
    _init_weights = Qwen2PreTrainedModel._init_weights

    reads_time = False

    def __init__(self, config: DreamConfig) -> None:
        super().__init__(config)
        self.vocab_size = config.vocab_size
        self.model = Qwen2Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    # The call is shared with the other Dream network classes; it is stated
    # on this class, which declares the capabilities for its own forward.
    capabilities = DreamNetworkCall.capabilities
    forward = DreamNetworkCall.forward
