"""The Nemotron-Labs-Sigma network under the publisher's parameter names
(private).

The computation is in ``dlmkit.models.nemotron_sigma._network_call``, whose
module docstring describes it. The modules are named as in the published
checkpoints, so that a checkpoint is read and written without a renaming: the
backbone ``encoder`` (transformers' ``Ministral3Model``, whose inner names are
the publisher's already), the output layer ``diffusion_head``,
``replaid_{input, selfcond, gamma}_linear``,
``replaid_embedding_matrix.matrix`` and ``gamma_bounds.endpoint_values``. Only
the names are the publisher's; the code is DLMKit's own.
"""

import re

from torch import nn
from transformers.models.ministral3.modeling_ministral3 import (
    Ministral3Model,
    Ministral3PreTrainedModel,
)

from dlmkit.models._network import DiffusionNetwork
from dlmkit.models.nemotron_sigma._network_call import (
    ATTENTION_IMPLEMENTATION,
    NemotronSigmaNetworkCall,
)
from dlmkit.models.nemotron_sigma.configuration_nemotron_sigma import (
    NemotronLabsSigmaConfig,
)

NEMOTRON_SIGMA_IGNORED_KEYS = ("noise_schedule.increment_values", "ar_head.weight")
"""The publisher's tensors that are not part of the network: the increments
of the learned noise schedule (the schedule of training; the publisher's
generation reads only the ends of the noise level), and the autoregressive
output layer of the distilled checkpoints, which the publisher's generation
does not evaluate. The network does not hold them, so a model saved with
``save_pretrained`` has neither."""


class NemotronLabsSigmaModel(
    NemotronSigmaNetworkCall, DiffusionNetwork, Ministral3PreTrainedModel
):
    """The Nemotron-Labs-Sigma network with the publisher's parameter names
    and configuration (:class:`NemotronLabsSigmaConfig`, ``model_type``
    ``"nemotron_labs_sigma"``).

    A published checkpoint is read with ``from_pretrained`` as it is, and
    ``save_pretrained`` writes the same names. The network reads a
    continuous state ``[B, L, E]`` (``latents``) with a time per position, the
    clean tokens at the positions of time 0 (``clean_tokens``), the log
    signal-to-noise ratio at the positions of positive time (``log_snr``) and
    a self-conditioning input, and returns logits over the vocabulary. The
    embedding table and the ends of the noise level are read through
    :meth:`normalized_embedding_matrix` and :meth:`gamma_endpoints`.

    ``clean_tokens`` has a meaning only at the positions of time 0 and
    ``log_snr`` only at those of positive time; nothing the network computes
    depends on either elsewhere. A call with a position of time 0 and no
    ``clean_tokens``, or a positive time and no ``log_snr``, is refused, as
    are, at the positions where they have a meaning, an id outside ``0 .. V -
    1`` and a log-SNR that is not finite.

    The attention is the network's own function, and no other implementation
    is taken (``ValueError`` when one is asked for at construction, at loading
    or with ``set_attn_implementation``). New weights are drawn by
    transformers' Ministral 3 rule for the backbone and by the layers' own
    rules for the rest.

    Precision. The published files are bf16 but for three float32 tensors, of
    which the model holds the embedding table
    (``replaid_embedding_matrix.matrix``) and the ends of the noise level
    (``gamma_bounds.endpoint_values``). ``from_pretrained`` without a dtype
    reads every tensor in bf16, which rounds these two. The default follows
    the publisher's model card,
    whose ``.to(torch.bfloat16)`` rounds them too. The cost is that loading a
    published file and saving it writes the two rounded, not with the file's
    values. Loaded with ``dtype=torch.float32``, the model has the file's values,
    and a save keeps them.

    The model does not hold two of the checkpoints' tensors, which the
    publisher's generation does not use: the increments of the noise schedule
    (``noise_schedule.increment_values``) and the autoregressive head of the
    distilled checkpoints (``ar_head.weight``). Loading ignores them without
    looking at their values, and a saved model has neither.

    ``config`` is the publisher's configuration. The backbone runs with
    ``encoder.config``, the computation's own
    (:meth:`NemotronLabsSigmaConfig.network_config`), made when the network is
    built; that is also when a configuration changed into a refused state is
    refused. The model does not generate (it has no ``generate``): sampling is
    a sampler's.
    """

    config_class = NemotronLabsSigmaConfig
    base_model_prefix = "encoder"
    _no_split_modules = ["Ministral3DecoderLayer"]  # noqa: RUF012 - transformers reads and replaces it
    _keys_to_ignore_on_load_unexpected = [  # noqa: RUF012 - transformers reads and replaces it
        # \Z, not $, which also matches before a final newline.
        rf"^{re.escape(key)}\Z"
        for key in NEMOTRON_SIGMA_IGNORED_KEYS
    ]

    def __init__(self, config: NemotronLabsSigmaConfig) -> None:
        # The configuration may have been changed since it was built (by
        # from_pretrained's keyword arguments, among others): this refuses a
        # state its arguments would be refused in.
        network = config.network_config()
        super().__init__(config)
        network._attn_implementation = ATTENTION_IMPLEMENTATION
        self.encoder = Ministral3Model(network)
        self.diffusion_head = nn.Linear(
            network.hidden_size, network.vocab_size, bias=False
        )
        self._add_state_layers(network)
        self.post_init()

    def _backbone_module(self) -> Ministral3Model:
        return self.encoder

    def _output_layer(self) -> nn.Linear:
        return self.diffusion_head

    # Stated on this class, which declares the capabilities for its own
    # forward.
    capabilities = NemotronSigmaNetworkCall.capabilities
    forward = NemotronSigmaNetworkCall.forward
