"""The Nemotron-Labs-Sigma network under the publisher's parameter names
(private).

The computation is that of :class:`~dlmkit.models.NemotronSigmaModel` (one
copy, ``dlmkit.models.nemotron_sigma._network_call``; the module docstring of
``dlmkit.models.nemotron_sigma.modeling_nemotron_sigma`` describes it), with
the modules named as in the published checkpoints, so that a checkpoint is
read and written without a renaming: the backbone ``encoder`` (transformers'
``Ministral3Model``, whose inner names are the publisher's already), the
output layer ``diffusion_head``, ``replaid_{input, selfcond, gamma}_linear``,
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
from dlmkit.models.nemotron_sigma._plain_configuration import NemotronLabsSigmaConfig
from dlmkit.models.nemotron_sigma.published import NEMOTRON_SIGMA_IGNORED_KEYS


class NemotronLabsSigmaModel(
    NemotronSigmaNetworkCall, DiffusionNetwork, Ministral3PreTrainedModel
):
    """The Nemotron-Labs-Sigma network with the publisher's parameter names
    and configuration (:class:`NemotronLabsSigmaConfig`, ``model_type``
    ``"nemotron_labs_sigma"``).

    A published checkpoint is read with ``from_pretrained`` as it is, and
    ``save_pretrained`` writes the same names. The call, its options and its
    refusals are those of :class:`~dlmkit.models.NemotronSigmaModel`, and so
    are ``normalized_embedding_matrix`` and ``gamma_endpoints``.

    Precision. The published files are bf16 but for three float32 tensors, of
    which the model holds the embedding table
    (``replaid_embedding_matrix.matrix``) and the ends of the noise level
    (``gamma_bounds.endpoint_values``). ``from_pretrained`` in bf16 or float16
    (bf16 is the published files' own, taken when no dtype is given) keeps
    these two in float32, so the model has the file's values and a save writes
    them back.

    This changes predictions. :class:`~dlmkit.models.NemotronSigmaModel` read
    from the same file rounds the two to bf16, and the publisher's model
    card converts the whole network with ``.to(torch.bfloat16)``, which rounds
    them too. The exact values give another output prior and other ends of the
    noise level, so without a conversion the logits at the noisy positions
    differ from both. After ``.to(torch.bfloat16)`` they are those of the
    other class converted in the same way; the file's float32 values are then
    gone from the model, and a save writes the rounded ones.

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
    _keep_in_fp32_modules_strict = [  # noqa: RUF012 - transformers reads and replaces it
        "replaid_embedding_matrix",
        "gamma_bounds",
    ]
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

    # The call is shared with the other Nemotron-Labs-Sigma network class; it
    # is stated on this class, which declares the capabilities for its own
    # forward.
    capabilities = NemotronSigmaNetworkCall.capabilities
    forward = NemotronSigmaNetworkCall.forward
