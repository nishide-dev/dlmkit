"""The Nemotron-Labs-Diffusion network under the publishers' parameter names
(private).

The same computation as :class:`~dlmkit.models.NemotronDiffusionModel` (the
module docstring of
``dlmkit.models.nemotron_diffusion.modeling_nemotron_diffusion`` lists what it
reproduces of the published network and the masks it takes), with the modules
named as in the published checkpoint, so that the checkpoint is read and
written without a renaming: the backbone ``encoder`` (transformers'
``Ministral3Model``, whose inner names are the publishers' already) and the
output layer ``diffusion_head``. Only the names are the publishers'; the code
is DLMKit's own.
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
from dlmkit.models.nemotron_diffusion._plain_configuration import (
    NemotronLabsDiffusionConfig,
)


class NemotronLabsDiffusionModel(
    NemotronDiffusionNetworkCall, DiffusionNetwork, Ministral3PreTrainedModel
):
    """The Nemotron-Labs-Diffusion network with the publishers' parameter
    names and configuration (:class:`NemotronLabsDiffusionConfig`,
    ``model_type`` ``"nemotron_labs_diffusion"``).

    The published checkpoint is read with ``from_pretrained`` as it is, and
    ``save_pretrained`` writes the same names. The call and its options are
    those of :class:`~dlmkit.models.NemotronDiffusionModel`: the network is
    not conditioned on time (``timestep`` is accepted and not read); it takes
    a structured attention mask, position ids and, under the rotary
    embeddings ``"default"`` and ``"yarn"``, the cache of a clean prefix. As
    there, a causal structure sets the configuration's ``is_causal`` for the
    duration of the call, so the network and its configuration object must
    not be used by another call meanwhile.

    With ``config.tie_word_embeddings`` (False in every published
    checkpoint), ``diffusion_head`` and ``encoder.embed_tokens`` are built
    with one tensor. Loading follows transformers: a checkpoint that holds
    both tensors with different values keeps them separate, with a warning,
    although the flag is set.

    The network refuses, when it is built, a configuration that
    :meth:`NemotronLabsDiffusionConfig.check` refuses (one changed after it
    was built). The model does not generate (it has no ``generate``):
    sampling is a sampler's.
    """

    config_class = NemotronLabsDiffusionConfig
    base_model_prefix = "encoder"
    _tied_weights_keys = {  # noqa: RUF012 - transformers reads and replaces it
        "diffusion_head.weight": "encoder.embed_tokens.weight"
    }

    # The initialisation of the published network's family, not
    # DiffusionNetwork's rule of the layers' reset_parameters.
    _init_weights = Ministral3PreTrainedModel._init_weights

    reads_time = False

    def __init__(self, config: NemotronLabsDiffusionConfig) -> None:
        # The configuration may have been changed since it was built (by
        # from_pretrained's keyword arguments, among others): refuse a state
        # its arguments would be refused in.
        config.check()
        super().__init__(config)
        self.vocab_size = config.vocab_size
        self.encoder = Ministral3Model(config)
        self.diffusion_head = nn.Linear(
            config.hidden_size, config.vocab_size, bias=False
        )
        self.post_init()

    def _backbone_module(self) -> Ministral3Model:
        return self.encoder

    def _output_layer(self) -> nn.Linear:
        return self.diffusion_head

    # transformers looks for the embeddings under its own names (``model``
    # and ``lm_head``), so they are given here.
    def get_input_embeddings(self) -> nn.Module:
        return self.encoder.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.encoder.set_input_embeddings(value)

    def get_output_embeddings(self) -> nn.Module:
        return self.diffusion_head

    def set_output_embeddings(self, new_embeddings: nn.Linear) -> None:
        self.diffusion_head = new_embeddings

    # The call is shared with NemotronDiffusionModel; it is stated on this
    # class, which declares the capabilities for its own forward.
    capabilities = NemotronDiffusionNetworkCall.capabilities
    forward = NemotronDiffusionNetworkCall.forward
