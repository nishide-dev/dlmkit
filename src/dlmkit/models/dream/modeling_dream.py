"""The Dream network under the publishers' configuration (private).

The computation is :class:`~dlmkit.models.dream._network_call.DreamNetworkCall`
(its module docstring lists the conventions of the published network it
follows). The parameter names are the
published checkpoint's, which are transformers' Qwen2 names
(``model.layers.N...``, ``lm_head``), so the checkpoint is read and written
without a renaming.
"""

from typing import Any

from torch import nn
from transformers.models.qwen2.modeling_qwen2 import Qwen2Model, Qwen2PreTrainedModel

from dlmkit.models._network import DiffusionNetwork
from dlmkit.models.dream._network_call import DreamNetworkCall
from dlmkit.models.dream._plain_configuration import DreamConfig


class DreamBackbone(Qwen2Model):
    """transformers' ``Qwen2Model`` that creates no cache of its own.

    The published ``config.json`` has ``use_cache: true``, which the
    configuration keeps. ``Qwen2Model`` would read it as its default and fill
    a new cache in every call without one, which nothing reads. A cache given
    by the caller is used as in ``Qwen2Model``."""

    def forward(self, *args: Any, use_cache: bool = False, **kwargs: Any) -> Any:
        return super().forward(*args, use_cache=use_cache, **kwargs)


class DreamModel(DreamNetworkCall, DiffusionNetwork, Qwen2PreTrainedModel):
    """The Dream network with the publishers' parameter names and
    configuration (:class:`DreamConfig`, ``model_type`` ``"Dream"``).

    The published checkpoint is read with ``from_pretrained`` as it is, and
    ``save_pretrained`` writes the same names. The network is not
    conditioned on time (``timestep`` is accepted and not read); with
    ``config.shift_logits`` (the default) the output at a position is the
    prediction for that position; without it, the network takes a structured
    attention mask, position ids and the cache of a clean prefix. A causal
    structure sets the configuration's ``is_causal`` for the duration of the
    call, so the network and its configuration object must not be used by
    another call meanwhile.

    The network refuses, when it is built, a configuration that
    :meth:`DreamConfig.check` refuses (one changed after it was built). The
    model does not generate (it has no ``generate``): sampling is a
    sampler's.
    """

    config_class = DreamConfig
    # Tied only with config.tie_word_embeddings, which the configuration
    # refuses (False in every published checkpoint).
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}  # noqa: RUF012 - transformers reads and replaces it

    # The initialisation of the published network's family, not
    # DiffusionNetwork's rule of the layers' reset_parameters.
    _init_weights = Qwen2PreTrainedModel._init_weights

    reads_time = False

    def __init__(self, config: DreamConfig) -> None:
        # The configuration may have been changed since it was built (by
        # from_pretrained's keyword arguments, among others): refuse a state
        # its arguments would be refused in.
        config.check()
        config._restore_derived()
        super().__init__(config)
        self.vocab_size = config.vocab_size
        self.model = DreamBackbone(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    # The call is shared with the other Dream network class; it is stated on
    # this class, which declares the capabilities for its own forward.
    capabilities = DreamNetworkCall.capabilities
    forward = DreamNetworkCall.forward
