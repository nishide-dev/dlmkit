"""The configuration of the DiffusionGemma port."""

from typing import Any

from transformers.models.diffusion_gemma.configuration_diffusion_gemma import (
    DiffusionGemmaConfig as _TransformersDiffusionGemmaConfig,
)


class DiffusionGemmaConfig(_TransformersDiffusionGemmaConfig):
    """The configuration of :class:`~dlmkit.models.DiffusionGemmaModel`,
    DLMKit's port of the DiffusionGemma network (text only; arXiv:2608.00146).

    transformers' ``DiffusionGemmaConfig`` with its own ``model_type``. The
    network is read from ``text_config`` (a transformers
    ``DiffusionGemmaTextConfig``: sizes, ``layer_types``, ``sliding_window``,
    one rotary embedding per layer type in ``rope_parameters``,
    ``final_logit_softcapping``); ``tie_word_embeddings`` (True by default,
    as published) ties the encoder's weights to the decoder's and the output
    layer to the decoder's input embedding, as transformers' own model does.
    The vision settings are discarded: ``vision_config`` is always ``None``,
    since the port has no vision tower. The defaults are transformers'.
    """

    model_type = "dlmkit_diffusion_gemma"

    def __post_init__(self, **kwargs: Any) -> None:
        super().__post_init__(**kwargs)
        self.vision_config = None
