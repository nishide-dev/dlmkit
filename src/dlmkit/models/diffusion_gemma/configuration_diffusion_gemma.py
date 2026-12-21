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

    The encoder must read the clean prefix causally: the network's one
    accepted state and its cache rest on it. A text configuration that
    makes it bidirectional, ``use_bidirectional_attention="all"`` (which
    transformers turns into ``is_causal = False``) or ``is_causal = False``
    itself, is refused (``ValueError``) when the configuration is built and
    again when the network is built from it: a ``text_config`` given as a
    keyword of ``from_pretrained`` or ``from_dict`` is set by transformers
    after the configuration is built, so only the network sees it. A value
    assigned after the network is built is not checked.
    """

    model_type = "dlmkit_diffusion_gemma"

    def __post_init__(self, **kwargs: Any) -> None:
        super().__post_init__(**kwargs)
        self.vision_config = None
        _refuse_a_non_causal_encoder(self.text_config, type(self).__name__)


def _refuse_a_non_causal_encoder(text: object, name: str) -> None:
    """Raise ``ValueError`` when the text configuration ``text`` makes the
    encoder bidirectional (``DiffusionGemmaConfig``)."""
    bidirectional = getattr(text, "use_bidirectional_attention", None)
    if bidirectional == "all" or not getattr(text, "is_causal", True):
        raise ValueError(
            f"{name} needs a causal encoder: the clean prefix is read causally "
            "per token, and its cached keys and values must not depend on later "
            "positions; use_bidirectional_attention='all' and is_causal=False in "
            "text_config are not supported (got use_bidirectional_attention="
            f"{bidirectional!r}, is_causal={getattr(text, 'is_causal', True)!r})"
        )
