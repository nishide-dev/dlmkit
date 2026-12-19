"""The configuration of the Nemotron-Labs-Diffusion port."""

from typing import Any

from transformers.models.ministral3.configuration_ministral3 import Ministral3Config

from dlmkit.models._config import refuse_causal

# The rotary embedding of the published 8B and 3B Instruct models (YaRN, with
# the query scaling of Llama 4 beyond 16384 positions).
_INSTRUCT_ROPE: dict[str, Any] = {
    "rope_type": "yarn",
    "rope_theta": 1_000_000.0,
    "factor": 16.0,
    "original_max_position_embeddings": 16384,
    "beta_fast": 32.0,
    "beta_slow": 1.0,
    "mscale": 1.0,
    "mscale_all_dim": 1.0,
    "llama_4_scaling_beta": 0.1,
}


class NemotronDiffusionConfig(Ministral3Config):
    """The configuration of :class:`~dlmkit.models.NemotronDiffusionModel`,
    DLMKit's port of the Nemotron-Labs-Diffusion network (NVIDIA, 2026,
    "Nemotron-Labs-Diffusion: A Tri-Mode Language Model Unifying
    Autoregressive, Diffusion, and Self-Speculation Decoding").

    A ``Ministral3Config`` (the published models are Ministral 3 networks
    trained further, and keep their architecture) with bidirectional
    attention and the mask token. The defaults are the size of the published
    8B Instruct model (``nvidia/Nemotron-Labs-Diffusion-8B``);
    ``DiffusionLanguageModel.from_pretrained`` builds this configuration
    from a published ``config.json``.

    Fields beyond ``Ministral3Config``:

    - ``mask_token_id``: the mask token of masked diffusion (``<SPECIAL_100>``
      in the published tokenizer).
    - ``is_causal`` is False: transformers' attention masks, and the flag its
      SDPA attention reads, are then bidirectional. The same weights run as
      the publishers' autoregressive mode with transformers'
      ``Ministral3ForCausalLM``
      (:func:`dlmkit.models.load_published_causal_lm`). True is refused
      (``ValueError``); causal attention is asked for per call, through the
      attention structure. Only the value given at construction is checked:
      one set afterwards, by assignment or by a keyword of
      ``from_pretrained`` or ``from_dict`` (which transformers sets after
      construction), is not.

    ``pad_token_id`` defaults to None, as in the published configuration:
    ``Ministral3Config``'s default (11, the end-of-turn token) would make the
    embedding of that token receive no gradient.
    """

    model_type = "dlmkit_nemotron_diffusion"

    vocab_size: int = 131072
    hidden_size: int = 4096
    intermediate_size: int = 14336
    num_hidden_layers: int = 34
    num_attention_heads: int = 32
    num_key_value_heads: int = 8
    head_dim: int = 128
    max_position_embeddings: int = 262144
    rms_norm_eps: float = 1e-5
    use_cache: bool = False
    pad_token_id: int | None = None
    bos_token_id: int | None = 1
    eos_token_id: int | list[int] | None = 11
    mask_token_id: int = 100
    is_causal: bool = False

    def __post_init__(self, **kwargs: Any) -> None:
        refuse_causal("NemotronDiffusionConfig", self.is_causal)
        if self.rope_parameters is None:
            self.rope_parameters = dict(_INSTRUCT_ROPE)
        super().__post_init__(**kwargs)
