"""The configuration of the Dream port."""

from typing import Any

from transformers.models.qwen2.configuration_qwen2 import Qwen2Config

from dlmkit.models._config import refuse_causal


class DreamConfig(Qwen2Config):
    """The configuration of :class:`~dlmkit.models.DreamModel`, DLMKit's port
    of the Dream network (Ye et al., 2025, "Dream 7B: Diffusion Large
    Language Models").

    A ``Qwen2Config`` (Dream is initialised from Qwen2.5 and keeps its
    architecture) with bidirectional attention and two fields of its own. The
    defaults are the size of the published Dream-7B models
    (``Dream-org/Dream-v0-Base-7B`` and ``Dream-org/Dream-v0-Instruct-7B``);
    ``DiffusionLanguageModel.from_pretrained`` builds this configuration
    from a published ``config.json``.

    Fields beyond ``Qwen2Config``:

    - ``mask_token_id``: the mask token of masked diffusion (``<|mask|>`` in
      the published tokenizer).
    - ``shift_logits``: the published network's output at position ``i`` is
      its prediction for position ``i + 1`` (the convention it inherits from
      autoregressive initialisation); with ``shift_logits`` the port moves
      every row one position to the right, so that its output at ``i`` is the
      prediction for ``i`` as every DLMKit network's is. Each row's first
      valid position receives the network's own output there (position 0
      without padding, as in the publishers' generation routine; the first
      token after left padding, rather than the output of a padded query).
    - ``is_causal`` is False: transformers' attention masks are then
      bidirectional. True is refused (``ValueError``); causal attention is
      asked for per call, through the attention structure (with
      ``shift_logits`` off). Only the value given at construction is
      checked: one set afterwards, by assignment or by a keyword of
      ``from_pretrained`` or ``from_dict`` (which transformers sets after
      construction), is not.
    """

    model_type = "dlmkit_dream"
    # Read by transformers when the configuration gives no rope_theta.
    default_theta = 1_000_000.0

    vocab_size: int = 152064
    hidden_size: int = 3584
    intermediate_size: int = 18944
    num_hidden_layers: int = 28
    num_attention_heads: int = 28
    num_key_value_heads: int | None = 4
    max_position_embeddings: int = 131072
    rms_norm_eps: float = 1e-6
    use_cache: bool = False
    pad_token_id: int | None = 151643
    bos_token_id: int | None = 151643
    eos_token_id: int | list[int] | None = 151643
    mask_token_id: int = 151666
    shift_logits: bool = True
    is_causal: bool = False

    def __post_init__(self, **kwargs: Any) -> None:
        refuse_causal("DreamConfig", self.is_causal)
        super().__post_init__(**kwargs)
