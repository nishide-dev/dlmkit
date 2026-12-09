"""The configuration of the LLaDA port."""

import math
import operator
from typing import Any, SupportsFloat, SupportsIndex

from transformers import PreTrainedConfig

from dlmkit._validation import check_vocab_size, positive_int


def _positive_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, SupportsFloat):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not (math.isfinite(number) and number > 0):
        raise ValueError(f"{name} must be finite and above 0, got {value!r}")
    return number


class LLaDAConfig(PreTrainedConfig):
    """The configuration of :class:`~dlmkit.models.LLaDAModel`, DLMKit's port
    of the LLaDA network (Nie et al., 2025, "Large Language Diffusion
    Models").

    The defaults are the size of the published LLaDA-8B models
    (``GSAI-ML/LLaDA-8B-Base`` and ``GSAI-ML/LLaDA-8B-Instruct``): a
    pre-norm transformer with RMSNorm, a SwiGLU feed-forward layer, rotary
    position embeddings, bidirectional attention, no biases and an untied
    output layer. ``DiffusionLanguageModel.from_pretrained`` builds this
    configuration from a published ``config.json``.

    Args:
        vocab_size: Number of token ids (the embedding size of the published
            checkpoint), the mask token included.
        hidden_size: Width of the residual stream.
        intermediate_size: Width of the feed-forward layer.
        num_hidden_layers: Number of blocks.
        num_attention_heads: Number of query heads; it divides
            ``hidden_size``, with an even per-head dimension.
        num_key_value_heads: Number of key and value heads; it divides
            ``num_attention_heads``. ``None`` gives ``num_attention_heads``.
        rms_norm_eps: The epsilon of the RMS normalisations.
        rope_theta: The base of the rotary embedding's frequencies.
        max_position_embeddings: The length of the publishers' rotary table,
            the longest sequence the published models were built for. The
            table is built for this length (or the input's, if longer); the
            outputs are checked against the publishers' only up to it.
        mask_token_id: The mask token of masked diffusion (not registered in
            the published tokenizer).
        rope_full_precision: Rotate queries and keys in float32 and return to
            their dtype (the publishers' setting); if False, rotate in their
            dtype with the table rounded to it.
        exact_attention_kernel: Exclude torch's memory-efficient attention
            backend from the network's attention calls, as the publishers'
            network does (it disables that backend for the whole process when
            it is built). With padding, another backend is otherwise chosen
            and the bfloat16 logits differ from the publishers' in the last
            bits. The port sets torch's process-wide backend flags with
            ``torch.nn.attention.sdpa_kernel`` for the duration of each
            attention call and restores them afterwards; meanwhile other
            threads of the process see the restricted setting, so with this
            option the model must not run concurrently with other attention
            calls in the same process. False: the attention calls leave the
            flags alone (results may differ from the publishers' in the last
            bits).
        initializer_range: Standard deviation of the initial weights.
        **kwargs: The arguments of ``PreTrainedConfig`` (``pad_token_id`` and
            ``eos_token_id`` default to the published 126081;
            ``tie_word_embeddings`` defaults to False, as published, and True
            ties the output layer to the input embedding).

    Raises:
        TypeError: If a size is not an integer or a real number.
        ValueError: If a size is out of range, the heads do not divide the
            widths, or the mask token is outside the vocabulary.
    """

    model_type = "dlmkit_llada"
    # The feed-forward layer is transformers' LlamaMLP, which reads these.
    hidden_act = "silu"
    mlp_bias = False

    def __init__(
        self,
        vocab_size: int = 126464,
        hidden_size: int = 4096,
        intermediate_size: int = 12288,
        num_hidden_layers: int = 32,
        num_attention_heads: int = 32,
        num_key_value_heads: int | None = None,
        rms_norm_eps: float = 1e-5,
        rope_theta: float = 500000.0,
        max_position_embeddings: int = 4096,
        mask_token_id: int = 126336,
        rope_full_precision: bool = True,
        exact_attention_kernel: bool = True,
        initializer_range: float = 0.02,
        **kwargs: Any,
    ) -> None:
        self.vocab_size = check_vocab_size(vocab_size)
        self.hidden_size = positive_int("hidden_size", hidden_size)
        self.intermediate_size = positive_int("intermediate_size", intermediate_size)
        self.num_hidden_layers = positive_int("num_hidden_layers", num_hidden_layers)
        heads = positive_int("num_attention_heads", num_attention_heads)
        kv_heads = (
            heads
            if num_key_value_heads is None
            else positive_int("num_key_value_heads", num_key_value_heads)
        )
        if self.hidden_size % heads != 0 or (self.hidden_size // heads) % 2 != 0:
            raise ValueError(
                f"hidden_size ({self.hidden_size}) must be num_attention_heads "
                f"({heads}) times an even per-head dimension"
            )
        if heads % kv_heads != 0:
            raise ValueError(
                f"num_key_value_heads ({kv_heads}) must divide num_attention_heads "
                f"({heads})"
            )
        self.num_attention_heads = heads
        self.num_key_value_heads = kv_heads
        self.rms_norm_eps = _positive_float("rms_norm_eps", rms_norm_eps)
        self.rope_theta = _positive_float("rope_theta", rope_theta)
        self.max_position_embeddings = positive_int(
            "max_position_embeddings", max_position_embeddings
        )
        if isinstance(mask_token_id, bool) or not isinstance(
            mask_token_id, SupportsIndex
        ):
            raise TypeError(f"mask_token_id must be an integer, got {mask_token_id!r}")
        mask = operator.index(mask_token_id)
        if not 0 <= mask < self.vocab_size:
            raise ValueError(
                f"mask_token_id ({mask}) must be in [0, vocab_size={self.vocab_size})"
            )
        self.mask_token_id = mask
        if not isinstance(rope_full_precision, bool):
            raise TypeError(
                f"rope_full_precision must be a bool, got {rope_full_precision!r}"
            )
        self.rope_full_precision = rope_full_precision
        if not isinstance(exact_attention_kernel, bool):
            raise TypeError(
                f"exact_attention_kernel must be a bool, got {exact_attention_kernel!r}"
            )
        self.exact_attention_kernel = exact_attention_kernel
        self.initializer_range = _positive_float("initializer_range", initializer_range)
        kwargs.setdefault("tie_word_embeddings", False)
        kwargs.setdefault("pad_token_id", 126081)
        kwargs.setdefault("eos_token_id", 126081)
        super().__init__(**kwargs)
