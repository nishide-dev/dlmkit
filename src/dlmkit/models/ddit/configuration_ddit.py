"""The configuration of the DDiT network."""

from typing import Any, ClassVar

from transformers import PreTrainedConfig

from dlmkit._validation import positive_int
from dlmkit.models._config import (
    check_self_condition,
    check_widths,
    refuse_tied_embeddings,
)

ROTARY_FREQUENCIES = ("negative_power", "reciprocal")
"""The expressions of the rotary frequencies ``f_j``, ``j = 0 .. d/2 - 1``
(``d`` the per-head dimension), both computed in float32: ``"negative_power"``
is ``10000^(-2j / d)``, ``"reciprocal"`` is ``1 / 10000^(2j / d)``, the
expression of the published BD3-LM network. They are the same real numbers;
their float32 roundings differ at some ``j``."""


class DDiTConfig(PreTrainedConfig):
    """The configuration of :class:`~dlmkit.models.DDiTModel`.

    The network has the shape of the DiT shared by the MDLM and SEDD reference
    implementations (Sahoo et al., 2024; Lou et al., 2024). The defaults are
    the size of their OpenWebText models (GPT-2's vocabulary and the mask
    token).

    Args:
        vocab_size: Number of token ids, the mask token included; the network
            reads tokens and returns logits over them. With ``embedding_dim``,
            the number of logits when ``output`` is ``"logits"``, and
            ignored (stored as ``None``) otherwise.
        embedding_dim: Width ``D`` of a continuous state. When given, the
            network reads continuous states ``[B, L, D]`` through an input
            projection and returns ``[B, L, D]`` (Gaussian embedding
            diffusion) or logits (``output``); otherwise it reads tokens.
        hidden_size: Width ``H``; divisible by ``num_heads``, with an even
            per-head dimension (required by the rotary embedding).
        num_layers: Number of blocks.
        num_heads: Number of attention heads.
        cond_dim: Width of the time condition.
        dropout: Dropout rate on the output of each residual branch, in
            ``[0, 1]``.
        time_conditioning: If False (the MDLM setting), the time input is
            replaced by 0, so the modulation is a learned constant.
        rotary_frequencies: The float32 expression of the rotary frequencies
            (``ROTARY_FREQUENCIES``): ``"negative_power"``, ``10000^(-2j /
            d)``, the expression with which the MDLM and SEDD weights
            reproduce the recorded reference outputs; or ``"reciprocal"``, ``1 /
            10000^(2j / d)``, the expression of the published BD3-LM network,
            which the published BD3-LM checkpoints are read with.
        output: What the network returns: ``"logits"`` over ``vocab_size``
            tokens through a projection of its own (``head``, zero at
            initialisation), or ``"state"``, a continuous state of width
            ``embedding_dim`` (``out_proj``). A network that reads tokens
            returns logits; one that reads continuous states returns either.
            ``None`` (the default, and a configuration saved without the
            field) is ``"logits"`` for tokens and ``"state"`` for continuous
            states. The resolved value is stored.
        self_condition: If True (only with ``embedding_dim``), the network
            also reads ``self_condition``, a previous estimate of the clean
            state ``[B, L, D]``, and declares the capability of that name:
            ``[latents, self_condition]`` goes through ``self_condition_proj``
            (``2D -> D``, ``[I | 0]`` with a zero bias at initialisation)
            before the input projection, and a call without it reads zeros.
            A configuration saved without the field reads False.
        **kwargs: The arguments of ``PreTrainedConfig``. ``tie_word_embeddings``
            is False and cannot be set: the network has no output layer that
            shares the input embedding.

    Raises:
        TypeError: If a width is not an integer, or ``self_condition`` is
            not a bool.
        ValueError: If a width is below 1, ``hidden_size`` is not divisible by
            ``num_heads``, the per-head dimension is odd, ``output`` is
            invalid for the input (see ``output``), ``self_condition`` is
            true without ``embedding_dim``, ``dropout`` is
            outside ``[0, 1]``, ``rotary_frequencies`` is not one of
            ``ROTARY_FREQUENCIES``, or ``tie_word_embeddings`` is true.
    """

    model_type = "dlmkit_ddit"
    attribute_map: ClassVar[dict[str, str]] = {
        "num_hidden_layers": "num_layers",
        "num_attention_heads": "num_heads",
    }

    def __init__(
        self,
        vocab_size: int | None = 50258,
        embedding_dim: int | None = None,
        hidden_size: int = 768,
        num_layers: int = 12,
        num_heads: int = 12,
        cond_dim: int = 128,
        dropout: float = 0.1,
        time_conditioning: bool = False,
        rotary_frequencies: str = "negative_power",
        output: str | None = None,
        self_condition: bool = False,
        **kwargs: Any,
    ) -> None:
        widths = check_widths(
            vocab_size=vocab_size,
            embedding_dim=embedding_dim,
            output=output,
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.vocab_size = widths.vocab_size
        self.embedding_dim = widths.embedding_dim
        self.output = widths.output
        self.self_condition = check_self_condition(self_condition, widths.embedding_dim)
        self.hidden_size = widths.hidden_size
        self.num_layers = widths.num_layers
        self.num_heads = widths.num_heads
        self.cond_dim = positive_int("cond_dim", cond_dim)
        self.dropout = widths.dropout
        if not isinstance(time_conditioning, bool):
            raise TypeError(
                f"time_conditioning must be a bool, got {time_conditioning!r}"
            )
        self.time_conditioning = time_conditioning
        if rotary_frequencies not in ROTARY_FREQUENCIES:
            raise ValueError(
                f"rotary_frequencies must be one of {ROTARY_FREQUENCIES}, "
                f"got {rotary_frequencies!r}"
            )
        self.rotary_frequencies = rotary_frequencies
        refuse_tied_embeddings("DDiTConfig", kwargs)
        super().__init__(**kwargs)
