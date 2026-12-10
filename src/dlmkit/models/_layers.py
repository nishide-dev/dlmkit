"""Layers and helpers shared by the networks (private).

Each network initialises itself through ``reset_parameters`` of its modules:
the classes below carry the rule of the layer in that method, and a network's
``_init_weights`` calls it (:func:`reset_module`). transformers calls
``_init_weights`` during construction and loading according to its
initialisation flags. Guarded initialisation functions skip tensors marked as
initialised, but other writes can overwrite loaded weights.
"""

import math

import torch
from torch import Tensor, nn
from transformers import PreTrainedModel
from transformers import initialization as init

from dlmkit._time_shapes import POSITION_DTYPES

INIT_STD = 0.02
"""The standard deviation of the layers drawn from ``N(0, 0.02^2)``."""


class ZeroLinear(nn.Linear):
    """``nn.Linear`` whose weight and bias start at zero (adaLN-Zero, output
    heads)."""

    def reset_parameters(self) -> None:
        init.zeros_(self.weight)
        if self.bias is not None:
            init.zeros_(self.bias)


class XavierLinear(nn.Linear):
    """``nn.Linear`` with a Xavier uniform weight and a zero bias."""

    def reset_parameters(self) -> None:
        init.xavier_uniform_(self.weight)
        if self.bias is not None:
            init.zeros_(self.bias)


class NormalLinear(nn.Linear):
    """``nn.Linear`` with an ``N(0, 0.02^2)`` weight and a zero bias."""

    def reset_parameters(self) -> None:
        init.normal_(self.weight, std=INIT_STD)
        if self.bias is not None:
            init.zeros_(self.bias)


class TokenEmbedding(nn.Embedding):
    """``nn.Embedding`` drawn from ``U(-1/sqrt(H), 1/sqrt(H))``, ``H`` its
    width: the rule of the MDLM and SEDD reference implementations."""

    def reset_parameters(self) -> None:
        bound = 1 / math.sqrt(self.embedding_dim)
        init.uniform_(self.weight, -bound, bound)


def reset_module(module: nn.Module) -> None:
    """Call ``module``'s ``reset_parameters``, if present.

    The body of the networks' ``_init_weights``. A ``PreTrainedModel`` is left
    alone; for a nested one (an encoder inside a representation), transformers
    dispatches its own ``_init_weights``.
    """
    if isinstance(module, PreTrainedModel):
        return
    reset = getattr(module, "reset_parameters", None)
    if callable(reset):
        reset()


def input_dtype(layer: nn.Module) -> torch.dtype:
    """The dtype in which a layer's input is given: the dtype of its weight,
    or float32 when the weight is not floating point (a quantized layer,
    such as bitsandbytes' 8-bit and 4-bit ones, which stores its weight as
    integers and casts its input itself)."""
    weight = getattr(layer, "weight", None)
    dtype = weight.dtype if isinstance(weight, Tensor) else torch.float32
    return dtype if dtype.is_floating_point else torch.float32


def linear_float32(layer: nn.Linear, x: Tensor) -> Tensor:
    """``layer`` applied to ``x``, as a float32 result.

    The layer is always called (its hooks run, an adapter that replaces or
    wraps it applies, offloading hooks see it). The input is given in the
    dtype of the layer's parameters: with float32 parameters the product is
    computed in float32 (the computation of the recorded reference outputs,
    bit for bit); with bf16 or fp16 parameters it is computed in that dtype and
    the result is upcast to float32.
    """
    return layer(x.to(input_dtype(layer))).float()


def bool_mask(attention_mask: Tensor | None) -> Tensor | None:
    """The validity mask as ``torch.bool`` (True at valid positions).

    Accepts the integer masks of the Hugging Face convention (1 at valid
    positions) as well as boolean ones.
    """
    if attention_mask is None or attention_mask.dtype == torch.bool:
        return attention_mask
    return attention_mask != 0


def checked_attention_mask(
    mask: Tensor | None, shape: tuple[int, ...], past: int = 0
) -> Tensor | None:
    """The attention mask as booleans, after checking its shape and values: a
    padding mask ``[B, L]`` or a structured mask ``[B, 1, L, L]`` for tokens
    of shape ``[B, L]``, holding booleans or the values 0 and 1 only. After
    ``past`` cached positions, the keys are those and the ``L`` new ones: a
    padding mask ``[B, past + L]`` or a structured mask ``[B, 1, L, past +
    L]``.

    Raises:
        ValueError: For another shape or other values (an additive mask).
    """
    if mask is None:
        return None
    batch, length = int(shape[0]), int(shape[1])
    keys = past + length
    if tuple(mask.shape) not in ((batch, keys), (batch, 1, length, keys)):
        if past:
            raise ValueError(
                f"attention_mask has the shape [B, p + L] (padding) or [B, 1, L, "
                f"p + L] (structured) with B = {batch}, L = {length} and p = {past} "
                f"cached positions; got {tuple(mask.shape)}"
            )
        raise ValueError(
            f"attention_mask has the shape [B, L] (padding) or [B, 1, L, L] "
            f"(structured) with B = {batch}, L = {length}; got {tuple(mask.shape)}"
        )
    if mask.dtype != torch.bool:
        if mask.is_complex() or not bool(((mask == 0) | (mask == 1)).all()):
            raise ValueError(
                "attention_mask holds booleans, or the values 0 and 1 only "
                "(1 where attention is allowed); additive masks are not accepted"
            )
        mask = mask != 0
    return mask


def checked_position_ids(
    position_ids: Tensor | None, shape: tuple[int, ...]
) -> Tensor | None:
    """The position ids as ``[B, L]``, after checking that they are integers of
    shape ``[B, L]`` or ``[1, L]`` for tokens of shape ``[B, L]``.

    Raises:
        ValueError: For another shape or a dtype that is not an integer one.
    """
    if position_ids is None:
        return None
    batch, length = int(shape[0]), int(shape[1])
    if position_ids.dtype not in POSITION_DTYPES:
        raise ValueError(
            "position_ids must be an integer tensor (int8, int16, int32, int64 or "
            f"uint8), got {position_ids.dtype}"
        )
    if position_ids.dim() != 2 or tuple(position_ids.shape) not in (
        (batch, length),
        (1, length),
    ):
        raise ValueError(
            f"position_ids has the shape [B, L] or [1, L] with B = {batch}, "
            f"L = {length}; got {tuple(position_ids.shape)}"
        )
    return position_ids.expand(batch, length)


def rotary_angles(position_ids: Tensor, inv_freq: Tensor) -> Tensor:
    """``position * inv_freq`` in float32 for the positions ``[B, L]``, as
    ``[B, 1, L, d/2]`` (broadcasting over the heads)."""
    return (position_ids.to(torch.float32)[..., None] * inv_freq)[:, None]


def network_mask(
    mask: Tensor | None, shape: tuple[int, ...], past: int = 0
) -> Tensor | None:
    """The attention mask of a network that takes structured masks, as
    booleans: a ``[B, L]`` validity mask is converted as before
    (:func:`bool_mask`, unchecked), any other mask is checked as a structured
    one (:func:`checked_attention_mask`). After ``past`` cached positions
    (a network that takes a cache), every mask is checked, with ``past + L``
    keys."""
    if past == 0 and (mask is None or mask.dim() == 2):
        return bool_mask(mask)
    return checked_attention_mask(mask, shape, past)


def structured_attention_bias(network: PreTrainedModel, allowed: Tensor) -> Tensor:
    """A structured mask ``[B, 1, L, L]``, or ``[B, 1, L, p + L]`` after ``p``
    cached positions (True where the query may attend to the key), as the
    additive bias that transformers' SDPA and eager attention
    both apply as given: 0 where the query may attend, the most negative value
    of the activations' dtype elsewhere (eager attention adds a boolean mask
    to the scores rather than excluding its false entries).

    For a network that runs one of transformers' models with the attention
    implementation chosen at loading. The dtype is the network's parameters'
    (its input embeddings'), as for transformers' own masks, also under
    autocast.

    Raises:
        ValueError: If the network's attention implementation is neither
            SDPA nor eager.
    """
    _check_structured_attention(network)
    dtype = input_dtype(network.get_input_embeddings())
    bias = torch.zeros(allowed.shape, dtype=dtype, device=allowed.device)
    return bias.masked_fill(~allowed, torch.finfo(dtype).min)


def structured_backbone_mask(
    network: PreTrainedModel, allowed: Tensor
) -> Tensor | None:
    """The ``attention_mask`` to give a transformers backbone for a
    structured mask ``allowed`` (``[B, 1, L, p + L]``, True where the query
    may attend to the key): ``None`` when the query has one position
    (``L = 1``) and every row allows every key, otherwise
    :func:`structured_attention_bias`.

    In the first case the bias would be all zeros, and no mask is what
    transformers' own decoding passes for a single query: some transformers
    releases compute a single-position query with grouped key and value
    heads in another arrangement when a mask is given, which rounds
    differently. A batch in which only some rows allow every key keeps the
    bias for every row.

    The bias is also kept whenever the backbone could build a restrictive
    mask of its own from no mask: under a sliding window (``sliding_window``
    set, or a layer type other than full attention), which would hide the
    keys outside the window, and under chunked attention.

    Raises:
        ValueError: If the network's attention implementation is neither
            SDPA nor eager (also when no mask is returned).
    """
    if (
        allowed.shape[-2] == 1
        and _full_attention_without_a_mask(network)
        and bool(allowed.all())
    ):
        _check_structured_attention(network)
        return None
    return structured_attention_bias(network, allowed)


def _full_attention_without_a_mask(network: PreTrainedModel) -> bool:
    """Whether the network's configuration leaves every key to every query
    when its backbone is given no mask: no sliding window, no layer of
    another type than full attention, no chunked attention."""
    config = network.config
    if getattr(config, "sliding_window", None) is not None:
        return False
    if getattr(config, "attention_chunk_size", None) is not None:
        return False
    layer_types = getattr(config, "layer_types", None) or ()
    return all(kind == "full_attention" for kind in layer_types)


def _check_structured_attention(network: PreTrainedModel) -> None:
    implementation = network.config._attn_implementation
    if implementation not in ("sdpa", "eager"):
        raise ValueError(
            f"a structured attention_mask needs the sdpa or eager attention; "
            f"the network uses {implementation!r}"
        )
