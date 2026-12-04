"""Layers and helpers shared by the networks (private).

Each network initialises itself through ``reset_parameters`` of its modules:
the classes below carry the rule of the layer in that method, and a network's
``_init_weights`` calls it (:func:`reset_module`). transformers calls
``_init_weights`` when a model is built (``post_init``) and, in
``from_pretrained``, for the modules whose weights the checkpoint lacks. The
initialisation functions of ``transformers.initialization`` skip a tensor that
was loaded, so a loaded weight is never overwritten; inside transformers'
initialisation the functions of ``torch.nn.init`` are guarded the same way.
"""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import PreTrainedModel
from transformers import initialization as init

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
    """Initialise ``module``'s own parameters with its ``reset_parameters``.

    The body of the networks' ``_init_weights``. A nested ``PreTrainedModel``
    (an encoder inside a representation) is left alone: transformers
    initialises it with its own ``_init_weights``.
    """
    if isinstance(module, PreTrainedModel):
        return
    reset = getattr(module, "reset_parameters", None)
    if callable(reset):
        reset()


def linear_float32(layer: nn.Linear, x: Tensor) -> Tensor:
    """``layer(x)`` computed in float32 whatever the dtype of the layer.

    For a float32 layer this is the layer's own call (hooks included); for a
    layer in a lower precision the weight and the bias are upcast for the
    product, so that a float32 region of a network stays float32 when the
    parameters are bf16 or fp16.
    """
    x = x.float()
    if layer.weight.dtype == torch.float32:
        return layer(x)
    bias = None if layer.bias is None else layer.bias.float()
    return F.linear(x, layer.weight.float(), bias)


def bool_mask(attention_mask: Tensor | None) -> Tensor | None:
    """The validity mask as ``torch.bool`` (True at valid positions).

    Accepts the integer masks of the Hugging Face convention (1 at valid
    positions) as well as boolean ones.
    """
    if attention_mask is None or attention_mask.dtype == torch.bool:
        return attention_mask
    return attention_mask != 0
