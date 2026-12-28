"""What the models with a ``generate`` share: the output, which
``dlmkit.models`` exports, and the call (private) that builds the class's
default method and sampler and runs the sampler.

The name of transformers' generation class must not appear in the name of a
base of the models: ``PreTrainedModel.can_generate`` looks for it there."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn
from transformers.utils import ModelOutput

from dlmkit._validation import positive_int


@dataclass
class DiffusionGenerateOutput(ModelOutput):
    """What ``generate`` returns with ``return_dict_in_generate=True``.

    Attributes:
        sequences: The prompt and the generated tokens, ``[B, L]``. With
            ``lengths``, ``L`` is the end of the longest row, and a shorter row
            holds padding after its own end.
        nfe: The number of calls of the model.
        lengths: Per row, where it ends, ``[B]``, counted from the start of
            ``sequences`` (the prompt included): row ``b``'s output is
            ``sequences[b, :lengths[b]]``. ``None`` for a generation without an
            end-of-sequence rule, whose rows all have the full length.
        num_masked: Per row, how many generated positions still hold the mask
            token, for a method with a mask token; otherwise ``None``.
    """

    sequences: Tensor | None = None
    nfe: int | None = None
    lengths: Tensor | None = None
    num_masked: Tensor | None = None


def generate_with_defaults(
    model: nn.Module,
    input_ids: Tensor,
    attention_mask: Tensor | None,
    *,
    max_new_tokens: int,
    generator: torch.Generator | None,
    return_dict_in_generate: bool,
    settings: Mapping[str, Any],
) -> Tensor | DiffusionGenerateOutput:
    """``sampler.sample_bound(method.bind(model), ...)`` with the method and the
    sampler that the model's class declares, the sampler built with those of
    ``settings`` that are not ``None``. When the sampler says where the rows
    end, the tokens are cut at the end of the longest one.

    Raises:
        TypeError, ValueError: Before the model is called or a number is
            drawn: if the class declares no default for its own ``forward``,
            if ``input_ids`` or ``max_new_tokens`` is not one, and as the
            sampler's construction and its ``sample_bound``.
    """
    # Imported here: the methods' presets import the models.
    from dlmkit.methods._entry import defaults_for_generate

    given = {name: value for name, value in settings.items() if value is not None}
    method, sampler = defaults_for_generate(model, given)
    new = positive_int("max_new_tokens", max_new_tokens)
    if not isinstance(input_ids, Tensor) or input_ids.dtype != torch.long:
        raise TypeError("input_ids must be a torch.long tensor")
    if input_ids.dim() != 2:
        raise ValueError(
            f"input_ids must be [batch, length], got shape {tuple(input_ids.shape)}"
        )
    # As the evaluation calls a sampler: one binding, ``sample_bound`` (all that
    # a declared sampler has to have), and a mask only when there is one.
    masked = {} if attention_mask is None else {"attention_mask": attention_mask}
    output = sampler.sample_bound(
        method.bind(model),
        prompt_ids=input_ids,
        seq_len=input_ids.shape[1] + new,
        generator=generator,
        **masked,
    )
    sequences = output.tokens
    if output.lengths is not None:
        sequences = sequences[:, : int(output.lengths.max())]
    if not return_dict_in_generate:
        return sequences
    return DiffusionGenerateOutput(
        sequences=sequences,
        nfe=output.nfe,
        lengths=output.lengths,
        num_masked=output.num_masked,
    )
