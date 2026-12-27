"""The Nemotron-Labs-Diffusion network under the publishers' parameter names
(private).

The same computation as :class:`~dlmkit.models.NemotronDiffusionModel` (the
module docstring of
``dlmkit.models.nemotron_diffusion.modeling_nemotron_diffusion`` lists what it
reproduces of the published network and the masks it takes), with the modules
named as in the published checkpoint, so that the checkpoint is read and
written without a renaming: the backbone ``encoder`` (transformers'
``Ministral3Model``, whose inner names are the publishers' already) and the
output layer ``diffusion_head``. Only the names are the publishers'; the code
is DLMKit's own.

``generate`` has the publishers' arguments and return value. It is the one
place where a model of DLMKit knows a method and a sampler: it runs DLMKit's
sampler of the publishers' routine, and holds none of their code.
"""

from collections.abc import Sequence

import torch
from torch import Tensor, nn
from transformers import DynamicCache, GenerationMixin
from transformers.models.ministral3.modeling_ministral3 import (
    Ministral3Model,
    Ministral3PreTrainedModel,
)

from dlmkit._validation import positive_int
from dlmkit.functional._stopping import eos_ids
from dlmkit.models._network import DiffusionNetwork
from dlmkit.models.nemotron_diffusion._network_call import (
    NemotronDiffusionNetworkCall,
)
from dlmkit.models.nemotron_diffusion._plain_configuration import (
    NemotronLabsDiffusionConfig,
)
from dlmkit.samplers import NemotronDiffusionSampler
from dlmkit.types import DiffusionState, Prediction


def _first(tokens: Tensor, ids: Sequence[int]) -> int | None:
    """The index of the first of ``tokens`` (``[N]``) that is one of ``ids``."""
    found = torch.isin(tokens, torch.tensor(ids, device=tokens.device)).nonzero()
    return int(found[0]) if len(found) else None


def _routine_nfe(
    block_inputs: Sequence[Tensor],
    generated: int,
    block_length: int,
    eos: Sequence[int],
    mask: int,
) -> int:
    """The publishers' count of calls for a run of the sampler on one row.

    The routine counts the calls on a block and the causal call after every
    block it runs, the last one included, and not the call on the prompt. It
    runs the blocks up to the end of its output, and leaves a block after a
    call once an EOS there has no mask before it in that block. So the
    sampler's calls on later blocks, or after that point, are not counted
    (it makes some when a mask is left before the EOS), and a block whose
    seed is the EOS counts one call, which the sampler does not make.

    Args:
        block_inputs: For each block call of the sampler, in order, the
            generated tokens it was given, ``[N]``.
        generated: The number of generated tokens in the routine's output.
        block_length: Positions per block.
        eos: The EOS ids.
        mask: The mask token.
    """
    calls = [0] * -(-generated // block_length)
    for tokens in block_inputs:
        index = len(tokens) // block_length - 1
        if index >= len(calls):
            break
        block = tokens[-block_length:]
        decides = _first(block, (*eos, mask))
        ended = decides is not None and int(block[decides]) != mask
        if calls[index] == 0 or not ended:
            calls[index] += 1
    if block_length > 1:
        calls[-1] = max(calls[-1], 1)
    return sum(calls) + len(calls)


class NemotronLabsDiffusionModel(
    NemotronDiffusionNetworkCall,
    DiffusionNetwork,
    Ministral3PreTrainedModel,
    GenerationMixin,
):
    """The Nemotron-Labs-Diffusion network with the publishers' parameter
    names and configuration (:class:`NemotronLabsDiffusionConfig`,
    ``model_type`` ``"nemotron_labs_diffusion"``).

    The published checkpoint is read with ``from_pretrained`` as it is, and
    ``save_pretrained`` writes the same names. The call and its options are
    those of :class:`~dlmkit.models.NemotronDiffusionModel`: the network is
    not conditioned on time (``timestep`` is accepted and not read); it takes
    a structured attention mask, position ids and, under the rotary
    embeddings ``"default"`` and ``"yarn"``, the cache of a clean prefix. As
    there, a causal structure sets the configuration's ``is_causal`` for the
    duration of the call, so the network and its configuration object must
    not be used by another call meanwhile.

    With ``config.tie_word_embeddings`` (False by default),
    ``diffusion_head`` and ``encoder.embed_tokens`` are built with one
    tensor. Loading follows transformers: a checkpoint that holds
    both tensors with different values keeps them separate, with a warning,
    although the flag is set.

    The network refuses, when it is built, a configuration that
    :meth:`NemotronLabsDiffusionConfig.check` refuses (one changed after it
    was built).

    :meth:`generate` is the publishers' generation call; any other sampling
    is a sampler's, on a method bound to the model. As the publishers' class,
    this one inherits transformers' ``GenerationMixin``, so transformers
    gives it a ``generation_config``, reads that from a checkpoint's
    ``generation_config.json`` and saves it there. :meth:`generate` reads
    nothing of it. The mixin's other methods are for transformers' own
    autoregressive generation, which this model does not support.
    """

    config_class = NemotronLabsDiffusionConfig
    base_model_prefix = "encoder"
    _tied_weights_keys = {  # noqa: RUF012 - transformers reads and replaces it
        "diffusion_head.weight": "encoder.embed_tokens.weight"
    }

    # The initialisation of the published network's family, not
    # DiffusionNetwork's rule of the layers' reset_parameters.
    _init_weights = Ministral3PreTrainedModel._init_weights

    reads_time = False

    def __init__(self, config: NemotronLabsDiffusionConfig) -> None:
        # The configuration may have been changed since it was built (by
        # from_pretrained's keyword arguments, among others): refuse a state
        # its arguments would be refused in.
        config.check()
        super().__init__(config)
        self.vocab_size = config.vocab_size
        self.encoder = Ministral3Model(config)
        self.diffusion_head = nn.Linear(
            config.hidden_size, config.vocab_size, bias=False
        )
        self.post_init()

    def _backbone_module(self) -> Ministral3Model:
        return self.encoder

    def _output_layer(self) -> nn.Linear:
        return self.diffusion_head

    # transformers looks for the embeddings under its own names (``model``
    # and ``lm_head``), so they are given here.
    def get_input_embeddings(self) -> nn.Module:
        return self.encoder.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.encoder.set_input_embeddings(value)

    def get_output_embeddings(self) -> nn.Module:
        return self.diffusion_head

    def set_output_embeddings(self, new_embeddings: nn.Linear) -> None:
        self.diffusion_head = new_embeddings

    # The call is shared with NemotronDiffusionModel; it is stated on this
    # class, which declares the capabilities for its own forward.
    capabilities = NemotronDiffusionNetworkCall.capabilities
    forward = NemotronDiffusionNetworkCall.forward

    def generate(
        self,
        prompt_ids: Tensor,
        max_new_tokens: int,
        block_length: int,
        threshold: float | None = None,
        causal_context: bool = True,
        temperature: float = 0.0,
        eos_token_id: int | Sequence[int] | None = None,
        max_thinking_tokens: int | None = None,
        end_think_token_id: int | None = None,
    ) -> tuple[Tensor, int]:
        """Generate from one prompt, with the arguments and the return value
        of the publishers' ``generate``.

        It runs :class:`~dlmkit.samplers.NemotronDiffusionSampler` with its
        cache on ``nemotron_diffusion_method`` bound to this model, and gives
        the sampler's output the routine's form. The defaults are the
        routine's (no threshold, temperature 0, the configuration's EOS), not
        the values of the model card's example (``block_length=32,
        threshold=0.9``). The routine always runs on a cache, so
        ``use_cache`` of the model's configuration and of its generation
        configuration has no effect.

        For one row, and as long as both make the same choices, the ids and
        the count are those of the routine as described in words: this was
        compared with a reference written from that description, not with the
        publishers' code. When a mask token is left before the EOS (a mask
        token chosen again and again at a position), the routine stops after
        the EOS's block and returns the mask token among the ids; so does this
        method, but the sampler has then run on to the full length, so more
        calls were made than ``nfe`` tells, and above temperature 0 more
        numbers were drawn.

        Every draw comes from torch's default generator, in the routine's
        order (``torch.manual_seed`` fixes the output). The generator's
        state afterwards is not guaranteed to be the routine's: above
        temperature 0 the routine also draws after its last block, and the
        sampler may have run on as above. At temperature 0 nothing is drawn.

        The model runs in eval mode without gradients. Its modules' modes are
        restored after the run, and after an error raised while the model
        computes; an error raised while the modes are being switched can
        leave some of them switched.

        Not reproduced, and refused: several rows (the routine ends the block
        of every row when one row's ends, the sampler does not),
        ``causal_context=False`` and the thinking budget. Use
        ``sampler.sample`` for batches and other samplings. The sampler's own
        checks apply too: a prompt that holds the mask token, or a length
        above ``max_position_embeddings``, is refused.

        Args:
            prompt_ids: ``[1, P]``, the prompt, without padding.
            max_new_tokens: The most tokens to generate, a positive multiple
                of ``block_length``.
            block_length: Positions per block, and the most calls on a block.
            threshold: The confidence below which a call's reveals after its
                first are dropped; ``None`` reveals by count.
            causal_context: Only True.
            temperature: The temperature of the draws, 0 for the argmax.
            eos_token_id: The end-of-sequence id; ``None`` for the
                configuration's (2 in the published Base models, 11 in the
                Instruct ones). Several ids may be given, any of which ends
                the output. Without one in the configuration either, the
                output has the full length.
            max_thinking_tokens: Only ``None``.
            end_think_token_id: Only ``None``.

        Returns:
            ``(ids, nfe)``: the prompt and the generated tokens, ``[1, N]``,
            cut one past the first EOS among the generated ones, and the
            number of calls as the routine counts them (the calls on the
            blocks and one after each block, not the call on the prompt).

        Raises:
            NotImplementedError: For what is not reproduced (see above).
            ValueError: If ``max_new_tokens`` is not a positive multiple of
                ``block_length``, or as ``sampler.sample``.
            TypeError: As ``sampler.sample``.
            IncompatibleComponentsError: If the rotary embedding does not
                allow the cache.
        """
        # Imported here: dlmkit.methods imports dlmkit.models, which imports this
        # module.
        from dlmkit.methods import nemotron_diffusion_method

        refused = {
            "causal_context=False": not causal_context,
            "max_thinking_tokens": max_thinking_tokens is not None,
            "end_think_token_id": end_think_token_id is not None,
        }
        for name, given in refused.items():
            if given:
                raise NotImplementedError(
                    f"generate does not reproduce {name} of the publishers' "
                    "routine; for another sampling, use sampler.sample(...) on a "
                    "method bound to the model"
                )
        if (
            isinstance(prompt_ids, Tensor)
            and prompt_ids.dim() == 2
            and prompt_ids.shape[0] > 1
        ):
            raise NotImplementedError(
                "generate reproduces the publishers' routine for one row, got "
                f"{prompt_ids.shape[0]}; for a batch, use sampler.sample(...) with "
                "NemotronDiffusionSampler on a method bound to the model"
            )
        block_length = positive_int("block_length", block_length)
        max_new_tokens = positive_int("max_new_tokens", max_new_tokens)
        if max_new_tokens % block_length != 0:
            raise ValueError(
                f"max_new_tokens {max_new_tokens} must be a multiple of block_length "
                f"{block_length}"
            )
        if eos_token_id is None:
            eos_token_id = self.config.eos_token_id
        eos = () if eos_token_id is None else eos_ids(eos_token_id)
        mask = self.config.mask_token_id
        sampler = NemotronDiffusionSampler(
            block_length,
            threshold=threshold,
            temperature=temperature,
            eos_token_id=eos or None,
            # Written after the row's end, which is cut off below.
            pad_token_id=eos[0] if eos else None,
            use_cache=True,
        )
        bound = nemotron_diffusion_method(mask_token_id=mask).bind(self)
        prompt = prompt_ids.shape[-1] if isinstance(prompt_ids, Tensor) else 0
        # The count of the routine needs the tokens each block call was given:
        # the sampler's own count does not tell a seed that is the EOS from an
        # EOS revealed at the block's first position. With the cache, the
        # block calls are those that commit nothing.
        block_inputs: list[Tensor] = []
        predict = bound.predict

        def recorded(
            state: DiffusionState,
            *,
            cache: DynamicCache | None = None,
            commit_until: int | None = None,
        ) -> Prediction:
            if commit_until is None:
                block_inputs.append(state.x[0, prompt:])
            return predict(state, cache=cache, commit_until=commit_until)

        vars(bound)["predict"] = recorded
        try:
            ids = sampler.sample(
                bound, prompt_ids=prompt_ids, seq_len=prompt + max_new_tokens
            ).tokens
        finally:
            del vars(bound)["predict"]
        end = _first(ids[0, prompt:], eos) if eos else None
        if end is not None:
            ids = ids[:, : prompt + end + 1]
        generated = ids.shape[1] - prompt
        return ids, _routine_nfe(block_inputs, generated, block_length, eos, mask)
