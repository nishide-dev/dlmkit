"""The LLaDA network under the publishers' parameter names (private).

Written from the description of the published network's behaviour (Nie et
al., 2025, and the published checkpoint's names and shapes), with
transformers' building blocks for the normalisation and the feed-forward
layer. No code of the publishers is copied (``docs/licensing.md``). The
modules are named as in the published checkpoint, so that the checkpoint is
read and written without a renaming: ``model.transformer.wte``,
``model.transformer.blocks.N.{attn_norm, q_proj, k_proj, v_proj, attn_out,
ff_norm, ff_proj, up_proj, ff_out}``, ``model.transformer.ln_f`` and
``model.transformer.ff_out``.

What the port reproduces of the published network, because its logits depend
on it bit for bit in bfloat16:

- the rotary embedding's sine and cosine table is computed once in float32 on
  the CPU, for ``max_position_embeddings`` positions, and moved to the
  activations' device (CPU and CUDA give different last bits for sin and cos);
- queries and keys are rotated in float32 and returned to their dtype
  (``rope_full_precision``);
- key padding enters the attention as an additive float32 bias (zero for
  valid keys, float32's lowest value for padded ones), which each layer casts
  to the activations' dtype and clamps to that dtype's lowest finite value;
  without padding no mask is passed;
- with ``exact_attention_kernel`` (the default), the attention calls do not
  use torch's memory-efficient backend. The published network disables it
  for the whole process when it is built; the port sets torch's process-wide
  backend flags with ``torch.nn.attention.sdpa_kernel`` for the duration of
  each attention call and restores them afterwards. Other threads of the
  process see the restricted setting during the call, so with the option on
  the model must not run concurrently with other attention calls in the same
  process. With the option off, the flags are never touched.

Beyond the published network's call, the port takes a structured attention
mask and position ids (the capabilities ``"attention_structure"`` and
``"position_ids"``). The published weights were not trained with structured
masks or explicit position ids. Their behaviour and output quality under these
inputs have not been validated; training may be needed for a particular use.
The port handles them as follows:

- a structured mask ``[B, 1, L, L]`` (True where the query may attend to the
  key) enters the attention as a float32 bias of the same form as the
  padding bias (zero where allowed, float32's lowest value elsewhere), cast
  and clamped by each layer in the same way;
- position ids select the rows of the rotary table at those positions, so
  the ids ``0 .. L - 1`` give the default call bit for bit; for ids beyond
  the table or below 0, a table is computed in the same way for that call
  only, and not kept.

The port also takes the cache of a clean prefix (the capability
``"prefix_cache"``): with a transformers ``DynamicCache`` holding the rotated
keys and the values of ``p`` earlier positions in every layer, the call on
the next ``q`` positions appends theirs (``cache.update``, before the keys
and values are shared among the query heads) and attends to all ``p + q``;
the mask is then ``[B, 1, q, p + q]`` (the same float32 bias as above) or
``[B, p + q]``, and the positions default to ``p .. p + q - 1``. Every other
part of the computation is per position, and the rotary frequencies depend
on ``rope_theta`` alone, so this gives the rows of the call on all ``p + q``
positions in every configuration. The published weights were trained with
bidirectional attention, under which the cached positions would see later
ones: :meth:`BoundMethod.predict <dlmkit.methods.BoundMethod.predict>`, the
``predict`` of a method bound to the network, refuses such a call on a
non-empty cache. A direct call of the network does not check this.
Declaring the capability is a statement about the exactness of the cached
call under a structure whose prefix does not look forward, not about what
the published weights produce under such a structure.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers import Cache, PreTrainedModel
from transformers.activations import ACT2FN
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.models.llama.modeling_llama import LlamaRMSNorm

from dlmkit.models._generate import DiffusionGenerateOutput, generate_with_defaults
from dlmkit.models._layers import checked_position_ids, network_mask
from dlmkit.models._network import (
    DiffusionModelOutput,
    DiffusionPreTrainedModel,
    SDPAAttention,
    check_inputs,
)
from dlmkit.models._prefix_cache import (
    network_prefix_length,
    refuse_checkpointed_cache,
)
from dlmkit.models.llada.configuration_llada import LLaDAConfig

if TYPE_CHECKING:
    from dlmkit.methods import DiffusionMethod
    from dlmkit.samplers import LLaDASampler


def _rotate_half(x: Tensor) -> Tensor:
    """``(-x2, x1)`` for the halves ``x1, x2`` of the last dimension."""
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


class LLaDARotary:
    """The rotary table of a LLaDA network (a mixin of the network class).

    The network sets ``self._rotary = {}`` in its ``__init__``; the table is
    built on first use and kept there (not a buffer: it is computed on the
    CPU, whatever device the network is built or loaded on).
    """

    # The network's configuration: LLaDA's fields under transformers' names
    # (hidden_size, num_attention_heads, rope_theta, max_position_embeddings),
    # directly or through its attribute map.
    config: Any
    _rotary: dict[Any, tuple[Tensor, Tensor]]

    def _cpu_rotary(self, start: int, stop: int) -> tuple[Tensor, Tensor]:
        """The rotary sine and cosine ``[1, 1, stop - start, head_dim]`` of the
        positions ``start .. stop - 1``, computed in float32 on the CPU."""
        dim = self.config.hidden_size // self.config.num_attention_heads
        with torch.autocast("cpu", enabled=False):
            exponents = torch.arange(0, dim, 2, dtype=torch.float) / dim
            inv_freq = 1.0 / (self.config.rope_theta**exponents)
            positions = torch.arange(start, stop, dtype=torch.float)
            angles = torch.outer(positions, inv_freq)
            angles = torch.cat((angles, angles), dim=-1)
            return angles.sin()[None, None], angles.cos()[None, None]

    def rotary_table(self, length: int, device: torch.device) -> tuple[Tensor, Tensor]:
        """The rotary sine and cosine ``[1, 1, length, head_dim]`` in float32,
        on ``device``, computed on the CPU for at least
        ``max_position_embeddings`` positions."""
        size = max(length, self.config.max_position_embeddings)
        table = self._rotary.get(("cpu", size))
        if table is None:
            table = self._cpu_rotary(0, size)
            self._rotary[("cpu", size)] = table
        key = (device, size)
        if key not in self._rotary:
            self._rotary[key] = (table[0].to(device), table[1].to(device))
        sin, cos = self._rotary[key]
        return sin[:, :, :length], cos[:, :, :length]

    def rotary_at(
        self, position_ids: Tensor, device: torch.device
    ) -> tuple[Tensor, Tensor]:
        """The rotary sine and cosine ``[B, 1, L, head_dim]`` in float32, on
        ``device``, at the positions ``position_ids`` ``[B, L]``.

        Positions within ``0 .. max_position_embeddings - 1`` take the rows of
        the cached default table (:meth:`rotary_table`), so the positions
        ``0 .. L - 1`` give its values bit for bit. Otherwise a table is
        computed for this call only, and not kept: from position 0 up to the
        largest position (the table the default call of that length builds,
        row for row), or, with a negative position, from the lowest one.
        """
        index = position_ids.to(device=device, dtype=torch.long)
        low, high = int(index.min()), int(index.max()) + 1
        if low >= 0 and high <= self.config.max_position_embeddings:
            sin, cos = self.rotary_table(high, device)
        else:
            start = min(low, 0)
            sin, cos = self._cpu_rotary(start, high)
            sin, cos = sin.to(device), cos.to(device)
            index = index - start
        return sin[0, 0][index].unsqueeze(1), cos[0, 0][index].unsqueeze(1)


class LLaDABlock(GradientCheckpointingLayer):
    """A pre-norm block under the publishers' names: bidirectional attention
    with rotary embeddings and a SwiGLU feed-forward layer, each after an RMS
    normalisation and added to the residual stream; no biases."""

    def __init__(self, config: LLaDAConfig) -> None:
        super().__init__()
        width = config.d_model
        self.num_heads = config.n_heads
        self.num_key_value_heads = config.n_kv_heads
        self.head_dim = width // config.n_heads
        self.full_precision = config.rope_full_precision
        self.attn_norm = LlamaRMSNorm(width, eps=config.rms_norm_eps)
        self.q_proj = nn.Linear(width, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(
            width, self.num_key_value_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            width, self.num_key_value_heads * self.head_dim, bias=False
        )
        self.attn_out = nn.Linear(self.num_heads * self.head_dim, width, bias=False)
        self.ff_norm = LlamaRMSNorm(width, eps=config.rms_norm_eps)
        self.ff_proj = nn.Linear(width, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(width, config.intermediate_size, bias=False)
        self.ff_out = nn.Linear(config.intermediate_size, width, bias=False)
        self.act_fn = ACT2FN["silu"]
        # Every backend but the memory-efficient one (and the ERROR value).
        self.backends: list[SDPBackend] | None = (
            [
                backend
                for name, backend in SDPBackend.__members__.items()
                if name not in ("ERROR", "EFFICIENT_ATTENTION")
            ]
            if config.exact_attention_kernel
            else None
        )

    def rotate(self, x: Tensor, sin: Tensor, cos: Tensor) -> Tensor:
        """``x`` rotated by the table, in float32 with ``full_precision``,
        else in ``x``'s dtype; returned in ``x``'s dtype."""
        work = x.float() if self.full_precision else x
        with torch.autocast(x.device.type, enabled=False):
            # x cos + rotate_half(x) sin, in the working dtype.
            rotated = work * cos.to(work.dtype) + _rotate_half(work) * sin.to(
                work.dtype
            )
        return rotated.to(x.dtype)

    def attention(
        self,
        hidden: Tensor,
        sin: Tensor,
        cos: Tensor,
        bias: Tensor | None,
        cache: Cache | None,
        layer_index: int,
    ) -> Tensor:
        """The attention of the normalised ``hidden``, projected out."""
        batch, length, width = hidden.shape
        q = self.q_proj(hidden).view(batch, length, self.num_heads, self.head_dim)
        k = self.k_proj(hidden).view(
            batch, length, self.num_key_value_heads, self.head_dim
        )
        v = self.v_proj(hidden).view(
            batch, length, self.num_key_value_heads, self.head_dim
        )
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        q, k = self.rotate(q, sin, cos), self.rotate(k, sin, cos)
        if cache is not None:
            # The cached positions' keys (rotated at their positions) and
            # values come first, then this call's; each key head once.
            k, v = cache.update(k, v, layer_index)
        if bias is not None and bias.dtype != k.dtype:
            # float32's lowest value overflows to -inf in a narrower dtype;
            # the bias is clamped to that dtype's lowest finite value instead.
            bias = bias.to(k.dtype).clamp(min=torch.finfo(k.dtype).min)
        if self.num_key_value_heads != self.num_heads:
            repeats = self.num_heads // self.num_key_value_heads
            k = k.repeat_interleave(repeats, dim=1, output_size=self.num_heads)
            v = v.repeat_interleave(repeats, dim=1, output_size=self.num_heads)
        if self.backends is None:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        else:
            # Process-wide flags, set for this call and restored after it.
            with sdpa_kernel(self.backends):
                out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        out = out.transpose(1, 2).contiguous().view(batch, length, width)
        return self.attn_out(out)

    def forward(
        self,
        hidden: Tensor,
        sin: Tensor,
        cos: Tensor,
        bias: Tensor | None,
        *,
        cache: Cache | None = None,
        layer_index: int = 0,
    ) -> Tensor:
        hidden = hidden + self.attention(
            self.attn_norm(hidden), sin, cos, bias, cache, layer_index
        )
        x = self.ff_norm(hidden)
        return hidden + self.ff_out(self.act_fn(self.ff_proj(x)) * self.up_proj(x))


class LLaDATransformer(nn.Module):
    """The embedding, the blocks, the final normalisation and the output
    layer (a container without a forward of its own)."""

    def __init__(self, config: LLaDAConfig) -> None:
        super().__init__()
        vocab = config.network_vocab_size
        # Typed as a module: resizing the vocabulary may replace it.
        self.wte: nn.Module = nn.Embedding(vocab, config.d_model)
        self.blocks = nn.ModuleList(LLaDABlock(config) for _ in range(config.n_layers))
        self.ln_f = LlamaRMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.ff_out: nn.Module = nn.Linear(config.d_model, vocab, bias=False)


class LLaDAContainer(nn.Module):
    """The ``model`` of :class:`LLaDAModelLM`, holding ``transformer``."""

    def __init__(self, config: LLaDAConfig) -> None:
        super().__init__()
        self.transformer = LLaDATransformer(config)


def _attention_bias(mask: Tensor | None) -> Tensor | None:
    """The float32 attention bias of a checked mask: 0 where attention is
    allowed and float32's lowest value elsewhere, for a structure
    ``[B, 1, L, K]`` as given or a key mask ``[B, K]`` as ``[B, 1, 1, K]``;
    ``None`` without a mask or when every key is valid."""
    if mask is None or not (mask.dim() == 4 or not bool(mask.all())):
        return None
    allowed = mask if mask.dim() == 4 else mask[:, None, None, :]
    lowest = torch.finfo(torch.float32).min
    return torch.where(
        allowed,
        torch.zeros((), dtype=torch.float32, device=mask.device),
        torch.full((), lowest, dtype=torch.float32, device=mask.device),
    )


class LLaDAModelLM(SDPAAttention, LLaDARotary, DiffusionPreTrainedModel):
    """The LLaDA network with the publishers' parameter names and
    configuration (:class:`LLaDAConfig`, ``model_type`` ``"llada"``).

    The published checkpoint is read with ``from_pretrained`` as it is, and
    ``save_pretrained`` writes the same names. The network is not
    conditioned on time (``timestep`` is accepted and not read); it takes a
    structured attention mask, position ids and the cache of a clean prefix;
    attention is computed with ``scaled_dot_product_attention`` only.
    Gradient checkpointing is supported.

    With ``exact_attention_kernel`` (the default), each attention call
    excludes torch's memory-efficient backend, as the published network
    does: it sets torch's process-wide backend flags with
    ``torch.nn.attention.sdpa_kernel`` for the duration of the call and
    restores them afterwards. Other threads of the process see the
    restricted setting during the call, so with the option on the model must
    not run concurrently with other attention calls in the same process.

    The network refuses, when it is built, a configuration that
    :meth:`LLaDAConfig.check` refuses (one changed after it was built).

    The class declares its default method and sampler
    (:meth:`default_method`, :meth:`default_sampler`), which
    :meth:`generate`, the samplers and the evaluation use. ``generate`` is
    LLaDA's own generation, not transformers': ``can_generate()`` is false, and
    no generation configuration is read or saved.
    """

    config_class = LLaDAConfig
    config: LLaDAConfig
    base_model_prefix = "model"
    _no_split_modules = ["LLaDABlock"]  # noqa: RUF012 - transformers reads and replaces it
    # Tied only with config.tie_word_embeddings, which the configuration
    # refuses (False in every published checkpoint).
    _tied_weights_keys = {  # noqa: RUF012 - transformers reads and replaces it
        "model.transformer.ff_out.weight": "model.transformer.wte.weight"
    }
    supports_gradient_checkpointing = True

    # The initialisation of transformers' models, not DiffusionPreTrainedModel's rule
    # of the layers' reset_parameters.
    _init_weights = PreTrainedModel._init_weights

    reads_time = False
    # The time is not read, so a time per position is accepted
    # (and ignored); structured masks, position ids and the cache of a clean
    # prefix are taken.
    capabilities: tuple[str, ...] = (
        "attention_structure",
        "position_ids",
        "positionwise_time",
        "prefix_cache",
    )

    def __init__(self, config: LLaDAConfig) -> None:
        # The configuration may have been changed since it was built (by
        # from_pretrained's keyword arguments, among others): refuse a state
        # its arguments would be refused in.
        config.check()
        super().__init__(config)
        self.vocab_size = config.network_vocab_size
        self.model = LLaDAContainer(config)
        # The rotary table, built on first use (LLaDARotary).
        self._rotary: dict[Any, tuple[Tensor, Tensor]] = {}
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.model.transformer.wte

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.model.transformer.wte = value

    def get_output_embeddings(self) -> nn.Module:
        return self.model.transformer.ff_out

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        self.model.transformer.ff_out = new_embeddings

    def default_method(self) -> "DiffusionMethod":
        """:func:`~dlmkit.methods.llada_method` with the mask token of this
        model's configuration: what :meth:`generate`, DLMKit's samplers and
        evaluation use without ``method=``. The class gives it; the checkpoint
        is not asked how it was trained."""
        from dlmkit.methods import llada_method

        return llada_method(mask_token_id=self.config.mask_token_id)

    def default_sampler(
        self,
        *,
        steps: int | None = None,
        block_length: int | None = None,
        temperature: float | None = None,
        remasking: str | None = None,
        cfg_scale: float | None = None,
        confidence_eos_token_id: int | Sequence[int] | None = None,
    ) -> "LLaDASampler":
        """:func:`~dlmkit.methods.llada_sampler`, with the settings of
        :meth:`generate` that are given in the place of its own: what
        ``generate`` uses, and what evaluation uses without ``sampler=``."""
        from dlmkit.methods import llada_sampler
        from dlmkit.samplers import LLaDASampler

        preset = llada_sampler()
        given = {
            "num_steps": steps,
            "block_length": block_length,
            "temperature": temperature,
            "remasking": remasking,
            "cfg_scale": cfg_scale,
            "confidence_eos_token_id": confidence_eos_token_id,
        }
        settings: dict[str, Any] = {
            name: getattr(preset, name) if value is None else value
            for name, value in given.items()
        }
        return LLaDASampler(**settings)

    def generate(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        *,
        max_new_tokens: int = 128,
        generator: torch.Generator | None = None,
        return_dict_in_generate: bool = False,
        steps: int | None = None,
        block_length: int | None = None,
        temperature: float | None = None,
        remasking: str | None = None,
        cfg_scale: float | None = None,
        confidence_eos_token_id: int | Sequence[int] | None = None,
    ) -> Tensor | DiffusionGenerateOutput:
        """Generate ``max_new_tokens`` tokens after each prompt, with
        :meth:`default_method` and :meth:`default_sampler`: the result is that
        of ``sampler.sample(model, ...)`` with these two. For another method or
        sampler, call the sampler.

        A setting left at ``None`` has the value of
        :func:`~dlmkit.methods.llada_sampler`. Every row has the full length:
        the generation does not stop at an end-of-sequence token, and the
        tokens after one are returned. This is not transformers' ``generate``:
        its other arguments (``generation_config``, ``eos_token_id``,
        ``logits_processor``, ``streamer``, ...) are a ``TypeError``.

        Args:
            input_ids: The prompts, ``[B, P]``.
            attention_mask: ``[B, P]``, False (or 0) at padding. Prompts of
                different lengths are padded on the left.
            max_new_tokens: How many positions to generate in every row. The
                default, 128, is that of LLaDA's own routine (its
                ``gen_length``).
            generator: The generator every random number is drawn from, on the
                model's device; ``None`` draws from torch's default one.
            return_dict_in_generate: Return the counts beside the tokens.
            steps: The number of steps over the whole generation
                (``num_steps`` of :class:`~dlmkit.samplers.LLaDASampler`): a
                whole number per block.
            block_length: The length of the blocks that are filled in order;
                ``max_new_tokens`` is a whole number of them. By default, one
                block.
            temperature: The temperature of the Gumbel noise; 0 takes the
                argmax.
            remasking: What a step reveals by: ``"low_confidence"`` or
                ``"random"``.
            cfg_scale: The scale of classifier-free guidance; 0 is without.
            confidence_eos_token_id: As in
                :class:`~dlmkit.samplers.LLaDASampler`. It does not stop the
                generation.

        Returns:
            The prompts and the generated tokens, ``[B, P + max_new_tokens]``;
            with ``return_dict_in_generate``, a ``ModelOutput`` with them as
            ``sequences``, the number of model calls ``nfe``, ``num_masked``
            per row, and ``lengths``, which is ``None``.

        Raises:
            TypeError: If the class of the model overrides ``forward`` without
                declaring the defaults again, or declares none.
            TypeError, ValueError: For invalid arguments, as
                :class:`~dlmkit.samplers.LLaDASampler` and its ``sample``; all
                before any random draw or model call.
        """
        return generate_with_defaults(
            self,
            input_ids,
            attention_mask,
            max_new_tokens=max_new_tokens,
            generator=generator,
            return_dict_in_generate=return_dict_in_generate,
            settings={
                "steps": steps,
                "block_length": block_length,
                "temperature": temperature,
                "remasking": remasking,
                "cfg_scale": cfg_scale,
                "confidence_eos_token_id": confidence_eos_token_id,
            },
        )

    def forward(
        self,
        input_ids: Tensor | None = None,
        timestep: Tensor | None = None,
        attention_mask: Tensor | None = None,
        *,
        latents: Tensor | None = None,
        position_ids: Tensor | None = None,
        cache: Cache | None = None,
    ) -> DiffusionModelOutput:
        """Logits ``[B, L, V]`` for the tokens ``input_ids`` ``[B, L]``.

        Args:
            input_ids: The tokens.
            timestep: Not read (the network has no time input).
            attention_mask: Either a padding mask ``[B, L]``, true (or 1) at
                valid positions, whose padded keys are not attended to; or a
                structured mask ``[B, 1, L, L]``, true (or 1) where the query
                may attend to the key, applied as given. Every query must
                allow at least one key: :meth:`BoundMethod.predict
                <dlmkit.methods.BoundMethod.predict>` builds the mask from
                the state's structure and validity mask and adds each
                query's own key; in a direct call, the output of a row
                that allows none is unspecified (it is not refused). A
                ``[B, L]`` mask is converted to booleans without a check of
                its shape or values; a mask of another number of dimensions
                is checked as a structured one.
            latents: Not accepted (the network reads tokens).
            position_ids: The positions to encode, ``[B, L]`` or ``[1, L]``
                integers; ``None`` is ``0 .. L - 1`` (also with padding;
                ``p .. p + L - 1`` after ``p`` cached positions).
                With a position beyond ``max_position_embeddings - 1`` or
                below 0, the call computes a rotary table spanning from the
                smaller of zero and the lowest position through the largest
                position, so its time and temporary memory grow with that
                span, not with the sequence length.
            cache: A transformers ``DynamicCache`` holding the keys and
                values of ``p`` earlier positions in every layer (one per
                layer when ``p > 0``; an empty one to start). Each layer
                appends those of the ``L`` positions given and attends to all
                ``p + L``; the mask is then ``[B, p + L]`` or ``[B, 1, L, p +
                L]``, checked. The cache keeps what was appended
                (:meth:`BoundMethod.predict
                <dlmkit.methods.BoundMethod.predict>` cuts it back).

        Raises:
            ValueError: If ``latents`` is given, ``input_ids`` is missing, or
                a mask that is not 2-dimensional is not ``[B, 1, L, L]`` or
                holds other values than 0 and 1, or the position ids have
                another shape or dtype; or, with a ``cache``, the mask is not
                ``[B, p + L]`` or ``[B, 1, L, p + L]``, or the cache holds
                positions in another number of layers than the network's, or
                in layers of different lengths.
            TypeError: If ``cache`` is not a ``DynamicCache``.
            IncompatibleComponentsError: If a ``cache`` is given in training
                mode with gradients enabled while gradient checkpointing is
                on: transformers would run the checkpointed layers without
                it.
        """
        del timestep
        tokens = check_inputs(self, input_ids, latents)
        transformer = self.model.transformer
        batch, length = tokens.shape
        if cache is None:
            mask = network_mask(attention_mask, tokens.shape)
            positions = checked_position_ids(position_ids, tokens.shape)
            hidden = transformer.wte(tokens)
            if positions is None:
                sin, cos = self.rotary_table(length, hidden.device)
            else:
                sin, cos = self.rotary_at(positions, hidden.device)
            bias = _attention_bias(mask)
            for block in transformer.blocks:
                hidden = block(hidden, sin, cos, bias)
            return DiffusionModelOutput(
                logits=transformer.ff_out(transformer.ln_f(hidden))
            )
        past = network_prefix_length(cache, self.config.n_layers, type(self).__name__)
        refuse_checkpointed_cache(self)
        mask = network_mask(attention_mask, tokens.shape, past)
        positions = checked_position_ids(position_ids, tokens.shape)
        if positions is None:
            positions = torch.arange(past, past + length, device=tokens.device)
            positions = positions[None].expand(batch, length)
        hidden = transformer.wte(tokens)
        sin, cos = self.rotary_at(positions, hidden.device)
        bias = _attention_bias(mask)
        for index, block in enumerate(transformer.blocks):
            hidden = block(hidden, sin, cos, bias, cache=cache, layer_index=index)
        return DiffusionModelOutput(logits=transformer.ff_out(transformer.ln_f(hidden)))
