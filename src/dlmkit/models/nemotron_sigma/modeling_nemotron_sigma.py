"""The Nemotron-Labs-Sigma network (NVIDIA, 2026, "Large Language Continuous
Diffusion Models", arXiv:2610.02665; ``nvidia/Nemotron-Labs-Sigma-*``) under
the publisher's parameter names (private).

The modules are named as in the published checkpoints, so that a checkpoint is
read and written without a renaming: the backbone ``encoder`` (transformers'
``Ministral3Model``, whose inner names are the publisher's already), the output
layer ``diffusion_head``, ``replaid_{input, selfcond, gamma}_linear``,
``replaid_embedding_matrix.matrix`` and ``gamma_bounds.endpoint_values``. Only
the names are the publisher's; the code is DLMKit's own.

Nemotron-Labs-Sigma denoises, block by block, a Gaussian state in a
low-dimensional continuous space of token embeddings (``E`` = 16 wide),
with a Ministral 3 backbone that reads the clean tokens before the block
through a cache of their keys and values. The port holds transformers' own
``Ministral3Model`` (run with ``config.is_causal = False``) and
writes the layers around it: the projections of the noisy state, of the
self-conditioning input and of the noise level into the backbone, the
output layer and the output prior, and the two tensors the
publisher stores beside the network, the embedding table ``E``
(``replaid_embedding_matrix.matrix``, ``[V, E]``) and the learned ends of
the noise level (``gamma_bounds.endpoint_values``). No code of the
publisher is copied (``docs/licensing.md``); the computation below is
written from its description, with the publisher's order of operations and
casts.

Inputs. Each position is either clean (time 0) or noisy (a positive time):

- a clean position reads its token, ``clean_tokens``, through the
  backbone's token embedding; its state, log-SNR and self-conditioning
  input are not read;
- a noisy position reads its state ``z`` (``latents``, ``[B, L, E]``), its
  log signal-to-noise ratio ``log_snr = -gamma`` and its self-conditioning
  input; its token is not read.

The network chooses per position: the values at the positions where a field
has no meaning are first replaced (the token by 0, the noise level and the
state by 0, the self-conditioning input by 0), so that nothing computed
there depends on them (NaN, infinities and ids out of range included), and
the result of each kind of position is then taken with ``torch.where``. A
call whose positions are all of one kind (every call of the publisher's
generation) computes exactly the publisher's values; the ``where`` returns
them unchanged.

The input of a noisy position, with ``gamma = -log_snr`` in float64 (a
``log_snr`` of another dtype is made float64 first, which is exact):

- ``alpha^2 = sigmoid(-gamma)``, ``sigma^2 = sigmoid(gamma)``,
  ``alpha = sqrt(alpha^2)``, all float64;
- ``x = z / sqrt(alpha^2 / E + sigma^2)``, divided in the dtype of ``z``
  promoted with float64, then made float32;
- ``h = x W_in^T``, with the float32 copy of ``replaid_input_linear``'s
  weight;
- with a self-conditioning estimate ``s`` at the position: ``h = h + (4 s)
  W_sc^T``, ``s`` made float32 and multiplied by ``sqrt(E) = 4`` in
  float32, the float32 copy of ``replaid_selfcond_linear``'s weight;
- ``h = h + f(gamma) W_gamma^T``, with ``f(gamma)`` the 64 features
  ``[sin(gamma w), cos(gamma w)]`` of the float32 ``gamma`` at the 32
  frequencies ``w = exp(linspace(-5, 5, 32))`` (float32), and the float32
  copy of ``replaid_gamma_linear``'s weight;
- ``h`` is given the dtype of the output layer's weight.

Self-conditioning. ``self_condition`` (``[B, L, E]``) holds the previous
estimate of the clean embedding at each position. A position whose values
are all ``-inf`` has no estimate, and the projection is not added there (as
the publisher's first step of each block, which passes no estimate);
``None`` is the same as no estimate anywhere. At a noisy position the
values must be all ``-inf`` or all finite (``ValueError`` otherwise); at a
clean position they are not read. The projection is computed only when some
noisy position has an estimate, and added only there.

Output. Logits ``[B, L, V]`` in float32 at every position: the output layer of
the backbone's last hidden state, made float32; at a noisy position plus the
output prior ``((alpha / sigma^2) z) E_n^T``, with ``alpha / sigma^2``
divided in float64 and made float32, ``z`` made float32, and ``E_n`` the
table normalised as :meth:`NemotronLabsSigmaModel.normalized_embedding_matrix`
gives it. A clean position's logits are the output layer's alone (the publisher
does not compute them).

Attention. The backbone's attention is a function registered with
transformers (``ATTENTION_IMPLEMENTATION``), the one implementation the
network takes. SDPA is called without grouped heads: each query head gets
its own copy of its group's key and value head (``repeat_interleave``,
which materialises a contiguous tensor),
with ``scale = head_dim^-0.5``, the mask given, and no causal flag. On CUDA
a masked call keeps away from cuDNN's SDPA kernel while that kernel is
enabled: it may use the memory-efficient and the math kernels that torch
has enabled, and the math kernel when neither is. That is what the
publisher's network does when its override variable is not set; DLMKit does
not read the variable. Masks: a call with a cache always passes a boolean
mask ``[B, 1, q, p + q]`` (every key allowed when the call gives no mask),
as the publisher's calls with its cache do; a call without a cache passes
none when every key is allowed to every query, and the boolean mask
otherwise. A padding mask ``[B, L]`` becomes the boolean mask of the valid
keys for every query.

Positions. The rotary embedding is transformers' YaRN with the scaling
factor ``max_position_embeddings / original_max_position_embeddings``
(16384 in the published networks), computed from the position ids as the
publisher's is, with no table bounded by ``max_position_embeddings``. Ministral
3 scales each query by
``1 + beta log(1 + floor(position / original_max_position_embeddings))``
of its position id, where the publisher's network takes the query's slot
in its cache. Both are 1 below the original context, and can differ above
it. So a call is refused (``ValueError``) when a position id lies outside
``0 .. original_max_position_embeddings - 1`` or the cache and the call
together hold more than ``original_max_position_embeddings`` positions.
Positions between ``max_position_embeddings`` and the original context are
taken: the publisher's generation denoises whole blocks and cuts the
returned tokens, so its last block can run past ``max_position_embeddings``.
The configuration refuses a ``max_position_embeddings`` above the original
context.
"""

import contextlib
import math
import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import AttentionInterface, Cache
from transformers import initialization as init
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
from transformers.models.ministral3.modeling_ministral3 import (
    Ministral3Model,
    Ministral3PreTrainedModel,
)

from dlmkit._time_shapes import classify_time
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models._generate import DiffusionGenerateOutput, generate_with_defaults
from dlmkit.models._layers import (
    checked_attention_mask,
    checked_position_ids,
    input_dtype,
)
from dlmkit.models._network import (
    DiffusionModelOutput,
    DiffusionPreTrainedModel,
    check_inputs,
    refuse_output_replacement,
    refuse_resizing,
)
from dlmkit.models._prefix_cache import call_backbone, network_prefix_length
from dlmkit.models.nemotron_sigma.configuration_nemotron_sigma import (
    NemotronLabsSigmaConfig,
    NemotronSigmaNetworkConfig,
    _check_generation,
)

if TYPE_CHECKING:
    from dlmkit.methods import DiffusionMethod
    from dlmkit.samplers import NemotronSigmaSampler

NEMOTRON_SIGMA_IGNORED_KEYS = ("noise_schedule.increment_values", "ar_head.weight")
"""The publisher's tensors that are not part of the network: the increments
of the learned noise schedule (the schedule of training; the publisher's
generation reads only the ends of the noise level), and the autoregressive
output layer of the distilled checkpoints, which the publisher's generation
does not evaluate. The network does not hold them, so a model saved with
``save_pretrained`` has neither."""

ATTENTION_IMPLEMENTATION = "dlmkit_nemotron_sigma"
"""The name under which the network's attention function is registered with
transformers' attention interface (and its mask function, transformers'
SDPA one, with the mask interface)."""

GAMMA_FEATURES = 64
GAMMA_FREQUENCY_RANGE = 5.0
EMBEDDING_NORM_EPS = 1e-8


def _kernels_for_masked_cuda_call() -> list[Any] | None:
    """The SDPA kernels a CUDA call with a mask may use, or None to leave
    torch's choice alone.

    The published network keeps cuDNN's SDPA kernel out of its masked CUDA
    calls (its comment gives the cost of cuDNN's plans for changing shapes
    and the parity of its few-step runs), so the same calls here may use
    only the memory-efficient kernel and the math kernel, each when torch
    has it enabled; the math kernel stays the last resort when neither is
    enabled. When cuDNN's kernel is disabled anyway, nothing is
    restricted."""
    if not torch.backends.cuda.cudnn_sdp_enabled():
        return None
    from torch.nn.attention import SDPBackend

    enabled = {
        SDPBackend.EFFICIENT_ATTENTION: torch.backends.cuda.mem_efficient_sdp_enabled(),
        SDPBackend.MATH: torch.backends.cuda.math_sdp_enabled(),
    }
    allowed = [kernel for kernel, on in enabled.items() if on]
    return allowed or [SDPBackend.MATH]


def _attention(
    module: nn.Module,
    query: Tensor,
    key: Tensor,
    value: Tensor,
    attention_mask: Tensor | None,
    scaling: float | None = None,
    dropout: float = 0.0,
    **kwargs: Any,
) -> tuple[Tensor, None]:
    """The network's attention: every query head
    reads a full copy of its group's key and value head, materialised by
    ``repeat_interleave`` (contiguous, also with one copy per head; SDPA is
    called without grouped heads), and SDPA runs
    with the mask as given and the scale ``scaling``; the output
    ``[B, q, heads, d]``, contiguous, as transformers' attention functions
    return it."""
    del module, kwargs
    if dropout:
        raise ValueError(
            "the Nemotron-Labs-Sigma attention has no dropout (the published "
            "network is for inference)"
        )
    copies = query.shape[1] // key.shape[1]
    kernels = (
        _kernels_for_masked_cuda_call()
        if query.is_cuda and attention_mask is not None
        else None
    )
    if kernels is None:
        restriction = contextlib.nullcontext()
    else:
        from torch.nn.attention import sdpa_kernel

        restriction = sdpa_kernel(kernels)
    with restriction:
        attended = F.scaled_dot_product_attention(
            query,
            key.repeat_interleave(copies, dim=1),
            value.repeat_interleave(copies, dim=1),
            attn_mask=attention_mask,
            scale=scaling,
        )
    return attended.transpose(1, 2).contiguous(), None


AttentionInterface.register(ATTENTION_IMPLEMENTATION, _attention)
AttentionMaskInterface.register(ATTENTION_IMPLEMENTATION, sdpa_mask)


def _gamma_features(gamma: Tensor) -> Tensor:
    """The 64 features ``[sin(gamma w), cos(gamma w)]`` of a float32 noise
    level ``[...]``, with ``w = exp(linspace(-5, 5, 32))`` in float32;
    ``[..., 64]``."""
    rates = torch.linspace(
        -GAMMA_FREQUENCY_RANGE,
        GAMMA_FREQUENCY_RANGE,
        GAMMA_FEATURES // 2,
        device=gamma.device,
        dtype=torch.float32,
    ).exp()
    angles = rates * gamma.unsqueeze(-1)
    return torch.cat([angles.sin(), angles.cos()], dim=-1)


class _EmbeddingMatrix(nn.Module):
    """The embedding table ``E`` (``matrix``, ``[V, E]``) of the published
    checkpoint, which the output prior and the generation's estimates read
    with its rows normalised. A new table has rows drawn from ``N(0, I)`` and
    scaled to norm 1, as the publisher initialises it."""

    def __init__(self, vocab_size: int, embed_dim: int) -> None:
        super().__init__()
        self.matrix = nn.Parameter(torch.empty(vocab_size, embed_dim))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            rows = torch.randn_like(self.matrix)
            init.copy_(self.matrix, rows / rows.norm(dim=1, keepdim=True))


class _GammaBounds(nn.Module):
    """The learned ends of the noise level (``endpoint_values``, ``[2]``:
    the clean end, then the noisy end). New ends are ``[-3, 6]``."""

    def __init__(self) -> None:
        super().__init__()
        self.endpoint_values = nn.Parameter(torch.empty(2))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        values = torch.tensor(
            [-3.0, 6.0],
            dtype=self.endpoint_values.dtype,
            device=self.endpoint_values.device,
        )
        init.copy_(self.endpoint_values, values)


def _inside_adapters(layer: nn.Module, weight: str, network: str) -> nn.Module:
    """The module that holds ``weight``, for a direct read: ``layer``, or the
    one inside the layers that PEFT put around it, which are refused while an
    adapter of theirs acts in their call only.

    PEFT adds an adapter in the call of its own layer, which does not run
    here; a direct read gives the weight inside, with the adapters that are
    merged into it. That is the weight to use when every active adapter is
    merged and, if none is merged, when the adapters are disabled. PEFT's
    layers can be nested (adapters of several types), each with its own
    state, and one around a bare parameter does not pass the parameter on. A
    module that PEFT trains whole (``modules_to_save``) is not such a layer:
    it gives the active copy's weight itself.

    Raises:
        IncompatibleComponentsError: If an active adapter is not merged, or a
            merged one is disabled.
    """
    # PEFT's adapter layers have both attributes; without them there is
    # nothing to look at, and PEFT need not be installed.
    while hasattr(layer, "base_layer") and hasattr(layer, "merged_adapters"):
        adapter: Any = layer
        merged = set(adapter.merged_adapters)
        active = adapter._get_available_adapters().intersection(adapter.active_adapters)
        if adapter.disable_adapters and merged:
            raise IncompatibleComponentsError(
                f"{network} cannot read {weight}: a PEFT adapter of this layer "
                "is disabled but still merged into the weight. The network reads "
                "the weight outside the layer's own call, where PEFT would take "
                "the adapter out, and the result would be the adapted model's. "
                "Call unmerge_adapter() on the PEFT model before disabling it"
            )
        if not adapter.disable_adapters and active - merged:
            raise IncompatibleComponentsError(
                f"{network} cannot read {weight}: the layer has an active PEFT "
                "adapter that is not merged. The network reads the weight outside "
                "the layer's own call, where PEFT applies the adapter, and the "
                "adapter would be ignored. Merge it with merge_and_unload(), or "
                "adapt the backbone's layers and diffusion_head and not the "
                "replaid_* modules"
            )
        layer = adapter.base_layer
    return layer


def _fresh(mask: Tensor) -> Tensor:
    """``mask`` in a tensor of its own with the strides of a new contiguous
    tensor of its shape (a slice of a larger mask can be contiguous with
    other strides), as the publisher builds each call's mask."""
    return mask.clone(memory_format=torch.contiguous_format)


def _variances(gamma: Tensor) -> tuple[Tensor, Tensor]:
    """The signal and noise variances ``(sigmoid(-gamma), sigmoid(gamma))``
    of a noise level, in its dtype."""
    return torch.sigmoid(-gamma), torch.sigmoid(gamma)


def _per_position(name: str, value: Tensor, batch: int, length: int) -> Tensor:
    """A time-like argument as ``[B, L]`` (a single value or one per row
    spread to the positions)."""
    _, normalised = classify_time(name, value, batch, length)
    if normalised.dim() == 2:
        return normalised
    if normalised.numel() == 1:
        return normalised.reshape(1, 1).expand(batch, length)
    return normalised.reshape(batch, 1).expand(batch, length)


class NemotronLabsSigmaModel(DiffusionPreTrainedModel, Ministral3PreTrainedModel):
    """The Nemotron-Labs-Sigma network with the publisher's parameter names
    and configuration (:class:`NemotronLabsSigmaConfig`, ``model_type``
    ``"nemotron_labs_sigma"``).

    A published checkpoint is read with ``from_pretrained`` as it is, and
    ``save_pretrained`` writes the same names. The network reads a
    continuous state ``[B, L, E]`` (``latents``) with a time per position, the
    clean tokens at the positions of time 0 (``clean_tokens``), the log
    signal-to-noise ratio at the positions of positive time (``log_snr``) and
    a self-conditioning input, and returns logits over the vocabulary. The
    embedding table and the ends of the noise level are read through
    :meth:`normalized_embedding_matrix` and :meth:`gamma_endpoints`.

    ``clean_tokens`` has a meaning only at the positions of time 0 and
    ``log_snr`` only at those of positive time; nothing the network computes
    depends on either elsewhere. A call with a position of time 0 and no
    ``clean_tokens``, or a positive time and no ``log_snr``, is refused, as
    are, at the positions where they have a meaning, an id outside ``0 .. V -
    1`` and a log-SNR that is not finite.

    The attention is the network's own function, and no other implementation
    is taken (``ValueError`` when one is asked for at construction, at loading
    or with ``set_attn_implementation``). New weights are drawn by
    transformers' Ministral 3 rule for the backbone and by the layers' own
    rules for the rest.

    Precision. The published files are bf16 but for three float32 tensors, of
    which the model holds the embedding table
    (``replaid_embedding_matrix.matrix``) and the ends of the noise level
    (``gamma_bounds.endpoint_values``). ``from_pretrained`` without a dtype
    reads every tensor in bf16, which rounds these two. The default follows
    the publisher's model card,
    whose ``.to(torch.bfloat16)`` rounds them too. The cost is that loading a
    published file and saving it writes the two rounded, not with the file's
    values. Loaded with ``dtype=torch.float32``, the model has the file's values,
    and a save keeps them.

    The model does not hold two of the checkpoints' tensors, which the
    publisher's generation does not use: the increments of the noise schedule
    (``noise_schedule.increment_values``) and the autoregressive head of the
    distilled checkpoints (``ar_head.weight``). Loading ignores them without
    looking at their values, and a saved model has neither.

    ``config`` is the publisher's configuration. The backbone runs with
    ``encoder.config``, the computation's own
    (:meth:`NemotronLabsSigmaConfig.network_config`), made when the network is
    built; that is also when a configuration changed into a refused state is
    refused.

    The class declares its default method and sampler
    (:meth:`default_method`, :meth:`default_sampler`), which
    :meth:`generate`, the samplers and the evaluation use. ``generate`` is not
    transformers': ``can_generate()`` is false, and no generation configuration
    is read or saved.
    """

    config_class = NemotronLabsSigmaConfig
    base_model_prefix = "encoder"
    _no_split_modules = ["Ministral3DecoderLayer"]  # noqa: RUF012 - transformers reads and replaces it
    _keys_to_ignore_on_load_unexpected = [  # noqa: RUF012 - transformers reads and replaces it
        # \Z, not $, which also matches before a final newline.
        rf"^{re.escape(key)}\Z"
        for key in NEMOTRON_SIGMA_IGNORED_KEYS
    ]

    capabilities: tuple[str, ...] = (
        "attention_structure",
        "clean_tokens",
        "log_snr",
        "position_ids",
        "positionwise_time",
        "prefix_cache",
        "self_condition",
    )

    def __init__(self, config: NemotronLabsSigmaConfig) -> None:
        # The configuration may have been changed since it was built (by
        # from_pretrained's keyword arguments, among others): this refuses a
        # state its arguments would be refused in.
        network = config.network_config()
        super().__init__(config)
        network._attn_implementation = ATTENTION_IMPLEMENTATION
        self.encoder = Ministral3Model(network)
        self.diffusion_head = nn.Linear(
            network.hidden_size, network.vocab_size, bias=False
        )
        self._add_state_layers(network)
        self.post_init()

    def _add_state_layers(self, config: NemotronSigmaNetworkConfig) -> None:
        """Add what the network has beside the backbone and the output layer:
        the projections, the embedding table and the ends of the noise
        level, for ``config`` (the configuration of the computation)."""
        self.reads_tokens = False
        self.vocab_size = config.vocab_size
        self.embedding_dim = config.embed_dim
        self.replaid_input_linear = nn.Linear(
            config.embed_dim, config.hidden_size, bias=False
        )
        self.replaid_selfcond_linear = nn.Linear(
            config.embed_dim, config.hidden_size, bias=False
        )
        self.replaid_gamma_linear = nn.Linear(
            GAMMA_FEATURES, config.hidden_size, bias=False
        )
        self.replaid_embedding_matrix = _EmbeddingMatrix(
            config.vocab_size, config.embed_dim
        )
        self.gamma_bounds = _GammaBounds()
        rope = config.rope_parameters
        assert isinstance(rope, dict)
        # The configuration has checked it is a positive integer.
        original = rope["original_max_position_embeddings"]
        assert isinstance(original, int)
        self._original_context = original

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (_EmbeddingMatrix, _GammaBounds)):
            module.reset_parameters()
            return
        # The rule of the backbone's family, with the backbone's configuration.
        self.encoder._init_weights(module)

    def _check_and_adjust_attn_implementation(
        self,
        attn_implementation: str | None,
        is_init_check: bool = False,
        allow_all_kernels: bool = False,
    ) -> str:
        if attn_implementation not in (None, ATTENTION_IMPLEMENTATION):
            raise ValueError(
                f"{type(self).__name__} computes its attention with its own "
                f"function ({ATTENTION_IMPLEMENTATION!r}, the published network's "
                "call of scaled_dot_product_attention); "
                f"attn_implementation={attn_implementation!r} is not available "
                "(leave it unset)"
            )
        return super()._check_and_adjust_attn_implementation(
            ATTENTION_IMPLEMENTATION, is_init_check, allow_all_kernels
        )

    def get_input_embeddings(self) -> nn.Module:
        """The backbone's token embedding, which reads the clean tokens."""
        return self.encoder.embed_tokens

    def get_output_embeddings(self) -> nn.Module:
        """The output layer."""
        return self.diffusion_head

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        """Refused (:func:`~dlmkit.models._network.refuse_output_replacement`)."""
        refuse_output_replacement(self)

    def resize_token_embeddings(self, *args: Any, **kwargs: Any) -> nn.Embedding:
        """Refused (:func:`~dlmkit.models._network.refuse_resizing`)."""
        refuse_resizing(self)

    def default_method(self) -> "DiffusionMethod":
        """:func:`~dlmkit.methods.nemotron_sigma_method`: what :meth:`generate`,
        DLMKit's samplers and evaluation use without ``method=``. The class gives
        it; the checkpoint is not asked how it was trained."""
        from dlmkit.methods import nemotron_sigma_method

        return nemotron_sigma_method()

    def default_sampler(
        self,
        *,
        steps: int | None = None,
        transition: str | None = None,
        block_length: int | None = None,
        score_temp: float | None = None,
        guidance_scale: float | None = None,
        sampling_gamma_bounds: Sequence[float] | None = None,
        max_new_tokens: int | None = None,
    ) -> "NemotronSigmaSampler":
        """The sampler of this model's configuration, with the settings of
        :meth:`generate` that are given in the place of its own: what
        ``generate`` uses.

        Without ``native_family`` in the configuration it is
        :func:`~dlmkit.methods.nemotron_sigma_sampler`; with it, a distilled
        checkpoint, :func:`~dlmkit.methods.nemotron_sigma_distilled_sampler` for
        the configuration's number of steps (``native_nfe``) and block length
        (``block_size``). The sampler itself refuses other ``steps`` for a
        distilled checkpoint when it runs.

        ``max_new_tokens`` has to be given, although it is a keyword with the
        value ``None``: the sampler generates that number of tokens and no
        other.

        Raises:
            TypeError: Without ``max_new_tokens``. Evaluation calls this without
                arguments when ``sampler=`` is left out, and so refuses.
            TypeError, ValueError: If a setting is invalid, or the configuration
                was changed to an unknown ``native_family``, to a family without
                a positive integer ``native_nfe``, to a ``native_nfe`` without a
                family, or to ``sampling_gamma_bounds`` that are not two finite
                ends in order. Another positive ``native_nfe`` than the
                published ones is not refused here: it is used as given.
        """
        from dlmkit.methods import (
            nemotron_sigma_distilled_sampler,
            nemotron_sigma_sampler,
        )
        from dlmkit.samplers import NemotronSigmaSampler

        # Checked when the configuration was built, which it may not be any more.
        family, native_nfe, _ = _check_generation(
            self.config.native_family,
            self.config.native_nfe,
            self.config.sampling_gamma_bounds,
        )
        if family is None or native_nfe is None:
            preset = nemotron_sigma_sampler()
        else:
            preset = nemotron_sigma_distilled_sampler(native_nfe)
            if block_length is None:
                block_length = self.config.block_size
        if max_new_tokens is None:
            raise TypeError(
                "NemotronLabsSigmaModel needs max_new_tokens, the number of tokens "
                "its sampler generates: the sampler generates that number and no "
                "other, and the configuration does not tell it. Where a sampler is "
                "taken, pass sampler=model.default_sampler(max_new_tokens=N), with "
                "N the number of tokens that the task or the request generates"
            )
        given = {
            "steps": steps,
            "method": transition,
            "block_length": block_length,
            "score_temp": score_temp,
            "guidance_scale": guidance_scale,
            "sampling_gamma_bounds": sampling_gamma_bounds,
            "max_new_tokens": max_new_tokens,
        }
        settings: dict[str, Any] = {
            name: getattr(preset, name) if value is None else value
            for name, value in given.items()
        }
        return NemotronSigmaSampler(**settings)

    def generate(
        self,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        *,
        max_new_tokens: int = 128,
        generator: torch.Generator | None = None,
        return_dict_in_generate: bool = False,
        steps: int | None = None,
        transition: str | None = None,
        block_length: int | None = None,
        score_temp: float | None = None,
        guidance_scale: float | None = None,
        sampling_gamma_bounds: Sequence[float] | None = None,
    ) -> Tensor | DiffusionGenerateOutput:
        """Generate ``max_new_tokens`` tokens after one prompt, with
        :meth:`default_method` and :meth:`default_sampler`: the result is that
        of ``sampler.sample(model, ...)`` with these two. For another method or
        sampler, call the sampler.

        A setting left at ``None`` has the default of the publisher's routine,
        which depends on the configuration: whether the checkpoint is distilled
        (``native_family``) and for how many steps (``native_nfe``). The settings
        that the publisher's model card recommends for the checkpoints that are
        not distilled are others: ``transition="ddim"``, ``steps=32``,
        ``block_length=32``, ``guidance_scale=3.0``, ``score_temp=0.3``.

        The output always has the full length: the generation does not stop at an
        end-of-sequence token, and the tokens after one are returned. This is
        neither the publisher's ``generate`` nor transformers': their other
        arguments (``sampler``, ``time_schedule``, ``stop_strings``;
        ``generation_config``, ``eos_token_id``, ``streamer``, ...) are a
        ``TypeError``.

        Args:
            input_ids: The prompt, ``[1, P]`` with ``P >= 1``.
            attention_mask: ``[1, P]``. Accepted when it marks no padding, which
                the sampler does not take.
            max_new_tokens: How many tokens to generate. The default, 128, is
                that of the publisher's routine. It need not be a whole number
                of blocks: the last block is cut.
            generator: The generator every random number is drawn from, on the
                model's device; ``None`` draws from torch's default one.
            return_dict_in_generate: Return the count beside the tokens.
            steps: Transitions per block, 32 by default. A distilled checkpoint
                takes only the number it was distilled for, its default.
            transition: The transition between two noise levels (``method`` of
                :class:`~dlmkit.samplers.NemotronSigmaSampler`, ``sampler`` of
                the publisher's routine): ``"ddpm"``, the default, ``"ddim"``, or
                ``"fresh_x0"``, the default of a distilled checkpoint, which no
                other takes.
            block_length: Positions per block: 64 by default, 32 for a distilled
                checkpoint.
            score_temp: The divisor of the noise estimate: 0.75 by default, 1
                (without) for a distilled checkpoint.
            guidance_scale: The scale of the guidance; 1, the default, is
                without.
            sampling_gamma_bounds: The clean and the noisy end of the noise
                levels; by default the configuration's, or, when it has none,
                the network's learned ends.

        Returns:
            The prompt and the generated tokens, ``[1, P + max_new_tokens]``;
            with ``return_dict_in_generate``, a ``ModelOutput`` with them as
            ``sequences`` and the number of model calls ``nfe`` (those that write
            the prompt and the blocks to the cache included); ``lengths`` and
            ``num_masked`` are ``None``.

        Raises:
            TypeError: If the class of the model overrides ``forward`` without
                declaring the defaults again, or declares none.
            TypeError, ValueError, IncompatibleComponentsError: For invalid
                arguments, more than one row, padding, or settings that the
                checkpoint does not take, as
                :class:`~dlmkit.samplers.NemotronSigmaSampler` and its
                ``sample``; all before any random draw or model call.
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
                "transition": transition,
                "block_length": block_length,
                "score_temp": score_temp,
                "guidance_scale": guidance_scale,
                "sampling_gamma_bounds": sampling_gamma_bounds,
                # Also the sampler's own: it generates a fixed number of tokens.
                "max_new_tokens": max_new_tokens,
            },
        )

    def _in_place(self, name: str) -> Tensor:
        """The parameter ``name``, one that the network reads outside the call
        of the module that holds it.

        A hook of that module that loads an offloaded weight does not run
        then: the parameter is a placeholder on the meta device, and torch's
        product of a CPU tensor with it is uninitialised memory, without an
        error. A hook that loads the weights for the whole network's call
        (Accelerate's ``preload_module_classes``) has replaced the placeholder
        by then, inside that call only. A PEFT adapter of that module does not
        act either (:func:`_inside_adapters`).

        Raises:
            IncompatibleComponentsError: If the parameter is a placeholder, or
                the module has an active adapter that is not merged or a merged
                one that is disabled.
        """
        path, _, own_name = name.rpartition(".")
        module = _inside_adapters(self.get_submodule(path), name, type(self).__name__)
        parameter: Tensor = getattr(module, own_name)
        if parameter.device.type == "meta":
            raise IncompatibleComponentsError(
                f"{type(self).__name__} cannot read {name} while it is offloaded: "
                "it reads the weight outside the call of the module that holds "
                "it, where Accelerate has not loaded it, and the result would be "
                "wrong. Load the model with a device_map that puts the replaid_* "
                "modules and gamma_bounds on the device the model runs on (not on "
                "'disk', nor on 'cpu' when other modules are on a GPU)"
            )
        return parameter

    def normalized_embedding_matrix(self) -> Tensor:
        """The embedding table with its rows on the unit sphere, ``[V, E]``
        float32: the stored table made float32, divided by its row norms
        (``torch.linalg.norm``) plus ``1e-8``. The output prior uses it, and a
        sampler forms its estimates of the clean embedding with it.

        Raises:
            IncompatibleComponentsError: If the table is offloaded, or has a
                PEFT adapter that is not merged.
        """
        table = self._in_place("replaid_embedding_matrix.matrix").float()
        return table / (
            torch.linalg.norm(table, dim=1, keepdim=True) + EMBEDDING_NORM_EPS
        )

    def gamma_endpoints(self) -> tuple[Tensor, Tensor]:
        """The learned ends of the noise level ``gamma`` (the negative log
        signal-to-noise ratio), as two float64 scalars made from the stored
        values (in their stored dtype): the clean end, then the noisy end.

        Raises:
            IncompatibleComponentsError: If the ends are offloaded.
        """
        values = self._in_place("gamma_bounds.endpoint_values")
        return values[0].double(), values[1].double()

    def forward(
        self,
        input_ids: Tensor | None = None,
        timestep: Tensor | None = None,
        attention_mask: Tensor | None = None,
        *,
        latents: Tensor | None = None,
        position_ids: Tensor | None = None,
        cache: Cache | None = None,
        self_condition: Tensor | None = None,
        clean_tokens: Tensor | None = None,
        log_snr: Tensor | None = None,
    ) -> DiffusionModelOutput:
        """Logits ``[B, L, V]`` (float32) for the state (the module docstring
        gives the computation).

        Args:
            input_ids: Not read (the network reads continuous states); must
                be ``None``.
            timestep: The time: 0 at the clean positions, positive at the
                noisy ones. A single time, one per row ``[B]`` or one per
                position ``[B, L]``; finite and at least 0.
            attention_mask: ``[B, L]``, true (or 1) at valid positions; or a
                structured mask ``[B, 1, L, L]``, true where the query may
                attend to the key, applied as given. After ``p`` cached
                positions, ``[B, p + L]`` or ``[B, 1, L, p + L]``.
            latents: The state ``[B, L, E]``; read at the noisy positions.
            position_ids: The positions to encode, ``[B, L]`` or ``[1, L]``
                integers in ``0 .. original_max_position_embeddings - 1``
                (YaRN's original context, beyond ``max_position_embeddings``
                as the publisher's last block can be); ``None`` is
                ``p .. p + L - 1`` after ``p`` cached positions.
            cache: A transformers ``DynamicCache`` holding the keys and
                values of ``p`` earlier positions in every layer (one per
                layer when ``p > 0``; an empty one to start). Each layer
                appends those of the ``L`` positions given and attends to
                all ``p + L``. The cache keeps what was appended
                (:meth:`BoundMethod.predict
                <dlmkit.methods.BoundMethod.predict>` cuts it back).
            self_condition: The previous estimate of the clean embedding,
                the shape of ``latents``; all ``-inf`` at a position for no
                estimate there; ``None`` for none anywhere. Read at the noisy
                positions only.
            clean_tokens: The token ids ``[B, L]`` (integers); read at the
                positions of time 0 only, and required when there is one.
            log_snr: The log signal-to-noise ratio, in the forms of
                ``timestep``; read at the positions of positive time only,
                and required when there is one.

        Raises:
            ValueError: If ``input_ids`` is given or ``latents`` missing or
                of another width, ``timestep`` is missing, of another shape,
                negative or not finite, a field required by the times is
                missing, an id at a position of time 0 is out of range, a
                log-SNR at a positive time is not finite, ``self_condition``
                or ``clean_tokens`` has another shape, a self-conditioning
                entry at a positive time is neither all ``-inf`` nor all
                finite, the mask or the position ids have another shape (or
                the mask other values), a position is out of range, the cache
                and the call together hold more positions than the original
                context, or the
                cache holds positions in another number of layers than the
                network's, or in layers of different lengths.
            TypeError: If ``cache`` is not a ``DynamicCache``.
            IncompatibleComponentsError: If a ``cache`` is given in training
                mode with gradients enabled while gradient checkpointing is
                on: transformers would run the checkpointed layers without
                it. Or if the call reads a weight of the ``replaid_*`` modules
                that is offloaded or has a PEFT adapter that is not merged.
        """
        name = type(self).__name__
        config = self.config
        state = check_inputs(self, input_ids, latents)
        if state.dim() != 3 or state.shape[-1] != self.embedding_dim:
            raise ValueError(
                f"{name} reads latents [B, L, {self.embedding_dim}], got "
                f"{tuple(state.shape)}"
            )
        batch, length = int(state.shape[0]), int(state.shape[1])
        if timestep is None:
            raise ValueError(f"{name} needs timestep")
        time = _per_position("timestep", timestep, batch, length)
        if not bool((torch.isfinite(time) & (time >= 0)).all()):
            raise ValueError(f"{name} needs finite times of at least 0")
        noisy = time > 0
        clean = ~noisy
        any_noisy, any_clean = bool(noisy.any()), bool(clean.any())

        ids = self._clean_ids(clean_tokens, clean, any_clean, batch, length)
        gamma = self._gamma(log_snr, noisy, any_noisy, batch, length)
        estimate = self._estimate(self_condition, noisy, state.shape)

        past = 0
        if cache is not None:
            past = network_prefix_length(cache, config.num_hidden_layers, name)
        mask = self._mask(
            attention_mask, (batch, length), past, cache is not None, state.device
        )
        positions = checked_position_ids(position_ids, (batch, length))
        if positions is None:
            positions = torch.arange(past, past + length, device=state.device)
            positions = positions[None].expand(batch, length)
        # Ministral 3 scales a query by its position id, the published network
        # by its slot in the cache; both scalings are 1 below YaRN's original
        # context, and can differ above it.
        context = self._original_context
        if bool(((positions < 0) | (positions >= context)).any()):
            raise ValueError(
                f"{name} encodes positions 0 .. {context - 1} "
                "(original_max_position_embeddings of its YaRN)"
            )
        if past + length > context:
            raise ValueError(
                f"{name} holds at most {context} positions in a cache and a call "
                "together (original_max_position_embeddings of its YaRN); got "
                f"{past} cached and {length} given"
            )

        dtype = input_dtype(self.diffusion_head)
        z: Tensor | None = None
        inputs: Tensor | None = None
        if any_noisy:
            assert gamma is not None
            # Refused here, before the backbone writes to the cache, rather than
            # when the output prior reads the table.
            self._in_place("replaid_embedding_matrix.matrix")
            z = torch.where(noisy[..., None], state, 0.0)
            h = self._noisy_input(z, gamma, self_condition, estimate)
            inputs = h.to(dtype)
        if any_clean:
            assert ids is not None
            embedded = self.encoder.embed_tokens(ids)
            inputs = (
                embedded
                if inputs is None
                else torch.where(noisy[..., None], inputs, embedded)
            )
        assert inputs is not None
        hidden = call_backbone(
            self.encoder,
            cache,
            inputs_embeds=inputs,
            attention_mask=mask,
            position_ids=positions,
            # The field below is read whatever config.return_dict says.
            return_dict=True,
        ).last_hidden_state
        logits = self.diffusion_head(hidden).float()
        if any_noisy:
            assert gamma is not None and z is not None
            with_prior = logits + self._prior(z, gamma)
            logits = (
                with_prior
                if not any_clean
                else torch.where(noisy[..., None], with_prior, logits)
            )
        return DiffusionModelOutput(logits=logits)

    def _clean_ids(
        self,
        clean_tokens: Tensor | None,
        clean: Tensor,
        any_clean: bool,
        batch: int,
        length: int,
    ) -> Tensor | None:
        """The ids to embed, ``[B, L]`` long, 0 at the noisy positions; None
        when no position is clean."""
        name = type(self).__name__
        if clean_tokens is not None and tuple(clean_tokens.shape) != (batch, length):
            raise ValueError(
                f"clean_tokens must be [B, L] = [{batch}, {length}], got "
                f"{tuple(clean_tokens.shape)}"
            )
        if not any_clean:
            return None
        if clean_tokens is None:
            raise ValueError(
                f"{name} needs clean_tokens for a state with a position of time 0: "
                "the published network reads the token of every clean position"
            )
        if clean_tokens.is_floating_point() or clean_tokens.is_complex():
            raise ValueError(f"clean_tokens must be integers, got {clean_tokens.dtype}")
        ids = torch.where(clean, clean_tokens.long(), 0)
        if bool(((ids < 0) | (ids >= self.config.vocab_size)).any()):
            raise ValueError(
                f"{name} reads ids 0 .. {self.config.vocab_size - 1} at the positions "
                "of time 0; clean_tokens holds another there"
            )
        return ids

    def _gamma(
        self,
        log_snr: Tensor | None,
        noisy: Tensor,
        any_noisy: bool,
        batch: int,
        length: int,
    ) -> Tensor | None:
        """``gamma = -log_snr`` ``[B, L]`` float64, 0 at the clean positions;
        None when no position is noisy."""
        name = type(self).__name__
        # Checked for its shape whatever the times.
        spread = (
            None
            if log_snr is None
            else _per_position("log_snr", log_snr, batch, length)
        )
        if not any_noisy:
            return None
        if spread is None:
            raise ValueError(
                f"{name} needs log_snr for a state with a positive time: the "
                "published network is conditioned on the noise level of every "
                "noisy position"
            )
        if not spread.is_floating_point():
            raise ValueError(f"log_snr must be floating point, got {spread.dtype}")
        gamma = torch.where(noisy, -spread.double(), 0.0)
        if not bool(torch.isfinite(gamma).all()):
            raise ValueError(
                f"{name} needs a finite log_snr at the positions of positive time"
            )
        return gamma

    def _estimate(
        self, self_condition: Tensor | None, noisy: Tensor, shape: torch.Size
    ) -> Tensor | None:
        """The positions of positive time that have an estimate, ``[B, L]``,
        after the checks of ``self_condition``; None when it is None."""
        if self_condition is None:
            return None
        if self_condition.shape != shape:
            raise ValueError(
                f"self_condition must have the shape of the state {list(shape)}, "
                f"got {list(self_condition.shape)}"
            )
        none = torch.isneginf(self_condition).all(dim=-1)
        finite = torch.isfinite(self_condition).all(dim=-1)
        if bool((noisy & ~none & ~finite).any()):
            raise ValueError(
                "self_condition at a position of positive time must be all -inf "
                "(no estimate) or all finite"
            )
        return noisy & ~none

    def _noisy_input(
        self,
        z: Tensor,
        gamma: Tensor,
        self_condition: Tensor | None,
        estimate: Tensor | None,
    ) -> Tensor:
        """The backbone's input at the noisy positions, float32 (see the
        module's docstring); ``z`` and ``gamma`` are 0 at the clean ones."""
        width = self.embedding_dim
        signal, noise = _variances(gamma)
        # A unit-norm row spreads its signal over the E entries, so an entry of
        # the state has variance about signal / E + noise; dividing by its
        # standard deviation gives the projection inputs of unit scale.
        spread = (signal / width + noise).sqrt()
        unit = (z / spread.unsqueeze(-1)).float()
        h = F.linear(unit, self._in_place("replaid_input_linear.weight").float())
        if self_condition is not None and estimate is not None and bool(estimate.any()):
            chosen = torch.where(estimate[..., None], self_condition, 0.0)
            added = F.linear(
                chosen.float() * math.sqrt(width),
                self._in_place("replaid_selfcond_linear.weight").float(),
            )
            h = torch.where(estimate[..., None], h + added, h)
        condition = F.linear(
            _gamma_features(gamma.float()),
            self._in_place("replaid_gamma_linear.weight").float(),
        )
        return h + condition

    def _prior(self, z: Tensor, gamma: Tensor) -> Tensor:
        """The output prior ``((alpha / sigma^2) z) E_n^T``, ``[B, L, V]``
        float32."""
        signal, noise = _variances(gamma)
        weight = (signal.sqrt() / noise).unsqueeze(-1).float()
        return (weight * z.float()) @ self.normalized_embedding_matrix().t()

    def _mask(
        self,
        attention_mask: Tensor | None,
        shape: tuple[int, int],
        past: int,
        cached: bool,
        device: torch.device,
    ) -> Tensor | None:
        """The boolean mask ``[B, 1, L, p + L]`` given to the attention (on
        ``device``, the state's, when the call gives none), or None for a call
        without a cache in which every key is allowed to every query."""
        batch, length = shape
        mask = checked_attention_mask(attention_mask, shape, past)
        if mask is not None and mask.dim() == 2:
            mask = mask[:, None, None, :].expand(batch, 1, length, past + length)
        if not cached:
            if mask is None or bool(mask.all()):
                return None
            return _fresh(mask)
        if mask is None:
            mask = torch.ones(
                batch, 1, length, past + length, dtype=torch.bool, device=device
            )
        return _fresh(mask)
