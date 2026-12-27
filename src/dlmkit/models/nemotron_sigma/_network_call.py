"""The network call of the Nemotron-Labs-Sigma networks (private).

The computation of :class:`~dlmkit.models.NemotronSigmaModel`, moved here
unchanged but for how it reaches the backbone and the output layer, so that
network classes that hold them under other names (``model`` and ``lm_head``,
or the publisher's ``encoder`` and ``diffusion_head``) share one copy of it.
Each class gives its own modules through ``_backbone_module`` and
``_output_layer``, so that they stay real attributes under one name each. The
other layers have the publisher's names in both. The module docstring of
``dlmkit.models.nemotron_sigma.modeling_nemotron_sigma`` describes the
computation.
"""

import contextlib
import math
import operator
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from transformers import AttentionInterface, Cache, PreTrainedModel
from transformers import initialization as init
from transformers.masking_utils import AttentionMaskInterface, sdpa_mask
from transformers.models.ministral3.modeling_ministral3 import (
    Ministral3Model,
)

from dlmkit._time_shapes import classify_time
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models._layers import (
    checked_attention_mask,
    checked_position_ids,
    input_dtype,
)
from dlmkit.models._network import (
    NetworkOutput,
    check_inputs,
    refuse_output_replacement,
    refuse_resizing,
)
from dlmkit.models._prefix_cache import call_backbone, network_prefix_length
from dlmkit.models.nemotron_sigma._network_configuration import (
    NemotronSigmaNetworkConfig,
)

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


class NemotronSigmaNetworkCall(PreTrainedModel):
    """The network call of a Nemotron-Labs-Sigma network (a mixin of the
    network class, before :class:`~dlmkit.models.DiffusionNetwork` in its
    bases).

    The network class gives its backbone and output layer through the two
    methods below, builds the other layers with ``_add_state_layers``, and
    also states ``capabilities`` and ``forward`` on itself: the capabilities
    are read from the class that declares them for its own ``forward``. Its
    configuration has ``num_hidden_layers`` and ``vocab_size``.
    """

    capabilities: tuple[str, ...] = (
        "attention_structure",
        "clean_tokens",
        "log_snr",
        "position_ids",
        "positionwise_time",
        "prefix_cache",
        "self_condition",
    )

    vocab_size: int
    embedding_dim: int
    replaid_input_linear: nn.Linear
    replaid_selfcond_linear: nn.Linear
    replaid_gamma_linear: nn.Linear
    replaid_embedding_matrix: _EmbeddingMatrix
    gamma_bounds: _GammaBounds

    def _backbone_module(self) -> Ministral3Model:
        """The network's transformers ``Ministral3Model``."""
        raise NotImplementedError(
            f"{type(self).__name__} does not give its backbone module"
        )

    def _output_layer(self) -> nn.Linear:
        """The network's output layer."""
        raise NotImplementedError(
            f"{type(self).__name__} does not give its output layer"
        )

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
        self._backbone_module()._init_weights(module)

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
        return self._backbone_module().embed_tokens

    def get_output_embeddings(self) -> nn.Module:
        """The output layer."""
        return self._output_layer()

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        """Refused (:func:`~dlmkit.models._network.refuse_output_replacement`)."""
        refuse_output_replacement(self)

    def resize_token_embeddings(self, *args: Any, **kwargs: Any) -> nn.Embedding:
        """Refused (:func:`~dlmkit.models._network.refuse_resizing`)."""
        refuse_resizing(self)

    def _in_place(self, name: str) -> Tensor:
        """The parameter ``name``, one that the network reads outside the call
        of the module that holds it.

        A hook of that module that loads an offloaded weight does not run
        then: the parameter is a placeholder on the meta device, and torch's
        product of a CPU tensor with it is uninitialised memory, without an
        error. A hook that loads the weights for the whole network's call
        (Accelerate's ``preload_module_classes``) has replaced the placeholder
        by then, inside that call only.

        Raises:
            IncompatibleComponentsError: If the parameter is a placeholder.
        """
        parameter = operator.attrgetter(name)(self)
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
            IncompatibleComponentsError: If the table is offloaded.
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
    ) -> NetworkOutput:
        """Logits ``[B, L, V]`` (float32) for the state (the module docstring
        of ``dlmkit.models.nemotron_sigma.modeling_nemotron_sigma`` gives the
        computation).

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
                all ``p + L``. The cache keeps what was appended (the
                model's ``predict`` cuts it back).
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
                it.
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

        output_layer = self._output_layer()
        dtype = input_dtype(output_layer)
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
            embedded = self._backbone_module().embed_tokens(ids)
            inputs = (
                embedded
                if inputs is None
                else torch.where(noisy[..., None], inputs, embedded)
            )
        assert inputs is not None
        hidden = call_backbone(
            self._backbone_module(),
            cache,
            inputs_embeds=inputs,
            attention_mask=mask,
            position_ids=positions,
            # The field below is read whatever config.return_dict says.
            return_dict=True,
        ).last_hidden_state
        logits = output_layer(hidden).float()
        if any_noisy:
            assert gamma is not None and z is not None
            with_prior = logits + self._prior(z, gamma)
            logits = (
                with_prior
                if not any_clean
                else torch.where(noisy[..., None], with_prior, logits)
            )
        return NetworkOutput(logits=logits)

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
