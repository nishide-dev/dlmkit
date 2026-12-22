"""What the networks share (private): the output, the base class and the
checks of their inputs."""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, ClassVar, NoReturn

import torch
from torch import Tensor, nn
from transformers import Cache, PreTrainedModel
from transformers.cache_utils import DynamicLayer
from transformers.utils import ModelOutput

from dlmkit.models._layers import (
    SelfConditionProjection,
    TokenEmbedding,
    ZeroLinear,
    input_dtype,
    reset_module,
)
from dlmkit.models._saving import OwnNamesOnSave
from dlmkit.types import DiffusionState


@dataclass
class NetworkOutput(ModelOutput):
    """The raw output of a network.

    Attributes:
        logits: The raw output, ``[B, L, V]`` logits over the vocabulary for a
            network that reads tokens, ``[B, L, D]`` for one that reads
            continuous states. It has no fixed meaning until a
            parameterization gives it one (a distribution over clean tokens, a
            log-score, a clean state, a velocity), which is why the composed
            model's ``predict`` is the way to a prediction.
    """

    logits: Tensor | None = None


class DiffusionNetwork(OwnNamesOnSave):
    """The base of the networks: a ``PreTrainedModel`` that maps a noisy state
    and its time to a raw output.

    Every network takes the same call::

        network(input_ids=None, timestep=None, attention_mask=None, *,
                latents=None, ...) -> NetworkOutput

    - ``input_ids``: tokens ``[B, L]`` (long), for a network that reads
      tokens; ``latents``: a continuous state ``[B, L, D]``, for one that
      reads continuous states. Exactly one is given, the one the network's
      configuration names.
    - ``timestep``: ``[B]``, the time input of the network: the time
      ``t in [0, 1]`` (``t = 0`` data, ``t = 1`` noise), or another function
      of it that the composed model chooses (the total noise level of the
      discrete family, for SEDD).
    - ``attention_mask``: ``[B, L]``, true (or 1) at valid positions.
    - Inputs of a particular network come after these as keyword arguments
      (ELF: ``self_condition``, ``guidance_scale``, ``decode``).

    The attributes below tell the composed model how to call the network and
    which settings to compare with the other components:

    - ``reads_tokens``: whether the network reads ``input_ids`` (else
      ``latents``).
    - ``reads_time``: whether the output depends on ``timestep``. A network
      that accepts and ignores them (LLaDA, Dream, the DDiT without time
      conditioning) says False; a caller that has no time to give (a
      Diffusers text pipeline) can drive only such a network.
    - ``vocab_size`` (networks that return logits): the size of the
      vocabulary, compared with the process's ``vocab_size`` and
      ``mask_token_id`` and with the representation's ``vocab_size``.
    - ``embedding_dim`` (continuous networks): the width ``D``, compared with
      the representation's ``embedding_dim``.
    - ``state_type``: the class of state the network reads; a network that
      reads fields a plain ``DiffusionState`` lacks names its subclass, and
      the objective must build the same class.
    - ``state_inputs``: the keyword arguments that come from fields of such a
      state, as ``{argument: field}``.
    - ``cache_layer_types`` (networks that declare ``"prefix_cache"``): the
      classes of transformers cache layer the composed model's ``predict``
      accepts in a ``cache`` for this network, each layer's class exactly;
      ``(DynamicLayer,)``, the plain layer that keeps every position, unless
      the network says otherwise (DiffusionGemma also takes transformers'
      sliding layer, and checks the order of its layers itself).
    - ``capabilities``: what the call takes beyond the above, as names of
      :data:`dlmkit.protocols.NETWORK_CAPABILITIES`. ``"attention_structure"``:
      ``attention_mask`` may also be ``[B, 1, L, L]`` boolean (True where the
      query may attend to the key), applied as given;
      ``"position_ids"``: a keyword ``position_ids`` (``[B, L]`` integers),
      the positions to encode; ``"positionwise_time"``: ``timestep`` may be
      ``[B, L]``, one time per position; ``"prefix_cache"``: a keyword
      ``cache``, a transformers ``DynamicCache`` holding the keys and values
      of earlier positions, read and appended to by each attention layer
      (:data:`dlmkit.protocols.NETWORK_CAPABILITIES` gives what it
      promises); ``"self_condition"``: a keyword ``self_condition``, the
      state's previous estimate of the clean data per position
      (``[B, L, ...]``); ``"target_time"``: a keyword ``target_time``, the
      state's target time (a single time, one per row or one per position),
      on which nothing the network computes depends at the positions of
      time 0; ``"clean_tokens"``: a keyword ``clean_tokens``, the state's
      clean token ids (``[B, L]`` integers), on which nothing the network
      computes depends at the positions of positive time; ``"log_snr"``: a
      keyword ``log_snr``, the state's log signal-to-noise ratio (a single
      value, one per row or one per position, in its own dtype), on which
      nothing the network computes depends at the positions of time 0. An
      objective or sampler that needs
      one lists it in ``requires_network``, and the model refuses a network
      that does not declare it when it is assembled (or sampling starts).
      The model passes a structure, position ids, a self-conditioning
      input, a target time, clean tokens and a log-SNR only to a network
      that declares them, and only when the state has them.

    Initialisation: ``_init_weights(module)`` calls the module's
    ``reset_parameters`` when it has a callable one, and does nothing else.
    It does not check what that method writes: which parameters it writes,
    and how, are up to whoever writes it. ``_init_weights`` returns at once
    for a ``PreTrainedModel``, so its call for the network itself writes
    nothing; for a model nested inside, transformers dispatches that
    model's own ``_init_weights``. This is the rule of DDiT, Transformer,
    ELF and a network of your own that does not override it. Every network
    subclasses this class, the ports included: a port keeps the
    initialisation of the published network's transformers family by
    setting ``_init_weights`` to that family's (``LLaDAModel``:
    ``PreTrainedModel._init_weights``; ``DreamModel`` and
    ``NemotronDiffusionModel``, which also subclass the family's
    ``PreTrainedModel`` after this class, that class's).

    When transformers calls ``_init_weights`` is its behaviour: as of
    transformers 5.26, according to its initialisation flags, which skip,
    among others, a module whose parameters and buffers registered directly
    on it are all marked as initialised (so always a module with none). A
    rule may write another module's parameters. In the tested fresh
    networks, parameters that no later initialisation rule writes retain
    their constructed values. In the ordinary ``from_pretrained`` path the
    tests use, the network is built on the meta device and the checkpoint is
    read first: a missing weight that no rule called at loading writes holds
    uninitialised memory, and a loaded weight is overwritten when such a
    rule writes to it and the write is not skipped. The functions of
    ``transformers.initialization`` skip a tensor marked as initialised, and
    so, while transformers initialises, do the ``torch.nn.init`` functions
    called as attributes of that module
    (``nn.init.constant_(self.weight, ...)``); a direct in-place write
    (``self.weight.fill_(...)``) or a function imported by name from
    ``torch.nn.init`` into a module of your own is not skipped.

    So write a layer's rule in ``reset_parameters`` by calling those
    functions on the parameters themselves. For a parameter that no
    ``reset_parameters`` writes (one registered on the network itself or on
    a module without that method), follow transformers' convention:
    override ``_init_weights``, call ``super()._init_weights(module)`` first
    so that the call of ``reset_parameters`` stays, and write the parameter
    with ``transformers.initialization`` in a branch keyed on the module
    that registers it (``isinstance(module, YourNetwork)`` for the
    network's own); write a non-persistent buffer there too. Do not key a
    rule on a module without parameters or buffers of its own: for a
    network defined outside the transformers package, transformers skips
    such a module. When rules run, and what was checked, are in
    ``docs/concepts/model.md``, "Calling a network".

    ``save_pretrained`` writes the network's own parameter names, also after
    loading with ``key_mapping``, as the composed model does.

    This class holds only what every network shares. The input and output
    layers, ``get_output_embeddings`` and the refusal of resizing are each
    network's own: DDiT and Transformer take theirs from
    :class:`BackboneNetwork`, the ports from their transformers family, and
    ELF and FLUNG 8B define the ones they have.
    """

    reads_tokens: bool = True
    reads_time: bool = True
    state_type: ClassVar[type[DiffusionState]] = DiffusionState
    state_inputs: ClassVar[Mapping[str, str]] = MappingProxyType({})
    cache_layer_types: ClassVar[tuple[type[DynamicLayer], ...]] = (DynamicLayer,)

    def _init_weights(self, module: nn.Module) -> None:
        reset_module(module)


class SDPAAttention(PreTrainedModel):
    """A model whose attention layers call
    ``torch.nn.functional.scaled_dot_product_attention`` themselves (private).

    It declares SDPA, so that its configuration names the kernel it runs
    (``config._attn_implementation`` is ``"sdpa"``), and refuses every other
    ``attn_implementation`` when it is built or set, as transformers' models
    refuse an implementation they cannot run: the layers do not dispatch
    through transformers' attention interface, so another name would be
    recorded without being used.
    """

    _supports_sdpa = True

    def _check_and_adjust_attn_implementation(
        self,
        attn_implementation: str | None,
        is_init_check: bool = False,
        allow_all_kernels: bool = False,
    ) -> str:
        if attn_implementation not in (None, "sdpa"):
            raise ValueError(
                f"{type(self).__name__} computes its attention with "
                "torch.nn.functional.scaled_dot_product_attention only; "
                f"attn_implementation={attn_implementation!r} is not available "
                "(leave it unset or use 'sdpa')"
            )
        return super()._check_and_adjust_attn_implementation(
            attn_implementation, is_init_check, allow_all_kernels
        )


def check_inputs(
    network: nn.Module,
    input_ids: Tensor | None,
    latents: Tensor | None,
) -> Tensor:
    """The state the network reads: ``input_ids`` or ``latents``, as its
    ``reads_tokens`` attribute says (tokens when it has none).

    Raises:
        ValueError: If the other one is given, or the one it reads is missing.
    """
    reads_tokens = getattr(network, "reads_tokens", True)
    name, other = ("input_ids", "latents") if reads_tokens else ("latents", "input_ids")
    given, unused = (input_ids, latents) if reads_tokens else (latents, input_ids)
    kind = "tokens" if reads_tokens else "continuous states"
    if unused is not None:
        raise ValueError(
            f"{type(network).__name__} reads {kind} ({name}); {other} was given"
        )
    if given is None:
        raise ValueError(f"{type(network).__name__} needs {name}")
    return given


class BackboneNetwork(DiffusionNetwork):
    """A network around an ``H``-wide backbone (DDiT, Transformer): the ends
    those networks share. A network whose input and output layers have
    another form (ELF, the ports, FLUNG 8B) subclasses
    :class:`DiffusionNetwork` directly.

    The backbone maps hidden states ``[B, L, H]``, the time input ``[B]`` and
    a bool validity mask to ``[B, L, H]``. Around it, the input is a token
    embedding (``embedding``) for tokens or a linear projection
    (``in_proj``) for continuous states, and the output a projection to
    logits over the vocabulary (``head``, zero at initialisation) or, for
    continuous states, a linear projection back to their width
    (``out_proj``). A network that reads continuous states may also read a
    self-conditioning input: ``[state, self_condition]`` goes through
    ``self_condition_proj`` (``[I | 0]`` at initialisation) before
    ``in_proj``.
    """

    backbone: nn.Module
    embedding: TokenEmbedding
    head: ZeroLinear
    in_proj: nn.Linear
    out_proj: nn.Linear
    self_condition_proj: SelfConditionProjection

    def build_ends(
        self,
        vocab_size: int | None,
        embedding_dim: int | None,
        hidden_size: int,
        output: str = "state",
        self_condition: bool = False,
    ) -> None:
        """Build the layers around the backbone (call after the backbone).

        Tokens (no ``embedding_dim``) give ``embedding`` and ``head``;
        continuous states give ``in_proj`` and, by ``output``, ``head``
        (``"logits"``, over ``vocab_size``) or ``out_proj`` (``"state"``),
        and, with ``self_condition``, ``self_condition_proj``. That layer is
        built last and draws no random numbers, so the other layers are
        drawn as without it.
        """
        if embedding_dim is None:
            assert vocab_size is not None
            self.reads_tokens = True
            self.vocab_size = vocab_size
            self.embedding = TokenEmbedding(vocab_size, hidden_size)
            self.head = ZeroLinear(hidden_size, vocab_size)
            return
        self.reads_tokens = False
        self.embedding_dim = embedding_dim
        self.in_proj = nn.Linear(embedding_dim, hidden_size)
        if output == "logits":
            assert vocab_size is not None
            self.vocab_size = vocab_size
            self.head = ZeroLinear(hidden_size, vocab_size)
        else:
            self.out_proj = nn.Linear(hidden_size, embedding_dim)
        if self_condition:
            self.self_condition_proj = SelfConditionProjection(embedding_dim)

    def get_input_embeddings(self) -> nn.Module:
        """The token embedding, or the projection of a continuous state."""
        return self.embedding if self.reads_tokens else self.in_proj

    def get_output_embeddings(self) -> nn.Module | None:
        """The projection to the vocabulary (``head``) of a network that
        returns logits, which transformers' quantizers and PEFT's
        ``all-linear`` targets treat as a language model's output layer;
        ``None`` for one that returns continuous states."""
        return getattr(self, "head", None)

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        """Refused (:func:`refuse_output_replacement`)."""
        refuse_output_replacement(self)

    def resize_token_embeddings(self, *args: Any, **kwargs: Any) -> nn.Embedding:
        """Refused (:func:`refuse_resizing`)."""
        refuse_resizing(self)

    def self_conditioned(self, state: Tensor, self_condition: Tensor | None) -> Tensor:
        """The state ``run_ends`` reads: ``state`` itself for a network without
        ``self_condition_proj``, else ``[state, self_condition]`` through it
        (zeros for a missing ``self_condition``).

        ``forward`` calls it before ``run_ends``, so that the projection is
        applied whatever ``run_ends`` a subclass defines.

        Raises:
            ValueError: If ``self_condition`` is given to a network without
                ``self_condition_proj``, or its shape is not the state's.
        """
        if not hasattr(self, "self_condition_proj"):
            if self_condition is not None:
                raise ValueError(
                    f"{type(self).__name__} does not read self_condition; build "
                    "it with self_condition=True in its configuration"
                )
            return state
        return self_conditioned(self.self_condition_proj, state, self_condition)

    def run_ends(
        self,
        state: Tensor,
        time: Tensor,
        mask: Tensor | None,
        position_ids: Tensor | None = None,
        *,
        cache: Cache | None = None,
    ) -> Tensor:
        """Embed or project ``state``, run the backbone and project out.

        ``mask`` is a ``[B, L]`` validity mask or a ``[B, 1, L, L]`` structured
        mask (booleans), and ``position_ids`` ``[B, L]`` or ``None``. The
        backbone is called as ``backbone(h, time, mask)`` without position
        ids, as before they existed (so a backbone written for that call keeps
        working), and as ``backbone(h, time, mask, position_ids)`` with them.
        With a ``cache`` (a network that declares ``"prefix_cache"``), it is
        passed on as the keyword ``cache``, after the position ids. The
        self-conditioning input has already been projected into ``state``
        (:meth:`self_conditioned`), so an override of this method sees it.
        """
        extra = () if position_ids is None else (position_ids,)
        options = {} if cache is None else {"cache": cache}
        if self.reads_tokens:
            h = self.embedding(state)
            return self.head(self.backbone(h, time, mask, *extra, **options))
        h = self.in_proj(state.to(input_dtype(self.in_proj)))
        out = self.head if hasattr(self, "head") else self.out_proj
        return out(self.backbone(h, time, mask, *extra, **options))


RESIZING_GUIDANCE = (
    "resize the network where it supports it (the ports), or build it from a "
    "configuration with the new vocabulary size and load the weights that "
    "carry over; then rebuild the composed model, since the process's "
    "vocab_size and mask_token_id must change together with the network"
)


def self_conditioned(
    projection: nn.Module, state: Tensor, self_condition: Tensor | None
) -> Tensor:
    """``[state, self_condition]`` through ``projection`` (zeros for a
    missing ``self_condition``), the joined input given in the projection's
    dtype.

    Raises:
        ValueError: If the shape of ``self_condition`` is not the state's.
    """
    if self_condition is None:
        self_condition = torch.zeros_like(state)
    elif self_condition.shape != state.shape:
        raise ValueError(
            f"self_condition must have the shape of the state "
            f"{list(state.shape)}, got {list(self_condition.shape)}"
        )
    joined = torch.cat([state, self_condition.to(state.dtype)], dim=-1)
    return projection(joined.to(input_dtype(projection)))


def refuse_output_replacement(model: nn.Module) -> NoReturn:
    """Refuse ``set_output_embeddings`` for a network DLMKit writes.

    Raises:
        NotImplementedError: Always.
    """
    raise NotImplementedError(
        f"{type(model).__name__} does not replace its output layer: {RESIZING_GUIDANCE}"
    )


def refuse_resizing(model: nn.Module) -> NoReturn:
    """Refuse ``resize_token_embeddings`` for a model DLMKit writes.

    Raises:
        NotImplementedError: Always.
    """
    raise NotImplementedError(
        f"{type(model).__name__} does not resize its vocabulary: {RESIZING_GUIDANCE}"
    )
