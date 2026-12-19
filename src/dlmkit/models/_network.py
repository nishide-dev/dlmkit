"""What the networks share (private): the output, the base class and the
checks of their inputs."""

from dataclasses import dataclass
from typing import ClassVar

import torch
from torch import Tensor, nn
from transformers import Cache, PreTrainedModel
from transformers.utils import ModelOutput

from dlmkit.models._layers import (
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
    - ``vocab_size`` (token networks): the size of the vocabulary, compared
      with the process's ``vocab_size`` and ``mask_token_id``.
    - ``embedding_dim`` (continuous networks): the width ``D``, compared with
      the representation's ``embedding_dim``.
    - ``state_type``: the class of state the network reads; a network that
      reads fields a plain ``DiffusionState`` lacks names its subclass, and
      the objective must build the same class.
    - ``state_inputs``: the keyword arguments that come from fields of such a
      state, as ``{argument: field}``.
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
      (``[B, L, ...]``). An objective or sampler that needs
      one lists it in ``requires_network``, and the model refuses a network
      that does not declare it when it is assembled (or sampling starts).
      The model passes a structure, position ids and a self-conditioning
      input only to a network that declares them, and only when the state
      has them.

    Initialisation: ``_init_weights(module)`` calls the module's
    ``reset_parameters`` when it has a callable one, and does nothing else.
    It does not check what that method writes: which parameters it writes,
    and how, are up to whoever writes it. ``_init_weights`` returns at once
    for a ``PreTrainedModel``, so its call for the network itself writes
    nothing; for a model nested inside, transformers dispatches that
    model's own ``_init_weights``. This is the rule of the networks that
    subclass this class (DDiT, Transformer, ELF and a network of your own
    that does not override it). The port networks ``LLaDAModel``,
    ``DreamModel`` and ``NemotronDiffusionModel`` do not subclass it: they
    use transformers' default ``PreTrainedModel._init_weights``.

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
    loading with ``key_mapping``, as the ports and the composed model do.
    """

    reads_tokens: bool = True
    reads_time: bool = True
    state_type: ClassVar[type[DiffusionState]] = DiffusionState
    state_inputs: ClassVar[dict[str, str]] = {}
    # Annotation only: no attribute on the base, so a subclass from before
    # 0.2.0 may still use the name; no declaration means no capabilities.
    capabilities: tuple[str, ...]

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
    """A network around an ``H``-wide backbone (DDiT, Transformer).

    The backbone maps hidden states ``[B, L, H]``, the time input ``[B]`` and
    a bool validity mask to ``[B, L, H]``. Around it, a network that reads
    tokens has a token embedding (``embedding``) and a projection to the
    vocabulary (``head``, zero at initialisation); one that reads continuous
    states has linear projections from and to their width (``in_proj``,
    ``out_proj``).
    """

    backbone: nn.Module
    embedding: TokenEmbedding
    head: ZeroLinear
    in_proj: nn.Linear
    out_proj: nn.Linear

    def build_ends(
        self, vocab_size: int | None, embedding_dim: int | None, hidden_size: int
    ) -> None:
        """Build the layers around the backbone (call after the backbone)."""
        if embedding_dim is None:
            assert vocab_size is not None
            self.reads_tokens = True
            self.vocab_size = vocab_size
            self.embedding = TokenEmbedding(vocab_size, hidden_size)
            self.head = ZeroLinear(hidden_size, vocab_size)
        else:
            self.reads_tokens = False
            self.embedding_dim = embedding_dim
            self.in_proj = nn.Linear(embedding_dim, hidden_size)
            self.out_proj = nn.Linear(hidden_size, embedding_dim)

    def get_input_embeddings(self) -> nn.Module:
        """The token embedding, or the projection of a continuous state."""
        return self.embedding if self.reads_tokens else self.in_proj

    def set_input_embeddings(self, value: nn.Module) -> None:
        """Replace the token embedding (a network that reads tokens).

        A plain ``nn.Embedding`` (as transformers' resizing may give) becomes
        a :class:`TokenEmbedding` holding the same weight, so that the layer
        keeps its initialisation rule.
        """
        if not self.reads_tokens:
            raise NotImplementedError(no_vocabulary_message(self))
        self.embedding = _as_token_embedding(value)

    def get_output_embeddings(self) -> nn.Module | None:
        """The projection to the vocabulary (``head``) of a network that reads
        tokens; ``None`` for one that reads continuous states."""
        return self.head if self.reads_tokens else None

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        """Replace the projection to the vocabulary.

        A plain ``nn.Linear`` (as transformers' resizing gives) becomes a
        :class:`ZeroLinear` holding the same parameters, so that the layer
        keeps its initialisation rule.
        """
        if not self.reads_tokens:
            raise NotImplementedError(no_vocabulary_message(self))
        self.head = _as_zero_linear(new_embeddings)

    def resize_token_embeddings(
        self,
        new_num_tokens: int | None = None,
        pad_to_multiple_of: int | None = None,
        mean_resizing: bool = True,
    ) -> nn.Embedding:
        """``PreTrainedModel.resize_token_embeddings``: the token embedding,
        the projection to the vocabulary and ``vocab_size`` (of the network
        and its configuration) change together. Both layers keep their classes
        and so their rules (``reset_parameters`` and ``_init_weights``), as in
        a network built or read at the new size.

        Rows added with ``mean_resizing`` (the default) are transformers':
        drawn around the mean of the existing rows. Without it, they follow
        the rules of the network's layers at construction, rather than
        transformers' rule for a plain layer: the embedding's rows are drawn
        from ``U(-1/sqrt(H), 1/sqrt(H))`` and the projection's are zero.

        Raises:
            NotImplementedError: For a network that reads continuous states,
                which has no token embedding.
        """
        if not self.reads_tokens:
            raise NotImplementedError(no_vocabulary_message(self))
        before = self.vocab_size
        embedding = super().resize_token_embeddings(
            new_num_tokens, pad_to_multiple_of, mean_resizing
        )
        after = embedding.num_embeddings
        if not mean_resizing and after > before:
            fresh = TokenEmbedding(
                after - before,
                embedding.embedding_dim,
                device=embedding.weight.device,
                dtype=embedding.weight.dtype,
            )
            with torch.no_grad():
                embedding.weight[before:] = fresh.weight
                for parameter in self.head.parameters():
                    parameter[before:] = 0
        return embedding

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
        passed on as the keyword ``cache``, after the position ids.
        """
        extra = () if position_ids is None else (position_ids,)
        options = {} if cache is None else {"cache": cache}
        if self.reads_tokens:
            h = self.embedding(state)
            return self.head(self.backbone(h, time, mask, *extra, **options))
        h = self.in_proj(state.to(input_dtype(self.in_proj)))
        return self.out_proj(self.backbone(h, time, mask, *extra, **options))


def _as_token_embedding(module: nn.Module) -> TokenEmbedding:
    """``module`` if it is a :class:`TokenEmbedding`; a plain ``nn.Embedding``
    as one, holding the same weight."""
    if isinstance(module, TokenEmbedding):
        return module
    if type(module) is not nn.Embedding:
        raise TypeError(
            f"expected a TokenEmbedding or an nn.Embedding, got {type(module).__name__}"
        )
    assert isinstance(module, nn.Embedding)
    layer = TokenEmbedding(
        module.num_embeddings,
        module.embedding_dim,
        padding_idx=module.padding_idx,
        max_norm=module.max_norm,
        norm_type=module.norm_type,
        scale_grad_by_freq=module.scale_grad_by_freq,
        sparse=module.sparse,
        device="meta",
    )
    layer.weight = module.weight
    _keep_initialised_mark(module, layer)
    return layer


def _as_zero_linear(module: nn.Module) -> ZeroLinear:
    """``module`` if it is a :class:`ZeroLinear`; a plain ``nn.Linear`` as one,
    holding the same parameters."""
    if isinstance(module, ZeroLinear):
        return module
    if type(module) is not nn.Linear:
        raise TypeError(
            f"expected a ZeroLinear or an nn.Linear, got {type(module).__name__}"
        )
    assert isinstance(module, nn.Linear)
    layer = ZeroLinear(
        module.in_features,
        module.out_features,
        bias=module.bias is not None,
        device="meta",
    )
    layer.weight = module.weight
    layer.bias = module.bias
    _keep_initialised_mark(module, layer)
    return layer


def _keep_initialised_mark(source: nn.Module, target: nn.Module) -> None:
    # transformers marks a module it has initialised so that it does not
    # initialise it again; the replacement holds the same tensors.
    if hasattr(source, "_is_hf_initialized"):
        target._is_hf_initialized = source._is_hf_initialized


def no_vocabulary_message(network: nn.Module) -> str:
    return (
        f"{type(network).__name__} reads continuous states: it has no token "
        "embedding or vocabulary to resize"
    )
