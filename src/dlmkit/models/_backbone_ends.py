"""The input and output ends of a network around an ``H``-wide backbone
(private).

:class:`BackboneEnds` is a mixin, not a model: a class that uses it also
subclasses a ``PreTrainedModel`` (today :class:`DiffusionNetwork`, through
the public :class:`~dlmkit.models._network.BackboneNetwork`), which gives the
model machinery, and puts the mixin before that base so that its methods
come first.

The helpers the methods call (the refusals and the self-conditioning
projection) are shared with networks that do not use this mixin and stay in
``dlmkit.models._network``. That module defines the public class built on
this mixin and so imports this one; the methods import the helpers when
called, since importing them at the top would be circular.
"""

from typing import Any

from torch import Tensor, nn
from transformers import Cache

from dlmkit.models._layers import (
    SelfConditionProjection,
    TokenEmbedding,
    ZeroLinear,
    input_dtype,
)


class BackboneEnds:
    """The ends a network around an ``H``-wide backbone shares (DDiT,
    Transformer).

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

    reads_tokens: bool
    vocab_size: int
    embedding_dim: int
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
        """Refused (:func:`~dlmkit.models._network.refuse_output_replacement`)."""
        from dlmkit.models._network import refuse_output_replacement

        refuse_output_replacement(self)

    def resize_token_embeddings(self, *args: Any, **kwargs: Any) -> nn.Embedding:
        """Refused (:func:`~dlmkit.models._network.refuse_resizing`)."""
        from dlmkit.models._network import refuse_resizing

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
        from dlmkit.models._network import self_conditioned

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
