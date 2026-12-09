"""What the networks share (private): the output, the base class and the
checks of their inputs."""

from dataclasses import dataclass
from typing import ClassVar

from torch import Tensor, nn
from transformers import PreTrainedModel
from transformers.utils import ModelOutput

from dlmkit.models._layers import (
    TokenEmbedding,
    ZeroLinear,
    input_dtype,
    reset_module,
)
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


class DiffusionNetwork(PreTrainedModel):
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
      ``[B, L]``, one time per position. An objective or sampler that needs
      one lists it in ``requires_network``, and the model refuses a network
      that does not declare it when it is assembled (or sampling starts).
      The model passes a structure and position ids only to a network that
      declares them, and only when the state has them.

    Initialisation: ``_init_weights(module)`` calls the module's
    ``reset_parameters`` when it has a callable one, which holds the rule of
    that layer, and does nothing else. A ``PreTrainedModel`` is skipped: a
    model nested inside keeps its own initialisation, and the parameters
    registered on the network itself are not touched. A module without
    ``reset_parameters`` is left as constructed. transformers calls
    ``_init_weights`` when the network is built (``post_init``) and, in
    ``from_pretrained``, for the modules whose weights the checkpoint lacks;
    the weights read from the checkpoint are kept. So a weight missing from a
    checkpoint is initialised by the same rule as in a fresh network when it
    belongs to a module with ``reset_parameters`` or to a nested model. A
    missing parameter with no such rule (one registered on the network
    itself, or on a module without ``reset_parameters``) is not initialised:
    ``from_pretrained`` builds the network on the meta device, so there is no
    constructed value, and the parameter holds uninitialised memory. Put a
    parameter that a checkpoint may lack in a module with
    ``reset_parameters``. The rule and the built-in networks' layer rules are
    in ``docs/concepts/model.md``, "Calling a network".
    """

    main_input_name = "input_ids"
    reads_tokens: bool = True
    reads_time: bool = True
    state_type: ClassVar[type[DiffusionState]] = DiffusionState
    state_inputs: ClassVar[dict[str, str]] = {}
    # Annotation only: no attribute on the base, so a subclass from before
    # 0.2.0 may still use the name; no declaration means no capabilities.
    capabilities: tuple[str, ...]

    def _init_weights(self, module: nn.Module) -> None:
        reset_module(module)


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

    def run_ends(
        self,
        state: Tensor,
        time: Tensor,
        mask: Tensor | None,
        position_ids: Tensor | None = None,
    ) -> Tensor:
        """Embed or project ``state``, run the backbone and project out.

        ``mask`` is a ``[B, L]`` validity mask or a ``[B, 1, L, L]`` structured
        mask (booleans), and ``position_ids`` ``[B, L]`` or ``None``. The
        backbone is called as ``backbone(h, time, mask)`` without position
        ids, as before they existed (so a backbone written for that call keeps
        working), and as ``backbone(h, time, mask, position_ids)`` with them.
        """
        extra = () if position_ids is None else (position_ids,)
        if self.reads_tokens:
            h = self.embedding(state)
            return self.head(self.backbone(h, time, mask, *extra))
        h = self.in_proj(state.to(input_dtype(self.in_proj)))
        return self.out_proj(self.backbone(h, time, mask, *extra))
