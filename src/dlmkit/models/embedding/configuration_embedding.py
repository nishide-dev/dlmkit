"""The configuration of the embedding representation."""

import math
from typing import Any, SupportsFloat

from transformers import PreTrainedConfig

from dlmkit._validation import check_vocab_size, positive_int
from dlmkit.models._config import refuse_tied_embeddings


class EmbeddingRepresentationConfig(PreTrainedConfig):
    """The configuration of :class:`~dlmkit.models.EmbeddingRepresentation`, the
    learnable token embedding of Gaussian embedding diffusion (Li et al.,
    2022, "Diffusion-LM").

    Args:
        vocab_size: Number of token ids ``V``.
        embedding_dim: Width ``D`` of the embeddings and of the continuous
            state.
        normalize: Use ``sqrt(D) * w_v / ||w_v||`` as the embedding of token
            ``v`` (every embedding has norm ``sqrt(D)``), rather than the
            learned row ``w_v`` itself.
        row_norm: The norm ``c`` of every embedding when ``normalize``:
            ``c * w_v / ||w_v||``. ``None`` (the default) is ``sqrt(D)``. A
            small fixed norm, below ``sqrt(D)``, makes a token harder to read
            from its noisy embedding (Abdessaied et al., 2026, "Towards
            Training Your Language Flow Model from Scratch", eq. 9 with a
            free constant, and Proposition 1; their choice is 1.2). An
            integer is read as a float. The value multiplies the normalised
            rows in the embedding's dtype, so in a low-precision dtype the
            norm holds only to that dtype's precision.
        unit_norm_init: Start the learned table with rows of norm 1: the
            ``N(0, 1)`` rows of the default initialisation, each divided by
            its norm, so that the rows start uniformly on the unit sphere (as
            Abdessaied et al. state after their eq. 9, and as their
            publisher's released inference code initialises its table). With
            ``normalize`` the embeddings in use are the same at the start
            either way (the rows' directions are kept, and every row is
            rescaled to ``row_norm`` when read); what changes is the scale
            of the stored rows that an optimiser updates. Without
            ``normalize`` the embeddings in use start with norm 1. The rows
            are normalised in the dtype the table is created in, so their
            norm is 1 to that dtype's precision. Weights read with
            ``from_pretrained`` are not changed.
        **kwargs: The arguments of ``PreTrainedConfig``. ``tie_word_embeddings``
            is False and cannot be set: the model has no output layer that
            shares the input embedding.

    Raises:
        TypeError: If a size is not an integer, ``normalize`` or
            ``unit_norm_init`` not a bool, or
            ``row_norm`` neither ``None`` nor a real number.
        ValueError: If ``vocab_size`` is below 2, ``embedding_dim`` below 1,
            ``row_norm`` not positive and finite or given with ``normalize``
            false, or ``tie_word_embeddings`` is true.
    """

    model_type = "dlmkit_embedding_representation"

    def __init__(
        self,
        vocab_size: int = 50258,
        embedding_dim: int = 64,
        normalize: bool = True,
        row_norm: float | None = None,
        unit_norm_init: bool = False,
        **kwargs: Any,
    ) -> None:
        self.vocab_size = check_vocab_size(vocab_size)
        self.embedding_dim = positive_int("embedding_dim", embedding_dim)
        if not isinstance(normalize, bool):
            raise TypeError(f"normalize must be a bool, got {normalize!r}")
        self.normalize = normalize
        self.row_norm = _row_norm(row_norm, normalize)
        if not isinstance(unit_norm_init, bool):
            raise TypeError(f"unit_norm_init must be a bool, got {unit_norm_init!r}")
        self.unit_norm_init = unit_norm_init
        refuse_tied_embeddings("EmbeddingRepresentationConfig", kwargs)
        super().__init__(**kwargs)


def _row_norm(value: object, normalize: bool) -> float | None:
    """``value`` as a positive finite float, or ``None``."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, SupportsFloat):
        raise TypeError(f"row_norm must be None or a real number, got {value!r}")
    number = float(value)
    if not (math.isfinite(number) and number > 0):
        raise ValueError(f"row_norm must be positive and finite, got {number}")
    if not normalize:
        raise ValueError(
            "row_norm sets the norm of normalised rows; it needs normalize=True"
        )
    return number
