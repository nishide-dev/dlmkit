"""The configuration of LLaDA under the publishers' field names (private)."""

import math
import operator
from typing import Any, SupportsFloat, SupportsIndex

from transformers import PreTrainedConfig

from dlmkit._validation import check_vocab_size, positive_int
from dlmkit.models._published import check_published
from dlmkit.models.llada.published import _LLADA_IGNORED, _LLADA_READ, _LLADA_REFUSED

LOADING_FIELDS = frozenset(
    {
        "attn_implementation",
        "dtype",
        "experts_implementation",
        "name_or_path",
        "num_labels",
        "output_attentions",
        "torch_dtype",
    }
)
"""The arguments transformers adds to the configuration's while loading
(``PreTrainedConfig.from_dict`` puts them into the dictionary it reads when
they are given to ``from_pretrained``). They are handed to
``PreTrainedConfig``."""

SAVED_FIELDS = frozenset({"dtype", "exact_attention_kernel", "tie_word_embeddings"})
"""The fields this configuration's ``save_pretrained`` writes that a
publisher's ``config.json`` does not have."""

# The publishers' fields that describe the file, not the network: kept by
# transformers itself (architectures, transformers_version, auto_map), or
# not stored (model_type is the class's, _name_or_path is set at loading).
_TRANSFORMERS_FIELDS = frozenset({"architectures", "transformers_version", "auto_map"})
_NOT_STORED = frozenset({"model_type", "_name_or_path"})


def _positive_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, SupportsFloat):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not (math.isfinite(number) and number > 0):
        raise ValueError(f"{name} must be finite and above 0, got {value!r}")
    return number


def _token_id(name: str, value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, SupportsIndex):
        raise TypeError(f"{name} must be an integer or None, got {value!r}")
    return operator.index(value)


def _flag(name: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise TypeError(f"{name} must be a bool, got {value!r}")
    return value


class LLaDAConfig(PreTrainedConfig):
    """The configuration of the LLaDA network under the publishers' field
    names (``model_type`` ``"llada"``), as in the ``config.json`` of the
    published LLaDA-8B models; the defaults are their values.

    The fields are stored under the publishers' names (``d_model``,
    ``n_layers``, ``n_heads``, ``n_kv_heads``, ``mlp_hidden_size``,
    ``mlp_ratio``, ``embedding_size``, ``vocab_size``,
    ``max_sequence_length``, ``init_std`` ...), so the saved ``config.json``
    has them. transformers' standard names read and write them through
    ``attribute_map`` (``hidden_size``, ``num_hidden_layers``,
    ``num_attention_heads``, ``num_key_value_heads``,
    ``max_position_embeddings``, ``initializer_range``);
    ``intermediate_size`` is a property that is not saved.

    The arguments are accounted for as the conversion of a published
    configuration accounts for the fields of a published ``config.json``:

    - the publishers' fields are read, checked (and refused unless at the
      value of the published models, which the network implements), or
      ignored as irrelevant to the network, by the same rules and with the
      same errors;
    - the arguments transformers adds while loading (:data:`LOADING_FIELDS`)
      go to ``PreTrainedConfig``;
    - the fields this configuration's own save writes and a publisher's file
      lacks (:data:`SAVED_FIELDS`): ``exact_attention_kernel`` (a bool),
      ``tie_word_embeddings`` (only False: the network's output layer is not
      tied, as in the published models) and ``dtype``;
    - any other argument is refused, since it may change the network.

    The configuration cannot tell whether its arguments come from a
    publisher's file or from its own save: a publisher's file with a field
    of the last two groups is accepted.

    Raises:
        TypeError: If a size is not an integer or a real number, or a flag
            is not a bool.
        ValueError: If a checked field has another value, an argument is
            unknown, a size is out of range, the heads do not divide the
            widths, the mask token is outside the vocabulary, a standard name
            and its publisher's field are both given with different values,
            or ``tie_word_embeddings`` is True.
    """

    model_type = "llada"
    attribute_map = {  # noqa: RUF012 - transformers reads it as a class attribute
        "hidden_size": "d_model",
        "num_hidden_layers": "n_layers",
        "num_attention_heads": "n_heads",
        "num_key_value_heads": "n_kv_heads",
        "max_position_embeddings": "max_sequence_length",
        "initializer_range": "init_std",
    }

    def __init__(
        self,
        *,
        d_model: int = 4096,
        n_layers: int = 32,
        n_heads: int = 32,
        n_kv_heads: int | None = None,
        mlp_hidden_size: int | None = 12288,
        mlp_ratio: int = 4,
        embedding_size: int | None = 126464,
        vocab_size: int = 126464,
        max_sequence_length: int = 4096,
        rms_norm_eps: float = 1e-5,
        rope_theta: float = 500000.0,
        rope_full_precision: bool = True,
        mask_token_id: int = 126336,
        pad_token_id: int | None = 126081,
        eos_token_id: int | None = 126081,
        init_std: float = 0.02,
        exact_attention_kernel: bool = True,
        tie_word_embeddings: bool = False,
        **kwargs: Any,
    ) -> None:
        given = {
            "d_model": d_model,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "n_kv_heads": n_kv_heads,
            "max_sequence_length": max_sequence_length,
            "init_std": init_std,
        }
        # A standard name is taken when its field is at its default or has
        # the same value.
        defaults = LLaDAConfig.__init__.__kwdefaults__ or {}
        for standard, field in self.attribute_map.items():
            if standard in kwargs:
                value = kwargs.pop(standard)
                if given[field] != defaults.get(field) and given[field] != value:
                    raise ValueError(
                        f"{standard} ({value!r}) and {field} ({given[field]!r}) "
                        "name the same field with different values"
                    )
                given[field] = value
        loading = {key: kwargs.pop(key) for key in LOADING_FIELDS & set(kwargs)}
        if tie_word_embeddings is not False:
            raise ValueError(
                f"tie_word_embeddings must be False (the LLaDA network's output "
                f"layer is not tied to its input embedding), got "
                f"{tie_word_embeddings!r}"
            )
        check_published(kwargs, _LLADA_READ, _LLADA_REFUSED, _LLADA_IGNORED)

        self.d_model = positive_int("d_model", given["d_model"])
        self.n_layers = positive_int("n_layers", given["n_layers"])
        heads = positive_int("n_heads", given["n_heads"])
        kv_heads = (
            heads
            if given["n_kv_heads"] is None
            else positive_int("n_kv_heads", given["n_kv_heads"])
        )
        if self.d_model % heads != 0 or (self.d_model // heads) % 2 != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be n_heads ({heads}) times an even "
                "per-head dimension"
            )
        if heads % kv_heads != 0:
            raise ValueError(f"n_kv_heads ({kv_heads}) must divide n_heads ({heads})")
        self.n_heads = heads
        self.n_kv_heads = kv_heads
        self.mlp_ratio = positive_int("mlp_ratio", mlp_ratio)
        self.mlp_hidden_size = (
            None
            if mlp_hidden_size is None
            else positive_int("mlp_hidden_size", mlp_hidden_size)
        )
        self.vocab_size = check_vocab_size(vocab_size)
        self.embedding_size = (
            None if embedding_size is None else check_vocab_size(embedding_size)
        )
        self.max_sequence_length = positive_int(
            "max_sequence_length", given["max_sequence_length"]
        )
        self.rms_norm_eps = _positive_float("rms_norm_eps", rms_norm_eps)
        self.rope_theta = _positive_float("rope_theta", rope_theta)
        self.rope_full_precision = _flag("rope_full_precision", rope_full_precision)
        mask = _token_id("mask_token_id", mask_token_id)
        if mask is None or not 0 <= mask < self.network_vocab_size:
            raise ValueError(
                f"mask_token_id ({mask}) must be in "
                f"[0, {self.network_vocab_size}) (the embedding size)"
            )
        self.mask_token_id = mask
        self.pad_token_id = _token_id("pad_token_id", pad_token_id)
        self.eos_token_id = _token_id("eos_token_id", eos_token_id)
        self.init_std = _positive_float("init_std", given["init_std"])
        self.exact_attention_kernel = _flag(
            "exact_attention_kernel", exact_attention_kernel
        )
        self.tie_word_embeddings = False
        passed = dict(loading)
        for key, value in kwargs.items():
            if key in _TRANSFORMERS_FIELDS:
                passed[key] = value
            elif key not in _NOT_STORED:
                # A checked or an ignored field of the publishers, kept under
                # its name and value so that the saved file has it.
                setattr(self, key, value)
        super().__init__(**passed)

    @property
    def network_vocab_size(self) -> int:
        """The size of the network's embedding and output layer:
        ``embedding_size``, else ``vocab_size``."""
        return self.embedding_size or self.vocab_size

    @property
    def intermediate_size(self) -> int:
        """The width of the feed-forward layer: ``mlp_hidden_size``, else
        ``mlp_ratio`` times ``d_model``."""
        return self.mlp_hidden_size or self.mlp_ratio * self.d_model
