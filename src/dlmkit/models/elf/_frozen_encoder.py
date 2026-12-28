"""What a model of ELF does with its frozen T5 encoder and its unembedding
(private): the checks of the configuration's fields for them, holding the
encoder by reference or by weight, reading it, and the two directions between
tokens and the encoder's space.
"""

import math
import re
from collections.abc import Collection, Mapping
from typing import Any, ClassVar, Self, SupportsFloat, cast

import torch
from torch import Tensor
from transformers import PreTrainedModel
from transformers.models.t5.configuration_t5 import T5Config
from transformers.models.t5.modeling_t5 import T5EncoderModel

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models._loading import hub_options, load_with_info

T5_SMALL_SOURCE = "google-t5/t5-small"
"""The Hub repository of the T5-small encoder that ELF-B embeds text with."""

T5_SMALL_REVISION = "df1b051c49625cf57a3d0d8d3863ed4d13564fe4"
"""The revision of ``T5_SMALL_SOURCE`` that ELF-B was checked with."""

T5_SMALL_ENCODER: Mapping[str, Any] = {
    "vocab_size": 32128,
    "d_model": 512,
    "d_kv": 64,
    "d_ff": 2048,
    "num_layers": 6,
    "num_heads": 8,
    "relative_attention_num_buckets": 32,
    "dropout_rate": 0.1,
    "layer_norm_epsilon": 1e-6,
    "initializer_factor": 1.0,
    "is_encoder_decoder": True,
    "pad_token_id": 0,
    "eos_token_id": 1,
    "decoder_start_token_id": 0,
}
"""The structural fields of the configuration of ``T5_SMALL_SOURCE`` at
``T5_SMALL_REVISION``; the fields for generation and the list of
architectures are left out (the encoder does not read them)."""


def _finite(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, SupportsFloat):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return number


def latent_scalars(mean: object, std: object) -> tuple[float, float]:
    """``latent_mean`` and ``latent_std`` as floats, checked.

    Raises:
        TypeError: If one is not a real number.
        ValueError: If one is not finite, or ``std`` is not positive.
    """
    scalars = _finite("latent_mean", mean), _finite("latent_std", std)
    if scalars[1] <= 0:
        raise ValueError(f"latent_std must be positive, got {std!r}")
    return scalars


def check_random_encoder_flag(value: object) -> bool:
    """``allow_random_encoder``, checked.

    Raises:
        TypeError: If it is not a bool.
    """
    if not isinstance(value, bool):
        raise TypeError(f"allow_random_encoder must be a bool, got {value!r}")
    return value


def check_encoder_revision(source: object, revision: object) -> None:
    """Check ``encoder_revision`` against ``encoder_source``.

    Raises:
        ValueError: If a revision is given without a source.
    """
    if revision is not None and source is None:
        raise ValueError("encoder_revision was given without encoder_source")


def encoder_config(encoder: T5Config | Mapping[str, Any] | None) -> T5Config:
    """The encoder's configuration: T5-small's for ``None``, the one given, or
    the one built from the contents of its ``config.json``.

    Raises:
        ValueError: If it is not a T5 configuration.
    """
    if encoder is None:
        return T5Config(**T5_SMALL_ENCODER)
    if isinstance(encoder, Mapping):
        fields = dict(encoder)
        model_type = fields.pop("model_type", "t5")
        if model_type != "t5":
            raise ValueError(
                f"the encoder must be a T5 configuration, got {model_type!r}"
            )
        return T5Config(**fields)
    if not isinstance(encoder, T5Config):
        raise ValueError(
            f"the encoder must be a T5 configuration, got {type(encoder).__name__}"
        )
    return encoder


_ENCODER_KEY = re.compile(r"(^|\.)encoder\.")
"""A key of the representation's encoder, with or without a prefix."""


def _mark_encoder_loaded(module: "FrozenEncoderModel", incompatible: Any) -> None:
    """After ``load_state_dict``: the encoder holds loaded weights when none of
    its keys was missing."""
    if not any(_ENCODER_KEY.search(key) for key in incompatible.missing_keys):
        module.encoder_loaded = True


# Positions per chunk of ``FrozenEncoderModel.unembed``: one chunk's float32
# logits over ELF-B's 32,100 tokens take about 1.05 GB.
_UNEMBED_CHUNK = 8192


class FrozenEncoderModel(PreTrainedModel):
    """A ``PreTrainedModel`` with a frozen T5 encoder as its child
    ``encoder``, and an unembedding.

    A subclass sets ``encoder``, ``embedding_dim`` (the encoder's width),
    ``latent_mean`` and ``latent_std``, builds its other layers, ends its
    ``__init__`` with :meth:`finish_init` (in place of ``post_init()``) and
    defines :meth:`_unembedded`. Its configuration has
    ``encoder_source``, ``encoder_revision`` and ``allow_random_encoder``.
    """

    encoder: T5EncoderModel
    encoder_loaded: bool
    embedding_dim: int
    latent_mean: float
    latent_std: float
    _config_name: ClassVar[str]
    """The name of the configuration class, for the messages."""

    def finish_init(self) -> None:
        """``post_init()``, with a referenced encoder left out of the save
        and of the loading report, and the encoder frozen and counted as not
        loaded."""
        config: Any = self.config
        if config.encoder_source is not None:
            # Matched exactly by save_pretrained, and by regex on loading.
            self._keys_to_ignore_on_save = [
                f"encoder.{name}" for name in self.encoder.state_dict()
            ]
            self._keys_to_ignore_on_load_missing = [r"(^|\.)encoder\."]
        self.post_init()
        # Whether the encoder holds pretrained weights (read from the
        # reference, a checkpoint or a state dict); encode refuses random ones.
        self.encoder_loaded = False
        self.register_load_state_dict_post_hook(_mark_encoder_loaded)
        if config.encoder_source is not None:
            # The referenced encoder is not in a checkpoint of this model, so
            # transformers would report its tied embedding as corrupted on
            # loading; load_encoder ties it again before reading the weights.
            self.all_tied_weights_keys = {}
        self.freeze_encoder()

    def _unembedded(self, y: Tensor) -> Tensor:
        """The float32 logits of ``y``, called with autocast off."""
        raise NotImplementedError

    def freeze_encoder(self) -> None:
        """Make the encoder frozen: no gradients and evaluation mode.

        Loading resets ``requires_grad`` of every parameter, so
        ``from_pretrained`` calls this again after loading.
        """
        self.encoder.requires_grad_(False)
        self.encoder.eval()

    def load_encoder(
        self, source: str | None = None, revision: str | None = None, **kwargs: Any
    ) -> None:
        """Read the encoder's weights from a pretrained T5.

        Args:
            source: A Hub repository or a local directory; by default
                ``config.encoder_source``. Passing one does not change the
                configuration (a local copy of the configured source, for
                instance).
            revision: The revision to read; by default
                ``config.encoder_revision`` (when ``source`` is not given).
            **kwargs: Passed to ``T5EncoderModel.from_pretrained`` (``token``,
                ``local_files_only``, ...).

        Raises:
            IncompatibleComponentsError: If a weight of the encoder is on the
                meta device (offloaded): the values read would be lost.
            OSError: If the source cannot be read.
            ValueError: If the source lacks some of the encoder's weights.
            ValueError: If neither ``source`` nor ``config.encoder_source`` is
                given.
        """
        if source is None:
            revision = self.config.encoder_revision if revision is None else revision
        where = self.config.encoder_source if source is None else source
        if where is None:
            raise ValueError("no encoder source: give one or set encoder_source")
        # A copy into a meta tensor does nothing, without an error, and does
        # not reach the values that an offloading hook holds for it.
        if any(weight.is_meta for weight in self.encoder.parameters()):
            raise IncompatibleComponentsError(
                f"{type(self).__name__} cannot read its encoder from {where!r} "
                "while weights of the encoder are on the meta device, where "
                "offloading leaves them: the values read would be lost. Load the "
                "model with a device_map that keeps encoder in memory, on the "
                "device the model runs on (not on 'disk', nor on 'cpu' when other "
                "modules are on a GPU)"
            )
        if revision is not None:
            kwargs["revision"] = revision
        try:
            result = T5EncoderModel.from_pretrained(
                where, output_loading_info=True, **kwargs
            )
        except OSError as error:
            raise OSError(
                f"cannot read the frozen T5 encoder of {type(self).__name__} from "
                f"{where!r} (revision {revision or 'default'}): {error}"
            ) from error
        # With output_loading_info, transformers returns (model, info).
        loaded, info = cast(tuple[T5EncoderModel, dict[str, Any]], result)
        missing = sorted(info["missing_keys"])
        if missing:
            raise ValueError(
                f"the T5 encoder at {where!r} (revision {revision or 'default'}) "
                f"lacks the weights {missing}; it would be partly random"
            )
        self.encoder.tie_weights()
        state = loaded.state_dict()
        target = self.encoder.state_dict()
        with torch.no_grad():
            for name, tensor in target.items():
                tensor.copy_(state[name])
        self.encoder_loaded = True
        self.freeze_encoder()

    def load_referenced_weights(
        self, missing_keys: Collection[str] | None = None, **kwargs: Any
    ) -> None:
        """Read the referenced encoder (when ``config.encoder_source`` is set)
        and freeze the encoder again.

        Called after loading by ``from_pretrained``, with the keys the
        checkpoint lacked (relative to this model): an encoder that is part of
        the weights counts as loaded when none of its keys was missing. Call it
        without ``missing_keys`` after building the model from a configuration
        that references an encoder.

        Args:
            missing_keys: The keys of this model that a checkpoint just loaded
                lacked, or ``None`` when no checkpoint was loaded.
            **kwargs: Passed to :meth:`load_encoder` (``token``,
                ``cache_dir``, ``local_files_only``, ...).
        """
        if self.config.encoder_source is not None:
            self.load_encoder(**kwargs)
        elif missing_keys is not None and not any(
            _ENCODER_KEY.search(key) for key in missing_keys
        ):
            self.encoder_loaded = True
        self.freeze_encoder()

    @classmethod
    def from_pretrained(cls, *args: Any, **kwargs: Any) -> Any:
        """``PreTrainedModel.from_pretrained``, then
        :meth:`load_referenced_weights`.

        ``cache_dir``, ``token``, ``local_files_only`` and ``proxies`` are
        passed on to the reading of a referenced encoder; ``revision`` is not
        (it names the revision of this checkpoint, and the encoder has its
        own, ``config.encoder_revision``). With ``output_loading_info=True``
        the result is ``(model, loading_info)``, as transformers returns it.
        """
        model, info = load_with_info(super().from_pretrained, args, kwargs)
        model.load_referenced_weights(
            missing_keys=info["missing_keys"], **hub_options(kwargs)
        )
        return (model, info) if kwargs.get("output_loading_info") else model

    def train(self, mode: bool = True) -> Self:
        """Set the mode of the unembedding; the encoder stays in evaluation."""
        super().train(mode)
        self.encoder.eval()
        return self

    def encode(self, input_ids: Tensor, attention_mask: Tensor | None = None) -> Tensor:
        """Normalised encoder states, ``[B, L]`` long -> ``[B, L, D]``, in the
        encoder's dtype.

        ``attention_mask`` (``[B, L]``, true at the tokens to attend to) is
        passed to the encoder.

        Raises:
            RuntimeError: If the encoder still has random weights (built from
                a configuration and not loaded), unless the configuration sets
                ``allow_random_encoder``.

        The guard catches a model built from a configuration (a preset, say)
        and used without loading its referenced encoder. It does not verify
        the provenance of weights already stored in a checkpoint, nor a later
        partial ``load_state_dict(strict=False)``.
        """
        if not (self.encoder_loaded or self.config.allow_random_encoder):
            raise RuntimeError(self._random_encoder_message())
        mask = None if attention_mask is None else attention_mask.long()
        with torch.no_grad():
            # The last hidden state, by position: under config.return_dict False
            # transformers' T5 encoder gives a tuple whatever it is asked for.
            hidden = self.encoder(input_ids=input_ids, attention_mask=mask)[0]
        return (hidden - self.latent_mean) / self.latent_std

    def _random_encoder_message(self) -> str:
        source = self.config.encoder_source
        if source is None:
            how = (
                "its weights are part of the model and were not loaded; load the "
                "model with from_pretrained, or its state dict with load_state_dict"
            )
        else:
            revision = self.config.encoder_revision or "the default branch"
            how = (
                f"its weights are referenced ({source!r} at {revision}) and not "
                "read yet; call model.load_referenced_weights() (from_pretrained "
                "does it)"
            )
        return (
            f"the frozen T5 encoder of {type(self).__name__} has random weights: "
            f"{how}. Set allow_random_encoder=True in {self._config_name} to "
            "use random weights on purpose (tests)"
        )

    def unembed_logits(self, y: Tensor) -> Tensor:
        """Logits ``y U^T + c``, ``[B, L, D]`` -> ``[B, L, V]``, in float32 with
        autocast off.

        Raises:
            ValueError: If the last dimension of ``y`` is not ``embedding_dim``.
        """
        if y.shape[-1] != self.embedding_dim:
            raise ValueError(
                f"y has width {y.shape[-1]}, but the unembedding takes width "
                f"{self.embedding_dim}"
            )
        with torch.autocast(device_type=y.device.type, enabled=False):
            return self._unembedded(y)

    def unembed(self, y: Tensor) -> Tensor:
        """The most likely tokens, ``[B, L, D]`` -> ``[B, L]`` long.

        The positions go through :meth:`unembed_logits` in chunks, so that the
        peak memory is one chunk's logits; a position whose largest logits are
        nearly tied may resolve differently than one product would.
        """
        if y.shape[-1] != self.embedding_dim:
            raise ValueError(
                f"y has width {y.shape[-1]}, but the unembedding takes width "
                f"{self.embedding_dim}"
            )
        rows = y.reshape(-1, y.shape[-1])
        tokens = torch.empty(rows.shape[0], dtype=torch.int64, device=y.device)
        for start in range(0, rows.shape[0], _UNEMBED_CHUNK):
            chunk = rows[start : start + _UNEMBED_CHUNK]
            logits = self.unembed_logits(chunk)
            tokens[start : start + chunk.shape[0]] = logits.argmax(dim=-1)
        return tokens.reshape(y.shape[:-1])
