"""Every built-in model can initialise every weight and buffer that loading
leaves to its initialisation rules.

transformers' own common model tests check this for its models: a model
read from an empty state dict, so that every weight is missing and comes
from the rules called at loading, must equal the model built directly with
the same draws; and a model built on the meta device and initialised with
``init_weights`` must have the buffers of one built directly. These tests
apply the same two comparisons, exactly, to DLMKit's networks,
representations and composed models with tiny configurations.
"""

import copy
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from typing import Any

import pytest
import torch
from torch import Tensor
from transformers import PreTrainedConfig, PreTrainedModel

from dlmkit.models import (
    DDiTConfig,
    DDiTModel,
    DiffusionLanguageModel,
    DreamConfig,
    DreamModel,
    ELFConfig,
    ELFModel,
    ELFRepresentation,
    ELFRepresentationConfig,
    EmbeddingRepresentation,
    EmbeddingRepresentationConfig,
    LLaDAConfig,
    LLaDAModel,
    NemotronDiffusionConfig,
    NemotronDiffusionModel,
    TransformerConfig,
    TransformerModel,
    bd3lm_config,
    diffucoder_config,
    dream_config,
    llada_config,
    nemotron_diffusion_config,
)
from tests.support.golden_models import CASES, TINY_T5, VOCAB

SIZES: dict[str, Any] = {"hidden_size": 32, "num_layers": 2, "num_heads": 2}
MASK = VOCAB - 1
PORT_SIZES: dict[str, Any] = {
    "vocab_size": VOCAB,
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "mask_token_id": MASK,
}


def _llada() -> LLaDAConfig:
    return LLaDAConfig(**PORT_SIZES)


def _dream() -> DreamConfig:
    return DreamConfig(
        **PORT_SIZES,
        num_key_value_heads=2,
        bos_token_id=0,
        eos_token_id=0,
        pad_token_id=0,
    )


def _nemotron() -> NemotronDiffusionConfig:
    return NemotronDiffusionConfig(**PORT_SIZES, num_key_value_heads=2, head_dim=8)


# The ELF encoder is transformers' T5EncoderModel nested inside a DLMKit
# model. Its rules for T5Attention and the T5 feed-forward modules are
# written on those parent modules, which have no parameters of their own.
# transformers 5.26 runs them when the nested model initialises itself at
# construction, but at loading it initialises the whole tree with the outer
# model's setting for code defined outside the transformers package, which
# skips a module without parameters or buffers of its own: the missing
# encoder weights are then written by the generic rule of their own layers,
# with another spread. The encoder is meant to hold weights read from T5 (a
# random one is refused by ``encode`` unless ``allow_random_encoder``), so
# its values are left out of the comparison; its keys are still compared.
_T5_ENCODER = "encoder."

MODELS: dict[
    str, tuple[type[PreTrainedModel], Callable[[], PreTrainedConfig], str | None]
] = {
    "ddit": (
        DDiTModel,
        lambda: DDiTConfig(vocab_size=VOCAB, cond_dim=16, **SIZES),
        None,
    ),
    "ddit_time": (
        DDiTModel,
        lambda: DDiTConfig(
            vocab_size=VOCAB, cond_dim=16, time_conditioning=True, **SIZES
        ),
        None,
    ),
    "ddit_continuous": (
        DDiTModel,
        lambda: DDiTConfig(
            embedding_dim=8, cond_dim=16, time_conditioning=True, **SIZES
        ),
        None,
    ),
    "transformer": (
        TransformerModel,
        lambda: TransformerConfig(vocab_size=VOCAB, **SIZES),
        None,
    ),
    "transformer_continuous": (
        TransformerModel,
        lambda: TransformerConfig(embedding_dim=8, **SIZES),
        None,
    ),
    "elf_network": (
        ELFModel,
        lambda: ELFConfig(
            embedding_dim=8, max_position_embeddings=16, bottleneck_dim=4, **SIZES
        ),
        None,
    ),
    "llada": (LLaDAModel, _llada, None),
    "dream": (DreamModel, _dream, None),
    "nemotron_diffusion": (NemotronDiffusionModel, _nemotron, None),
    "embedding_representation": (
        EmbeddingRepresentation,
        lambda: EmbeddingRepresentationConfig(VOCAB, 8),
        None,
    ),
    "elf_representation": (
        ELFRepresentation,
        lambda: ELFRepresentationConfig(
            encoder=TINY_T5, vocab_size=60, allow_random_encoder=True
        ),
        _T5_ENCODER,
    ),
    **{
        f"model_{name}": (
            DiffusionLanguageModel,
            build,
            "representation." + _T5_ENCODER if name == "elf" else None,
        )
        for name, build in CASES.items()
    },
    "model_llada": (
        DiffusionLanguageModel,
        lambda: llada_config(network=_llada()),
        None,
    ),
    "model_dream": (
        DiffusionLanguageModel,
        lambda: dream_config(network=_dream()),
        None,
    ),
    "model_diffucoder": (
        DiffusionLanguageModel,
        lambda: diffucoder_config(network=_dream()),
        None,
    ),
    "model_nemotron_diffusion": (
        DiffusionLanguageModel,
        lambda: nemotron_diffusion_config(network=_nemotron()),
        None,
    ),
    "model_bd3lm": (
        DiffusionLanguageModel,
        lambda: bd3lm_config(vocab_size=VOCAB, cond_dim=16, **SIZES),
        None,
    ),
}


@pytest.fixture
def same_draws_per_module(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reseed torch before transformers initialises each module, so that a
    module's rule draws the same values whenever and wherever it runs."""
    initialise = PreTrainedModel._initialize_weights

    def reseeded(self: PreTrainedModel, *args: Any, **kwargs: Any) -> None:
        torch.manual_seed(0)
        initialise(self, *args, **kwargs)

    monkeypatch.setattr(PreTrainedModel, "_initialize_weights", reseeded)


def _differing(
    built: Mapping[str, Tensor], other: Mapping[str, Tensor], excluded: str | None
) -> list[str]:
    assert sorted(built) == sorted(other)
    return sorted(
        name
        for name, value in built.items()
        if not (excluded and name.startswith(excluded))
        and not torch.equal(value, other[name])
    )


@pytest.mark.parametrize("name", sorted(MODELS))
def test_weights_missing_from_an_empty_checkpoint_are_initialised_as_at_construction(
    name: str, same_draws_per_module: None
) -> None:
    model_class, make_config, excluded = MODELS[name]
    config = make_config()
    built = model_class(copy.deepcopy(config))
    loaded = model_class.from_pretrained(
        None, config=copy.deepcopy(config), state_dict={}
    )
    on_meta = [
        key
        for key, tensor in [*loaded.named_parameters(), *loaded.named_buffers()]
        if tensor.device.type == "meta"
    ]
    assert on_meta == []
    assert _differing(built.state_dict(), loaded.state_dict(), excluded) == []


@pytest.mark.parametrize("name", sorted(MODELS))
def test_init_weights_on_the_meta_device_gives_the_buffers_of_construction(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_class, make_config, _ = MODELS[name]
    config = make_config()
    # Built with transformers' initialisation of each module doing nothing,
    # the buffers hold the values the modules' constructors give them.
    with monkeypatch.context() as patch:
        patch.setattr(PreTrainedModel, "_initialize_weights", lambda *a, **k: None)
        built = model_class(copy.deepcopy(config))
    with torch.device("meta"):
        materialised = model_class(copy.deepcopy(config))
    materialised.to_empty(device="cpu")
    materialised.init_weights()
    assert (
        _differing(
            dict(built.named_buffers()), dict(materialised.named_buffers()), None
        )
        == []
    )


@contextmanager
def _uninitialised_memory_as_nan() -> Generator[None]:
    """Make torch fill uninitialised floating-point memory with NaN while the
    block runs, restoring the global settings afterwards."""
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    fill = bool(torch.utils.deterministic.fill_uninitialized_memory)  # ty: ignore[missing-attribute] - a property set on the module's class at import
    try:
        torch.use_deterministic_algorithms(True)
        torch.utils.deterministic.fill_uninitialized_memory = True  # ty: ignore[missing-attribute] - a property set on the module's class at import
        yield
    finally:
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)
        torch.utils.deterministic.fill_uninitialized_memory = fill  # ty: ignore[missing-attribute] - a property set on the module's class at import


def test_an_empty_checkpoint_gives_the_elf_encoder_another_spread() -> None:
    # What the comparison above leaves out for the ELF encoder: its weights
    # are written (no uninitialised memory), but a query projection follows
    # T5's rule, N(0, (d_model * d_kv)^-1), only when built; read from an
    # empty state dict it follows the generic rule of linear layers, whose
    # standard deviation is the T5 configuration's initializer_factor (1.0).
    config = ELFRepresentationConfig(
        encoder=TINY_T5, vocab_size=60, allow_random_encoder=True
    )
    torch.manual_seed(0)
    built = ELFRepresentation(copy.deepcopy(config))
    with _uninitialised_memory_as_nan():
        loaded = ELFRepresentation.from_pretrained(
            None, config=copy.deepcopy(config), state_dict={}
        )
    for name, value in loaded.state_dict().items():
        assert not (value.is_floating_point() and bool(value.isnan().any())), name
    query = "encoder.encoder.block.0.layer.0.SelfAttention.q.weight"
    samples = built.state_dict()[query].numel()
    # The sample standard deviation of n normal draws has a relative standard
    # error of about 1 / sqrt(2n); five of them bound a failure far below 1%.
    tolerance = 5 / (2 * samples) ** 0.5
    t5 = built.encoder.config
    t5_rule = (t5.d_model * t5.d_kv) ** -0.5
    built_std = float(built.state_dict()[query].std())
    loaded_std = float(loaded.state_dict()[query].std())
    assert abs(built_std / t5_rule - 1) <= tolerance
    assert t5.initializer_factor == 1.0
    assert abs(loaded_std / t5.initializer_factor - 1) <= tolerance
