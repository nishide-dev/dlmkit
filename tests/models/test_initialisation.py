"""Every built-in model can initialise every weight and buffer that loading
leaves to its initialisation rules.

transformers' own common model tests check this for its models: a model
read from an empty state dict, so that every weight is missing and comes
from the rules called at loading, must equal the model built directly with
the same draws; and a model built on the meta device and initialised with
``init_weights`` must have the buffers of one built directly. These tests
apply the same two kinds of comparison to DLMKit's networks,
representations and composed models with tiny configurations, with the
attention and feed-forward values of ELF's encoder excluded from the weight
comparison as described below.
"""

import copy
import math
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from typing import Any

import pytest
import torch
from torch import Tensor, nn
from transformers import PreTrainedConfig, PreTrainedModel
from transformers.models.ministral3 import Ministral3Config, Ministral3ForCausalLM
from transformers.models.qwen2 import Qwen2Config, Qwen2ForCausalLM

from dlmkit.models import (
    DDiTConfig,
    DDiTModel,
    DiffusionGemmaConfig,
    DiffusionGemmaModel,
    DiffusionLanguageModel,
    DreamConfig,
    DreamModel,
    ELFConfig,
    ELFModel,
    ELFRepresentation,
    ELFRepresentationConfig,
    EmbeddingRepresentation,
    EmbeddingRepresentationConfig,
    FLUNGConfig,
    FLUNGModel,
    LLaDAConfig,
    LLaDAModel,
    NemotronDiffusionConfig,
    NemotronDiffusionModel,
    NemotronSigmaConfig,
    NemotronSigmaModel,
    TransformerConfig,
    TransformerModel,
    bd3lm_config,
    diffucoder_config,
    dream_config,
    flung_8b_config,
    llada_config,
    nemotron_diffusion_config,
    nemotron_sigma_config,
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


def _nemotron_sigma() -> NemotronSigmaConfig:
    sizes = {key: value for key, value in PORT_SIZES.items() if key != "mask_token_id"}
    return NemotronSigmaConfig(**sizes, num_key_value_heads=2, head_dim=8)


def _diffusion_gemma() -> DiffusionGemmaConfig:
    return DiffusionGemmaConfig(
        text_config={
            "vocab_size": VOCAB,
            "hidden_size": 32,
            "intermediate_size": 48,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "global_head_dim": 16,
            "num_global_key_value_heads": 1,
            "sliding_window": 8,
            "layer_types": ["sliding_attention", "full_attention"],
            "num_experts": 4,
            "top_k_experts": 2,
            "moe_intermediate_size": 16,
            "max_position_embeddings": 64,
        }
    )


# The ELF encoder is transformers' T5EncoderModel nested inside a DLMKit
# model. Its rules for the weights of T5Attention and of the T5 feed-forward
# module are written on those parent modules, which have no parameters of
# their own. transformers 5.26 runs them when the nested model initialises
# itself at construction, but at loading it initialises the whole tree with
# the outer model's setting for code defined outside the transformers
# package, which skips a module without parameters or buffers of its own:
# these missing weights are then written by the generic rule of their own
# layers instead. The encoder is meant to hold weights read from
# T5 (a random one is refused by ``encode`` unless ``allow_random_encoder``),
# so exactly these values, named below for the tiny T5 of two blocks, are left
# out of the comparison; the encoder's other values (the shared embedding,
# the layer norms) and every key are still compared.
_T5_RULES_ON_PARENTS = tuple(
    f"encoder.encoder.block.{block}.layer.{name}.weight"
    for block in range(2)
    for name in (
        *(f"0.SelfAttention.{projection}" for projection in "qkvo"),
        *(("0.SelfAttention.relative_attention_bias",) if block == 0 else ()),
        "1.DenseReluDense.wi",
        "1.DenseReluDense.wo",
    )
)

MODELS: dict[
    str,
    tuple[type[PreTrainedModel], Callable[[], PreTrainedConfig], tuple[str, ...]],
] = {
    "ddit": (
        DDiTModel,
        lambda: DDiTConfig(vocab_size=VOCAB, cond_dim=16, **SIZES),
        (),
    ),
    "ddit_time": (
        DDiTModel,
        lambda: DDiTConfig(
            vocab_size=VOCAB, cond_dim=16, time_conditioning=True, **SIZES
        ),
        (),
    ),
    "ddit_continuous": (
        DDiTModel,
        lambda: DDiTConfig(
            embedding_dim=8, cond_dim=16, time_conditioning=True, **SIZES
        ),
        (),
    ),
    "transformer": (
        TransformerModel,
        lambda: TransformerConfig(vocab_size=VOCAB, **SIZES),
        (),
    ),
    "transformer_continuous": (
        TransformerModel,
        lambda: TransformerConfig(embedding_dim=8, **SIZES),
        (),
    ),
    "elf_network": (
        ELFModel,
        lambda: ELFConfig(
            embedding_dim=8, max_position_embeddings=16, bottleneck_dim=4, **SIZES
        ),
        (),
    ),
    "llada": (LLaDAModel, _llada, ()),
    "dream": (DreamModel, _dream, ()),
    "nemotron_diffusion": (NemotronDiffusionModel, _nemotron, ()),
    "diffusion_gemma": (DiffusionGemmaModel, _diffusion_gemma, ()),
    "nemotron_sigma": (NemotronSigmaModel, _nemotron_sigma, ()),
    "flung": (
        FLUNGModel,
        lambda: FLUNGConfig(vocab_size=VOCAB, intermediate_size=48, **SIZES),
        (),
    ),
    "embedding_representation": (
        EmbeddingRepresentation,
        lambda: EmbeddingRepresentationConfig(VOCAB, 8),
        (),
    ),
    "elf_representation": (
        ELFRepresentation,
        lambda: ELFRepresentationConfig(
            encoder=TINY_T5, vocab_size=60, allow_random_encoder=True
        ),
        _T5_RULES_ON_PARENTS,
    ),
    **{
        f"model_{name}": (
            DiffusionLanguageModel,
            build,
            tuple(f"representation.{key}" for key in _T5_RULES_ON_PARENTS)
            if name == "elf"
            else (),
        )
        for name, build in CASES.items()
    },
    "model_llada": (
        DiffusionLanguageModel,
        lambda: llada_config(network=_llada()),
        (),
    ),
    "model_dream": (
        DiffusionLanguageModel,
        lambda: dream_config(network=_dream()),
        (),
    ),
    "model_diffucoder": (
        DiffusionLanguageModel,
        lambda: diffucoder_config(network=_dream()),
        (),
    ),
    "model_nemotron_diffusion": (
        DiffusionLanguageModel,
        lambda: nemotron_diffusion_config(network=_nemotron()),
        (),
    ),
    "model_bd3lm": (
        DiffusionLanguageModel,
        lambda: bd3lm_config(vocab_size=VOCAB, cond_dim=16, **SIZES),
        (),
    ),
    "model_nemotron_sigma": (
        DiffusionLanguageModel,
        lambda: nemotron_sigma_config(network=_nemotron_sigma()),
        (),
    ),
    "model_flung_8b": (
        DiffusionLanguageModel,
        lambda: flung_8b_config(
            network=FLUNGConfig(vocab_size=VOCAB, intermediate_size=48, **SIZES)
        ),
        (),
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
    built: Mapping[str, Tensor],
    other: Mapping[str, Tensor],
    excluded: tuple[str, ...] = (),
) -> list[str]:
    assert sorted(built) == sorted(other)
    # Every excluded name must exist, so that a renamed one cannot silently
    # empty the exclusion or leave it naming nothing.
    assert set(excluded) <= set(built)
    return sorted(
        name
        for name, value in built.items()
        if name not in excluded
        and (value.dtype != other[name].dtype or not torch.equal(value, other[name]))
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
    # Each excluded weight belongs to a layer whose rule T5 writes on a
    # parent without parameters of its own (attention or feed-forward).
    for key in excluded:
        parent = built.get_submodule(key.rsplit(".", 2)[0])
        assert type(parent).__name__ in {"T5Attention", "T5DenseActDense"}, key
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
        _differing(dict(built.named_buffers()), dict(materialised.named_buffers()))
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
    # What the comparison above leaves out for the ELF encoder: with
    # uninitialised memory filled with NaN, no floating-point state-dict
    # value contains NaN, but a query projection follows T5's rule,
    # N(0, (d_model * d_kv)^-1), only when built; read from an empty state
    # dict it has the spread of the generic rule of linear layers, the T5
    # configuration's initializer_factor (1.0).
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


# The ports keep the initialisation of their transformers family, not the
# rule of DiffusionNetwork (each layer's reset_parameters).


def _family_model(
    config: PreTrainedConfig,
    model_class: type[PreTrainedModel],
    config_class: type[PreTrainedConfig],
) -> PreTrainedModel:
    """The family's causal language model with the port's configuration."""
    fields = config.to_dict()
    for name in ("model_type", "architectures", "transformers_version"):
        fields.pop(name, None)
    return model_class(config_class(**fields))


FAMILIES: dict[
    str, tuple[Callable[[], PreTrainedConfig], type[PreTrainedModel], Any]
] = {
    "dream": (_dream, Qwen2ForCausalLM, Qwen2Config),
    "nemotron": (_nemotron, Ministral3ForCausalLM, Ministral3Config),
}
PRESETS: dict[str, Callable[..., Any]] = {
    "dream": dream_config,
    "nemotron": nemotron_diffusion_config,
    "llada": llada_config,
}
PORTS: dict[str, type[PreTrainedModel]] = {
    "dream": DreamModel,
    "nemotron": NemotronDiffusionModel,
    "llada": LLaDAModel,
}


def _port(name: str, config: PreTrainedConfig, nested: bool) -> nn.Module:
    torch.manual_seed(0)
    if nested:
        return DiffusionLanguageModel(PRESETS[name](network=config)).network
    return PORTS[name](config)


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("name", sorted(FAMILIES))
def test_a_port_on_a_family_initialises_as_the_familys_model(
    name: str, nested: bool
) -> None:
    """The same draws give the same weights as the family's causal language
    model, whose modules are built and initialised in the same order."""
    make_config, model_class, config_class = FAMILIES[name]
    port = _port(name, make_config(), nested)
    torch.manual_seed(0)
    family = _family_model(make_config(), model_class, config_class)
    expected = family.state_dict()
    actual = port.state_dict()
    assert set(actual) == set(expected)
    for key, value in expected.items():
        torch.testing.assert_close(actual[key], value, rtol=0, atol=0, msg=key)


@pytest.mark.parametrize("nested", [False, True])
def test_the_llada_port_initialises_by_transformers_default_rule(nested: bool) -> None:
    """transformers' default rule draws every linear and embedding weight from
    N(0, initializer_range^2); the layers' own rules (Kaiming uniform for a
    linear layer, N(0, 1) for an embedding) have a standard deviation five
    times larger or more at these sizes. For n draws, the sample mean has a
    standard error of sigma / sqrt(n) and the sample standard deviation one of
    about sigma / sqrt(2 n); both are allowed six of them."""
    config = _llada()
    sigma = config.initializer_range
    port = _port("llada", config, nested)
    checked = 0
    for name, module in port.named_modules():
        if not isinstance(module, nn.Linear | nn.Embedding):
            continue
        weight = module.weight.detach().double()
        n = weight.numel()
        assert abs(float(weight.mean())) < 6 * sigma / math.sqrt(n), name
        assert abs(float(weight.std()) - sigma) < 6 * sigma / math.sqrt(2 * n), name
        checked += 1
    assert checked == 1 + 2 * 7 + 1  # embedding, 7 linear layers per block, head
