"""The contracts of transformers' ``PreTrainedModel`` that every network and
representation keeps: the attention implementation it declares, the names
``save_pretrained`` writes, and resizing the vocabulary."""

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import AutoModel, PreTrainedConfig, PreTrainedModel

from dlmkit.models import (
    DDiTConfig,
    ELFConfig,
    ELFRepresentationConfig,
    EmbeddingRepresentationConfig,
    LLaDAConfig,
    TransformerConfig,
)
from tests.support.golden_models import TINY_T5

VOCAB = 64
SIZES: dict[str, Any] = {"hidden_size": 32, "num_layers": 2, "num_heads": 2}


def _ddit(**options: Any) -> DDiTConfig:
    return DDiTConfig(cond_dim=16, dropout=0.0, **SIZES, **options)


def _elf() -> ELFConfig:
    return ELFConfig(
        embedding_dim=8, max_position_embeddings=16, bottleneck_dim=4, **SIZES
    )


def _llada() -> LLaDAConfig:
    return LLaDAConfig(
        vocab_size=VOCAB,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=64,
        mask_token_id=VOCAB - 1,
    )


# The networks whose attention is a call of
# torch.nn.functional.scaled_dot_product_attention in DLMKit's own code.
SDPA_NETWORKS: dict[str, Callable[[], PreTrainedConfig]] = {
    "ddit": lambda: _ddit(vocab_size=VOCAB),
    "transformer": lambda: TransformerConfig(vocab_size=VOCAB, **SIZES),
    "elf": _elf,
    "llada": _llada,
}

# Every model with weights that DLMKit defines, except the composed one.
MODELS: dict[str, Callable[[], PreTrainedConfig]] = {
    **SDPA_NETWORKS,
    "ddit_continuous": lambda: _ddit(embedding_dim=8, time_conditioning=True),
    "transformer_continuous": lambda: TransformerConfig(embedding_dim=8, **SIZES),
    "embedding_representation": lambda: EmbeddingRepresentationConfig(
        vocab_size=VOCAB, embedding_dim=8
    ),
    "elf_representation": lambda: ELFRepresentationConfig(
        encoder=TINY_T5, vocab_size=60, allow_random_encoder=True
    ),
}


def _build(config: PreTrainedConfig, **options: Any) -> PreTrainedModel:
    torch.manual_seed(0)
    return AutoModel.from_config(config, **options)


@pytest.mark.parametrize("name", sorted(SDPA_NETWORKS))
def test_a_network_calling_sdpa_declares_it(name: str) -> None:
    network = _build(SDPA_NETWORKS[name]())
    assert network.config._attn_implementation == "sdpa"
    requested = _build(SDPA_NETWORKS[name](), attn_implementation="sdpa")
    assert requested.config._attn_implementation == "sdpa"


@pytest.mark.parametrize("implementation", ["eager", "flex_attention"])
@pytest.mark.parametrize("name", sorted(SDPA_NETWORKS))
def test_a_network_calling_sdpa_refuses_another_implementation(
    name: str, implementation: str
) -> None:
    with pytest.raises(ValueError, match="scaled_dot_product_attention"):
        _build(SDPA_NETWORKS[name](), attn_implementation=implementation)


@pytest.mark.parametrize("name", sorted(SDPA_NETWORKS))
def test_setting_another_implementation_never_records_it(name: str) -> None:
    # transformers either refuses the change or leaves a model whose
    # attention layers do not use its attention interface as it is (and logs
    # that); in neither case may the configuration name a kernel the network
    # does not run.
    network = _build(SDPA_NETWORKS[name]())
    try:
        network.set_attn_implementation("eager")
    except ValueError as error:
        assert "scaled_dot_product_attention" in str(error)
    assert network.config._attn_implementation == "sdpa"


@pytest.mark.parametrize("name", sorted(MODELS))
def test_saving_after_a_key_mapping_writes_the_models_own_names(
    name: str, tmp_path: Path
) -> None:
    model = _build(MODELS[name]())
    model.save_pretrained(tmp_path / "own")
    own = load_file(tmp_path / "own" / "model.safetensors")
    renamed = tmp_path / "renamed"
    model.save_pretrained(renamed)
    save_file(
        {f"published.{key}": value for key, value in own.items()},
        renamed / "model.safetensors",
        metadata={"format": "pt"},
    )
    loaded = type(model).from_pretrained(renamed, key_mapping={r"^published\.": ""})
    loaded.save_pretrained(tmp_path / "again")
    assert set(load_file(tmp_path / "again" / "model.safetensors")) == set(own)


RESIZABLE: dict[str, Callable[[], PreTrainedConfig]] = {
    "ddit": lambda: _ddit(vocab_size=VOCAB),
    "transformer": lambda: TransformerConfig(vocab_size=VOCAB, **SIZES),
}
NEW_VOCAB = VOCAB + 8


def _logits(network: PreTrainedModel) -> torch.Tensor:
    generator = torch.Generator().manual_seed(1)
    tokens = torch.randint(0, VOCAB, (2, 6), generator=generator)
    with torch.no_grad():
        return network(input_ids=tokens, timestep=torch.tensor([0.3, 0.7])).logits


def _trained(config: PreTrainedConfig) -> PreTrainedModel:
    """A network whose output layer is not zero (as it is when fresh), so
    that the logits of the original tokens say something."""
    network = _build(config).eval()
    generator = torch.Generator().manual_seed(2)
    with torch.no_grad():
        for parameter in network.get_output_embeddings().parameters():
            parameter.normal_(generator=generator)
    return network


@pytest.mark.parametrize("name", sorted(RESIZABLE))
def test_resizing_a_token_network_resizes_both_ends_and_the_configuration(
    name: str,
) -> None:
    network = _trained(RESIZABLE[name]())
    before = _logits(network)
    embedding = network.resize_token_embeddings(NEW_VOCAB)
    assert embedding is network.get_input_embeddings()
    assert embedding.weight.shape == (NEW_VOCAB, 32)
    head = network.get_output_embeddings()
    assert head.weight.shape == (NEW_VOCAB, 32)
    assert head.bias.shape == (NEW_VOCAB,)
    assert network.config.vocab_size == NEW_VOCAB
    assert network.vocab_size == NEW_VOCAB
    after = _logits(network)
    assert after.shape[-1] == NEW_VOCAB
    torch.testing.assert_close(after[..., :VOCAB], before, rtol=0, atol=0)


@pytest.mark.parametrize("name", sorted(RESIZABLE))
def test_rows_added_without_mean_resizing_follow_the_layers_rules(name: str) -> None:
    network = _trained(RESIZABLE[name]())
    network.resize_token_embeddings(NEW_VOCAB, mean_resizing=False)
    embedding = network.get_input_embeddings()
    assert isinstance(embedding, nn.Embedding)
    added = embedding.weight.detach()[VOCAB:]
    bound = 1 / math.sqrt(32)
    assert bool((added.abs() <= bound).all())
    # The rule's standard deviation is bound / sqrt(3); a quarter of the bound
    # is far below it for the 8 x 32 values drawn (and far above the spread
    # of rows drawn around the mean of the existing ones).
    assert float(added.std()) > bound / 4
    head = network.get_output_embeddings()
    assert bool((head.weight[VOCAB:] == 0).all())
    assert bool((head.bias[VOCAB:] == 0).all())


@pytest.mark.parametrize("name", sorted(RESIZABLE))
def test_a_resized_network_saves_and_reads_back(name: str, tmp_path: Path) -> None:
    network = _trained(RESIZABLE[name]())
    network.resize_token_embeddings(NEW_VOCAB)
    network.save_pretrained(tmp_path)
    loaded, info = AutoModel.from_pretrained(tmp_path, output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    torch.testing.assert_close(_logits(loaded.eval()), _logits(network), rtol=0, atol=0)


@pytest.mark.parametrize(
    ("name", "reason"),
    [
        ("ddit_continuous", "continuous states"),
        ("transformer_continuous", "continuous states"),
        ("elf", "continuous states"),
        ("embedding_representation", "process"),
        ("elf_representation", "encoder"),
    ],
)
def test_resizing_a_model_without_a_token_vocabulary_end_to_end_is_refused(
    name: str, reason: str
) -> None:
    model = _build(MODELS[name]())
    with pytest.raises(NotImplementedError, match=reason):
        model.resize_token_embeddings(NEW_VOCAB)


def test_only_a_token_network_has_an_output_embedding() -> None:
    assert _build(_ddit(vocab_size=VOCAB)).get_output_embeddings() is not None
    assert _build(_ddit(embedding_dim=8)).get_output_embeddings() is None
