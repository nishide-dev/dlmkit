"""DDiT and Transformer networks that read continuous states and return logits.

``output="logits"`` with ``embedding_dim`` gives the third combination of the
backbone networks: an input projection of the continuous state, the backbone,
and a projection to logits over ``vocab_size`` tokens (a head of its own,
zero at initialisation like the head of a network that reads tokens). The
model assembled with such a network and a representation checks that both
have the same vocabulary.
"""

import json

import pytest
import torch
from transformers import PreTrainedConfig

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models import (
    DDiTConfig,
    DDiTModel,
    DiffusionLanguageModel,
    DiffusionLanguageModelConfig,
    EmbeddingRepresentationConfig,
    TransformerConfig,
    TransformerModel,
)
from dlmkit.objectives import GaussianX0Objective
from dlmkit.parameterizations import X0Parameterization
from dlmkit.processes import GaussianDiffusion
from dlmkit.schedules import LinearGaussianSchedule

VOCAB, DIM = 40, 8
SIZES = {"hidden_size": 16, "num_layers": 1, "num_heads": 2}


def _ddit(**options: object) -> DDiTConfig:
    return DDiTConfig(cond_dim=8, dropout=0.0, **SIZES, **options)  # ty: ignore[invalid-argument-type] - options are keyword arguments of the configuration


def _transformer(**options: object) -> TransformerConfig:
    return TransformerConfig(dropout=0.0, **SIZES, **options)  # ty: ignore[invalid-argument-type] - options are keyword arguments of the configuration


CONFIGS = {"ddit": _ddit, "transformer": _transformer}


def _network(name: str, **options: object) -> DDiTModel | TransformerModel:
    config = CONFIGS[name](**options)
    if isinstance(config, DDiTConfig):
        return DDiTModel(config)
    return TransformerModel(config)


@pytest.mark.parametrize("name", list(CONFIGS))
def test_a_network_reads_states_and_returns_logits(name: str) -> None:
    network = _network(name, vocab_size=VOCAB, embedding_dim=DIM, output="logits")
    assert network.config.output == "logits"
    assert network.reads_tokens is False
    assert network.vocab_size == VOCAB
    assert network.embedding_dim == DIM
    assert network.get_input_embeddings() is network.in_proj
    assert network.get_output_embeddings() is network.head
    assert not hasattr(network, "out_proj")
    assert not hasattr(network, "embedding")
    x = torch.randn(2, 5, DIM, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        logits = network(latents=x, timestep=torch.full((2,), 0.5)).logits
    assert logits.shape == (2, 5, VOCAB)
    # The head starts at zero, as the head of a network that reads tokens.
    assert not logits.any()
    with torch.no_grad():
        network.head.weight.normal_(generator=torch.Generator().manual_seed(1))
        moved = network(latents=x, timestep=torch.full((2,), 0.5)).logits
    assert moved.any()


@pytest.mark.parametrize("name", list(CONFIGS))
def test_the_head_gets_a_gradient(name: str) -> None:
    network = _network(name, vocab_size=VOCAB, embedding_dim=DIM, output="logits")
    x = torch.randn(2, 5, DIM, generator=torch.Generator().manual_seed(0))
    target = torch.randint(0, VOCAB, (2, 5), generator=torch.Generator().manual_seed(1))
    logits = network(latents=x, timestep=torch.full((2,), 0.5)).logits
    torch.nn.functional.cross_entropy(logits.flatten(0, 1), target.flatten()).backward()
    assert network.head.weight.grad is not None and network.head.weight.grad.any()


@pytest.mark.parametrize("name", list(CONFIGS))
def test_the_two_existing_combinations_are_unchanged(name: str) -> None:
    tokens = _network(name, vocab_size=VOCAB)
    assert tokens.config.output == "logits"
    assert tokens.reads_tokens is True
    assert tokens.vocab_size == VOCAB
    states = _network(name, embedding_dim=DIM)
    assert states.config.output == "state"
    assert states.config.vocab_size is None
    assert states.reads_tokens is False
    assert not hasattr(states, "vocab_size")
    x = torch.randn(1, 3, DIM)
    with torch.no_grad():
        assert states(latents=x, timestep=torch.full((1,), 0.5)).logits.shape == (
            1,
            3,
            DIM,
        )


@pytest.mark.parametrize("name", list(CONFIGS))
def test_a_saved_configuration_without_the_field_loads_unchanged(
    name: str, tmp_path
) -> None:
    for options in ({"embedding_dim": DIM}, {"vocab_size": VOCAB}):
        network = _network(name, **options)
        directory = tmp_path / str(len(options)) / next(iter(options))
        network.save_pretrained(directory)
        path = directory / "config.json"
        saved = json.loads(path.read_text())
        del saved["output"]
        path.write_text(json.dumps(saved))
        loaded = type(network).from_pretrained(directory)
        assert loaded.config.output == network.config.output
        assert loaded.reads_tokens == network.reads_tokens
        for key, value in network.state_dict().items():
            assert torch.equal(loaded.state_dict()[key], value)


@pytest.mark.parametrize("name", list(CONFIGS))
def test_saving_and_loading_keeps_the_logits_mode(name: str, tmp_path) -> None:
    network = _network(name, vocab_size=VOCAB, embedding_dim=DIM, output="logits")
    with torch.no_grad():
        network.head.weight.normal_(generator=torch.Generator().manual_seed(1))
    network.save_pretrained(tmp_path)
    loaded = type(network).from_pretrained(tmp_path)
    assert loaded.config.output == "logits"
    assert loaded.config.vocab_size == VOCAB
    x = torch.randn(2, 5, DIM, generator=torch.Generator().manual_seed(0))
    t = torch.full((2,), 0.5)
    with torch.no_grad():
        assert torch.equal(
            loaded(latents=x, timestep=t).logits, network(latents=x, timestep=t).logits
        )


@pytest.mark.parametrize("name", list(CONFIGS))
@pytest.mark.parametrize(
    ("options", "error"),
    [
        # A network that reads tokens returns logits.
        ({"vocab_size": VOCAB, "output": "state"}, ValueError),
        # Logits need a vocabulary.
        ({"vocab_size": None, "embedding_dim": DIM, "output": "logits"}, ValueError),
        ({"embedding_dim": DIM, "output": "probabilities"}, ValueError),
        ({"embedding_dim": DIM, "output": 1}, ValueError),
    ],
)
def test_the_configuration_refuses_an_invalid_output(
    name: str, options: dict[str, object], error: type[Exception]
) -> None:
    make = CONFIGS[name]
    with pytest.raises(error):
        make(**options)


def _composed(network: PreTrainedConfig, vocab_size: int) -> DiffusionLanguageModel:
    return DiffusionLanguageModel(
        DiffusionLanguageModelConfig(
            network=network,
            representation=EmbeddingRepresentationConfig(
                vocab_size=vocab_size, embedding_dim=DIM, row_norm=1.2
            ),
            process=GaussianDiffusion(LinearGaussianSchedule()),
            parameterization=X0Parameterization(),
            objective=GaussianX0Objective(),
        )
    )


@pytest.mark.parametrize("name", list(CONFIGS))
def test_assembly_refuses_a_vocabulary_other_than_the_representations(
    name: str,
) -> None:
    make = CONFIGS[name]
    network = make(vocab_size=VOCAB, embedding_dim=DIM, output="logits")
    model = _composed(network, VOCAB)
    assert model.representation is not None
    assert model.network.vocab_size == model.representation.vocab_size
    other = make(vocab_size=VOCAB + 1, embedding_dim=DIM, output="logits")
    with pytest.raises(IncompatibleComponentsError, match="vocab_size"):
        _composed(other, VOCAB)


@pytest.mark.parametrize("name", list(CONFIGS))
def test_a_network_that_returns_states_has_no_vocabulary_to_compare(name: str) -> None:
    make = CONFIGS[name]
    model = _composed(make(embedding_dim=DIM), VOCAB)
    assert model.network.config.output == "state"
