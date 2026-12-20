"""DDiT and Transformer networks that read continuous states and return logits.

``output="logits"`` with ``embedding_dim`` gives the third combination of the
backbone networks: an input projection of the continuous state, the backbone,
and a projection to logits over ``vocab_size`` tokens (a head of its own,
zero at initialisation like the head of a network that reads tokens). The
assembly checks that such a network and the representation have the same
vocabulary.
"""

import json

import pytest
import torch

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models import (
    DDiTConfig,
    DDiTModel,
    EmbeddingRepresentation,
    EmbeddingRepresentationConfig,
    TransformerConfig,
    TransformerModel,
)
from dlmkit.models.diffusion_language_model.modeling_diffusion_language_model import (
    check_assembly,
)
from dlmkit.objectives import Objective
from dlmkit.parameterizations import SoftmaxParameterization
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
    x = torch.randn(1, 3, DIM, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        assert states(latents=x, timestep=torch.full((1,), 0.5)).logits.shape == (
            1,
            3,
            DIM,
        )


# The three ways a configuration could be built before ``output`` existed, as
# the dictionaries saved then (no ``output`` key), with the layers around the
# backbone each must give. The continuous configuration that was given a
# vocabulary as well stored ``vocab_size`` as null.
LEGACY = {
    "tokens": (
        {"vocab_size": VOCAB, "embedding_dim": None},
        "logits",
        {"embedding", "head"},
    ),
    "states": (
        {"vocab_size": None, "embedding_dim": DIM},
        "state",
        {"in_proj", "out_proj"},
    ),
    "states given a vocabulary": (
        {"vocab_size": None, "embedding_dim": DIM},
        "state",
        {"in_proj", "out_proj"},
    ),
}
LEGACY_EXTRA = {
    "ddit": {"model_type": "dlmkit_ddit", "cond_dim": 8, "dropout": 0.0},
    "transformer": {"model_type": "dlmkit_transformer", "dropout": 0.0},
}


def _ends(network: torch.nn.Module) -> set[str]:
    return {key.split(".")[0] for key in network.state_dict()} - {"backbone"}


@pytest.mark.parametrize("name", list(CONFIGS))
@pytest.mark.parametrize("case", list(LEGACY))
def test_a_configuration_saved_before_the_field_loads_unchanged(
    name: str, case: str, tmp_path
) -> None:
    fields, output, ends = LEGACY[case]
    saved = {**SIZES, **LEGACY_EXTRA[name], **fields}
    (tmp_path / "config.json").write_text(json.dumps(saved))
    config_class = DDiTConfig if name == "ddit" else TransformerConfig
    config = config_class.from_pretrained(tmp_path)
    assert config.output == output
    assert config.vocab_size == fields["vocab_size"]
    network = (
        DDiTModel(config)
        if isinstance(config, DDiTConfig)
        else TransformerModel(config)
    )
    assert _ends(network) == ends
    # The backbone's parameters do not depend on the ends.
    reference = _network(name, embedding_dim=DIM)
    assert {k for k in network.state_dict() if k.startswith("backbone.")} == {
        k for k in reference.state_dict() if k.startswith("backbone.")
    }


@pytest.mark.parametrize("name", list(CONFIGS))
def test_building_without_the_field_gives_the_former_networks(name: str) -> None:
    # The three construction situations of the former code, in the new code.
    assert _ends(_network(name, vocab_size=VOCAB)) == {"embedding", "head"}
    assert _ends(_network(name, embedding_dim=DIM)) == {"in_proj", "out_proj"}
    both = _network(name, vocab_size=VOCAB, embedding_dim=DIM)
    assert both.config.vocab_size is None
    assert _ends(both) == {"in_proj", "out_proj"}
    assert _ends(
        _network(name, vocab_size=VOCAB, embedding_dim=DIM, output="logits")
    ) == {
        "in_proj",
        "head",
    }


@pytest.mark.parametrize("name", list(CONFIGS))
def test_the_logits_mode_refuses_resizing_replacing_and_tying(name: str) -> None:
    network = _network(name, vocab_size=VOCAB, embedding_dim=DIM, output="logits")
    assert network.config.tie_word_embeddings is False
    with pytest.raises(NotImplementedError):
        network.resize_token_embeddings(VOCAB + 1)
    with pytest.raises(NotImplementedError):
        network.set_output_embeddings(torch.nn.Linear(16, VOCAB))
    assert network.vocab_size == VOCAB
    with pytest.raises(ValueError, match="tie_word_embeddings"):
        CONFIGS[name](
            vocab_size=VOCAB,
            embedding_dim=DIM,
            output="logits",
            tie_word_embeddings=True,
        )


@pytest.mark.parametrize("name", list(CONFIGS))
@pytest.mark.parametrize("time_conditioning", [False, True])
def test_the_logits_mode_declares_the_capabilities_of_the_state_mode(
    name: str, time_conditioning: bool
) -> None:
    options: dict[str, object] = {"embedding_dim": DIM}
    if name == "ddit":
        options["time_conditioning"] = time_conditioning
    states = _network(name, **options)
    logits = _network(name, vocab_size=VOCAB, output="logits", **options)
    assert logits.capabilities == states.capabilities
    assert logits.reads_time == states.reads_time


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


class _ReadsLogProbs(Objective):
    """A stand-in objective that reads log-probabilities, for the assembly
    checks (no built-in objective reads them under Gaussian diffusion yet)."""

    requires_prediction = ("log_probs",)

    def forward(self, model, input_ids, attention_mask=None, **kwargs):
        raise NotImplementedError


def _assemble(network: torch.nn.Module, vocab_size: int) -> None:
    representation = EmbeddingRepresentation(
        EmbeddingRepresentationConfig(
            vocab_size=vocab_size, embedding_dim=DIM, row_norm=1.2
        )
    )
    check_assembly(
        network=network,
        representation=representation,
        process=GaussianDiffusion(LinearGaussianSchedule()),
        parameterization=SoftmaxParameterization(),
        objective=_ReadsLogProbs(),
        time_input="t",
    )


@pytest.mark.parametrize("name", list(CONFIGS))
def test_assembly_refuses_a_vocabulary_other_than_the_representations(
    name: str,
) -> None:
    network = _network(name, vocab_size=VOCAB, embedding_dim=DIM, output="logits")
    _assemble(network, VOCAB)
    with pytest.raises(IncompatibleComponentsError, match="vocab_size"):
        _assemble(network, VOCAB + 1)


@pytest.mark.parametrize("name", list(CONFIGS))
def test_a_network_that_returns_states_has_no_vocabulary_to_compare(name: str) -> None:
    _assemble(_network(name, embedding_dim=DIM), VOCAB + 1)
