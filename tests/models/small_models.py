"""The class and a tiny configuration of every publisher-named model that DLMKit
registers with transformers, for the tests that hold for each of them.
DiffusionGemma is not among them: it extends transformers' own class, which
transformers' own registration names.

And the checks that a method makes, at its construction and when it is bound,
on parts given one by one (:func:`check_assembly`)."""

import copy
from functools import cache
from typing import Any

from torch import nn
from transformers import AutoModel, PreTrainedConfig, PreTrainedModel

from dlmkit.models import (
    DDiTConfig,
    DDiTModel,
    EmbeddingRepresentation,
    EmbeddingRepresentationConfig,
    TransformerConfig,
    TransformerModel,
    _prediction,
)
from dlmkit.models.elf.configuration_elf import ELFConfig
from dlmkit.objectives import Objective
from tests.support import bound_families

NAMES = (
    "mdlm",
    "bd3lm",
    "sedd",
    "udlm",
    "duo",
    "llada",
    "dream",
    "nemotron",
    "sigma",
    "flung",
    "gaussian",
    "embedding_flow",
    "elf",
)


@cache
def _made(name: str) -> tuple[type[Any], Any]:
    network = bound_families.bound(name).network
    return type(network), network.config


def model_class(name: str) -> type[Any]:
    return _made(name)[0]


def config(name: str) -> Any:
    """A configuration of its own for each call."""
    return copy.deepcopy(_made(name)[1])


def elf_of_width_8(**sizes: Any) -> ELFConfig:
    """ELF with states of width 8 and a tiny random T5 encoder of that width;
    ``sizes`` replaces sizes of the network."""
    network = {
        "hidden_size": 32,
        "num_layers": 2,
        "num_heads": 2,
        "max_position_embeddings": 16,
        "bottleneck_dim": 4,
        **sizes,
    }
    return ELFConfig(
        encoder={
            "model_type": "t5",
            "vocab_size": 64,
            "d_model": 8,
            "d_kv": 4,
            "d_ff": 16,
            "num_layers": 1,
            "num_heads": 2,
        },
        allow_random_encoder=True,
        vocab_size=20,
        **network,
    )


def check_assembly(
    *,
    network: nn.Module,
    representation: nn.Module | None,
    process: object,
    parameterization: object,
    objective: Objective,
    time_input: str,
) -> None:
    """The check of the components, then the one against the network."""
    _prediction.check_parts(
        representation=representation,
        process=process,
        parameterization=parameterization,
        objective=objective,
        time_input=time_input,
    )
    _prediction.check_network(
        network=network,
        representation=representation,
        process=process,
        objective=objective,
    )


_OWN_NETWORKS: dict[type[PreTrainedConfig], type[PreTrainedModel]] = {
    DDiTConfig: DDiTModel,
    TransformerConfig: TransformerModel,
    EmbeddingRepresentationConfig: EmbeddingRepresentation,
}
"""DLMKit's own networks and representation, which transformers' Auto classes do
not know."""


def class_of(config: PreTrainedConfig) -> type[PreTrainedModel]:
    """The class that ``config`` belongs to."""
    if (own := _OWN_NETWORKS.get(type(config))) is not None:
        return own
    registered = AutoModel._model_mapping[type(config)]
    assert isinstance(registered, type)
    return registered
