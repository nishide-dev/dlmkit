"""The class and a tiny configuration of every publisher-named model that is a
``PreTrainedModel``, for the tests that hold for each of them. DiffusionGemma
is not among them: its model is transformers' own class behind a wrapper.

And the checks that a method makes, at its construction and when it is bound,
on parts given one by one (:func:`check_assembly`)."""

import copy
from functools import cache
from typing import Any

from torch import nn

from dlmkit.models import _prediction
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
