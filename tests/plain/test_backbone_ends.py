"""The private mixin that holds the input and output ends of DDiT and
Transformer, and the public ``BackboneNetwork`` that now takes them from it.

The ends were moved out of ``BackboneNetwork`` without changing them: the
public name, its import path, its subclasses, their method resolution and
the methods themselves stay as they were. The mixin is private: no
``__all__`` lists it.
"""

import importlib
import inspect
import pkgutil

import pytest
import torch
from torch import nn

import dlmkit
import dlmkit.models
from dlmkit.models import DDiTModel, TransformerConfig, TransformerModel
from dlmkit.models._backbone_ends import BackboneEnds
from dlmkit.models._network import (
    RESIZING_GUIDANCE,
    BackboneNetwork,
    DiffusionNetwork,
    SDPAAttention,
)

ENDS_METHODS = (
    "build_ends",
    "get_input_embeddings",
    "get_output_embeddings",
    "set_output_embeddings",
    "resize_token_embeddings",
    "self_conditioned",
    "run_ends",
)
ENDS_LAYERS = (
    "backbone",
    "embedding",
    "head",
    "in_proj",
    "out_proj",
    "self_condition_proj",
)
NETWORKS = (TransformerModel, DDiTModel)


def test_backbone_network_keeps_its_public_name_and_import_path() -> None:
    assert "BackboneNetwork" in dlmkit.models.__all__
    assert dlmkit.models.BackboneNetwork is BackboneNetwork
    assert BackboneNetwork.__module__ == "dlmkit.models._network"
    assert BackboneNetwork.__qualname__ == "BackboneNetwork"
    assert issubclass(BackboneNetwork, DiffusionNetwork)


def test_backbone_network_takes_its_ends_from_the_mixin() -> None:
    assert BackboneNetwork.__bases__ == (BackboneEnds, DiffusionNetwork)
    # A plain mixin: the model machinery still comes from DiffusionNetwork.
    assert BackboneEnds.__bases__ == (object,)
    assert not issubclass(BackboneEnds, nn.Module)
    for name in ENDS_METHODS:
        assert name in vars(BackboneEnds), name
        assert name not in vars(BackboneNetwork), name
    for name in ENDS_LAYERS:
        assert name in BackboneEnds.__annotations__, name


@pytest.mark.parametrize("network", NETWORKS, ids=lambda cls: cls.__name__)
def test_the_networks_keep_their_bases_and_method_resolution(
    network: type[nn.Module],
) -> None:
    assert issubclass(network, BackboneNetwork)
    assert issubclass(network, DiffusionNetwork)
    mro = network.__mro__
    # The order is the one before the move, with the mixin right after the
    # class it was moved out of.
    assert mro[mro.index(BackboneNetwork) + 1] is BackboneEnds
    without_mixin = tuple(cls for cls in mro if cls is not BackboneEnds)
    assert without_mixin == (
        network,
        SDPAAttention,
        BackboneNetwork,
        *DiffusionNetwork.__mro__,
    )
    for name in ENDS_METHODS:
        assert inspect.getattr_static(network, name) is vars(BackboneEnds)[name]


def _modules() -> list[str]:
    names = ["dlmkit"]
    for info in pkgutil.walk_packages(dlmkit.__path__, prefix="dlmkit."):
        names.append(info.name)
    return names


def test_no_all_lists_the_mixin() -> None:
    checked = 0
    for module_name in _modules():
        module = importlib.import_module(module_name)
        public = getattr(module, "__all__", None)
        if public is None:
            continue
        checked += 1
        assert "BackboneEnds" not in public, module_name
        for name in public:
            assert getattr(module, name, None) is not BackboneEnds, (module_name, name)
    assert checked > 0


def test_the_transformer_ends_behave_as_before() -> None:
    torch.manual_seed(0)
    config = TransformerConfig(vocab_size=11, hidden_size=16, num_layers=1, num_heads=2)
    network = TransformerModel(config)
    assert network.reads_tokens
    assert network.get_input_embeddings() is network.embedding
    assert network.get_output_embeddings() is network.head
    with pytest.raises(NotImplementedError) as replaced:
        network.set_output_embeddings(nn.Linear(16, 11))
    assert str(replaced.value) == (
        f"TransformerModel does not replace its output layer: {RESIZING_GUIDANCE}"
    )
    with pytest.raises(NotImplementedError) as resized:
        network.resize_token_embeddings(12)
    assert str(resized.value) == (
        f"TransformerModel does not resize its vocabulary: {RESIZING_GUIDANCE}"
    )
    state = torch.randint(0, 11, (2, 5))
    assert network.self_conditioned(state, None) is state
    with pytest.raises(ValueError, match="does not read self_condition"):
        network.self_conditioned(state, torch.zeros(2, 5))
