"""The private mixin that holds the input and output ends of DDiT and
Transformer, and the public ``BackboneNetwork`` that now takes them from it.

What stays as it was: the public name ``BackboneNetwork``, its import path,
its own layer annotations, its subclasses, the relative order of the
classes that were in their method resolution order before, and what the
ends compute and refuse.

What is observably different, and intended at this stage: the methods of the
ends (``build_ends``, ``run_ends`` and the others) are defined on the private
mixin, so their ``__qualname__`` and ``__module__`` name the mixin, and the
mixin now appears in the method resolution order, right after
``BackboneNetwork``.

The export check enforces the ``__all__`` policy only: no ``__all__`` lists
the mixin. It is still importable from its private module.

More of the ends is covered elsewhere: ``tests/models/test_user_network.py``
(a network of your own on the public base), ``test_network_self_condition.py``
and ``test_structured_attention.py`` in ``tests/models`` (self-conditioning,
position ids, overrides of the three-argument ``run_ends``) and the recorded
baseline in ``tests/plain/test_weighted_baseline.py``.
"""

import ast
import inspect
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor, nn

import dlmkit
import dlmkit.models
from dlmkit.models import DDiTModel, TransformerConfig, TransformerModel
from dlmkit.models._backbone_ends import BackboneEnds
from dlmkit.models._layers import (
    SelfConditionProjection,
    TokenEmbedding,
    ZeroLinear,
    network_mask,
)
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
ENDS_LAYERS = {
    "backbone": nn.Module,
    "embedding": TokenEmbedding,
    "head": ZeroLinear,
    "in_proj": nn.Linear,
    "out_proj": nn.Linear,
    "self_condition_proj": SelfConditionProjection,
}
NETWORKS = (TransformerModel, DDiTModel)


# --- The public class --------------------------------------------------------


def test_backbone_network_keeps_its_public_name_and_import_path() -> None:
    assert "BackboneNetwork" in dlmkit.models.__all__
    assert dlmkit.models.BackboneNetwork is BackboneNetwork
    assert BackboneNetwork.__module__ == "dlmkit.models._network"
    assert BackboneNetwork.__qualname__ == "BackboneNetwork"
    assert issubclass(BackboneNetwork, DiffusionNetwork)


def test_backbone_network_declares_its_layers_itself() -> None:
    assert inspect.get_annotations(BackboneNetwork) == ENDS_LAYERS


# --- The mixin (what this stage intends) -------------------------------------


def test_backbone_network_takes_its_ends_from_the_mixin() -> None:
    assert BackboneNetwork.__bases__ == (BackboneEnds, DiffusionNetwork)
    # A plain mixin: the model machinery still comes from DiffusionNetwork.
    assert BackboneEnds.__bases__ == (object,)
    assert not issubclass(BackboneEnds, nn.Module)
    for name in ENDS_METHODS:
        assert name in vars(BackboneEnds), name
        assert name not in vars(BackboneNetwork), name
        method = getattr(BackboneNetwork, name)
        assert method.__qualname__ == f"BackboneEnds.{name}"
        assert method.__module__ == "dlmkit.models._backbone_ends"
    for name, kind in ENDS_LAYERS.items():
        assert inspect.get_annotations(BackboneEnds)[name] is kind, name


@pytest.mark.parametrize("network", NETWORKS, ids=lambda cls: cls.__name__)
def test_the_networks_keep_their_bases_and_the_order_of_their_classes(
    network: type[nn.Module],
) -> None:
    assert issubclass(network, BackboneNetwork)
    assert issubclass(network, DiffusionNetwork)
    mro = network.__mro__
    # The mixin is new in the order, right after the class it was moved out
    # of; the classes that were there before keep their relative order.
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


# --- No __all__ lists the mixin ----------------------------------------------
# Read from the source, so that the modules that need an optional extra are
# checked without importing them.


def _assignments(tree: ast.Module) -> dict[str, ast.expr]:
    found: dict[str, ast.expr] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    found[target.id] = node.value
        elif (
            isinstance(node, ast.AnnAssign)
            and isinstance(node.target, ast.Name)
            and node.value is not None
        ):
            found[node.target.id] = node.value
    return found


def _strings(node: ast.expr, names: dict[str, ast.expr]) -> list[str]:
    """The strings a module-level expression of ``__all__`` gives: literals,
    names bound to such expressions, starred names, ``sorted(...)`` and the
    keys of a dictionary. Anything else fails, so that no module is skipped."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return [value for item in node.elts for value in _strings(item, names)]
    if isinstance(node, ast.Starred):
        return _strings(node.value, names)
    if isinstance(node, ast.Name) and node.id in names:
        return _strings(names[node.id], names)
    if isinstance(node, ast.Dict):
        keys = [key for key in node.keys if key is not None]
        return [value for key in keys for value in _strings(key, names)]
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "sorted"
        and len(node.args) == 1
    ):
        return _strings(node.args[0], names)
    raise AssertionError(f"cannot read __all__ statically: {ast.dump(node)}")


def _names_bound_to_the_mixin(tree: ast.Module) -> set[str]:
    bound: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "BackboneEnds":
                    bound.add(alias.asname or alias.name)
    return bound


def _public_names() -> dict[Path, set[str]]:
    public: dict[Path, set[str]] = {}
    for source in sorted(Path(*dlmkit.__path__).rglob("*.py")):
        tree = ast.parse(source.read_text(), filename=str(source))
        names = _assignments(tree)
        if "__all__" in names:
            listed = set(_strings(names["__all__"], names))
            public[source] = listed
            assert not listed & _names_bound_to_the_mixin(tree), source
    return public


def test_no_all_lists_the_mixin() -> None:
    public = _public_names()
    # The reader finds the public names where they are, lazy packages included.
    assert "BackboneNetwork" in public[Path(dlmkit.models.__file__)]
    assert (
        "HarnessLM"
        in public[Path(*dlmkit.__path__, "integrations/lm_eval/__init__.py")]
    )
    for source, listed in public.items():
        assert "BackboneEnds" not in listed, source


# --- The ends run as before --------------------------------------------------


def _randomised(network: TransformerModel, seed: int) -> TransformerModel:
    # The head and the self-conditioning projection start as zero and
    # [I | 0]; random values make every layer of the ends count.
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator))
    return network.eval()


class _CountingTransformer(TransformerModel):
    """A user subclass that overrides one method of the ends and calls
    ``super()``."""

    calls: int = 0

    def run_ends(self, *args: Any, **kwargs: Any) -> Tensor:
        type(self).calls += 1
        return super().run_ends(*args, **kwargs)


def test_a_user_override_of_the_ends_reaches_them_through_super() -> None:
    config = TransformerConfig(vocab_size=11, hidden_size=16, num_layers=1, num_heads=2)
    network = _randomised(TransformerModel(config), seed=0)
    subclass = _CountingTransformer(config).eval()
    subclass.load_state_dict(network.state_dict())
    tokens = torch.randint(0, 11, (2, 5), generator=torch.Generator().manual_seed(1))
    time = torch.tensor([0.3, 0.7])
    _CountingTransformer.calls = 0
    with torch.no_grad():
        expected = network(input_ids=tokens, timestep=time).logits
        got = subclass(input_ids=tokens, timestep=time).logits
        hidden = network.backbone(
            network.embedding(tokens), time, network_mask(None, (2, 5))
        )
        by_hand = network.head(hidden)
    assert _CountingTransformer.calls == 1
    assert torch.equal(got, expected)
    assert torch.equal(expected, by_hand)


@pytest.mark.parametrize("output", ["state", "logits"])
def test_the_continuous_self_conditioned_ends_run_as_written(output: str) -> None:
    config = TransformerConfig(
        vocab_size=11,
        embedding_dim=4,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        output=output,
        self_condition=True,
    )
    network = _randomised(TransformerModel(config), seed=2)
    generator = torch.Generator().manual_seed(3)
    latents = torch.randn(2, 5, 4, generator=generator)
    condition = torch.randn(2, 5, 4, generator=generator)
    time = torch.tensor([0.2, 0.9])
    with torch.no_grad():
        got = network(latents=latents, timestep=time, self_condition=condition).logits
        joined = network.self_condition_proj(torch.cat([latents, condition], dim=-1))
        hidden = network.backbone(
            network.in_proj(joined), time, network_mask(None, (2, 5, 4))
        )
        out = network.head if output == "logits" else network.out_proj
        by_hand = out(hidden)
    assert network.get_input_embeddings() is network.in_proj
    assert (network.get_output_embeddings() is None) == (output == "state")
    assert torch.equal(got, by_hand)


def test_the_transformer_ends_refuse_as_before() -> None:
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
