"""The private mixin that holds the input and output ends of
:class:`~dlmkit.models.DDiTModel` and
:class:`~dlmkit.models.TransformerModel`.

The export check enforces the ``__all__`` policy only: no ``__all__`` lists
the mixin. It is still importable from its private module.

More of the ends is covered elsewhere: ``tests/models/test_user_network.py``
(a network of your own on the public base), ``test_network_self_condition.py``
and ``test_structured_attention.py`` in ``tests/models`` (self-conditioning,
position ids, overrides of the three-argument ``run_ends``) and the recorded
baseline in ``tests/baseline/test_weighted_baseline.py``.
"""

import ast
import inspect
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor, nn
from transformers import PreTrainedModel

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
    DiffusionPreTrainedModel,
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


# --- The mixin and its place in the networks -------------------------------


def test_the_ends_are_a_plain_mixin() -> None:
    # The model machinery comes from DiffusionPreTrainedModel, which is transformers'
    # model class and nothing between.
    assert BackboneEnds.__bases__ == (object,)
    assert DiffusionPreTrainedModel.__bases__ == (PreTrainedModel,)
    assert BackboneEnds.__module__ == "dlmkit.models._backbone_ends"
    for name in ENDS_METHODS:
        assert name in vars(BackboneEnds), name
    annotations = inspect.get_annotations(BackboneEnds)
    for name, kind in ENDS_LAYERS.items():
        assert annotations[name] is kind, name


@pytest.mark.parametrize("network", NETWORKS, ids=lambda cls: cls.__name__)
def test_the_networks_take_their_ends_from_the_mixin(
    network: type[nn.Module],
) -> None:
    # Before DiffusionPreTrainedModel, so that the mixin's embedding accessors and
    # refusals are the ones used and not transformers'.
    assert network.__mro__ == (
        network,
        SDPAAttention,
        BackboneEnds,
        *DiffusionPreTrainedModel.__mro__,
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
    assert "DDiTModel" in public[Path(dlmkit.models.__file__)]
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


def test_the_transformer_ends_refuse_what_they_do_not_support() -> None:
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
