"""DLMKit's own DDiT (``DDiTModel``) as the reference of the publisher-named
networks of its family (``MDLM``, ``BD3LM``, ``SEDD``, ``UDLM``, ``DUO``): the
same weights under the mapped names, bound to the same method. Between the two
bound models only the network differs, so a comparison of them tells of the
network and of how the method calls it, and not of the method."""

from typing import Any

import torch
from torch import Tensor
from transformers import DynamicCache

from dlmkit.methods.method import BoundMethod
from dlmkit.models import DDiTConfig, DDiTModel
from dlmkit.types import DiffusionState
from tests.plain.baseline.procedures import seeded
from tests.plain.ddit_layouts.files import published_name
from tests.support.comparisons import (
    assert_same,
    assert_same_caches,
    assert_same_prediction,
)
from tests.support.copies import on_copies


def _prefix(network: Any) -> str:
    named = any(name.startswith("backbone.") for name, _ in network.named_parameters())
    return "backbone." if named else ""


def over_ddit(bound: BoundMethod) -> BoundMethod:
    """The method of ``bound`` over ``DDiTModel`` with the sizes, the weights,
    the dtype, the mode and the rotary expression of the network of ``bound``."""
    network: Any = bound.network
    config = network.config
    today = DDiTModel(
        DDiTConfig(
            vocab_size=config.vocab_size,
            hidden_size=config.hidden_dim,
            num_layers=config.n_blocks,
            num_heads=config.n_heads,
            cond_dim=config.cond_dim,
            dropout=config.dropout,
            time_conditioning=network.reads_time,
            rotary_frequencies=config.rotary_frequencies,
        )
    ).to(next(network.parameters()).dtype)
    weights, prefix = dict(network.named_parameters()), _prefix(network)
    state = {
        name: weights.pop(published_name(name, prefix)).detach()
        for name in today.state_dict()
    }
    assert not weights
    today.load_state_dict(state, strict=True)
    return bound.method.bind(today).train(bound.training)


def load_from_ddit(network: Any, today: DDiTModel, *stored: str) -> None:
    """Copy the weights of ``today`` into ``network``. Only the rotary
    frequencies, which the network computes, and ``stored`` keep their
    values."""
    prefix = _prefix(network)
    missing, unexpected = network.load_state_dict(
        {published_name(n, prefix): v for n, v in today.state_dict().items()},
        strict=False,
    )
    assert set(missing) == {f"{prefix}rotary_emb.inv_freq", *stored}
    assert not unexpected


Call = tuple[DiffusionState, bool, int | None]
"""A state, whether the call takes the cache, and ``commit_until``."""


def assert_same_calls(
    bound: BoundMethod, reference: BoundMethod, calls: list[Call]
) -> None:
    """Every prediction, and after every call the keys and values that the
    cache of each model holds."""
    mine, theirs = DynamicCache(), DynamicCache()
    with torch.no_grad():
        for state, cached, commit_until in calls:
            options: list[dict[str, Any]] = [
                {"cache": cache, "commit_until": commit_until} if cached else {}
                for cache in (mine, theirs)
            ]
            actual = bound.predict(state, **options[0])
            assert_same_prediction(actual, reference.predict(state, **options[1]))
            assert_same_caches(mine, theirs)


def assert_same_training(
    bound: BoundMethod, reference: BoundMethod, batch: dict[str, Tensor], *, seed: int
) -> None:
    """In training mode: the loss, the metrics, the gradient of every
    parameter and the generator afterwards."""
    before = seeded(seed).get_state()

    def run(model: BoundMethod, own: dict[str, Tensor]) -> tuple[Any, Tensor]:
        model.train()
        generator = seeded(seed)
        # Dropout draws from the global generator, seeded alike.
        torch.manual_seed(5)
        output = model.method.loss(model.model, own, generator=generator)
        output.loss.backward()
        return output, generator.get_state()

    (actual, my_state), (expected, their_state) = on_copies(
        batch, lambda own: run(bound, own), lambda own: run(reference, own)
    )
    assert torch.equal(my_state, their_state)
    assert not torch.equal(their_state, before)
    assert_same(actual.loss, expected.loss, "loss")
    assert expected.metrics is not None and actual.metrics is not None
    assert actual.metrics.keys() == expected.metrics.keys()
    for name, value in expected.metrics.items():
        assert_same(actual.metrics[name], value, name)
    prefix = _prefix(bound.network)
    mine = {name: p.grad for name, p in bound.network.named_parameters()}
    theirs = {
        published_name(name, prefix): p.grad
        for name, p in reference.network.named_parameters()
    }
    assert mine.keys() == theirs.keys()
    for name, gradient in theirs.items():
        assert gradient is not None and bool(gradient.any()), name
        assert_same(mine[name], gradient, name)
