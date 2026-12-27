"""Comparisons by bit patterns of what two models computed: predictions, caches
and samples."""

from typing import cast

import torch
from torch import Tensor
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer

from dlmkit.samplers import SamplerOutput
from dlmkit.types import Prediction
from tests.support.bits import assert_same_bits

FIELDS = ("log_probs", "x0", "log_score", "logits")


def assert_same(actual: Tensor | None, expected: Tensor | None, what: str) -> None:
    if expected is None:
        assert actual is None, what
        return
    assert actual is not None, what
    assert_same_bits(actual, expected, what)
    # Equal bits let a NaN match a NaN with the same payload; none of these
    # comparisons expects a NaN, so a NaN on both sides must still fail.
    if expected.is_floating_point() or expected.is_complex():
        assert not bool(expected.isnan().any()), f"{what}: NaN"


def assert_same_prediction(
    actual: Prediction, expected: Prediction, what: str = ""
) -> None:
    for field in FIELDS:
        assert_same(
            getattr(actual, field), getattr(expected, field), f"{what} {field}".strip()
        )


def layer_tensors(cache: DynamicCache) -> list[tuple[Tensor, Tensor]]:
    layers = [cast(DynamicLayer, layer) for layer in cache.layers]
    return [
        (layer.keys.clone(), cast(Tensor, layer.values).clone())
        for layer in layers
        if layer.keys is not None
    ]


def assert_same_caches(actual: DynamicCache, expected: DynamicCache) -> None:
    mine, theirs = layer_tensors(actual), layer_tensors(expected)
    assert len(mine) == len(theirs) == len(expected.layers)
    for index, ((k1, v1), (k2, v2)) in enumerate(zip(mine, theirs, strict=True)):
        assert_same(k1, k2, f"keys of layer {index}")
        assert_same(v1, v2, f"values of layer {index}")


def assert_same_samples(
    actual: tuple[SamplerOutput, Tensor], expected: tuple[SamplerOutput, Tensor]
) -> None:
    """Every field of the output, and the generator's state afterwards."""
    (mine, my_state), (theirs, their_state) = actual, expected
    assert mine.keys() == theirs.keys()
    assert_same(mine.tokens, theirs.tokens, "tokens")
    assert mine.nfe == theirs.nfe
    assert_same(mine.num_masked, theirs.num_masked, "num_masked")
    assert_same(mine.lengths, theirs.lengths, "lengths")
    assert torch.equal(my_state, their_state)
