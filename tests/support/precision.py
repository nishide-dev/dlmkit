"""A model in one dtype against the same model in float64: the prediction, the
loss with its metrics and gradients, and a likelihood bound, within the
precision of the dtype.

This tells a computation that depends on the dtype where it should not. It is
no reference for the values: a mistake that every dtype makes alike is not
seen."""

import copy
import dataclasses
from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor

from dlmkit.methods.method import BoundMethod
from dlmkit.types import DiffusionState
from tests.support.comparisons import FIELDS

LOSS = {torch.float32: 1e-5, torch.bfloat16: 1e-2}
"""Of a loss, a metric and a likelihood: relative, and absolute."""

GRADIENT = {torch.float32: 1e-5, torch.bfloat16: 0.1}
"""Of an element of a gradient, in units of the largest one of its tensor."""

PREDICTION = {torch.float64: 1e-5, torch.float32: 1e-5, torch.bfloat16: 0.02}
"""Of a logit or a log-probability: relative, and absolute. In float64 the
log-probabilities and transformers' eager attention weights are still rounded
to float32."""


def assert_close(actual: Any, expected: Any, tolerance: float, what: str) -> None:
    torch.testing.assert_close(
        torch.as_tensor(actual).double(),
        torch.as_tensor(expected).double(),
        rtol=tolerance,
        atol=tolerance,
        msg=lambda found: f"{what}: {found}",
    )


def _trained(
    bound: BoundMethod, batch: dict[str, Tensor], seed: int
) -> tuple[dict[str, Tensor], dict[str, Tensor | None], Tensor]:
    """The loss and the metrics, the gradients, and the generator afterwards.
    Dropout draws from the global generator, seeded alike."""
    generator = torch.Generator().manual_seed(seed)
    torch.manual_seed(5)
    output = bound.train()(**copy.deepcopy(batch), generator=generator)
    output.loss.backward()
    gradients = {name: p.grad for name, p in bound.network.named_parameters()}
    values = {"loss": output.loss.detach(), **output.metrics}
    return values, gradients, generator.get_state()


def assert_trains_as_in_float64(
    make: Callable[[torch.dtype], BoundMethod],
    dtype: torch.dtype,
    batch: dict[str, Tensor],
    seed: int,
) -> tuple[dict[str, Tensor], dict[str, Tensor | None]]:
    """With the same draws: the loss, each metric, the gradient of each
    parameter (none for the same ones) and the generator afterwards. Returns
    the values and the gradients in ``dtype``."""
    (values, gradients, state), (exact, exact_gradients, exact_state) = (
        _trained(make(each), batch, seed) for each in (dtype, torch.float64)
    )
    assert torch.equal(state, exact_state)
    assert values.keys() == exact.keys()
    for name, value in exact.items():
        assert_close(values[name], value, LOSS[dtype], name)
    assert gradients.keys() == exact_gradients.keys()
    for name, expected in exact_gradients.items():
        found = gradients[name]
        assert (found is None) == (expected is None), name
        if found is not None and expected is not None:
            scale = expected.abs().max().clamp(min=1e-30)
            assert_close(found / scale, expected / scale, GRADIENT[dtype], name)
    return values, gradients


def assert_predicts_alike(
    bound: BoundMethod,
    exact: BoundMethod,
    state: DiffusionState,
    positions: Tensor | None = None,
) -> None:
    """Every field of the prediction, to the precision of ``bound``'s dtype;
    with ``positions``, at these only."""
    dtype = next(bound.network.parameters()).dtype
    with torch.no_grad():
        actual, expected = (
            model.eval().predict(copy.deepcopy(state)) for model in (bound, exact)
        )
    for name in FIELDS:
        found, value = getattr(actual, name), getattr(expected, name)
        assert (found is None) == (value is None), name
        if value is not None:
            if positions is not None:
                found, value = found[positions], value[positions]
            assert_close(found, value, PREDICTION[dtype], name)


def assert_bound_as_in_float64(actual: Any, exact: Any) -> None:
    """Every field of a likelihood bound in float32; the counts exactly."""
    assert type(actual) is type(exact)
    for field in dataclasses.fields(exact):
        found, value = getattr(actual, field.name), getattr(exact, field.name)
        if isinstance(value, float) or (
            isinstance(value, Tensor) and value.is_floating_point()
        ):
            assert_close(found, value, LOSS[torch.float32], field.name)
        elif isinstance(value, Tensor):
            assert torch.equal(found, value), field.name
        else:
            assert found == value, field.name
