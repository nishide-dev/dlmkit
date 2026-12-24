"""Quantized loading of the publisher-named models with torchao: read with
``AutoModel.from_pretrained(..., quantization_config=TorchAoConfig(...))``
and bound to its method, a plain model predicts as the composed model read
from its own checkpoint with the same quantization, both saved from the same
float32 weights.

"The same" is bit for bit, for every field of the prediction and for the
loss. Int8 weight-only quantization draws nothing: the int8 values and the
scale of each row are functions of the weights, and the layers compute the
same operations on both sides. The tests check that first: the two models
hold int8 weights in the same layers, with the same integers and scales. The
composed model's own test (``test_torchao.py``) compares int8 with float32
within a tolerance, which is another question; here float32 is only checked
to give another prediction.

transformers and torchao quantize on both sides, and both networks share one
network call, so an error of either does not show here.

The run at the lower bounds (``scripts/check_wheel.sh --lowest --tests``)
takes every ``test_plain_*.py`` but this one: torchao is a dependency group,
not an extra, and torchao 0.18.0 cannot be imported with the lowest torch
declared (2.7: it reads names of ``torch.nn.functional`` that a later release
added). ``tests/test_packaging.py`` names this exception; the separate torchao
run (``pytest tests/extras/torchao``) takes the file.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch import Tensor, nn

# torchao is in its own dependency group, outside the environment that ty reads.
from torchao.quantization import (  # ty: ignore[import-not-found]
    Int8WeightOnlyConfig,
)
from transformers import AutoModel, TorchAoConfig

from dlmkit.models import DiffusionLanguageModel
from dlmkit.models._plain_registry import register_plain_models
from dlmkit.types import DiffusionState
from tests.plain import test_dream_method as dream
from tests.plain import test_nemotron_method as nemotron
from tests.plain.baseline import cases
from tests.support.bits import assert_same_bits

FAMILIES: dict[str, tuple[Any, Callable[[str], str]]] = {
    "dream": (dream, lambda name: name),
    "nemotron": (nemotron, nemotron.port_name),
}
"""The module with the family's pair of models, and the composed network's
name of each layer of the plain one."""


def _int8_weights(network: nn.Module) -> dict[str, Any]:
    """The int8 weights by their parameter's name."""
    return {
        name: parameter
        for name, parameter in network.named_parameters()
        if "Int8" in type(parameter).__name__  # torchao's tensor subclass
    }


def _states() -> dict[str, DiffusionState]:
    plain = cases.masked_state(cases.tokens(3, 12, seed=20), seed=21)
    padded = cases.padded_state(cases.tokens(3, 12, seed=20), [3, 0, 5], seed=21)
    return {"plain": plain, "padded": padded}


@pytest.mark.parametrize("family", list(FAMILIES))
def test_an_int8_plain_model_predicts_as_the_int8_composed_model(
    family: str,
    tmp_path: Path,
    plain_auto: Callable[[Callable[[], object]], None],
) -> None:
    module, port_name = FAMILIES[family]
    composed, bound = module.pair(seed=8)
    composed.save_pretrained(tmp_path / "composed")
    bound.network.save_pretrained(tmp_path / "plain")
    plain_auto(register_plain_models)

    theirs = DiffusionLanguageModel.from_pretrained(
        tmp_path / "composed", quantization_config=TorchAoConfig(Int8WeightOnlyConfig())
    )
    network = AutoModel.from_pretrained(
        tmp_path / "plain", quantization_config=TorchAoConfig(Int8WeightOnlyConfig())
    )
    assert type(network) is type(bound.network)
    assert not theirs.training and not network.training
    mine = bound.method.bind(network)

    # The same layers are int8, with the same integers and scales.
    expected = _int8_weights(theirs.network)
    actual = {port_name(name): w for name, w in _int8_weights(network).items()}
    assert actual.keys() == expected.keys()
    assert sum("q_proj" in name for name in actual) == 2  # one per layer
    for name, weight in actual.items():
        assert weight.qdata.dtype == torch.int8, name
        for part in ("qdata", "scale"):
            assert_same_bits(
                cast(Tensor, getattr(weight, part)),
                cast(Tensor, getattr(expected[name], part)),
                f"{name}: {part}",
            )

    bound.eval()
    with torch.no_grad():
        for name, state in _states().items():
            prediction = mine.predict(state)
            module.assert_same_prediction(prediction, theirs.predict(state))
            whole = bound.predict(state)
            assert not torch.equal(prediction.log_probs, whole.log_probs), name
        batch = cases.tokens(4, 12, seed=22)
        losses = [
            model(input_ids=batch, generator=torch.Generator().manual_seed(3)).loss
            for model in (theirs, mine, bound)
        ]
    assert bool(torch.isfinite(losses[1]))
    assert_same_bits(losses[1], losses[0], "loss")
    assert not torch.equal(losses[1], losses[2])
