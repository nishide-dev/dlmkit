"""Quantized loading of the publisher-named models with torchao through
transformers' ``TorchAoConfig``: read with ``from_pretrained(...,
quantization_config=...)`` and bound to its method.

A Dream and a Nemotron-Labs-Diffusion read so predict, bit for bit, as the
same model read whole and quantized in place with torchao's own
``quantize_`` on the same layers: int8 weight-only quantization draws
nothing, so the int8 values and the scale of each row are functions of the
weights. Both predictions differ from the float32 model's. An MDLM's loss
with int8 weights is within a tolerance of its float32 loss.

The run at the lower bounds (``scripts/check_wheel.sh --lowest --tests``)
takes every ``test_plain_*.py`` but this one: torchao is a dependency group,
not an extra, and torchao 0.18.0 cannot be imported with the lowest torch
declared (2.7: it reads names of ``torch.nn.functional`` that a later release
added). ``tests/test_packaging.py`` names this exception; the separate torchao
run (``pytest tests/extras/torchao``) takes the file.
"""

from pathlib import Path
from typing import Any, cast

import pytest
import torch
from torch import Tensor, nn

# torchao is in its own dependency group, outside the environment that ty reads.
from torchao.quantization import (  # ty: ignore[import-not-found]
    Int8WeightOnlyConfig,
    quantize_,
)
from transformers import AutoModel, PreTrainedModel, TorchAoConfig

from dlmkit.methods import BoundMethod, mdlm_method
from dlmkit.models import MDLM, MDLMConfig
from dlmkit.types import DiffusionState
from tests.plain.baseline import inputs
from tests.support import bound_families as families
from tests.support.bits import assert_same_bits
from tests.support.comparisons import assert_same_prediction


def _int8_weights(network: nn.Module) -> dict[str, Any]:
    """The int8 weights by their parameter's name."""
    return {
        name: parameter
        for name, parameter in network.named_parameters()
        if "Int8" in type(parameter).__name__  # torchao's tensor subclass
    }


def _states() -> dict[str, DiffusionState]:
    plain = inputs.masked_state(inputs.tokens(3, 12, seed=20), seed=21)
    padded = inputs.padded_state(inputs.tokens(3, 12, seed=20), [3, 0, 5], seed=21)
    return {"plain": plain, "padded": padded}


@pytest.mark.parametrize("family", ["dream", "nemotron"])
def test_an_int8_model_predicts_as_the_model_quantized_in_place(
    family: str, tmp_path: Path
) -> None:
    bound = families.bound(family, 8).eval()
    cast(PreTrainedModel, bound.network).save_pretrained(tmp_path)
    network = AutoModel.from_pretrained(
        tmp_path, quantization_config=TorchAoConfig(Int8WeightOnlyConfig())
    )
    assert type(network) is type(bound.network) and not network.training
    mine = bound.method.bind(network)
    actual = _int8_weights(network)
    assert sum("q_proj" in name for name in actual) == 2  # one per layer

    reference = AutoModel.from_pretrained(tmp_path).eval()
    quantize_(
        reference,
        Int8WeightOnlyConfig(),
        filter_fn=lambda module, name: f"{name}.weight" in actual,
    )
    expected = _int8_weights(reference)
    assert actual.keys() == expected.keys()
    for name, weight in actual.items():
        assert weight.qdata.dtype == torch.int8, name
        for part in ("qdata", "scale"):
            assert_same_bits(
                cast(Tensor, getattr(weight, part)),
                cast(Tensor, getattr(expected[name], part)),
                f"{name}: {part}",
            )

    theirs = bound.method.bind(reference)
    with torch.no_grad():
        for name, state in _states().items():
            prediction, whole = mine.predict(state), bound.predict(state)
            assert_same_prediction(prediction, theirs.predict(state), name)
            assert prediction.log_probs is not None and whole.log_probs is not None
            assert not torch.equal(prediction.log_probs, whole.log_probs), name
        batch = inputs.tokens(4, 12, seed=22)
        losses = [_loss(model, batch) for model in (theirs, mine, bound)]
    assert bool(torch.isfinite(losses[1]))
    assert_same_bits(losses[1], losses[0], "loss")
    assert not torch.equal(losses[1], losses[2])


def _loss(model: BoundMethod, ids: Tensor) -> Tensor:
    with torch.no_grad():
        loss = model(input_ids=ids, generator=torch.Generator().manual_seed(3)).loss
    assert loss is not None
    return loss


def test_int8_weight_only_loading(tmp_path: Path) -> None:
    torch.manual_seed(0)
    config = MDLMConfig(
        vocab_size=64, hidden_dim=64, n_blocks=2, n_heads=4, cond_dim=16, dropout=0.0
    )
    model = MDLM(config)
    generator = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(0.05 * torch.randn(parameter.shape, generator=generator))
    model.save_pretrained(tmp_path)
    method = mdlm_method(mask_token_id=63)
    whole = MDLM.from_pretrained(tmp_path)
    quantized = MDLM.from_pretrained(
        tmp_path, quantization_config=TorchAoConfig(Int8WeightOnlyConfig())
    )
    qkv = quantized.get_submodule("backbone.blocks.0.attn_qkv").weight
    assert "Int8" in type(qkv).__name__  # torchao's tensor subclass
    ids = torch.randint(0, 63, (4, 16), generator=torch.Generator().manual_seed(2))
    expected = _loss(method.bind(whole), ids)
    actual = _loss(method.bind(quantized), ids)
    assert bool(torch.isfinite(actual))
    assert not torch.equal(actual, expected)
    # int8 weights with one scale per row: a small change of the loss.
    torch.testing.assert_close(actual, expected, rtol=0, atol=0.05)
