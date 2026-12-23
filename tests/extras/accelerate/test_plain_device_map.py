"""A plain model read with ``device_map`` and bound to its method predicts
as the same checkpoint read without one: DLMKit's Transformer with
``mdlm_method`` and the publisher-named LLaDA with ``llada_method``.

The reference is the same saved model read in the same process without
``device_map``: CPU, float32, eval mode, the same states; every field of
``method.bind(model).predict(state)`` is compared bit for bit. Two maps are
read for each model: ``device_map="cpu"``, and an explicit map that puts one
block (the unit of the model's ``_no_split_modules``) on the disk, with an
offload folder. The tests check that the weights (the offloaded ones read
back through Accelerate), the dtype, the mode and the state are the same on
both sides; agreement with the composed model then follows from the
comparisons of the plain models with it (the prediction of each model is
compared with the composed model's under the same four conditions in
``tests/plain``).

Only the CPU and the disk are exercised: this machine's tests see no GPU, so
a map over GPUs, a method on another device than the model's first
parameter and ``device_map="auto"`` across accelerators are not.
"""

from collections.abc import Callable
from pathlib import Path
from typing import cast

import pytest
import torch
from accelerate.utils.modeling import get_state_dict_offloaded_model
from torch import Tensor, nn
from transformers import PreTrainedModel

from dlmkit._methods.method import DiffusionMethod
from dlmkit._methods.presets import llada_method, mdlm_method
from dlmkit.models import TransformerModel
from dlmkit.models.llada._plain_modeling import LLaDAModelLM
from dlmkit.types import DiffusionState
from tests.plain import test_llada_method as llada
from tests.plain import test_transformer_mdlm as mdlm
from tests.plain.baseline import cases
from tests.support.bound_methods import network

pytestmark = pytest.mark.filterwarnings("error")


def transformer() -> tuple[PreTrainedModel, DiffusionMethod]:
    return network(dropout=0.0), mdlm_method(mask_token_id=cases.MASK)


def plain_llada() -> tuple[PreTrainedModel, DiffusionMethod]:
    _, bound = llada.pair()
    model = bound.network
    assert isinstance(model, LLaDAModelLM)
    return model, llada_method(mask_token_id=cases.MASK)


MODELS: dict[str, Callable[[], tuple[PreTrainedModel, DiffusionMethod]]] = {
    "transformer": transformer,
    "llada": plain_llada,
}

CLASSES: dict[str, type[PreTrainedModel]] = {
    "transformer": TransformerModel,
    "llada": LLaDAModelLM,
}

STATES: dict[str, Callable[[], dict[str, DiffusionState]]] = {
    "transformer": mdlm.states,
    "llada": llada.states,
}

# One block on the disk, every other module on the CPU (the blocks are the
# units of each model's _no_split_modules).
DISK_MAPS: dict[str, dict[str, str]] = {
    "transformer": {
        "embedding": "cpu",
        "backbone.time_mlp": "cpu",
        "backbone.blocks.0": "cpu",
        "backbone.blocks.1": "disk",
        "backbone.out_norm": "cpu",
        "backbone.out_modulation": "cpu",
        "head": "cpu",
    },
    "llada": {
        "model.transformer.wte": "cpu",
        "model.transformer.blocks.0": "cpu",
        "model.transformer.blocks.1": "disk",
        "model.transformer.ln_f": "cpu",
        "model.transformer.ff_out": "cpu",
    },
}

BLOCKS = {"transformer": "TransformerBlock", "llada": "LLaDABlock"}


def saved(kind: str, path: Path) -> DiffusionMethod:
    model, method = MODELS[kind]()
    model.save_pretrained(path)
    return method


def weights(model: nn.Module) -> dict[str, Tensor]:
    """The model's weights, those offloaded to the disk read back."""
    return get_state_dict_offloaded_model(model)


def assert_alike(mapped: nn.Module, whole: nn.Module) -> None:
    """The four conditions of the comparison: the same weights, float32,
    eval mode (the states are the same objects in the test)."""
    expected = whole.state_dict()
    actual = weights(mapped)
    assert sorted(actual) == sorted(expected)
    for name, value in expected.items():
        assert actual[name].dtype == value.dtype == torch.float32, name
        assert torch.equal(actual[name].cpu(), value), name
    for model in (mapped, whole):
        assert not any(module.training for module in model.modules())


def assert_same_predictions(
    kind: str, method: DiffusionMethod, mapped: nn.Module, whole: nn.Module
) -> None:
    bound, reference = method.bind(mapped), method.bind(whole)
    assert bound.network is mapped and bound.device == torch.device("cpu")
    for name, state in STATES[kind]().items():
        with torch.no_grad():
            actual, expected = bound.predict(state), reference.predict(state)
        for field in mdlm.FIELDS:
            mdlm.assert_same(
                getattr(actual, field), getattr(expected, field), f"{name}: {field}"
            )


@pytest.mark.parametrize("kind", sorted(MODELS))
def test_device_map_cpu_predicts_as_the_model_read_whole(
    kind: str, tmp_path: Path
) -> None:
    method = saved(kind, tmp_path / "model")
    whole = CLASSES[kind].from_pretrained(tmp_path / "model")
    mapped = CLASSES[kind].from_pretrained(tmp_path / "model", device_map="cpu")
    assert {p.device.type for p in mapped.parameters()} == {"cpu"}
    assert_alike(mapped, whole)
    assert_same_predictions(kind, method, mapped, whole)


@pytest.mark.parametrize("kind", sorted(MODELS))
def test_a_block_offloaded_to_the_disk_predicts_as_the_model_read_whole(
    kind: str, tmp_path: Path
) -> None:
    method = saved(kind, tmp_path / "model")
    whole = CLASSES[kind].from_pretrained(tmp_path / "model")
    assert BLOCKS[kind] in (whole._no_split_modules or ())
    offloaded = CLASSES[kind].from_pretrained(
        tmp_path / "model",
        device_map=DISK_MAPS[kind],
        offload_folder=str(tmp_path / "offload"),
    )
    # transformers sets the attribute when it loads with a device map.
    placed = cast(dict[str, str], offloaded.hf_device_map)
    assert placed == DISK_MAPS[kind]
    disk = [name for name, place in placed.items() if place == "disk"]
    assert [type(offloaded.get_submodule(name)).__name__ for name in disk] == [
        BLOCKS[kind]
    ]
    # The offloaded block's parameters are placeholders until a call loads them.
    assert {p.device.type for p in offloaded.get_submodule(disk[0]).parameters()} == {
        "meta"
    }
    assert_alike(offloaded, whole)
    assert_same_predictions(kind, method, offloaded, whole)
