"""A plain model saved in shards reads back whole: DLMKit's Transformer and
the publisher-named LLaDA.

``save_pretrained(d, max_shard_size=<less than the weights>)`` writes two or
more safetensors files and their index; ``from_pretrained(d)`` reads them
with nothing missing, unexpected or mismatched, every tensor equal to the
saved model's under the same name, and the model bound to its method
predicts as the saved one. Nothing is pushed to the Hub.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from safetensors.torch import load_file
from transformers import PreTrainedModel

from dlmkit._methods.method import DiffusionMethod
from dlmkit._methods.presets import llada_method, mdlm_method
from dlmkit.models.llada._plain_modeling import LLaDAModelLM
from dlmkit.types import DiffusionState
from tests.plain import test_llada_method as llada
from tests.plain import test_transformer_mdlm as mdlm
from tests.plain.baseline import cases
from tests.support.bound_methods import network

LOADING_INFO = ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
INDEX = "model.safetensors.index.json"

pytestmark = pytest.mark.filterwarnings("error")


def transformer() -> tuple[PreTrainedModel, DiffusionMethod]:
    return network(dropout=0.0).eval(), mdlm_method(mask_token_id=cases.MASK)


def plain_llada() -> tuple[PreTrainedModel, DiffusionMethod]:
    _, bound = llada.pair()
    model = bound.network
    assert isinstance(model, LLaDAModelLM)
    return model.eval(), llada_method(mask_token_id=cases.MASK)


MODELS: dict[str, Callable[[], tuple[PreTrainedModel, DiffusionMethod]]] = {
    "transformer": transformer,
    "llada": plain_llada,
}

STATES: dict[str, Callable[[], dict[str, DiffusionState]]] = {
    "transformer": mdlm.states,
    "llada": llada.states,
}


def size_in_bytes(model: PreTrainedModel) -> int:
    return sum(t.numel() * t.element_size() for t in model.state_dict().values())


@pytest.mark.parametrize("kind", sorted(MODELS))
def test_a_sharded_save_reads_back_whole(kind: str, tmp_path: Path) -> None:
    model, method = MODELS[kind]()
    total = size_in_bytes(model)
    model.save_pretrained(tmp_path / "saved", max_shard_size=total // 3)

    index = json.loads((tmp_path / "saved" / INDEX).read_text())
    shards = sorted(set(index["weight_map"].values()))
    assert len(shards) >= 2
    assert sorted(p.name for p in (tmp_path / "saved").glob("*.safetensors")) == shards
    assert not (tmp_path / "saved" / "model.safetensors").exists()
    assert sorted(index["weight_map"]) == sorted(model.state_dict())
    stored: dict[str, torch.Tensor] = {}
    for shard in shards:
        part = load_file(tmp_path / "saved" / shard)
        assert sorted(part) == sorted(
            name for name, file in index["weight_map"].items() if file == shard
        )
        stored.update(part)

    again, info = cast(
        tuple[PreTrainedModel, dict[str, Any]],
        type(model).from_pretrained(tmp_path / "saved", output_loading_info=True),
    )
    assert set(info) == set(LOADING_INFO)
    for what in LOADING_INFO:
        assert len(info[what]) == 0, (what, info[what])
    expected = model.state_dict()
    assert sorted(again.state_dict()) == sorted(expected) == sorted(stored)
    for name, value in expected.items():
        mdlm.assert_same(again.state_dict()[name], value, name)
        mdlm.assert_same(stored[name], value, name)

    bound, reference = method.bind(again), method.bind(model)
    # Each call is given its own copy of the state.
    for (name, state), again in zip(
        STATES[kind]().items(), STATES[kind]().values(), strict=True
    ):
        with torch.no_grad():
            actual, wanted = bound.predict(state), reference.predict(again)
        for field in mdlm.FIELDS:
            mdlm.assert_same(
                getattr(actual, field), getattr(wanted, field), f"{name}: {field}"
            )
