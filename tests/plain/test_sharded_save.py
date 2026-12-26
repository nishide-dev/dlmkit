"""A plain model saved in shards reads back whole: DLMKit's Transformer and
the publisher-named LLaDA, Dream, Nemotron-Labs-Diffusion, MDLM, BD3-LM, FLUNG
8B, Nemotron-Labs-Sigma, SEDD (in both layouts), UDLM and Duo, the
``EmbeddingDiffusionModel``, ELF, and transformers' DiffusionGemma under DLMKit's
wrapper (its own test, below).

``save_pretrained(d, max_shard_size=<less than the weights>)`` writes two or
more safetensors files and their index; ``from_pretrained(d)`` reads them
with nothing missing, unexpected or mismatched, every tensor equal to the
saved model's under the same name, and the model bound to its method
predicts as the saved one. Nothing is pushed to the Hub.
"""

import copy
import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from safetensors.torch import load_file
from transformers import PreTrainedModel

from dlmkit._methods.method import DiffusionMethod
from dlmkit._methods.presets import (
    diffusion_gemma_method,
    dream_method,
    llada_method,
    mdlm_method,
    nemotron_diffusion_method,
)
from dlmkit.models.diffusion_gemma._plain_modeling import DiffusionGemmaWrapper
from dlmkit.models.llada._plain_modeling import LLaDAModelLM
from dlmkit.types import DiffusionState
from tests.plain import test_diffusion_gemma_method as gemma
from tests.plain import test_dream_method as dream
from tests.plain import test_llada_method as llada
from tests.plain import test_mdlm_method as published_mdlm
from tests.plain import test_nemotron_method as nemotron
from tests.plain import test_transformer_mdlm as mdlm
from tests.plain.baseline import cases
from tests.support import published_families as families
from tests.support import score_and_embedding_families as scored
from tests.support.bits import assert_same_bits
from tests.support.bound_methods import network
from tests.support.copies import on_copies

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


def plain_dream() -> tuple[PreTrainedModel, DiffusionMethod]:
    _, bound = dream.pair()
    return dream.plain_of(bound).eval(), dream_method(mask_token_id=cases.MASK)


def plain_nemotron() -> tuple[PreTrainedModel, DiffusionMethod]:
    _, bound = nemotron.pair()
    method = nemotron_diffusion_method(mask_token_id=cases.MASK)
    return nemotron.plain_of(bound).eval(), method


def published(
    pair: Callable[[], families.Pair],
) -> tuple[PreTrainedModel, DiffusionMethod]:
    """The plain model of a pair, and its method."""
    _, bound = pair()
    model = bound.network
    assert isinstance(model, PreTrainedModel)
    return model.eval(), bound.method


MODELS: dict[str, Callable[[], tuple[PreTrainedModel, DiffusionMethod]]] = {
    "transformer": transformer,
    "llada": plain_llada,
    "dream": plain_dream,
    "nemotron": plain_nemotron,
    "mdlm": lambda: published(published_mdlm.pair),
    "bd3lm": lambda: published(families.bd3lm_pair),
    "flung": lambda: published(families.flung_pair),
    "sigma": lambda: published(families.sigma_pair),
    **{kind: partial(published, f.pair) for kind, f in scored.FAMILIES.items()},
}

STATES: dict[str, Callable[[], dict[str, DiffusionState]]] = {
    "transformer": mdlm.states,
    "llada": llada.states,
    "dream": dream.shifted_states,
    "nemotron": nemotron.states,
    "mdlm": llada.states,
    "bd3lm": llada.states,
    "flung": families.flung_states,
    "sigma": families.sigma_states,
    **{kind: f.states for kind, f in scored.FAMILIES.items()},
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
    # ELF's T5 encoder has its table under two names, and stores it under one.
    tied = {"encoder.encoder.embed_tokens.weight"} if kind == "elf" else set()
    assert set(model.all_tied_weights_keys) == tied
    assert sorted(index["weight_map"]) == sorted(model.state_dict().keys() - tied)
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
    assert sorted(again.state_dict()) == sorted(expected)
    assert sorted(stored) == sorted(expected.keys() - tied)
    for name, value in expected.items():
        mdlm.assert_same(again.state_dict()[name], value, name)
        if name not in tied:
            mdlm.assert_same(stored[name], value, name)

    bound, reference = method.bind(again), copy.deepcopy(method).bind(model)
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


def test_a_sharded_save_of_the_upstream_diffusion_gemma_reads_back_whole(
    tmp_path: Path,
) -> None:
    """transformers' ``DiffusionGemmaForBlockDiffusion``, the object under
    DLMKit's wrapper, is what saves (the wrapper has no save, and its
    ``state_dict`` has other names). Each tied tensor is stored once, and is
    one tensor again after the reading: the encoder's and the decoder's
    weights, and the output layer's and the embedding's. The vision tower
    comes back too."""
    _, upstream, bound = gemma.pair(torch.float32)
    wrapper = gemma.wrapper_of(bound)
    assert wrapper.upstream is upstream
    model = wrapper.upstream
    model.save_pretrained(tmp_path / "saved", max_shard_size=size_in_bytes(model) // 6)

    index = json.loads((tmp_path / "saved" / INDEX).read_text())
    shards = sorted(set(index["weight_map"].values()))
    assert len(shards) >= 2
    assert sorted(p.name for p in (tmp_path / "saved").glob("*.safetensors")) == shards
    stored: dict[str, torch.Tensor] = {}
    for shard in shards:
        stored.update(load_file(tmp_path / "saved" / shard))
    assert sorted(stored) == sorted(index["weight_map"])
    assert any(name.startswith("model.encoder.vision_tower.") for name in stored)
    expected = model.state_dict()
    # Names of the upstream object, and one name for each tied tensor.
    assert set(stored) < set(expected)
    groups = tied_groups(model)
    assert {"lm_head.weight", "model.decoder.embed_tokens.weight"} <= groups[
        "lm_head.weight"
    ]
    for name in expected:
        assert len(groups[name] & set(stored)) == 1, name

    again, info = gemma.probe._load(tmp_path / "saved", experts_implementation="eager")
    assert set(info) == set(LOADING_INFO)
    for what in LOADING_INFO:
        assert len(info[what]) == 0, (what, info[what])
    assert sorted(again.state_dict()) == sorted(expected)
    for name, value in expected.items():
        assert_same_bits(again.state_dict()[name], value, name)
    for name, value in stored.items():
        assert_same_bits(value, expected[name], name)
    assert tied_groups(again) == groups

    reloaded = diffusion_gemma_method(vocab_size=gemma.V).bind(
        DiffusionGemmaWrapper(again)
    )
    for prompt in (5, 13):  # inside the window and beyond it
        tokens = gemma.port._tokens(2, prompt + gemma.C, seed=81)
        state = gemma.port._state(tokens, prompt)
        with torch.no_grad():
            actual, wanted = on_copies(state, reloaded.predict, bound.predict)
        gemma.assert_same_prediction(actual, wanted, f"prompt {prompt}")


def tied_groups(model: PreTrainedModel) -> dict[str, frozenset[str]]:
    """For each name of the ``state_dict``, the names that share its
    memory."""
    by_memory: dict[int, set[str]] = {}
    tensors = model.state_dict(keep_vars=True)
    for name, value in tensors.items():
        by_memory.setdefault(value.data_ptr(), set()).add(name)
    return {
        name: frozenset(by_memory[value.data_ptr()]) for name, value in tensors.items()
    }
