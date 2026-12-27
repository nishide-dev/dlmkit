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
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from safetensors.torch import load_file
from transformers import PreTrainedModel

from dlmkit.methods.presets import diffusion_gemma_method
from dlmkit.models.diffusion_gemma.modeling_diffusion_gemma import DiffusionGemmaWrapper
from tests.methods import test_diffusion_gemma_method as gemma
from tests.support import bound_families
from tests.support import small_diffusion_gemma as small
from tests.support.bits import assert_same_bits
from tests.support.comparisons import FIELDS, assert_same, assert_same_prediction
from tests.support.copies import on_copies

LOADING_INFO = ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
INDEX = "model.safetensors.index.json"

pytestmark = pytest.mark.filterwarnings("error")


SEEDS: dict[str, int] = {
    "transformer": 4,
    **dict.fromkeys(("llada", "dream", "nemotron", "flung", "sigma"), 1),
    **dict.fromkeys(("mdlm", "bd3lm", "udlm", "duo"), 9),
    **dict.fromkeys(("sedd", "sedd_uniform", "sedd_noeos"), 9),
    **dict.fromkeys(("gaussian", "gaussian_velocity"), 34),
    "embedding_flow": 38,
    "elf": 40,
}
"""The families of ``tests/support/bound_families.py`` that are saved, with the
seed of their weights."""


def size_in_bytes(model: PreTrainedModel) -> int:
    return sum(t.numel() * t.element_size() for t in model.state_dict().values())


@pytest.mark.parametrize("kind", sorted(SEEDS))
def test_a_sharded_save_reads_back_whole(kind: str, tmp_path: Path) -> None:
    reference = bound_families.bound(kind, SEEDS[kind]).eval()
    model = reference.network
    assert isinstance(model, PreTrainedModel)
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
        assert_same(again.state_dict()[name], value, name)
        if name not in tied:
            assert_same(stored[name], value, name)

    bound = copy.deepcopy(reference.method).bind(again)
    states = bound_families.FAMILIES[kind].states
    # Each call is given its own copy of the state.
    for (name, state), same in zip(states().items(), states().values(), strict=True):
        with torch.no_grad():
            actual, wanted = bound.predict(state), reference.predict(same)
        for field in FIELDS:
            assert_same(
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
    upstream, bound = gemma.pair(torch.float32)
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

    reloaded = diffusion_gemma_method(vocab_size=small.V).bind(
        DiffusionGemmaWrapper(again)
    )
    for prompt in (5, 13):  # inside the window and beyond it
        tokens = small.tokens(2, prompt + small.C, seed=81)
        state = small.state(tokens, prompt)
        with torch.no_grad():
            actual, wanted = on_copies(state, reloaded.predict, bound.predict)
        assert_same_prediction(actual, wanted, f"prompt {prompt}")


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
