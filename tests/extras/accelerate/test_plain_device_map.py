"""A plain model read with ``device_map`` and bound to its method predicts
as the same checkpoint read without one: DLMKit's Transformer with
``mdlm_method``, and the publisher-named LLaDA, Dream and
Nemotron-Labs-Diffusion with their methods.

Two references, both in the same process, on the CPU, in float32 and eval
mode: the same saved model read without ``device_map``, and the composed
model holding the same weights (the pair of the plain-versus-composed
prediction tests in ``tests/plain``); every field of
``method.bind(model).predict(state)`` is compared bit for bit with both, each
call given its own copy of the state. Two maps are read for each model:
``device_map="cpu"``, and an explicit map that puts one block (the unit of
the model's ``_no_split_modules``) on the disk, with an offload folder. The
tests check that the weights (the offloaded ones read back through
Accelerate) are the same as the model's read whole and as the composed
model's under its names, the dtype and the mode.

The last tests offload the first parameter, whose device transformers gives
as the model's, and sample without naming a device, from the bound models and
from the composed ones.

Only the CPU and the disk are exercised: this machine's tests see no GPU, so
a map over GPUs, a method on another device than the model's first
parameter and ``device_map="auto"`` across accelerators are not.
"""

import copy
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from accelerate import cpu_offload
from accelerate.hooks import ModelHook, SequentialHook, add_hook_to_module
from accelerate.utils.modeling import get_state_dict_offloaded_model
from torch import Tensor, nn
from transformers import PreTrainedModel

from dlmkit._methods.method import DiffusionMethod
from dlmkit._methods.presets import (
    dream_method,
    llada_method,
    mdlm_method,
    nemotron_diffusion_method,
)
from dlmkit.models import DiffusionLanguageModel, TransformerModel
from dlmkit.models.dream._plain_modeling import DreamModel
from dlmkit.models.llada._plain_modeling import LLaDAModelLM
from dlmkit.models.nemotron_diffusion._plain_modeling import (
    NemotronLabsDiffusionModel,
)
from dlmkit.samplers import (
    DreamSampler,
    LLaDASampler,
    MaskedAncestralSampler,
    NemotronDiffusionSampler,
    Sampler,
)
from dlmkit.schedules import LinearTimeGrid
from dlmkit.types import DiffusionState
from tests.plain import test_dream_method as dream
from tests.plain import test_llada_method as llada
from tests.plain import test_nemotron_method as nemotron
from tests.plain import test_transformer_mdlm as mdlm
from tests.plain.baseline import cases

pytestmark = pytest.mark.filterwarnings("error")


def transformer() -> tuple[DiffusionLanguageModel, PreTrainedModel, DiffusionMethod]:
    """The composed MDLM of the plain-versus-composed prediction tests and
    the plain Transformer with its weights."""
    composed, bound = mdlm.pair()
    model = bound.network
    assert isinstance(model, TransformerModel)
    return composed, model, mdlm_method(mask_token_id=cases.MASK)


def plain_llada() -> tuple[DiffusionLanguageModel, PreTrainedModel, DiffusionMethod]:
    """The composed LLaDA of the plain-versus-composed prediction tests and
    the publisher-named LLaDA with its weights."""
    composed, bound = llada.pair()
    model = bound.network
    assert isinstance(model, LLaDAModelLM)
    return composed, model, llada_method(mask_token_id=cases.MASK)


def plain_dream() -> tuple[DiffusionLanguageModel, PreTrainedModel, DiffusionMethod]:
    """The composed Dream of the plain-versus-composed prediction tests and
    the publisher-named Dream with its weights."""
    composed, bound = dream.pair()
    return composed, dream.plain_of(bound), dream_method(mask_token_id=cases.MASK)


def plain_nemotron() -> tuple[DiffusionLanguageModel, PreTrainedModel, DiffusionMethod]:
    """The composed Nemotron-Labs-Diffusion of the plain-versus-composed
    prediction tests and the publisher-named one with its weights."""
    composed, bound = nemotron.pair()
    method = nemotron_diffusion_method(mask_token_id=cases.MASK)
    return composed, nemotron.plain_of(bound), method


MODELS: dict[
    str, Callable[[], tuple[DiffusionLanguageModel, PreTrainedModel, DiffusionMethod]]
] = {
    "transformer": transformer,
    "llada": plain_llada,
    "dream": plain_dream,
    "nemotron": plain_nemotron,
}

COMPOSED_NAMES: dict[str, Callable[[str], str]] = {
    "transformer": lambda name: f"network.{name}",
    "llada": lambda name: f"network.{llada.port_name(name)}",
    "dream": lambda name: f"network.{name}",
    "nemotron": lambda name: f"network.{nemotron.port_name(name)}",
}
"""The composed model's name of a plain model's tensor."""

CLASSES: dict[str, type[PreTrainedModel]] = {
    "transformer": TransformerModel,
    "llada": LLaDAModelLM,
    "dream": DreamModel,
    "nemotron": NemotronLabsDiffusionModel,
}

STATES: dict[str, Callable[[], dict[str, DiffusionState]]] = {
    "transformer": mdlm.states,
    "llada": llada.states,
    "dream": dream.shifted_states,
    "nemotron": nemotron.states,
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
    "dream": {
        "model.embed_tokens": "cpu",
        "model.layers.0": "cpu",
        "model.layers.1": "disk",
        "model.norm": "cpu",
        "model.rotary_emb": "cpu",
        "lm_head": "cpu",
    },
    "nemotron": {
        "encoder.embed_tokens": "cpu",
        "encoder.layers.0": "cpu",
        "encoder.layers.1": "disk",
        "encoder.norm": "cpu",
        "encoder.rotary_emb": "cpu",
        "diffusion_head": "cpu",
    },
}

BLOCKS = {
    "transformer": "TransformerBlock",
    "llada": "LLaDABlock",
    "dream": "Qwen2DecoderLayer",
    "nemotron": "Ministral3DecoderLayer",
}


def saved(kind: str, path: Path) -> tuple[DiffusionLanguageModel, DiffusionMethod]:
    """Save the plain model; the composed model with the same weights, in
    eval mode, and the method."""
    composed, model, method = MODELS[kind]()
    model.save_pretrained(path)
    return composed.eval(), method


def weights(model: nn.Module) -> dict[str, Tensor]:
    """The model's weights, those offloaded to the disk read back."""
    return get_state_dict_offloaded_model(model)


def assert_alike(
    kind: str, mapped: nn.Module, whole: nn.Module, composed: DiffusionLanguageModel
) -> None:
    """The conditions of the comparisons: the same weights (the composed
    model's under its names), float32, eval mode. The states are built
    afresh for each call."""
    expected = whole.state_dict()
    actual = weights(mapped)
    theirs = composed.state_dict()
    rename = COMPOSED_NAMES[kind]
    assert sorted(actual) == sorted(expected)
    assert sorted(rename(name) for name in expected) == sorted(theirs)
    for name, value in expected.items():
        assert actual[name].dtype == value.dtype == torch.float32, name
        assert torch.equal(actual[name].cpu(), value), name
        mdlm.assert_same(theirs[rename(name)], value, name)
    for model in (mapped, whole, composed):
        assert not any(module.training for module in model.modules())


def assert_same_predictions(
    kind: str,
    method: DiffusionMethod,
    mapped: nn.Module,
    whole: nn.Module,
    composed: DiffusionLanguageModel,
) -> None:
    """Every field of the mapped model's bound prediction equals that of
    the model read whole and that of the composed model, each call given
    its own copy of the state."""
    bound, reference = method.bind(mapped), method.bind(whole)
    assert bound.network is mapped and bound.device == torch.device("cpu")
    copies = zip(
        STATES[kind]().items(),
        STATES[kind]().values(),
        STATES[kind]().values(),
        strict=True,
    )
    for (name, state), again, once_more in copies:
        with torch.no_grad():
            actual = bound.predict(state)
            expected = reference.predict(again)
            direct = composed.predict(once_more)
        for field in mdlm.FIELDS:
            for other, what in ((expected, "whole"), (direct, "composed")):
                mdlm.assert_same(
                    getattr(actual, field),
                    getattr(other, field),
                    f"{name}: {field} ({what})",
                )


@pytest.mark.parametrize("kind", sorted(MODELS))
def test_device_map_cpu_predicts_as_the_model_read_whole(
    kind: str, tmp_path: Path
) -> None:
    composed, method = saved(kind, tmp_path / "model")
    whole = CLASSES[kind].from_pretrained(tmp_path / "model")
    mapped = CLASSES[kind].from_pretrained(tmp_path / "model", device_map="cpu")
    assert {p.device.type for p in mapped.parameters()} == {"cpu"}
    assert_alike(kind, mapped, whole, composed)
    assert_same_predictions(kind, method, mapped, whole, composed)


@pytest.mark.parametrize("kind", sorted(MODELS))
def test_a_block_offloaded_to_the_disk_predicts_as_the_model_read_whole(
    kind: str, tmp_path: Path
) -> None:
    composed, method = saved(kind, tmp_path / "model")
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
    assert_alike(kind, offloaded, whole, composed)
    assert_same_predictions(kind, method, offloaded, whole, composed)


# --- the first parameter offloaded --------------------------------------------------

SAMPLERS: dict[str, Callable[[], Sampler]] = {
    "transformer": lambda: MaskedAncestralSampler(LinearTimeGrid(4)),
    "llada": lambda: LLaDASampler(num_steps=4, block_length=4),
    "dream": lambda: DreamSampler(num_steps=4),
    "nemotron": lambda: NemotronDiffusionSampler(4, use_cache=True),
}


def first_on_disk(model: PreTrainedModel, path: Path) -> PreTrainedModel:
    """``model`` saved and read with the module of its first parameter (the
    token embedding) on the disk and every other module on the CPU."""
    first = next(name for name, _ in model.named_parameters()).rpartition(".")[0]
    placed: dict[str, str] = {}

    def place(module: nn.Module, prefix: str) -> None:
        for name, child in module.named_children():
            if first.startswith(f"{prefix}{name}."):
                place(child, f"{prefix}{name}.")
            else:
                placed[prefix + name] = "disk" if prefix + name == first else "cpu"

    place(model, "")
    assert placed[first] == "disk"
    model.save_pretrained(path / "model")
    return type(model).from_pretrained(
        path / "model", device_map=placed, offload_folder=str(path / "offload")
    )


def in_cpu_memory(model: PreTrainedModel, path: Path) -> PreTrainedModel:
    """Every weight kept in the CPU's memory and loaded for each call, with
    the CPU as the device the calls run on. It simulates the hooks Accelerate
    puts on the modules a map leaves on the CPU when others are on a GPU; no
    GPU is used."""
    del path
    model = copy.deepcopy(model)
    cpu_offload(model, execution_device=torch.device("cpu"))
    return model


def in_chains(model: PreTrainedModel, path: Path) -> PreTrainedModel:
    """``in_cpu_memory`` with a hook that does nothing chained after each of
    Accelerate's, twice: Accelerate nests the chains."""
    model = in_cpu_memory(model, path)
    for module in model.modules():
        if hasattr(module, "_hf_hook"):
            for _ in range(2):
                add_hook_to_module(module, ModelHook(), append=True)
            assert isinstance(module._hf_hook, SequentialHook)
    return model


def sample(kind: str, model: Any) -> tuple[Tensor, int | None, Tensor]:
    generator = torch.Generator().manual_seed(5)
    out = SAMPLERS[kind]().sample(
        model,
        prompt_ids=torch.tensor([[3, 1, 4, 2]]),
        seq_len=12,
        generator=generator,
    )
    return out.tokens, out.nfe, generator.get_state()


@pytest.mark.parametrize("place", [first_on_disk, in_cpu_memory, in_chains])
@pytest.mark.parametrize("form", ["bound", "composed"])
@pytest.mark.parametrize("kind", sorted(MODELS))
def test_a_sampler_without_a_device_runs_with_the_first_parameter_offloaded(
    kind: str,
    form: str,
    place: Callable[[PreTrainedModel, Path], PreTrainedModel],
    tmp_path: Path,
) -> None:
    composed, plain, method = MODELS[kind]()
    whole = (plain if form == "bound" else composed).eval()
    offloaded = place(whole, tmp_path)
    # What transformers gives as the device: the first parameter's placeholder.
    assert offloaded.device.type == "meta"
    model, reference = offloaded, whole
    if form == "bound":
        model, reference = method.bind(offloaded), method.bind(whole)
        assert model.device == torch.device("cpu")
    tokens, nfe, state = sample(kind, model)
    expected, expected_nfe, expected_state = sample(kind, reference)
    assert torch.equal(tokens, expected)
    assert nfe == expected_nfe
    assert torch.equal(state, expected_state)
    assert offloaded.device.type == "meta"
