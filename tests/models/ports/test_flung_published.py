"""The published FLUNG 8B format, read by ``FlungModel``, and the
inference-only method ``flung_8b_method``, at small sizes with DLMKit's seeded
weights, on the CPU, offline.

The checkpoints in the publisher's layout are written here: the weights of
``flung_cases.py`` under the published names (``flung_cases.published_name``),
with the two published tensors the network does not hold (the velocity head) and
the embedding table (``flung_cases.published_only``), saved as safetensors with a
``config.json`` in the publisher's form (``PUBLISHED``, the published file, with
the setting's sizes). The routine's calls of ``test_flung.py`` through the model
read from them give the directly built model's logits, keys and values, and the
recorded references of the publisher's network, bit for bit.

The names and shapes of the real checkpoint (``PUBLISHED_SHAPES``) are those
of the safetensors header of ``black-forest-labs/flung-8b`` at the pinned
revision; no tensor of it is read.
"""

import copy
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file
from torch import Tensor
from transformers import AutoModel

from dlmkit.methods import (
    BoundMethod,
    flung_8b_method,
    flung_8b_sampler,
)
from dlmkit.models.flung._plain_configuration import FlungConfig
from dlmkit.models.flung._plain_modeling import FlungModel
from dlmkit.objectives import InferenceOnlyObjective
from dlmkit.parameterizations import SoftmaxParameterization
from dlmkit.processes import GaussianDiffusion
from dlmkit.registry import to_config
from dlmkit.schedules import LinearGaussianSchedule
from tests.models.ports import compare_flung_8b
from tests.models.ports import flung_cases as cases

# Not used here: tests of another directory import this name from this module.
from tests.models.ports.composed_ports import (
    flung_reference_network as reference_network,  # noqa: F401
)
from tests.models.ports.test_flung import (
    DTYPES,
    SETTINGS,
    _model,
    _reference,
    _routine,
)

# Every warning fails these tests.
pytestmark = pytest.mark.filterwarnings("error")

# The published config.json of black-forest-labs/flung-8b at the pinned
# revision.
PUBLISHED: dict[str, Any] = cases.PUBLISHED_CONFIG

# The tensors of the published model.safetensors (287, all bf16): those of
# each of the 34 blocks, then the others.
_BLOCK_SHAPES: dict[str, tuple[int, ...]] = {
    "attn.norm.key_norm.scale": (64,),
    "attn.norm.query_norm.scale": (64,),
    "attn.proj.weight": (3584, 3584),
    "attn.qkv.weight": (10752, 3584),
    "mlp.0.weight": (19200, 3584),
    "mlp.2.weight": (3584, 9600),
    "mod1.lin.weight": (10752, 3584),
    "mod2.lin.weight": (10752, 3584),
}
PUBLISHED_SHAPES: dict[str, tuple[int, ...]] = {
    **{
        f"blocks.{layer}.{name}": shape
        for layer in range(34)
        for name, shape in _BLOCK_SHAPES.items()
    },
    "embed_table.weight": (151936, 3584),
    "flow_velocity_head.bias": (3584,),
    "flow_velocity_head.weight": (3584, 3584),
    "output_head.proj.bias": (151936,),
    "output_head.proj.weight": (151936, 3584),
    "ref_time_embed.mlp.in_layer.bias": (3584,),
    "ref_time_embed.mlp.in_layer.weight": (3584, 256),
    "ref_time_embed.mlp.out_layer.bias": (3584,),
    "ref_time_embed.mlp.out_layer.weight": (3584, 3584),
    "self_cond_proj.bias": (3584,),
    "self_cond_proj.weight": (3584, 7168),
    "time_embed.mlp.in_layer.bias": (3584,),
    "time_embed.mlp.in_layer.weight": (3584, 256),
    "time_embed.mlp.out_layer.bias": (3584,),
    "time_embed.mlp.out_layer.weight": (3584, 3584),
}
VELOCITY_HEAD = ("flow_velocity_head.weight", "flow_velocity_head.bias")


@pytest.fixture(autouse=True)
def _one_thread() -> Iterator[None]:
    """One intra-op thread, as the references were recorded with."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


# -- a checkpoint in the publisher's layout --------------------------------


def published_config(setting: cases.Setting = cases.TINY) -> dict[str, Any]:
    """The published ``config.json`` with the sizes of ``setting``."""
    return {
        **copy.deepcopy(PUBLISHED),
        "vocab_size": setting.vocab,
        "d_model": setting.hidden,
        "embed_rep_dim": setting.hidden,
        "depth": setting.layers,
        "n_heads": setting.heads,
    }


def published_state(
    dtype: torch.dtype = torch.float32, setting: cases.Setting = cases.TINY
) -> dict[str, Tensor]:
    """The tensors of a checkpoint in the publisher's layout: the network's
    weights of ``flung_cases.py`` under the published names, the embedding
    table and the velocity head."""
    state = {
        cases.published_name(name): tensor
        for name, tensor in cases.weights(dtype, setting).items()
    }
    state.update(cases.published_only(dtype, setting))
    return state


def write_published(
    directory: Path,
    dtype: torch.dtype = torch.float32,
    setting: cases.Setting = cases.TINY,
) -> dict[str, Tensor]:
    """A checkpoint in the publisher's layout in ``directory``: its tensors
    (returned) and ``config.json``."""
    directory.mkdir(parents=True, exist_ok=True)
    state = published_state(dtype, setting)
    save_file(state, directory / "model.safetensors", metadata={"format": "pt"})
    config = published_config(setting)
    name = str(dtype).removeprefix("torch.")
    config["dtype"] = config["torch_dtype"] = name
    (directory / "config.json").write_text(json.dumps(config, indent=2))
    return state


def _load(directory: Path, **options: Any) -> tuple[FlungModel, Any]:
    model, info = AutoModel.from_pretrained(
        directory, output_loading_info=True, **options
    )
    assert type(model) is FlungModel
    return model, info


# -- loading ------------------------------------------------------------------


def test_a_publishers_checkpoint_loads_with_every_tensor_accounted_for(
    tmp_path: Path,
) -> None:
    state = write_published(tmp_path)
    model, info = _load(tmp_path)
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    assert not info["mismatched_keys"]
    assert not model.training
    # Every tensor of the file but the velocity head, under its own name.
    loaded = model.state_dict()
    assert sorted(loaded) == sorted(set(state) - set(VELOCITY_HEAD))
    for name, value in loaded.items():
        assert torch.equal(value, state[name]), name


@pytest.mark.parametrize("name", sorted(DTYPES))
@pytest.mark.parametrize("setting", sorted(SETTINGS))
def test_the_loaded_model_gives_the_publishers_logits_keys_and_values_bit_for_bit(
    tmp_path: Path, setting: str, name: str
) -> None:
    """The routine's calls of ``test_flung.py`` through the loaded model: the
    same logits, keys, values and attention layouts as the directly built
    model with the same weights, and as the references recorded from the
    publisher's network."""
    dtype, sizes = DTYPES[name], SETTINGS[setting]
    write_published(tmp_path, dtype, sizes)
    network, _ = _load(tmp_path)
    assert network.dtype == dtype
    loaded: BoundMethod = flung_8b_method().bind(network)
    actual = _routine(loaded, dtype, sizes)
    assert actual == _routine(_model(dtype, sizes), dtype, sizes)
    recorded = _reference(sizes)["runs"][name]["calls"]
    assert list(actual) == list(recorded)
    for call, result in actual.items():
        expected = recorded[call]
        assert result["argmax"] == expected["logits"]["argmax"], call
        logits = {key: expected["logits"][key] for key in ("shape", "dtype", "sha256")}
        assert result["logits"] == logits, call
        assert result["cache"] == expected["cache"], call
        assert result["attention"] == expected["attention"], call


def test_the_loaded_representation_is_the_published_clean_state(
    tmp_path: Path,
) -> None:
    """The representation reads the published table: a token's clean state is
    its row, normalised and times 1.2."""
    state = write_published(tmp_path)
    model, _ = _load(tmp_path)
    representation = model.token_representation
    assert type(flung_8b_method().bind(model).representation) is type(representation)
    tokens = torch.tensor([[0, 5, 96, 41]])
    table = state["embed_table.weight"]
    expected = 1.2 * torch.nn.functional.normalize(table[tokens], dim=-1)
    with torch.no_grad():
        assert torch.equal(representation.encode(tokens), expected)


@pytest.mark.parametrize(
    "name",
    [
        "blocks.0.attn.qkv.weight",
        "blocks.1.mod2.lin.weight",
        "ref_time_embed.mlp.out_layer.bias",
        "output_head.proj.weight",
        "embed_table.weight",
    ],
)
def test_a_missing_tensor_is_reported_and_named(tmp_path: Path, name: str) -> None:
    state = write_published(tmp_path)
    del state[name]
    save_file(state, tmp_path / "model.safetensors", metadata={"format": "pt"})
    _, info = _load(tmp_path)
    assert set(info["missing_keys"]) == {name}
    assert not info["unexpected_keys"]


def test_a_checkpoint_without_the_velocity_head_loads(tmp_path: Path) -> None:
    state = write_published(tmp_path)
    for name in VELOCITY_HEAD:
        del state[name]
    save_file(state, tmp_path / "model.safetensors", metadata={"format": "pt"})
    _, info = _load(tmp_path)
    assert not info["missing_keys"] and not info["unexpected_keys"]


@pytest.mark.parametrize(
    "stray",
    [
        "blocks.0.attn.extra.weight",
        "blocks.9.attn.qkv.weight",
        "embed_table.bias",
        "flow_velocity_head.extra",
        "head.weight",
        "embedding.weight",
    ],
)
def test_an_unexpected_tensor_is_reported_and_named(tmp_path: Path, stray: str) -> None:
    state = write_published(tmp_path)
    state[stray] = torch.zeros(2)
    save_file(state, tmp_path / "model.safetensors", metadata={"format": "pt"})
    _, info = _load(tmp_path)
    assert set(info["unexpected_keys"]) == {stray}
    assert not info["missing_keys"]


@pytest.mark.parametrize("change", ["missing", "unexpected"])
def test_the_comparison_tools_refuse_an_incomplete_checkpoint(
    tmp_path: Path, change: str
) -> None:
    # ``compare_sigma_8b.py`` reads with the same function.
    state = write_published(tmp_path)
    files = [tmp_path / "model.safetensors"]
    assert type(compare_flung_8b.read_network(files, FlungModel)) is FlungModel
    if change == "missing":
        del state["output_head.proj.bias"]
    else:
        state["extra"] = torch.zeros(2)
    save_file(state, files[0], metadata={"format": "pt"})
    with pytest.raises(SystemExit, match=f"{change}_keys"):
        compare_flung_8b.read_network(files, FlungModel)


def test_a_saved_model_reads_back_bitwise(tmp_path: Path) -> None:
    write_published(tmp_path / "published")
    model, _ = _load(tmp_path / "published")
    model.save_pretrained(tmp_path / "saved")
    reloaded, info = _load(tmp_path / "saved")
    assert not info["missing_keys"] and not info["unexpected_keys"]
    for key, value in model.state_dict().items():
        assert torch.equal(reloaded.state_dict()[key], value), key
    results = [
        _routine(flung_8b_method().bind(network), torch.float32, cases.TINY)
        for network in (reloaded, model)
    ]
    assert results[0] == results[1]


# -- the names --------------------------------------------------------------


def test_the_test_side_names_are_the_models() -> None:
    """``flung_cases.published_name`` (which the recording script reads, with
    no import of DLMKit) gives the model's names."""
    with torch.device("meta"):
        model = FlungModel(FlungConfig(**published_config(cases.FAR)))
    names = [*cases.weights(torch.float32, cases.FAR)]
    assert {cases.published_name(name) for name in names} | {
        "embed_table.weight"
    } == set(model.state_dict())


def test_the_real_checkpoints_names_and_shapes_fit_the_model() -> None:
    assert len(PUBLISHED_SHAPES) == 287
    with torch.device("meta"):
        model = FlungModel(FlungConfig(**PUBLISHED))
    expected = {name: tuple(value.shape) for name, value in model.state_dict().items()}
    read = {
        name: shape
        for name, shape in PUBLISHED_SHAPES.items()
        if name not in VELOCITY_HEAD
    }
    assert read == expected


# -- the configuration and the method ----------------------------------------


def test_the_published_configuration_is_the_default_network() -> None:
    config = FlungConfig(**PUBLISHED)
    sizes = ("vocab_size", "d_model", "depth", "n_heads", "intermediate_size")
    for name in sizes:
        assert getattr(config, name) == getattr(FlungConfig(), name), name
    assert config.intermediate_size == 9600
    wider = FlungConfig(**{**PUBLISHED, "swiglu_mult": 4.0})
    assert wider.intermediate_size == 4 * 3584


def test_a_refused_option_is_refused_when_loading(tmp_path: Path) -> None:
    write_published(tmp_path)
    config = json.loads((tmp_path / "config.json").read_text())
    config["rep_mode"] = "simplex"
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="rep_mode = 'simplex'"):
        AutoModel.from_pretrained(tmp_path)


def test_the_method_has_the_published_structure_and_sampler() -> None:
    method = flung_8b_method()
    assert to_config(method.process) == (
        GaussianDiffusion(LinearGaussianSchedule()).to_config()
    )
    assert to_config(method.parameterization) == SoftmaxParameterization().to_config()
    # The published model is for inference only.
    assert to_config(method.objective) == InferenceOnlyObjective().to_config()
    # The publisher's generation routine, with its default settings.
    sampler = flung_8b_sampler()
    assert (sampler.eos_token_id, sampler.pad_token_id) == (151645, 151643)
    defaults = PUBLISHED["generation_defaults"]
    for name in ("steps", "stable_stop", "temperature", "top_p", "max_new_tokens"):
        assert getattr(sampler, name) == defaults[name], name
