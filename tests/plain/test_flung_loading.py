"""Loading and saving the FLUNG 8B network under the publisher's names.

A small checkpoint in the published layout (``config.json`` and safetensors
under the publisher's tensor names, with DLMKit's seeded weights) is read
with ``from_pretrained`` alone: no renaming, no conversion. The loading
information is checked explicitly to be empty; the two tensors the model does
not hold (the velocity head) are checked by value against the file; the save
writes the published names and values of all the others, and reading it back
is again empty and equal.
"""

import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from transformers import AutoConfig, AutoModel, PreTrainedConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING

import dlmkit.models
from dlmkit.models import DiffusionLanguageModel, DiffusionNetwork, FLUNGModel
from dlmkit.models._network import SDPAAttention
from dlmkit.models._plain_registry import PLAIN_MODELS, register_plain_models
from dlmkit.models._saving import OwnNamesOnSave
from dlmkit.models.flung._network_call import FLUNGNetworkCall
from dlmkit.models.flung._plain_configuration import FlungConfig
from dlmkit.models.flung._plain_modeling import FlungModel
from dlmkit.models.flung.published import FLUNG_IGNORED_KEYS
from tests.models.ports import flung_cases as cases
from tests.models.ports.test_flung_published import (
    PUBLISHED,
    PUBLISHED_SHAPES,
    published_config,
    write_published,
)
from tests.support.ignored_tensors import check_ignored_tensors

Register = Callable[[Callable[[], object]], None]

LOADING_INFO = ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}


def _load(
    directory: Path, load: Any = FlungModel, **options: Any
) -> tuple[FlungModel, dict[str, Any]]:
    # transformers' annotation (the model alone) does not describe the pair.
    return cast(
        tuple[FlungModel, dict[str, Any]],
        load.from_pretrained(directory, output_loading_info=True, **options),
    )


def _load_clean(directory: Path, load: Any = FlungModel) -> FlungModel:
    """The model of ``directory``, loaded with nothing missing, unexpected or
    mismatched."""
    model, info = _load(directory, load)
    assert set(info) == set(LOADING_INFO)
    for kind in LOADING_INFO:
        assert len(info[kind]) == 0, (kind, info[kind])
    assert type(model) is FlungModel
    assert type(model.config) is FlungConfig
    return model


def _held(state: dict[str, Tensor]) -> dict[str, Tensor]:
    """The tensors of a published file that the model holds."""
    return {k: v for k, v in state.items() if k not in FLUNG_IGNORED_KEYS}


def _assert_same(actual: dict[str, Tensor], expected: dict[str, Tensor]) -> None:
    assert sorted(actual) == sorted(expected)
    for name, value in expected.items():
        assert actual[name].dtype == value.dtype, name
        assert torch.equal(actual[name], value), name


def _tiny() -> FlungModel:
    torch.manual_seed(0)
    return FlungModel(FlungConfig.from_dict(published_config()))


# --- loading ------------------------------------------------------------------


@pytest.mark.parametrize("dtype", sorted(DTYPES))
def test_a_published_checkpoint_loads_with_nothing_missing_unexpected_or_mismatched(
    tmp_path: Path, plain_auto: Register, dtype: str
) -> None:
    plain_auto(register_plain_models)
    state = write_published(tmp_path, DTYPES[dtype])
    model = _load_clean(tmp_path, AutoModel)
    _assert_same(model.state_dict(), _held(state))
    assert not model.training
    # The two tensors the model does not hold, by value.
    check_ignored_tensors(
        tmp_path / "model.safetensors",
        held=set(model.state_dict()),
        expected={
            name: value
            for name, value in cases.published_only(DTYPES[dtype]).items()
            if name in FLUNG_IGNORED_KEYS
        },
    )


def test_the_class_loads_the_checkpoint_without_a_registration(tmp_path: Path) -> None:
    state = write_published(tmp_path)
    assert "flung" not in CONFIG_MAPPING
    _assert_same(_load_clean(tmp_path).state_dict(), _held(state))


def test_the_model_holds_the_embedding_table(tmp_path: Path) -> None:
    state = write_published(tmp_path)
    model = _load_clean(tmp_path)
    assert isinstance(model.embed_table, nn.Embedding)
    assert model.get_input_embeddings() is model.embed_table
    assert torch.equal(model.embed_table.weight, state["embed_table.weight"])
    # One tensor under one name, the composed model's table.
    composed = DiffusionLanguageModel.from_pretrained(tmp_path)
    table = composed.representation
    assert table is not None
    assert torch.equal(model.embed_table.weight, table.embedding.weight)
    assert [name for name, _ in model.named_parameters() if "embed_table" in name] == [
        "embed_table.weight"
    ]


@pytest.mark.parametrize("name", FLUNG_IGNORED_KEYS)
def test_a_deviating_ignored_tensor_loads_unnoticed_and_fails_the_value_check(
    tmp_path: Path, name: str
) -> None:
    """The load itself cannot tell: that is why the values are checked."""
    state = write_published(tmp_path)
    file = tmp_path / "model.safetensors"
    expected = {key: state[key].clone() for key in FLUNG_IGNORED_KEYS}
    held = set(_load_clean(tmp_path).state_dict())
    check_ignored_tensors(file, held, expected)

    changed = state[name].clone()
    changed.view(-1)[-1] = torch.nextafter(
        changed.view(-1)[-1], torch.tensor(torch.inf)
    )
    save_file({**state, name: changed}, file, metadata={"format": "pt"})
    _assert_same(_load_clean(tmp_path).state_dict(), _held(state))
    with pytest.raises(AssertionError, match=re.escape(name)):
        check_ignored_tensors(file, held, expected)

    # Another dtype or shape, a missing tensor, and one more than expected.
    for tensors in (
        {**state, name: state[name].double()},
        {**state, name: state[name][:-1].clone()},
        {key: value for key, value in state.items() if key != name},
        {**state, "flow_velocity_head.extra": torch.zeros(1)},
    ):
        save_file(tensors, file, metadata={"format": "pt"})
        with pytest.raises(AssertionError, match="flow_velocity_head"):
            check_ignored_tensors(file, held, expected)


@pytest.mark.parametrize(
    "stray",
    [
        "flow_velocity_head.extra",
        "x.flow_velocity_head.weight",
        # "$" in a regular expression also matches before a final newline.
        "flow_velocity_head.weight\n",
        "flow_velocity_head.bias\n",
        "blocks.9.mlp.weight",
    ],
)
def test_only_the_two_tensors_of_the_velocity_head_are_ignored(
    tmp_path: Path, stray: str
) -> None:
    state = write_published(tmp_path)
    save_file(
        {**state, stray: torch.zeros(2)},
        tmp_path / "model.safetensors",
        metadata={"format": "pt"},
    )
    _, info = _load(tmp_path)
    assert set(info["unexpected_keys"]) == {stray}
    assert not info["missing_keys"] and not info["mismatched_keys"]


def test_every_published_name_and_shape_is_the_models() -> None:
    """Against the names and shapes of the real file's header."""
    with torch.device("meta"):
        model = FlungModel(FlungConfig.from_dict(PUBLISHED))
    actual = {name: tuple(value.shape) for name, value in model.state_dict().items()}
    assert actual == {
        name: shape
        for name, shape in PUBLISHED_SHAPES.items()
        if name not in FLUNG_IGNORED_KEYS
    }


# --- saving -------------------------------------------------------------------


@pytest.mark.parametrize("original_format", [None, True, False])
@pytest.mark.parametrize("dtype", sorted(DTYPES))
def test_the_save_writes_the_published_names_and_values(
    tmp_path: Path, dtype: str, original_format: bool | None
) -> None:
    """All but the velocity head's, whatever ``save_original_format`` says."""
    state = write_published(tmp_path / "published", DTYPES[dtype])
    model = _load_clean(tmp_path / "published")
    if original_format is None:
        model.save_pretrained(tmp_path / "saved")
    else:
        model.save_pretrained(tmp_path / "saved", save_original_format=original_format)
    _assert_same(load_file(tmp_path / "saved" / "model.safetensors"), _held(state))


@pytest.mark.parametrize("dtype", sorted(DTYPES))
def test_a_saved_model_reads_back_with_nothing_missing_and_the_same_values(
    tmp_path: Path, plain_auto: Register, dtype: str
) -> None:
    plain_auto(register_plain_models)
    write_published(tmp_path / "published", DTYPES[dtype])
    model = _load_clean(tmp_path / "published", AutoModel)
    model.save_pretrained(tmp_path / "saved")
    again = _load_clean(tmp_path / "saved", AutoModel)
    _assert_same(again.state_dict(), model.state_dict())
    assert again.config.to_dict() | {"_name_or_path": None} == (
        model.config.to_dict() | {"_name_or_path": None}
    )
    call = cases.row_time_call(DTYPES[dtype])
    logits = [
        network(
            latents=call.x.to(DTYPES[dtype]),
            timestep=call.t,
            target_time=call.target_time,
            self_condition=call.self_condition,
            position_ids=call.positions,
        ).logits
        for network in (model, again)
    ]
    assert torch.equal(logits[0], logits[1])


# --- the class ------------------------------------------------------------------


def test_the_names_are_those_the_published_file_points_to() -> None:
    names = {k: v.rsplit(".", 1)[1] for k, v in PUBLISHED["auto_map"].items()}
    assert names == {
        "AutoConfig": FlungConfig.__name__,
        "AutoModel": FlungModel.__name__,
    }
    assert PUBLISHED["architectures"] == [FlungModel.__name__]
    assert PUBLISHED["model_type"] == FlungConfig.model_type
    # Private: no public name of the package.
    for name in names.values():
        assert name not in dlmkit.models.__all__
        assert not hasattr(dlmkit.models, name)


def test_the_declarations_of_the_network() -> None:
    assert FlungModel.__bases__ == (FLUNGNetworkCall, SDPAAttention, DiffusionNetwork)
    # The save of the model's own names, which are the publisher's.
    assert issubclass(FlungModel, OwnNamesOnSave)
    assert not issubclass(FlungModel, FLUNGModel)
    assert FlungModel._no_split_modules == ["FlungBlock"]
    assert FlungModel.supports_gradient_checkpointing is (
        FLUNGModel.supports_gradient_checkpointing
    )
    for name in ("capabilities", "forward"):
        # One copy, stated on each class for its own forward.
        assert vars(FlungModel)[name] is vars(FLUNGModel)[name]
    for name in ("state_type", "state_inputs", "cache_layer_types", "reads_time"):
        assert getattr(FlungModel, name) is getattr(FLUNGModel, name)
    model = _tiny()
    assert not model.reads_tokens
    assert (model.vocab_size, model.embedding_dim) == (cases.VOCAB, cases.HIDDEN)
    assert model.config._attn_implementation == "sdpa"
    assert not model.can_generate() and not hasattr(model, "generate")


def test_the_embeddings_are_not_replaced_nor_resized() -> None:
    model = _tiny()
    assert model.get_output_embeddings() is model.output_head.proj
    with pytest.raises(NotImplementedError, match="vocabulary"):
        model.resize_token_embeddings(cases.VOCAB + 8)
    with pytest.raises(NotImplementedError, match="vocabulary"):
        model.set_input_embeddings(nn.Embedding(cases.VOCAB, cases.HIDDEN))
    with pytest.raises(NotImplementedError, match="output layer"):
        model.set_output_embeddings(nn.Linear(cases.HIDDEN, cases.VOCAB))


def test_a_new_model_starts_with_the_rules_of_the_composed_network() -> None:
    model = _tiny()
    state = model.state_dict()
    zero = {name for name, value in state.items() if not value.any()}
    assert zero == {
        "output_head.proj.weight",
        "output_head.proj.bias",
        "ref_time_embed.mlp.out_layer.weight",
        "ref_time_embed.mlp.out_layer.bias",
        "self_cond_proj.bias",
        *(f"blocks.{i}.{m}.lin.weight" for i in range(2) for m in ("mod1", "mod2")),
    }
    eye = torch.eye(cases.HIDDEN)
    expected = torch.cat([eye, torch.zeros_like(eye)], dim=1)
    assert torch.equal(state["self_cond_proj.weight"], expected)
    for i in range(cases.LAYERS):
        for norm in ("query_norm", "key_norm"):
            scale = state[f"blocks.{i}.attn.norm.{norm}.scale"]
            assert torch.equal(scale, torch.ones_like(scale))
        for name in ("attn.qkv", "attn.proj", "mlp.0", "mlp.2"):
            weight = state[f"blocks.{i}.{name}.weight"]
            # N(0, 0.02^2) truncated at two standard deviations.
            assert 0.01 < float(weight.std()) < 0.02
            assert float(weight.abs().max()) <= 0.04
    # N(0, 1): 97 * 64 draws, five standard errors of the deviation.
    table = state["embed_table.weight"]
    assert abs(float(table.std()) - 1) < 5 / (2 * table.numel()) ** 0.5


# --- the registration -----------------------------------------------------------


def test_the_registry_holds_the_pair_and_registers_only_when_called(
    plain_auto: Register,
) -> None:
    assert PLAIN_MODELS.count((FlungConfig, FlungModel)) == 1
    assert "flung" not in CONFIG_MAPPING
    plain_auto(register_plain_models)
    # Calling it again changes nothing.
    register_plain_models()
    assert CONFIG_MAPPING["flung"] is FlungConfig
    assert AutoModel._model_mapping[FlungConfig] is FlungModel


def test_the_registration_refuses_another_configuration_and_registers_nothing(
    plain_auto: Register,
) -> None:
    class ThirdPartyConfig(PreTrainedConfig):
        model_type = "flung"

    plain_auto(lambda: AutoConfig.register("flung", ThirdPartyConfig))
    with pytest.raises(ValueError, match="flung"):
        register_plain_models()
    assert CONFIG_MAPPING["flung"] is ThirdPartyConfig
    for config, _ in PLAIN_MODELS:
        assert config not in AutoModel._model_mapping, config


def test_the_registration_refuses_another_model_for_the_configuration(
    plain_auto: Register,
) -> None:
    class ThirdPartyModel(FlungModel):
        pass

    plain_auto(lambda: AutoModel.register(FlungConfig, ThirdPartyModel))
    with pytest.raises(ValueError, match="already registered"):
        register_plain_models()
    assert AutoModel._model_mapping[FlungConfig] is ThirdPartyModel
    assert "flung" not in CONFIG_MAPPING
