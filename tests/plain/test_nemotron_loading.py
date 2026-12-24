"""Loading and saving the Nemotron-Labs-Diffusion network under the
publishers' names.

A small checkpoint in the published layout (``config.json`` and safetensors
under ``encoder.*`` and ``diffusion_head.*``) is read with ``from_pretrained``
alone: no renaming, no conversion. The loading information is checked
explicitly to be empty, the modules are real attributes under one name each,
the outputs are those of the network with transformers' names given the same
weights, the default save writes the published names and values, and reading
the save back is again empty and equal. "Published layout" here means a
synthetic checkpoint: the publishers' names, with random values taken from the
composed network. The output layer shares the input embedding's tensor in a
network built, or saved and read back, with ``tie_word_embeddings``; a
checkpoint that holds two different tensors keeps them, whatever the flag.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from safetensors.torch import load_file
from torch import Tensor, nn
from transformers import (
    AutoConfig,
    AutoModel,
    GenerationConfig,
    GenerationMixin,
    PreTrainedConfig,
)
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from transformers.models.ministral3.modeling_ministral3 import (
    Ministral3Model,
    Ministral3PreTrainedModel,
)

import dlmkit.models
from dlmkit.models import NemotronDiffusionModel
from dlmkit.models._network import DiffusionNetwork, NetworkOutput
from dlmkit.models._plain_registry import PLAIN_MODELS, register_plain_models
from dlmkit.models._saving import OwnNamesOnSave
from dlmkit.models.nemotron_diffusion._network_call import (
    NemotronDiffusionNetworkCall,
)
from dlmkit.models.nemotron_diffusion._plain_configuration import (
    NemotronLabsDiffusionConfig,
)
from dlmkit.models.nemotron_diffusion._plain_modeling import (
    NemotronLabsDiffusionModel,
)
from dlmkit.models.nemotron_diffusion.published import NEMOTRON_DIFFUSION_KEY_MAPPING
from dlmkit.protocols import _effective_capabilities
from tests.models.ports.test_nemotron_diffusion import (
    NEMOTRON_8B_PUBLISHED,
    VOCAB,
    _published_names,
    _rename,
    _tiny_published,
    _tokens,
    _write_published,
)
from tests.models.test_tied_embeddings import _NOT_TIED, _transformers_warnings
from tests.support.bits import assert_same_bits

Register = Callable[[Callable[[], object]], None]

LOADING_INFO = ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")


def _assert_empty(info: dict[str, Any]) -> None:
    assert set(info) == set(LOADING_INFO)
    for kind in LOADING_INFO:
        assert len(info[kind]) == 0, (kind, info[kind])


def _load(directory: Path, **options: Any) -> NemotronLabsDiffusionModel:
    # transformers' annotation (the model alone) does not describe the pair.
    model, info = cast(
        tuple[NemotronLabsDiffusionModel, dict[str, Any]],
        NemotronLabsDiffusionModel.from_pretrained(
            directory, output_loading_info=True, **options
        ),
    )
    _assert_empty(info)
    return model


def _load_auto(directory: Path) -> NemotronLabsDiffusionModel:
    model, info = AutoModel.from_pretrained(directory, output_loading_info=True)
    _assert_empty(info)
    assert type(model) is NemotronLabsDiffusionModel
    return model


def _published(
    directory: Path, **fields: Any
) -> tuple[dict[str, Tensor], NemotronDiffusionModel]:
    """The published layout with float32 tensors, which its ``torch_dtype``
    says (transformers loads a model in the dtype its file names)."""
    return _write_published(directory, torch_dtype="float32", **fields)


def _model(**fields: Any) -> NemotronLabsDiffusionModel:
    torch.manual_seed(0)
    options = {
        k: v
        for k, v in _tiny_published(torch_dtype="float32").items()
        if k != "model_type"
    }
    config = NemotronLabsDiffusionConfig(**{**options, **fields})
    return NemotronLabsDiffusionModel(config).eval()


# --- the published layout ----------------------------------------------------


def test_a_published_checkpoint_loads_with_nothing_missing_unexpected_or_mismatched(
    tmp_path: Path, plain_auto: Register
) -> None:
    plain_auto(register_plain_models)
    state, reference = _published(tmp_path)
    model = _load_auto(tmp_path)
    assert type(model.config) is NemotronLabsDiffusionConfig
    # The tensors are the published ones, under the published names.
    names = _published_names(model.config.num_hidden_layers)
    assert sorted(model.state_dict()) == sorted(names) == sorted(state)
    reference_state = reference.state_dict()
    for name, value in model.state_dict().items():
        assert_same_bits(value, state[name], name)
        mapped = _rename(name, NEMOTRON_DIFFUSION_KEY_MAPPING)
        assert_same_bits(value, reference_state[mapped], mapped)


def test_the_class_loads_the_checkpoint_without_a_registration(tmp_path: Path) -> None:
    state, _ = _published(tmp_path)
    assert "nemotron_labs_diffusion" not in CONFIG_MAPPING
    for name, value in _load(tmp_path).state_dict().items():
        assert_same_bits(value, state[name], name)


def test_the_checkpoint_loads_in_the_dtype_its_file_names_unless_one_is_given(
    tmp_path: Path,
) -> None:
    # The published files hold bfloat16 tensors and say so; here the tensors
    # are float32, so the file's field is what decides.
    state, _ = _write_published(tmp_path, torch_dtype="bfloat16")
    assert _load(tmp_path).dtype == torch.bfloat16
    model = _load(tmp_path, dtype=torch.float32)
    for name, value in model.state_dict().items():
        assert_same_bits(value, state[name], name)


def test_the_modules_are_real_attributes_under_one_name_each(tmp_path: Path) -> None:
    _published(tmp_path)
    model = _load(tmp_path)
    assert type(model.encoder) is Ministral3Model
    assert type(model.diffusion_head) is nn.Linear
    assert [name for name, _ in model.named_children()] == ["encoder", "diffusion_head"]
    assert set(vars(model)["_modules"]) == {"encoder", "diffusion_head"}
    for alias in ("model", "lm_head"):
        assert not hasattr(model, alias), alias
    # No module or parameter is reached under a second name.
    modules = list(model.named_modules(remove_duplicate=False))
    assert len({id(module) for _, module in modules}) == len(modules)
    parameters = list(model.named_parameters(remove_duplicate=False))
    assert len({id(parameter) for _, parameter in parameters}) == len(parameters)
    assert {name for name, _ in parameters} == set(model.state_dict())


@pytest.mark.parametrize("use_cache", [False, True])
def test_the_bidirectional_outputs_are_those_of_the_composed_network(
    tmp_path: Path, use_cache: bool
) -> None:
    # use_cache is kept from the file; without a cache argument it changes
    # no output.
    _, reference = _published(tmp_path, use_cache=use_cache)
    model = _load(tmp_path).eval()
    assert model.config.use_cache is use_cache
    tokens = _tokens()
    with torch.no_grad():
        logits = model(input_ids=tokens, timestep=torch.rand(2)).logits
        expected = reference(input_ids=tokens).logits
    assert logits.shape == (2, 12, VOCAB)
    assert_same_bits(logits, expected, "logits")


def test_the_outputs_do_not_depend_on_return_dict(tmp_path: Path) -> None:
    # The backbone returns a tuple under config.return_dict False unless it is
    # asked for a model output; the network returns its own output either way.
    _, composed = _published(tmp_path)
    tokens = _tokens()
    causal = torch.ones(12, 12, dtype=torch.bool).tril().expand(2, 1, 12, 12)
    for network in (_load(tmp_path).eval(), composed):
        for mask in (None, causal):
            network.config.return_dict = True
            with torch.no_grad():
                expected = network(input_ids=tokens, attention_mask=mask)
                network.config.return_dict = False
                got = network(input_ids=tokens, attention_mask=mask)
            assert type(got) is type(expected) is NetworkOutput
            assert_same_bits(got.logits, expected.logits, type(network).__name__)


# --- saving and reading back -------------------------------------------------


@pytest.mark.parametrize("original_format", [None, True, False])
def test_the_save_writes_the_published_names_and_values(
    tmp_path: Path, original_format: bool | None
) -> None:
    state, _ = _published(tmp_path / "published")
    model = _load(tmp_path / "published")
    if original_format is None:
        model.save_pretrained(tmp_path / "saved")
    else:
        model.save_pretrained(tmp_path / "saved", save_original_format=original_format)
    saved = load_file(tmp_path / "saved" / "model.safetensors")
    assert sorted(saved) == sorted(state)
    for name, value in state.items():
        assert_same_bits(saved[name], value, name)


def test_a_saved_model_reads_back_with_nothing_missing_and_the_same_values(
    tmp_path: Path, plain_auto: Register
) -> None:
    plain_auto(register_plain_models)
    _published(tmp_path / "published")
    model = _load_auto(tmp_path / "published")
    model.save_pretrained(tmp_path / "saved")
    again = _load_auto(tmp_path / "saved")
    assert sorted(again.state_dict()) == sorted(model.state_dict())
    for name, value in model.state_dict().items():
        assert_same_bits(again.state_dict()[name], value, name)
    assert again.config.to_dict() | {"_name_or_path": None} == (
        model.config.to_dict() | {"_name_or_path": None}
    )
    # The publishers' names of the classes, and their fields' values.
    saved = PreTrainedConfig.get_config_dict(tmp_path / "saved")[0]
    assert saved["model_type"] == "nemotron_labs_diffusion"
    assert saved["architectures"] == ["NemotronLabsDiffusionModel"]
    for key, value in _tiny_published().items():
        if key not in ("torch_dtype", "attn_implementation", "transformers_version"):
            assert saved[key] == value, key


# --- the tie -----------------------------------------------------------------


def _shares_storage(model: NemotronLabsDiffusionModel) -> bool:
    head, table = model.diffusion_head.weight, model.encoder.embed_tokens.weight
    assert (head is table) == (head.data_ptr() == table.data_ptr())
    return head is table


def test_the_output_layer_is_untied_unless_asked_for(tmp_path: Path) -> None:
    built = _model()
    assert not _shares_storage(built)
    assert not built.all_tied_weights_keys
    _published(tmp_path)
    loaded = _load(tmp_path)
    assert loaded.config.tie_word_embeddings is False
    assert not _shares_storage(loaded)


@pytest.mark.parametrize("source", ["argument", "file"])
def test_two_different_tensors_stay_untied_with_a_warning_although_the_flag_is_set(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    monkeypatch: pytest.MonkeyPatch,
    source: str,
) -> None:
    state, _ = _published(tmp_path)
    options: dict[str, Any] = {}
    if source == "argument":
        options["tie_word_embeddings"] = True
    else:
        written = {
            **_tiny_published(torch_dtype="float32"),
            "tie_word_embeddings": True,
        }
        (tmp_path / "config.json").write_text(json.dumps(written))
    with _transformers_warnings(caplog, monkeypatch) as logged:
        model = _load(tmp_path, **options)
    (record,) = logged
    assert _NOT_TIED in record.getMessage()
    assert "diffusion_head.weight" in record.getMessage()
    assert model.config.tie_word_embeddings is True
    assert not _shares_storage(model)
    for name, value in model.state_dict().items():
        assert_same_bits(value, state[name], name)


def test_a_tied_model_shares_one_tensor_and_reads_back_tied(tmp_path: Path) -> None:
    model = _model(tie_word_embeddings=True)
    assert _shares_storage(model)
    assert model.all_tied_weights_keys == {
        "diffusion_head.weight": "encoder.embed_tokens.weight"
    }
    assert "diffusion_head.weight" not in dict(model.named_parameters())
    model.save_pretrained(tmp_path)
    saved = load_file(tmp_path / "model.safetensors")
    assert set(saved) == set(model.state_dict()) - {"diffusion_head.weight"}
    again = _load(tmp_path).eval()
    assert again.config.tie_word_embeddings is True
    assert _shares_storage(again)
    tokens = _tokens()
    with torch.no_grad():
        assert_same_bits(
            again(input_ids=tokens).logits, model(input_ids=tokens).logits, "logits"
        )


@pytest.mark.parametrize("tie", [False, True], ids=["untied", "tied"])
def test_resizing_replaces_both_embeddings_and_keeps_the_tie(tie: bool) -> None:
    model = _model(tie_word_embeddings=tie)
    model.resize_token_embeddings(VOCAB + 16, mean_resizing=False)
    assert model.get_input_embeddings() is model.encoder.embed_tokens
    assert model.get_output_embeddings() is model.diffusion_head
    assert model.encoder.embed_tokens.weight.shape == (VOCAB + 16, 32)
    assert model.diffusion_head.weight.shape == (VOCAB + 16, 32)
    assert model.vocab_size == model.config.vocab_size == VOCAB + 16
    assert _shares_storage(model) == tie


# --- the class ---------------------------------------------------------------


def test_the_names_are_those_the_published_file_points_to() -> None:
    names = {
        key: value.rsplit(".", 1)[1]
        for key, value in NEMOTRON_8B_PUBLISHED["auto_map"].items()
    }
    assert names == {
        "AutoConfig": NemotronLabsDiffusionConfig.__name__,
        "AutoModel": NemotronLabsDiffusionModel.__name__,
    }
    assert NEMOTRON_8B_PUBLISHED["architectures"] == [
        NemotronLabsDiffusionModel.__name__
    ]
    # Private: no public name of the package.
    for name in names.values():
        assert name not in dlmkit.models.__all__
        assert not hasattr(dlmkit.models, name)


def test_the_declarations_of_the_network() -> None:
    cls = NemotronLabsDiffusionModel
    assert cls.__bases__ == (
        NemotronDiffusionNetworkCall,
        DiffusionNetwork,
        Ministral3PreTrainedModel,
        GenerationMixin,
    )
    # The save of the model's own names, which are the publishers'.
    assert issubclass(cls, OwnNamesOnSave)
    # Independent of the composed port's public class.
    assert not issubclass(cls, NemotronDiffusionModel)
    assert cls.config_class is NemotronLabsDiffusionConfig
    assert cls.base_model_prefix == "encoder"
    assert cls._tied_weights_keys == {
        "diffusion_head.weight": "encoder.embed_tokens.weight"
    }
    assert cls._no_split_modules == ["Ministral3DecoderLayer"]
    assert cls.supports_gradient_checkpointing is True
    assert cls._init_weights is Ministral3PreTrainedModel._init_weights
    assert cls.reads_time is False
    assert cls.state_type is NemotronDiffusionModel.state_type
    assert cls.cache_layer_types == NemotronDiffusionModel.cache_layer_types
    model = _model()
    assert model.base_model is model.encoder
    assert model.vocab_size == VOCAB


def test_the_capabilities_are_the_class_s_own_and_those_of_the_port() -> None:
    model = _model()
    assert "capabilities" in vars(NemotronLabsDiffusionModel)
    assert "forward" in vars(NemotronLabsDiffusionModel)
    declared, why = _effective_capabilities(model, "forward")
    assert why == ""
    assert declared == (
        "attention_structure",
        "position_ids",
        "positionwise_time",
        "prefix_cache",
    )


def test_the_network_generates_for_transformers() -> None:
    # What generate computes and what the configuration holds are checked in
    # test_nemotron_generate.py.
    model = _model()
    assert model.can_generate() is True
    assert "generate" in vars(NemotronLabsDiffusionModel)
    assert type(model.generation_config) is GenerationConfig


# --- the registration --------------------------------------------------------


def test_the_registry_holds_the_pair_and_registers_only_when_called(
    plain_auto: Register,
) -> None:
    pair = (NemotronLabsDiffusionConfig, NemotronLabsDiffusionModel)
    assert PLAIN_MODELS.count(pair) == 1
    assert "nemotron_labs_diffusion" not in CONFIG_MAPPING
    plain_auto(register_plain_models)
    # Calling it again changes nothing.
    register_plain_models()
    assert CONFIG_MAPPING["nemotron_labs_diffusion"] is NemotronLabsDiffusionConfig
    assert (
        AutoModel._model_mapping[NemotronLabsDiffusionConfig]
        is NemotronLabsDiffusionModel
    )


def test_the_registration_refuses_another_configuration_and_registers_nothing(
    plain_auto: Register,
) -> None:
    class ThirdPartyConfig(PreTrainedConfig):
        model_type = "nemotron_labs_diffusion"

    plain_auto(lambda: AutoConfig.register("nemotron_labs_diffusion", ThirdPartyConfig))
    with pytest.raises(ValueError, match="nemotron_labs_diffusion"):
        register_plain_models()
    assert CONFIG_MAPPING["nemotron_labs_diffusion"] is ThirdPartyConfig
    for config, _ in PLAIN_MODELS:
        assert config not in AutoModel._model_mapping, config


def test_the_registration_refuses_another_model_for_the_configuration(
    plain_auto: Register,
) -> None:
    class ThirdPartyModel(NemotronLabsDiffusionModel):
        pass

    plain_auto(lambda: AutoModel.register(NemotronLabsDiffusionConfig, ThirdPartyModel))
    with pytest.raises(ValueError, match="already registered"):
        register_plain_models()
    assert AutoModel._model_mapping[NemotronLabsDiffusionConfig] is ThirdPartyModel
    assert "nemotron_labs_diffusion" not in CONFIG_MAPPING
