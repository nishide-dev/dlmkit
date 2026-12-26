"""Loading and saving the Nemotron-Labs-Sigma network under the publisher's
names.

A small checkpoint in the published layout (``config.json`` and safetensors,
one file or shards, under the publisher's tensor names, with DLMKit's seeded
weights) is read with ``from_pretrained`` alone: no renaming, no conversion.
The loading information is checked explicitly to be empty; the two tensors the
model does not hold are checked by value against the files; the save writes the
published names of all the others with the model's values, and reading it back
is again empty and equal. The checkpoints have the published mix of dtypes (bf16
but for three float32 tensors), or float32 throughout. The first are read in
bf16 throughout, as the composed port reads them, so the two of the three that
the model holds are rounded; read in float32, they keep the file's values.
"""

import hashlib
import json
import re
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor, nn
from transformers import AutoConfig, AutoModel, PreTrainedConfig
from transformers.models.auto.configuration_auto import CONFIG_MAPPING
from transformers.models.ministral3.modeling_ministral3 import (
    Ministral3PreTrainedModel,
)

import dlmkit.models
from dlmkit.models import DiffusionLanguageModel, DiffusionNetwork, NemotronSigmaModel
from dlmkit.models._plain_registry import PLAIN_MODELS, register_plain_models
from dlmkit.models._saving import OwnNamesOnSave
from dlmkit.models.nemotron_sigma._network_call import NemotronSigmaNetworkCall
from dlmkit.models.nemotron_sigma._plain_configuration import NemotronLabsSigmaConfig
from dlmkit.models.nemotron_sigma._plain_modeling import NemotronLabsSigmaModel
from dlmkit.models.nemotron_sigma.published import NEMOTRON_SIGMA_IGNORED_KEYS
from tests.models.ports import sigma_cases as cases
from tests.models.ports import test_nemotron_sigma as port
from tests.models.ports import test_nemotron_sigma_published as published
from tests.models.ports.test_nemotron_sigma_published import write_published
from tests.support.bits import assert_same_bits
from tests.support.ignored_tensors import check_ignored_tensors
from tests.support.plain_sigma import as_composed

Register = Callable[[Callable[[], object]], None]

LOADING_INFO = ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
DTYPES = port.DTYPES
FLOAT32_HELD = {"replaid_embedding_matrix.matrix", "gamma_bounds.endpoint_values"}
"""The tensors that a published bf16 file holds in float32 and the model holds."""

LAYOUTS = pytest.mark.parametrize(
    ("setting", "distilled", "shards"),
    [
        (cases.BASE, False, 1),
        (cases.BASE, True, 2),
        (cases.HEAD_128, False, 4),
        (cases.PAST_CONTEXT, True, 1),
    ],
    ids=lambda value: value.name if isinstance(value, cases.Setting) else str(value),
)
EVERY_DTYPE = pytest.mark.parametrize("dtype", sorted(DTYPES))


@pytest.fixture(autouse=True)
def _one_thread() -> Iterator[None]:
    """One intra-op thread, for the comparisons of predictions."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def _load(
    directory: Path, load: Any = NemotronLabsSigmaModel, **options: Any
) -> tuple[NemotronLabsSigmaModel, dict[str, Any]]:
    # transformers' annotation (the model alone) does not describe the pair.
    return cast(
        tuple[NemotronLabsSigmaModel, dict[str, Any]],
        load.from_pretrained(directory, output_loading_info=True, **options),
    )


def _load_clean(
    directory: Path, load: Any = NemotronLabsSigmaModel, **options: Any
) -> NemotronLabsSigmaModel:
    """The model of ``directory``, loaded with nothing missing, unexpected or
    mismatched."""
    model, info = _load(directory, load, **options)
    assert set(info) == set(LOADING_INFO)
    for kind in LOADING_INFO:
        assert len(info[kind]) == 0, (kind, info[kind])
    assert type(model) is NemotronLabsSigmaModel
    assert type(model.config) is NemotronLabsSigmaConfig
    return model


def _held(state: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """The tensors of a published checkpoint that the model holds."""
    return {k: v for k, v in state.items() if k not in NEMOTRON_SIGMA_IGNORED_KEYS}


def _as_read(state: Mapping[str, Tensor], dtype: str) -> dict[str, Tensor]:
    """The model's tensors after a load without a dtype: every one in the dtype
    that the configuration names."""
    return {name: value.to(DTYPES[dtype]) for name, value in _held(state).items()}


def _files(directory: Path) -> dict[Path, dict[str, Tensor]]:
    """The tensors of each safetensors file of the checkpoint."""
    files: dict[Path, dict[str, Tensor]] = {}
    for file in sorted(directory.glob("*.safetensors")):
        with safe_open(file, framework="pt") as opened:
            files[file] = {name: opened.get_tensor(name) for name in opened.keys()}  # noqa: SIM118 - not a mapping
    return files


def _file_tensors(directory: Path) -> dict[str, Tensor]:
    """Every tensor of the checkpoint, by name."""
    tensors: dict[str, Tensor] = {}
    for part in _files(directory).values():
        assert not set(part) & set(tensors)
        tensors.update(part)
    return tensors


def _assert_same(actual: Mapping[str, Tensor], expected: Mapping[str, Tensor]) -> None:
    assert sorted(actual) == sorted(expected)
    for name, value in expected.items():
        assert_same_bits(actual[name], value, name)


def _routine(
    model: NemotronLabsSigmaModel | DiffusionLanguageModel,
    setting: cases.Setting = cases.BASE,
) -> dict[str, Any]:
    """The values of the publisher's calls (``port._routine``)."""
    if isinstance(model, NemotronLabsSigmaModel):
        model = as_composed(model)
    return port._routine(model, setting)


def _bf16(model: Any) -> Any:
    return model.to(torch.bfloat16)


def _tiny() -> NemotronLabsSigmaModel:
    torch.manual_seed(0)
    return NemotronLabsSigmaModel(
        NemotronLabsSigmaConfig.from_dict(cases.published_config(cases.BASE))
    )


# --- loading ------------------------------------------------------------------


@EVERY_DTYPE
@LAYOUTS
def test_a_published_checkpoint_loads_with_nothing_missing_unexpected_or_mismatched(
    tmp_path: Path,
    plain_auto: Register,
    setting: cases.Setting,
    distilled: bool,
    shards: int,
    dtype: str,
) -> None:
    plain_auto(register_plain_models)
    state = write_published(
        tmp_path, DTYPES[dtype], setting, distilled=distilled, shards=shards
    )
    model = _load_clean(tmp_path, AutoModel)
    _assert_same(model.state_dict(), _as_read(state, dtype))
    assert not model.training
    # Real attributes: every module and parameter has one name.
    modules = [module for _, module in model.named_modules(remove_duplicate=False)]
    assert len({id(module) for module in modules}) == len(modules)
    parameters = dict(model.named_parameters(remove_duplicate=False))
    assert len({id(value) for value in parameters.values()}) == len(parameters)
    assert set(parameters) == set(_held(state))


def test_the_class_loads_the_checkpoint_without_a_registration(tmp_path: Path) -> None:
    state = write_published(tmp_path)
    assert "nemotron_labs_sigma" not in CONFIG_MAPPING
    _assert_same(_load_clean(tmp_path).state_dict(), _held(state))


@pytest.mark.parametrize("distilled", [False, True])
def test_the_tensors_the_model_does_not_hold_are_exactly_the_declared_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, distilled: bool
) -> None:
    write_published(tmp_path, distilled=distilled)
    monkeypatch.setattr(
        NemotronLabsSigmaModel, "_keys_to_ignore_on_load_unexpected", None
    )
    _, info = _load(tmp_path)
    assert not info["missing_keys"] and not info["mismatched_keys"]
    expected = {"noise_schedule.increment_values"}
    if distilled:
        expected.add("ar_head.weight")
    assert set(info["unexpected_keys"]) == expected


@pytest.mark.parametrize(
    "stray",
    [
        "encoder.extra.weight",
        "ar_head.weight.extra",
        "x.ar_head.weight",
        "ar_head.bias",
        # "$" in a regular expression also matches before a final newline.
        "ar_head.weight\n",
        "noise_schedule.increment_values\n",
    ],
)
def test_no_other_tensor_is_ignored(tmp_path: Path, stray: str) -> None:
    state = write_published(tmp_path, distilled=True)
    save_file(
        {**state, stray: torch.zeros(2)},
        tmp_path / "model.safetensors",
        metadata={"format": "pt"},
    )
    _, info = _load(tmp_path)
    assert set(info["unexpected_keys"]) == {stray}
    assert not info["missing_keys"] and not info["mismatched_keys"]


def _check_ignored(
    directory: Path, held: set[str], expected: Mapping[str, Tensor]
) -> None:
    """``check_ignored_tensors`` on each file of the checkpoint: every tensor
    of ``expected`` in one of them, no other that is not held."""
    left = dict(expected)
    for file, tensors in _files(directory).items():
        here = {name: left.pop(name) for name in set(tensors) & set(left)}
        check_ignored_tensors(file, held, here)
    if left:
        raise AssertionError(f"no file holds {sorted(left)}")


@EVERY_DTYPE
@pytest.mark.parametrize("shards", [1, 3])
def test_a_deviating_ignored_tensor_loads_unnoticed_and_fails_the_value_check(
    tmp_path: Path, shards: int, dtype: str
) -> None:
    """The load itself cannot tell: that is why the values are checked."""
    state = write_published(tmp_path, DTYPES[dtype], distilled=True, shards=shards)
    expected = {name: state[name].clone() for name in NEMOTRON_SIGMA_IGNORED_KEYS}
    held = set(_load_clean(tmp_path).state_dict())
    _check_ignored(tmp_path, held, expected)
    for name in NEMOTRON_SIGMA_IGNORED_KEYS:
        ((file, tensors),) = [
            item for item in _files(tmp_path).items() if name in item[1]
        ]
        value = tensors[name]
        changed = value.clone()
        last = changed.view(-1)[-1:]
        last.copy_(torch.nextafter(last, torch.full_like(last, torch.inf)))
        save_file({**tensors, name: changed}, file, metadata={"format": "pt"})
        _assert_same(_load_clean(tmp_path).state_dict(), _as_read(state, dtype))
        with pytest.raises(AssertionError, match=re.escape(name)):
            _check_ignored(tmp_path, held, expected)
        # Another dtype or shape, and a tensor that is not there.
        rest = {key: tensor for key, tensor in tensors.items() if key != name}
        for part in (
            {**rest, name: value.double()},
            {**rest, name: value[:-1].clone()},
            rest,
        ):
            save_file(part, file, metadata={"format": "pt"})
            with pytest.raises(AssertionError, match=re.escape(name)):
                _check_ignored(tmp_path, held, expected)
        save_file(tensors, file, metadata={"format": "pt"})
        _check_ignored(tmp_path, held, expected)


# --- the real checkpoints' names and sizes ---------------------------------------


@pytest.mark.parametrize(
    ("layers", "distilled"), sorted(published._PUBLISHED_NAMES), ids=str
)
def test_the_real_names_are_the_models_and_the_ignored_ones(
    layers: int, distilled: bool
) -> None:
    """Against the recorded SHA-256 of the names in the published indexes."""
    fields = cases.published_config(cases.BASE)
    fields["num_hidden_layers"] = layers
    with torch.device("meta"):
        model = NemotronLabsSigmaModel(NemotronLabsSigmaConfig.from_dict(fields))
    names = [*model.state_dict(), "noise_schedule.increment_values"]
    if distilled:
        names.append("ar_head.weight")
    digest = hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest()
    assert digest == published._PUBLISHED_NAMES[(layers, distilled)]


def test_the_8b_sizes_are_those_of_the_published_files() -> None:
    """315 tensors with 8,492,044,322 values, by the headers of the 8B
    Instruct checkpoint's files; 32 of them are the increments."""
    with torch.device("meta"):
        model = NemotronLabsSigmaModel(
            NemotronLabsSigmaConfig.from_dict(published._published())
        )
    state = model.state_dict()
    assert len(state) + 1 == 315
    assert sum(value.numel() for value in state.values()) + 32 == 8_492_044_322


# --- saving -------------------------------------------------------------------


@EVERY_DTYPE
@LAYOUTS
def test_a_save_keeps_the_published_names_and_the_models_values_and_predictions(
    tmp_path: Path,
    plain_auto: Register,
    setting: cases.Setting,
    distilled: bool,
    shards: int,
    dtype: str,
) -> None:
    """The values are the file's, but for the float32 tensors of a bf16 file,
    which the load has rounded."""
    plain_auto(register_plain_models)
    source, target = tmp_path / "published", tmp_path / "saved"
    state = write_published(
        source, DTYPES[dtype], setting, distilled=distilled, shards=shards
    )
    model = _load_clean(source, AutoModel)
    model.save_pretrained(target)
    _assert_same(_file_tensors(target), _as_read(state, dtype))
    again = _load_clean(target, AutoModel)
    _assert_same(again.state_dict(), model.state_dict())
    assert again.config.to_dict() | {"_name_or_path": None} == (
        model.config.to_dict() | {"_name_or_path": None}
    )
    assert _routine(again, setting) == _routine(model, setting)
    # The configuration keeps the publisher's fields.
    before = json.loads((source / "config.json").read_text())
    after = json.loads((target / "config.json").read_text())
    assert after["dtype"] == before.pop("torch_dtype")
    assert after["rope_parameters"] == before.pop("rope_scaling")
    assert after["rope_parameters"]["rope_theta"] == before.pop("rope_theta")
    assert {key: after[key] for key in before} == before


@pytest.mark.parametrize("original_format", [True, False])
def test_the_save_writes_the_published_names_in_either_format(
    tmp_path: Path, original_format: bool
) -> None:
    state = write_published(tmp_path / "published", torch.bfloat16)
    _load_clean(tmp_path / "published").save_pretrained(
        tmp_path / "saved", save_original_format=original_format
    )
    _assert_same(_file_tensors(tmp_path / "saved"), _as_read(state, "bfloat16"))


def test_the_composed_model_refuses_a_save_that_is_not_distilled(
    tmp_path: Path, plain_auto: Register
) -> None:
    """The save states the distilled checkpoints' two fields as null, which the
    composed reading refuses, while it takes the file that lacks them and the
    save of a distilled checkpoint. Pins today's behaviour, which is a known
    limitation and not intended. The class and ``AutoModel`` read the save."""
    plain_auto(register_plain_models)
    saved = {}
    for name, distilled in (("base", False), ("distilled", True)):
        source, target = tmp_path / name, tmp_path / f"{name}-saved"
        write_published(source, distilled=distilled)
        DiffusionLanguageModel.from_pretrained(source)
        _load_clean(source).save_pretrained(target)
        saved[name] = json.loads((target / "config.json").read_text())
    fields = ("native_family", "native_nfe")
    before = json.loads((tmp_path / "base" / "config.json").read_text())
    assert not set(fields) & set(before)
    assert {key: saved["base"][key] for key in fields} == dict.fromkeys(fields)
    assert saved["distilled"]["native_family"] == "phased_dmd"
    assert saved["distilled"]["native_nfe"] == 4

    with pytest.raises(ValueError, match="native_family = None; the port accepts only"):
        DiffusionLanguageModel.from_pretrained(tmp_path / "base-saved")
    DiffusionLanguageModel.from_pretrained(tmp_path / "distilled-saved")
    _load_clean(tmp_path / "base-saved")
    assert type(AutoModel.from_pretrained(tmp_path / "base-saved")) is (
        NemotronLabsSigmaModel
    )


# --- the two float32 tensors of a bf16 file ----------------------------------------


def test_a_load_without_a_dtype_gives_the_composed_models_values_and_predictions(
    tmp_path: Path,
) -> None:
    """With nothing converted after the load on either side: the two tensors are
    rounded as the composed port's are, and every value of the publisher's calls
    is the same. So it is after ``.to(torch.bfloat16)`` on both, as in the
    publisher's model card."""
    state = _held(write_published(tmp_path, torch.bfloat16))
    assert {k for k, v in state.items() if v.dtype == torch.float32} == FLOAT32_HELD
    model = _load_clean(tmp_path)
    composed = DiffusionLanguageModel.from_pretrained(tmp_path)
    network = composed.network.state_dict()
    _assert_same(
        model.state_dict(),
        {cases.published_name(name): value for name, value in network.items()},
    )
    assert {value.dtype for value in model.state_dict().values()} == {torch.bfloat16}
    assert _routine(model) == _routine(composed)
    assert _routine(_bf16(model)) == _routine(_bf16(composed))


def test_a_load_in_float32_keeps_the_files_values_through_a_save_and_a_reload(
    tmp_path: Path,
) -> None:
    state = _held(write_published(tmp_path / "published", torch.bfloat16))
    model = _load_clean(tmp_path / "published", dtype=torch.float32)
    # Exact for the bf16 tensors, and the file's own bits for the two others.
    wide = {name: value.float() for name, value in state.items()}
    _assert_same(model.state_dict(), wide)
    model.save_pretrained(tmp_path / "saved")
    _assert_same(_file_tensors(tmp_path / "saved"), wide)
    again = _load_clean(tmp_path / "saved")
    _assert_same(again.state_dict(), wide)
    for name in FLOAT32_HELD:
        assert_same_bits(again.state_dict()[name], state[name], name)
    assert _routine(again) == _routine(model)


def test_a_load_without_a_dtype_and_a_save_round_the_two_tensors(
    tmp_path: Path,
) -> None:
    """The cost of reading as the composed port does."""
    state = _held(write_published(tmp_path / "published", torch.bfloat16))
    _load_clean(tmp_path / "published").save_pretrained(tmp_path / "saved")
    saved = _file_tensors(tmp_path / "saved")
    changed = {
        name
        for name in state
        if not torch.equal(saved[name].float(), state[name].float())
    }
    assert changed == FLOAT32_HELD
    for name in FLOAT32_HELD:
        assert_same_bits(saved[name], state[name].to(torch.bfloat16), name)


# --- the class ------------------------------------------------------------------


def test_the_names_are_those_the_published_file_points_to() -> None:
    config = cases.published_config(cases.BASE)
    auto_map = cast(dict[str, str], config["auto_map"])
    assert {key: name.rsplit(".", 1)[1] for key, name in auto_map.items()} == {
        "AutoConfig": NemotronLabsSigmaConfig.__name__,
        "AutoModel": NemotronLabsSigmaModel.__name__,
    }
    assert config["architectures"] == [NemotronLabsSigmaModel.__name__]
    assert config["model_type"] == NemotronLabsSigmaConfig.model_type
    # Private: no public name of the package.
    for name in (NemotronLabsSigmaConfig.__name__, NemotronLabsSigmaModel.__name__):
        assert name not in dlmkit.models.__all__
        assert not hasattr(dlmkit.models, name)


def test_the_declarations_of_the_network() -> None:
    for network in (NemotronLabsSigmaModel, NemotronSigmaModel):
        assert network.__bases__ == (
            NemotronSigmaNetworkCall,
            DiffusionNetwork,
            Ministral3PreTrainedModel,
        )
        for name in ("capabilities", "forward"):
            # One copy, stated on each class for its own forward.
            assert vars(network)[name] is vars(NemotronSigmaNetworkCall)[name]
        # The save of the model's own names.
        assert issubclass(network, OwnNamesOnSave)
    assert not issubclass(NemotronLabsSigmaModel, NemotronSigmaModel)
    for name in (
        "state_type",
        "state_inputs",
        "cache_layer_types",
        "reads_time",
        "supports_gradient_checkpointing",
        "_no_split_modules",
    ):
        assert getattr(NemotronLabsSigmaModel, name) == (
            getattr(NemotronSigmaModel, name)
        )
    model = _tiny()
    assert not model.reads_tokens
    assert (model.vocab_size, model.embedding_dim) == (97, cases.EMBED_DIM)
    assert not model.can_generate() and not hasattr(model, "generate")


def test_the_embeddings_are_given_and_not_resized() -> None:
    model = _tiny()
    assert model.get_input_embeddings() is model.encoder.embed_tokens
    assert model.get_output_embeddings() is model.diffusion_head
    with pytest.raises(NotImplementedError, match="vocabulary"):
        model.resize_token_embeddings(105)
    with pytest.raises(NotImplementedError, match="output layer"):
        model.set_output_embeddings(nn.Linear(64, 97))


def test_a_new_model_starts_as_the_composed_network_does() -> None:
    model = _tiny()
    torch.manual_seed(0)
    composed = NemotronSigmaModel(port.network_config(cases.BASE)).state_dict()
    _assert_same(
        model.state_dict(),
        {cases.published_name(name): value for name, value in composed.items()},
    )


# --- the registration -----------------------------------------------------------


def test_the_registry_holds_the_pair_and_registers_only_when_called(
    plain_auto: Register,
) -> None:
    pair = (NemotronLabsSigmaConfig, NemotronLabsSigmaModel)
    assert PLAIN_MODELS.count(pair) == 1
    assert "nemotron_labs_sigma" not in CONFIG_MAPPING
    plain_auto(register_plain_models)
    # Calling it again changes nothing.
    register_plain_models()
    assert CONFIG_MAPPING["nemotron_labs_sigma"] is NemotronLabsSigmaConfig
    assert AutoModel._model_mapping[NemotronLabsSigmaConfig] is NemotronLabsSigmaModel


def test_the_registration_refuses_another_configuration_and_registers_nothing(
    plain_auto: Register,
) -> None:
    class ThirdPartyConfig(PreTrainedConfig):
        model_type = "nemotron_labs_sigma"

    plain_auto(lambda: AutoConfig.register("nemotron_labs_sigma", ThirdPartyConfig))
    with pytest.raises(ValueError, match="nemotron_labs_sigma"):
        register_plain_models()
    assert CONFIG_MAPPING["nemotron_labs_sigma"] is ThirdPartyConfig
    for config, _ in PLAIN_MODELS:
        assert config not in AutoModel._model_mapping, config
