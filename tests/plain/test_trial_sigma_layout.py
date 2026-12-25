"""TRIAL: can the Nemotron-Labs-Sigma network hold the publisher's tensor names
as its real attribute names?

The classes here are a prototype that answers this question and nothing else.
They are not DLMKit's network under the publisher's names: they borrow the
computation of ``NemotronSigmaModel`` through two read-only properties, their
configuration drops unknown fields and two null ones before the conversion
instead of validating them, and nothing outside this file may use them. Delete
the file once a network under these names has its own tests.

What is established, on small checkpoints with seeded random weights written in
the publisher's layout (``tests/models/ports/sigma_cases.py``: the names,
shapes and dtypes of the published tensors, no published weight), on the CPU:

- ``AutoModel.from_pretrained`` reads them without a renaming, with nothing
  missing, unexpected or mismatched, apart from the two tensors the network
  does not hold (``NEMOTRON_SIGMA_IGNORED_KEYS``), whose values are checked
  against the file itself;
- a save writes the published names and values without those two tensors, and
  reads back the same (a file in bf16 with some tensors in float32, as the
  published ones, needs one more declaration: see its test);
- the predictions are those of the composed model, bit for bit, for the calls
  of the recorded references. The computation is shared, so this shows that
  the names, the loading and the binding agree, not that the algorithm is
  right.

The names of the real checkpoints are compared through their recorded SHA-256,
and the 8B network's sizes with the number of values its files hold.
"""

import hashlib
import json
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from torch import Tensor, nn
from transformers import AutoConfig, AutoModel, DynamicCache
from transformers.models.ministral3.configuration_ministral3 import Ministral3Config
from transformers.models.ministral3.modeling_ministral3 import (
    Ministral3Model,
    Ministral3PreTrainedModel,
)

from dlmkit._methods.method import BoundMethod, DiffusionMethod
from dlmkit.models import DiffusionLanguageModel, NemotronSigmaConfig
from dlmkit.models._network import DiffusionNetwork
from dlmkit.models.nemotron_sigma.modeling_nemotron_sigma import (
    ATTENTION_IMPLEMENTATION,
    GAMMA_FEATURES,
    NemotronSigmaModel,
    _EmbeddingMatrix,
    _GammaBounds,
)
from dlmkit.models.nemotron_sigma.published import (
    _IGNORED,
    _READ,
    _REFUSED,
    NEMOTRON_SIGMA_IGNORED_KEYS,
    nemotron_sigma_config_from_published,
)
from dlmkit.objectives import InferenceOnlyObjective
from dlmkit.parameterizations import SoftmaxParameterization
from dlmkit.processes import GaussianDiffusion
from dlmkit.schedules import CosineGaussianSchedule
from dlmkit.types import DiffusionState
from tests.models.ports import sigma_cases as cases
from tests.models.ports import test_nemotron_sigma as port
from tests.models.ports import test_nemotron_sigma_published as published
from tests.support.bits import assert_same_bits, bit_differences

Register = Callable[[Callable[[], object]], None]

LOADING_INFO = ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")


@pytest.fixture(autouse=True)
def _one_thread() -> Iterator[None]:
    """One intra-op thread, as the references were recorded with."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


# --- the prototype -----------------------------------------------------------


class TrialSigmaConfig(Ministral3Config):
    """The publisher's ``config.json`` with its fields as the file has them.

    The rotary factor in the file is the nominal 16, and the network computes
    with ``max_position_embeddings / 16384`` in its place. So the
    configuration of the computation is derived (:meth:`network_config`), and
    this one keeps, and saves, the file's value."""

    model_type = "nemotron_labs_sigma"

    embed_dim: int = 16
    native_family: str | None = None
    native_nfe: int | None = None
    sampling_gamma_bounds: list[float] | None = None

    def network_config(self) -> NemotronSigmaConfig:
        fields = _READ | set(_REFUSED) | _IGNORED
        held = {key: value for key, value in self.to_dict().items() if key in fields}
        # The conversion refuses these two at null; the files of the checkpoints
        # that are not distilled lack them, and a save of this class writes them.
        for key in ("native_family", "native_nfe"):
            if held[key] is None:
                del held[key]
        config = nemotron_sigma_config_from_published(held)
        config._attn_implementation = ATTENTION_IMPLEMENTATION
        return config


class TrialSigmaModel(DiffusionNetwork, Ministral3PreTrainedModel):
    """The network with the published names as attributes: the backbone
    ``encoder`` and the output layer ``diffusion_head`` (the others have the
    published names in ``NemotronSigmaModel`` already)."""

    config_class = TrialSigmaConfig
    base_model_prefix = "encoder"
    _no_split_modules = ["Ministral3DecoderLayer"]  # noqa: RUF012 - transformers reads and replaces it
    _keys_to_ignore_on_load_unexpected = [  # noqa: RUF012 - transformers reads and replaces it
        r"^noise_schedule\.increment_values\Z",
        r"^ar_head\.weight\Z",
    ]
    capabilities = NemotronSigmaModel.capabilities

    def __init__(self, config: TrialSigmaConfig) -> None:
        super().__init__(config)
        network = config.network_config()
        self.reads_tokens = False
        self.vocab_size = network.vocab_size
        self.embedding_dim = network.embed_dim
        self.encoder = Ministral3Model(network)
        width, state = network.hidden_size, network.embed_dim
        self.diffusion_head = nn.Linear(width, network.vocab_size, bias=False)
        self.replaid_input_linear = nn.Linear(state, width, bias=False)
        self.replaid_selfcond_linear = nn.Linear(state, width, bias=False)
        self.replaid_gamma_linear = nn.Linear(GAMMA_FEATURES, width, bias=False)
        self.replaid_embedding_matrix = _EmbeddingMatrix(network.vocab_size, state)
        self.gamma_bounds = _GammaBounds()
        rope = cast(dict[str, Any], network.rope_parameters)
        self._original_context = rope["original_max_position_embeddings"]
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (_EmbeddingMatrix, _GammaBounds)):
            module.reset_parameters()
            return
        Ministral3PreTrainedModel._init_weights(self, module)

    def _check_and_adjust_attn_implementation(
        self,
        attn_implementation: str | None,
        is_init_check: bool = False,
        allow_all_kernels: bool = False,
    ) -> str:
        return super()._check_and_adjust_attn_implementation(
            ATTENTION_IMPLEMENTATION, is_init_check, allow_all_kernels
        )

    # The two names the borrowed computation reads. They are properties, not
    # modules: no tensor has a second name.
    @property
    def model(self) -> Ministral3Model:
        return self.encoder

    @property
    def lm_head(self) -> nn.Linear:
        return self.diffusion_head

    forward = NemotronSigmaModel.forward
    normalized_embedding_matrix = NemotronSigmaModel.normalized_embedding_matrix
    gamma_endpoints = NemotronSigmaModel.gamma_endpoints
    _in_place = NemotronSigmaModel._in_place
    _clean_ids = NemotronSigmaModel._clean_ids
    _gamma = NemotronSigmaModel._gamma
    _estimate = NemotronSigmaModel._estimate
    _noisy_input = NemotronSigmaModel._noisy_input
    _prior = NemotronSigmaModel._prior
    _mask = NemotronSigmaModel._mask


def _register() -> None:
    AutoConfig.register(TrialSigmaConfig.model_type, TrialSigmaConfig)
    AutoModel.register(TrialSigmaConfig, TrialSigmaModel)


def _load(
    directory: Path, model_class: Any = AutoModel, **options: Any
) -> tuple[TrialSigmaModel, dict[str, Any]]:
    model, info = model_class.from_pretrained(
        directory, output_loading_info=True, **options
    )
    assert isinstance(model, TrialSigmaModel)
    assert set(info) == set(LOADING_INFO)
    return model, info


def _load_exactly(directory: Path, **options: Any) -> TrialSigmaModel:
    model, info = _load(directory, **options)
    for kind in LOADING_INFO:
        assert not info[kind], (kind, info[kind])
    return model


def _bound(model: TrialSigmaModel) -> BoundMethod:
    """The model with the components of ``nemotron_sigma_config``."""
    method = DiffusionMethod(
        GaussianDiffusion(CosineGaussianSchedule()),
        SoftmaxParameterization(),
        InferenceOnlyObjective(),
    )
    return method.bind(model.eval())


def _file_tensors(directory: Path) -> dict[str, Tensor]:
    """Every tensor of the checkpoint's safetensors files, by name."""
    tensors: dict[str, Tensor] = {}
    for file in sorted(directory.glob("*.safetensors")):
        with safe_open(file, framework="pt") as opened:
            for name in opened.keys():  # noqa: SIM118 - not a mapping
                assert name not in tensors, name
                tensors[name] = opened.get_tensor(name)
    return tensors


def _held(tensors: Mapping[str, Tensor]) -> dict[str, Tensor]:
    return {k: v for k, v in tensors.items() if k not in NEMOTRON_SIGMA_IGNORED_KEYS}


def _assert_same_tensors(
    actual: Mapping[str, Tensor], expected: Mapping[str, Tensor]
) -> None:
    assert sorted(actual) == sorted(expected)
    for name, value in expected.items():
        assert_same_bits(actual[name], value, name)


# --- loading and saving ------------------------------------------------------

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


@LAYOUTS
def test_trial_the_layout_loads_under_the_published_names(
    tmp_path: Path,
    plain_auto: Register,
    setting: cases.Setting,
    distilled: bool,
    shards: int,
) -> None:
    plain_auto(_register)
    state = published.write_published(
        tmp_path, setting=setting, distilled=distilled, shards=shards
    )
    model = _load_exactly(tmp_path)
    _assert_same_tensors(model.state_dict(), _held(state))
    # Real attributes: every module and parameter has one name.
    modules = [module for _, module in model.named_modules(remove_duplicate=False)]
    assert len({id(module) for module in modules}) == len(modules)
    parameters = dict(model.named_parameters(remove_duplicate=False))
    assert len({id(value) for value in parameters.values()}) == len(parameters)
    assert set(parameters) == set(_held(state))


@pytest.mark.parametrize("distilled", [False, True])
def test_trial_the_tensors_the_network_does_not_hold_are_exactly_the_declared_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, distilled: bool
) -> None:
    state = published.write_published(tmp_path, distilled=distilled)
    monkeypatch.setattr(TrialSigmaModel, "_keys_to_ignore_on_load_unexpected", None)
    _, info = _load(tmp_path, TrialSigmaModel)
    assert not info["missing_keys"] and not info["mismatched_keys"]
    expected = {"noise_schedule.increment_values"}
    if distilled:
        expected.add("ar_head.weight")
    assert set(info["unexpected_keys"]) == expected == set(state) - set(_held(state))


@pytest.mark.parametrize(
    "name",
    [
        "encoder.extra.weight",
        "ar_head.weight.extra",
        "ar_head.weight\n",
        "noise_schedule.increment_values\n",
    ],
)
def test_trial_the_declaration_hides_no_other_tensor(tmp_path: Path, name: str) -> None:
    state = published.write_published(tmp_path, distilled=True)
    save_file({**state, name: torch.zeros(2)}, tmp_path / "model.safetensors")
    _, info = _load(tmp_path, TrialSigmaModel)
    assert set(info["unexpected_keys"]) == {name}


def _ignored_differences(
    directory: Path, expected: Mapping[str, Tensor]
) -> dict[str, str]:
    """How the tensors of the file that the network does not hold differ from
    ``expected``; empty when names, dtypes, shapes and bits agree."""
    tensors = _file_tensors(directory)
    ignored = {k: v for k, v in tensors.items() if k in NEMOTRON_SIGMA_IGNORED_KEYS}
    found = dict.fromkeys(set(ignored) ^ set(expected), "in one of the two only")
    for name in set(ignored) & set(expected):
        difference = bit_differences(ignored[name], expected[name])
        if difference is not None:
            found[name] = difference
    return found


@pytest.mark.parametrize("shards", [1, 3])
def test_trial_the_values_of_the_ignored_tensors_are_checked_against_the_file(
    tmp_path: Path, shards: int
) -> None:
    """Loading says nothing about them, so the check reads the file; it sees
    one changed value, and a tensor that is not there."""
    state = published.write_published(tmp_path, distilled=True, shards=shards)
    expected = {name: state[name].clone() for name in NEMOTRON_SIGMA_IGNORED_KEYS}
    assert _ignored_differences(tmp_path, expected) == {}
    for name in NEMOTRON_SIGMA_IGNORED_KEYS:
        (file,) = [
            path
            for path in tmp_path.glob("*.safetensors")
            if name in safe_open(path, framework="pt").keys()  # noqa: SIM118
        ]
        with safe_open(file, framework="pt") as opened:
            tensors = {key: opened.get_tensor(key) for key in opened.keys()}  # noqa: SIM118
        changed = tensors[name].clone()
        changed.view(-1)[-1] += 1e-3
        save_file({**tensors, name: changed}, file, metadata={"format": "pt"})
        assert set(_ignored_differences(tmp_path, expected)) == {name}
        # The loading itself does not notice.
        _, info = _load(tmp_path, TrialSigmaModel)
        assert not any(info[kind] for kind in LOADING_INFO)
        rest = {key: value for key, value in tensors.items() if key != name}
        save_file(rest, file, metadata={"format": "pt"})
        assert set(_ignored_differences(tmp_path, expected)) == {name}
        save_file(tensors, file, metadata={"format": "pt"})


@LAYOUTS
def test_trial_a_save_keeps_the_published_names_values_and_predictions(
    tmp_path: Path,
    plain_auto: Register,
    setting: cases.Setting,
    distilled: bool,
    shards: int,
) -> None:
    plain_auto(_register)
    source, target = tmp_path / "published", tmp_path / "saved"
    published.write_published(
        source, setting=setting, distilled=distilled, shards=shards
    )
    model = _load_exactly(source)
    model.save_pretrained(target)
    _assert_same_tensors(_file_tensors(target), _held(_file_tensors(source)))
    again = _load_exactly(target)
    _assert_same_tensors(again.state_dict(), model.state_dict())
    assert port._routine(cast(Any, _bound(again)), setting) == (
        port._routine(cast(Any, _bound(model)), setting)
    )
    # The configuration keeps the publisher's fields. transformers writes the
    # dtype under its own name and the rotary settings once.
    before = json.loads((source / "config.json").read_text())
    after = json.loads((target / "config.json").read_text())
    assert after["dtype"] == before.pop("torch_dtype")
    assert after["rope_parameters"] == before.pop("rope_scaling")
    assert after["rope_parameters"]["rope_theta"] == before.pop("rope_theta")
    del before["architectures"], before["auto_map"]
    assert {key: after[key] for key in before} == before


def test_trial_a_bf16_files_float32_tensors_need_a_declaration_to_stay_exact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The published files hold bf16 tensors but for three in float32, two of
    which the network holds. transformers reads a file in the one dtype it
    names, which rounds these two (as in the composed model); a save then does
    not keep the file's values. ``_keep_in_fp32_modules_strict`` keeps them.
    The predictions then differ from the composed model's, unless the network
    is converted with ``.to(torch.bfloat16)`` as the model card does."""
    source = tmp_path / "published"
    state = _held(published.write_published(source, torch.bfloat16))
    kept = {"gamma_bounds.endpoint_values", "replaid_embedding_matrix.matrix"}
    assert {k for k, v in state.items() if v.dtype == torch.float32} == kept

    rounded, _ = _load(source, TrialSigmaModel)
    changed = rounded.state_dict()
    for name in kept:
        assert not torch.equal(changed[name].float(), state[name]), name
    _assert_same_tensors(
        changed, {name: value.to(torch.bfloat16) for name, value in state.items()}
    )
    # Everything in float32 is exact too, in another dtype than the file's.
    wide, _ = _load(source, TrialSigmaModel, dtype=torch.float32)
    _assert_same_tensors(wide.state_dict(), {k: v.float() for k, v in state.items()})

    monkeypatch.setattr(
        TrialSigmaModel,
        "_keep_in_fp32_modules_strict",
        ["replaid_embedding_matrix", "gamma_bounds"],
    )
    exact, info = _load(source, TrialSigmaModel)
    assert not any(info[kind] for kind in LOADING_INFO)
    _assert_same_tensors(exact.state_dict(), state)
    exact.save_pretrained(tmp_path / "saved")
    _assert_same_tensors(_file_tensors(tmp_path / "saved"), state)
    again, _ = _load(tmp_path / "saved", TrialSigmaModel)
    _assert_same_tensors(again.state_dict(), state)

    def routine(model: Any) -> dict[str, Any]:
        bound = model if isinstance(model, DiffusionLanguageModel) else _bound(model)
        return port._routine(cast(Any, bound), cases.BASE)

    # Without a conversion, the exact table and ends are not the composed
    # model's, nor are the logits of any step, which add the output prior. The
    # writes of clean tokens read neither.
    composed = DiffusionLanguageModel.from_pretrained(source)
    expected = routine(composed)
    assert routine(rounded) == expected
    for model in (exact, again):
        actual = routine(model)
        for name in ("normalized_embedding_matrix", "gamma_endpoints"):
            assert actual[name] != expected[name], name
        for call in cases.calls(cases.BASE):
            got, held = actual["calls"][call.name], expected["calls"][call.name]
            if call.kind == "write":
                assert got == held, call.name
            else:
                assert got["logits"]["sha256"] != held["logits"]["sha256"], call.name
    # With it, all are the same.
    expected = routine(composed.to(torch.bfloat16))
    for model in (rounded, exact, again):
        assert routine(cast(Any, model).to(torch.bfloat16)) == expected


# --- the predictions ---------------------------------------------------------


@pytest.mark.parametrize("dtype", sorted(port.DTYPES))
@pytest.mark.parametrize("setting", cases.SETTINGS, ids=lambda setting: setting.name)
def test_trial_the_recorded_calls_give_the_composed_models_bits(
    tmp_path: Path, plain_auto: Register, setting: cases.Setting, dtype: str
) -> None:
    """The calls of the recorded references: the writes of a prefix, the
    cached steps with and without an estimate, and the calls of a block
    without a cache; the backbone's inputs and outputs, the cache, the
    attention's layouts and the logits. The composed model reads the same
    file; that its bits are the recorded ones is the port's own test, which
    holds at the locked versions (at the lowest declared ones both sides here
    still agree, and differ from the record)."""
    plain_auto(_register)
    published.write_published(tmp_path, port.DTYPES[dtype], setting)
    model = _load_exactly(tmp_path).to(port.DTYPES[dtype])
    composed = DiffusionLanguageModel.from_pretrained(tmp_path).to(port.DTYPES[dtype])
    assert port._routine(cast(Any, _bound(model)), setting) == (
        port._routine(composed, setting)
    )


def _prefix(state: DiffusionState) -> DiffusionState:
    assert state.attention_structure is not None
    assert state.position_ids is not None and state.self_condition is not None
    assert state.clean_tokens is not None and state.log_snr is not None
    end = port.PREFIX
    return DiffusionState(
        x=state.x[:, :end],
        t=state.t[:, :end],
        attention_structure=state.attention_structure[:, :, :end, :end],
        position_ids=state.position_ids[:, :end],
        self_condition=state.self_condition[:, :end],
        clean_tokens=state.clean_tokens[:, :end],
        log_snr=state.log_snr[:, :end],
    )


@pytest.mark.parametrize("dtype", sorted(port.DTYPES))
@pytest.mark.parametrize("noisy_prefix", [False, True])
def test_trial_mixed_states_give_the_composed_models_bits(
    tmp_path: Path, dtype: str, noisy_prefix: bool
) -> None:
    """Two rows of clean and noisy positions in one call: without a cache, the
    write of the prefix and the read of it, compared as tensors."""
    published.write_published(tmp_path, port.DTYPES[dtype])
    model = TrialSigmaModel.from_pretrained(tmp_path).to(port.DTYPES[dtype])
    composed = DiffusionLanguageModel.from_pretrained(tmp_path).to(port.DTYPES[dtype])
    state = port._noisy_prefix_state() if noisy_prefix else port._fields_state()
    runs = []
    for side in (cast(Any, _bound(cast(Any, model))), composed):
        cache = DynamicCache()
        whole = port._logits(side, state)
        written = port._logits(
            side, _prefix(state), cache=cache, commit_until=port.PREFIX
        )
        read = port._logits(side, state, cache=cache)
        assert read.shape[1] == port.BLOCK
        held = [(layer.keys, layer.values) for layer in cast(Any, cache.layers)]
        runs.append([whole, written, read, *(part for pair in held for part in pair)])
    for index, (actual, expected) in enumerate(zip(*runs, strict=True)):
        assert_same_bits(actual, expected, str(index))


# --- the real checkpoints' names and sizes ------------------------------------


@pytest.mark.parametrize(
    ("layers", "distilled"), sorted(published._PUBLISHED_NAMES), ids=str
)
def test_trial_the_real_names_are_the_models_and_the_ignored_ones(
    layers: int, distilled: bool
) -> None:
    fields = cases.published_config(cases.BASE)
    fields["num_hidden_layers"] = layers
    with torch.device("meta"):
        model = TrialSigmaModel(TrialSigmaConfig(**cast(Any, fields)))
    names = [*model.state_dict(), "noise_schedule.increment_values"]
    if distilled:
        names.append("ar_head.weight")
    digest = hashlib.sha256("\n".join(sorted(names)).encode()).hexdigest()
    assert digest == published._PUBLISHED_NAMES[(layers, distilled)]


def test_trial_the_8b_sizes_are_those_of_the_published_files() -> None:
    """315 tensors with 8,492,044,322 values, by the headers of the 8B
    Instruct checkpoint's files; 32 of them are the increments."""
    with torch.device("meta"):
        model = TrialSigmaModel(TrialSigmaConfig(**cast(Any, published._published())))
    state = model.state_dict()
    assert len(state) + 1 == 315
    assert sum(value.numel() for value in state.values()) + 32 == 8_492_044_322
