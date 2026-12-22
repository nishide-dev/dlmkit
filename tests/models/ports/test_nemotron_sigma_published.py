"""The published Nemotron-Labs-Sigma format and the inference-only preset
``nemotron_sigma_config``, at small sizes with DLMKit's seeded weights, on the
CPU, offline.

The checkpoints in the publisher's layout are written here: the weights of
``sigma_cases.py`` under the published names (``sigma_cases.published_name``),
with the published tensors the network does not hold (the increments of the
noise schedule, and the autoregressive head of the distilled checkpoints),
saved as safetensors (one file, or shards behind an index as published) with
a ``config.json`` in the publisher's form (``sigma_cases.published_config``,
the published file with the setting's sizes). They are read through
``DiffusionLanguageModel.from_pretrained`` (the published-format path), and
the publisher's calls of ``test_nemotron_sigma.py`` through the loaded model
give the recorded references of the publisher's network bit for bit.

The tensor names of the real checkpoints are checked against the SHA-256 of
the sorted names in the published ``model.safetensors.index.json`` at the
pinned revisions; no tensor of them is read.
"""

import copy
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from safetensors.torch import save_file
from torch import Tensor

from dlmkit.models import (
    DiffusionLanguageModel,
    NemotronSigmaConfig,
    NemotronSigmaModel,
    nemotron_sigma_config,
)
from dlmkit.models._published import NETWORK_PREFIX, known_checkpoint
from dlmkit.models.nemotron_sigma.published import (
    FORMAT,
    NEMOTRON_SIGMA_IGNORED_KEYS,
    NEMOTRON_SIGMA_KEY_MAPPING,
    nemotron_sigma_config_from_published,
    nemotron_sigma_method_options,
)
from dlmkit.objectives import InferenceOnlyObjective
from dlmkit.parameterizations import SoftmaxParameterization
from dlmkit.processes import GaussianDiffusion
from dlmkit.registry import to_config
from dlmkit.samplers import NemotronSigmaSampler
from dlmkit.schedules import CosineGaussianSchedule
from tests.models.ports import sigma_cases as cases
from tests.models.ports import test_nemotron_sigma as port

AR_HEAD = "ar_head.weight"
DISTILLED: dict[str, Any] = {
    "native_family": "phased_dmd",
    "native_nfe": 4,
    "include_ar_head": True,
    "phased_dmd_training_config": None,
    "sampling_gamma_bounds": [-3.0, 6.0],
}


@pytest.fixture(autouse=True)
def _one_thread() -> Iterator[None]:
    """One intra-op thread, as the references were recorded with."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


# -- a checkpoint in the publisher's layout --------------------------------


def published_state(
    dtype: torch.dtype = torch.float32,
    setting: cases.Setting = cases.BASE,
    *,
    distilled: bool = False,
) -> dict[str, Tensor]:
    """The tensors of a checkpoint in the publisher's layout
    (``sigma_cases.published_checkpoint``: the network's weights of
    ``sigma_cases.py`` under the published names and the noise schedule's
    increments, three of them float32 as published) and, for a distilled
    checkpoint, an autoregressive head."""
    state = cases.published_checkpoint(dtype, setting)
    if distilled:
        generator = torch.Generator().manual_seed(7)
        head = torch.randn(setting.vocab, setting.hidden, generator=generator)
        state[AR_HEAD] = head.to(dtype)
    return state


def write_published(
    directory: Path,
    dtype: torch.dtype = torch.float32,
    setting: cases.Setting = cases.BASE,
    *,
    distilled: bool = False,
    shards: int = 1,
) -> dict[str, Tensor]:
    """A checkpoint in the publisher's layout in ``directory``: its tensors
    (returned) and ``config.json``; in ``shards`` files behind an index when
    ``shards`` is above 1, as published."""
    directory.mkdir(parents=True, exist_ok=True)
    state = published_state(dtype, setting, distilled=distilled)
    if shards == 1:
        save_file(state, directory / "model.safetensors", metadata={"format": "pt"})
    else:
        names = sorted(state)
        weight_map = {}
        for index in range(shards):
            file = f"model-{index + 1:05d}-of-{shards:05d}.safetensors"
            part = {name: state[name] for name in names[index::shards]}
            save_file(part, directory / file, metadata={"format": "pt"})
            weight_map.update(dict.fromkeys(part, file))
        index_file = {"metadata": {}, "weight_map": weight_map}
        (directory / "model.safetensors.index.json").write_text(json.dumps(index_file))
    config = cases.published_config(setting)
    if distilled:
        config.update(DISTILLED)
    config["torch_dtype"] = str(dtype).removeprefix("torch.")
    (directory / "config.json").write_text(json.dumps(config, indent=2))
    return state


def reference_network(
    dtype: torch.dtype = torch.float32, setting: cases.Setting = cases.BASE
) -> NemotronSigmaModel:
    """The network built directly with the weights of ``sigma_cases.py``."""
    network = NemotronSigmaModel(port.network_config(setting))
    network.load_state_dict(cases.weights(dtype, setting), strict=True)
    return network.to(dtype).eval()


def _load(directory: Path, **options: Any) -> tuple[DiffusionLanguageModel, Any]:
    return DiffusionLanguageModel.from_pretrained(
        directory, output_loading_info=True, **options
    )


def _renamed(name: str) -> str:
    """A checkpoint name after the format's renaming, in turn, as
    transformers applies it."""
    for pattern, target in {**NEMOTRON_SIGMA_KEY_MAPPING, **NETWORK_PREFIX}.items():
        name = re.sub(pattern, target, name)
    return name


# -- loading ------------------------------------------------------------------


@pytest.mark.parametrize(("distilled", "shards"), [(False, 1), (False, 4), (True, 2)])
def test_a_publishers_checkpoint_loads_with_every_tensor_accounted_for(
    tmp_path: Path, distilled: bool, shards: int
) -> None:
    state = write_published(tmp_path, distilled=distilled, shards=shards)
    model, info = _load(tmp_path)
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    assert not info["mismatched_keys"]
    origin = model.checkpoint_origin
    assert origin is not None
    assert (origin.format, origin.method, origin.preset) == (
        "nemotron_sigma",
        "format_default",
        "nemotron_sigma",
    )
    assert type(model.network) is NemotronSigmaModel
    assert model.representation is None
    assert isinstance(model.objective, InferenceOnlyObjective)
    assert not model.training
    loaded = model.state_dict()
    for name, value in state.items():
        if name in NEMOTRON_SIGMA_IGNORED_KEYS:
            assert _renamed(name) not in loaded
            continue
        assert torch.equal(loaded[_renamed(name)], value), name
    expected = cases.weights(torch.float32, cases.BASE)
    assert sorted(loaded) == sorted(f"network.{name}" for name in expected)


@pytest.mark.parametrize("name", sorted(port.DTYPES))
def test_the_loaded_model_gives_the_publishers_bits(tmp_path: Path, name: str) -> None:
    """Read as the publisher's model card reads the checkpoints:
    ``from_pretrained``, then ``.to(dtype)``."""
    dtype = port.DTYPES[name]
    write_published(tmp_path, dtype, cases.BASE, shards=2)
    model = DiffusionLanguageModel.from_pretrained(tmp_path).to(dtype)
    for buffer in model.buffers():
        assert buffer.dtype == dtype
    recorded = port._reference(cases.BASE)["runs"][name]
    actual = port._routine(model, cases.BASE)
    assert actual["calls"] == recorded["calls"]
    assert (
        actual["normalized_embedding_matrix"]
        == (recorded["normalized_embedding_matrix"])
    )
    assert actual["gamma_endpoints"] == recorded["gamma_endpoints"]


def test_reading_in_bf16_keeps_the_rotary_frequencies_float32(tmp_path: Path) -> None:
    """``from_pretrained(dtype=torch.bfloat16)`` reads every weight in bf16
    but keeps transformers' rotary frequencies float32, unlike the model
    card's ``.to(torch.bfloat16)``; its outputs are not those of the
    references."""
    write_published(tmp_path, torch.bfloat16, cases.BASE)
    model = DiffusionLanguageModel.from_pretrained(tmp_path, dtype=torch.bfloat16)
    assert {p.dtype for p in model.parameters()} == {torch.bfloat16}
    assert {b.dtype for b in model.buffers()} == {torch.float32}
    converted = model.to(torch.bfloat16)
    assert {b.dtype for b in converted.buffers()} == {torch.bfloat16}


@pytest.mark.parametrize(
    "name", ["replaid_input_linear.weight", "gamma_bounds.endpoint_values"]
)
def test_a_missing_tensor_is_refused_and_named(tmp_path: Path, name: str) -> None:
    state = write_published(tmp_path)
    del state[name]
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="missing_keys"):
        DiffusionLanguageModel.from_pretrained(tmp_path)


def test_an_unexpected_tensor_is_refused(tmp_path: Path) -> None:
    state = write_published(tmp_path)
    state["encoder.extra.weight"] = torch.zeros(2)
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="unexpected_keys"):
        DiffusionLanguageModel.from_pretrained(tmp_path)


def test_a_saved_model_reads_back_bitwise_in_dlmkits_format(tmp_path: Path) -> None:
    write_published(tmp_path / "published", distilled=True)
    model = DiffusionLanguageModel.from_pretrained(tmp_path / "published")
    model.save_pretrained(tmp_path / "saved")
    saved = json.loads((tmp_path / "saved" / "config.json").read_text())
    assert saved["objective"] == {"type": "inference_only"}
    assert saved["model_type"] == "dlmkit_diffusion_language_model"
    reloaded = DiffusionLanguageModel.from_pretrained(tmp_path / "saved")
    for key, value in model.state_dict().items():
        assert torch.equal(reloaded.state_dict()[key], value), key
    assert not [name for name in reloaded.state_dict() if "ar_head" in name]


def test_the_test_side_names_are_the_formats_mapping() -> None:
    """``sigma_cases.published_name`` (which the recording script reads, with
    no import of DLMKit) and the format's ``key_mapping`` give the same
    correspondence."""
    with torch.device("meta"):
        network = NemotronSigmaModel(port.network_config(cases.HEAD_128))
    for name in network.state_dict():
        assert _renamed(cases.published_name(name)) == f"network.{name}", name
    # The ignored names are untouched by the renaming, as the unexpected
    # keys transformers reports them under.
    assert all(_renamed(name) == name for name in NEMOTRON_SIGMA_IGNORED_KEYS)


# The tensor names of the published checkpoints, as in their
# model.safetensors.index.json: per layer, and outside the layers.
_LAYER_NAMES = (
    "input_layernorm.weight",
    "mlp.down_proj.weight",
    "mlp.gate_proj.weight",
    "mlp.up_proj.weight",
    "post_attention_layernorm.weight",
    "self_attn.k_proj.weight",
    "self_attn.o_proj.weight",
    "self_attn.q_proj.weight",
    "self_attn.v_proj.weight",
)
_OTHER_NAMES = (
    "diffusion_head.weight",
    "encoder.embed_tokens.weight",
    "encoder.norm.weight",
    "gamma_bounds.endpoint_values",
    "noise_schedule.increment_values",
    "replaid_embedding_matrix.matrix",
    "replaid_gamma_linear.weight",
    "replaid_input_linear.weight",
    "replaid_selfcond_linear.weight",
)
# The SHA-256 of the sorted names, joined by newlines, in the index of each
# kind of checkpoint at the pinned revisions (the 8B and 8B-instruct
# indexes hold the same names, as do the 3B ones; the distilled ones add the
# autoregressive head).
_PUBLISHED_NAMES = {
    (34, False): "62590ee8a54dc0fdd0f64d4e11ebad775801aa3879d4411aa66e4705f56c57f4",
    (26, False): "ce6831ff1354f0f3e7212a9362316bd30b91c90348ccbb927d4900c28b1bc0ab",
    (34, True): "1d64a8aa30ec0d973f441582be95c6627f6150e532d032ac9f794f1348a7988d",
    (26, True): "7dc586cbc93d33577035405667e31eb12cc99d8d617090b8d340e29ad4ca8be2",
}


@pytest.mark.parametrize(("layers", "distilled"), sorted(_PUBLISHED_NAMES))
def test_the_real_checkpoints_names_fit_the_model(layers: int, distilled: bool) -> None:
    import hashlib

    names = [
        f"encoder.layers.{layer}.{name}"
        for layer in range(layers)
        for name in _LAYER_NAMES
    ]
    names += list(_OTHER_NAMES)
    if distilled:
        names.append(AR_HEAD)
    joined = "\n".join(sorted(names)).encode()
    assert hashlib.sha256(joined).hexdigest() == _PUBLISHED_NAMES[(layers, distilled)]
    with torch.device("meta"):
        model = DiffusionLanguageModel(
            nemotron_sigma_config(network=port.network_config(layers=layers))
        )
    read = {_renamed(name) for name in names if name not in NEMOTRON_SIGMA_IGNORED_KEYS}
    assert read == set(model.state_dict())


# -- the configuration, the format and the known checkpoints ------------------


def _published(**changes: Any) -> dict[str, Any]:
    config = cases.published_config(cases.BASE)
    config.update(
        {
            "vocab_size": 131072,
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_hidden_layers": 34,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
        }
    )
    config.update(changes)
    return config


def test_the_published_configuration_is_the_default_network() -> None:
    config = nemotron_sigma_config_from_published(_published())
    assert config.to_dict() == NemotronSigmaConfig().to_dict()
    assert port.rope_factor(config) == 0.25
    # Fields that do not concern the network are accepted with any value.
    for key, value in (
        ("torch_dtype", "float32"),
        ("transformers_version", "4.57.6"),
        ("replaid_clean_ar_embedding", False),
        ("initializer_range", 0.5),
    ):
        changed = nemotron_sigma_config_from_published(_published(**{key: value}))
        assert changed.to_dict() == config.to_dict(), key


def test_the_instruct_context_gives_the_ratio_factor() -> None:
    config = nemotron_sigma_config_from_published(
        _published(max_position_embeddings=8192)
    )
    assert config.max_position_embeddings == 8192
    assert port.rope_factor(config) == 0.5


def test_the_distilled_fields_are_kept_and_change_nothing_else() -> None:
    """The generation settings are kept in the configuration; the rest of
    it, and so the network, is that of the plain configuration."""
    plain = nemotron_sigma_config_from_published(_published()).to_dict()
    assert (plain["native_family"], plain["native_nfe"]) == (None, None)
    assert plain["sampling_gamma_bounds"] is None
    for nfe in (2, 4, 8, 16):
        config = nemotron_sigma_config_from_published(
            _published(**{**DISTILLED, "native_nfe": nfe})
        ).to_dict()
        kept = {
            "native_family": "phased_dmd",
            "native_nfe": nfe,
            "sampling_gamma_bounds": [-3.0, 6.0],
        }
        assert config == {**plain, **kept}


def test_the_sizes_are_read() -> None:
    config = nemotron_sigma_config_from_published(
        cases.published_config(cases.HEAD_128)
    )
    expected = port.network_config(cases.HEAD_128)
    assert config.to_dict() == expected.to_dict()


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("hidden_act", "gelu"),
        ("replaid_selfcond", False),
        ("replaid_disable_output_prior", True),
        ("replaid_disable_time_conditioning", True),
        ("tie_word_embeddings", True),
        ("rope_theta", 10000.0),
        ("schedule_parameterization", "legacy"),
        ("schedule_degree", 16),
        ("block_size", 64),
        ("native_family", "other"),
        ("native_nfe", 3),
        ("sampling_gamma_bounds", [-2.0, 5.0]),
        ("phased_dmd_training_config", {"steps": 1}),
        ("max_position_embeddings", 32768),
        ("unknown_field", 1),
    ],
)
def test_unsupported_published_options_are_refused(key: str, value: object) -> None:
    with pytest.raises(ValueError, match=key):
        nemotron_sigma_config_from_published(_published(**{key: value}))


def test_another_rope_and_an_absent_parameterization_are_refused() -> None:
    rope = {**_published()["rope_parameters"], "beta_fast": 16.0}
    with pytest.raises(ValueError, match="rope_parameters"):
        nemotron_sigma_config_from_published(_published(rope_parameters=rope))
    config = _published()
    del config["schedule_parameterization"]
    with pytest.raises(ValueError, match="schedule_parameterization = None"):
        nemotron_sigma_config_from_published(config)


def test_a_refused_option_is_refused_when_loading(tmp_path: Path) -> None:
    write_published(tmp_path)
    config = json.loads((tmp_path / "config.json").read_text())
    config["replaid_disable_output_prior"] = True
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="replaid_disable_output_prior = True"):
        DiffusionLanguageModel.from_pretrained(tmp_path)


_CHECKPOINTS = {
    "nemotron-labs-sigma-8b": (
        "nvidia/Nemotron-Labs-Sigma-8B",
        "1ce07d33fb6af06b6d2bf8a60decd360f114caa8",
    ),
    "nemotron-labs-sigma-8b-instruct": (
        "nvidia/Nemotron-Labs-Sigma-8B-instruct",
        "cd032e1bb5e3890d285b0e30ea189ebd1f889f12",
    ),
    "nemotron-labs-sigma-3b": (
        "nvidia/Nemotron-Labs-Sigma-3B",
        "a1ce62ecb9fcc25e5cfba7eff81e3e6ee5173ebd",
    ),
    "nemotron-labs-sigma-3b-instruct": (
        "nvidia/Nemotron-Labs-Sigma-3B-instruct",
        "82ec3a7ae90ae4b9d50311ae9cc055202b7d0f30",
    ),
    "nemotron-labs-sigma-distill-8b-nfe2": (
        "nvidia/Nemotron-Labs-Sigma-distill-8B-nfe2",
        "22b79cc558b90af79c259b811a56f28ee52addb3",
    ),
    "nemotron-labs-sigma-distill-8b-nfe4": (
        "nvidia/Nemotron-Labs-Sigma-distill-8B-nfe4",
        "a0d7c889d6087e293857748b5a18c7ce37ed2f10",
    ),
    "nemotron-labs-sigma-distill-8b-nfe8": (
        "nvidia/Nemotron-Labs-Sigma-distill-8B-nfe8",
        "f97bbf6d2d333296241a5587cb03568f6a0e944a",
    ),
    "nemotron-labs-sigma-distill-8b-nfe16": (
        "nvidia/Nemotron-Labs-Sigma-distill-8B-nfe16",
        "46fc66b26da987151c54697630c33d3ff4b8b4f9",
    ),
    "nemotron-labs-sigma-distill-3b-nfe2": (
        "nvidia/Nemotron-Labs-Sigma-distill-3B-nfe2",
        "851fe8c57132f57efd2c90e9f0c787558cb47eeb",
    ),
    "nemotron-labs-sigma-distill-3b-nfe4": (
        "nvidia/Nemotron-Labs-Sigma-distill-3B-nfe4",
        "c57bed9b80e3630c8f11f7c6e0df80884e9279b3",
    ),
    "nemotron-labs-sigma-distill-3b-nfe8": (
        "nvidia/Nemotron-Labs-Sigma-distill-3B-nfe8",
        "7aba5fd3190b026e21ac7864d27010ac2b4590cd",
    ),
    "nemotron-labs-sigma-distill-3b-nfe16": (
        "nvidia/Nemotron-Labs-Sigma-distill-3B-nfe16",
        "82add3b03306c79a5c339a51a8534abd3c96ab37",
    ),
}


def test_the_format_and_its_known_checkpoints() -> None:
    assert FORMAT.name == "nemotron_sigma"
    assert FORMAT.model_types == ("nemotron_labs_sigma",)
    assert FORMAT.architectures == ("NemotronLabsSigmaModel",)
    assert FORMAT.matches(_published())
    assert FORMAT.ignored_keys == NEMOTRON_SIGMA_IGNORED_KEYS
    assert FORMAT.checkpoint_tensors == () and FORMAT.check_checkpoint is None
    assert FORMAT.method_options is nemotron_sigma_method_options
    assert FORMAT.tokenizer_class == "PreTrainedTokenizerFast"
    assert list(FORMAT.presets) == ["nemotron_sigma"]
    assert FORMAT.presets["nemotron_sigma"] is nemotron_sigma_config
    assert {
        checkpoint.name: (checkpoint.repository, checkpoint.revision)
        for checkpoint in FORMAT.checkpoints
    } == _CHECKPOINTS
    for name in _CHECKPOINTS:
        fmt, checkpoint = known_checkpoint(name)
        assert fmt is FORMAT
        assert checkpoint.preset == "nemotron_sigma"
        # Exactly the two checkpoints compared with the publisher's code on
        # the published weights are output-validated.
        assert checkpoint.validated is (name in _OUTPUT_VALIDATED)


_OUTPUT_VALIDATED = {
    "nemotron-labs-sigma-8b-instruct",
    "nemotron-labs-sigma-distill-8b-nfe4",
}


@pytest.mark.parametrize(
    ("name", "verified"),
    [
        # Read by the same code, its outputs not compared.
        ("nemotron-labs-sigma-8b", False),
        # Compared with the publisher's code on the published weights.
        ("nemotron-labs-sigma-8b-instruct", True),
    ],
)
def test_a_known_checkpoint_at_its_revision_is_verified_only_if_compared(
    tmp_path: Path, name: str, verified: bool
) -> None:
    repository, revision = _CHECKPOINTS[name]
    folder = tmp_path / f"models--{repository.replace('/', '--')}"
    write_published(folder / "snapshots" / revision, shards=2)
    (folder / "refs").mkdir(parents=True)
    (folder / "refs" / "main").write_text(revision)
    model = DiffusionLanguageModel.from_pretrained(
        repository, revision=revision, cache_dir=tmp_path, local_files_only=True
    )
    origin = model.checkpoint_origin
    assert origin is not None
    assert origin.checkpoint == name
    assert origin.commit == revision
    assert (origin.method, origin.preset) == ("repository", "nemotron_sigma")
    assert origin.verified is verified


# -- the preset ---------------------------------------------------------------


def test_the_preset_has_the_published_structure() -> None:
    config = nemotron_sigma_config()
    network = cast(NemotronSigmaConfig, config.network)
    assert network.to_dict() == NemotronSigmaConfig().to_dict()
    assert config.process == {
        "type": "gaussian",
        "schedule": {"type": "cosine_gaussian"},
    }
    assert config.parameterization == {"type": "softmax"}
    assert config.objective == {"type": "inference_only"}
    assert config.representation is None
    assert config.sampler == to_config(NemotronSigmaSampler())
    with torch.device("meta"):
        model = DiffusionLanguageModel(
            nemotron_sigma_config(network=port.network_config())
        )
    assert isinstance(model.process, GaussianDiffusion)
    assert isinstance(model.process.schedule, CosineGaussianSchedule)
    assert isinstance(model.parameterization, SoftmaxParameterization)
    assert isinstance(model.objective, InferenceOnlyObjective)
    assert model.representation is None


def test_the_preset_takes_network_options_or_a_network() -> None:
    small = nemotron_sigma_config(hidden_size=64, num_hidden_layers=2)
    assert cast(NemotronSigmaConfig, small.network).to_dict() == (
        NemotronSigmaConfig(hidden_size=64, num_hidden_layers=2).to_dict()
    )
    network = port.network_config()
    given = nemotron_sigma_config(network=copy.deepcopy(network)).network
    assert given is not None
    assert given.to_dict() == network.to_dict()
    with pytest.raises(ValueError, match="either network or its options"):
        nemotron_sigma_config(network=network, hidden_size=32)


# The fields of the twelve pinned checkpoints' config.json, as the files
# hold them at the pinned revisions (each file's git blob id was checked
# against the Hub's record of that revision): the fields the twelve share,
# then each checkpoint's others.
_YARN = {
    "beta_fast": 32.0,
    "beta_slow": 1.0,
    "factor": 16.0,
    "llama_4_scaling_beta": 0.1,
    "mscale": 1.0,
    "mscale_all_dim": 1.0,
    "original_max_position_embeddings": 16384,
    "rope_theta": 1000000.0,
    "rope_type": "yarn",
    "type": "yarn",
}
_PINNED_SHARED: dict[str, Any] = {
    "architectures": ["NemotronLabsSigmaModel"],
    "auto_map": {
        "AutoConfig": "configuration_nemotron_labs_sigma.NemotronLabsSigmaConfig",
        "AutoModel": "modeling_nemotron_labs_sigma.NemotronLabsSigmaModel",
    },
    "block_size": 32,
    "bos_token_id": 1,
    "embed_dim": 16,
    "eos_token_id": 2,
    "head_dim": 128,
    "hidden_act": "silu",
    "model_type": "nemotron_labs_sigma",
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "pad_token_id": None,
    "replaid_clean_ar_embedding": True,
    "replaid_disable_output_prior": False,
    "replaid_disable_time_conditioning": False,
    "replaid_selfcond": True,
    "rms_norm_eps": 1e-05,
    "rope_parameters": _YARN,
    "rope_scaling": _YARN,
    "rope_theta": 1000000.0,
    "schedule_degree": 32,
    "schedule_parameterization": "projected_bernstein",
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "vocab_size": 131072,
}
_SIZES_8B = {"hidden_size": 4096, "intermediate_size": 14336, "num_hidden_layers": 34}
_SIZES_3B = {"hidden_size": 3072, "intermediate_size": 9216, "num_hidden_layers": 26}


def _distilled(nfe: int) -> dict[str, Any]:
    return {
        "include_ar_head": True,
        "native_family": "phased_dmd",
        "native_nfe": nfe,
        "phased_dmd_training_config": None,
        "sampling_gamma_bounds": [-3.0, 6.0],
    }


_PINNED_OWN: dict[str, dict[str, Any]] = {
    "nemotron-labs-sigma-8b": {**_SIZES_8B, "max_position_embeddings": 4096},
    "nemotron-labs-sigma-8b-instruct": {**_SIZES_8B, "max_position_embeddings": 8192},
    "nemotron-labs-sigma-3b": {**_SIZES_3B, "max_position_embeddings": 4096},
    "nemotron-labs-sigma-3b-instruct": {**_SIZES_3B, "max_position_embeddings": 8192},
    **{
        f"nemotron-labs-sigma-distill-{size.lower()}-nfe{nfe}": {
            **sizes,
            "max_position_embeddings": 4096,
            **_distilled(nfe),
        }
        for size, sizes in (("8B", _SIZES_8B), ("3B", _SIZES_3B))
        for nfe in (2, 4, 8, 16)
    },
}


def test_the_data_covers_every_pinned_checkpoint() -> None:
    assert sorted(_PINNED_OWN) == sorted(c.name for c in FORMAT.checkpoints)


@pytest.mark.parametrize("name", sorted(_PINNED_OWN))
def test_every_pinned_checkpoints_configuration_converts(name: str) -> None:
    own = _PINNED_OWN[name]
    config = nemotron_sigma_config_from_published(
        copy.deepcopy({**_PINNED_SHARED, **own})
    )
    assert config.vocab_size == 131072
    assert config.hidden_size == own["hidden_size"]
    assert config.intermediate_size == own["intermediate_size"]
    assert config.num_hidden_layers == own["num_hidden_layers"]
    assert (config.num_attention_heads, config.num_key_value_heads) == (32, 8)
    assert config.head_dim == 128
    assert config.embed_dim == 16
    assert config.max_position_embeddings == own["max_position_embeddings"]
    assert port.rope_factor(config) == own["max_position_embeddings"] / 16384
    # The generation settings the network keeps, and the default sampler the
    # format makes from them.
    options = nemotron_sigma_method_options(
        copy.deepcopy({**_PINNED_SHARED, **own}), {}
    )
    if "native_family" in own:
        assert config.native_family == "phased_dmd"
        assert config.native_nfe == own["native_nfe"]
        assert config.sampling_gamma_bounds == [-3.0, 6.0]
        assert to_config(options["sampler"]) == to_config(
            NemotronSigmaSampler(
                own["native_nfe"], method="fresh_x0", block_length=32, score_temp=1.0
            )
        )
    else:
        assert config.native_family is None and config.native_nfe is None
        assert config.sampling_gamma_bounds is None
        assert options == {}
