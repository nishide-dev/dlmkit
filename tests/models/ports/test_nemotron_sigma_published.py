"""The published Nemotron-Labs-Sigma format, read by ``NemotronLabsSigmaModel``,
and the inference-only method ``nemotron_sigma_method``, at small sizes with
DLMKit's seeded weights, on the CPU, offline.

The checkpoints in the publisher's layout are written here: the weights of
``sigma_cases.py`` under the published names (``sigma_cases.published_name``),
with the published tensors the network does not hold (the increments of the
noise schedule, and the autoregressive head of the distilled checkpoints),
saved as safetensors (one file, or shards behind an index as published) with
a ``config.json`` in the publisher's form (``sigma_cases.published_config``,
the published file with the setting's sizes). The publisher's calls of
``test_nemotron_sigma.py`` through the model read from them give the recorded
references of the publisher's network bit for bit.

The tensor names of the real checkpoints are checked against the SHA-256 of
the sorted names in the published ``model.safetensors.index.json`` at the
pinned revisions; no tensor of them is read.
"""

import copy
import hashlib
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
    nemotron_sigma_distilled_sampler,
    nemotron_sigma_method,
    nemotron_sigma_sampler,
)
from dlmkit.models.nemotron_sigma._plain_configuration import NemotronLabsSigmaConfig
from dlmkit.models.nemotron_sigma._plain_modeling import (
    NEMOTRON_SIGMA_IGNORED_KEYS,
    NemotronLabsSigmaModel,
)
from dlmkit.registry import to_config
from dlmkit.samplers import NemotronSigmaSampler
from tests.models.ports import sigma_cases as cases
from tests.models.ports import test_nemotron_sigma as port

# Not used here: tests of another directory import this name from this module.
from tests.models.ports.composed_ports import (
    sigma_reference_network as reference_network,  # noqa: F401
)
from tests.support.published_checkpoints import CHECKPOINTS, made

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


def _load(directory: Path, **options: Any) -> tuple[NemotronLabsSigmaModel, Any]:
    model, info = AutoModel.from_pretrained(
        directory, output_loading_info=True, **options
    )
    assert type(model) is NemotronLabsSigmaModel
    return model, info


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
    assert not model.training
    loaded = model.state_dict()
    assert sorted(loaded) == sorted(set(state) - set(NEMOTRON_SIGMA_IGNORED_KEYS))
    for name, value in loaded.items():
        assert torch.equal(value, state[name]), name


@pytest.mark.parametrize("name", sorted(port.DTYPES))
def test_the_loaded_model_gives_the_publishers_bits(tmp_path: Path, name: str) -> None:
    """Read as the publisher's model card reads the checkpoints:
    ``from_pretrained``, then ``.to(dtype)``."""
    dtype = port.DTYPES[name]
    write_published(tmp_path, dtype, cases.BASE, shards=2)
    model = nemotron_sigma_method().bind(_load(tmp_path)[0]).to(dtype)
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
    model, _ = _load(tmp_path, dtype=torch.bfloat16)
    assert {p.dtype for p in model.parameters()} == {torch.bfloat16}
    assert {b.dtype for b in model.buffers()} == {torch.float32}
    converted = model.to(torch.bfloat16)
    assert {b.dtype for b in converted.buffers()} == {torch.bfloat16}


@pytest.mark.parametrize(
    "name", ["replaid_input_linear.weight", "gamma_bounds.endpoint_values"]
)
def test_a_missing_tensor_is_reported_and_named(tmp_path: Path, name: str) -> None:
    state = write_published(tmp_path)
    del state[name]
    save_file(state, tmp_path / "model.safetensors")
    _, info = _load(tmp_path)
    assert set(info["missing_keys"]) == {name}
    assert not info["unexpected_keys"]


def test_an_unexpected_tensor_is_reported(tmp_path: Path) -> None:
    state = write_published(tmp_path)
    state["encoder.extra.weight"] = torch.zeros(2)
    save_file(state, tmp_path / "model.safetensors")
    _, info = _load(tmp_path)
    assert set(info["unexpected_keys"]) == {"encoder.extra.weight"}
    assert not info["missing_keys"]


def test_a_saved_model_reads_back_bitwise(tmp_path: Path) -> None:
    write_published(tmp_path / "published", distilled=True)
    model, _ = _load(tmp_path / "published")
    model.save_pretrained(tmp_path / "saved")
    reloaded, info = _load(tmp_path / "saved")
    assert not info["missing_keys"] and not info["unexpected_keys"]
    for key, value in model.state_dict().items():
        assert torch.equal(reloaded.state_dict()[key], value), key
    assert not [name for name in reloaded.state_dict() if "ar_head" in name]


def test_the_test_side_names_are_the_models() -> None:
    """``sigma_cases.published_name`` (which the recording script reads, with
    no import of DLMKit) gives the model's names."""
    config = NemotronLabsSigmaConfig.from_dict(cases.published_config(cases.HEAD_128))
    with torch.device("meta"):
        network = NemotronLabsSigmaModel(config)
    names = cases.weights(torch.float32, cases.HEAD_128)
    assert {cases.published_name(name) for name in names} == set(network.state_dict())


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
        model = NemotronLabsSigmaModel(
            NemotronLabsSigmaConfig.from_dict(
                {**cases.published_config(cases.BASE), "num_hidden_layers": layers}
            )
        )
    read = set(names) - set(NEMOTRON_SIGMA_IGNORED_KEYS)
    assert read == set(model.state_dict())


# -- the configuration and the method ----------------------------------------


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
    config = NemotronLabsSigmaConfig.from_dict(_published()).network_config()
    assert config.to_dict() == NemotronLabsSigmaConfig().network_config().to_dict()
    assert port._factor(config) == 0.25


def test_the_instruct_context_gives_the_ratio_factor() -> None:
    published = _published(max_position_embeddings=8192)
    config = NemotronLabsSigmaConfig.from_dict(published).network_config()
    assert config.max_position_embeddings == 8192
    assert port._factor(config) == 0.5


def test_a_refused_option_is_refused_when_loading(tmp_path: Path) -> None:
    write_published(tmp_path)
    config = json.loads((tmp_path / "config.json").read_text())
    config["replaid_disable_output_prior"] = True
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="replaid_disable_output_prior = True"):
        AutoModel.from_pretrained(tmp_path)


def test_the_method_and_sampler_have_the_published_structure() -> None:
    method = nemotron_sigma_method()
    assert to_config(method.process) == {
        "type": "gaussian",
        "schedule": {"type": "cosine_gaussian"},
    }
    assert to_config(method.parameterization) == {"type": "softmax"}
    assert to_config(method.objective) == {"type": "inference_only"}
    assert to_config(nemotron_sigma_sampler()) == to_config(NemotronSigmaSampler())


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
    assert sorted(_PINNED_OWN) == sorted(
        row["name"] for row in CHECKPOINTS if "sigma" in row["name"]
    )


@pytest.mark.parametrize("name", sorted(_PINNED_OWN))
def test_every_pinned_checkpoints_configuration_is_read(name: str) -> None:
    own = _PINNED_OWN[name]
    published = NemotronLabsSigmaConfig.from_dict(
        copy.deepcopy({**_PINNED_SHARED, **own})
    )
    config = published.network_config()
    assert config.vocab_size == 131072
    assert config.hidden_size == own["hidden_size"]
    assert config.intermediate_size == own["intermediate_size"]
    assert config.num_hidden_layers == own["num_hidden_layers"]
    assert (config.num_attention_heads, config.num_key_value_heads) == (32, 8)
    assert config.head_dim == 128
    assert config.embed_dim == 16
    assert config.max_position_embeddings == own["max_position_embeddings"]
    assert port._factor(config) == own["max_position_embeddings"] / 16384
    # The generation settings the network keeps, and the sampler of the
    # checkpoint's row.
    (row,) = [row for row in CHECKPOINTS if row["name"] == name]
    sampler = made(row["sampler"], None)
    if "native_family" in own:
        assert config.native_family == "phased_dmd"
        assert config.native_nfe == own["native_nfe"]
        assert config.sampling_gamma_bounds == [-3.0, 6.0]
        assert to_config(sampler) == to_config(
            NemotronSigmaSampler(
                own["native_nfe"], method="fresh_x0", block_length=32, score_temp=1.0
            )
        )
        assert to_config(sampler) == to_config(
            nemotron_sigma_distilled_sampler(own["native_nfe"])
        )
    else:
        assert config.native_family is None and config.native_nfe is None
        assert config.sampling_gamma_bounds is None
        assert to_config(sampler) == to_config(NemotronSigmaSampler())
