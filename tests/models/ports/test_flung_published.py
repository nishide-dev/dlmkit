"""The published FLUNG 8B format and the inference-only preset
``flung_8b_config``, at small sizes with DLMKit's seeded weights, on the CPU,
offline.

The checkpoints in the publisher's layout are written here: the weights of
``flung_cases.py`` under the published names (``flung_cases.published_name``),
with the two published tensors the network does not hold (the embedding
table and the velocity head, ``flung_cases.published_only``), saved as
safetensors with a ``config.json`` in the publisher's form (``PUBLISHED``, the
published file, with the setting's sizes). They are read through
``DiffusionLanguageModel.from_pretrained`` (the published-format path), and
the routine's calls of ``test_flung.py`` through the loaded model give the
directly built model's logits, keys and values, and the recorded
references of the publisher's network, bit for bit.

The names and shapes of the real checkpoint (``PUBLISHED_SHAPES``) are those
of the safetensors header of ``black-forest-labs/flung-8b`` at the pinned
revision; no tensor of it is read.
"""

import copy
import json
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import Tensor

from dlmkit.models import (
    DiffusionLanguageModel,
    EmbeddingRepresentation,
    EmbeddingRepresentationConfig,
    FLUNGConfig,
    FLUNGModel,
    flung_8b_config,
    flung_config,
)
from dlmkit.models._published import NETWORK_PREFIX, known_checkpoint
from dlmkit.models.flung.published import (
    FLUNG_IGNORED_KEYS,
    FLUNG_KEY_MAPPING,
    FORMAT,
    flung_config_from_published,
)
from dlmkit.parameterizations import SoftmaxParameterization
from dlmkit.processes import GaussianDiffusion
from dlmkit.registry import to_config
from dlmkit.samplers import FLUNGBlockSampler, Sampler
from dlmkit.schedules import LinearGaussianSchedule
from tests.models.ports import flung_cases as cases
from tests.models.ports.test_flung import (
    DTYPES,
    SETTINGS,
    _model,
    _reference,
    _routine,
)

# Every warning fails these tests.
pytestmark = pytest.mark.filterwarnings("error")

NAME = "flung-8b"

# The published config.json of black-forest-labs/flung-8b at the pinned
# revision.
PUBLISHED: dict[str, Any] = {
    "_name_or_path": "",
    "architectures": ["FlungModel"],
    "attn_backend": "sdpa",
    "auto_map": {
        "AutoConfig": "configuration_flung.FlungConfig",
        "AutoModel": "modeling_flung.FlungModel",
    },
    "chunk_size_feed_forward": 0,
    "d_model": 3584,
    "depth": 34,
    "dropout": 0.0,
    "dtype": "bfloat16",
    "embed_init": "sphere",
    "embed_rep_dim": 3584,
    "embed_scale": 1.2,
    "eos_token_id": 151643,
    "flow_map": True,
    "freeze_embed": False,
    "generation_defaults": {
        "max_new_tokens": 2048,
        "seed": 1973,
        "stable_stop": 4,
        "steps": 64,
        "temperature": 0.3,
        "top_p": 0.9,
    },
    "gradient_checkpointing": False,
    "id2label": {"0": "LABEL_0", "1": "LABEL_1"},
    "input_norm": "none",
    "is_encoder_decoder": False,
    "label2id": {"LABEL_0": 0, "LABEL_1": 1},
    "linear_bias": False,
    "mlp_ratio": 4,
    "mlp_type": "swiglu",
    "model_type": "flung",
    "n_heads": 56,
    "onehot_scale": 1.0,
    "output_attentions": False,
    "output_hidden_states": False,
    "pad_token_id": 151643,
    "problem_type": None,
    "rep_mode": "embedding",
    "return_dict": True,
    "rope_theta": 10000.0,
    "sampler_fixed": {
        "block_size": 128,
        "eos_token_id": 151643,
        "eps_min": 0.001,
        "flow_residual_scale": 1.0,
        "noise": "fresh",
        "pad_token_id": 151643,
        "sde_gamma": 5.0,
        "self_cond_guidance": 1.0,
        "t_min": 0.01,
        "time_grid": "linear",
    },
    "self_conditioning": True,
    "swiglu_mult": 2.6666666666666665,
    "tie_word_embeddings": False,
    "time_embed_dim": 256,
    "torch_dtype": "bfloat16",
    "transformers_version": "5.13.0",
    "trunk_init": "trunc_normal",
    "vocab_size": 151936,
    "zero_init_head": True,
}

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


def reference_network(
    dtype: torch.dtype = torch.float32, setting: cases.Setting = cases.TINY
) -> FLUNGModel:
    """The network built directly with the weights of ``flung_cases.py``."""
    network = FLUNGModel(FLUNGConfig(**setting.sizes()))
    network.load_state_dict(cases.weights(dtype, setting), strict=True)
    return network.to(dtype).eval()


def _load(directory: Path, **options: Any) -> tuple[DiffusionLanguageModel, Any]:
    return DiffusionLanguageModel.from_pretrained(
        directory, output_loading_info=True, **options
    )


def _renamed(name: str) -> str:
    """A checkpoint name after the format's renaming, in turn, as
    transformers applies it."""
    for pattern, target in {**FLUNG_KEY_MAPPING, **NETWORK_PREFIX}.items():
        name = re.sub(pattern, target, name)
    return name


# -- loading ------------------------------------------------------------------


def test_a_publishers_checkpoint_loads_with_every_tensor_accounted_for(
    tmp_path: Path,
) -> None:
    state = write_published(tmp_path)
    model, info = _load(tmp_path)
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    assert not info["mismatched_keys"]
    origin = model.checkpoint_origin
    assert origin is not None
    assert (origin.format, origin.method, origin.preset) == (
        "flung",
        "format_default",
        "flung_8b",
    )
    assert type(model.network) is FLUNGModel
    assert type(model.representation) is EmbeddingRepresentation
    assert not model.training
    # Every tensor of the network is the one written, and the embedding table
    # is the representation's.
    expected = cases.weights(torch.float32, cases.TINY)
    network = model.network.state_dict()
    assert sorted(network) == sorted(expected)
    for name, value in expected.items():
        assert torch.equal(network[name], value), name
    assert model.representation is not None
    assert torch.equal(
        model.representation.embedding.weight, state["embed_table.weight"]
    )
    # The velocity head is not part of the model.
    assert not [name for name in model.state_dict() if "velocity" in name]
    assert sorted(model.state_dict()) == sorted(
        ["representation.embedding.weight"] + [f"network.{n}" for n in expected]
    )


def test_every_tensor_of_the_checkpoint_but_the_velocity_head_is_read(
    tmp_path: Path,
) -> None:
    state = write_published(tmp_path)
    model, _ = _load(tmp_path)
    loaded = model.state_dict()
    for name, value in state.items():
        if name in VELOCITY_HEAD:
            assert _renamed(name) not in loaded
            continue
        assert torch.equal(loaded[_renamed(name)], value), name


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
    loaded, _ = _load(tmp_path)
    assert loaded.network.dtype == dtype
    actual = _routine(loaded.eval(), dtype, sizes)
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
    representation = model.representation
    assert isinstance(representation, EmbeddingRepresentation)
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
def test_a_missing_tensor_is_refused_and_named(tmp_path: Path, name: str) -> None:
    state = write_published(tmp_path)
    del state[name]
    save_file(state, tmp_path / "model.safetensors", metadata={"format": "pt"})
    with pytest.raises(ValueError, match=rf"missing_keys \['{_renamed(name)}'\]"):
        DiffusionLanguageModel.from_pretrained(tmp_path)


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
def test_an_unexpected_tensor_is_refused_and_named(tmp_path: Path, stray: str) -> None:
    state = write_published(tmp_path)
    state[stray] = torch.zeros(2)
    save_file(state, tmp_path / "model.safetensors", metadata={"format": "pt"})
    with pytest.raises(ValueError, match="unexpected_keys") as raised:
        DiffusionLanguageModel.from_pretrained(tmp_path)
    assert _renamed(stray) in str(raised.value)
    assert "flow_velocity_head.weight" not in str(raised.value)


def test_a_saved_model_reads_back_bitwise_in_dlmkits_format(tmp_path: Path) -> None:
    write_published(tmp_path / "published")
    model, _ = _load(tmp_path / "published")
    model.save_pretrained(tmp_path / "saved")
    saved = load_file(tmp_path / "saved" / "model.safetensors")
    assert sorted(saved) == sorted(model.state_dict())
    written = json.loads((tmp_path / "saved" / "config.json").read_text())
    assert written["model_type"] == "dlmkit_diffusion_language_model"
    reloaded, info = _load(tmp_path / "saved")
    assert not info["missing_keys"] and not info["unexpected_keys"]
    assert info["checkpoint_origin"] is None
    assert reloaded.config.to_dict()["network"] == model.config.to_dict()["network"]
    for key, value in model.state_dict().items():
        assert torch.equal(reloaded.state_dict()[key], value), key
    dtype = torch.float32
    assert _routine(reloaded.eval(), dtype, cases.TINY) == _routine(
        model.eval(), dtype, cases.TINY
    )


# -- the names --------------------------------------------------------------


def test_the_test_side_names_are_the_formats_mapping() -> None:
    """``flung_cases.published_name`` (which the recording script reads, with
    no import of DLMKit) and the format's ``key_mapping`` give the same
    correspondence."""
    with torch.device("meta"):
        network = FLUNGModel(FLUNGConfig(**cases.FAR.sizes()))
    for name in network.state_dict():
        assert _renamed(cases.published_name(name)) == f"network.{name}", name


def test_the_real_checkpoints_names_and_shapes_fit_the_model() -> None:
    assert len(PUBLISHED_SHAPES) == 287
    with torch.device("meta"):
        model = DiffusionLanguageModel(
            flung_8b_config(network=flung_config_from_published(PUBLISHED))
        )
    expected = {name: tuple(value.shape) for name, value in model.state_dict().items()}
    read = {
        _renamed(name): shape
        for name, shape in PUBLISHED_SHAPES.items()
        if name not in FLUNG_IGNORED_KEYS
    }
    assert read == expected
    assert sorted(FLUNG_IGNORED_KEYS) == sorted(VELOCITY_HEAD)
    # The ignored names are untouched by the renaming, as the unexpected
    # keys transformers reports them under.
    assert all(_renamed(name) == name for name in FLUNG_IGNORED_KEYS)


# -- the configuration, the format and the known checkpoint ------------------


def test_the_published_configuration_is_the_default_network() -> None:
    config = flung_config_from_published(PUBLISHED)
    assert isinstance(config, FLUNGConfig)
    assert config.to_dict() == FLUNGConfig().to_dict()
    assert config.intermediate_size == 9600
    # Fields that do not concern the network are accepted with any value.
    for key, value in (
        ("dtype", "float32"),
        ("transformers_version", "4.57.6"),
        ("embed_init", "normal"),
        ("trunk_init", "xavier"),
        ("zero_init_head", False),
        ("freeze_embed", True),
        ("gradient_checkpointing", True),
        ("mlp_ratio", 3),
        ("onehot_scale", 2.0),
        ("id2label", {"0": "A"}),
        ("chunk_size_feed_forward", 1),
    ):
        assert flung_config_from_published({**PUBLISHED, key: value}).to_dict() == (
            config.to_dict()
        ), key


def test_the_sizes_are_read() -> None:
    config = flung_config_from_published(published_config(cases.FAR))
    assert config.to_dict() == FLUNGConfig(**cases.FAR.sizes()).to_dict()
    wider = flung_config_from_published({**PUBLISHED, "swiglu_mult": 4.0})
    assert wider.intermediate_size == 4 * 3584


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("rep_mode", "simplex"),
        ("input_norm", "layernorm"),
        ("mlp_type", "gelu"),
        ("linear_bias", True),
        ("self_conditioning", False),
        ("flow_map", False),
        ("attn_backend", "flex"),
        ("dropout", 0.1),
        ("tie_word_embeddings", True),
        ("time_embed_dim", 128),
        ("rope_theta", 500000.0),
        ("embed_scale", 1.0),
        ("eos_token_id", 151645),
        ("pad_token_id", 0),
        ("sampler_fixed", {**PUBLISHED["sampler_fixed"], "t_min": 0.001}),
        ("sampler_fixed", {**PUBLISHED["sampler_fixed"], "block_size": 64}),
        ("generation_defaults", {**PUBLISHED["generation_defaults"], "steps": 32}),
        ("new_option", 1),
    ],
)
def test_unsupported_published_options_are_refused(key: str, value: object) -> None:
    with pytest.raises(ValueError, match=key):
        flung_config_from_published({**PUBLISHED, key: value})


def test_an_embedding_width_other_than_the_hidden_width_is_refused() -> None:
    with pytest.raises(ValueError, match="embed_rep_dim"):
        flung_config_from_published({**PUBLISHED, "embed_rep_dim": 1024})


def test_an_absent_embedding_width_is_the_publishers_default() -> None:
    """The publisher's configuration defaults ``embed_rep_dim`` to 3584
    whatever ``d_model`` is, so without the field only a width of 3584 has no
    input projection."""
    absent = {k: v for k, v in PUBLISHED.items() if k != "embed_rep_dim"}
    assert flung_config_from_published(absent).hidden_size == 3584
    with pytest.raises(ValueError, match="embed_rep_dim = 3584"):
        flung_config_from_published({**absent, "d_model": 128, "n_heads": 2})


def test_a_refused_option_is_refused_when_loading(tmp_path: Path) -> None:
    write_published(tmp_path)
    config = json.loads((tmp_path / "config.json").read_text())
    config["rep_mode"] = "simplex"
    (tmp_path / "config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="rep_mode = 'simplex'"):
        DiffusionLanguageModel.from_pretrained(tmp_path)


def test_the_format_and_its_known_checkpoint() -> None:
    fmt, checkpoint = known_checkpoint(NAME)
    assert fmt is FORMAT
    assert fmt.name == "flung"
    assert fmt.model_types == ("flung",)
    assert fmt.architectures == ("FlungModel",)
    assert fmt.matches(PUBLISHED)
    assert checkpoint.repository == cases.REPOSITORY
    assert checkpoint.revision == cases.REVISION
    assert checkpoint.preset == "flung_8b"
    assert checkpoint.validated is False
    assert fmt.ignored_keys == FLUNG_IGNORED_KEYS
    assert fmt.tokenizer_class == "Qwen2Tokenizer"
    assert list(fmt.presets) == ["flung_8b"]
    assert fmt.presets["flung_8b"] is flung_8b_config


def test_the_known_checkpoint_at_its_revision_is_named_but_not_verified(
    tmp_path: Path,
) -> None:
    folder = tmp_path / f"models--{cases.REPOSITORY.replace('/', '--')}"
    write_published(folder / "snapshots" / cases.REVISION)
    (folder / "refs").mkdir(parents=True)
    (folder / "refs" / "main").write_text(cases.REVISION)
    model = DiffusionLanguageModel.from_pretrained(
        cases.REPOSITORY,
        revision=cases.REVISION,
        cache_dir=tmp_path,
        local_files_only=True,
    )
    origin = model.checkpoint_origin
    assert origin is not None
    assert origin.checkpoint == NAME
    assert origin.commit == cases.REVISION
    assert (origin.method, origin.preset) == ("repository", "flung_8b")
    # Its outputs have not been compared with the publisher's.
    assert origin.verified is False


# -- the preset ---------------------------------------------------------------


def _tiny_model(**options: Any) -> DiffusionLanguageModel:
    torch.manual_seed(0)
    config = flung_8b_config(network=FLUNGConfig(**cases.TINY.sizes()), **options)
    return DiffusionLanguageModel(config).eval()


def test_the_preset_has_the_published_structure_and_sampler() -> None:
    config = flung_8b_config()
    assert isinstance(config.network, FLUNGConfig)
    assert config.network.to_dict() == flung_config_from_published(PUBLISHED).to_dict()
    assert isinstance(config.representation, EmbeddingRepresentationConfig)
    assert config.representation.to_dict() == (
        EmbeddingRepresentationConfig(151936, 3584, row_norm=1.2).to_dict()
    )
    assert config.process == GaussianDiffusion(LinearGaussianSchedule()).to_config()
    assert config.parameterization == SoftmaxParameterization().to_config()
    # The objective of flung_config at this vocabulary and width.
    assert (
        config.objective
        == flung_config(vocab_size=151936, embedding_dim=3584).objective
    )
    assert config.objective is not None
    assert config.objective["type"] == "gaussian_cross_entropy"
    # The publisher's generation routine, with its default settings (those of
    # the published generation_defaults, which the conversion requires).
    assert config.sampler == to_config(
        FLUNGBlockSampler(eos_token_id=151645, pad_token_id=151643)
    )
    sampler = Sampler.from_config(config.sampler)
    assert isinstance(sampler, FLUNGBlockSampler)
    defaults = PUBLISHED["generation_defaults"]
    for name in ("steps", "stable_stop", "temperature", "top_p", "max_new_tokens"):
        assert getattr(sampler, name) == defaults[name], name


def test_the_preset_takes_network_options_or_a_network() -> None:
    config = flung_8b_config(hidden_size=128, num_heads=2, vocab_size=97)
    assert isinstance(config.network, FLUNGConfig)
    assert isinstance(config.representation, EmbeddingRepresentationConfig)
    assert (config.network.hidden_size, config.network.vocab_size) == (128, 97)
    assert (config.representation.embedding_dim, config.representation.vocab_size) == (
        128,
        97,
    )
    with pytest.raises(ValueError, match="either network or its options"):
        flung_8b_config(network=FLUNGConfig(), num_layers=2)


def test_the_presets_loss_is_refused_before_the_network_computes() -> None:
    model = _tiny_model()
    network = model.network
    assert isinstance(network, FLUNGModel)
    calls: list[str] = []
    for module in (network.self_condition_proj, network.time_embedding):
        module.register_forward_pre_hook(lambda *_: calls.append("computed"))
    tokens = torch.randint(0, cases.VOCAB, (2, 16), generator=torch.Generator())
    with pytest.raises(ValueError, match="target_time"):
        model(input_ids=tokens, generator=torch.Generator().manual_seed(0))
    assert calls == []


def test_the_presets_default_generation_is_the_block_sampler() -> None:
    """``model.generate`` builds the configuration's sampler (here the preset
    given a short budget and an end token of the small vocabulary): one row
    of a prompt of three tokens and a block of eight."""
    sampler = FLUNGBlockSampler(
        2, stable_stop=0, max_new_tokens=8, eos_token_id=1, pad_token_id=0
    )
    model = _tiny_model(sampler=sampler)
    generator = torch.Generator().manual_seed(0)
    prompt = torch.zeros(1, 3, dtype=torch.long)
    output = model.generate(prompt_ids=prompt, seq_len=11, generator=generator)
    expected = sampler.sample(
        model,
        prompt_ids=prompt,
        seq_len=11,
        generator=torch.Generator().manual_seed(0),
    )
    assert torch.equal(output.tokens, expected.tokens)
    assert output.tokens.shape == (1, 11)
    assert output.nfe == expected.nfe == 3
