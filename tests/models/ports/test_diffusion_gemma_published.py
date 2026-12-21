"""The published DiffusionGemma format (text only) and the preset
``diffusion_gemma_config``, at a tiny size with random weights.

The checkpoints in the publisher's layout are written by transformers' own
``DiffusionGemmaForBlockDiffusion.save_pretrained``, with a vision tower, so
that ignoring it is exercised; they are read through
``DiffusionLanguageModel.from_pretrained`` (the published-format path) and
compared with that model on the first canvas, bit for bit in float64
inside and beyond the window and in bfloat16 inside it. In bfloat16 beyond
the window these weights (unlike those of ``test_diffusion_gemma.py``) give
logits that differ from transformers' by rounding, up to 2^-7 on logits no
larger than 1.09 in magnitude, also for the network built without loading,
so that case is not compared.

The names and shapes of the real checkpoint are read from the safetensors
headers of ``google/diffusiongemma-26B-A4B-it`` at the pinned revision in the
local Hub cache (no tensor is read, nothing is downloaded); those tests are
skipped when the cache does not hold the files.
"""

import copy
import json
import re
import struct
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from transformers.models.diffusion_gemma import (
    DiffusionGemmaConfig as TransformersDiffusionGemmaConfig,
)
from transformers.models.diffusion_gemma import DiffusionGemmaForBlockDiffusion

from dlmkit.models import (
    DiffusionGemmaConfig,
    DiffusionGemmaModel,
    DiffusionLanguageModel,
    diffusion_gemma_config,
)
from dlmkit.models._published import NETWORK_PREFIX, known_checkpoint
from dlmkit.models.diffusion_gemma.published import (
    DIFFUSION_GEMMA_KEY_MAPPING,
    FORMAT,
    diffusion_gemma_config_from_published,
)
from dlmkit.objectives import D3PMObjective
from dlmkit.parameterizations import SoftmaxParameterization
from dlmkit.processes import UniformDiffusion
from dlmkit.schedules import LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState
from tests.models.ports.test_diffusion_gemma import (
    TEXT,
    VISION,
    C,
    V,
    _call,
    _publisher_cache,
    _publisher_call,
    _structure,
    _time,
    _tokens,
)

# Every warning fails these tests.
pytestmark = pytest.mark.filterwarnings("error")

NAME = "diffusiongemma-26b-a4b-it"
REPOSITORY = "google/diffusiongemma-26B-A4B-it"
REVISION = "f7f5b7f5fa82ffc52addd066915886d497f5517b"

# The published config.json of google/diffusiongemma-26B-A4B-it at REVISION.
_VISION_PUBLISHED: dict[str, Any] = {
    "_name_or_path": "",
    "architectures": None,
    "attention_bias": False,
    "attention_dropout": 0.0,
    "chunk_size_feed_forward": 0,
    "default_output_length": 280,
    "dtype": "bfloat16",
    "global_head_dim": 72,
    "head_dim": 72,
    "hidden_activation": "gelu_pytorch_tanh",
    "hidden_size": 1152,
    "id2label": {"0": "LABEL_0", "1": "LABEL_1"},
    "initializer_range": 0.02,
    "intermediate_size": 4304,
    "is_encoder_decoder": False,
    "label2id": {"LABEL_0": 0, "LABEL_1": 1},
    "max_position_embeddings": 131072,
    "model_type": "gemma4_vision",
    "num_attention_heads": 16,
    "num_hidden_layers": 27,
    "num_key_value_heads": 16,
    "output_attentions": False,
    "output_hidden_states": False,
    "patch_size": 16,
    "pooling_kernel_size": 3,
    "position_embedding_size": 10240,
    "problem_type": None,
    "return_dict": True,
    "rms_norm_eps": 1e-06,
    "rope_parameters": {"rope_theta": 100.0, "rope_type": "default"},
    "standardize": True,
    "use_clipped_linears": False,
}
PUBLISHED: dict[str, Any] = {
    "architectures": ["DiffusionGemmaForBlockDiffusion"],
    "boi_token_id": 255999,
    "canvas_length": 256,
    "dtype": "bfloat16",
    "eoi_token_id": 258882,
    "eos_token_id": [1, 106],
    "image_token_id": 258880,
    "initializer_range": 0.02,
    "model_type": "diffusion_gemma",
    "text_config": {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 2,
        "dtype": "bfloat16",
        "eos_token_id": 1,
        "final_logit_softcapping": 30.0,
        "global_head_dim": 512,
        "head_dim": 256,
        "hidden_activation": "gelu_pytorch_tanh",
        "hidden_size": 2816,
        "initializer_range": 0.02,
        "intermediate_size": 2112,
        "layer_types": (["sliding_attention"] * 5 + ["full_attention"]) * 5,
        "max_position_embeddings": 262144,
        "model_type": "diffusion_gemma_text",
        "moe_intermediate_size": 704,
        "num_attention_heads": 16,
        "num_experts": 128,
        "num_global_key_value_heads": 2,
        "num_hidden_layers": 30,
        "num_key_value_heads": 8,
        "pad_token_id": 0,
        "rms_norm_eps": 1e-06,
        "rope_parameters": {
            "full_attention": {
                "partial_rotary_factor": 0.25,
                "rope_theta": 1000000.0,
                "rope_type": "proportional",
            },
            "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
        },
        "sliding_window": 1024,
        "tie_word_embeddings": True,
        "top_k_experts": 8,
        "use_bidirectional_attention": "vision",
        "vocab_size": 262144,
    },
    "tie_word_embeddings": True,
    "transformers_version": "5.8.0.dev0",
    "vision_config": _VISION_PUBLISHED,
    "vision_soft_tokens_per_image": 280,
}

VISION_PATTERN = re.compile(r"^model\.encoder\.(?:vision_tower|embed_vision)\.")


@pytest.fixture(autouse=True)
def _one_thread() -> Iterator[None]:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


# -- a checkpoint in the publisher's layout --------------------------------


def _perturb_all(module: nn.Module, seed: int) -> None:
    """Seeded noise on every tensor the module saves (parameters and
    persistent buffers, each once), so that each tensor read from the
    checkpoint differs from its initial value; the encoder's and the
    decoder's ``layer_scalar`` buffers differ from each other."""
    generator = torch.Generator().manual_seed(seed)
    seen: set[int] = set()
    with torch.no_grad():
        for _, tensor in sorted(module.state_dict(keep_vars=True).items()):
            if not tensor.is_floating_point() or id(tensor) in seen:
                continue
            seen.add(id(tensor))
            noise = torch.randn(tensor.shape, generator=generator)
            tensor.add_(0.05 * noise.to(tensor.dtype))


def write_published(
    directory: Path, seed: int = 3
) -> tuple[dict[str, Tensor], DiffusionGemmaForBlockDiffusion]:
    """A checkpoint written by transformers' ``DiffusionGemmaForBlockDiffusion``
    (text and vision, random weights), and that model, in float32."""
    config = TransformersDiffusionGemmaConfig(
        text_config=dict(TEXT), vision_config=dict(VISION), canvas_length=C
    )
    torch.manual_seed(seed)
    publisher = DiffusionGemmaForBlockDiffusion._from_config(
        config, attn_implementation="sdpa", experts_implementation="eager"
    )
    _perturb_all(publisher, seed)
    publisher.save_pretrained(directory)
    return load_file(directory / "model.safetensors"), publisher.eval()


def reference_network(
    publisher: DiffusionGemmaForBlockDiffusion,
) -> DiffusionGemmaModel:
    """The port holding the publisher's text weights, renamed by hand."""
    raw = json.loads(publisher.config.to_json_string(use_diff=True))
    network = DiffusionGemmaModel(diffusion_gemma_config_from_published(raw))
    state: dict[str, Tensor] = {}
    for name, value in publisher.state_dict().items():
        if name.startswith("model.decoder."):
            state["decoder." + name[len("model.decoder.") :]] = value
        elif name.startswith("model.encoder.language_model."):
            state["encoder." + name[len("model.encoder.language_model.") :]] = value
        elif name == "lm_head.weight":
            state[name] = value
    network.load_state_dict(state, strict=True)
    return network.eval()


def _load(directory: Path, **options: Any) -> tuple[DiffusionLanguageModel, Any]:
    model, info = DiffusionLanguageModel.from_pretrained(
        directory, output_loading_info=True, **options
    )
    return model, info


def test_a_publishers_checkpoint_loads_with_every_weight_accounted_for(
    tmp_path: Path,
) -> None:
    state, publisher = write_published(tmp_path)
    vision = sorted(key for key in state if VISION_PATTERN.search(key))
    assert vision, "the checkpoint has a vision part"
    model, info = _load(tmp_path)
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    assert not info["mismatched_keys"]
    assert model.checkpoint_origin is not None
    assert model.checkpoint_origin.format == "diffusion_gemma"
    assert model.checkpoint_origin.preset == "diffusion_gemma"
    network = model.network
    assert type(network) is DiffusionGemmaModel
    # The ties: the encoder's parameters are the decoder's, the output
    # layer is the decoder's input embedding.
    decoder = dict(network.decoder.named_parameters())
    for name, parameter in network.encoder.named_parameters():
        assert parameter is decoder[name], name
    assert network.lm_head.weight is network.decoder.embed_tokens.weight
    # Every tensor of the network is the publisher's.
    reference = reference_network(publisher)
    loaded = network.state_dict()
    assert sorted(loaded) == sorted(reference.state_dict())
    for key, value in reference.state_dict().items():
        assert torch.equal(loaded[key], value), key


def test_every_text_tensor_of_the_checkpoint_is_read(tmp_path: Path) -> None:
    state, _ = write_published(tmp_path)
    model, _ = _load(tmp_path)
    loaded = model.state_dict()
    for key, value in state.items():
        if VISION_PATTERN.search(key):
            continue
        assert torch.equal(loaded[_renamed(key)], value), key


# bfloat16 beyond the window is left out: with these weights the network
# built directly with them (not loaded) already differs from transformers'
# model there by rounding, so no bitwise agreement was observed.
@pytest.mark.parametrize(
    ("dtype", "clean"),
    [(torch.float64, 5), (torch.float64, 20), (torch.bfloat16, 5)],
    ids=["float64-inside-window", "float64-beyond-window", "bfloat16-inside-window"],
)
def test_the_loaded_logits_are_the_publishers_bit_for_bit(
    tmp_path: Path, clean: int, dtype: torch.dtype
) -> None:
    _, publisher = write_published(tmp_path)
    # Read as written (float32) and cast, as the publisher's model is: the
    # rotary tables are then computed in the same precision on both sides.
    model, _ = _load(tmp_path)
    model = model.to(dtype)
    network = model.network
    assert isinstance(network, DiffusionGemmaModel)
    # transformers' default experts take no float64.
    network.set_experts_implementation("eager")
    publisher = publisher.to(dtype)
    tokens = _tokens(2, clean + C, seed=1)
    ours = _call(network.eval(), tokens, clean)
    encoder, canvas = _publisher_call(
        publisher, _publisher_cache(publisher), tokens[:, :clean], tokens[:, clean:]
    )
    assert torch.equal(ours[:, clean:], canvas)
    assert torch.equal(ours[:, :clean], encoder)


def _as_published_form(text: dict[str, Any]) -> dict[str, Any]:
    """The text configuration transformers writes, in the published file's
    form: the full-attention layers' sizes as global_head_dim and
    num_global_key_value_heads, and the soft cap written out."""
    text = dict(text)
    overrides = text.pop("per_layer_config")
    (sizes,) = {json.dumps(v, sort_keys=True) for v in overrides.values()}
    sizes = json.loads(sizes)
    text["global_head_dim"] = sizes["head_dim"]
    if "num_key_value_heads" in sizes:
        text["num_global_key_value_heads"] = sizes["num_key_value_heads"]
    text["final_logit_softcapping"] = 30.0
    text["dtype"] = "float32"
    return text


def test_both_forms_of_the_text_configuration_read_the_same_network(
    tmp_path: Path,
) -> None:
    _, publisher = write_published(tmp_path)
    written = json.loads((tmp_path / "config.json").read_text())
    assert "per_layer_config" in written["text_config"]
    published_form = {
        **written,
        "text_config": _as_published_form(written["text_config"]),
    }
    current = diffusion_gemma_config_from_published(written)
    legacy = diffusion_gemma_config_from_published(published_form)
    assert current.to_dict() == legacy.to_dict()
    (tmp_path / "config.json").write_text(json.dumps(published_form))
    model, info = _load(tmp_path)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    network = model.to(torch.float64).network
    assert isinstance(network, DiffusionGemmaModel)
    network.set_experts_implementation("eager")
    publisher = publisher.to(torch.float64)
    tokens = _tokens(2, 20 + C, seed=4)
    _, canvas = _publisher_call(
        publisher, _publisher_cache(publisher), tokens[:, :20], tokens[:, 20:]
    )
    assert torch.equal(_call(network.eval(), tokens, 20)[:, 20:], canvas)


def test_a_text_configuration_with_both_forms_is_refused() -> None:
    text = {**PUBLISHED["text_config"], "per_layer_config": {"5": {"head_dim": 512}}}
    with pytest.raises(ValueError, match="twice"):
        diffusion_gemma_config_from_published({**PUBLISHED, "text_config": text})


@pytest.mark.parametrize(
    "stray",
    [
        "model.extra.weight",
        "model.encoder.extra.weight",
        "model.encoder.vision_towers.weight",
        "model.encoder.language_model.vision_tower.weight",
        "model.decoder.vision_tower.weight",
        "vision_tower.weight",
    ],
)
def test_a_stray_tensor_outside_the_vision_part_is_refused(
    tmp_path: Path, stray: str
) -> None:
    state, _ = write_published(tmp_path)
    state[stray] = torch.zeros(2)
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="unexpected_keys"):
        DiffusionLanguageModel.from_pretrained(tmp_path)


def test_a_missing_text_tensor_is_refused(tmp_path: Path) -> None:
    state, _ = write_published(tmp_path)
    del state["model.encoder.language_model.layers.0.layer_scalar"]
    save_file(state, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match="missing_keys"):
        DiffusionLanguageModel.from_pretrained(tmp_path)


def _patterns() -> list[re.Pattern[str]]:
    patterns = DiffusionGemmaModel._keys_to_ignore_on_load_unexpected
    assert patterns is not None
    return [re.compile(p) for p in patterns]


def _ignored(name: str) -> bool:
    return any(p.search(name) for p in _patterns())


def test_the_ignore_patterns_match_no_name_of_the_network_or_model(
    tmp_path: Path,
) -> None:
    _, publisher = write_published(tmp_path)
    model, _ = _load(tmp_path)
    names = [
        *model.state_dict(),
        *(n for n, _ in model.named_parameters(remove_duplicate=False)),
        *(n for n, _ in model.named_buffers(remove_duplicate=False)),
    ]
    network = model.network
    names += [
        *network.state_dict(),
        *(n for n, _ in network.named_parameters(remove_duplicate=False)),
        *(n for n, _ in network.named_buffers(remove_duplicate=False)),
    ]
    assert not [name for name in names if _ignored(name)]
    # The publisher's text names, as in the file and after the renaming.
    text = [n for n in publisher.state_dict() if not VISION_PATTERN.search(n)]
    assert not [n for n in text if _ignored(n) or _ignored(_renamed(n))]
    # Its vision names, as in the file and after the renaming.
    vision = [n for n in publisher.state_dict() if VISION_PATTERN.search(n)]
    assert vision
    assert all(_ignored(n) and _ignored(_renamed(n)) for n in vision)


def test_a_saved_model_reads_back_bitwise_without_ignoring_anything(
    tmp_path: Path,
) -> None:
    write_published(tmp_path / "published")
    model, _ = _load(tmp_path / "published")
    model.save_pretrained(tmp_path / "saved")
    saved = load_file(tmp_path / "saved" / "model.safetensors")
    assert not [key for key in saved if "vision" in key]
    assert not [key for key in saved if _ignored(key)]
    reloaded, info = DiffusionLanguageModel.from_pretrained(
        tmp_path / "saved", output_loading_info=True
    )
    assert not info["missing_keys"] and not info["unexpected_keys"]
    assert info["checkpoint_origin"] is None
    for key, value in model.state_dict().items():
        assert torch.equal(reloaded.state_dict()[key], value), key
    network = reloaded.network
    assert network.lm_head.weight is network.decoder.embed_tokens.weight


# -- the configuration, the format and the known checkpoint ------------------


def test_the_published_configuration_is_read_text_only() -> None:
    config = diffusion_gemma_config_from_published(PUBLISHED)
    assert isinstance(config, DiffusionGemmaConfig)
    assert config.vision_config is None
    assert config.canvas_length == 256
    assert config.eos_token_id == [1, 106]
    assert config.tie_word_embeddings is True
    text = config.get_text_config()
    assert text.vocab_size == 262144
    assert text.num_hidden_layers == 30
    assert text.sliding_window == 1024
    assert text.final_logit_softcapping == 30.0
    assert text.num_experts == 128 and text.top_k_experts == 8
    full = [i for i, kind in enumerate(text.layer_types) if kind == "full_attention"]
    assert full == [5, 11, 17, 23, 29]
    for layer in full:
        assert text.per_layer_config[layer].head_dim == 512
        assert text.per_layer_config[layer].num_key_value_heads == 2
    # Fields that do not change the network are accepted and ignored.
    for key, value in (
        ("dtype", "float32"),
        ("vision_config", None),
        ("vision_soft_tokens_per_image", 1),
        ("image_token_id", 7),
    ):
        diffusion_gemma_config_from_published({**PUBLISHED, key: value})


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("tie_word_embeddings", False),
        ("new_option", 1),
        ("text_config", None),
    ],
)
def test_unsupported_published_options_are_refused(key: str, value: object) -> None:
    with pytest.raises(ValueError, match=key):
        diffusion_gemma_config_from_published({**PUBLISHED, key: value})


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("use_bidirectional_attention", "all"),
        ("tie_word_embeddings", False),
        ("new_option", 1),
    ],
)
def test_unsupported_published_text_options_are_refused(
    key: str, value: object
) -> None:
    text = {**PUBLISHED["text_config"], key: value}
    with pytest.raises(ValueError, match=key):
        diffusion_gemma_config_from_published({**PUBLISHED, "text_config": text})


def test_the_format_and_its_known_checkpoint() -> None:
    fmt, checkpoint = known_checkpoint(NAME)
    assert fmt is FORMAT
    assert fmt.name == "diffusion_gemma"
    assert fmt.matches(PUBLISHED)
    assert checkpoint.repository == REPOSITORY
    assert checkpoint.revision == REVISION
    assert checkpoint.preset == "diffusion_gemma"
    assert checkpoint.validated is False
    assert fmt.ignored_keys == ()
    assert fmt.tokenizer_class == "GemmaTokenizer"
    assert fmt.default_preset == "diffusion_gemma"


# -- the real checkpoint's names and shapes ----------------------------------


def _cached(filename: str) -> Path:
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(REPOSITORY, filename, revision=REVISION)
    if not isinstance(path, str):
        pytest.skip(
            f"{filename} of {REPOSITORY} at {REVISION} is not in the local Hub "
            "cache (nothing is downloaded)"
        )
    return Path(path)


def _header(path: Path) -> dict[str, Any]:
    """The tensor entries of a safetensors file's header (names, dtypes,
    shapes), without reading any tensor."""
    with path.open("rb") as file:
        (size,) = struct.unpack("<Q", file.read(8))
        header = json.loads(file.read(size))
    header.pop("__metadata__", None)
    return header


def _real_shapes() -> dict[str, tuple[int, ...]]:
    index = json.loads(_cached("model.safetensors.index.json").read_text())
    shapes: dict[str, tuple[int, ...]] = {}
    for shard in sorted(set(index["weight_map"].values())):
        for name, entry in _header(_cached(shard)).items():
            shapes[name] = tuple(entry["shape"])
    assert sorted(shapes) == sorted(index["weight_map"])
    return shapes


def _renamed(name: str) -> str:
    """A checkpoint name after the format's renaming, in turn, as
    transformers applies it."""
    for pattern, target in {**DIFFUSION_GEMMA_KEY_MAPPING, **NETWORK_PREFIX}.items():
        name = re.sub(pattern, target, name)
    return name


def test_the_cached_config_is_the_recorded_one() -> None:
    raw = json.loads(_cached("config.json").read_text())
    assert raw == PUBLISHED


def test_the_real_checkpoints_names_and_shapes_fit_the_network() -> None:
    shapes = _real_shapes()
    vision = sorted(name for name in shapes if _ignored(name))
    text = sorted(name for name in shapes if not _ignored(name))
    assert len(shapes) == 1047
    assert len(vision) == 356
    assert len(text) == 691
    # The patterns are exactly the vision families, under their renamed
    # names too.
    assert vision == sorted(name for name in shapes if VISION_PATTERN.search(name))
    assert all(_ignored(_renamed(name)) for name in vision)
    assert not [name for name in text if _ignored(_renamed(name))]
    # Every text tensor is one of the network's, with its shape.
    with torch.device("meta"):
        network = DiffusionGemmaModel(diffusion_gemma_config_from_published(PUBLISHED))
    expected = {
        "network." + name: tuple(value.shape)
        for name, value in network.state_dict().items()
    }
    renamed = {_renamed(name): shapes[name] for name in text}
    assert len(renamed) == len(text)
    assert {name: expected.get(name) for name in renamed} == renamed
    # What the file does not hold is tied to what it does: the encoder's
    # parameters to the decoder's, the output layer to the input embedding.
    absent = sorted(set(expected) - set(renamed))
    tied = {
        "network." + name
        for name, _ in network.named_parameters(remove_duplicate=False)
        if name.startswith("encoder.") or name == "lm_head.weight"
    }
    assert absent == sorted(tied)


# -- the preset ---------------------------------------------------------------


def _tiny_preset(**options: Any) -> DiffusionLanguageModel:
    config = diffusion_gemma_config(
        network=DiffusionGemmaConfig(text_config=copy.deepcopy(TEXT), canvas_length=C),
        **options,
    )
    torch.manual_seed(0)
    model = DiffusionLanguageModel(config)
    model.network.set_experts_implementation("eager")
    return model.to(torch.float64).eval()


def test_the_preset_has_the_published_structure_and_is_inference_only() -> None:
    config = diffusion_gemma_config()
    assert isinstance(config.network, DiffusionGemmaConfig)
    assert (
        config.network.to_dict()
        == diffusion_gemma_config_from_published(PUBLISHED).to_dict()
    )
    assert (
        config.process
        == UniformDiffusion(LogLinearInterpolatingSchedule(eps=0.0), 262144).to_config()
    )
    assert config.parameterization == SoftmaxParameterization().to_config()
    assert config.objective == D3PMObjective().to_config()
    assert config.sampler is None


def test_the_preset_takes_network_options_or_a_network() -> None:
    config = diffusion_gemma_config(canvas_length=32)
    assert isinstance(config.network, DiffusionGemmaConfig)
    assert config.network.canvas_length == 32
    with pytest.raises(ValueError, match="either network or its options"):
        diffusion_gemma_config(
            network=DiffusionGemmaConfig(text_config=dict(TEXT)), canvas_length=32
        )


def test_the_preset_predicts_on_the_accepted_state() -> None:
    model = _tiny_preset()
    tokens = _tokens(2, 13 + C, seed=8)
    state = DiffusionState(
        x=tokens,
        t=_time(13, 13 + C, value=0.4),
        attention_structure=_structure(13, 13 + C),
        position_ids=torch.arange(13 + C)[None],
    )
    with torch.no_grad():
        prediction = model.predict(state)
    network = model.network
    assert isinstance(network, DiffusionGemmaModel)
    assert prediction.logits is not None
    assert prediction.logits.shape == (2, 13 + C, V)
    assert torch.equal(prediction.logits, _call(network, tokens, 13))


def test_the_presets_loss_is_refused_before_the_encoder_or_decoder_runs() -> None:
    model = _tiny_preset()
    network = model.network
    assert isinstance(network, DiffusionGemmaModel)
    calls: list[str] = []
    network.encoder.register_forward_pre_hook(lambda *_: calls.append("encoder"))
    network.decoder.register_forward_pre_hook(lambda *_: calls.append("decoder"))
    tokens = _tokens(2, 16, seed=9)
    with pytest.raises(ValueError, match=r"one time per position"):
        model(input_ids=tokens, generator=torch.Generator().manual_seed(0))
    assert calls == []
