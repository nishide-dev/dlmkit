"""The published form of DiffusionGemma, read by transformers' own class and
called through ``DiffusionGemmaWrapper``, at a tiny size with random weights,
and the method ``diffusion_gemma_method``.

The checkpoints are written by ``DiffusionGemmaForBlockDiffusion.save_pretrained``;
a loaded one is compared with the model that wrote it on the first canvas, bit
for bit in float64 and in bfloat16, inside and beyond the window.

The names and shapes of the real checkpoint are read from the safetensors
headers of ``google/diffusiongemma-26B-A4B-it`` at the pinned revision in the
local Hub cache (no tensor is read, nothing is downloaded); those tests are
skipped when the cache does not hold the files.
"""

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
    DiffusionGemmaConfig,
    DiffusionGemmaForBlockDiffusion,
)

from dlmkit.methods import diffusion_gemma_method
from dlmkit.models import DiffusionGemmaWrapper
from dlmkit.objectives import D3PMObjective, InferenceOnlyObjective, Objective
from dlmkit.parameterizations import SoftmaxParameterization
from dlmkit.processes import UniformDiffusion
from dlmkit.registry import to_config
from dlmkit.schedules import LogLinearInterpolatingSchedule
from tests.models.ports.test_diffusion_gemma import (
    TEXT,
    VISION,
    C,
    V,
    _call,
    _publisher_cache,
    _publisher_call,
    _tokens,
)
from tests.support import small_diffusion_gemma

# Every warning fails these tests.
pytestmark = pytest.mark.filterwarnings("error")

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
    config = DiffusionGemmaConfig(
        text_config=dict(TEXT), vision_config=dict(VISION), canvas_length=C
    )
    torch.manual_seed(seed)
    publisher = DiffusionGemmaForBlockDiffusion._from_config(
        config, attn_implementation="sdpa", experts_implementation="eager"
    )
    _perturb_all(publisher, seed)
    publisher.save_pretrained(directory)
    return load_file(directory / "model.safetensors"), publisher.eval()


def _load(directory: Path) -> tuple[DiffusionGemmaWrapper, dict[str, Any]]:
    # transformers' annotation (the model alone) does not describe the pair.
    loaded: Any = DiffusionGemmaForBlockDiffusion.from_pretrained(
        directory, output_loading_info=True
    )
    model, info = loaded
    return DiffusionGemmaWrapper(model), info


def test_a_publishers_checkpoint_loads_with_every_weight_accounted_for(
    tmp_path: Path,
) -> None:
    state, publisher = write_published(tmp_path)
    assert any(VISION_PATTERN.search(key) for key in state)
    network, info = _load(tmp_path)
    assert not info["missing_keys"]
    assert not info["unexpected_keys"]
    assert not info["mismatched_keys"]
    # The ties: the encoder's parameters are the decoder's, the output
    # layer is the decoder's input embedding.
    decoder = dict(network.decoder.named_parameters())
    for name, parameter in network.encoder.named_parameters():
        assert parameter is decoder[name], name
    assert network.lm_head.weight is network.decoder.embed_tokens.weight
    # Every tensor is the publisher's: those of the file, and the tied ones.
    loaded, reference = network.upstream.state_dict(), publisher.state_dict()
    for tensors in (state, reference):
        for key, value in tensors.items():
            assert torch.equal(loaded[key], value), key
    assert sorted(loaded) == sorted(reference)


@pytest.mark.parametrize(
    ("dtype", "clean"),
    [
        (torch.float64, 5),
        (torch.float64, 20),
        (torch.bfloat16, 5),
        (torch.bfloat16, 20),
    ],
    ids=[
        "float64-inside-window",
        "float64-beyond-window",
        "bfloat16-inside-window",
        "bfloat16-beyond-window",
    ],
)
def test_the_loaded_logits_are_the_publishers_bit_for_bit(
    tmp_path: Path, clean: int, dtype: torch.dtype
) -> None:
    _, publisher = write_published(tmp_path)
    # Read as written (float32) and cast, as the publisher's model is: the
    # rotary tables are then computed in the same precision on both sides.
    network, _ = _load(tmp_path)
    network = network.to(dtype)
    # transformers' default experts take no float64.
    network.upstream.set_experts_implementation("eager")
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
    published_form: dict[str, Any] = {
        **written,
        "text_config": _as_published_form(written["text_config"]),
    }
    current = DiffusionGemmaConfig(**written).get_text_config()
    legacy = DiffusionGemmaConfig(**published_form).get_text_config()
    assert current.final_logit_softcapping == legacy.final_logit_softcapping == 30.0
    # Only the published form writes these two out.
    left, right = current.to_dict(), legacy.to_dict()
    for options in (left, right):
        options.pop("final_logit_softcapping", None)
        options.pop("dtype")
    assert left == right
    (tmp_path / "config.json").write_text(json.dumps(published_form))
    network, info = _load(tmp_path)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    network = network.to(torch.float64)
    network.upstream.set_experts_implementation("eager")
    publisher = publisher.to(torch.float64)
    tokens = _tokens(2, 20 + C, seed=4)
    _, canvas = _publisher_call(
        publisher, _publisher_cache(publisher), tokens[:, :20], tokens[:, 20:]
    )
    assert torch.equal(_call(network.eval(), tokens, 20)[:, 20:], canvas)


def test_a_stray_and_a_missing_tensor_are_reported(tmp_path: Path) -> None:
    # As for any model of transformers: loaded, with both named in the info.
    state, _ = write_published(tmp_path)
    missing = "model.decoder.layers.0.layer_scalar"
    del state[missing]
    state["model.encoder.vision_towers.weight"] = torch.zeros(2)
    save_file(state, tmp_path / "model.safetensors", metadata={"format": "pt"})
    _, info = _load(tmp_path)
    assert set(info["missing_keys"]) == {missing}
    assert set(info["unexpected_keys"]) == {"model.encoder.vision_towers.weight"}


# -- the configuration -------------------------------------------------------


def test_the_published_configuration_is_read() -> None:
    config = DiffusionGemmaConfig(**PUBLISHED)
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


def test_the_cached_config_is_the_recorded_one() -> None:
    raw = json.loads(_cached("config.json").read_text())
    assert raw == PUBLISHED


def test_the_real_checkpoints_names_and_shapes_fit_the_network() -> None:
    shapes = _real_shapes()
    vision = sorted(name for name in shapes if VISION_PATTERN.search(name))
    assert len(shapes) == 1047
    assert len(vision) == 356
    # Every tensor is one of the network's, with its shape.
    with torch.device("meta"):
        network = DiffusionGemmaForBlockDiffusion(DiffusionGemmaConfig(**PUBLISHED))
    expected = {
        name: tuple(value.shape) for name, value in network.state_dict().items()
    }
    assert {name: expected.get(name) for name in shapes} == shapes
    # What the file does not hold is tied to what it does: the encoder's
    # parameters to the decoder's, the output layer to the input embedding.
    absent = sorted(set(expected) - set(shapes))
    tied = {
        name
        for name, _ in network.named_parameters(remove_duplicate=False)
        if name.startswith("model.encoder.language_model.") or name == "lm_head.weight"
    }
    assert absent == sorted(tied)


# -- the method ---------------------------------------------------------------


def test_the_method_has_the_published_structure() -> None:
    method = diffusion_gemma_method()
    assert to_config(method.process) == to_config(
        UniformDiffusion(LogLinearInterpolatingSchedule(eps=0.0), 262144)
    )
    assert to_config(method.parameterization) == to_config(SoftmaxParameterization())
    # Inference only: no training objective is published with the model.
    assert to_config(method.objective) == to_config(InferenceOnlyObjective())


@pytest.mark.parametrize(
    ("objective", "message"),
    [
        (InferenceOnlyObjective, r"inference only"),
        (D3PMObjective, r"one time per position"),
    ],
)
def test_a_loss_is_refused_before_the_encoder_or_decoder_runs(
    objective: type[Objective], message: str
) -> None:
    upstream = small_diffusion_gemma.upstream()
    method = diffusion_gemma_method(vocab_size=V).swap(objective=objective())
    model = method.bind(DiffusionGemmaWrapper(upstream))
    network = model.network
    assert isinstance(network, DiffusionGemmaWrapper)
    calls: list[str] = []
    network.encoder.register_forward_pre_hook(lambda *_: calls.append("encoder"))
    network.decoder.register_forward_pre_hook(lambda *_: calls.append("decoder"))
    tokens = _tokens(2, 16, seed=9)
    with pytest.raises(ValueError, match=message):
        model(input_ids=tokens, generator=torch.Generator().manual_seed(0))
    assert calls == []
