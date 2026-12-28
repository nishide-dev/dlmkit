"""transformers' own ``DiffusionGemmaForBlockDiffusion``, the class that
DLMKit's class of the same name extends, at a tiny size with random weights, on
the CPU: what the class does when it is built and loaded.

DLMKit's class is tested in ``tests/models/test_diffusion_gemma_model.py``. Its
calls are compared with transformers' in
``tests/methods/test_diffusion_gemma_method.py`` and
``tests/models/ports/test_diffusion_gemma.py``, and with the recorded baseline
in ``tests/baseline/test_weighted_baseline.py``. The helpers that these tests
share with the first are here.
"""

import copy
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from transformers import (
    AutoModel,
    AutoModelForImageTextToText,
    AutoModelForMultimodalLM,
    DynamicCache,
)
from transformers.models.diffusion_gemma import (
    DiffusionGemmaConfig as UpstreamConfig,
)
from transformers.models.diffusion_gemma import (
    DiffusionGemmaForBlockDiffusion,
)
from transformers.models.diffusion_gemma import (
    DiffusionGemmaModel as UpstreamBaseModel,
)
from transformers.models.diffusion_gemma.modeling_diffusion_gemma import (
    DiffusionGemmaEncoderTextLayer,
    DiffusionGemmaPreTrainedModel,
)

from dlmkit.models import DiffusionGemmaForBlockDiffusion as OwnDiffusionGemma
from dlmkit.objectives import D3PMObjective
from tests.models.ports.test_diffusion_gemma_published import PUBLISHED, VISION_PATTERN
from tests.samplers import test_diffusion_gemma_sampler as port_sampler
from tests.support import small_diffusion_gemma as small
from tests.support.bits import assert_same_bits
from tests.support.small_diffusion_gemma import C, V

# Every warning fails these tests.
pytestmark = pytest.mark.filterwarnings("error")

DTYPES = [torch.float64, torch.bfloat16]


@pytest.fixture(autouse=True)
def _one_thread() -> Iterator[None]:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.fixture(autouse=True)
def _own_global_generator() -> Iterator[None]:
    """Restore torch's global CPU generator after each test: transformers'
    ``generate`` draws from it, and the helpers here and in the port's tests
    seed it."""
    with torch.random.fork_rng(devices=[]):
        yield


def _implementations(module: nn.Module) -> tuple[str | None, str | None]:
    """The attention and experts implementations that the encoder and the
    decoder of either class run."""
    encoder = cast(Any, module).model.encoder.language_model.config
    decoder = cast(Any, module).model.decoder.config
    pair = (encoder._attn_implementation, encoder._experts_implementation)
    assert pair == (decoder._attn_implementation, decoder._experts_implementation)
    return pair


def _snapshot(cache: DynamicCache) -> list[tuple[int, Tensor, Tensor]]:
    """Every layer's reported length, keys and values, copied."""
    layers = []
    for layer in cache.layers:
        keys, values = cast(Any, layer).keys, cast(Any, layer).values
        assert keys is not None and values is not None
        length = cast(Any, layer).get_seq_length()
        layers.append((length, keys.clone(), values.clone()))
    return layers


def _assert_unchanged(
    cache: DynamicCache, before: list[tuple[int, Tensor, Tensor]]
) -> None:
    after = _snapshot(cache)
    assert [length for length, _, _ in after] == [length for length, _, _ in before]
    for index, ((_, keys, values), (_, old_keys, old_values)) in enumerate(
        zip(after, before, strict=True)
    ):
        assert_same_bits(keys, old_keys, f"layer {index} keys")
        assert_same_bits(values, old_values, f"layer {index} values")


# -- loading ---------------------------------------------------------------


def _upstream_config(**text: Any) -> UpstreamConfig:
    return UpstreamConfig(
        text_config={**small.TEXT, **text},
        vision_config=dict(small.VISION),
        canvas_length=C,
    )


def _load(
    path: Path, **options: Any
) -> tuple[DiffusionGemmaForBlockDiffusion, dict[str, Any]]:
    """``from_pretrained`` with ``output_loading_info=True``, whose pair
    transformers' annotation (the model alone) does not describe."""
    result = DiffusionGemmaForBlockDiffusion.from_pretrained(
        path, output_loading_info=True, **options
    )
    return cast(tuple[DiffusionGemmaForBlockDiffusion, dict[str, Any]], result)


def _load_own(path: Path, **options: Any) -> tuple[OwnDiffusionGemma, dict[str, Any]]:
    """The same with DLMKit's class."""
    result = OwnDiffusionGemma.from_pretrained(
        path, output_loading_info=True, **options
    )
    return cast(tuple[OwnDiffusionGemma, dict[str, Any]], result)


def _saved_upstream(path: Path) -> DiffusionGemmaForBlockDiffusion:
    """A tiny upstream model, vision included, with distinct values in every
    ``layer_scalar`` buffer (so that a loaded one is told from its
    construction value 1), saved by the upstream class itself."""
    torch.manual_seed(0)
    model = DiffusionGemmaForBlockDiffusion(_upstream_config())
    small.perturb(model, 3)
    with torch.no_grad():
        for index, layer in enumerate(model.model.encoder.language_model.layers):
            cast(Tensor, layer.layer_scalar).fill_(0.25 + index)
        for index, layer in enumerate(model.model.decoder.layers):
            cast(Tensor, layer.layer_scalar).fill_(0.75 + index)
    model.save_pretrained(path)
    return model


def test_the_upstream_class_reads_its_own_checkpoint_with_vision_completely(
    tmp_path: Path,
) -> None:
    """transformers' class reads a checkpoint it saved (the vision tower
    included) with nothing missing, unexpected or mismatched, and every
    stored tensor comes back with its bits."""
    _saved_upstream(tmp_path)
    stored = load_file(tmp_path / "model.safetensors")
    assert any(name.startswith("model.encoder.vision_tower.") for name in stored)
    assert any(name.startswith("model.encoder.embed_vision.") for name in stored)
    loaded, info = _load(tmp_path)
    assert info == {
        "missing_keys": set(),
        "unexpected_keys": set(),
        "mismatched_keys": set(),
        "error_msgs": [],
    }
    state = loaded.state_dict()
    for name, tensor in stored.items():
        assert_same_bits(state[name], tensor, name)


def test_the_auto_classes_for_the_upstream_checkpoint(tmp_path: Path) -> None:
    """``AutoModel`` gives transformers' base model (no output layer);
    ``AutoModelForImageTextToText`` and ``AutoModelForMultimodalLM`` give
    the class with the output layer and ``generate``."""
    _saved_upstream(tmp_path)
    assert type(AutoModel.from_pretrained(tmp_path)) is UpstreamBaseModel
    for auto in (AutoModelForImageTextToText, AutoModelForMultimodalLM):
        assert type(auto.from_pretrained(tmp_path)) is DiffusionGemmaForBlockDiffusion


def test_the_upstream_class_always_builds_a_vision_tower() -> None:
    """transformers' class, built from its configuration, has a vision tower
    whatever the configuration is given: one given no vision configuration
    takes transformers' default one (a 16-layer tower of width 768), and one
    whose vision configuration is set to ``None`` afterwards cannot be
    built."""
    config = UpstreamConfig(text_config=dict(small.TEXT), vision_config=None)
    vision = cast(Any, config.vision_config)
    assert vision is not None
    assert (vision.hidden_size, vision.num_hidden_layers) == (768, 16)
    config.vision_config = None
    with pytest.raises(ValueError, match=r"Unrecognized configuration class"):
        DiffusionGemmaForBlockDiffusion(config)


def test_the_parameters_of_the_vision_part_at_the_published_size() -> None:
    """The number of parameters of transformers' class at the published
    configuration (the port's tests' copy of it), built without storage: the
    vision tower and its projection hold 572,792,112 of 25,823,778,864, each
    tied parameter counted once. A count, not a measurement of memory."""
    with torch.device("meta"):
        model = DiffusionGemmaForBlockDiffusion(
            UpstreamConfig.from_dict(copy.deepcopy(PUBLISHED))
        )
    decoder = dict(model.model.decoder.named_parameters())
    assert model.lm_head.weight is decoder["embed_tokens.weight"]
    for name, parameter in model.model.encoder.language_model.named_parameters():
        assert parameter is decoder[name], name
    counts = {"vision": 0, "text": 0}
    # Each parameter object once, whatever its names.
    for name, parameter in model.named_parameters(remove_duplicate=True):
        part = "vision" if VISION_PATTERN.search(name) else "text"
        counts[part] += parameter.numel()
    assert counts["text"] == sum(value.numel() for value in decoder.values())
    assert counts == {"vision": 572_792_112, "text": 25_250_986_752}


def test_the_ties_hold_after_loading(tmp_path: Path) -> None:
    """After loading, the output layer is the decoder's input embedding and
    every encoder parameter is the decoder's parameter of the same name; the
    ``layer_scalar`` buffers are not tied."""
    _saved_upstream(tmp_path)
    loaded = DiffusionGemmaForBlockDiffusion.from_pretrained(tmp_path)
    assert loaded.lm_head.weight is loaded.model.decoder.embed_tokens.weight
    encoder = loaded.model.encoder.language_model
    decoder = dict(loaded.model.decoder.named_parameters())
    for name, parameter in encoder.named_parameters():
        assert parameter is decoder[name], name
    for mine, theirs in zip(encoder.layers, loaded.model.decoder.layers, strict=True):
        assert mine.layer_scalar is not theirs.layer_scalar


def test_the_encoder_layer_scalar_is_read_from_the_checkpoint(tmp_path: Path) -> None:
    """The encoder's ``layer_scalar`` buffers, stored apart from the
    decoder's, are read from the checkpoint by transformers' class."""
    _saved_upstream(tmp_path)
    loaded = DiffusionGemmaForBlockDiffusion.from_pretrained(tmp_path)
    encoder = [
        float(cast(Tensor, layer.layer_scalar))
        for layer in loaded.model.encoder.language_model.layers
    ]
    decoder = [
        float(cast(Tensor, layer.layer_scalar)) for layer in loaded.model.decoder.layers
    ]
    assert encoder == [0.25, 1.25, 2.25, 3.25]
    assert decoder == [0.75, 1.75, 2.75, 3.75]


def test_upstream_initialisation_does_not_set_the_encoder_layer_scalar(
    tmp_path: Path,
) -> None:
    """transformers' initialisation sets the decoder layers' ``layer_scalar``
    to 1 and leaves the encoder layers' alone. A checkpoint without the encoder's
    buffers reports them missing. The values such a load leaves in them are
    not asserted: no initialisation sets them."""
    torch.manual_seed(0)
    upstream = DiffusionGemmaForBlockDiffusion(_upstream_config())
    layer = upstream.model.encoder.language_model.layers[0]
    assert isinstance(layer, DiffusionGemmaEncoderTextLayer)
    with torch.no_grad():
        cast(Tensor, layer.layer_scalar).fill_(7.0)
    DiffusionGemmaPreTrainedModel._init_weights(upstream, layer)
    assert float(cast(Tensor, layer.layer_scalar)) == 7.0

    _saved_upstream(tmp_path)
    stored = load_file(tmp_path / "model.safetensors")
    dropped = {
        name
        for name in stored
        if name.startswith("model.encoder.language_model.")
        and name.endswith(".layer_scalar")
    }
    assert len(dropped) == len(small.LAYER_TYPES)
    save_file(
        {name: value for name, value in stored.items() if name not in dropped},
        tmp_path / "model.safetensors",
        metadata={"format": "pt"},
    )
    _, info = _load(tmp_path)
    assert info["missing_keys"] == dropped
    assert info["unexpected_keys"] == set() and info["mismatched_keys"] == set()


def test_the_upstream_class_builds_a_bidirectional_encoder() -> None:
    """transformers' class takes a text configuration whose encoder is not
    causal (``use_bidirectional_attention="all"``), which DLMKit's
    class refuses (the cached prefix's keys must not depend on later
    positions)."""
    config = _upstream_config(use_bidirectional_attention="all")
    assert cast(Any, config.text_config).is_causal is False
    DiffusionGemmaForBlockDiffusion(copy.deepcopy(config))
    with pytest.raises(ValueError, match=r"causal encoder"):
        OwnDiffusionGemma(config)


@pytest.mark.parametrize("experts", ["eager", "grouped_mm"])
def test_the_upstream_class_takes_the_experts_implementations(experts: str) -> None:
    """transformers' class sets either experts implementation on its encoder
    and decoder."""
    upstream = DiffusionGemmaForBlockDiffusion(_upstream_config())
    upstream.set_experts_implementation(experts)
    assert _implementations(upstream)[1] == experts


# -- helpers for the tests of DLMKit's class -----------------------------------


def _assert_unchanged_pair(
    one: list[tuple[int, Tensor, Tensor]], other: list[tuple[int, Tensor, Tensor]]
) -> None:
    assert [length for length, _, _ in one] == [length for length, _, _ in other]
    for index, ((_, keys, values), (_, other_keys, other_values)) in enumerate(
        zip(one, other, strict=True)
    ):
        assert_same_bits(keys, other_keys, f"layer {index} keys")
        assert_same_bits(values, other_values, f"layer {index} values")


def _conditions(dtype: torch.dtype) -> dict[str, Tensor]:
    """``self_condition`` for two rows of ``5 + C`` positions: no estimate
    (all ``-inf``), one in every row, one in the second row only."""
    estimate = torch.randn(2, 5 + C, V, generator=torch.Generator().manual_seed(5)).to(
        dtype
    )
    none = torch.full_like(estimate, float("-inf"))
    mixed = estimate.clone()
    mixed[0, 5:] = float("-inf")
    return {"none": none, "every": estimate, "mixed": mixed}


def test_an_objective_whose_state_the_network_refuses_gives_no_loss() -> None:
    """D3PM's state has one time per row, which the network's form check
    refuses when the loss is computed."""
    bound = small.bound()
    bound = bound.method.swap(objective=D3PMObjective()).bind(bound.model)
    tokens = small.tokens(2, 5 + C, seed=35)
    with pytest.raises(ValueError, match=r"one time per position"):
        bound(input_ids=tokens, generator=torch.Generator().manual_seed(0))


def _generate(upstream: DiffusionGemmaForBlockDiffusion, prompt: Tensor) -> Tensor:
    torch.manual_seed(40)
    out = upstream.generate(
        prompt,
        max_new_tokens=2 * C,
        max_denoising_steps=4,
        eos_token_id=port_sampler.NO_EOS,
        pad_token_id=None,
    )
    return cast(Any, out).sequences


def _attributes(module: nn.Module) -> dict[str, dict[str, Any]]:
    """The attributes of every submodule, by name (the hooks, parameters and
    buffers of each as copies of their dictionaries)."""
    return {
        name: {
            key: dict(value) if isinstance(value, dict) else value
            for key, value in vars(child).items()
        }
        for name, child in module.named_modules()
    }


def _same_objects(one: Any, other: Any) -> bool:
    if isinstance(one, dict) and isinstance(other, dict):
        return one.keys() == other.keys() and all(
            _same_objects(value, other[key]) for key, value in one.items()
        )
    return one is other
