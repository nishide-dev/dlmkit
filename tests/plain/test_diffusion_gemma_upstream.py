"""transformers' own ``DiffusionGemmaForBlockDiffusion`` under a module that
gives it DLMKit's network call, at a tiny size with random weights, on the
CPU.

The module :class:`_Routed` holds the upstream object as its only child and
runs the composed DiffusionGemma network's routing (its ``forward``,
``new_cache``, cache check and output path) on the upstream submodules
(``model.encoder.language_model``, ``model.decoder``, ``lm_head``). The
tests state what transformers' class does when it is loaded, and which
properties of the composed network hold when its routing runs on that class:
one accepted state, ``-inf`` rows for no self-conditioning estimate,
transformers' own cache from ``new_cache()``, no cut-back past the window,
outputs at every position.

Two kinds of comparison. Against the composed network, both sides run the
same routing code on separate modules and caches: equality shows that the
routing works on the upstream submodules, not that the routing is right.
Against transformers' generation calls (``_publisher_call`` of the port's
tests), transformers' ``generate``, a recorded result or a value written in
the test, the other side does not use that code. Each test says which it
makes.

Both sides of every comparison run the same attention and experts
implementations, named in each test: the port's tests' pair (SDPA attention,
eager experts, which take float64) unless a test says otherwise, and
transformers' defaults (SDPA and its default experts implementation) for the
procedures of the baseline's DiffusionGemma cases. Logits and cached keys
and values are compared bit for bit (``tests/support/bits.py``), for these
configurations and seeds, with one intra-op thread.
"""

import copy
import inspect
from collections.abc import Callable, Iterator
from pathlib import Path
from types import MappingProxyType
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

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods.method import BoundMethod, DiffusionMethod
from dlmkit.models import DiffusionGemmaModel, DiffusionLanguageModel
from dlmkit.models._network import NetworkOutput
from dlmkit.models._prefix_cache import layer_lengths
from dlmkit.models.diffusion_gemma.modeling_diffusion_gemma import _EncoderTextModel
from dlmkit.objectives import D3PMObjective
from dlmkit.parameterizations import SoftmaxParameterization
from dlmkit.processes import UniformDiffusion
from dlmkit.registry import to_config
from dlmkit.samplers import DiffusionGemmaSampler
from dlmkit.schedules import LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState
from tests.models.ports import test_diffusion_gemma as port
from tests.models.ports.test_diffusion_gemma_published import PUBLISHED, VISION_PATTERN
from tests.plain.baseline import cases, record
from tests.plain.test_transformer_mdlm import _compare_with_baseline
from tests.samplers import test_diffusion_gemma_sampler as port_sampler
from tests.support.bits import assert_same_bits

# Every warning fails these tests.
pytestmark = pytest.mark.filterwarnings("error")

V, W, C = port.V, port.W, port.C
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


class _Routed(nn.Module):
    """transformers' ``DiffusionGemmaForBlockDiffusion`` as the only child
    (``upstream``) of a module with the composed network's
    declarations, ``new_cache()`` and network call, the call being the
    composed network's own ``forward`` run on the upstream submodules. It
    holds no tensor of its own."""

    reads_tokens = True
    reads_time = True
    state_type = DiffusionState
    state_inputs = MappingProxyType({})
    cache_layer_types = DiffusionGemmaModel.cache_layer_types

    def __init__(self, upstream: DiffusionGemmaForBlockDiffusion) -> None:
        super().__init__()
        self.upstream = upstream

    # What the composed routing reads from its network, on the upstream
    # object.
    @property
    def encoder(self) -> nn.Module:
        return self.upstream.model.encoder.language_model

    @property
    def decoder(self) -> nn.Module:
        return self.upstream.model.decoder

    @property
    def lm_head(self) -> nn.Module:
        return self.upstream.lm_head

    @property
    def config(self) -> UpstreamConfig:
        return self.upstream.config

    @property
    def dtype(self) -> torch.dtype:
        return self.upstream.dtype

    @property
    def vocab_size(self) -> int:
        return int(cast(Any, self.upstream.config.text_config).vocab_size)

    def get_input_embeddings(self) -> nn.Module:
        """The decoder's token embedding, as the composed network gives it
        (the sampler reads the dtype of the estimate it feeds back)."""
        return self.upstream.model.decoder.embed_tokens

    # The composed network's own code, run on this object: it reads only
    # what this class gives (the submodules, the configuration, the dtype
    # and the methods below).
    def _composed(self) -> DiffusionGemmaModel:
        return cast(DiffusionGemmaModel, self)

    @property
    def capabilities(self) -> tuple[str, ...]:
        getter = DiffusionGemmaModel.capabilities.fget
        assert getter is not None
        return getter(self._composed())

    def new_cache(self) -> DynamicCache:
        return DiffusionGemmaModel.new_cache(self._composed())

    def forward(self, *args: Any, **kwargs: Any) -> NetworkOutput:
        return DiffusionGemmaModel.forward(self._composed(), *args, **kwargs)

    def _check_cache_form(self, cache: DynamicCache) -> None:
        DiffusionGemmaModel._check_cache_form(self._composed(), cache)

    def _logits(self, hidden: Tensor) -> Tensor:
        return DiffusionGemmaModel._logits(self._composed(), hidden)


def _routed(
    network: DiffusionGemmaModel,
) -> tuple[DiffusionGemmaForBlockDiffusion, _Routed]:
    """transformers' model with the composed network's weights (the
    composed format's renaming in reverse; the vision tower keeps random
    weights) and the wrapper around it, with the network's attention and
    experts implementations."""
    upstream = port._publisher(network)
    attention = network.config._attn_implementation
    experts = network.config._experts_implementation
    upstream.set_attn_implementation(attention)
    upstream.set_experts_implementation(experts)
    return upstream, _Routed(upstream)


def _implementations(module: nn.Module) -> tuple[str | None, str | None]:
    """The attention and experts implementations that the encoder and the
    decoder of a composed network or of the wrapper run."""
    encoder = cast(Any, module).encoder.config
    decoder = cast(Any, module).decoder.config
    pair = (encoder._attn_implementation, encoder._experts_implementation)
    assert pair == (decoder._attn_implementation, decoder._experts_implementation)
    return pair


def _direct(
    network: nn.Module,
    tokens: Tensor,
    clean: int,
    *,
    cache: DynamicCache | None = None,
    self_condition: Tensor | None = None,
) -> Tensor:
    """A direct network call on a state of the accepted form (the rows and
    columns after the cache)."""
    batch, length = tokens.shape
    past = 0 if cache is None else cache.get_seq_length()
    options: dict[str, Any] = {}
    if cache is not None:
        options["cache"] = cache
    if self_condition is not None:
        options["self_condition"] = self_condition[:, past:]
    with torch.no_grad():
        return network(
            input_ids=tokens[:, past:],
            timestep=port._time(clean, length, batch)[:, past:],
            attention_mask=port._structure(clean, length).expand(
                batch, 1, length, length
            )[:, :, past:, :],
            position_ids=torch.arange(length)[None, past:],
            **options,
        ).logits


def _method(vocab_size: int = V) -> DiffusionMethod:
    """The composed preset's components (uniform diffusion, the softmax
    parameterization, the D3PM objective) as a method."""
    return DiffusionMethod(
        UniformDiffusion(LogLinearInterpolatingSchedule(eps=0.0), vocab_size),
        SoftmaxParameterization(),
        D3PMObjective(),
    )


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
        text_config={**port.TEXT, **text},
        vision_config=dict(port.VISION),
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


def _saved_upstream(path: Path) -> DiffusionGemmaForBlockDiffusion:
    """A tiny upstream model, vision included, with distinct values in every
    ``layer_scalar`` buffer (so that a loaded one is told from its
    construction value 1), saved by the upstream class itself."""
    torch.manual_seed(0)
    model = DiffusionGemmaForBlockDiffusion(_upstream_config())
    port._perturb(model, 3)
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
    config = UpstreamConfig(text_config=dict(port.TEXT), vision_config=None)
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
    every encoder parameter is the decoder's parameter of the same name (the
    composed network's ties); the ``layer_scalar`` buffers are not tied."""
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
    to 1 and leaves the encoder layers' alone, which the composed network's
    encoder subclass sets to 1 too. A checkpoint without the encoder's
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
    composed = port._network()
    assert isinstance(composed.encoder, _EncoderTextModel)
    mine = composed.encoder.layers[0]
    with torch.no_grad():
        cast(Tensor, mine.layer_scalar).fill_(7.0)
    composed.encoder._init_weights(mine)
    assert float(cast(Tensor, mine.layer_scalar)) == 1.0

    _saved_upstream(tmp_path)
    stored = load_file(tmp_path / "model.safetensors")
    dropped = {
        name
        for name in stored
        if name.startswith("model.encoder.language_model.")
        and name.endswith(".layer_scalar")
    }
    assert len(dropped) == len(port.LAYER_TYPES)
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
    causal (``use_bidirectional_attention="all"``), which the composed
    configuration refuses (the cached prefix's keys must not depend on later
    positions). ``_Routed`` does not refuse it."""
    config = _upstream_config(use_bidirectional_attention="all")
    assert cast(Any, config.text_config).is_causal is False
    DiffusionGemmaForBlockDiffusion(config)
    with pytest.raises(ValueError, match=r"causal encoder"):
        port._config(use_bidirectional_attention="all")


@pytest.mark.parametrize("experts", ["eager", "grouped_mm"])
def test_the_upstream_class_takes_the_experts_implementations(experts: str) -> None:
    """transformers' class sets either experts implementation on its encoder
    and decoder (the composed network needs an override of transformers'
    check of the source for its encoder subclass)."""
    upstream = DiffusionGemmaForBlockDiffusion(_upstream_config())
    upstream.set_experts_implementation(experts)
    routed = _Routed(upstream)
    assert _implementations(routed)[1] == experts


# -- routing: the wrapper against the composed network ---------------------


@pytest.mark.parametrize("clean", [5, 13, 20], ids=["inside", "long-prefix", "beyond"])
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_the_first_canvas_is_the_composed_networks_bit_for_bit(
    clean: int, dtype: torch.dtype
) -> None:
    """Against transformers' generation calls and the composed network. The
    first canvas (the prefix inside the window of 8, beyond it, and a
    long first prefix): the wrapper's logits at every position (the clean
    ones are ``lm_head`` of the encoder's last hidden state through the soft
    cap in float32) are the composed network's, and the canvas ones are
    transformers' model's. SDPA attention and eager experts on both sides."""
    network = port._network(dtype)
    upstream, routed = _routed(network)
    assert _implementations(routed) == _implementations(network) == ("sdpa", "eager")
    tokens = port._tokens(2, clean + C, seed=1)
    ours = _direct(routed, tokens, clean)
    assert ours.dtype == torch.float32 and ours.shape == (2, clean + C, V)
    assert_same_bits(ours, _direct(network, tokens, clean), "every position")
    encoder, canvas = port._publisher_call(
        upstream, port._publisher_cache(upstream), tokens[:, :clean], tokens[:, clean:]
    )
    assert_same_bits(ours[:, clean:], canvas, "canvas")
    assert_same_bits(ours[:, :clean], encoder, "clean positions")


@pytest.mark.parametrize("prompt", [5, 20], ids=["inside", "beyond"])
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_a_second_canvas_is_the_composed_networks_bit_for_bit(
    prompt: int, dtype: torch.dtype
) -> None:
    """The second canvas, on the cache of ``new_cache()``: the first canvas
    written after the prompt, the next read (past the window). The logits
    and the cached keys and values are the composed network's, and those of
    transformers' generation calls."""
    network = port._network(dtype)
    upstream, routed = _routed(network)
    tokens = port._tokens(2, prompt + 2 * C, seed=2)
    first, second = tokens[:, : prompt + C], prompt + C
    results = []
    caches = []
    for module in (routed, network):
        cache = cast(DynamicCache, cast(Any, module).new_cache())
        _direct(module, first, prompt, cache=cache)
        results.append(_direct(module, tokens, second, cache=cache))
        caches.append(_snapshot(cache))
    assert_same_bits(results[0], results[1], "second canvas")
    _assert_unchanged_pair(caches[0], caches[1])
    reference = port._publisher_cache(upstream)
    port._publisher_call(upstream, reference, first[:, :prompt], first[:, prompt:])
    encoder, canvas = port._publisher_call(
        upstream, reference, tokens[:, prompt:second], tokens[:, second:]
    )
    assert_same_bits(results[0][:, :C], encoder, "clean positions")
    assert_same_bits(results[0][:, C:], canvas, "canvas")
    _assert_unchanged_pair(caches[0], _snapshot(reference))


def test_only_the_encoder_writes_and_only_the_clean_positions() -> None:
    """Asserted against the lengths themselves: a call appends its new clean
    positions, never the canvas; the decoder changes nothing in the cache it
    reads; every layer reports the clean prefix, of which a full layer keeps
    every key and a sliding layer the last ``sliding_window - 1``."""
    _, routed = _routed(port._network())
    tokens = port._tokens(2, 5 + 3 * C, seed=36)
    cache = routed.new_cache()
    seen: list[list[tuple[int, Tensor, Tensor]]] = []
    handles = [
        routed.decoder.register_forward_pre_hook(
            lambda *_: seen.append(_snapshot(cache))
        ),
        routed.decoder.register_forward_hook(lambda *_: seen.append(_snapshot(cache))),
    ]
    earlier: list[tuple[int, Tensor, Tensor]] | None = None
    for clean in (5, 5 + C, 5 + 2 * C):
        seen.clear()
        _direct(routed, tokens[:, : clean + C], clean, cache=cache)
        before_decoder, after_decoder = seen
        _assert_unchanged_pair(before_decoder, after_decoder)
        _assert_unchanged(cache, after_decoder)
        for index, (kind, (length, keys, values)) in enumerate(
            zip(port.LAYER_TYPES, after_decoder, strict=True)
        ):
            full = kind == "full_attention"
            assert length == clean
            kept = clean if full else min(clean, W - 1)
            assert keys.shape[2] == values.shape[2] == kept
            if full and earlier is not None:
                past, old_keys, old_values = earlier[index]
                assert_same_bits(keys[:, :, :past], old_keys, f"layer {index} keys")
                assert_same_bits(values[:, :, :past], old_values, f"layer {index}")
        earlier = after_decoder
    for handle in handles:
        handle.remove()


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


@pytest.mark.parametrize("form", ["none", "every", "mixed"])
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_the_self_conditioning_forms_are_the_composed_networks(
    form: str, dtype: torch.dtype
) -> None:
    """The three forms of ``self_condition`` (no estimate as ``-inf`` rows,
    an estimate in every row, a batch that mixes them). What the upstream
    decoder gets is asserted against the forms written here: no logits and
    no mask for no estimate, the logits without a mask for every row, the
    logits with the rows without an estimate set to 0 and transformers'
    per-row mask for a mixed batch. The logits are those of transformers'
    generation calls given those arguments, and the composed network's."""
    network = port._network(dtype)
    upstream, routed = _routed(network)
    tokens = port._tokens(2, 5 + C, seed=3)
    condition = _conditions(dtype)[form]
    composed = _direct(network, tokens, 5, self_condition=condition)
    expected: dict[str, Tensor | None] = {
        "self_conditioning_logits": None,
        "self_conditioning_mask": None,
    }
    if form != "none":
        logits = condition[:, 5:].clone()
        if form == "mixed":
            logits[0] = 0.0
            expected["self_conditioning_mask"] = torch.tensor([False, True])
        expected["self_conditioning_logits"] = logits
    _, canvas = port._publisher_call(
        upstream,
        port._publisher_cache(upstream),
        tokens[:, :5],
        tokens[:, 5:],
        **{name: value for name, value in expected.items() if value is not None},
    )
    calls = port._decoder_arguments(cast(DiffusionGemmaModel, routed))
    ours = _direct(routed, tokens, 5, self_condition=condition)
    (arguments,) = calls
    for name, value in expected.items():
        if value is None:
            assert arguments[name] is None, name
        else:
            assert_same_bits(arguments[name], value, name)
    assert_same_bits(ours[:, 5:], canvas, f"{form}: generation's call")
    assert_same_bits(ours, composed, f"{form}: composed")


def _routed_model(
    dtype: torch.dtype, **text: Any
) -> tuple[DiffusionLanguageModel, DiffusionGemmaForBlockDiffusion, BoundMethod]:
    """The port's composed model, transformers' model with its network's
    weights and the bound wrapper around it."""
    model = port._model(dtype, **text)
    network = cast(DiffusionGemmaModel, model.network)
    upstream, routed = _routed(network)
    return model, upstream, _method().bind(routed)


@pytest.mark.parametrize("attention", ["sdpa", "eager"])
@pytest.mark.parametrize(("dtype", "experts"), port.IMPLEMENTATIONS)
@pytest.mark.parametrize(
    ("prompt", "canvas"),
    [(3, 6), (20, 6), (12, 12)],
    ids=["grows-past-window", "canvas-shorter", "canvas-longer"],
)
def test_canvases_through_predict_are_the_composed_models(
    prompt: int, canvas: int, dtype: torch.dtype, experts: str, attention: str
) -> None:
    """Three canvases through the bound wrapper's ``predict`` with the
    wrapper's cache, each committing its clean prefix and the second read
    with a self-conditioning estimate, against the composed model with the
    same weights and transformers' generation calls: bit for bit at every
    position. Both sides run the attention and experts implementations
    named in the parameters."""
    model, upstream, bound = _routed_model(dtype)
    network = cast(DiffusionGemmaModel, model.network)
    for module in (network, upstream):
        module.set_experts_implementation(experts)
        module.set_attn_implementation(attention)
    assert (
        _implementations(bound.network)
        == _implementations(network)
        == (
            attention,
            experts,
        )
    )
    tokens = port._tokens(2, prompt + 3 * canvas, seed=21)
    ours, theirs = cast(_Routed, bound.network).new_cache(), network.new_cache()
    reference = port._publisher_cache(upstream)
    for index in range(3):
        clean = prompt + index * canvas
        end = clean + canvas
        past = reference.get_seq_length()
        options: dict[str, Any] = {}
        condition = None
        if index == 1:
            estimate = torch.randn(
                2, canvas, V, generator=torch.Generator().manual_seed(22)
            ).to(dtype)
            options["self_conditioning_logits"] = estimate
            condition = torch.full((2, end, V), float("-inf"), dtype=dtype)
            condition[:, clean:] = estimate
        encoder, canvas_logits = port._publisher_call(
            upstream, reference, tokens[:, past:clean], tokens[:, clean:end], **options
        )
        state = port._state(tokens[:, :end], clean, condition)
        with torch.no_grad():
            mine = bound.predict(state, cache=ours, commit_until=clean)
            composed = model.predict(state, cache=theirs, commit_until=clean)
        assert mine.logits is not None and composed.logits is not None
        assert_same_bits(mine.logits, composed.logits, f"canvas {index}")
        written = clean - past
        assert_same_bits(mine.logits[:, :written], encoder, f"clean {index}")
        assert_same_bits(mine.logits[:, written:], canvas_logits, f"canvas {index}")
        assert layer_lengths(ours) == [clean] * len(port.LAYER_TYPES)


@pytest.mark.parametrize("prompt", [5, 13], ids=["inside", "beyond"])
def test_a_read_only_call_leaves_the_cache_unchanged(prompt: int) -> None:
    """A call through the bound wrapper with the cache, no new clean
    position and no ``commit_until`` (the reads of the sampler's later steps, with an
    estimate) leaves every layer's length, keys and values bit for bit as
    they were, inside the window and past it, and predicts as the composed
    model."""
    model, _, bound = _routed_model(torch.float64)
    network = cast(DiffusionGemmaModel, model.network)
    tokens = port._tokens(2, prompt + C, seed=30)
    estimate = torch.randn(
        2, prompt + C, V, generator=torch.Generator().manual_seed(31)
    ).to(torch.float64)
    ours, theirs = cast(_Routed, bound.network).new_cache(), network.new_cache()
    with torch.no_grad():
        bound.predict(port._state(tokens, prompt), cache=ours, commit_until=prompt)
        model.predict(port._state(tokens, prompt), cache=theirs, commit_until=prompt)
        before = _snapshot(ours)
        for _ in range(2):
            mine = bound.predict(port._state(tokens, prompt, estimate), cache=ours)
            composed = model.predict(
                port._state(tokens, prompt, estimate), cache=theirs
            )
            _assert_unchanged(ours, before)
            assert mine.logits is not None and composed.logits is not None
            assert_same_bits(mine.logits, composed.logits, "read")
    _assert_unchanged_pair(_snapshot(ours), _snapshot(theirs))


@pytest.mark.parametrize(("dtype", "experts"), port.IMPLEMENTATIONS)
@pytest.mark.parametrize("prompt", [5, 13], ids=["inside", "beyond"])
def test_uncached_predictions_are_the_composed_models(
    prompt: int, dtype: torch.dtype, experts: str
) -> None:
    """Without a cache, the bound wrapper's prediction (logits and the
    parameterization's log-probabilities) is the composed model's."""
    model, upstream, bound = _routed_model(dtype)
    for module in (cast(DiffusionGemmaModel, model.network), upstream):
        module.set_experts_implementation(experts)
    tokens = port._tokens(2, prompt + C, seed=32)
    with torch.no_grad():
        mine = bound.predict(port._state(tokens, prompt))
        composed = model.predict(port._state(tokens, prompt))
    for field in ("logits", "log_probs"):
        assert_same_bits(getattr(mine, field), getattr(composed, field), field)


def _failing(module: nn.Module) -> None:
    def fail(*_: Any, **__: Any) -> Any:
        raise RuntimeError("the decoder failed")

    module.forward = fail


def test_the_commit_rules_hold_through_the_bound_wrapper() -> None:
    """The composed network's cache rules through the bound wrapper:
    committing the canvas (never written) is refused and the cache is back
    as it was; a failure after writing below the window is cut back; one
    past the window raises with the note to discard the cache."""
    _, _, bound = _routed_model(torch.float64)
    routed = cast(_Routed, bound.network)
    tokens = port._tokens(2, 13 + C, seed=33)
    with torch.no_grad():
        cache = routed.new_cache()
        bound.predict(port._state(tokens[:, : 6 + C], 6), cache=cache, commit_until=6)
        before = _snapshot(cache)
        with pytest.raises(ValueError, match=r"fewer than the commit point"):
            bound.predict(
                port._state(tokens[:, : 6 + C], 6), cache=cache, commit_until=6 + C
            )
        _assert_unchanged(cache, before)

        below = routed.new_cache()
        bound.predict(port._state(tokens[:, : 3 + C], 3), cache=below, commit_until=3)
        kept = _snapshot(below)
        decoder = routed.decoder
        original = decoder.forward
        _failing(decoder)
        try:
            with pytest.raises(RuntimeError, match=r"the decoder failed"):
                bound.predict(
                    port._state(tokens[:, : 7 + C], 7), cache=below, commit_until=7
                )
            _assert_unchanged(below, kept)
            with pytest.raises(RuntimeError, match=r"the decoder failed") as raised:
                bound.predict(port._state(tokens, 13), cache=below, commit_until=13)
            assert any("discard it" in note for note in raised.value.__notes__)
        finally:
            decoder.forward = original


@pytest.mark.parametrize(
    ("clean", "commit"),
    [(7, 3), (7, None), (13, 6), (13, None)],
    ids=["below-window", "below-window-none", "past-window", "past-window-none"],
)
def test_writes_that_are_not_committed(clean: int, commit: int | None) -> None:
    """A call through the bound wrapper that writes clean positions and
    commits fewer of them (none without ``commit_until``). Below the window
    the rest is cut back. Once the sliding layers report the window or more,
    transformers' ``crop`` refuses: ``predict`` raises its ``RuntimeError``
    with the note to discard the cache, which is left as written."""
    _, _, bound = _routed_model(torch.float64)
    cache = cast(_Routed, bound.network).new_cache()
    state = port._state(port._tokens(2, clean + C, seed=37), clean)
    layers = len(port.LAYER_TYPES)
    with torch.no_grad():
        if clean < W:
            bound.predict(state, cache=cache, commit_until=commit)
            assert layer_lengths(cache) == [commit or 0] * layers
            return
        with pytest.raises(RuntimeError, match=r"crop") as raised:
            bound.predict(state, cache=cache, commit_until=commit)
    assert any("discard it" in note for note in raised.value.__notes__)
    assert layer_lengths(cache) == [clean] * layers


def test_a_cache_of_another_form_and_another_state_are_refused() -> None:
    """The bound wrapper refuses what the composed model refuses: a plain
    ``DynamicCache()``, a time per row, and (with a rotary embedding other
    than the published ones) any cache."""
    _, _, bound = _routed_model(torch.float64)
    tokens = port._tokens(2, 5 + C, seed=34)
    with torch.no_grad():
        with pytest.raises(ValueError, match=r"new_cache"):
            bound.predict(port._state(tokens, 5), cache=DynamicCache(), commit_until=5)
        with pytest.raises(ValueError, match=r"one time per position"):
            bound.predict(DiffusionState(x=tokens, t=torch.full((2,), 0.5)))
    _, _, other = _routed_model(torch.float64, rope_parameters=port.OTHER_ROPE)
    assert "prefix_cache" not in cast(_Routed, other.network).capabilities
    with torch.no_grad(), pytest.raises(IncompatibleComponentsError):
        other.predict(
            port._state(tokens, 5), cache=cast(_Routed, other.network).new_cache()
        )


@pytest.fixture
def watched() -> Iterator[tuple[_Routed, list[str]]]:
    """A wrapper whose upstream encoder and decoder record their calls."""
    _, routed = _routed(port._network())
    calls: list[str] = []
    handles = [
        routed.encoder.register_forward_pre_hook(lambda *_: calls.append("encoder")),
        routed.decoder.register_forward_pre_hook(lambda *_: calls.append("decoder")),
    ]
    yield routed, calls
    for handle in handles:
        handle.remove()


@pytest.mark.parametrize("name", list(port.REFUSALS))
def test_a_state_of_another_form_is_refused_before_any_computation(
    watched: tuple[_Routed, list[str]], name: str
) -> None:
    """Each state the composed network refuses before computing anything,
    the wrapper refuses before the upstream encoder or decoder runs."""
    routed, calls = watched
    match, inputs = port.REFUSALS[name]
    arguments: dict[str, Any] = {
        "input_ids": port._tokens(2, port.L, seed=13),
        "timestep": port._time(5, port.L),
        "attention_mask": port._structure(5, port.L).expand(2, 1, port.L, port.L),
        "position_ids": torch.arange(port.L)[None],
        **inputs(),
    }
    with torch.no_grad(), pytest.raises(ValueError, match=match):
        routed(**arguments)
    assert calls == []


@pytest.mark.parametrize("form", port.OTHER_FORMS)
def test_a_cache_of_another_form_is_refused_before_any_computation(
    watched: tuple[_Routed, list[str]], form: str
) -> None:
    """Each cache form the composed network refuses (a plain
    ``DynamicCache()``, plain layers, another window, another order, a layer
    fewer, a layer recording its past), the wrapper refuses before the
    upstream encoder or decoder runs, writing nothing."""
    routed, calls = watched
    cache = port._other_caches()[form]
    tokens = port._tokens(2, 5 + C, seed=24)
    with pytest.raises(ValueError, match=r"new_cache"):
        _direct(routed, tokens, 5, cache=cache)
    assert calls == []
    assert layer_lengths(cache) == [0] * len(cache.layers)


def test_the_loss_is_refused_as_by_the_composed_model() -> None:
    """The bound wrapper's training loss with the composed preset's
    objective is refused by the network's form check, as the composed
    model's is (the objective's state has one time per row)."""
    model, _, bound = _routed_model(torch.float64)
    tokens = port._tokens(2, 5 + C, seed=35)
    with pytest.raises(ValueError, match=r"one time per position"):
        model(input_ids=tokens, generator=torch.Generator().manual_seed(0))
    with pytest.raises(ValueError, match=r"one time per position"):
        bound(input_ids=tokens, generator=torch.Generator().manual_seed(0))


def test_the_declarations_are_the_composed_networks() -> None:
    """The wrapper's declarations equal the composed network's, its
    ``new_cache()`` is transformers' cache from the configuration (as
    transformers' generation builds it), and binding accepts it with the
    composed preset's components."""
    network = port._network()
    upstream, routed = _routed(network)
    for name in ("capabilities", "cache_layer_types", "vocab_size", "reads_tokens"):
        assert getattr(routed, name) == getattr(network, name), name
    assert routed.state_type is network.state_type
    assert dict(routed.state_inputs) == dict(network.state_inputs)
    built = routed.new_cache()
    assert [type(layer) for layer in built.layers] == [
        type(layer) for layer in port._publisher_cache(upstream).layers
    ]
    assert isinstance(_method().bind(routed), BoundMethod)


# -- the upstream object under the wrapper ----------------------------------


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


def test_wrapping_and_binding_leave_upstream_generate_untouched() -> None:
    """After wrapping, binding, one cached prediction and one sampling run
    through the bound wrapper, the upstream object has the same class
    ``forward`` (which its ``generate`` calls as the decoder's forward) and
    signature; every submodule has the same attributes, hooks, parameters
    and buffers, as the same objects, and the same mode; every parameter and
    buffer has the same bits; the model's and the generation's configuration
    have the same values; and ``generate`` gives the same tokens for one
    seed."""
    network = port._network()
    upstream = port._publisher(network)
    prompt = port._tokens(2, 5, seed=41)
    before = _generate(upstream, prompt)
    attributes = _attributes(upstream)
    modules = dict(upstream.named_modules())
    tensors = {
        name: tensor.detach().clone()
        for name, tensor in (*upstream.named_parameters(), *upstream.named_buffers())
    }
    settings = copy.deepcopy(
        (upstream.config.to_dict(), cast(Any, upstream.generation_config).to_dict())
    )
    signature = inspect.signature(upstream.forward)
    bound = _method().bind(_Routed(upstream))
    tokens = port._tokens(2, 5 + C, seed=42)
    with torch.no_grad():
        bound.predict(
            port._state(tokens, 5),
            cache=cast(_Routed, bound.network).new_cache(),
            commit_until=5,
        )
    DiffusionGemmaSampler(3, canvas_length=C, eos_token_id=None).sample(
        bound,
        prompt_ids=prompt,
        seq_len=5 + 2 * C,
        generator=torch.Generator().manual_seed(1),
    )
    assert "forward" not in vars(upstream)
    assert type(upstream).forward is DiffusionGemmaForBlockDiffusion.forward
    assert inspect.signature(upstream.forward) == signature
    assert dict(upstream.named_modules()) == modules
    assert _same_objects(_attributes(upstream), attributes)
    assert not any(module.training for module in upstream.modules())
    after = dict((*upstream.named_parameters(), *upstream.named_buffers()))
    assert after.keys() == tensors.keys()
    for name, tensor in tensors.items():
        assert_same_bits(after[name].detach(), tensor, name)
    assert settings == (
        upstream.config.to_dict(),
        cast(Any, upstream.generation_config).to_dict(),
    )
    assert torch.equal(_generate(upstream, prompt), before)


@pytest.mark.parametrize("prompt", [5, 13], ids=["inside", "beyond"])
def test_the_sampler_on_the_bound_wrapper_is_upstream_generate(prompt: int) -> None:
    """``DiffusionGemmaSampler`` on the bound wrapper gives transformers'
    ``generate``'s tokens and number of decoder calls, over three canvases
    with the cache (float64, SDPA attention, eager experts on both)."""
    torch.manual_seed(0)
    model = port._model()
    network = cast(DiffusionGemmaModel, model.network)
    upstream, routed = _routed(network)
    bound = _method().bind(routed)
    options = port_sampler._options(6)
    prompt_ids = port._tokens(2, prompt, seed=12)
    expected, calls, _ = port_sampler._routine(upstream, prompt_ids, 3, 4, options)
    output = DiffusionGemmaSampler(**options).sample(
        bound,
        prompt_ids=prompt_ids,
        seq_len=prompt + 3 * C,
        generator=torch.Generator().manual_seed(4),
    )
    assert torch.equal(output.tokens, expected)
    assert output.nfe == calls


def test_the_wrapper_owns_no_saved_state(tmp_path: Path) -> None:
    """The wrapper's ``state_dict`` is the upstream object's under
    ``upstream.``, the same tensors; saving the upstream object after
    binding and predicting writes the same tensors as before, which the
    upstream class reads back completely and a new wrapper predicts with
    bit for bit."""
    network = port._network(torch.float32)
    upstream, routed = _routed(network)
    mine = routed.state_dict(keep_vars=True)
    theirs = upstream.state_dict(keep_vars=True)
    assert mine.keys() == {f"upstream.{name}" for name in theirs}
    assert all(mine[f"upstream.{name}"] is value for name, value in theirs.items())
    upstream.save_pretrained(tmp_path / "before")
    bound = _method().bind(routed)
    tokens = port._tokens(2, 13 + C, seed=43)
    with torch.no_grad():
        expected = bound.predict(port._state(tokens, 13)).logits
    upstream.save_pretrained(tmp_path / "after")
    saved = load_file(tmp_path / "after" / "model.safetensors")
    for name, tensor in load_file(tmp_path / "before" / "model.safetensors").items():
        assert_same_bits(saved[name], tensor, name)
    loaded, info = _load(tmp_path / "after", experts_implementation="eager")
    assert not any(
        info[key] for key in ("missing_keys", "unexpected_keys", "mismatched_keys")
    )
    again = _method().bind(_Routed(loaded.eval()))
    with torch.no_grad():
        logits = again.predict(port._state(tokens, 13)).logits
    assert logits is not None and expected is not None
    assert_same_bits(logits, expected, "reloaded")


# -- the baseline's DiffusionGemma cases, with transformers' defaults --------


def _baseline_pair(seed: int) -> tuple[DiffusionLanguageModel, BoundMethod]:
    """The baseline case's composed model (transformers' default attention
    and experts implementations) and the bound wrapper around transformers'
    model with its network's weights and the same implementations."""
    model = cases.diffusion_gemma(seed=seed)
    network = cast(DiffusionGemmaModel, model.network)
    text = cast(Any, network.config.text_config).to_dict()
    config = UpstreamConfig(
        text_config=text, vision_config=dict(port.VISION), canvas_length=cases.CANVAS
    )
    torch.manual_seed(0)
    upstream = DiffusionGemmaForBlockDiffusion(config)
    state: dict[str, Tensor] = {}
    for name, value in network.state_dict().items():
        if name.startswith("encoder."):
            name = "model.encoder.language_model." + name[len("encoder.") :]
        elif name.startswith("decoder."):
            name = "model.decoder." + name[len("decoder.") :]
        state[name] = value
    missing, unexpected = upstream.load_state_dict(state, strict=False)
    assert not unexpected
    assert all(".vision_tower." in name or ".embed_vision." in name for name in missing)
    assert to_config(model.process) == to_config(_method(cases.VOCAB).process)
    bound = _method(cases.VOCAB).bind(_Routed(upstream))
    assert _implementations(bound.network) == _implementations(network)
    return model, bound


def _canvases(model: Any) -> record.Outputs:
    """The procedure of the baseline's case ``diffusion_gemma``, on
    ``model`` (the composed model or the bound wrapper)."""
    outputs = record.Outputs()
    size = cases.CANVAS
    tokens = cases.tokens(2, 5 + 3 * size, seed=140)
    with torch.no_grad():
        cache = model.network.new_cache()
        for index, clean in enumerate((5, 5 + size, 5 + 2 * size)):
            state = cases.canvas_state(tokens[:, : clean + size], clean)
            record.add_prediction(outputs, f"uncached/{index}", model.predict(state))
            cached = model.predict(state, cache=cache, commit_until=clean)
            record.add_prediction(outputs, f"cached/{index}", cached)
            conditions = cases.self_conditions(2, clean + size, clean, seed=141 + index)
            read = cases.canvas_state(
                tokens[:, : clean + size], clean, conditions["every"]
            )
            record.add_prediction(
                outputs, f"read/{index}", model.predict(read, cache=cache)
            )
        record.add_cache(outputs, "cache", cache)
        long = cases.canvas_state(tokens[:, : 13 + size], 13)
        record.add_prediction(outputs, "long/uncached", model.predict(long))
        fresh = model.network.new_cache()
        cached = model.predict(long, cache=fresh, commit_until=13)
        record.add_prediction(outputs, "long/cached", cached)
        record.add_cache(outputs, "long/cache", fresh)
        conditions = cases.self_conditions(2, 5 + size, 5, seed=145)
        for name, condition in conditions.items():
            state = cases.canvas_state(tokens[:, : 5 + size], 5, condition)
            record.add_prediction(
                outputs, f"self_condition/{name}", model.predict(state)
            )
            fresh = model.network.new_cache()
            cached = model.predict(state, cache=fresh, commit_until=5)
            record.add_prediction(outputs, f"self_condition/{name}/cached", cached)
    return record.finish(outputs)


def _samples(model: Any) -> record.Outputs:
    """The procedure of the baseline's case ``diffusion_gemma_sampler``."""
    outputs = record.Outputs()
    prompt = cases.tokens(2, 5, seed=150)
    for index, (name, sampler) in enumerate(cases.diffusion_gemma_samplers().items()):
        generator = record.seeded(151 + index)
        out = sampler.sample(
            model, prompt_ids=prompt, seq_len=5 + 3 * cases.CANVAS, generator=generator
        )
        record.add_sample(outputs, name, out, generator)
    return record.finish(outputs)


PROCEDURES: dict[str, tuple[int, Callable[[Any], record.Outputs]]] = {
    "diffusion_gemma": (6, _canvases),
    "diffusion_gemma_sampler": (7, _samples),
}
"""The baseline's DiffusionGemma cases: the seed of the case's model and its
procedure."""


@pytest.mark.parametrize("case", list(PROCEDURES))
def test_the_baseline_procedures_are_the_composed_models(case: str) -> None:
    """The procedures of the baseline's DiffusionGemma cases (three canvases
    after a growing prefix uncached, cached with commits and read with an
    estimate; a long first prefix; the three self-conditioning forms; the
    sampler with and without the cache and the end-of-sequence rule) give
    the same tensors and values on the bound wrapper as on the composed
    model in this process, both with transformers' default attention and
    experts implementations."""
    seed, procedure = PROCEDURES[case]
    model, bound = _baseline_pair(seed)
    with record.one_thread():
        composed = procedure(model.eval())
        mine = procedure(bound.eval())
    assert sorted(mine.tensors) == sorted(composed.tensors)
    for key, value in composed.tensors.items():
        assert_same_bits(mine.tensors[key], value, key)
    assert mine.values == composed.values


@pytest.mark.recorded_environment
@pytest.mark.parametrize("case", list(PROCEDURES))
def test_the_bound_wrapper_matches_the_baseline(case: str) -> None:
    """The same procedures on the bound wrapper against the baseline
    recorded at the pinned commit (skipped unless the environment is the
    recorded one)."""
    assert getattr(record, case).__doc__  # the recorded procedure exists
    seed, procedure = PROCEDURES[case]
    _, bound = _baseline_pair(seed)
    with record.one_thread():
        outputs = procedure(bound.eval())
    _compare_with_baseline(case, outputs)
