"""The DiffusionGemma port (text only) at a tiny size with random weights.

The port wraps transformers' own encoder and decoder of DiffusionGemma, so
the reference is transformers' ``DiffusionGemmaForBlockDiffusion`` with the
same weights, called as its generation calls it: the encoder writes the
clean tokens into a cache built from the configuration (whose sliding layers
keep the last ``sliding_window - 1`` keys), and the decoder reads it for the
canvas. The port keeps every key in a plain ``DynamicCache`` and gives the
decoder per-layer-type masks when the clean prefix is longer than
``sliding_window - 1``. The clean positions have no output in transformers'
model; their reference is the encoder's last hidden state through the same
output layer and soft cap.

The configuration has three sliding layers (the rotary embedding
``"default"``) and one full layer (``"proportional"``), a window of 8 and a
canvas of 6, so that prefixes of 5 and 13 or 20 positions fall on both sides
of the window. The weights are moved away from their initial values by
seeded noise, so that every norm, scalar and expert is non-trivial. The
experts run transformers' ``"eager"`` implementation, which takes float64.

Precision: the comparisons with transformers' classes assert bit-for-bit
equality as a regression target for this tiny configuration and these
seeds, where the computation has the same shapes on both sides: the first
canvas in float64 and bfloat16, with and without the window; in bfloat16
with the clean prefix beyond the window the agreement depends on the
weights (it holds for these and not for the weights of
``test_diffusion_gemma_published.py``, which differ by rounding); the
second canvas in float64 only
(below); rows with and without a self-conditioning estimate in float64 and
bfloat16. The output is float32 logits whatever
the network's dtype, so the cached and uncached predictions are compared on
them. With the float64 network they were observed to be equal bit for bit
on this configuration (one thread): a regression target, asserted as
equality. With the float32 network they are computed with matrices of other
shapes and differ by rounding (up to about 1.4e-6 was observed), so they are
compared with ``torch.testing.assert_close``'s defaults for float32
(relative 1.3e-6, absolute 1e-5).
"""

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor, nn
from transformers import AutoConfig, AutoModel, DynamicCache
from transformers.cache_utils import DynamicLayer
from transformers.models.diffusion_gemma import (
    DiffusionGemmaConfig as TransformersDiffusionGemmaConfig,
)
from transformers.models.diffusion_gemma import (
    DiffusionGemmaEncoderTextModel,
    DiffusionGemmaForBlockDiffusion,
)
from transformers.models.diffusion_gemma.configuration_diffusion_gemma import (
    DiffusionGemmaTextConfig,
)

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models import (
    DiffusionGemmaConfig,
    DiffusionGemmaModel,
    DiffusionLanguageModel,
    DiffusionLanguageModelConfig,
)
from dlmkit.models._prefix_cache import layer_lengths
from dlmkit.objectives import D3PMObjective
from dlmkit.parameterizations import SoftmaxParameterization
from dlmkit.processes import UniformDiffusion
from dlmkit.schedules import LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState

# Every warning fails these tests.
pytestmark = pytest.mark.filterwarnings("error")

V = 97
W = 8
C = 6
LAYER_TYPES = [
    "sliding_attention",
    "sliding_attention",
    "sliding_attention",
    "full_attention",
]
TEXT: dict[str, Any] = {
    "vocab_size": V,
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_hidden_layers": 4,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "global_head_dim": 16,
    "num_global_key_value_heads": 1,
    "sliding_window": W,
    "layer_types": LAYER_TYPES,
    "num_experts": 4,
    "top_k_experts": 2,
    "moe_intermediate_size": 16,
    "use_bidirectional_attention": "vision",
    "max_position_embeddings": 512,
}
# transformers' model holds a vision tower, which the port drops; its size
# does not enter any text computation.
VISION: dict[str, Any] = {
    "model_type": "gemma4_vision",
    "hidden_size": 16,
    "intermediate_size": 32,
    "num_hidden_layers": 1,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "head_dim": 8,
    "global_head_dim": 8,
}
SOFTCAP = 30.0


@pytest.fixture(autouse=True)
def _one_thread() -> Iterator[None]:
    # The comparisons with transformers' classes run with one thread, as
    # the validation runs do.
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


def _text(config: object) -> DiffusionGemmaTextConfig:
    assert isinstance(config, DiffusionGemmaConfig)
    text = config.text_config
    assert isinstance(text, DiffusionGemmaTextConfig)
    return text


def _config(**text: Any) -> DiffusionGemmaConfig:
    return DiffusionGemmaConfig(text_config={**TEXT, **text}, canvas_length=C)


def _perturb(module: nn.Module, seed: int) -> None:
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for _, parameter in sorted(module.named_parameters()):
            noise = torch.randn(parameter.shape, generator=generator)
            parameter.add_(0.05 * noise.to(parameter.dtype))


def _network(
    dtype: torch.dtype = torch.float64, seed: int = 0, **text: Any
) -> DiffusionGemmaModel:
    torch.manual_seed(seed)
    network = DiffusionGemmaModel._from_config(
        _config(**text), attn_implementation="sdpa", experts_implementation="eager"
    )
    _perturb(network, seed)
    return network.to(dtype).eval()


def _publisher(network: DiffusionGemmaModel) -> DiffusionGemmaForBlockDiffusion:
    """transformers' model with the network's weights (the vision tower keeps
    its own random ones)."""
    rope = _text(network.config).rope_parameters
    config = TransformersDiffusionGemmaConfig(
        text_config={**TEXT, "rope_parameters": rope},
        vision_config=dict(VISION),
        canvas_length=C,
    )
    torch.manual_seed(0)
    publisher = DiffusionGemmaForBlockDiffusion._from_config(
        config, attn_implementation="sdpa", experts_implementation="eager"
    )
    state: dict[str, Tensor] = {}
    for name, value in network.state_dict().items():
        if name.startswith("encoder."):
            state["model.encoder.language_model." + name[len("encoder.") :]] = value
        elif name.startswith("decoder."):
            state["model.decoder." + name[len("decoder.") :]] = value
        else:
            state[name] = value
    publisher = publisher.to(next(network.parameters()).dtype)
    missing, unexpected = publisher.load_state_dict(state, strict=False)
    assert not unexpected
    assert all(
        name.startswith(("model.encoder.vision_tower.", "model.encoder.embed_vision."))
        for name in missing
    )
    return publisher.eval()


def _softcap(logits: Tensor) -> Tensor:
    return torch.tanh(logits.to(torch.float32) / SOFTCAP) * SOFTCAP


def _structure(clean: int, length: int) -> Tensor:
    """Causal over the clean prefix, every key for the canvas rows."""
    rows = torch.arange(length)[:, None]
    columns = torch.arange(length)[None, :]
    return ((columns <= rows) | (rows >= clean))[None, None]


def _time(clean: int, length: int, batch: int = 2, value: float = 0.5) -> Tensor:
    t = torch.full((batch, length), value, dtype=torch.float64)
    t[:, :clean] = 0.0
    return t


def _tokens(batch: int, length: int, seed: int) -> Tensor:
    return torch.randint(
        0, V, (batch, length), generator=torch.Generator().manual_seed(seed)
    )


def _call(
    network: DiffusionGemmaModel,
    tokens: Tensor,
    clean: int,
    *,
    cache: DynamicCache | None = None,
    self_condition: Tensor | None = None,
    time: Tensor | None = None,
    mask: Tensor | None = None,
    position_ids: Tensor | None = None,
) -> Tensor:
    """The network's direct call on a state of the accepted form; with a
    cache of ``p`` positions, the rows and columns after it."""
    batch, length = tokens.shape
    past = 0 if cache is None else cache.get_seq_length()
    if time is None:
        time = _time(clean, length, batch)
    if mask is None:
        mask = _structure(clean, length).expand(batch, 1, length, length)
    if position_ids is None:
        position_ids = torch.arange(length)[None]
    options: dict[str, Any] = {}
    if cache is not None:
        options["cache"] = cache
    if self_condition is not None:
        options["self_condition"] = self_condition[:, past:]
    with torch.no_grad():
        return network(
            input_ids=tokens[:, past:],
            timestep=time[:, past:],
            attention_mask=mask[:, :, past:, :],
            position_ids=position_ids[:, past:],
            **options,
        ).logits


def _publisher_call(
    publisher: DiffusionGemmaForBlockDiffusion,
    cache: DynamicCache,
    clean: Tensor,
    canvas: Tensor,
    **options: Any,
) -> tuple[Tensor, Tensor]:
    """transformers' call that writes ``clean`` after what ``cache`` holds and
    reads it for ``canvas``: the clean positions' logits (the encoder's last
    hidden state through the output layer and the soft cap) and the
    canvas's."""
    past = cache.get_seq_length()
    end = past + clean.shape[1]
    with torch.no_grad():
        out = publisher(
            input_ids=clean,
            cache=cache,
            position_ids=torch.arange(past, end)[None],
            decoder_input_ids=canvas,
            decoder_position_ids=torch.arange(end, end + canvas.shape[1])[None],
            **options,
        )
        encoder = _softcap(publisher.lm_head(out.encoder_last_hidden_state))
    return encoder, out.logits


def _publisher_cache(publisher: DiffusionGemmaForBlockDiffusion) -> DynamicCache:
    return DynamicCache(config=publisher.config.get_text_config(decoder=True))


# -- configuration, registration, weights ---------------------------------


def test_the_configuration_is_transformers_with_its_own_type_and_no_vision() -> None:
    config = _config()
    assert isinstance(config, TransformersDiffusionGemmaConfig)
    assert config.model_type == "dlmkit_diffusion_gemma"
    assert config.vision_config is None
    rope = _text(config).rope_parameters
    assert rope is not None
    assert rope["sliding_attention"]["rope_type"] == "default"
    assert rope["full_attention"]["rope_type"] == "proportional"
    loaded = AutoConfig.for_model(**config.to_dict())
    assert type(loaded) is DiffusionGemmaConfig
    assert loaded.vision_config is None
    assert _text(loaded).sliding_window == W


@pytest.mark.parametrize(
    "text",
    [{"use_bidirectional_attention": "all"}, {"is_causal": False}],
    ids=["bidirectional-all", "not-causal"],
)
def test_a_configuration_without_a_causal_encoder_is_refused(
    text: dict[str, Any],
) -> None:
    # The clean prefix is read causally and its cached keys must not depend
    # on later positions.
    with pytest.raises(ValueError, match=r"causal encoder"):
        _config(**text)


@pytest.mark.parametrize(
    "text",
    [{"use_bidirectional_attention": "all"}, {"is_causal": False}],
    ids=["bidirectional-all", "not-causal"],
)
def test_a_non_causal_encoder_given_as_a_keyword_is_refused(
    text: dict[str, Any],
) -> None:
    # transformers sets a keyword of from_dict (and from_pretrained) after
    # the configuration is built, so the network refuses it when built.
    config = DiffusionGemmaConfig.from_dict(
        _config().to_dict(), text_config={**TEXT, **text}
    )
    with pytest.raises(ValueError, match=r"causal encoder"):
        DiffusionGemmaModel(config)


def test_the_network_is_registered_and_holds_the_publishers_text_classes() -> None:
    network = AutoModel.from_config(_config())
    assert type(network) is DiffusionGemmaModel
    # transformers' encoder, subclassed only to initialise a buffer its
    # family's rule leaves out.
    assert isinstance(network.encoder, DiffusionGemmaEncoderTextModel)
    assert type(network.decoder).__name__ == "DiffusionGemmaDecoderModel"
    assert not any("vision" in name for name, _ in network.named_parameters())


def test_the_weights_are_tied_as_the_publisher_ties_them() -> None:
    network = _network()
    decoder = dict(network.decoder.named_parameters())
    for name, parameter in network.encoder.named_parameters():
        assert parameter is decoder[name], name
    assert network.lm_head.weight is network.decoder.embed_tokens.weight
    assert network.vocab_size == V


def test_a_saved_network_reads_back_with_its_ties(tmp_path: Path) -> None:
    network = _network(torch.float32)
    network.save_pretrained(tmp_path)
    loaded = AutoModel.from_pretrained(tmp_path, experts_implementation="eager")
    assert type(loaded) is DiffusionGemmaModel
    assert loaded.lm_head.weight is loaded.decoder.embed_tokens.weight
    tokens = _tokens(2, 13 + C, seed=17)
    assert torch.equal(_call(loaded.eval(), tokens, 13), _call(network, tokens, 13))


def test_the_capabilities() -> None:
    assert set(_network().capabilities) == {
        "attention_structure",
        "position_ids",
        "positionwise_time",
        "prefix_cache",
        "self_condition",
    }


# -- agreement with transformers' classes ---------------------------------


@pytest.mark.parametrize("clean", [5, 20], ids=["inside-window", "beyond-window"])
@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16], ids=str)
def test_the_logits_are_the_publishers_bit_for_bit(
    clean: int, dtype: torch.dtype
) -> None:
    network = _network(dtype)
    publisher = _publisher(network)
    tokens = _tokens(2, clean + C, seed=1)
    ours = _call(network, tokens, clean)
    encoder, canvas = _publisher_call(
        publisher, _publisher_cache(publisher), tokens[:, :clean], tokens[:, clean:]
    )
    assert ours.dtype == torch.float32
    assert ours.shape == (2, clean + C, V)
    assert torch.equal(ours[:, clean:], canvas)
    assert torch.equal(ours[:, :clean], encoder)


def test_beyond_the_window_the_masks_change_the_canvas_logits() -> None:
    """The tested prefix of 20 positions is one where the window hides
    clean keys from the canvas: without the masks the canvas logits are
    not transformers'."""
    network = _network()
    publisher = _publisher(network)
    tokens = _tokens(2, 20 + C, seed=1)
    _, canvas = _publisher_call(
        publisher, _publisher_cache(publisher), tokens[:, :20], tokens[:, 20:]
    )
    network._window_masks = lambda *_: None  # ty: ignore[invalid-assignment] - the call without the masks
    assert not torch.equal(_call(network, tokens, 20)[:, 20:], canvas)


@pytest.mark.parametrize("prompt", [5, 20], ids=["inside-window", "beyond-window"])
def test_a_second_canvas_is_the_publishers_bit_for_bit(prompt: int) -> None:
    """The second call of transformers' generation: the encoder writes the
    first canvas after the prompt and the decoder reads it for the next.
    Float64 only: after the first canvas the clean prefix (11 or 26
    positions) is beyond the window, where transformers' sliding cache and
    the port's mask over every key give bfloat16 kernels of other shapes,
    which round differently."""
    network = _network()
    publisher = _publisher(network)
    tokens = _tokens(2, prompt + 2 * C, seed=2)
    reference_cache = _publisher_cache(publisher)
    _publisher_call(
        publisher, reference_cache, tokens[:, :prompt], tokens[:, prompt : prompt + C]
    )
    encoder, canvas = _publisher_call(
        publisher,
        reference_cache,
        tokens[:, prompt : prompt + C],
        tokens[:, prompt + C :],
    )
    cache = DynamicCache()
    _call(network, tokens[:, : prompt + C], prompt, cache=cache)
    assert cache.get_seq_length() == prompt
    ours = _call(network, tokens, prompt + C, cache=cache)
    assert torch.equal(ours[:, :C], encoder)
    assert torch.equal(ours[:, C:], canvas)


def _no_estimate(batch: int, length: int, dtype: torch.dtype) -> Tensor:
    return torch.full((batch, length, V), float("-inf"), dtype=dtype)


DTYPES = [torch.float64, torch.bfloat16]


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_no_estimate_is_the_publishers_call_without_logits(dtype: torch.dtype) -> None:
    network = _network(dtype)
    publisher = _publisher(network)
    tokens = _tokens(2, 5 + C, seed=3)
    ours = _call(network, tokens, 5, self_condition=_no_estimate(2, 5 + C, dtype))
    _, canvas = _publisher_call(
        publisher, _publisher_cache(publisher), tokens[:, :5], tokens[:, 5:]
    )
    assert torch.equal(ours[:, 5:], canvas)


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_rows_with_and_without_an_estimate_are_each_the_publishers(
    dtype: torch.dtype,
) -> None:
    network = _network(dtype)
    publisher = _publisher(network)
    tokens = _tokens(2, 5 + C, seed=4)
    estimate = torch.randn(2, 5 + C, V, generator=torch.Generator().manual_seed(5)).to(
        dtype
    )
    mixed = estimate.clone()
    mixed[0] = float("-inf")
    # The clean positions' values are not read: give them anything.
    mixed[0, :5] = 1.0
    ours = _call(network, tokens, 5, self_condition=mixed)
    _, without = _publisher_call(
        publisher, _publisher_cache(publisher), tokens[:, :5], tokens[:, 5:]
    )
    _, with_logits = _publisher_call(
        publisher,
        _publisher_cache(publisher),
        tokens[:, :5],
        tokens[:, 5:],
        self_conditioning_logits=estimate[:, 5:],
    )
    assert torch.equal(ours[0, 5:], without[0])
    assert torch.equal(ours[1, 5:], with_logits[1])


# -- the composed model, with and without the cache ------------------------


def _model(dtype: torch.dtype = torch.float64, **text: Any) -> DiffusionLanguageModel:
    config = DiffusionLanguageModelConfig(
        network=_config(**text),
        process=UniformDiffusion(LogLinearInterpolatingSchedule(eps=0.0), V),
        parameterization=SoftmaxParameterization(),
        objective=D3PMObjective(),
    )
    model = DiffusionLanguageModel(config)
    # transformers' default experts take no float64.
    model.network.set_experts_implementation("eager")
    _perturb(model.network, 0)
    return model.to(dtype).eval()


def _state(
    tokens: Tensor, clean: int, self_condition: Tensor | None = None
) -> DiffusionState:
    batch, length = tokens.shape
    return DiffusionState(
        x=tokens,
        t=_time(clean, length, batch, value=0.4),
        attention_structure=_structure(clean, length),
        position_ids=torch.arange(length)[None],
        self_condition=self_condition,
    )


def test_predict_through_the_softmax_parameterization() -> None:
    model = _model()
    network = model.network
    assert isinstance(network, DiffusionGemmaModel)
    tokens = _tokens(2, 13 + C, seed=6)
    with torch.no_grad():
        prediction = model.predict(_state(tokens, 13))
    direct = _call(network, tokens, 13)
    assert prediction.logits is not None
    assert torch.equal(prediction.logits, direct)
    assert prediction.log_probs is not None
    assert torch.equal(prediction.log_probs, torch.log_softmax(direct, dim=-1))


def _agree(cached: Tensor, uncached: Tensor, dtype: torch.dtype) -> None:
    """The float32 logits of a cached and an uncached prediction of a
    network of ``dtype`` (the module docstring)."""
    assert cached.dtype == uncached.dtype == torch.float32
    if dtype == torch.float64:
        assert torch.equal(cached, uncached)
    else:
        torch.testing.assert_close(cached, uncached)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=str)
@pytest.mark.parametrize("prompt", [5, 13], ids=["inside-window", "beyond-window"])
def test_cached_predictions_agree_with_the_uncached_ones(
    prompt: int, dtype: torch.dtype
) -> None:
    """Both rotary embeddings of the configuration (``"default"`` on the
    sliding layers, ``"proportional"`` on the full one) and the window, with
    the prompt written in two chunks, then a canvas read, then that canvas
    written and the next one read with a self-conditioning input (no
    estimate in one row, an estimate in the other)."""
    model = _model(dtype)
    rope = _text(model.network.config).rope_parameters
    assert rope is not None
    assert {rope[kind]["rope_type"] for kind in set(LAYER_TYPES)} == {
        "default",
        "proportional",
    }
    tokens = _tokens(2, prompt + 2 * C, seed=7)
    first = _state(tokens[:, : prompt + C], prompt)
    estimate = torch.randn(
        2, prompt + 2 * C, V, generator=torch.Generator().manual_seed(8)
    ).to(dtype)
    estimate[0, prompt + C :] = float("-inf")
    second = _state(tokens, prompt + C, estimate)
    cache = DynamicCache()
    calls: list[tuple[DiffusionState, int | None]] = [
        (first, prompt // 2),
        (first, prompt),
        (first, None),
        (second, prompt + C),
        (second, None),
    ]
    with torch.no_grad():
        for state, commit in calls:
            start = cache.get_seq_length()
            cached = model.predict(state, cache=cache, commit_until=commit)
            uncached = model.predict(state)
            assert cached.logits is not None and uncached.logits is not None
            _agree(cached.logits, uncached.logits[:, start:], dtype)
            assert cache.get_seq_length() == (start if commit is None else commit)


def _written(cache: DynamicCache) -> list[tuple[Tensor, Tensor]]:
    """Every layer's keys and values (every layer of the tested caches is a
    written ``DynamicLayer``)."""
    pairs = []
    for layer in cache.layers:
        assert isinstance(layer, DynamicLayer)
        assert layer.keys is not None and layer.values is not None
        pairs.append((layer.keys, layer.values))
    return pairs


def _snapshot(cache: DynamicCache) -> list[tuple[Tensor, Tensor]]:
    return [(keys.clone(), values.clone()) for keys, values in _written(cache)]


def _lengths(cache: DynamicCache) -> list[int]:
    return layer_lengths(cache)


def _unchanged(cache: DynamicCache, before: list[tuple[Tensor, Tensor]]) -> None:
    for (keys, values), (old_keys, old_values) in zip(
        _written(cache), before, strict=True
    ):
        length = old_keys.shape[2]
        assert torch.equal(keys[:, :, :length], old_keys)
        assert torch.equal(values[:, :, :length], old_values)


def test_a_call_appends_only_the_clean_positions_and_keeps_the_old_ones() -> None:
    network = _network()
    tokens = _tokens(2, 13 + 2 * C, seed=9)
    cache = DynamicCache()
    _call(network, tokens[:, : 13 + C], 13, cache=cache)
    assert _lengths(cache) == [13] * 4
    before = _snapshot(cache)
    _call(network, tokens, 13 + C, cache=cache)
    assert _lengths(cache) == [13 + C] * 4
    _unchanged(cache, before)
    # A call with no clean position after the cache writes nothing.
    before = _snapshot(cache)
    _call(network, tokens, 13 + C, cache=cache)
    assert _lengths(cache) == [13 + C] * 4
    _unchanged(cache, before)


def test_predict_commits_the_clean_positions_and_refuses_the_canvas() -> None:
    model = _model()
    tokens = _tokens(2, 13 + C, seed=10)
    state = _state(tokens, 13)
    cache = DynamicCache()
    with torch.no_grad():
        model.predict(state, cache=cache, commit_until=6)
        before = _snapshot(cache)
        model.predict(state, cache=cache, commit_until=13)
        assert _lengths(cache) == [13] * 4
        _unchanged(cache, before)
        before = _snapshot(cache)
        # The canvas is not written, so committing it is refused, and the
        # cache is back to what it held.
        with pytest.raises(ValueError, match=r"fewer than the commit point"):
            model.predict(state, cache=cache, commit_until=13 + C)
    assert _lengths(cache) == [13] * 4
    _unchanged(cache, before)


def test_a_write_of_the_wrong_length_is_refused_and_undone() -> None:
    model = _model()
    network = model.network
    assert isinstance(network, DiffusionGemmaModel)
    tokens = _tokens(2, 13 + C, seed=11)
    state = _state(tokens, 13)
    cache = DynamicCache()
    with torch.no_grad():
        model.predict(state, cache=cache, commit_until=6)
    before = _snapshot(cache)
    original = network.encoder.forward

    def forgetful(*args: Any, **kwargs: Any) -> Any:
        # Writes into a cache of its own instead of the one it was given.
        kwargs["cache"] = DynamicCache()
        return original(*args, **kwargs)

    network.encoder.forward = forgetful
    with torch.no_grad(), pytest.raises(ValueError, match=r"after writing"):
        model.predict(state, cache=cache, commit_until=13)
    assert _lengths(cache) == [6] * 4
    _unchanged(cache, before)


# -- the rotary embeddings under which the cache is taken -----------------

OTHER_ROPE: dict[str, Any] = {
    "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
    "full_attention": {"rope_type": "linear", "rope_theta": 1e6, "factor": 2.0},
}


def test_another_rotary_embedding_does_not_take_the_cache() -> None:
    network = _network(rope_parameters=OTHER_ROPE)
    assert "prefix_cache" not in network.capabilities
    tokens = _tokens(2, 5 + C, seed=12)
    # Without a cache the call is the same.
    _call(network, tokens, 5)
    with pytest.raises(ValueError, match=r"does not take a cache"):
        _call(network, tokens, 5, cache=DynamicCache())
    model = _model(rope_parameters=OTHER_ROPE)
    with torch.no_grad(), pytest.raises(IncompatibleComponentsError):
        model.predict(_state(tokens, 5), cache=DynamicCache())


# -- the accepted form ------------------------------------------------------


@pytest.fixture
def watched() -> Iterator[tuple[DiffusionGemmaModel, list[str]]]:
    """A network whose encoder and decoder record their calls."""
    network = _network()
    calls: list[str] = []
    handles = [
        network.encoder.register_forward_pre_hook(lambda *_: calls.append("encoder")),
        network.decoder.register_forward_pre_hook(lambda *_: calls.append("decoder")),
    ]
    yield network, calls
    for handle in handles:
        handle.remove()


L = 5 + C


def _refused(
    network: DiffusionGemmaModel,
    calls: list[str],
    match: str,
    tokens: Tensor | None = None,
    **inputs: Any,
) -> None:
    tokens = _tokens(2, L, seed=13) if tokens is None else tokens
    cache = inputs.pop("cache", None)
    before = None if cache is None else (_lengths(cache), _snapshot(cache))
    arguments: dict[str, Any] = {
        "input_ids": tokens,
        "timestep": _time(5, L),
        "attention_mask": _structure(5, L).expand(2, 1, L, L),
        "position_ids": torch.arange(L)[None],
    }
    arguments.update(inputs)
    if cache is not None:
        arguments["cache"] = cache
    with torch.no_grad(), pytest.raises(ValueError, match=match):
        network(**arguments)
    assert calls == []
    if cache is not None and before is not None:
        assert _lengths(cache) == before[0]
        _unchanged(cache, before[1])


def _time_with(changes: dict[tuple[int, int], float]) -> Tensor:
    """The time of the accepted form with entries changed, given as
    ``{(row, position): value}``; row -1 changes every row."""
    t = _time(5, L)
    for (row, position), value in changes.items():
        if row < 0:
            t[:, position] = value
        else:
            t[row, position] = value
    return t


REFUSALS: dict[str, tuple[str, Callable[[], dict[str, Any]]]] = {
    # 1. A time per position.
    "time per row": (r"one time per position", lambda: {"timestep": torch.zeros(2)}),
    "no time": (r"one time per position", lambda: {"timestep": None}),
    # 2. The zero times first, at least one clean position.
    "zero time inside the canvas": (
        r"times 0 .* first",
        lambda: {"timestep": _time_with({(-1, 8): 0.0})},
    ),
    "zero time at the end": (
        r"times 0 .* first",
        lambda: {"timestep": _time_with({(-1, L - 1): 0.0})},
    ),
    "no clean position": (
        r"at least one clean position",
        lambda: {"timestep": torch.full((2, L), 0.5)},
    ),
    "negative time": (
        r"must be 0 .* or positive",
        lambda: {"timestep": _time_with({(0, 7): -0.1})},
    ),
    "time not a number": (
        r"must be 0 .* or positive",
        lambda: {"timestep": _time_with({(1, 7): float("nan")})},
    ),
    "clean prefixes of different lengths": (
        r"same number of clean positions",
        lambda: {"timestep": _time_with({(1, 5): 0.0})},
    ),
    # 3. At least one canvas position.
    "no canvas": (r"at least one canvas position", lambda: {"timestep": _time(L, L)}),
    # 4. The structure.
    "no structure": (r"attention structure", lambda: {"attention_mask": None}),
    "prefix row sees a later position": (
        r"attention structure",
        lambda: {
            "attention_mask": _structure(5, L)
            .expand(2, 1, L, L)
            .clone()
            .index_put_(
                (
                    torch.tensor([1]),
                    torch.tensor([0]),
                    torch.tensor([2]),
                    torch.tensor([3]),
                ),
                torch.tensor(True),
            )
        },
    ),
    "canvas row misses a key": (
        r"attention structure",
        lambda: {
            "attention_mask": _structure(5, L)
            .expand(2, 1, L, L)
            .clone()
            .index_put_(
                (
                    torch.tensor([0]),
                    torch.tensor([0]),
                    torch.tensor([7]),
                    torch.tensor([2]),
                ),
                torch.tensor(False),
            )
        },
    ),
    # The time and the structure disagree: noise given the time 0 at the
    # start of a canvas of two or more positions (its row sees the canvas),
    # a clean position given a positive time (its row is causal).
    "time 0 at the canvas start": (
        r"attention structure",
        lambda: {"timestep": _time(6, L)},
    ),
    "positive time at the prefix end": (
        r"attention structure",
        lambda: {"timestep": _time(4, L)},
    ),
    # 5. No padding, consecutive positions.
    "padding": (
        r"padding",
        lambda: {
            "attention_mask": torch.ones(2, L, dtype=torch.bool).index_put_(
                (torch.tensor([0]), torch.tensor([0])), torch.tensor(False)
            )
        },
    ),
    "positions not consecutive": (
        r"position_ids",
        lambda: {"position_ids": torch.arange(L)[None].flip(-1)},
    ),
    "positions not from 0": (
        r"position_ids",
        lambda: {"position_ids": torch.arange(1, L + 1)[None]},
    ),
    # The self-conditioning input.
    "estimate in part of a row": (
        r"every canvas position of a row",
        lambda: {
            "self_condition": torch.zeros(2, L, V).index_put_(
                (torch.tensor([0]), torch.tensor([7])), torch.tensor(float("-inf"))
            )
        },
    ),
    "self-conditioning of another shape": (
        r"self_condition",
        lambda: {"self_condition": torch.zeros(2, L, V - 1)},
    ),
}


@pytest.mark.parametrize("name", list(REFUSALS))
def test_a_state_of_another_form_is_refused_before_any_computation(
    watched: tuple[DiffusionGemmaModel, list[str]], name: str
) -> None:
    network, calls = watched
    match, inputs = REFUSALS[name]
    _refused(network, calls, match, **inputs())


def test_a_canvas_of_one_position_with_time_0_is_refused(
    watched: tuple[DiffusionGemmaModel, list[str]],
) -> None:
    network, calls = watched
    length = 6
    _refused(
        network,
        calls,
        r"at least one canvas position",
        tokens=_tokens(2, length, seed=14),
        timestep=torch.zeros(2, length, dtype=torch.float64),
        attention_mask=_structure(5, length).expand(2, 1, length, length),
        position_ids=torch.arange(length)[None],
    )


def test_refusals_after_a_cache_leave_it_unchanged(
    watched: tuple[DiffusionGemmaModel, list[str]],
) -> None:
    network, calls = watched
    length = 13 + C
    tokens = _tokens(2, length, seed=15)
    cache = DynamicCache()
    _call(network, tokens, 13, cache=cache)
    calls.clear()
    cases: dict[str, tuple[dict[str, Tensor], str]] = {
        # Noise at the canvas start given the time 0: its row sees the canvas.
        "time 0 at the canvas start": (
            {"timestep": _time(14, length)[:, 13:]},
            r"attention structure",
        ),
        "positions that do not continue the cache's": (
            {"position_ids": torch.arange(C)[None]},
            r"position_ids",
        ),
    }
    for inputs, match in cases.values():
        arguments: dict[str, Any] = {
            "input_ids": tokens[:, 13:],
            "timestep": _time(13, length)[:, 13:],
            "attention_mask": _structure(13, length)[:, :, 13:, :].expand(
                2, 1, C, length
            ),
            "position_ids": torch.arange(13, length)[None],
            "cache": cache,
            **inputs,
        }
        before = (_lengths(cache), _snapshot(cache))
        with torch.no_grad(), pytest.raises(ValueError, match=match):
            network(**arguments)
        assert calls == []
        assert _lengths(cache) == before[0]
        _unchanged(cache, before[1])


def test_predict_refuses_a_time_per_row() -> None:
    model = _model()
    tokens = _tokens(2, L, seed=16)
    state = DiffusionState(x=tokens, t=torch.full((2,), 0.5))
    with torch.no_grad(), pytest.raises(ValueError, match=r"one time per position"):
        model.predict(state)
