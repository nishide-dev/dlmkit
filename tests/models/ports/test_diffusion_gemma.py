"""The DiffusionGemma port (text only) at a tiny size with random weights.

The port wraps transformers' own encoder and decoder of DiffusionGemma, so
the reference is transformers' ``DiffusionGemmaForBlockDiffusion`` with the
same weights, called as its generation calls it: the encoder writes the
clean tokens into a cache built from the configuration (whose sliding layers
keep the last ``sliding_window - 1`` keys), and the decoder reads it for the
canvas, with the masks of transformers' own builders. The port does the
same on the cache of its ``new_cache()``, the one transformers' generation
builds. The clean positions have no output in transformers'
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
seeds, where both sides make the same calls on the same cache: the first,
second and third canvases in float64 and bfloat16 (with the experts
implementations ``"grouped_mm"`` and ``"eager"``), with the clean prefix
inside the window, beyond it and growing past it, and rows with and
without a self-conditioning estimate. The float64 comparisons also pin the
keys each canvas row sees: a network with a window one shorter or one
longer gives other logits. The output is float32 logits whatever the
network's dtype, so the cached and uncached predictions are compared on
them. The uncached call writes the clean prefix in one encoder call and the
cached calls in chunks, as transformers' generation does. With the float64
network they were observed to be equal bit for bit on this configuration
(one thread): a regression target, asserted as equality. With the float32
network they differ by rounding, so they are compared with
``torch.testing.assert_close``'s defaults for float32 (relative 1.3e-6,
absolute 1e-5).
"""

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import torch
from torch import Tensor, nn
from transformers import AutoConfig, AutoModel, DynamicCache
from transformers.cache_utils import DynamicLayer, DynamicSlidingWindowLayer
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
    """transformers' generation for one canvas, as ``generate`` makes its
    calls: the encoder writes ``clean`` after what ``cache`` holds, with the
    masks of ``create_masks_for_generate`` over an all-true padding mask,
    then the decoder reads the cache for ``canvas`` with the mask mapping of
    ``create_diffusion_decoder_attention_mask`` (and ``options``, such as
    ``self_conditioning_logits``). Returns the clean positions' logits (the
    encoder's last hidden state through the output layer and the soft cap)
    and the canvas's."""
    past = cache.get_seq_length()
    batch, written = clean.shape
    end = past + written
    model = publisher.model
    padding = torch.ones(batch, end, dtype=torch.bool)
    positions = torch.arange(past, end, dtype=torch.int32)[None]
    with torch.no_grad():
        masks = model.encoder.create_masks_for_generate(
            config=publisher.config,
            inputs_embeds=torch.empty(batch, written, 0, dtype=publisher.dtype),
            attention_mask=padding,
            cache=cache,
            position_ids=positions,
        )
        hidden = model.encoder(
            input_ids=clean, attention_mask=masks, cache=cache, position_ids=positions
        ).last_hidden_state
        mapping = model.decoder.create_diffusion_decoder_attention_mask(
            config=publisher.config,
            inputs_embeds=canvas.unsqueeze(-1),
            cache=cache,
            decoder_attention_mask=torch.nn.functional.pad(
                padding, (0, canvas.shape[1]), value=True
            ),
        )
        out = publisher(
            decoder_input_ids=canvas,
            decoder_attention_mask=mapping,
            cache=cache,
            decoder_position_ids=torch.arange(
                end, end + canvas.shape[1], dtype=torch.int32
            )[None],
            **options,
        )
        encoder = _softcap(publisher.lm_head(hidden))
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


DTYPES = [torch.float64, torch.bfloat16]


@pytest.mark.parametrize("clean", [5, 20], ids=["inside-window", "beyond-window"])
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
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


@pytest.mark.parametrize("window", [W - 1, W + 1], ids=["window-1", "window+1"])
def test_another_window_changes_the_canvas_logits(window: int) -> None:
    """The comparisons below see which clean keys the canvas reads: a
    network whose window is one shorter or one longer than transformers'
    (so that its sliding layers keep one key fewer or more) gives other
    canvas logits, on the first canvas beyond the window and on a second
    canvas once the prefix has grown past it."""
    network = _network(sliding_window=window)
    publisher = _publisher(network)
    tokens = _tokens(2, 20 + C, seed=1)
    _, canvas = _publisher_call(
        publisher, _publisher_cache(publisher), tokens[:, :20], tokens[:, 20:]
    )
    assert not torch.equal(_call(network, tokens, 20)[:, 20:], canvas)
    tokens = _tokens(2, 5 + 2 * C, seed=2)
    reference = _publisher_cache(publisher)
    _publisher_call(publisher, reference, tokens[:, :5], tokens[:, 5 : 5 + C])
    _, canvas = _publisher_call(
        publisher, reference, tokens[:, 5 : 5 + C], tokens[:, 5 + C :]
    )
    cache = network.new_cache()
    _call(network, tokens[:, : 5 + C], 5, cache=cache)
    assert not torch.equal(_call(network, tokens, 5 + C, cache=cache)[:, C:], canvas)


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("prompt", [5, 20], ids=["inside-window", "beyond-window"])
def test_a_second_canvas_is_the_publishers_bit_for_bit(
    prompt: int, dtype: torch.dtype
) -> None:
    """The second call of transformers' generation: the encoder writes the
    first canvas after the prompt and the decoder reads it for the next.
    After the first canvas the clean prefix (11 or 26 positions) is beyond
    the window."""
    network = _network(dtype)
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
    cache = network.new_cache()
    _call(network, tokens[:, : prompt + C], prompt, cache=cache)
    assert cache.get_seq_length() == prompt
    ours = _call(network, tokens, prompt + C, cache=cache)
    assert torch.equal(ours[:, :C], encoder)
    assert torch.equal(ours[:, C:], canvas)


@pytest.mark.parametrize("off", ["encoder", "decoder"])
def test_the_call_does_not_depend_on_return_dict(off: str) -> None:
    """transformers' encoder reads ``return_dict`` from the text configuration
    and its decoder from the whole one, and each returns a tuple under False
    unless it is asked for an output with names."""
    network = _network()
    prompt = 5
    tokens = _tokens(2, prompt + 2 * C, seed=2)
    outputs = []
    for return_dict in (True, False):
        getattr(network, off).config.return_dict = return_dict
        cache = network.new_cache()
        first = _call(network, tokens[:, : prompt + C], prompt, cache=cache)
        outputs.append((first, _call(network, tokens, prompt + C, cache=cache)))
    for named, unnamed in zip(*outputs, strict=True):
        assert torch.equal(unnamed, named)


def _no_estimate(batch: int, length: int, dtype: torch.dtype) -> Tensor:
    return torch.full((batch, length, V), float("-inf"), dtype=dtype)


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


def _decoder_arguments(network: DiffusionGemmaModel) -> list[dict[str, Any]]:
    """The self-conditioning arguments of each decoder call, recorded."""
    calls: list[dict[str, Any]] = []
    forward = network.decoder.forward

    def record(*args: Any, **kwargs: Any) -> Any:
        calls.append(
            {
                name: kwargs.get(name)
                for name in ("self_conditioning_logits", "self_conditioning_mask")
            }
        )
        return forward(*args, **kwargs)

    network.decoder.forward = record
    return calls


def _with_estimates(rows: list[bool], dtype: torch.dtype) -> Tensor:
    """A ``self_condition`` of two rows of ``5 + C`` positions with an
    estimate at the canvas of the rows ``rows`` marks."""
    condition = torch.randn(2, 5 + C, V, generator=torch.Generator().manual_seed(5)).to(
        dtype
    )
    for row, has in enumerate(rows):
        if not has:
            condition[row, 5:] = float("-inf")
    return condition


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_the_decoder_gets_the_self_conditioning_forms_of_generation(
    dtype: torch.dtype,
) -> None:
    """transformers' generation passes no logits and no mask at a canvas's
    first step, and the logits without a mask at the others; the network
    passes the same for a batch where no row, or every row, has an
    estimate. A batch that mixes them, which generation never makes, gets
    the logits with transformers' per-row mask, the rows without an
    estimate set to 0."""
    network = _network(dtype)
    calls = _decoder_arguments(network)
    tokens = _tokens(2, 5 + C, seed=3)
    _call(network, tokens, 5, self_condition=_no_estimate(2, 5 + C, dtype))
    _call(network, tokens, 5)
    every = _with_estimates([True, True], dtype)
    _call(network, tokens, 5, self_condition=every)
    mixed = _with_estimates([False, True], dtype)
    _call(network, tokens, 5, self_condition=mixed)
    assert calls[0] == {
        "self_conditioning_logits": None,
        "self_conditioning_mask": None,
    }
    assert calls[1] == {
        "self_conditioning_logits": None,
        "self_conditioning_mask": None,
    }
    assert calls[2]["self_conditioning_mask"] is None
    logits = calls[2]["self_conditioning_logits"]
    assert logits.dtype == every.dtype
    assert logits.is_contiguous() and torch.equal(logits, every[:, 5:])
    assert torch.equal(calls[3]["self_conditioning_mask"], torch.tensor([False, True]))
    logits = calls[3]["self_conditioning_logits"]
    assert logits.is_contiguous()
    assert torch.equal(logits[0], torch.zeros_like(logits[0]))
    assert torch.equal(logits[1], mixed[1, 5:])


@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_a_mixed_batch_is_the_publishers_call_with_the_same_mask(
    dtype: torch.dtype,
) -> None:
    network = _network(dtype)
    publisher = _publisher(network)
    tokens = _tokens(2, 5 + C, seed=4)
    mixed = _with_estimates([False, True], dtype)
    ours = _call(network, tokens, 5, self_condition=mixed)
    _, canvas = _publisher_call(
        publisher,
        _publisher_cache(publisher),
        tokens[:, :5],
        tokens[:, 5:],
        self_conditioning_logits=mixed[:, 5:].nan_to_num(neginf=0.0).contiguous(),
        self_conditioning_mask=torch.tensor([False, True]),
    )
    assert torch.equal(ours[:, 5:], canvas)


# -- the composed model, with and without the cache ------------------------


def _new_cache(model: DiffusionLanguageModel) -> DynamicCache:
    network = model.network
    assert isinstance(network, DiffusionGemmaModel)
    return network.new_cache()


def _model(dtype: torch.dtype = torch.float64, **text: Any) -> DiffusionLanguageModel:
    config = DiffusionLanguageModelConfig(
        network=_config(**text),
        process=UniformDiffusion(LogLinearInterpolatingSchedule(eps=0.0), V),
        parameterization=SoftmaxParameterization(),
        objective=D3PMObjective(),
    )
    torch.manual_seed(0)
    model = DiffusionLanguageModel(config)
    # transformers' default experts take no float64.
    model.network.set_experts_implementation("eager")
    _perturb(model.network, 0)
    return model.to(dtype).eval()


def test_the_composed_model_has_the_same_weights_in_every_test() -> None:
    """The weights do not depend on what the tests before drew from torch's
    global generator."""
    torch.manual_seed(1)
    first = _model().state_dict()
    torch.manual_seed(2)
    second = _model().state_dict()
    assert first.keys() == second.keys()
    assert [name for name in first if not torch.equal(first[name], second[name])] == []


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


DEFAULT_ROPE: dict[str, Any] = {
    "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
    "full_attention": {"rope_type": "default", "rope_theta": 1e6},
}
"""The other rotary embeddings under which the network takes the cache:
``"default"`` on both layer types (the published configuration has
``"proportional"`` on the full layers)."""

IMPLEMENTATIONS = [
    pytest.param(torch.float64, "eager", id="float64-eager"),
    pytest.param(torch.bfloat16, "eager", id="bfloat16-eager"),
    pytest.param(torch.bfloat16, "grouped_mm", id="bfloat16-grouped_mm"),
]


@pytest.mark.parametrize("attention", ["sdpa", "eager"])
@pytest.mark.parametrize(("dtype", "experts"), IMPLEMENTATIONS)
@pytest.mark.parametrize(
    "rope", [None, DEFAULT_ROPE], ids=["published-rope", "default-rope"]
)
@pytest.mark.parametrize(
    ("prompt", "canvas"),
    [(3, 6), (20, 6), (20, 8), (12, 12)],
    ids=["grows-past-window", "canvas-shorter", "canvas-as-long", "canvas-longer"],
)
def test_canvases_past_the_window_are_the_publishers_through_predict(
    prompt: int,
    canvas: int,
    rope: dict[str, Any] | None,
    dtype: torch.dtype,
    experts: str,
    attention: str,
) -> None:
    """Three canvases through ``predict`` with the network's cache, each
    committing its clean prefix as the sampler does, against transformers'
    generation calls on its own cache: the clean and the canvas logits are
    transformers' bit for bit. The prefix is beyond the window of 8 from the
    first canvas or grows past it; the canvas is shorter than the window,
    as long, or longer; the second canvas has a self-conditioning estimate.
    Both sides run the same attention and experts implementations."""
    model = _model(dtype, **({} if rope is None else {"rope_parameters": rope}))
    network = model.network
    assert isinstance(network, DiffusionGemmaModel)
    publisher = _publisher(network)
    for module in (network, publisher):
        module.set_experts_implementation(experts)
        module.set_attn_implementation(attention)
    for part in (network.encoder, network.decoder):
        assert part.config._attn_implementation == attention
    tokens = _tokens(2, prompt + 3 * canvas, seed=21)
    cache = network.new_cache()
    reference = _publisher_cache(publisher)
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
        encoder, canvas_logits = _publisher_call(
            publisher, reference, tokens[:, past:clean], tokens[:, clean:end], **options
        )
        with torch.no_grad():
            ours = model.predict(
                _state(tokens[:, :end], clean, condition),
                cache=cache,
                commit_until=clean,
            ).logits
        assert ours is not None
        written = clean - past
        assert torch.equal(ours[:, :written], encoder)
        assert torch.equal(ours[:, written:], canvas_logits)
        assert layer_lengths(cache) == [clean] * len(LAYER_TYPES)


def test_the_cache_is_transformers_own() -> None:
    """The network's cache is the one transformers' generation builds from
    the configuration: a sliding layer per sliding-attention layer, which
    keeps the last ``sliding_window - 1`` keys and reports every position
    written, and a plain layer per full-attention layer."""
    network = _network()
    cache = network.new_cache()
    expected = _publisher_cache(_publisher(network))
    assert type(cache) is DynamicCache
    assert [type(layer) for layer in cache.layers] == [
        type(layer) for layer in expected.layers
    ]
    assert [type(layer) for layer in cache.layers] == [
        DynamicSlidingWindowLayer if kind == "sliding_attention" else DynamicLayer
        for kind in LAYER_TYPES
    ]
    tokens = _tokens(2, 20 + C, seed=23)
    _call(network, tokens, 20, cache=cache)
    assert layer_lengths(cache) == [20] * len(LAYER_TYPES)
    kept = [keys.shape[2] for keys, _ in _written(cache)]
    assert kept == [
        W - 1 if kind == "sliding_attention" else 20 for kind in LAYER_TYPES
    ]


def _other_caches() -> dict[str, DynamicCache]:
    """Caches of another form than the network's ``new_cache()``, each
    empty."""
    other_window = DiffusionGemmaModel._from_config(
        _config(sliding_window=W + 1), experts_implementation="eager"
    ).new_cache()
    reordered = _network().new_cache()
    reordered.layers = reordered.layers[::-1]
    shorter = _network().new_cache()
    shorter.layers = shorter.layers[:-1]
    recording = _network().new_cache()
    first = recording.layers[0]
    assert isinstance(first, DynamicSlidingWindowLayer)
    first.activate_past_recording()
    plain = DynamicCache()
    plain.layers = [DynamicLayer() for _ in LAYER_TYPES]
    return {
        # No layers until written, then plain ones only.
        "DynamicCache()": DynamicCache(),
        "plain layers": plain,
        "another window": other_window,
        "layers in another order": reordered,
        "one layer fewer": shorter,
        "a layer recording its past": recording,
    }


OTHER_FORMS = [
    "DynamicCache()",
    "plain layers",
    "another window",
    "layers in another order",
    "one layer fewer",
    "a layer recording its past",
]


@pytest.mark.parametrize("form", OTHER_FORMS)
def test_a_cache_of_another_form_is_refused(
    form: str, watched: tuple[DiffusionGemmaModel, list[str]]
) -> None:
    """A cache of another form than transformers' generation builds would
    make the encoder and the decoder compute along another path (or, with a
    layer recording its past, keep every position): refused before anything
    is computed or written."""
    network, calls = watched
    caches = _other_caches()
    assert list(caches) == OTHER_FORMS
    cache = caches[form]
    tokens = _tokens(2, 5 + C, seed=24)
    with pytest.raises(ValueError, match=r"new_cache"):
        _call(network, tokens, 5, cache=cache)
    assert calls == []
    assert layer_lengths(cache) == [0] * len(cache.layers)


def test_predict_refuses_a_cache_of_another_form() -> None:
    tokens = _tokens(2, 5 + C, seed=24)
    model = _model()
    with torch.no_grad(), pytest.raises(ValueError, match=r"new_cache"):
        model.predict(_state(tokens, 5), cache=DynamicCache(), commit_until=5)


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


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32], ids=str)
@pytest.mark.parametrize("prompt", [5, 13], ids=["inside-window", "beyond-window"])
def test_cached_predictions_and_the_uncached_ones(
    prompt: int, dtype: torch.dtype
) -> None:
    """Both rotary embeddings of the configuration and the window, with the
    prompt written in two chunks, then a canvas read, then that canvas
    written and the next one read with a self-conditioning input (no
    estimate in one row, an estimate in the other). The uncached call writes
    the whole prefix at once, the cached calls in chunks: in float64 the
    logits were observed to be equal bit for bit (asserted as a regression
    target); in float32 they differ by rounding, compared with
    ``torch.testing.assert_close``'s defaults for float32."""
    model = _model(dtype)
    network = model.network
    assert isinstance(network, DiffusionGemmaModel)
    rope = _text(network.config).rope_parameters
    assert rope is not None
    assert {rope[kind]["rope_type"] for kind in set(LAYER_TYPES)} == {
        "default",
        "proportional",
    }
    tokens = _tokens(2, prompt + 2 * C, seed=7)
    half = prompt // 2
    estimate = torch.randn(
        2, prompt + 2 * C, V, generator=torch.Generator().manual_seed(8)
    ).to(dtype)
    estimate[0, prompt + C :] = float("-inf")
    calls: list[tuple[DiffusionState, int | None]] = [
        (_state(tokens[:, : half + C], half), half),
        (_state(tokens[:, : prompt + C], prompt), prompt),
        (_state(tokens[:, : prompt + C], prompt), None),
        (_state(tokens, prompt + C, estimate), prompt + C),
        (_state(tokens, prompt + C, estimate), None),
    ]
    cache = network.new_cache()
    with torch.no_grad():
        for state, commit in calls:
            start = cache.get_seq_length()
            cached = model.predict(state, cache=cache, commit_until=commit).logits
            uncached = model.predict(state).logits
            assert cached is not None and uncached is not None
            assert cached.dtype == uncached.dtype == torch.float32
            if dtype == torch.float64:
                assert torch.equal(cached, uncached[:, start:])
            else:
                torch.testing.assert_close(cached, uncached[:, start:])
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


def test_a_call_appends_only_the_clean_positions() -> None:
    """The full layers keep every position and the sliding layers the last
    ``sliding_window - 1``; a call appends the new clean positions only,
    and one with no clean position after the cache writes nothing."""
    network = _network()
    tokens = _tokens(2, 13 + 2 * C, seed=9)
    cache = network.new_cache()
    _call(network, tokens[:, : 13 + C], 13, cache=cache)
    assert _lengths(cache) == [13] * 4
    before = _snapshot(cache)
    _call(network, tokens, 13 + C, cache=cache)
    assert _lengths(cache) == [13 + C] * 4
    once = network.new_cache()
    _call(network, tokens, 13 + C, cache=once)
    for kind, (keys, values), (old_keys, _), (all_keys, all_values) in zip(
        LAYER_TYPES, _written(cache), before, _written(once), strict=True
    ):
        if kind == "full_attention":
            assert torch.equal(keys[:, :, :13], old_keys)
        assert keys.shape[2] == (W - 1 if kind == "sliding_attention" else 13 + C)
        # The keys and values written in two calls are those of one call
        # (float64).
        assert torch.equal(keys, all_keys)
        assert torch.equal(values, all_values)
    before = _snapshot(cache)
    _call(network, tokens, 13 + C, cache=cache)
    assert _lengths(cache) == [13 + C] * 4
    _unchanged(cache, before)


def test_predict_commits_the_clean_positions_and_refuses_the_canvas() -> None:
    model = _model()
    tokens = _tokens(2, 13 + C, seed=10)
    state = _state(tokens, 13)
    cache = _new_cache(model)
    with torch.no_grad():
        model.predict(state, cache=cache, commit_until=13)
        assert _lengths(cache) == [13] * 4
        before = _snapshot(cache)
        # The canvas is not written, so committing it is refused, and the
        # cache is back to what it held.
        with pytest.raises(ValueError, match=r"fewer than the commit point"):
            model.predict(state, cache=cache, commit_until=13 + C)
    assert _lengths(cache) == [13] * 4
    _unchanged(cache, before)


def _failing_decoder(network: DiffusionGemmaModel) -> None:
    def fail(*_: Any, **__: Any) -> Any:
        raise RuntimeError("the decoder failed")

    network.decoder.forward = fail


def test_a_write_of_the_wrong_length_is_refused_and_undone() -> None:
    model = _model()
    network = model.network
    assert isinstance(network, DiffusionGemmaModel)
    tokens = _tokens(2, 13 + C, seed=11)
    cache = network.new_cache()
    with torch.no_grad():
        model.predict(_state(tokens[:, : 6 + C], 6), cache=cache, commit_until=6)
    before = _snapshot(cache)
    original = network.encoder.forward

    def forgetful(*args: Any, **kwargs: Any) -> Any:
        # Writes into a cache of its own instead of the one it was given
        # (with masks of its own).
        kwargs["cache"] = network.new_cache()
        kwargs["attention_mask"] = None
        return original(*args, **kwargs)

    network.encoder.forward = forgetful
    with torch.no_grad(), pytest.raises(ValueError, match=r"after writing"):
        model.predict(_state(tokens, 13), cache=cache, commit_until=13)
    assert _lengths(cache) == [6] * 4
    _unchanged(cache, before)


def test_a_call_that_fails_below_the_window_is_undone() -> None:
    """While every layer reports fewer than ``sliding_window`` positions
    after the write, ``predict`` cuts the cache back as for every network."""
    model = _model()
    network = model.network
    assert isinstance(network, DiffusionGemmaModel)
    tokens = _tokens(2, 7 + C, seed=25)
    cache = network.new_cache()
    with torch.no_grad():
        model.predict(_state(tokens[:, : 3 + C], 3), cache=cache, commit_until=3)
    before = _snapshot(cache)
    _failing_decoder(network)
    with torch.no_grad(), pytest.raises(RuntimeError, match=r"the decoder failed"):
        model.predict(_state(tokens, 7), cache=cache, commit_until=7)
    assert _lengths(cache) == [3] * 4
    _unchanged(cache, before)


def test_a_call_that_fails_past_the_window_leaves_a_cache_to_discard() -> None:
    """transformers' sliding layer cannot be cut back once it reports
    ``sliding_window`` positions or more (it has dropped the keys before the
    last ``sliding_window - 1``): a call that fails after writing that far
    raises its error with the note that the cache could not be cut back."""
    model = _model()
    network = model.network
    assert isinstance(network, DiffusionGemmaModel)
    tokens = _tokens(2, 5 + 2 * C, seed=26)
    cache = network.new_cache()
    with torch.no_grad():
        model.predict(_state(tokens[:, : 5 + C], 5), cache=cache, commit_until=5)
    _failing_decoder(network)
    with (
        torch.no_grad(),
        pytest.raises(RuntimeError, match=r"the decoder failed") as raised,
    ):
        model.predict(_state(tokens, 5 + C), cache=cache, commit_until=5 + C)
    assert any("discard it" in note for note in raised.value.__notes__)


@pytest.mark.parametrize(
    ("clean", "commit"),
    [(7, 3), (7, None), (13, 6), (13, None)],
    ids=["below-window", "below-window-none", "past-window", "past-window-none"],
)
def test_a_commit_below_what_was_written(clean: int, commit: int | None) -> None:
    """The network writes the whole clean prefix; a ``commit_until`` below
    it (``None`` commits nothing) cuts the rest back. transformers' sliding
    layer refuses the cut once it reports ``sliding_window`` positions or
    more: ``predict`` then raises that ``RuntimeError`` with the note that
    the cache could not be cut back, and the cache is left as the call
    wrote it (here, where the first layer is a sliding one, every layer
    reports the clean prefix)."""
    model = _model()
    tokens = _tokens(2, clean + C, seed=27)
    cache = _new_cache(model)
    state = _state(tokens, clean)
    kept = 0 if commit is None else commit
    with torch.no_grad():
        if clean < W:
            model.predict(state, cache=cache, commit_until=commit)
            assert _lengths(cache) == [kept] * 4
            return
        with pytest.raises(RuntimeError, match=r"crop") as raised:
            model.predict(state, cache=cache, commit_until=commit)
    assert any("discard it" in note for note in raised.value.__notes__)
    assert _lengths(cache) == [clean] * 4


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
        _call(network, tokens, 5, cache=network.new_cache())
    model = _model(rope_parameters=OTHER_ROPE)
    with torch.no_grad(), pytest.raises(IncompatibleComponentsError):
        model.predict(_state(tokens, 5), cache=_new_cache(model))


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
    cache = network.new_cache()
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
