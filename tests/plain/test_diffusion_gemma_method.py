"""DiffusionGemma through ``diffusion_gemma_method`` and
``diffusion_gemma_sampler`` bound to transformers' own
``DiffusionGemmaForBlockDiffusion``, which the private
``DiffusionGemmaWrapper`` holds, at a tiny size with random weights on the
CPU.

The other sides of the comparisons:

- the composed DiffusionGemma model in the same process, with the same
  weights. Both sides run one copy of the routing (the shared network call)
  and of the prediction, on separate modules and caches, so equality shows
  that the wrapper gives that code the right modules, not that the routing is
  right;
- transformers' own calls: the calls its generation makes
  (``_publisher_call`` of the port's tests) and its ``generate``, which use
  none of that code;
- the baseline recorded at the pinned commit from the composed model, cases
  ``diffusion_gemma`` and ``diffusion_gemma_sampler``, compared only where the
  environment is the recorded one (else skipped as not run).

Both sides of every comparison run the same attention and experts
implementations, which each test names and asserts: SDPA attention with the
eager experts (which take float64) unless it says otherwise, and
transformers' defaults (SDPA, ``"grouped_mm"``) for the baseline. Logits and
cached keys and values are compared bit for bit (``tests/support/bits.py``)
for these configurations and seeds, with one intra-op thread.
"""

import copy
import inspect
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from safetensors.torch import load_file, save_file
from torch import Tensor, nn
from transformers import PreTrainedModel
from transformers.models.diffusion_gemma import DiffusionGemmaForBlockDiffusion

from dlmkit._methods.method import BoundMethod, DiffusionMethod
from dlmkit._methods.presets import (
    DIFFUSION_GEMMA_VOCAB_SIZE,
    diffusion_gemma_method,
    diffusion_gemma_sampler,
    llada_method,
)
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models import (
    DiffusionGemmaModel,
    DiffusionLanguageModel,
    diffusion_gemma_config,
)
from dlmkit.models._prefix_cache import layer_lengths
from dlmkit.models.diffusion_gemma._network_call import DiffusionGemmaNetworkCall
from dlmkit.models.diffusion_gemma._plain_modeling import DiffusionGemmaWrapper
from dlmkit.objectives import InferenceOnlyObjective
from dlmkit.parameterizations import SoftmaxParameterization
from dlmkit.processes import UniformDiffusion
from dlmkit.registry import to_config
from dlmkit.samplers import DiffusionGemmaSampler, SamplerOutput
from dlmkit.types import DiffusionState
from tests.models.ports import test_diffusion_gemma as port
from tests.plain import test_diffusion_gemma_upstream as probe
from tests.plain.baseline import cases, record
from tests.plain.test_backbone_ends import _public_names
from tests.plain.test_diffusion_gemma_network_call import (
    DAMAGES,
    check_a_wrong_number_of_kept_keys_is_refused,
)
from tests.plain.test_transformer_mdlm import _compare_with_baseline
from tests.samplers import test_diffusion_gemma_sampler as port_sampler
from tests.support.bits import assert_same_bits

# Every warning fails these tests.
pytestmark = pytest.mark.filterwarnings("error")

V, W, C = port.V, port.W, port.C
LAYERS = len(port.LAYER_TYPES)


@pytest.fixture(autouse=True)
def _one_thread() -> Iterator[None]:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


@pytest.fixture(autouse=True)
def _own_global_generator() -> Iterator[None]:
    """Restore torch's global CPU generator after each test."""
    with torch.random.fork_rng(devices=[]):
        yield


# --- the pair: the composed model and the bound wrapper --------------------------


def upstream_of(network: DiffusionGemmaModel) -> DiffusionGemmaForBlockDiffusion:
    """transformers' model with the composed network's weights and its
    attention and experts implementations (the vision tower keeps random
    weights)."""
    upstream = port._publisher(network)
    upstream.set_attn_implementation(network.config._attn_implementation)
    upstream.set_experts_implementation(network.config._experts_implementation)
    return upstream


def pair(
    dtype: torch.dtype = torch.float64,
    attention: str = "sdpa",
    experts: str = "eager",
) -> tuple[DiffusionLanguageModel, DiffusionGemmaForBlockDiffusion, BoundMethod]:
    """The port's composed model, transformers' model with its network's
    weights, and the wrapper around the latter bound to the method."""
    model = port._model(dtype)
    network = cast(DiffusionGemmaModel, model.network)
    network.set_attn_implementation(attention)
    network.set_experts_implementation(experts)
    upstream = upstream_of(network)
    bound = diffusion_gemma_method(vocab_size=V).bind(DiffusionGemmaWrapper(upstream))
    for module in (network, bound.network):
        assert probe._implementations(module) == (attention, experts)
    return model, upstream, bound


def wrapper_of(bound: BoundMethod) -> DiffusionGemmaWrapper:
    network = bound.network
    assert isinstance(network, DiffusionGemmaWrapper)
    return network


def assert_same_prediction(actual: Any, expected: Any, what: str) -> None:
    for field in ("logits", "log_probs"):
        mine, theirs = getattr(actual, field), getattr(expected, field)
        assert mine is not None and theirs is not None, field
        assert_same_bits(mine, theirs, f"{what}: {field}")
        # Equal bits let a NaN match a NaN; none is expected here.
        assert not bool(theirs.isnan().any()), f"{what}: {field}"
    for field in ("x0", "log_score"):
        assert getattr(actual, field) is getattr(expected, field) is None


# --- the wrapper -----------------------------------------------------------------


def test_the_wrapper_declares_what_the_composed_network_declares() -> None:
    model, upstream, bound = pair()
    network, wrapper = cast(DiffusionGemmaModel, model.network), wrapper_of(bound)
    for name in (
        "capabilities",
        "cache_layer_types",
        "vocab_size",
        "reads_tokens",
        "reads_time",
        "state_type",
        "dtype",
    ):
        assert getattr(wrapper, name) == getattr(network, name), name
    assert dict(wrapper.state_inputs) == dict(network.state_inputs) == {}
    assert wrapper.config is upstream.config
    assert bound.config is upstream.config
    embedding = upstream.model.decoder.embed_tokens
    assert wrapper.get_input_embeddings() is embedding
    assert bound.get_input_embeddings() is embedding
    # transformers gives the encoder's module, with the same (tied) weight.
    assert cast(Any, upstream.get_input_embeddings()).weight is embedding.weight
    # transformers' generation builds the same cache.
    built, theirs = wrapper.new_cache(), port._publisher_cache(upstream)
    assert [type(layer) for layer in built.layers] == [
        type(layer) for layer in theirs.layers
    ]


def test_the_wrapper_is_a_module_that_holds_only_the_upstream_object() -> None:
    """An ``nn.Module`` without parameters, buffers or a saving of its own:
    its ``state_dict`` names the upstream object's tensors, the same ones,
    under ``upstream.``."""
    upstream = port._publisher(port._network())
    wrapper = DiffusionGemmaWrapper(upstream)
    assert dict(wrapper.named_children()) == {"upstream": upstream}
    assert not wrapper._parameters and not wrapper._buffers
    mine = wrapper.state_dict(keep_vars=True)
    theirs = upstream.state_dict(keep_vars=True)
    assert mine.keys() == {f"upstream.{name}" for name in theirs}
    assert all(mine[f"upstream.{name}"] is value for name, value in theirs.items())
    assert not isinstance(wrapper, PreTrainedModel)
    for name in ("save_pretrained", "from_pretrained", "generate"):
        assert not hasattr(wrapper, name), name


def test_the_call_is_the_shared_one_and_the_name_is_private() -> None:
    for name in ("cache_layer_types", "capabilities", "new_cache", "forward"):
        shared = vars(DiffusionGemmaNetworkCall)[name]
        assert vars(DiffusionGemmaWrapper)[name] is shared, name
        assert vars(DiffusionGemmaModel)[name] is shared, name
    for source, listed in _public_names().items():
        assert "DiffusionGemmaWrapper" not in listed, source


@pytest.mark.parametrize("training", [False, True])
def test_the_wrapper_takes_the_upstream_objects_mode(training: bool) -> None:
    """So that the bound object's own mode is the model's."""
    upstream = port._publisher(port._network()).train(training)
    wrapper = DiffusionGemmaWrapper(upstream)
    assert wrapper.training is training
    assert diffusion_gemma_method(vocab_size=V).bind(wrapper).training is training
    assert all(module.training is training for module in upstream.modules())


@pytest.mark.parametrize(
    "text",
    [{"use_bidirectional_attention": "all"}, {"is_causal": False}],
    ids=["bidirectional-all", "not-causal"],
)
def test_an_encoder_that_is_not_causal_is_refused(text: dict[str, Any]) -> None:
    """transformers builds the model; the wrapper refuses it with the
    composed network's message."""
    upstream = DiffusionGemmaForBlockDiffusion(probe._upstream_config(**text))
    with pytest.raises(ValueError, match=r"causal encoder") as raised:
        DiffusionGemmaWrapper(upstream)
    with pytest.raises(ValueError, match=r"causal encoder") as composed:
        port._config(**text)
    assert str(raised.value).startswith("DiffusionGemmaWrapper needs a causal")
    assert str(raised.value) == str(composed.value).replace(
        "DiffusionGemmaConfig", "DiffusionGemmaWrapper"
    )


def test_another_object_is_refused() -> None:
    network = port._network()
    upstream = port._publisher(network)
    holder = nn.Module()
    holder.model = upstream
    for other in (upstream.model, network, holder):
        with pytest.raises(TypeError, match=r"DiffusionGemmaForBlockDiffusion") as e:
            DiffusionGemmaWrapper(cast(Any, other))
        assert type(other).__name__ in str(e.value)


# --- layer_scalar ----------------------------------------------------------------


def _scalars(module: Any) -> list[float]:
    return [float(layer.layer_scalar) for layer in module.layers]


def test_the_layer_scalars_are_the_loaded_ones(tmp_path: Path) -> None:
    """The encoder's ``layer_scalar`` buffers, stored apart from the
    decoder's, are the checkpoint's under the wrapper."""
    probe._saved_upstream(tmp_path)
    loaded, info = probe._load(tmp_path)
    assert info["missing_keys"] == set()
    wrapper = DiffusionGemmaWrapper(loaded)
    assert _scalars(wrapper.encoder) == [0.25, 1.25, 2.25, 3.25]
    assert _scalars(wrapper.decoder) == [0.75, 1.75, 2.75, 3.75]


def test_a_checkpoint_without_the_encoders_layer_scalars_is_reported_not_repaired(
    tmp_path: Path,
) -> None:
    """transformers reports the encoder's absent ``layer_scalar`` buffers as
    missing keys, and its rule initialises only the decoder's. The wrapper
    writes nothing: whatever the buffers hold stays (here a value set by the
    test, since what the load left there is not defined)."""
    probe._saved_upstream(tmp_path)
    file = tmp_path / "model.safetensors"
    stored = load_file(file)
    absent = {
        name
        for name in stored
        if name.startswith("model.encoder.language_model.")
        and name.endswith(".layer_scalar")
    }
    assert len(absent) == LAYERS
    kept = {name: value for name, value in stored.items() if name not in absent}
    save_file(kept, file, metadata={"format": "pt"})
    loaded, info = probe._load(tmp_path, experts_implementation="eager")
    assert info["missing_keys"] == absent
    assert info["unexpected_keys"] == set() and info["mismatched_keys"] == set()
    with torch.no_grad():
        for layer in loaded.model.encoder.language_model.layers:
            cast(Tensor, layer.layer_scalar).fill_(7.0)
    bound = diffusion_gemma_method(vocab_size=V).bind(DiffusionGemmaWrapper(loaded))
    with torch.no_grad():
        bound.predict(port._state(port._tokens(2, 5 + C, seed=60), 5))
    assert _scalars(wrapper_of(bound).encoder) == [7.0] * LAYERS
    assert "layer_scalar" in (DiffusionGemmaWrapper.__doc__ or "")


# --- the method and the sampler --------------------------------------------------


def test_the_method_has_the_composed_presets_process_and_parameterization() -> None:
    """The components of ``diffusion_gemma_config``, but for the objective:
    ``InferenceOnlyObjective``, which refuses the loss itself, where the
    composed preset holds ``D3PMObjective``, whose state the network
    refuses."""
    method = diffusion_gemma_method()
    config = diffusion_gemma_config()
    assert to_config(method.process) == config.process
    assert to_config(method.parameterization) == config.parameterization
    assert isinstance(method.process, UniformDiffusion)
    assert method.process.vocab_size == DIFFUSION_GEMMA_VOCAB_SIZE == 262144
    assert isinstance(method.parameterization, SoftmaxParameterization)
    assert type(method.objective) is InferenceOnlyObjective
    assert to_config(method.objective) == to_config(InferenceOnlyObjective())
    assert method.time_input == "t"


def test_the_method_is_rebuilt_from_its_components_configurations() -> None:
    """A method built from the configurations of the preset's components is
    the same method: the same classes, configurations and instance
    attributes, so nothing of the preset is held outside what a component's
    configuration describes."""
    method = diffusion_gemma_method(vocab_size=V)
    rebuilt = DiffusionMethod(
        UniformDiffusion.from_config(to_config(method.process)),
        SoftmaxParameterization.from_config(to_config(method.parameterization)),
        InferenceOnlyObjective.from_config(to_config(method.objective)),
        time_input=method.time_input,
    )
    for name in ("process", "parameterization", "objective"):
        mine, theirs = getattr(rebuilt, name), getattr(method, name)
        assert type(mine) is type(theirs), name
        assert to_config(mine) == to_config(theirs), name
        assert vars(mine).keys() == vars(theirs).keys(), name
    assert vars(rebuilt.objective) == vars(method.objective)


def test_the_sampler_is_the_routine_with_its_published_settings() -> None:
    assert to_config(diffusion_gemma_sampler()) == to_config(DiffusionGemmaSampler())


@pytest.fixture
def watched() -> Iterator[tuple[BoundMethod, list[str]]]:
    """A bound wrapper whose upstream encoder and decoder record their
    calls."""
    _, _, bound = pair()
    wrapper = wrapper_of(bound)
    calls: list[str] = []
    handles = [
        wrapper.encoder.register_forward_pre_hook(lambda *_: calls.append("encoder")),
        wrapper.decoder.register_forward_pre_hook(lambda *_: calls.append("decoder")),
    ]
    yield bound, calls
    for handle in handles:
        handle.remove()


def test_the_loss_is_refused_by_the_objective(
    watched: tuple[BoundMethod, list[str]],
) -> None:
    bound, calls = watched
    batch = {"input_ids": port._tokens(2, 5 + C, seed=61)}
    for loss in (
        lambda: bound(**batch),
        lambda: bound.method.loss(bound.model, batch),
    ):
        with pytest.raises(ValueError, match=r"for inference only: its objective"):
            loss()
    assert calls == []


class _PeftModel(nn.Module):
    """A stand-in for PEFT's ``PeftModel`` (its ``get_base_model``)."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.base_model = model

    def get_base_model(self) -> nn.Module:
        return self.base_model


@pytest.mark.parametrize("adapted", [False, True], ids=["bare", "peft"])
def test_the_upstream_model_without_the_wrapper_is_refused_before_it_runs(
    adapted: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """transformers' model declares none of DLMKit's capabilities, and a
    ``PeftModel`` is seen as the model inside it. ``bind`` accepts both (the
    objective computes nothing and requires nothing); the prediction of the
    network's one state, with and without a cache, and the sampler refuse
    them before the model runs, the sampler before any draw."""
    upstream = port._publisher(port._network())
    calls: list[str] = []
    for part in (upstream, upstream.model.encoder, upstream.model.decoder):
        part.register_forward_pre_hook(lambda *_: calls.append("forward"))
    model: nn.Module = upstream
    if adapted:
        monkeypatch.setitem(
            sys.modules, "peft", cast(Any, SimpleNamespace(PeftModel=_PeftModel))
        )
        model = _PeftModel(upstream)
    bound = diffusion_gemma_method(vocab_size=V).bind(model)
    state = port._state(port._tokens(2, 5 + C, seed=62), 5)
    for options in ({}, {"cache": port._publisher_cache(upstream), "commit_until": 5}):
        with pytest.raises(
            IncompatibleComponentsError, match=r"DiffusionGemmaForBlockDiffusion"
        ):
            bound.predict(state, **cast(Any, options))
    generator = torch.Generator().manual_seed(0)
    before = generator.get_state()
    with pytest.raises(
        IncompatibleComponentsError,
        match=r"DiffusionGemmaForBlockDiffusion declares none in its capabilities",
    ):
        diffusion_gemma_sampler().sample(
            bound,
            prompt_ids=port._tokens(2, 5, seed=62),
            seq_len=5 + 256,
            generator=generator,
        )
    assert torch.equal(generator.get_state(), before)
    assert calls == []


def test_a_vocabulary_or_a_method_that_does_not_fit_is_refused_at_bind() -> None:
    wrapper = DiffusionGemmaWrapper(port._publisher(port._network()))
    with pytest.raises(IncompatibleComponentsError, match=r"vocab_size 97"):
        diffusion_gemma_method().bind(wrapper)
    with pytest.raises(IncompatibleComponentsError, match=r"outside \[0, 97\)"):
        llada_method().bind(wrapper)


# --- predictions -----------------------------------------------------------------


@pytest.mark.parametrize("attention", ["sdpa", "eager"])
@pytest.mark.parametrize(("dtype", "experts"), port.IMPLEMENTATIONS)
@pytest.mark.parametrize("prompt", [5, 13], ids=["inside", "beyond"])
def test_uncached_predictions(
    prompt: int, dtype: torch.dtype, experts: str, attention: str
) -> None:
    """Without a cache: the composed model's prediction, and the logits of
    transformers' generation calls at every position (for the clean ones its
    encoder's last hidden state through its output layer and soft cap)."""
    model, upstream, bound = pair(dtype, attention, experts)
    tokens = port._tokens(2, prompt + C, seed=63)
    state = port._state(tokens, prompt)
    with torch.no_grad():
        mine = bound.predict(state)
        assert_same_prediction(mine, model.predict(state), "composed")
    logits = cast(Tensor, mine.logits)
    encoder, canvas = port._publisher_call(
        upstream,
        port._publisher_cache(upstream),
        tokens[:, :prompt],
        tokens[:, prompt:],
    )
    assert_same_bits(logits[:, :prompt], encoder, "clean positions")
    assert_same_bits(logits[:, prompt:], canvas, "canvas")


@pytest.mark.parametrize("attention", ["sdpa", "eager"])
@pytest.mark.parametrize(("dtype", "experts"), port.IMPLEMENTATIONS)
@pytest.mark.parametrize(
    ("prompt", "canvas"),
    [(3, 6), (20, 6), (12, 12)],
    ids=["grows-past-window", "canvas-shorter", "canvas-longer"],
)
def test_cached_canvases(
    prompt: int, canvas: int, dtype: torch.dtype, experts: str, attention: str
) -> None:
    """Three canvases on the wrapper's cache, each committing its clean
    prefix, the second with an estimate: the predictions and what the caches
    hold are the composed model's and those of transformers' generation
    calls."""
    model, upstream, bound = pair(dtype, attention, experts)
    network = cast(DiffusionGemmaModel, model.network)
    tokens = port._tokens(2, prompt + 3 * canvas, seed=64)
    ours, theirs = wrapper_of(bound).new_cache(), network.new_cache()
    reference = port._publisher_cache(upstream)
    for index in range(3):
        clean = prompt + index * canvas
        end = clean + canvas
        past = reference.get_seq_length()
        options: dict[str, Any] = {}
        condition = None
        if index == 1:
            estimate = torch.randn(
                2, canvas, V, generator=torch.Generator().manual_seed(65)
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
        assert_same_prediction(mine, composed, f"canvas {index}")
        logits, written = cast(Tensor, mine.logits), clean - past
        assert_same_bits(logits[:, :written], encoder, f"clean {index}")
        assert_same_bits(logits[:, written:], canvas_logits, f"canvas {index}")
        assert layer_lengths(ours) == [clean] * LAYERS
        held = probe._snapshot(ours)
        probe._assert_unchanged_pair(held, probe._snapshot(theirs))
        probe._assert_unchanged_pair(held, probe._snapshot(reference))


@pytest.mark.parametrize("form", ["none", "every", "mixed"])
@pytest.mark.parametrize("dtype", probe.DTYPES, ids=str)
def test_the_self_conditioning_forms(form: str, dtype: torch.dtype) -> None:
    """Through ``predict``: no estimate (``-inf`` rows), one in every row, and
    a batch that mixes them, against the composed model and transformers'
    calls given the forms written here."""
    model, upstream, bound = pair(dtype)
    tokens = port._tokens(2, 5 + C, seed=66)
    condition = probe._conditions(dtype)[form]
    options: dict[str, Any] = {}
    if form != "none":
        options["self_conditioning_logits"] = condition[:, 5:].clone()
    if form == "mixed":
        options["self_conditioning_logits"][0] = 0.0
        options["self_conditioning_mask"] = torch.tensor([False, True])
    _, canvas = port._publisher_call(
        upstream,
        port._publisher_cache(upstream),
        tokens[:, :5],
        tokens[:, 5:],
        **options,
    )
    state = port._state(tokens, 5, condition)
    with torch.no_grad():
        mine = bound.predict(state)
        assert_same_prediction(mine, model.predict(state), form)
    assert_same_bits(cast(Tensor, mine.logits)[:, 5:], canvas, form)


@pytest.mark.parametrize("prompt", [5, 13], ids=["inside", "beyond"])
def test_calls_that_write_nothing_leave_the_cache_unchanged(prompt: int) -> None:
    """Repeated reads with and without an estimate, and a refused commit of
    the canvas: every layer's length, keys and values keep their bits."""
    model, _, bound = pair()
    tokens = port._tokens(2, prompt + C, seed=67)
    estimate = torch.randn(
        2, prompt + C, V, generator=torch.Generator().manual_seed(68)
    ).to(torch.float64)
    ours = wrapper_of(bound).new_cache()
    theirs = cast(DiffusionGemmaModel, model.network).new_cache()
    with torch.no_grad():
        for one, cache in ((bound, ours), (model, theirs)):
            one.predict(port._state(tokens, prompt), cache=cache, commit_until=prompt)
        before = probe._snapshot(ours)
        for condition in (None, estimate, None, estimate):
            state = port._state(tokens, prompt, condition)
            mine = bound.predict(state, cache=ours)
            probe._assert_unchanged(ours, before)
            assert_same_prediction(mine, model.predict(state, cache=theirs), "read")
        with pytest.raises(ValueError, match=r"fewer than the commit point"):
            bound.predict(
                port._state(tokens, prompt), cache=ours, commit_until=prompt + C
            )
    probe._assert_unchanged(ours, before)


# --- refusals and failures -------------------------------------------------------


@pytest.mark.parametrize("name", list(port.REFUSALS))
def test_a_state_of_another_form_is_refused_as_by_the_composed_network(
    watched: tuple[BoundMethod, list[str]], name: str
) -> None:
    """Before the upstream encoder or decoder runs, with the composed
    network's message."""
    bound, calls = watched
    match, inputs = port.REFUSALS[name]
    arguments: dict[str, Any] = {
        "input_ids": port._tokens(2, port.L, seed=69),
        "timestep": port._time(5, port.L),
        "attention_mask": port._structure(5, port.L).expand(2, 1, port.L, port.L),
        "position_ids": torch.arange(port.L)[None],
        **inputs(),
    }
    messages = []
    for network in (wrapper_of(bound), port._network()):
        with torch.no_grad(), pytest.raises(ValueError, match=match) as raised:
            network(**arguments)
        messages.append(str(raised.value))
    assert messages[0] == messages[1]
    assert calls == []


@pytest.mark.parametrize("form", port.OTHER_FORMS)
def test_a_cache_of_another_form_is_refused_before_any_write(
    watched: tuple[BoundMethod, list[str]], form: str
) -> None:
    """Through the bound object: a cache without layers, plain layers,
    another window, another order, a layer fewer, a layer recording its
    past."""
    bound, calls = watched
    cache = port._other_caches()[form]
    state = port._state(port._tokens(2, 5 + C, seed=70), 5)
    with torch.no_grad(), pytest.raises(ValueError, match=r"new_cache") as raised:
        bound.predict(state, cache=cache, commit_until=5)
    assert "DiffusionGemmaWrapper.new_cache()" in str(raised.value)
    assert calls == []
    assert layer_lengths(cache) == [0] * len(cache.layers)


def test_a_time_per_row_and_a_cache_under_another_rotary_embedding_are_refused() -> (
    None
):
    _, _, bound = pair()
    tokens = port._tokens(2, 5 + C, seed=71)
    with torch.no_grad(), pytest.raises(ValueError, match=r"one time per position"):
        bound.predict(DiffusionState(x=tokens, t=torch.full((2,), 0.5)))
    upstream = port._publisher(port._network(rope_parameters=port.OTHER_ROPE))
    other = diffusion_gemma_method(vocab_size=V).bind(DiffusionGemmaWrapper(upstream))
    wrapper = wrapper_of(other)
    assert "prefix_cache" not in wrapper.capabilities
    state = port._state(tokens, 5)
    with torch.no_grad():
        other.predict(state)
        with pytest.raises(IncompatibleComponentsError, match=r"prefix_cache"):
            other.predict(state, cache=wrapper.new_cache())
    with pytest.raises(IncompatibleComponentsError, match=r"prefix_cache"):
        diffusion_gemma_sampler().check(cast(Any, other))
    DiffusionGemmaSampler(use_cache=False).check(cast(Any, other))


@pytest.mark.parametrize(
    ("clean", "commit"),
    [(7, 3), (7, None), (13, 6), (13, None)],
    ids=["below-window", "below-window-none", "past-window", "past-window-none"],
)
def test_writes_that_are_not_committed(clean: int, commit: int | None) -> None:
    """Below the window the rest is cut back; past it transformers' ``crop``
    refuses, and the error carries the note to discard the cache."""
    _, _, bound = pair()
    cache = wrapper_of(bound).new_cache()
    state = port._state(port._tokens(2, clean + C, seed=72), clean)
    with torch.no_grad():
        if clean < W:
            bound.predict(state, cache=cache, commit_until=commit)
            assert layer_lengths(cache) == [commit or 0] * LAYERS
            return
        with pytest.raises(RuntimeError, match=r"crop") as raised:
            bound.predict(state, cache=cache, commit_until=commit)
    assert any("discard it" in note for note in raised.value.__notes__)
    assert layer_lengths(cache) == [clean] * LAYERS


@pytest.mark.parametrize("clean", [7, 13], ids=["below-window", "past-window"])
def test_a_failure_after_the_write(clean: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Below the window the cache is back bit for bit; past it the error
    carries the note."""
    _, _, bound = pair()
    wrapper = wrapper_of(bound)
    tokens = port._tokens(2, clean + C, seed=73)
    cache = wrapper.new_cache()

    def fail(*_: Any, **__: Any) -> Any:
        raise RuntimeError("the decoder failed")

    with torch.no_grad():
        first = port._state(tokens[:, : 3 + C], 3)
        bound.predict(first, cache=cache, commit_until=3)
        before = probe._snapshot(cache)
        monkeypatch.setattr(wrapper.decoder, "forward", fail)
        with pytest.raises(RuntimeError, match=r"the decoder failed") as raised:
            bound.predict(port._state(tokens, clean), cache=cache, commit_until=clean)
    if clean < W:
        probe._assert_unchanged(cache, before)
        assert not getattr(raised.value, "__notes__", [])
    else:
        assert any("discard it" in note for note in raised.value.__notes__)


def test_a_write_of_the_wrong_length_is_refused_and_undone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An encoder that writes into another cache than the one it is given."""
    _, _, bound = pair()
    wrapper = wrapper_of(bound)
    tokens = port._tokens(2, 13 + C, seed=74)
    cache = wrapper.new_cache()
    original = wrapper.encoder.forward

    def forgetful(*args: Any, **kwargs: Any) -> Any:
        kwargs["cache"] = wrapper.new_cache()
        kwargs["attention_mask"] = None
        return original(*args, **kwargs)

    with torch.no_grad():
        first = port._state(tokens[:, : 6 + C], 6)
        bound.predict(first, cache=cache, commit_until=6)
        before = probe._snapshot(cache)
        monkeypatch.setattr(wrapper.encoder, "forward", forgetful)
        with pytest.raises(ValueError, match=r"after writing, the cache must report"):
            bound.predict(port._state(tokens, 13), cache=cache, commit_until=13)
    probe._assert_unchanged(cache, before)


@pytest.mark.parametrize("clean", [5, 13], ids=["below-window", "past-window"])
@pytest.mark.parametrize("name", list(DAMAGES))
def test_a_wrong_number_of_kept_keys_is_refused(clean: int, name: str) -> None:
    _, _, bound = pair()
    check_a_wrong_number_of_kept_keys_is_refused(bound, clean, name)


# --- the sampler -----------------------------------------------------------------


def _sample(
    model: Any, prompt: Tensor, canvases: int, seed: int, options: dict[str, Any]
) -> tuple[SamplerOutput, Tensor]:
    generator = torch.Generator().manual_seed(seed)
    output = DiffusionGemmaSampler(**options).sample(
        model,
        prompt_ids=prompt,
        seq_len=prompt.shape[1] + canvases * C,
        generator=generator,
    )
    return output, generator.get_state()


def _an_eos_of_the_first_row(tokens: Tensor, prompt: int) -> int:
    """A token the first row generates in its first canvas and the second
    row never does."""
    first, second = tokens[0, prompt : prompt + C], tokens[1, prompt:]
    return next(int(t) for t in first if int(t) not in second.tolist())


@pytest.mark.parametrize("use_cache", [True, False], ids=["cache", "no-cache"])
@pytest.mark.parametrize("rule", ["no-eos", "one-row-ends", "every-row-ends"])
@pytest.mark.parametrize("prompt", [5, 13], ids=["inside", "beyond"])
def test_the_samples(prompt: int, rule: str, use_cache: bool) -> None:
    """Three canvases in float64: the tokens and the number of calls are
    those of transformers' ``generate``, and with the lengths and the
    generator's state afterwards those of the composed model."""
    model, upstream, bound = pair()
    prompt_ids = port._tokens(2, prompt, seed=75)
    options = port_sampler._options(6, use_cache=use_cache)
    free, _ = _sample(model, prompt_ids, 3, 76, options)
    if rule == "one-row-ends":
        options["eos_token_id"] = [
            _an_eos_of_the_first_row(free.tokens, prompt),
            port_sampler.NO_EOS,
        ]
    elif rule == "every-row-ends":
        ends = free.tokens[:, prompt : prompt + C].flatten().tolist()
        options["eos_token_id"] = sorted(set(ends))
    mine, state = _sample(bound, prompt_ids, 3, 76, options)
    composed, composed_state = _sample(model, prompt_ids, 3, 76, options)
    expected, calls, _ = port_sampler._routine(upstream, prompt_ids, 3, 76, options)
    assert torch.equal(mine.tokens, expected)
    assert mine.nfe == calls == composed.nfe == (6 if rule == "every-row-ends" else 18)
    assert torch.equal(mine.tokens, composed.tokens)
    assert torch.equal(state, composed_state)
    if rule == "no-eos":
        assert mine.lengths is None and composed.lengths is None
        return
    assert mine.lengths is not None and composed.lengths is not None
    assert torch.equal(mine.lengths, composed.lengths)
    full = prompt + 3 * C
    assert (int(mine.lengths[0]) < full, int(mine.lengths[1]) < full) == (
        True,
        rule == "every-row-ends",
    )


@pytest.mark.parametrize("experts", ["grouped_mm", "eager"])
def test_the_samples_in_bfloat16(experts: str) -> None:
    """With the cache, past the window: ``generate``'s tokens and calls."""
    model, upstream, bound = pair(torch.bfloat16, experts=experts)
    prompt_ids = port._tokens(2, 5, seed=75)
    options = port_sampler._options(6)
    mine, state = _sample(bound, prompt_ids, 3, 77, options)
    composed, composed_state = _sample(model, prompt_ids, 3, 77, options)
    expected, calls, _ = port_sampler._routine(upstream, prompt_ids, 3, 77, options)
    assert torch.equal(mine.tokens, expected)
    assert torch.equal(mine.tokens, composed.tokens)
    assert mine.nfe == calls == composed.nfe
    assert torch.equal(state, composed_state)


# --- the upstream object under the wrapper ---------------------------------------


def test_upstream_is_untouched_by_wrapping_binding_predicting_and_sampling() -> None:
    """After each of the four steps, ``generate`` gives the tokens it gave
    before; after all of them (the sampler with and without the EOS rule and
    the cache, a refused loss and a failed write among them) every submodule
    has the same attributes, hooks, parameters and buffers as the same
    objects, the same mode and bits, and the configurations the same values."""
    upstream = port._publisher(port._network())
    prompt = port._tokens(2, 5, seed=78)
    expected = probe._generate(upstream, prompt)
    attributes = probe._attributes(upstream)
    tensors = {
        name: tensor.detach().clone()
        for name, tensor in (*upstream.named_parameters(), *upstream.named_buffers())
    }

    def settings() -> Any:
        generation = cast(Any, upstream.generation_config)
        return copy.deepcopy((upstream.config.to_dict(), generation.to_dict()))

    configured = settings()
    signature = inspect.signature(upstream.forward)

    def unchanged(step: str) -> None:
        assert torch.equal(probe._generate(upstream, prompt), expected), step

    wrapper = DiffusionGemmaWrapper(upstream)
    unchanged("wrapped")
    bound = diffusion_gemma_method(vocab_size=V).bind(wrapper)
    unchanged("bound")
    tokens = port._tokens(2, 13 + C, seed=79)
    with torch.no_grad():
        bound.predict(port._state(tokens, 13))
        cache = wrapper.new_cache()
        bound.predict(port._state(tokens[:, : 5 + C], 5), cache=cache, commit_until=5)
        bound.predict(port._state(tokens[:, : 5 + C], 5), cache=cache)
        with pytest.raises(RuntimeError, match=r"crop"):
            bound.predict(port._state(tokens, 13), cache=cache)
    unchanged("predicted")
    with pytest.raises(ValueError, match=r"for inference only"):
        bound(input_ids=tokens)
    for index, use_cache in enumerate((True, False)):
        for eos in (None, [1, 2, 3]):
            options = port_sampler._options(4, use_cache=use_cache, eos_token_id=eos)
            _sample(bound, prompt, 3, 80 + index, options)
            unchanged(f"sampled, use_cache={use_cache}, eos={eos}")

    assert type(upstream).forward is DiffusionGemmaForBlockDiffusion.forward
    assert "forward" not in vars(upstream)
    assert inspect.signature(upstream.forward) == signature
    assert probe._same_objects(probe._attributes(upstream), attributes)
    assert not any(module.training for module in upstream.modules())
    after = dict((*upstream.named_parameters(), *upstream.named_buffers()))
    assert after.keys() == tensors.keys()
    for name, tensor in tensors.items():
        assert_same_bits(after[name].detach(), tensor, name)
    assert settings() == configured


def test_the_upstream_object_saves_and_reloads_after_the_wrapper_was_used(
    tmp_path: Path,
) -> None:
    """Saved through the upstream object after predicting and sampling: the
    tensors of a save from before the wrapping, read back with nothing
    missing, unexpected or mismatched, on which a new wrapper predicts the
    same bits. Float32, SDPA attention, eager experts."""
    _, upstream, _ = pair(torch.float32)
    upstream.save_pretrained(tmp_path / "before")
    bound = diffusion_gemma_method(vocab_size=V).bind(DiffusionGemmaWrapper(upstream))
    state = port._state(port._tokens(2, 13 + C, seed=81), 13)
    with torch.no_grad():
        expected = bound.predict(state)
    _sample(bound, port._tokens(2, 5, seed=82), 2, 83, port_sampler._options(3))
    upstream.save_pretrained(tmp_path / "after")
    before = load_file(tmp_path / "before" / "model.safetensors")
    after = load_file(tmp_path / "after" / "model.safetensors")
    assert after.keys() == before.keys()
    for name, tensor in before.items():
        assert_same_bits(after[name], tensor, name)
    loaded, info = probe._load(tmp_path / "after", experts_implementation="eager")
    assert info == {
        "missing_keys": set(),
        "unexpected_keys": set(),
        "mismatched_keys": set(),
        "error_msgs": [],
    }
    theirs = upstream.state_dict()
    for name, tensor in loaded.state_dict().items():
        assert_same_bits(tensor, theirs[name], name)
    again = diffusion_gemma_method(vocab_size=V).bind(DiffusionGemmaWrapper(loaded))
    for one in (again, bound):
        assert probe._implementations(one.network) == ("sdpa", "eager")
    with torch.no_grad():
        assert_same_prediction(again.predict(state), expected, "reloaded")


# --- the baseline recorded at the pinned commit -----------------------------------

BASELINE: dict[str, tuple[int, Callable[[Any], record.Outputs]]] = probe.PROCEDURES
"""The seed of each case's model and its recorded procedure, for a composed
model or a bound object."""


def _baseline_pair(case: str) -> tuple[DiffusionLanguageModel, BoundMethod]:
    """The case's composed model and the bound wrapper with its weights, both
    with the implementations the baseline was recorded with: transformers'
    defaults."""
    model, probed = probe._baseline_pair(BASELINE[case][0])
    wrapper = DiffusionGemmaWrapper(cast(Any, probed.network).upstream)
    bound = diffusion_gemma_method(vocab_size=cases.VOCAB).bind(wrapper)
    for network in (model.network, wrapper):
        assert probe._implementations(network) == ("sdpa", "grouped_mm")
    return model, bound


@pytest.mark.parametrize("case", list(BASELINE))
def test_the_baseline_procedures_are_the_composed_models(case: str) -> None:
    """In this process, so in any environment. The samples hold the tokens,
    the number of calls, the lengths and the generator's state."""
    procedure = BASELINE[case][1]
    model, bound = _baseline_pair(case)
    with record.one_thread():
        composed, mine = procedure(model.eval()), procedure(bound.eval())
    assert sorted(mine.tensors) == sorted(composed.tensors)
    for key, value in composed.tensors.items():
        assert_same_bits(mine.tensors[key], value, key)
    assert mine.values == composed.values


@pytest.mark.recorded_environment
@pytest.mark.parametrize("case", list(BASELINE))
def test_the_bound_wrapper_matches_the_baseline(case: str) -> None:
    _, bound = _baseline_pair(case)
    with record.one_thread():
        outputs = BASELINE[case][1](bound.eval())
    _compare_with_baseline(case, outputs)
