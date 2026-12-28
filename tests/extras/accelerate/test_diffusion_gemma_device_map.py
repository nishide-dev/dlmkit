"""transformers' ``DiffusionGemmaForBlockDiffusion`` read with ``device_map``
predicts and samples through DLMKit's private ``DiffusionGemmaWrapper`` as the
same checkpoint read without one, bit for bit, at a tiny size with random
weights on the CPU (float32, SDPA attention, eager experts, one thread).

The wrapper calls the text encoder, the decoder and the output layer, never
the ``forward`` of the upstream object, its base model or its encoder with
vision, so a hook that Accelerate puts there does not run. The hooks that load
an offloaded layer are on the layer and the modules inside it: the tests
record what is loaded from the disk during a call. The vision tower, which the
text call does not use, stays on the disk.

The maps on the disk keep to a condition of transformers' class: the
encoder's and the decoder's layer of one index share their weights, so both go
to the disk (with one of the two there, the load or the first call fails, in
separate runs). The token embeddings and the output layer share one weight
too, and the maps that put it on the disk put all of them there.

The decoder embeds a self-conditioning estimate with the token embedding's
weight, which it reads outside the embedding's own call, where no hook has
loaded it: on the CPU the product with the placeholder is uninitialised memory,
without an error. The last tests check that the wrapper
refuses an estimate there before either stack runs or the cache is
modified, that they predict without one, and that a placement whose hook loads
the whole decoder is not refused.

The map with the layers on the disk is why the extra ``accelerate`` requires
1.15.0: some earlier releases mix up the tied weights there and give a layer
the weight of another. Of the releases run, 1.7.0, 1.8.0, 1.10.0, 1.13.0 and
1.14.0 failed, and 1.15.0 and 1.16.0 passed; the others were not run.

Only the CPU and the disk are exercised, and inference only.
"""

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast

import pytest
import torch
from accelerate import cpu_offload, dispatch_model
from accelerate.hooks import ModelHook, SequentialHook, add_hook_to_module
from accelerate.utils import OffloadedWeightsLoader
from accelerate.utils.modeling import get_state_dict_offloaded_model
from torch import Tensor
from transformers.models.diffusion_gemma import DiffusionGemmaForBlockDiffusion

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods.method import BoundMethod
from dlmkit.methods.presets import diffusion_gemma_method
from dlmkit.models.diffusion_gemma.modeling_diffusion_gemma import DiffusionGemmaWrapper
from dlmkit.samplers import DiffusionGemmaSampler
from tests.support import small_diffusion_gemma as small
from tests.support.bits import assert_same_bits

# The suite's configuration does not turn warnings into errors; this does.
pytestmark = pytest.mark.filterwarnings("error")

V, C = small.V, small.C
LAYERS = len(small.LAYER_TYPES)

ENCODER, DECODER = "model.encoder.language_model", "model.decoder"
VISION = ("model.encoder.vision_tower", "model.encoder.embed_vision")


@pytest.fixture(autouse=True)
def _one_thread() -> Iterator[None]:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        yield
    torch.set_num_threads(threads)


def implementations(bound: BoundMethod) -> set[tuple[str | None, str | None]]:
    """The attention and experts implementations of the encoder and of the
    decoder."""
    parts = (wrapper_of(bound).encoder, wrapper_of(bound).decoder)
    configs = [cast(Any, part).config for part in parts]
    return {(c._attn_implementation, c._experts_implementation) for c in configs}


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


def snapshot(cache: Any) -> list[tuple[int, Tensor, Tensor]]:
    """Every layer's reported length, keys and values, copied."""
    return [
        (layer.get_seq_length(), layer.keys.clone(), layer.values.clone())
        for layer in cache.layers
    ]


def options(steps: int, **changes: Any) -> dict[str, Any]:
    """The sampler's arguments for a run of ``steps`` steps per canvas."""
    return {
        "num_steps": steps,
        "canvas_length": C,
        "eos_token_id": None,
        "pad_token_id": 0,
        **changes,
    }


def disk_map(model: DiffusionGemmaForBlockDiffusion, layers: bool) -> dict[str, str]:
    """The vision tower on the disk and, with ``layers``, the second layer of
    the encoder and of the decoder; every other module on the CPU."""
    placed = dict.fromkeys(VISION, "disk") | {"lm_head": "cpu"}
    for part in (ENCODER, DECODER):
        for name, _ in model.get_submodule(part).named_children():
            if name == "layers":
                for index in range(LAYERS):
                    disk = layers and index == 1
                    placed[f"{part}.layers.{index}"] = "disk" if disk else "cpu"
            else:
                placed[f"{part}.{name}"] = "cpu"
    return placed


MAPS: dict[str, Callable[[DiffusionGemmaForBlockDiffusion], Any]] = {
    "cpu": lambda model: "cpu",
    "vision-on-disk": lambda model: disk_map(model, layers=False),
    "layers-on-disk": lambda model: disk_map(model, layers=True),
}


def bind(upstream: DiffusionGemmaForBlockDiffusion) -> BoundMethod:
    bound = diffusion_gemma_method(vocab_size=V).bind(DiffusionGemmaWrapper(upstream))
    assert implementations(bound) == {("sdpa", "eager")}
    return bound


def read(path: Path, **options: Any) -> DiffusionGemmaForBlockDiffusion:
    """The checkpoint read with nothing missing, unexpected or mismatched."""
    model, info = cast(
        tuple[DiffusionGemmaForBlockDiffusion, dict[str, Any]],
        DiffusionGemmaForBlockDiffusion.from_pretrained(
            path, output_loading_info=True, experts_implementation="eager", **options
        ),
    )
    assert not any(info.values()), info
    assert model.dtype == torch.float32 and not model.training
    return model


@pytest.fixture(params=list(MAPS))
def mapped(
    request: pytest.FixtureRequest, tmp_path: Path
) -> tuple[str, BoundMethod, BoundMethod]:
    """The name of the map, and the checkpoint read with it and read whole,
    each in a bound wrapper."""
    upstream = small.upstream(torch.float32)
    upstream.save_pretrained(tmp_path / "model")
    placed = MAPS[request.param](upstream)
    model = read(
        tmp_path / "model", device_map=placed, offload_folder=str(tmp_path / "offload")
    )
    if isinstance(placed, dict):
        assert cast(Any, model).hf_device_map == placed
    return request.param, bind(model), bind(read(tmp_path / "model"))


@pytest.fixture
def loads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The names of the tensors Accelerate reads from the disk, in order."""
    names: list[str] = []
    original = OffloadedWeightsLoader.__getitem__

    def recording(self: OffloadedWeightsLoader, key: str) -> Any:
        names.append(key)
        return original(self, key)

    monkeypatch.setattr(OffloadedWeightsLoader, "__getitem__", recording)
    return names


def on_disk(upstream: DiffusionGemmaForBlockDiffusion) -> set[str]:
    """The parameters that are placeholders until a call loads them."""
    return {n for n, p in upstream.named_parameters(remove_duplicate=False)
            if p.device.type == "meta"}  # fmt: skip


def vision_names(names: set[str] | list[str]) -> set[str]:
    return {name for name in names if name.startswith(VISION)}


def states() -> dict[str, Any]:
    """A clean prefix inside the window and one beyond it, each without an
    estimate and with one in every row."""
    found = {}
    for where, prompt in (("inside", 5), ("beyond", 13)):
        tokens = small.tokens(2, prompt + C, seed=63)
        estimate = torch.randn(
            2, prompt + C, V, generator=torch.Generator().manual_seed(65)
        )
        found[where] = small.state(tokens, prompt)
        found[f"{where}, estimate"] = small.state(tokens, prompt, estimate)
    return found


def check_what_was_loaded(
    name: str, upstream: DiffusionGemmaForBlockDiffusion, loads: list[str]
) -> None:
    """Each called layer that is on the disk was loaded whole, by the
    wrapper's direct calls, and nothing of the vision tower was."""
    offloaded = on_disk(upstream)
    assert vision_names(loads) == set()
    assert bool(vision_names(offloaded)) == (name != "cpu")
    text = offloaded - vision_names(offloaded)
    assert bool(text) == (name == "layers-on-disk")
    assert text <= set(loads)
    for part in (ENCODER, DECODER) if text else ():
        assert any(key.startswith(f"{part}.layers.1.") for key in text)


def test_the_predictions_are_those_of_the_model_read_whole(
    mapped: tuple[str, BoundMethod, BoundMethod], loads: list[str]
) -> None:
    name, bound, whole = mapped
    upstream = wrapper_of(bound).upstream
    before = on_disk(upstream)
    for what, state in states().items():
        loads.clear()
        with torch.no_grad():
            assert_same_prediction(bound.predict(state), whole.predict(state), what)
        check_what_was_loaded(name, upstream, loads)
        # What a call loaded is a placeholder again after it.
        assert on_disk(upstream) == before
    weights = cast(dict[str, Tensor], get_state_dict_offloaded_model(upstream))
    expected = wrapper_of(whole).upstream.state_dict()
    assert sorted(weights) == sorted(expected)
    for key, value in expected.items():
        assert_same_bits(weights[key], value, key)


@pytest.mark.parametrize("use_cache", [True, False], ids=["cache", "no-cache"])
def test_the_samples_are_those_of_the_model_read_whole(
    mapped: tuple[str, BoundMethod, BoundMethod], use_cache: bool, loads: list[str]
) -> None:
    """Without a ``device``, the sampler runs where the wrapper's first
    parameter, the token embedding, is."""
    name, bound, whole = mapped
    assert bound.device == torch.device("cpu")
    outputs = []
    for model in (bound, whole):
        generator = torch.Generator().manual_seed(76)
        sample = DiffusionGemmaSampler(**options(4, use_cache=use_cache)).sample_bound(
            model,
            prompt_ids=small.tokens(2, 5, seed=75),
            seq_len=5 + 3 * C,
            generator=generator,
        )
        outputs.append((sample, generator.get_state()))
    (mine, state), (expected, expected_state) = outputs
    assert torch.equal(mine.tokens, expected.tokens)
    assert mine.nfe == expected.nfe
    assert torch.equal(state, expected_state)
    check_what_was_loaded(name, wrapper_of(bound).upstream, loads)


# --- the token embeddings offloaded -----------------------------------------------

EMBEDDINGS = (f"{ENCODER}.embed_tokens", f"{DECODER}.embed_tokens", "lm_head")
REFUSAL = "token embedding is offloaded"


def estimate_states() -> dict[str, Any]:
    """A state without an estimate, one with an estimate in every row and one
    with an estimate in the second row only."""
    tokens = small.tokens(2, 5 + C, seed=63)
    estimate = torch.randn(2, 5 + C, V, generator=torch.Generator().manual_seed(65))
    mixed = estimate.clone()
    mixed[0] = float("-inf")
    return {
        "none": small.state(tokens, 5),
        "every row": small.state(tokens, 5, estimate),
        "one row": small.state(tokens, 5, mixed),
    }


def wrapper_on_disk(path: Path) -> tuple[BoundMethod, BoundMethod]:
    upstream = small.upstream(torch.float32)
    upstream.save_pretrained(path / "model")
    placed = disk_map(upstream, layers=False) | dict.fromkeys(EMBEDDINGS, "disk")
    model = read(path / "model", device_map=placed, offload_folder=str(path / "off"))
    return bind(model), bind(read(path / "model"))


def chained(path: Path, times: int) -> tuple[BoundMethod, BoundMethod]:
    """``wrapper_on_disk`` with ``times`` hooks that do nothing chained after
    the hook that offloads the embedding: Accelerate nests the chains."""
    bound, whole = wrapper_on_disk(path)
    embedding = wrapper_of(bound).decoder.embed_tokens
    for _ in range(times):
        add_hook_to_module(embedding, ModelHook(), append=True)
    assert isinstance(cast(Any, embedding)._hf_hook, SequentialHook)
    assert embedding.weight.device.type == "meta"
    return bound, whole


def wrapper_with_a_chained_hook(path: Path) -> tuple[BoundMethod, BoundMethod]:
    return chained(path, times=1)


def wrapper_with_nested_chains(path: Path) -> tuple[BoundMethod, BoundMethod]:
    return chained(path, times=2)


def wrapper_in_cpu_memory(path: Path) -> tuple[BoundMethod, BoundMethod]:
    """Every weight kept in the CPU's memory and loaded for each call, with
    the CPU as the device the calls run on. It simulates the hooks Accelerate
    puts on the modules a map leaves on the CPU when others are on a GPU; no
    GPU is used."""
    model, whole = (small.upstream(torch.float32) for _ in range(2))
    cpu_offload(model, execution_device=torch.device("cpu"))
    return bind(model), bind(whole)


@pytest.mark.parametrize(
    "place",
    [
        wrapper_on_disk,
        wrapper_with_a_chained_hook,
        wrapper_with_nested_chains,
        wrapper_in_cpu_memory,
    ],
)
def test_an_estimate_is_refused_while_the_embedding_is_offloaded(
    place: Callable[[Path], tuple[Any, Any]], tmp_path: Path
) -> None:
    offloaded, whole = place(tmp_path)
    found = estimate_states()
    runs: list[object] = []
    network = offloaded.network
    for module in (network.encoder, network.decoder):
        module.register_forward_pre_hook(lambda *_: runs.append(None))
    with torch.no_grad():
        for what in ("every row", "one row"):
            with pytest.raises(IncompatibleComponentsError, match=REFUSAL):
                offloaded.predict(found[what])
        assert not runs  # refused before either stack ran
        # Without an estimate the weight is read in the embedding's call only.
        assert_same_prediction(
            offloaded.predict(found["none"]), whole.predict(found["none"]), "none"
        )
    assert len(runs) == 2


@pytest.mark.parametrize("prompt", [5, 13], ids=["inside", "beyond"])
def test_a_refused_estimate_leaves_the_cache_unchanged(
    prompt: int, tmp_path: Path
) -> None:
    """A call that would only read the cache, and one that would write and
    commit more clean positions; inside the window and beyond it, where a
    write could not be cut back."""
    offloaded, _ = wrapper_on_disk(tmp_path)
    end = prompt + 2 + C
    tokens = small.tokens(2, end, seed=67)
    estimate = torch.randn(2, end, V, generator=torch.Generator().manual_seed(68))
    cache = wrapper_of(offloaded).new_cache()
    with torch.no_grad():
        state = small.state(tokens[:, : prompt + C], prompt)
        offloaded.predict(state, cache=cache, commit_until=prompt)
        before = snapshot(cache)
        for clean in (prompt, prompt + 2):
            state = small.state(tokens[:, : clean + C], clean, estimate[:, : clean + C])
            with pytest.raises(IncompatibleComponentsError, match=REFUSAL):
                offloaded.predict(state, cache=cache, commit_until=clean)
            after = snapshot(cache)
            assert [length for length, _, _ in after] == [n for n, _, _ in before]
            for mine, old in zip(after, before, strict=True):
                assert_same_bits(mine[1], old[1], "keys")
                assert_same_bits(mine[2], old[2], "values")


def test_the_sampler_is_refused_when_it_feeds_back_an_estimate(
    tmp_path: Path,
) -> None:
    """A canvas's first step has no estimate, so one step per canvas runs and
    the second is refused."""
    offloaded, whole = wrapper_on_disk(tmp_path)

    def sample(model: BoundMethod, steps: int) -> Tensor:
        sampler = DiffusionGemmaSampler(**options(steps))
        return sampler.sample_bound(
            model,
            prompt_ids=small.tokens(2, 5, seed=75),
            seq_len=5 + C,
            generator=torch.Generator().manual_seed(76),
            device="cpu",
        ).tokens

    assert torch.equal(sample(offloaded, 1), sample(whole, 1))
    with pytest.raises(IncompatibleComponentsError, match=REFUSAL):
        sample(offloaded, 4)


def sample_without_a_device(model: Any, steps: int) -> tuple[Tensor, Tensor]:
    generator = torch.Generator().manual_seed(76)
    output = DiffusionGemmaSampler(**options(steps)).sample_bound(
        model, prompt_ids=small.tokens(2, 5, seed=75), seq_len=5 + 2 * C,
        generator=generator,
    )  # fmt: skip
    return output.tokens, generator.get_state()


@pytest.mark.parametrize("place", [wrapper_on_disk, wrapper_in_cpu_memory])
def test_a_sampler_without_a_device_runs_until_it_feeds_back_an_estimate(
    place: Callable[[Path], tuple[Any, Any]], tmp_path: Path
) -> None:
    """The first parameter is the offloaded embedding. Two canvases of one
    step each make no estimate; a second step on a canvas is refused for the
    estimate, not for the device."""
    offloaded, whole = place(tmp_path)
    assert next(offloaded.parameters()).device.type == "meta"
    for mine, expected in zip(
        sample_without_a_device(offloaded, 1),
        sample_without_a_device(whole, 1),
        strict=True,
    ):
        assert torch.equal(mine, expected)
    with pytest.raises(IncompatibleComponentsError, match=REFUSAL):
        sample_without_a_device(offloaded, 4)


def wrapper_with_a_preloaded_decoder(path: Path) -> tuple[BoundMethod, BoundMethod]:
    """The embeddings and the whole decoder on the disk, the decoder's weights
    all loaded before its call by Accelerate's ``preload_module_classes``."""
    model, whole = (small.upstream(torch.float32) for _ in range(2))
    model.tie_weights()
    placed = {
        name: device
        for name, device in disk_map(model, layers=False).items()
        if not name.startswith(f"{DECODER}.")
    } | dict.fromkeys((DECODER, *EMBEDDINGS[::2]), "disk")
    # The encoder's layers share the decoder's weights.
    placed |= {f"{ENCODER}.layers.{index}": "disk" for index in range(LAYERS)}
    dispatch_model(
        model,
        cast(Any, placed),
        offload_dir=str(path / "off"),
        preload_module_classes=["DiffusionGemmaDecoderModel"],
    )
    assert f"{DECODER}.embed_tokens.weight" in on_disk(model)
    return bind(model), bind(whole)


def test_a_decoder_loaded_whole_for_its_call_takes_an_estimate(
    tmp_path: Path,
) -> None:
    """Accelerate's ``preload_module_classes`` loads every weight of the
    decoder before its call: the embedding's weight is a placeholder outside
    the call, and there when the decoder reads it."""
    bound, whole = wrapper_with_a_preloaded_decoder(tmp_path)
    with torch.no_grad():
        for what, state in estimate_states().items():
            assert_same_prediction(bound.predict(state), whole.predict(state), what)


def test_a_sampler_without_a_device_runs_with_a_preloaded_decoder(
    tmp_path: Path,
) -> None:
    """Several steps per canvas: estimates are taken on this placement."""
    bound, whole = wrapper_with_a_preloaded_decoder(tmp_path)
    assert next(bound.parameters()).device.type == "meta"
    for mine, expected in zip(
        sample_without_a_device(bound, 4),
        sample_without_a_device(whole, 4),
        strict=True,
    ):
        assert torch.equal(mine, expected)
