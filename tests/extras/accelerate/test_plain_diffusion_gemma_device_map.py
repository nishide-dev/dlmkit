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

The maps on the disk keep to two conditions of transformers' class. Both come
from separate runs; no test here places the modules otherwise:

- The encoder's and the decoder's layer of one index share their weights, so
  both go to the disk: with one of the two there, the load or the first call
  fails.
- The token embedding stays off the disk. The decoder reads its weight outside
  the embedding's own call to embed a self-conditioning estimate, where no
  hook has loaded it, and the predictions with an estimate are then wrong
  without an error, those of transformers' ``generate`` included.

With the layers on the disk, some releases of Accelerate mix up the tied
weights there and give a layer the weight of another. Of the releases run,
1.7.0, 1.8.0, 1.10.0, 1.13.0 and 1.14.0 failed, and 1.15.0 and 1.16.0 passed;
the others were not run. The tests of that map branch at 1.15.0: before it,
they expect transformers' own ``generate`` and the bound prediction both to
fail with an error.

Only the CPU and the disk are exercised, and inference only.
"""

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast

import accelerate
import pytest
import torch
from accelerate.utils import OffloadedWeightsLoader
from accelerate.utils.modeling import get_state_dict_offloaded_model
from packaging.version import Version
from torch import Tensor
from transformers.models.diffusion_gemma import DiffusionGemmaForBlockDiffusion

from dlmkit._methods.method import BoundMethod
from dlmkit._methods.presets import diffusion_gemma_method
from dlmkit.models.diffusion_gemma._plain_modeling import DiffusionGemmaWrapper
from dlmkit.samplers import DiffusionGemmaSampler
from tests.models.ports import test_diffusion_gemma as port
from tests.plain import test_diffusion_gemma_upstream as probe
from tests.plain.test_diffusion_gemma_method import (
    LAYERS,
    assert_same_prediction,
    pair,
    wrapper_of,
)
from tests.samplers import test_diffusion_gemma_sampler as port_sampler
from tests.support.bits import assert_same_bits

# The suite's configuration does not turn warnings into errors; this does.
pytestmark = pytest.mark.filterwarnings("error")

V, C = port.V, port.C

ENCODER, DECODER = "model.encoder.language_model", "model.decoder"
VISION = ("model.encoder.vision_tower", "model.encoder.embed_vision")


@pytest.fixture(autouse=True)
def _one_thread() -> Iterator[None]:
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        yield
    torch.set_num_threads(threads)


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
    assert probe._implementations(bound.network) == ("sdpa", "eager")
    return bound


def read(path: Path, **options: Any) -> DiffusionGemmaForBlockDiffusion:
    """The checkpoint read with nothing missing, unexpected or mismatched."""
    model, info = probe._load(path, experts_implementation="eager", **options)
    assert not any(info.values()), info
    assert model.dtype == torch.float32 and not model.training
    return model


@pytest.fixture(params=list(MAPS))
def mapped(
    request: pytest.FixtureRequest, tmp_path: Path
) -> tuple[str, BoundMethod, BoundMethod]:
    """The name of the map, and the checkpoint read with it and read whole,
    each in a bound wrapper."""
    _, upstream, _ = pair(torch.float32)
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


def fails_with_this_accelerate(name: str, bound: BoundMethod) -> bool:
    """Whether the installed Accelerate mixes up the tied layers that the map
    puts on the disk, taken to be so before 1.15.0 (the module's docstring
    lists the releases run); if so, checks that the calls raise."""
    if name != "layers-on-disk" or Version(accelerate.__version__) >= Version("1.15.0"):
        return False
    prompt = port._tokens(2, 5, seed=75)
    with pytest.raises(RuntimeError, match="is invalid for input of size"):
        probe._generate(wrapper_of(bound).upstream, prompt)
    state = states()["inside"]
    with torch.no_grad(), pytest.raises(RuntimeError, match="is invalid for input"):
        bound.predict(state)
    return True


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
        tokens = port._tokens(2, prompt + C, seed=63)
        estimate = torch.randn(
            2, prompt + C, V, generator=torch.Generator().manual_seed(65)
        )
        found[where] = port._state(tokens, prompt)
        found[f"{where}, estimate"] = port._state(tokens, prompt, estimate)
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
    if fails_with_this_accelerate(name, bound):
        return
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
    if fails_with_this_accelerate(name, bound):
        return
    outputs = []
    for model in (bound, whole):
        generator = torch.Generator().manual_seed(76)
        sample = DiffusionGemmaSampler(
            **port_sampler._options(4, use_cache=use_cache)
        ).sample(
            model,
            prompt_ids=port._tokens(2, 5, seed=75),
            seq_len=5 + 3 * C,
            generator=generator,
        )
        outputs.append((sample, generator.get_state()))
    (mine, state), (expected, expected_state) = outputs
    assert torch.equal(mine.tokens, expected.tokens)
    assert mine.nfe == expected.nfe
    assert torch.equal(state, expected_state)
    check_what_was_loaded(name, wrapper_of(bound).upstream, loads)
