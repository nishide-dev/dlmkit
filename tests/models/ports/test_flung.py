"""The FLUNG 8B network (``FLUNGModel``) at small sizes with seeded random
weights, on the CPU.

Agreement with the publisher. The references in
``tests/models/ports/references/flung-8b-network.<setting>.json`` were recorded with
``generate_flung_references.py`` from the publisher's own network
(``black-forest-labs/flung-8b``, at the revision in ``flung_cases.py``), run
in a throwaway environment with the weights and the calls of
``flung_cases.py``, in each of its settings (a tiny one; the published head
dimension with positions near the top of the published range, those of one
block thousands apart; the published vocabulary): the calls its generation
routine makes on one row (the prompt written chunk by chunk on the shifted
block grid, denoising steps with a target time, the denoised block written,
a step on a shorter block), each continuing the cache. The tests make the
same calls through the composed model's ``predict`` with a cache, one per
routine call, on a state of the written prefix and the call's positions
under a block-causal structure (so that every row of the call may attend to
every key, and the network passes no mask, as the routine does). The logits
of every call and the keys and values every call computes in each layer must
have the recorded SHA-256, dtype and shape: equal bit for bit. The queries,
keys and values given to ``scaled_dot_product_attention``, its output and
the input of the output projection must have the recorded shapes, strides,
contiguity and dtypes (the hashes of contiguous copies cannot see a layout).
A call on a whole state of three rows without a cache, with one time and one
target time per row, is compared in the same way. This holds in float32
without autocast and with bf16 weights under the CPU autocast (the
publisher's routine enters it for bf16 weights on a device other than CUDA),
with one intra-op thread, as recorded. It is a regression target for these
sizes, weights and calls, not a bound for every input.

DLMKit's own promises, separately:

- the rule of ``"target_time"`` (``tests/support/target_time.py``);
- the cache of a clean prefix: the cached and the uncached prediction of the
  same state agree to ``torch.testing.assert_close``'s defaults for float32,
  as for the other networks that declare ``"prefix_cache"``
  (``tests/models/test_prefix_cache.py``). This is not a comparison with the
  publisher, whose network has no call on the whole state with a structure;
- the refusal of a positive time without a target time.
"""

import contextlib
import copy
import dataclasses
import hashlib
import json
from collections.abc import Generator, Iterator
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer

from dlmkit.models import (
    BackboneNetwork,
    DiffusionLanguageModel,
    DiffusionNetwork,
    FLUNGConfig,
    FLUNGModel,
    flung_config,
)
from dlmkit.protocols import NETWORK_CAPABILITIES
from dlmkit.types import DiffusionState
from tests.models.ports import flung_cases as cases
from tests.support.target_time import check_target_time_rule

REFERENCES = Path(__file__).parent / "references"
SETTINGS = {setting.name: setting for setting in cases.SETTINGS}
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}


@pytest.fixture
def one_thread() -> Iterator[None]:
    """One intra-op thread, as the references were recorded with."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def _reference(setting: cases.Setting) -> dict[str, Any]:
    return json.loads(
        (REFERENCES / f"flung-8b-network.{setting.name}.json").read_text()
    )


def _sha256(tensor: Tensor) -> str:
    data = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(data).hexdigest()


def _described(tensor: Tensor) -> dict[str, Any]:
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype).removeprefix("torch."),
        "sha256": _sha256(tensor),
    }


def _config(**options: Any) -> FLUNGConfig:
    sizes: dict[str, Any] = {
        "vocab_size": cases.VOCAB,
        "hidden_size": cases.HIDDEN,
        "num_layers": cases.LAYERS,
        "num_heads": cases.HEADS,
        "intermediate_size": cases.INTERMEDIATE,
    }
    return FLUNGConfig(**{**sizes, **options})


def _model(
    dtype: torch.dtype = torch.float32, setting: cases.Setting = cases.TINY
) -> DiffusionLanguageModel:
    """The composed model with the network of ``setting`` and its weights of
    ``flung_cases.py``, rounded to ``dtype``."""
    torch.manual_seed(0)
    model = DiffusionLanguageModel(flung_config(network=FLUNGConfig(**setting.sizes())))
    model.network.load_state_dict(cases.weights(torch.float32, setting), strict=True)
    model = model.to(dtype).eval()
    for name, tensor in cases.weights(dtype, setting).items():
        held = model.network.get_parameter(name)
        assert held.dtype == dtype and torch.equal(held, tensor), name
    return model


def _raw(model: DiffusionLanguageModel, state: DiffusionState, **options: Any):
    """The network's logits in ``model.predict(state, **options)``."""
    captured: list[Tensor] = []
    handle = model.network.register_forward_hook(
        lambda module, inputs, output: captured.append(output.logits)
    )
    try:
        with torch.no_grad():
            model.predict(state, **options)
    finally:
        handle.remove()
    (logits,) = captured
    return logits


def _chunk_structure(sizes: list[int]) -> Tensor:
    """Every position attends to the positions of its own chunk and of the
    chunks before it (``[1, 1, L, L]``)."""
    chunk = torch.cat([torch.full((size,), index) for index, size in enumerate(sizes)])
    return (chunk[None, :] <= chunk[:, None])[None, None]


def _written(cache: DynamicCache, start: int) -> list[tuple[Tensor, Tensor]]:
    result = []
    for layer in cache.layers:
        assert isinstance(layer, DynamicLayer)
        assert layer.keys is not None and layer.values is not None
        result.append((layer.keys[..., start:, :], layer.values[..., start:, :]))
    return result


def _state(
    call: cases.Call, prefix: list[cases.Call], filler: float = 0.0
) -> DiffusionState:
    """The state of a routine call: the written prefix (its values are not
    read by a cached call) and the call's positions, under the block-causal
    structure of the chunks."""
    width = sum(int(part.x.shape[1]) for part in prefix)
    count = int(call.x.shape[1])

    def joined(value: Tensor, fill: float = 0.0) -> Tensor:
        head = torch.full((1, width, *value.shape[2:]), fill, dtype=value.dtype)
        return torch.cat([head, value], dim=1)

    return DiffusionState(
        x=joined(call.x),
        t=joined(call.t),
        target_time=None
        if call.target_time is None
        else joined(call.target_time, filler),
        self_condition=joined(call.self_condition),
        position_ids=torch.cat([part.positions for part in [*prefix, call]], dim=1),
        attention_structure=_chunk_structure(
            [int(part.x.shape[1]) for part in prefix] + [count]
        ),
    )


def _layout(tensor: Tensor) -> dict[str, Any]:
    return {
        "shape": list(tensor.shape),
        "stride": list(tensor.stride()),
        "contiguous": tensor.is_contiguous(),
        "dtype": str(tensor.dtype).removeprefix("torch."),
    }


@contextlib.contextmanager
def _attention_layouts(
    network: torch.nn.Module, layers: int
) -> Generator[list[dict[str, Any]]]:
    """The memory layouts of the queries, keys and values given to
    ``scaled_dot_product_attention`` in every layer of the calls inside, of
    its output and of the input of the output projection, recorded as the
    references record them."""
    record: list[dict[str, Any]] = []
    original = F.scaled_dot_product_attention

    def wrapped(query: Tensor, key: Tensor, value: Tensor, *args: Any, **kwargs: Any):
        out = original(query, key, value, *args, **kwargs)
        record.append(
            {
                "query": _layout(query),
                "key": _layout(key),
                "value": _layout(value),
                "output": _layout(out),
            }
        )
        return out

    def projection_input(module: torch.nn.Module, inputs: tuple[Tensor, ...]) -> None:
        record[-1]["projection_input"] = _layout(inputs[0])

    handles = [
        network.get_submodule(
            f"blocks.{index}.attention_out"
        ).register_forward_pre_hook(projection_input)
        for index in range(layers)
    ]
    try:
        with mock.patch.object(F, "scaled_dot_product_attention", wrapped):
            yield record
    finally:
        for handle in handles:
            handle.remove()


def _autocast(dtype: torch.dtype) -> torch.autocast:
    """The CPU autocast of the run: bf16 for bf16 weights, else none."""
    if dtype == torch.bfloat16:
        return torch.autocast("cpu", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


def _routine(
    model: DiffusionLanguageModel, dtype: torch.dtype, setting: cases.Setting
) -> dict[str, dict[str, Any]]:
    """The calls of ``flung_cases.calls``, in order, through ``predict`` with
    one cache: the logits of each, the keys and values it computes and the
    layouts of the attention's inputs and output."""
    cache = DynamicCache()
    prefix: list[cases.Call] = []
    results: dict[str, dict[str, Any]] = {}
    with (
        _autocast(dtype),
        _attention_layouts(model.network, setting.layers) as attention,
    ):
        for call in cases.calls(dtype, setting):
            state = _state(call, prefix)
            start, end = state.x.shape[1] - call.x.shape[1], state.x.shape[1]
            attention.clear()
            if call.keep:
                logits = _raw(model, state, cache=cache, commit_until=end)
                layouts = list(attention)
                written = _written(cache, start)
                prefix.append(call)
            else:
                logits = _raw(model, state, cache=cache)
                layouts = list(attention)
                assert cache.get_seq_length() == start
                # The keys and values the call computes, kept on a copy.
                kept = copy.deepcopy(cache)
                again = _raw(model, state, cache=kept, commit_until=end)
                assert _described(again) == _described(logits)
                written = _written(kept, start)
            results[call.name] = {
                "logits": _described(logits),
                "argmax": logits.argmax(-1)[0].tolist(),
                "cache": [
                    {"keys": _described(keys), "values": _described(values)}
                    for keys, values in written
                ],
                "attention": layouts,
            }
    return results


# --- agreement with the publisher -------------------------------------------


@pytest.mark.parametrize("setting", sorted(SETTINGS))
def test_the_references_were_recorded_from_these_weights_and_calls(
    setting: str,
) -> None:
    sizes = SETTINGS[setting]
    reference = _reference(sizes)
    assert reference["repository"] == cases.REPOSITORY
    assert reference["revision"] == cases.REVISION
    assert reference["environment"]["threads"] == 1
    assert reference["sizes"] == sizes.sizes()
    for name, dtype in DTYPES.items():
        recorded = reference["runs"][name]["inputs"]
        weights = {
            key: _sha256(value) for key, value in cases.weights(dtype, sizes).items()
        }
        assert weights == recorded["weights"]
        calls = cases.calls(dtype, sizes)
        assert [call.name for call in calls] == list(recorded["calls"])
        for call in calls:
            entry = recorded["calls"][call.name]
            assert _described(call.x) == entry["x"]
            assert _described(call.t) == entry["t"]
            assert _described(call.self_condition) == entry["self_condition"]
            target = call.target_time
            assert (None if target is None else _described(target)) == entry[
                "target_time"
            ]
            assert call.positions[0].tolist() == entry["positions"]
            assert call.keep == entry["keep"]
        call = cases.row_time_call(dtype, sizes)
        entry = reference["runs"][name]["whole_state"][call.name]["inputs"]
        assert call.target_time is not None
        assert _described(call.x) == entry["x"]
        assert _described(call.t) == entry["t"]
        assert _described(call.target_time) == entry["target_time"]
        assert _described(call.self_condition) == entry["self_condition"]
        assert call.positions[0].tolist() == entry["positions"]


@pytest.mark.parametrize("name", sorted(DTYPES))
@pytest.mark.parametrize("setting", sorted(SETTINGS))
def test_every_call_gives_the_publishers_logits_keys_and_values_bit_for_bit(
    setting: str, name: str, one_thread: None
) -> None:
    dtype, sizes = DTYPES[name], SETTINGS[setting]
    recorded = _reference(sizes)["runs"][name]
    assert recorded["autocast"] == (dtype == torch.bfloat16)
    actual = _routine(_model(dtype, sizes), dtype, sizes)
    assert list(actual) == list(recorded["calls"])
    for call, result in actual.items():
        expected = recorded["calls"][call]
        assert result["argmax"] == expected["logits"]["argmax"], call
        logits = {key: expected["logits"][key] for key in ("shape", "dtype", "sha256")}
        assert result["logits"] == logits, call
        assert result["cache"] == expected["cache"], call
        assert result["attention"] == expected["attention"], call


@pytest.mark.parametrize("name", sorted(DTYPES))
@pytest.mark.parametrize("setting", sorted(SETTINGS))
def test_a_whole_state_with_one_time_per_row_gives_the_publishers_logits(
    setting: str, name: str, one_thread: None
) -> None:
    """Three rows (one at time 0), one time and one target time per row, no
    cache: the logits bit for bit, and the attention's layouts."""
    dtype, sizes = DTYPES[name], SETTINGS[setting]
    call = cases.row_time_call(dtype, sizes)
    expected = _reference(sizes)["runs"][name]["whole_state"][call.name]
    network = _model(dtype, sizes).network
    with (
        torch.no_grad(),
        _autocast(dtype),
        _attention_layouts(network, sizes.layers) as attention,
    ):
        logits = network(
            latents=call.x,
            timestep=call.t,
            target_time=call.target_time,
            self_condition=call.self_condition,
            position_ids=call.positions,
        ).logits
    assert logits.argmax(-1).tolist() == expected["logits"]["argmax"]
    summary = {key: expected["logits"][key] for key in ("shape", "dtype", "sha256")}
    assert _described(logits) == summary
    assert attention == expected["attention"]


# --- the rule of the target time ---------------------------------------------


def _mixed_state(batch: int = 2, prefix: int = 6, length: int = 14) -> DiffusionState:
    """Clean positions before ``prefix`` (time 0) and noisy ones after, in
    two chunks, with positions shifted as on the routine's grid."""
    generator = torch.Generator().manual_seed(1)
    t = torch.zeros(batch, length)
    t[:, prefix:] = torch.rand(batch, length - prefix, generator=generator) * 0.9 + 0.05
    return DiffusionState(
        x=torch.randn(batch, length, cases.HIDDEN, generator=generator),
        t=t,
        target_time=torch.rand(batch, length, generator=generator) * 0.5,
        self_condition=torch.randn(batch, length, cases.HIDDEN, generator=generator),
        position_ids=torch.arange(3, 3 + length)[None].expand(batch, length),
        attention_structure=_chunk_structure([prefix, length - prefix]),
    )


def test_the_network_follows_the_rule_of_the_target_time() -> None:
    # The network takes a target time only in the form of a positive time.
    check_target_time_rule(
        _model(), _mixed_state(), prefix=6, target_forms=("per position",)
    )


# --- the cache of a clean prefix (DLMKit's promise, not the publisher's) -----


def test_the_cached_prediction_agrees_with_the_uncached_one_in_float32() -> None:
    model = _model()
    state = _mixed_state()
    expected = _raw(model, state)
    assert state.self_condition is not None and state.position_ids is not None
    assert state.attention_structure is not None
    cache = DynamicCache()
    prefix = dataclasses.replace(
        state,
        x=state.x[:, :6],
        t=state.t[:, :6],
        target_time=None,
        self_condition=state.self_condition[:, :6],
        position_ids=state.position_ids[:, :6],
        attention_structure=state.attention_structure[..., :6, :6],
    )
    written = _raw(model, prefix, cache=cache, commit_until=6)
    torch.testing.assert_close(written, expected[:, :6])
    actual = _raw(model, state, cache=cache)
    torch.testing.assert_close(actual, expected[:, 6:])


# --- the network and its configuration ----------------------------------------


def test_the_network_declares_its_capabilities() -> None:
    network = FLUNGModel(_config())
    assert network.capabilities == (
        "attention_structure",
        "position_ids",
        "positionwise_time",
        "prefix_cache",
        "self_condition",
        "target_time",
    )
    assert set(network.capabilities) <= set(NETWORK_CAPABILITIES)
    assert not network.reads_tokens
    assert network.reads_time
    assert network.embedding_dim == cases.HIDDEN
    assert network.vocab_size == cases.VOCAB


def test_the_network_is_a_diffusion_network_without_the_backbone_ends() -> None:
    network = FLUNGModel(_config())
    assert isinstance(network, DiffusionNetwork)
    assert not isinstance(network, BackboneNetwork)
    assert network.get_input_embeddings() is network.self_condition_proj
    assert network.get_output_embeddings() is network.head
    with pytest.raises(NotImplementedError, match="vocabulary"):
        network.resize_token_embeddings(cases.VOCAB + 8)
    with pytest.raises(NotImplementedError, match="output layer"):
        network.set_output_embeddings(torch.nn.Linear(cases.HIDDEN, cases.VOCAB))
    assert network.get_output_embeddings() is network.head


def test_the_configuration_names_and_defaults_are_the_published_network() -> None:
    config = FLUNGConfig()
    assert config.model_type == "dlmkit_flung"
    assert (
        config.vocab_size,
        config.hidden_size,
        config.num_layers,
        config.num_heads,
        config.intermediate_size,
    ) == (151936, 3584, 34, 56, 9600)
    assert config.embedding_dim == config.hidden_size
    assert config.num_hidden_layers == 34 and config.num_attention_heads == 56
    assert config.tie_word_embeddings is False


@pytest.mark.parametrize(
    ("options", "error", "match"),
    [
        ({"hidden_size": 60, "num_heads": 8}, ValueError, "divisible"),
        ({"hidden_size": 60, "num_heads": 4}, ValueError, "even"),
        ({"num_layers": 0}, ValueError, "num_layers"),
        ({"intermediate_size": 1.5}, TypeError, "intermediate_size"),
        ({"vocab_size": 1}, ValueError, "vocab_size"),
        ({"tie_word_embeddings": True}, ValueError, "tie_word_embeddings"),
    ],
)
def test_the_configuration_refuses_invalid_sizes(
    options: dict[str, Any], error: type[Exception], match: str
) -> None:
    with pytest.raises(error, match=match):
        _config(**options)


def test_a_positive_time_without_a_target_time_is_refused() -> None:
    model = _model()
    state = dataclasses.replace(_mixed_state(), target_time=None)
    with pytest.raises(ValueError, match="target_time"):
        model.predict(state)
    with pytest.raises(ValueError, match="target_time"):
        model.network(latents=state.x, timestep=state.t)
    # A state whose times are all 0 needs none.
    clean = dataclasses.replace(state, t=torch.zeros_like(state.t))
    assert model.predict(clean).logits is not None


def test_a_target_time_of_another_shape_is_refused() -> None:
    network = _model().network
    x = torch.linspace(-1.0, 1.0, 2 * 5 * cases.HIDDEN).reshape(2, 5, cases.HIDDEN)
    with pytest.raises(ValueError, match="target_time"):
        network(latents=x, timestep=torch.full((2,), 0.5), target_time=torch.ones(3))


_ROW = torch.tensor([0.0, 0.5])
_POSITION = torch.tensor([[0.0] * 5, [0.0, 0.0, 0.5, 0.5, 0.5]])


@pytest.mark.parametrize(
    ("time", "target", "forms"),
    [
        (_ROW, _POSITION, r"one per row \[B\].*one per position \[B, L\]"),
        (_POSITION, _ROW, r"one per position \[B, L\].*one per row \[B\]"),
        (_POSITION, torch.tensor(0.25), r"one per position \[B, L\].*one per row"),
        (torch.tensor(0.5), _POSITION, r"one per row \[B\].*one per position"),
    ],
)
def test_a_target_time_in_another_form_than_a_positive_time_is_refused(
    time: Tensor, target: Tensor, forms: str
) -> None:
    """Like the publisher's network, which takes the two times in one shape:
    a single value counts as one per row."""
    network = _model().network
    x = torch.linspace(-1.0, 1.0, 2 * 5 * cases.HIDDEN).reshape(2, 5, cases.HIDDEN)
    with pytest.raises(ValueError, match=forms):
        network(latents=x, timestep=time, target_time=target)


@pytest.mark.parametrize(
    "time", [torch.zeros(2), torch.zeros(2, 5), torch.zeros(()), torch.zeros(1)]
)
@pytest.mark.parametrize(
    "target",
    [torch.full((2,), 0.3), torch.full((2, 5), 0.3), torch.tensor(0.3), None],
)
def test_a_state_whose_times_are_all_0_takes_a_target_time_in_any_form(
    time: Tensor, target: Tensor | None
) -> None:
    """Without a positive time the target time is not read, whatever its
    form: the logits are those of the call without it, bit for bit."""
    network = _model().network
    x = torch.linspace(-1.0, 1.0, 2 * 5 * cases.HIDDEN).reshape(2, 5, cases.HIDDEN)
    with torch.no_grad():
        expected = network(latents=x, timestep=time).logits
        actual = network(latents=x, timestep=time, target_time=target).logits
    assert _described(actual) == _described(expected)


def test_saving_and_reading_back_keeps_the_network(tmp_path: Path) -> None:
    network = _model().network
    network.save_pretrained(tmp_path)
    loaded = FLUNGModel.from_pretrained(tmp_path)
    assert isinstance(loaded.config, FLUNGConfig)
    state = network.state_dict()
    for name, tensor in loaded.state_dict().items():
        assert torch.equal(tensor, state[name]), name
