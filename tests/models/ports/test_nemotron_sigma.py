"""The Nemotron-Labs-Sigma network (``NemotronSigmaModel``) at small sizes with
seeded random weights, on the CPU.

Agreement with the publisher. The references in
``tests/models/ports/references/nemotron-labs-sigma-network.<setting>.json``
were recorded with ``generate_sigma_references.py`` from the publisher's own
network (``nvidia/Nemotron-Labs-Sigma-8B``, at the revision in
``sigma_cases.py``), run in a throwaway environment with the weights and the
calls of ``sigma_cases.py``, in each of its settings (the Base context; the
Instruct context with the published vocabulary near the top of the context;
the published head dimension with four query heads per key-value head): the
calls its generation makes on one row (the prompt written, two guided steps
on a block, without and with a self-conditioning estimate, the block
written, an unguided step on the next block), each continuing the cache.
The tests make the same calls through the composed model's ``predict``: a
write with a cache on the state of the written tokens under a causal
structure, committed; a step with a cache on the state of the written
tokens (time 0) followed by the block (a positive time, ``log_snr`` the
negative noise level), under a structure where the block sees every
position; and, for a guided step, the call of the block alone without a
cache, a self-conditioning input or a structure. The backbone's inputs and
outputs, the output layer's outputs (at the noisy positions; the
publisher computes none at the clean ones), the logits, the keys and values
in the cache after each write, and the two estimates the publisher's step
forms from the logits (the mean ``softmax(logits) E_n`` and the guided one,
computed here from the port's logits by those formulas) must have the
recorded SHA-256, dtype and shape: equal bit for bit, in float32 and with
bf16 weights, with one intra-op thread, as recorded. So must the normalised
embedding table and the ends of the noise level that the network's methods
return. It is a regression target for these sizes, weights and calls, not a
bound for every input.

DLMKit's own promises, separately: the rules of ``"clean_tokens"`` and
``"log_snr"`` (``tests/support/state_fields.py``); the self-conditioning
marker; the cache of a clean prefix (the cached and the uncached prediction
of the same state agree to ``torch.testing.assert_close``'s defaults for
float32); the refusals; the attention implementation; the inference-only
objective.
"""

import dataclasses
import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast
from unittest import mock

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer

from dlmkit.models import (
    DiffusionLanguageModel,
    NemotronSigmaConfig,
    NemotronSigmaModel,
    nemotron_sigma_config,
)
from dlmkit.models.nemotron_sigma.modeling_nemotron_sigma import (
    ATTENTION_IMPLEMENTATION,
)
from dlmkit.objectives import InferenceOnlyObjective
from dlmkit.types import DiffusionState
from tests.models.ports import sigma_cases as cases
from tests.support.state_fields import check_clean_tokens_rule, check_log_snr_rule

REFERENCES = Path(__file__).parent / "references"
SETTINGS = {setting.name: setting for setting in cases.SETTINGS}
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}
NOISY_TIME = 0.5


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
    path = REFERENCES / f"nemotron-labs-sigma-network.{setting.name}.json"
    return json.loads(path.read_text())


def _sha256(tensor: Tensor) -> str:
    data = tensor.detach().cpu().contiguous().reshape(-1)
    return hashlib.sha256(data.view(torch.uint8).numpy().tobytes()).hexdigest()


def _described(tensor: Tensor) -> dict[str, Any]:
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype).removeprefix("torch."),
        "sha256": _sha256(tensor),
    }


def network_config(
    setting: cases.Setting = cases.BASE, *, layers: int | None = None, **options: Any
) -> NemotronSigmaConfig:
    """The network configuration of ``setting`` (``layers`` replacing its
    number of layers)."""
    return NemotronSigmaConfig(
        vocab_size=setting.vocab,
        hidden_size=setting.hidden,
        intermediate_size=setting.intermediate,
        num_hidden_layers=setting.layers if layers is None else layers,
        num_attention_heads=setting.heads,
        num_key_value_heads=setting.kv_heads,
        head_dim=setting.head_dim,
        max_position_embeddings=setting.max_positions,
        **options,
    )


def rope_factor(config: NemotronSigmaConfig) -> float:
    """The YaRN factor of ``config``."""
    rope = config.rope_parameters
    assert isinstance(rope, dict)
    factor = rope["factor"]
    assert isinstance(factor, float)
    return factor


def _model(
    dtype: torch.dtype = torch.float32, setting: cases.Setting = cases.BASE
) -> DiffusionLanguageModel:
    """The composed model with the network of ``setting`` and its weights of
    ``sigma_cases.py``, converted with ``.to(dtype)`` as the references read
    the publisher's network (the rotary frequencies too)."""
    torch.manual_seed(0)
    config = nemotron_sigma_config(network=network_config(setting))
    model = DiffusionLanguageModel(config)
    model.network.load_state_dict(cases.weights(torch.float32, setting), strict=True)
    model = model.to(dtype).eval()
    for name, tensor in cases.weights(dtype, setting).items():
        held = model.network.get_parameter(name)
        assert held.dtype == dtype and torch.equal(held, tensor), name
    return model


def _network(model: DiffusionLanguageModel) -> NemotronSigmaModel:
    return cast(NemotronSigmaModel, model.network)


class _Observer:
    """The values at the publisher's observation points, from the port's own
    modules: the backbone's input and output and the output layer's output,
    in the order of the calls; and the network's logits."""

    def __init__(self, network: NemotronSigmaModel) -> None:
        self.points: list[tuple[str, Tensor]] = []
        self.logits: list[Tensor] = []
        self._handles = [
            network.model.register_forward_pre_hook(self._input, with_kwargs=True),
            network.model.register_forward_hook(self._output),
            network.lm_head.register_forward_hook(self._head),
            network.register_forward_hook(self._logits),
        ]

    def _input(self, module: Any, args: Any, kwargs: dict[str, Any]) -> None:
        self.points.append(("backbone_input", kwargs["inputs_embeds"].clone()))

    def _output(self, module: Any, args: Any, output: Any) -> None:
        self.points.append(("backbone_output", output.last_hidden_state.clone()))

    def _head(self, module: Any, args: Any, output: Tensor) -> None:
        self.points.append(("head_output", output.clone()))

    def _logits(self, module: Any, args: Any, output: Any) -> None:
        self.logits.append(output.logits)

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()


def _structure(written: int, count: int, noisy: bool) -> Tensor:
    """``[1, 1, L, L]``: the written positions attend causally; the new
    positions causally too (a write) or to every position (a step)."""
    length = written + count
    query = torch.arange(length)[:, None]
    key = torch.arange(length)[None, :]
    allowed = query >= key
    if noisy:
        allowed = allowed | (query >= written)
    return allowed[None, None]


def _marker(count: int) -> Tensor:
    return torch.full((1, count, cases.EMBED_DIM), float("-inf"))


def _write_state(ids: Tensor, positions: Tensor) -> DiffusionState:
    count = int(ids.shape[1])
    return DiffusionState(
        x=torch.zeros(1, count, cases.EMBED_DIM, dtype=torch.float64),
        t=torch.zeros(1, count),
        attention_structure=_structure(0, count, noisy=False),
        position_ids=positions,
        self_condition=_marker(count),
        clean_tokens=ids,
    )


def _step_state(written: Tensor, positions: Tensor, call: cases.Call) -> DiffusionState:
    assert call.z is not None and call.gamma is not None
    count, block = int(written.shape[1]), int(call.z.shape[1])
    estimate = _marker(block) if call.self_condition is None else call.self_condition
    return DiffusionState(
        x=torch.cat(
            [torch.zeros(1, count, cases.EMBED_DIM, dtype=torch.float64), call.z], 1
        ),
        t=torch.cat([torch.zeros(1, count), torch.full((1, block), NOISY_TIME)], 1),
        attention_structure=_structure(count, block, noisy=True),
        position_ids=torch.cat([positions, call.positions], 1),
        self_condition=torch.cat([_marker(count), estimate], 1),
        clean_tokens=torch.cat([written, torch.zeros(1, block, dtype=torch.long)], 1),
        log_snr=-call.gamma,
    )


def _unguided_state(call: cases.Call) -> DiffusionState:
    """The publisher's call of the block alone (no cache, no
    self-conditioning, no mask)."""
    assert call.z is not None and call.gamma is not None
    block = int(call.z.shape[1])
    return DiffusionState(
        x=call.z,
        t=torch.full((1, block), NOISY_TIME),
        position_ids=call.positions,
        log_snr=-call.gamma,
    )


def _layout(tensor: Tensor | None) -> dict[str, Any] | None:
    if tensor is None:
        return None
    return {
        "shape": list(tensor.shape),
        "stride": list(tensor.stride()),
        "contiguous": tensor.is_contiguous(),
        "dtype": str(tensor.dtype).removeprefix("torch."),
    }


def _routine(model: DiffusionLanguageModel, setting: cases.Setting) -> dict[str, Any]:
    """The calls of ``sigma_cases.calls`` through ``predict``, observed as the
    references were."""
    network = _network(model)
    table = network.normalized_embedding_matrix()
    cache = DynamicCache()
    written = torch.zeros(1, 0, dtype=torch.long)
    positions = torch.zeros(1, 0, dtype=torch.long)
    observer = _Observer(network)
    attention: list[dict[str, Any]] = []
    original = F.scaled_dot_product_attention

    def observed_attention(
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attn_mask: Tensor | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> Tensor:
        out = original(query, key, value, attn_mask, *args, **kwargs)
        attention.append(
            {
                "query": _layout(query),
                "key": _layout(key),
                "value": _layout(value),
                "mask": _layout(attn_mask),
                "output": _layout(out),
            }
        )
        return out

    results: dict[str, Any] = {}
    try:
        with (
            torch.no_grad(),
            mock.patch.object(F, "scaled_dot_product_attention", observed_attention),
        ):
            for call in cases.calls(setting):
                observer.points.clear()
                observer.logits.clear()
                attention.clear()
                entry: dict[str, Any] = {}
                if call.kind == "write":
                    assert call.ids is not None
                    written = torch.cat([written, call.ids], 1)
                    positions = torch.cat([positions, call.positions], 1)
                    end = int(written.shape[1])
                    model.predict(
                        _write_state(written, positions), cache=cache, commit_until=end
                    )
                    assert cache.get_seq_length() == end
                    entry["cache"] = []
                    for layer in cache.layers:
                        assert isinstance(layer, DynamicLayer)
                        assert layer.keys is not None and layer.values is not None
                        entry["cache"].append(
                            {
                                "keys": _described(layer.keys),
                                "values": _described(layer.values),
                            }
                        )
                    # The publisher computes no output at the clean positions.
                    points = [p for p in observer.points if p[0] != "head_output"]
                else:
                    model.predict(_step_state(written, positions, call), cache=cache)
                    assert cache.get_seq_length() == int(written.shape[1])
                    (logits,) = observer.logits
                    mean = F.softmax(logits, dim=-1) @ table
                    guided = mean
                    if call.guidance != 1.0:
                        model.predict(_unguided_state(call))
                        unguided = F.softmax(observer.logits[1], dim=-1) @ table
                        guided = unguided + call.guidance * (mean - unguided)
                    entry["logits"] = _described(logits)
                    entry["argmax"] = logits.argmax(-1)[0].tolist()
                    entry["guided"] = _described(guided)
                    entry["mean"] = _described(mean)
                    entry["calls"] = len(observer.logits)
                    points = list(observer.points)
                entry["observed"] = [
                    {"point": point, **_described(tensor)} for point, tensor in points
                ]
                entry["attention"] = list(attention)
                results[call.name] = entry
    finally:
        observer.close()
    first, last = network.gamma_endpoints()
    return {
        "calls": results,
        "normalized_embedding_matrix": _described(table),
        "gamma_endpoints": [_described(first), _described(last)],
    }


# --- agreement with the publisher -------------------------------------------


@pytest.mark.parametrize("setting", sorted(SETTINGS))
def test_the_references_were_recorded_from_these_weights_and_calls(
    setting: str,
) -> None:
    sizes = SETTINGS[setting]
    reference = _reference(sizes)
    assert reference["repository"] == cases.REPOSITORY
    assert reference["revision"] == cases.REVISION
    environment = reference["environment"]
    assert environment["threads"] == 1
    assert environment["device"] == "cpu"
    assert environment["generator_device"] == cases.GENERATOR_DEVICE
    assert set(environment["sdpa_backends_enabled"]) == {
        "flash",
        "mem_efficient",
        "math",
        "cudnn",
    }
    assert reference["sizes"] == sizes.sizes()
    for name, dtype in DTYPES.items():
        recorded = reference["runs"][name]["inputs"]
        weights = {
            key: _sha256(value) for key, value in cases.weights(dtype, sizes).items()
        }
        assert weights == recorded["weights"]
        calls = cases.calls(sizes)
        assert [call.name for call in calls] == list(recorded["calls"])
        for call in calls:
            entry = recorded["calls"][call.name]
            assert entry["kind"] == call.kind
            assert entry["start"] == call.start
            assert entry["positions"] == call.positions[0].tolist()
            for field in ("ids", "z", "gamma", "self_condition"):
                value = getattr(call, field)
                assert entry[field] == (None if value is None else _described(value))
            assert entry["guidance"] == call.guidance


@pytest.mark.parametrize("dtype", sorted(DTYPES))
@pytest.mark.parametrize("setting", sorted(SETTINGS))
def test_the_publishers_calls_give_the_recorded_bits(
    setting: str, dtype: str, one_thread: None
) -> None:
    sizes = SETTINGS[setting]
    recorded = _reference(sizes)["runs"][dtype]
    actual = _routine(_model(DTYPES[dtype], sizes), sizes)
    assert list(actual["calls"]) == list(recorded["calls"])
    for name, entry in recorded["calls"].items():
        assert actual["calls"][name] == entry, name
    assert (
        actual["normalized_embedding_matrix"]
        == (recorded["normalized_embedding_matrix"])
    )
    assert actual["gamma_endpoints"] == recorded["gamma_endpoints"]


def test_the_references_cover_both_self_conditioning_paths_and_the_unguided_call() -> (
    None
):
    calls = cases.calls(cases.BASE)
    steps = [call for call in calls if call.kind == "step"]
    assert any(call.self_condition is None for call in steps)
    assert any(call.self_condition is not None for call in steps)
    assert any(call.guidance != 1.0 for call in steps)
    assert any(call.guidance == 1.0 for call in steps)
    recorded = _reference(cases.BASE)["runs"]["float32"]["calls"]
    for call in steps:
        points = [item["point"] for item in recorded[call.name]["observed"]]
        expected = ["backbone_input", "backbone_output", "head_output"]
        assert points == expected * (2 if call.guidance != 1.0 else 1)
    factors = {setting.factor for setting in cases.SETTINGS}
    assert factors == {0.25, 0.5}
    assert any(setting.head_dim == 128 for setting in cases.SETTINGS)
    assert any(setting.vocab == 131072 for setting in cases.SETTINGS)
    # One copy of each key-value head, a single key-value head, and several.
    copies = {setting.heads // setting.kv_heads for setting in cases.SETTINGS}
    assert {1, 2} <= copies
    assert any(setting.kv_heads == 1 for setting in cases.SETTINGS)
    # A block that runs past max_position_embeddings, as the publisher's last
    # block can.
    assert any(
        int(call.positions.max()) >= setting.max_positions
        for setting in cases.SETTINGS
        for call in cases.calls(setting)
    )
    # Every recorded call has the layouts of its attention's inputs.
    for setting in cases.SETTINGS:
        for run in _reference(setting)["runs"].values():
            for entry in run["calls"].values():
                assert len(entry["attention"]) >= setting.layers


# --- DLMKit's promises -------------------------------------------------------

B, PREFIX, BLOCK = 2, 6, 4
L = PREFIX + BLOCK


def _small(dtype: torch.dtype = torch.float32) -> DiffusionLanguageModel:
    return _model(dtype, cases.BASE)


def _fields_state(*, noisy_first: bool = False) -> DiffusionState:
    """Two rows, ``L`` positions: the first ``PREFIX`` at time 0 (or, with
    ``noisy_first``, at a positive time and the rest at 0), the rest at a
    positive time; finite log-SNR, ids of the vocabulary, a
    self-conditioning estimate at some noisy positions and the marker at
    the others, positions in the thousands; the prefix does not see the
    later positions."""
    generator = torch.Generator().manual_seed(5)
    first = torch.arange(L) < PREFIX
    clean = ~first if noisy_first else first
    t = torch.where(clean, 0.0, 0.3 + 0.4 * torch.rand(L, generator=generator))
    t = t[None].expand(B, L).clone()
    estimate = torch.randn(B, L, cases.EMBED_DIM, generator=generator)
    estimate[:, ::3] = float("-inf")
    query = torch.arange(L)[:, None]
    key = torch.arange(L)[None, :]
    structure = (query >= key) | ((query >= PREFIX) & (key >= PREFIX))
    return DiffusionState(
        x=torch.randn(B, L, cases.EMBED_DIM, generator=generator, dtype=torch.float64),
        t=t,
        attention_structure=structure[None, None].expand(B, 1, L, L),
        position_ids=(2000 + torch.arange(L))[None].expand(B, L),
        self_condition=estimate,
        clean_tokens=torch.randint(0, cases.BASE.vocab, (B, L), generator=generator),
        log_snr=torch.empty(B, L, dtype=torch.float64).uniform_(
            -4.0, 2.0, generator=generator
        ),
    )


def test_the_network_follows_the_log_snr_rule() -> None:
    check_log_snr_rule(_small(), _fields_state(), prefix=PREFIX, seed=11)


def test_the_network_follows_the_clean_tokens_rule() -> None:
    check_clean_tokens_rule(
        _small(),
        _fields_state(noisy_first=True),
        prefix=PREFIX,
        vocab_size=cases.BASE.vocab,
        seed=12,
    )


def _logits(model: DiffusionLanguageModel, state: DiffusionState, **options: Any):
    captured: list[Tensor] = []
    handle = model.network.register_forward_hook(
        lambda module, inputs, output: captured.append(output.logits)
    )
    try:
        with torch.no_grad():
            model.predict(state, **options)
    finally:
        handle.remove()
    return captured[-1]


def _bits_equal(actual: Tensor, expected: Tensor) -> bool:
    return _described(actual) == _described(expected)


def test_the_marker_and_none_give_the_same_bits() -> None:
    model = _small()
    state = _fields_state()
    assert state.self_condition is not None
    marked = dataclasses.replace(
        state, self_condition=torch.full_like(state.self_condition, float("-inf"))
    )
    assert _bits_equal(
        _logits(model, marked),
        _logits(model, dataclasses.replace(state, self_condition=None)),
    )


def test_an_estimate_counts_only_at_its_own_noisy_positions() -> None:
    """Each position's estimate is read at that position alone: replacing the
    estimate of the positions with the marker, or of the clean positions,
    by any values changes nothing, and an estimate at a noisy position
    changes that position's logits."""
    model = _small()
    state = _fields_state()
    assert state.self_condition is not None
    base = _logits(model, state)
    marked = torch.isneginf(state.self_condition).all(-1)
    clean = state.t == 0
    changed = state.self_condition.clone()
    changed[clean] = float("nan")
    assert _bits_equal(
        _logits(model, dataclasses.replace(state, self_condition=changed)), base
    )
    shifted = state.self_condition.clone()
    target = (~marked & ~clean).nonzero()[0]
    shifted[target[0], target[1]] += 1.0
    other = _logits(model, dataclasses.replace(state, self_condition=shifted))
    assert not torch.equal(other[target[0], target[1]], base[target[0], target[1]])


def test_a_partly_infinite_estimate_at_a_noisy_position_is_refused() -> None:
    model = _small()
    state = _fields_state()
    assert state.self_condition is not None
    estimate = state.self_condition.clone()
    noisy = (state.t > 0) & torch.isfinite(estimate).all(-1)
    row, position = noisy.nonzero()[0].tolist()
    estimate[row, position, 0] = float("-inf")
    with pytest.raises(ValueError, match="all -inf"):
        _logits(model, dataclasses.replace(state, self_condition=estimate))


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"clean_tokens": None}, "needs clean_tokens"),
        ({"log_snr": None}, "needs log_snr"),
    ],
)
def test_a_missing_field_is_refused(change: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        _logits(_small(), dataclasses.replace(_fields_state(), **change))


def test_an_id_out_of_range_at_a_clean_position_is_refused() -> None:
    state = _fields_state()
    assert state.clean_tokens is not None
    ids = state.clean_tokens.clone()
    ids[0, 0] = cases.BASE.vocab
    with pytest.raises(ValueError, match="reads ids"):
        _logits(_small(), dataclasses.replace(state, clean_tokens=ids))


def test_a_log_snr_that_is_not_finite_at_a_noisy_position_is_refused() -> None:
    state = _fields_state()
    assert state.log_snr is not None
    value = state.log_snr.clone()
    value[0, -1] = float("inf")
    with pytest.raises(ValueError, match="finite log_snr"):
        _logits(_small(), dataclasses.replace(state, log_snr=value))


def _short_context_network(max_positions: int, original: int) -> NemotronSigmaModel:
    """A one-layer network of ``BASE``'s sizes whose YaRN has the original
    context ``original``."""
    from dlmkit.models.nemotron_sigma.configuration_nemotron_sigma import (
        published_rope,
    )

    rope = {
        **published_rope(max_positions),
        "original_max_position_embeddings": original,
        "factor": max_positions / original,
    }
    setting = dataclasses.replace(cases.BASE, max_positions=max_positions)
    torch.manual_seed(0)
    config = network_config(setting, layers=1, rope_parameters=rope)
    return NemotronSigmaModel(config).eval()


def _clean_call(positions: Tensor) -> dict[str, Tensor]:
    count = int(positions.shape[1])
    generator = torch.Generator().manual_seed(5)
    return {
        "latents": torch.zeros(1, count, cases.EMBED_DIM),
        "timestep": torch.zeros(1, count),
        "clean_tokens": torch.randint(0, 97, (1, count), generator=generator),
        "position_ids": positions,
    }


def test_positions_past_the_context_are_taken_up_to_the_original_one() -> None:
    """The publisher's last block can run past max_position_embeddings; below
    YaRN's original context the port computes what it computes (the
    references' setting ``tiny-one-copy-past-context``)."""
    network = _short_context_network(8, 16)
    with torch.no_grad():
        network(**_clean_call(torch.arange(6, 16)[None]))
        with pytest.raises(ValueError, match=r"encodes positions 0 \.\. 15"):
            network(**_clean_call(torch.arange(7, 17)[None]))
        with pytest.raises(ValueError, match="encodes positions"):
            network(**_clean_call(torch.arange(-1, 3)[None]))


def test_a_cache_and_call_beyond_the_original_context_are_refused() -> None:
    """Position ids inside the context do not make room for more cached
    positions: the published network scales a query by its slot in the
    cache."""
    network = _short_context_network(8, 16)
    cache = DynamicCache(config=network.config)
    with torch.no_grad():
        network(**_clean_call(torch.arange(10)[None]), cache=cache)
        with pytest.raises(ValueError, match="at most 16 positions"):
            network(**_clean_call(torch.arange(7)[None]), cache=cache)
        network(**_clean_call(torch.arange(6)[None]), cache=cache)
        assert cache.get_seq_length() == 16


@pytest.mark.parametrize("original", [16384, 2048])
def test_the_configuration_keeps_the_context_within_the_original_one(
    original: int,
) -> None:
    """Beyond YaRN's original context the published network scales a query
    by its slot in the cache and Ministral 3 by its position id."""
    from dlmkit.models.nemotron_sigma.configuration_nemotron_sigma import (
        published_rope,
    )

    def rope(positions: int) -> dict[str, Any]:
        return {
            **published_rope(positions),
            "original_max_position_embeddings": original,
            "factor": positions / original,
        }

    config = NemotronSigmaConfig(
        max_position_embeddings=original, rope_parameters=rope(original)
    )
    assert rope_factor(config) == 1.0
    with pytest.raises(ValueError, match="original_max_position_embeddings"):
        NemotronSigmaConfig(
            max_position_embeddings=2 * original, rope_parameters=rope(2 * original)
        )
    if original == 16384:
        with pytest.raises(ValueError, match="original_max_position_embeddings"):
            NemotronSigmaConfig(max_position_embeddings=32768)


def test_the_cached_and_the_uncached_prediction_agree() -> None:
    """A committed prefix of clean positions, and one whose later half is
    noisy with its own log-SNR and estimates, written once and read with the
    block."""
    model = _small()
    for state in (_fields_state(), _noisy_prefix_state()):
        cache = DynamicCache()
        assert state.attention_structure is not None
        assert state.position_ids is not None
        assert state.self_condition is not None
        assert state.clean_tokens is not None
        assert state.log_snr is not None
        prefix = DiffusionState(
            x=state.x[:, :PREFIX],
            t=state.t[:, :PREFIX],
            attention_structure=state.attention_structure[:, :, :PREFIX, :PREFIX],
            position_ids=state.position_ids[:, :PREFIX],
            self_condition=state.self_condition[:, :PREFIX],
            clean_tokens=state.clean_tokens[:, :PREFIX],
            log_snr=state.log_snr[:, :PREFIX],
        )
        _logits(model, prefix, cache=cache, commit_until=PREFIX)
        cached = _logits(model, state, cache=cache)
        full = _logits(model, state)
        torch.testing.assert_close(cached, full[:, PREFIX:])


def test_the_call_does_not_depend_on_return_dict() -> None:
    """transformers' backbone returns a tuple under ``return_dict=False``
    unless it is asked for an output with names: the call without a cache,
    the write of a prefix and the call that reads it."""
    model = _small()
    state = _fields_state()
    assert state.attention_structure is not None
    assert state.position_ids is not None
    assert state.self_condition is not None
    assert state.clean_tokens is not None
    assert state.log_snr is not None
    prefix = DiffusionState(
        x=state.x[:, :PREFIX],
        t=state.t[:, :PREFIX],
        attention_structure=state.attention_structure[:, :, :PREFIX, :PREFIX],
        position_ids=state.position_ids[:, :PREFIX],
        self_condition=state.self_condition[:, :PREFIX],
        clean_tokens=state.clean_tokens[:, :PREFIX],
        log_snr=state.log_snr[:, :PREFIX],
    )
    outputs = []
    for return_dict in (True, False):
        _network(model).config.return_dict = return_dict
        cache = DynamicCache()
        outputs.append(
            (
                _logits(model, state),
                _logits(model, prefix, cache=cache, commit_until=PREFIX),
                _logits(model, state, cache=cache),
            )
        )
    for named, unnamed in zip(*outputs, strict=True):
        assert _bits_equal(unnamed, named)


def _noisy_prefix_state() -> DiffusionState:
    state = _fields_state()
    t = state.t.clone()
    t[:, PREFIX // 2 : PREFIX] = 0.6
    return dataclasses.replace(state, t=t)


def test_the_two_methods_return_the_publishers_forms() -> None:
    network = _network(_small(torch.bfloat16))
    table = network.normalized_embedding_matrix()
    assert table.dtype == torch.float32
    assert table.shape == (cases.BASE.vocab, cases.EMBED_DIM)
    first, last = network.gamma_endpoints()
    assert first.dtype == last.dtype == torch.float64
    stored = network.gamma_bounds.endpoint_values
    assert first.item() == stored[0].item() and last.item() == stored[1].item()


@pytest.mark.parametrize("cudnn", [True, False])
@pytest.mark.parametrize("efficient", [True, False])
@pytest.mark.parametrize("math_kernel", [True, False])
def test_a_masked_cuda_call_keeps_away_from_the_cudnn_kernel(
    cudnn: bool, efficient: bool, math_kernel: bool
) -> None:
    """The kernels permitted to a masked CUDA call, for every setting of
    torch's three flags (read, not run: no GPU is used)."""
    from torch.nn.attention import SDPBackend

    from dlmkit.models.nemotron_sigma.modeling_nemotron_sigma import (
        _kernels_for_masked_cuda_call,
    )

    flags = torch.backends.cuda
    saved = (
        flags.cudnn_sdp_enabled(),
        flags.mem_efficient_sdp_enabled(),
        flags.math_sdp_enabled(),
    )
    try:
        flags.enable_cudnn_sdp(cudnn)
        flags.enable_mem_efficient_sdp(efficient)
        flags.enable_math_sdp(math_kernel)
        kernels = _kernels_for_masked_cuda_call()
    finally:
        flags.enable_cudnn_sdp(saved[0])
        flags.enable_mem_efficient_sdp(saved[1])
        flags.enable_math_sdp(saved[2])
    if not cudnn:
        assert kernels is None
        return
    expected = [SDPBackend.EFFICIENT_ATTENTION] if efficient else []
    if math_kernel or not efficient:
        expected.append(SDPBackend.MATH)
    assert kernels == expected


def test_the_attention_is_the_registered_function_only() -> None:
    config = network_config()
    network = NemotronSigmaModel(config)
    assert network.config._attn_implementation == ATTENTION_IMPLEMENTATION
    with pytest.raises(ValueError, match="attn_implementation"):
        NemotronSigmaModel(network_config(attn_implementation="sdpa"))
    with pytest.raises(ValueError, match="attn_implementation"):
        network.set_attn_implementation("eager")


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"rope_parameters": {"rope_type": "default", "rope_theta": 1e6}}, "YaRN"),
        ({"is_causal": True}, "is_causal"),
        ({"tie_word_embeddings": True}, "tie_word_embeddings"),
        ({"embed_dim": 0}, "embed_dim"),
    ],
)
def test_the_configuration_refuses_what_the_network_does_not_compute(
    options: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        NemotronSigmaConfig(**options)


def test_the_configuration_refuses_another_yarn_factor() -> None:
    from dlmkit.models.nemotron_sigma.configuration_nemotron_sigma import (
        published_rope,
    )

    rope = {**published_rope(4096), "factor": 16.0}
    with pytest.raises(ValueError, match="factor"):
        NemotronSigmaConfig(rope_parameters=rope)
    rope = {**published_rope(4096), "mscale": 0.5}
    with pytest.raises(ValueError, match="mscale"):
        NemotronSigmaConfig(rope_parameters=rope)
    assert rope_factor(NemotronSigmaConfig(max_position_embeddings=8192)) == 0.5


def test_the_inference_only_objective_builds_saves_and_refuses_the_loss(
    tmp_path: Path,
) -> None:
    model = _small()
    assert isinstance(model.objective, InferenceOnlyObjective)
    assert model.representation is None
    model.save_pretrained(tmp_path)
    loaded = DiffusionLanguageModel.from_pretrained(tmp_path)
    assert isinstance(loaded.objective, InferenceOnlyObjective)
    assert loaded.config.to_dict()["objective"] == {"type": "inference_only"}
    ids = torch.randint(0, cases.BASE.vocab, (1, 8))
    with pytest.raises(ValueError, match="inference only"):
        loaded(ids)
