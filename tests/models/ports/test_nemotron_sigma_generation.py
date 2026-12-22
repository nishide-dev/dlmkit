"""``NemotronSigmaSampler`` against the publisher's generation for
Nemotron-Labs-Sigma, at small sizes with seeded random weights, on the CPU.

The references in
``tests/models/ports/references/nemotron-labs-sigma-generation.<run>.json``
were recorded with ``generate_sigma_generation_references.py`` from the
publisher's own ``generate`` (``nvidia/Nemotron-Labs-Sigma-8B``, at the
revision in ``sigma_cases.py``), run in a throwaway environment on the runs
of ``sigma_cases.GENERATION_CASES``: the weights of ``sigma_cases.py`` in a
checkpoint of the published layout, a prompt drawn there, the run's settings
and seed, with float32 and with bf16 weights, one intra-op thread. The tests
run the sampler on the composed model of ``nemotron_sigma_config`` with the
same weights (converted with ``.to(dtype)``), prompt, settings and a CPU
generator of the same seed (a distilled run takes the sampler the published
format's ``method_options`` gives its ``config.json``), and require, in
dtype, shape and SHA-256 of the bytes:

- the generated tokens (and the prompt before them);
- the backbone's input and output of every call, in order, and the output
  layer's output of every denoising call (the publisher computes none for a
  write);
- for every step: its state ``z``, its conditional logits (the output prior
  included), the guided and the conditional estimate, the argmax, and the
  number of calls it made (two with guidance);
- the keys and values in the cache after every write;
- the normalised embedding table and the noise-level ends of the network;
- ``nfe``: the publisher's (denoising calls) plus one write per block.

It is a regression target for these sizes, weights and runs, not a bound for
every input. Separately: every call of a run shows each cached position as it
was written; the self-conditioning input follows the marker flow; the random
draws are the documented ones in the documented order; the cached and the
uncached prediction of the sampler's states agree (to
``torch.testing.assert_close``'s defaults, float32), for a clean prefix and
for a prefix with committed noisy positions; and changes of the arithmetic's
order or precision are caught by the references.
"""

import contextlib
import hashlib
import json
import math
from collections.abc import Callable, Generator, Iterator
from pathlib import Path
from typing import Any, cast
from unittest import mock

import pytest
import torch
from torch import Tensor
from transformers import DynamicCache
from transformers.cache_utils import DynamicLayer

from dlmkit.models import (
    DiffusionLanguageModel,
    NemotronSigmaConfig,
    NemotronSigmaModel,
    nemotron_sigma_config,
)
from dlmkit.models.nemotron_sigma.published import FORMAT
from dlmkit.samplers import NemotronSigmaSampler, SamplerOutput, nemotron_sigma
from dlmkit.types import DiffusionState
from tests.models.ports import sigma_cases as cases

REFERENCES = Path(__file__).parent / "references"
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}
CASES = {case.name: case for case in cases.GENERATION_CASES}


@pytest.fixture
def one_thread() -> Iterator[None]:
    """One intra-op thread, as the references were recorded with."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def _reference(case: cases.GenerationCase) -> dict[str, Any]:
    path = REFERENCES / f"nemotron-labs-sigma-generation.{case.name}.json"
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


def _network_config(setting: cases.Setting) -> NemotronSigmaConfig:
    return NemotronSigmaConfig(
        vocab_size=setting.vocab,
        hidden_size=setting.hidden,
        intermediate_size=setting.intermediate,
        num_hidden_layers=setting.layers,
        num_attention_heads=setting.heads,
        num_key_value_heads=setting.kv_heads,
        head_dim=setting.head_dim,
        max_position_embeddings=setting.max_positions,
    )


def _model(dtype: torch.dtype, case: cases.GenerationCase) -> DiffusionLanguageModel:
    """The composed model of the case's setting and weights, with the
    default sampler the published format gives the case's ``config.json``,
    converted with ``.to(dtype)`` as the publisher's network was read."""
    torch.manual_seed(0)
    options = FORMAT.method_options
    assert options is not None
    extra = options(cases.generation_config(case), {})
    config = nemotron_sigma_config(network=_network_config(case.setting), **extra)
    model = DiffusionLanguageModel(config)
    model.network.load_state_dict(
        cases.weights(torch.float32, case.setting), strict=True
    )
    return model.to(dtype).eval()


def _sampler(
    case: cases.GenerationCase, model: DiffusionLanguageModel
) -> NemotronSigmaSampler:
    """The case's sampler: for a distilled run, the model's default sampler
    with the run's number of new tokens; otherwise the run's settings."""
    if case.distilled:
        config = model.config.sampler
        assert isinstance(config, dict)
        return NemotronSigmaSampler.from_config(
            {**config, "max_new_tokens": case.max_new_tokens}
        )
    return NemotronSigmaSampler(
        case.steps,
        method=case.method,
        block_length=case.block,
        score_temp=case.score_temp,
        guidance_scale=case.guidance,
        sampling_gamma_bounds=case.sampling_gamma_bounds,
        max_new_tokens=case.max_new_tokens,
    )


def _network(model: DiffusionLanguageModel) -> NemotronSigmaModel:
    return cast(NemotronSigmaModel, model.network)


def _layers(cache: DynamicCache) -> list[tuple[Tensor, Tensor]]:
    layers = []
    for layer in cache.layers:
        assert isinstance(layer, DynamicLayer)
        assert layer.keys is not None and layer.values is not None
        layers.append((layer.keys, layer.values))
    return layers


@contextlib.contextmanager
def _probes(model: DiffusionLanguageModel) -> Generator[dict[str, list[Any]]]:
    """Record every ``model.predict`` call (its state, cache and commit),
    the values at the publisher's observation points in the port's own
    modules, each step's estimates and the cache after each write."""
    network = _network(model)
    record: dict[str, list[Any]] = {
        "calls": [],
        "backbone": [],
        "steps": [],
        "writes": [],
    }
    current: list[tuple[str, Tensor]] = []
    handles = [
        network.model.register_forward_pre_hook(
            lambda module, args, kwargs: current.append(
                ("backbone_input", kwargs["inputs_embeds"].clone())
            ),
            with_kwargs=True,
        ),
        network.model.register_forward_hook(
            lambda module, args, output: current.append(
                ("backbone_output", output.last_hidden_state.clone())
            )
        ),
        network.lm_head.register_forward_hook(
            lambda module, args, output: current.append(("head_output", output.clone()))
        ),
    ]
    predict = model.predict

    def recorded_predict(
        state: DiffusionState,
        *,
        cache: DynamicCache | None = None,
        commit_until: int | None = None,
    ):
        start = None if cache is None else cache.get_seq_length()
        current.clear()
        prediction = predict(state, cache=cache, commit_until=commit_until)
        write = commit_until is not None
        for point, tensor in current:
            # The publisher computes no output at the clean positions.
            if not (write and point == "head_output"):
                record["backbone"].append({"point": point, **_described(tensor)})
        if write:
            assert cache is not None
            record["writes"].append(
                [
                    {"keys": _described(keys), "values": _described(values)}
                    for keys, values in _layers(cache)
                ]
            )
        record["calls"].append(
            {"state": state, "start": start, "commit_until": commit_until}
        )
        return prediction

    estimates = nemotron_sigma._Run._estimates

    def recorded_estimates(run: Any, z: Tensor, now: Any, estimate: Any):
        before = len(record["calls"])
        logits, conditional, guided = estimates(run, z, now, estimate)
        record["steps"].append(
            {
                "z": _described(z),
                "logits": _described(logits),
                "argmax": logits.argmax(-1)[0].tolist(),
                "guided": _described(guided),
                "mean": _described(conditional),
                "calls": len(record["calls"]) - before,
            }
        )
        return logits, conditional, guided

    try:
        with (
            mock.patch.object(model, "predict", recorded_predict),
            mock.patch.object(nemotron_sigma._Run, "_estimates", recorded_estimates),
        ):
            yield record
    finally:
        for handle in handles:
            handle.remove()


def _run(
    case: cases.GenerationCase, dtype: torch.dtype
) -> tuple[SamplerOutput, dict[str, list[Any]], DiffusionLanguageModel]:
    model = _model(dtype, case)
    sampler = _sampler(case, model)
    prompt = cases.generation_prompt(case)
    generator = torch.Generator().manual_seed(case.seed)
    with _probes(model) as probes:
        output = sampler.sample(
            model,
            prompt_ids=prompt,
            seq_len=case.prompt_length + case.max_new_tokens,
            generator=generator,
        )
    return output, probes, model


# --- agreement with the publisher -------------------------------------------


@pytest.mark.parametrize("name", sorted(CASES))
def test_the_references_were_recorded_from_these_weights_and_runs(name: str) -> None:
    case = CASES[name]
    reference = _reference(case)
    assert reference["repository"] == cases.REPOSITORY
    assert reference["revision"] == cases.REVISION
    environment = reference["environment"]
    assert environment["threads"] == 1
    assert environment["device"] == "cpu"
    assert environment["generator_device"] == cases.GENERATOR_DEVICE
    assert reference["sizes"] == case.setting.sizes()
    run = reference["run"]
    assert run["setting"] == case.setting.name
    assert run["config"] == cases.generation_config(case)
    for field in (
        "prompt_length",
        "max_new_tokens",
        "steps",
        "block",
        "method",
        "guidance",
        "score_temp",
        "seed",
        "distilled",
    ):
        assert run[field] == getattr(case, field), field
    bounds = case.sampling_gamma_bounds
    assert run["sampling_gamma_bounds"] == (None if bounds is None else list(bounds))
    if case.distilled:
        # The publisher took every setting from the configuration.
        assert run["generate_arguments"] == {"max_new_tokens": case.max_new_tokens}
    else:
        assert run["generate_arguments"]["sampler"] == case.method
        assert run["generate_arguments"]["time_schedule"] == "log_snr"
        assert run["generate_arguments"]["last_step_sampling"] == "argmax"
    for name_, dtype in DTYPES.items():
        inputs = reference["runs"][name_]["inputs"]
        weights = {
            key: _sha256(value)
            for key, value in cases.weights(dtype, case.setting).items()
        }
        assert inputs["weights"] == weights
        assert inputs["prompt"] == _described(cases.generation_prompt(case))


@pytest.mark.parametrize("dtype", sorted(DTYPES))
@pytest.mark.parametrize("name", sorted(CASES))
def test_the_run_gives_the_publishers_bits(
    name: str, dtype: str, one_thread: None
) -> None:
    case = CASES[name]
    recorded = _reference(case)["runs"][dtype]
    output, probes, model = _run(case, DTYPES[dtype])
    prompt = cases.generation_prompt(case)
    length = case.prompt_length + case.max_new_tokens
    assert output.tokens.shape == (1, length)
    assert torch.equal(output.tokens[:, : case.prompt_length], prompt)
    assert output.tokens[0, case.prompt_length :].tolist() == recorded["generated"]
    assert output.lengths is None
    assert len(probes["steps"]) == len(recorded["steps"])
    for index, (actual, expected) in enumerate(
        zip(probes["steps"], recorded["steps"], strict=True)
    ):
        assert actual == expected, index
    assert probes["writes"] == recorded["writes"]
    assert len(probes["backbone"]) == len(recorded["backbone"])
    for index, (actual, expected) in enumerate(
        zip(probes["backbone"], recorded["backbone"], strict=True)
    ):
        assert actual == expected, index
    # Every write the publisher makes, and the prompt's, is a call here.
    assert output.nfe == recorded["nfe"] + case.blocks
    assert output.nfe == len(probes["calls"])
    network = _network(model)
    assert (
        _described(network.normalized_embedding_matrix())
        == recorded["normalized_embedding_matrix"]
    )
    assert [_described(end) for end in network.gamma_endpoints()] == recorded[
        "gamma_endpoints"
    ]


def test_the_runs_cover_what_the_comparison_needs() -> None:
    """Every method, guidance 1 and above, several score temperatures, the
    learned noise-level ends and ranges given by argument and by a
    distilled configuration, a last block cut and a run of whole blocks,
    several blocks and one, a block past ``max_position_embeddings``, both
    dtypes."""
    runs = cases.GENERATION_CASES
    assert {case.method for case in runs} == set(nemotron_sigma.METHODS)
    assert {case.guidance == 1.0 for case in runs} == {True, False}
    assert {case.score_temp for case in runs} >= {0.3, 0.5, 0.75, 1.0}
    assert any(case.sampling_gamma_bounds is not None for case in runs)
    assert any(case.distilled for case in runs)
    assert any(
        case.sampling_gamma_bounds is None and not case.distilled for case in runs
    )
    assert {case.max_new_tokens % case.block == 0 for case in runs} == {True, False}
    assert {case.blocks for case in runs} >= {1, 2, 3}
    assert any(
        case.prompt_length + case.blocks * case.block > case.setting.max_positions
        and case.prompt_length + case.max_new_tokens <= case.setting.max_positions
        for case in runs
    )
    for case in runs:
        reference = _reference(case)
        assert set(reference["runs"]) == set(DTYPES)
        for run in reference["runs"].values():
            assert len(run["steps"]) == case.blocks * (case.steps + 1)
            assert len(run["writes"]) == case.blocks
            per_step = 2 if case.guidance != 1.0 else 1
            assert run["nfe"] == len(run["steps"]) * per_step
            assert all(step["calls"] == per_step for step in run["steps"])
            # The argmax changes between steps, so the comparison sees the
            # state move.
            argmaxes = [tuple(step["argmax"]) for step in run["steps"]]
            assert len(set(argmaxes)) > case.blocks


# --- the cache, the marker and the draws ----------------------------------------


def _same(shown: Tensor, written: Tensor) -> bool:
    return (
        shown.shape == written.shape
        and shown.dtype == written.dtype
        and torch.equal(shown, written)
    )


@pytest.mark.parametrize("dtype", sorted(DTYPES))
@pytest.mark.parametrize("name", ["ddim-guided", "ddim-three-blocks"])
def test_every_call_shows_the_cached_positions_as_they_were_written(
    name: str, dtype: str, one_thread: None
) -> None:
    """Each cached position has, in every later call, the state, time,
    self-conditioning input and token of the call that wrote it (shape,
    dtype, value); only writes commit, exactly the positions they add; the
    unguided call has no cache."""
    _, probes, _ = _run(CASES[name], DTYPES[dtype])
    written: dict[str, Tensor] = {}
    reads = 0
    for index, call in enumerate(probes["calls"]):
        state: DiffusionState = call["state"]
        start, commit = call["start"], call["commit_until"]
        if start is None:
            assert state.self_condition is None and state.clean_tokens is None
            assert state.attention_structure is None
            continue
        assert state.self_condition is not None and state.clean_tokens is not None
        fields = {
            "x": state.x,
            "t": state.t,
            "self_condition": state.self_condition,
            "clean_tokens": state.clean_tokens,
        }
        if start:
            reads += 1
            for field, value in fields.items():
                assert _same(value[:, :start], written[field]), (index, field)
        if commit is not None:
            assert commit == state.x.shape[1], index
            assert bool((state.t[:, start:] == 0).all()), index
            assert state.log_snr is None
            for field, value in fields.items():
                part = value[:, start:commit]
                written[field] = (
                    torch.cat([written[field], part], 1) if field in written else part
                )
        else:
            assert bool((state.t[:, start:] > 0).all()), index
    assert reads > 0


@pytest.mark.parametrize("name", ["ddpm-two-blocks", "ddim-guided"])
def test_the_self_conditioning_input_follows_the_marker_flow(
    name: str, one_thread: None
) -> None:
    """The first step of each block marks every block position as having no
    estimate (all ``-inf``); each later step gives the previous step's
    conditional estimate (not the guided one), float32; every cached
    position keeps the marker; the unguided call has none."""
    case = CASES[name]
    _, probes, _ = _run(case, torch.float32)
    conditional = [
        call
        for call in probes["calls"]
        if call["start"] is not None and call["commit_until"] is None
    ]
    unguided = [call for call in probes["calls"] if call["start"] is None]
    assert len(conditional) == case.blocks * (case.steps + 1)
    assert len(unguided) == (len(conditional) if case.guidance != 1.0 else 0)
    for call in unguided:
        assert call["state"].self_condition is None
    means = [step["mean"] for step in probes["steps"]]
    guided = [step["guided"] for step in probes["steps"]]
    for index, call in enumerate(conditional):
        state: DiffusionState = call["state"]
        start = call["start"]
        assert state.self_condition is not None
        assert state.self_condition.dtype == torch.float32
        assert bool(torch.isneginf(state.self_condition[:, :start]).all())
        given = state.self_condition[:, start:]
        if index % (case.steps + 1) == 0:
            assert bool(torch.isneginf(given).all()), index
        else:
            assert _described(given) == means[index - 1], index
            if case.guidance != 1.0:
                assert _described(given) != guided[index - 1], index


@pytest.mark.parametrize(
    ("name", "per_block"),
    [("ddpm-two-blocks", 5), ("fresh-x0-distilled", 5), ("ddim-guided", 1)],
)
def test_the_draws_are_the_documented_ones_in_order(
    name: str, per_block: int, one_thread: None
) -> None:
    """Every draw is a float64 ``torch.randn`` of ``[1, block, 16]`` from the
    generator: a block's initial state, then (``ddpm``, ``fresh_x0``) the
    noise of each of its ``steps`` transitions; the run leaves the generator
    where that many draws leave it, and does not touch the global one."""
    case = CASES[name]
    assert per_block == (1 if case.method == "ddim" else case.steps + 1)
    draws: list[Tensor] = []
    draw = nemotron_sigma._Run._draw

    def recorded(run: Any) -> Tensor:
        draws.append(draw(run))
        return draws[-1]

    model = _model(torch.float32, case)
    generator = torch.Generator().manual_seed(case.seed)
    global_state = torch.random.get_rng_state()
    with (
        mock.patch.object(nemotron_sigma._Run, "_draw", recorded),
        _probes(model) as probes,
    ):
        _sampler(case, model).sample(
            model,
            prompt_ids=cases.generation_prompt(case),
            seq_len=case.prompt_length + case.max_new_tokens,
            generator=generator,
        )
    assert torch.equal(torch.random.get_rng_state(), global_state)
    assert len(draws) == case.blocks * per_block
    replay = torch.Generator().manual_seed(case.seed)
    for made in draws:
        expected = torch.randn(1, case.block, 16, generator=replay, dtype=torch.float64)
        assert _same(made, expected)
    assert torch.equal(generator.get_state(), replay.get_state())
    # Each block's first state is its first draw.
    firsts = [probes["steps"][b * (case.steps + 1)]["z"] for b in range(case.blocks)]
    assert firsts == [_described(draws[b * per_block]) for b in range(case.blocks)]


# --- the cache against the uncached prediction -----------------------------------


def _logits(model: DiffusionLanguageModel, state: DiffusionState, **options: Any):
    with torch.no_grad():
        return model.predict(state, **options).logits


def _prefix(state: DiffusionState, end: int) -> DiffusionState:
    assert state.attention_structure is not None and state.position_ids is not None
    assert state.self_condition is not None and state.clean_tokens is not None
    log_snr = state.log_snr
    return DiffusionState(
        x=state.x[:, :end],
        t=state.t[:, :end],
        attention_structure=state.attention_structure[:, :, :end, :end],
        position_ids=state.position_ids[:, :end],
        self_condition=state.self_condition[:, :end],
        clean_tokens=state.clean_tokens[:, :end],
        log_snr=None if log_snr is None or log_snr.dim() < 2 else log_snr[:, :end],
    )


def _compare_cached_and_uncached(
    model: DiffusionLanguageModel, state: DiffusionState, prefix: int
) -> None:
    """Write the prefix of ``state`` (the same values as the state's), then
    predict its rest with the cache, and compare with the uncached
    prediction of the whole state; the prefix's keys and values with those
    of one call that writes the whole state's prefix."""
    cache = DynamicCache()
    _logits(model, _prefix(state, prefix), cache=cache, commit_until=prefix)
    cached = _logits(model, state, cache=cache)
    full = _logits(model, state)
    torch.testing.assert_close(cached, full[:, prefix:])
    whole = DynamicCache()
    _logits(model, state, cache=whole, commit_until=prefix)
    for (keys, values), (all_keys, all_values) in zip(
        _layers(cache), _layers(whole), strict=True
    ):
        torch.testing.assert_close(keys, all_keys)
        torch.testing.assert_close(values, all_values)


def _a_read_with_an_estimate(
    case: cases.GenerationCase,
) -> tuple[Any, DiffusionState, int]:
    """The model of a float32 run and the state of its second block's last
    conditional call (a cached prefix of the prompt and a block, and an
    estimate at the block's positions), with the prefix's length."""
    _, probes, model = _run(case, torch.float32)
    reads = [
        call
        for call in probes["calls"]
        if call["start"] is not None and call["commit_until"] is None
    ]
    call = reads[-1]
    assert call["start"] == case.prompt_length + case.block
    assert not bool(
        torch.isneginf(call["state"].self_condition[:, call["start"] :]).any()
    )
    return model, call["state"], call["start"]


def test_the_cached_and_the_uncached_prediction_agree_for_a_clean_prefix(
    one_thread: None,
) -> None:
    case = CASES["ddim-guided"]
    model, state, prefix = _a_read_with_an_estimate(case)
    _compare_cached_and_uncached(model, state, prefix)


def test_the_cached_and_the_uncached_prediction_agree_with_noisy_committed_positions(
    one_thread: None,
) -> None:
    """The prefix's last block is committed as noisy positions (a positive
    time, a log-SNR per position and estimates), as the cache takes though
    the sampler never writes them; the same values are shown when reading."""
    case = CASES["ddim-guided"]
    model, state, prefix = _a_read_with_an_estimate(case)
    assert state.self_condition is not None and state.log_snr is not None
    generator = torch.Generator().manual_seed(5)
    noisy = torch.arange(state.x.shape[1]) >= case.prompt_length
    x = state.x.clone()
    x[:, case.prompt_length : prefix] = torch.randn(
        1, case.block, 16, generator=generator, dtype=torch.float64
    )
    t = torch.where(noisy, state.t, 0.0)
    t[:, case.prompt_length : prefix] = 0.6
    log_snr = torch.where(noisy, -0.7, 0.0).double()[None]
    log_snr[:, prefix:] = state.log_snr
    self_condition = state.self_condition.clone()
    self_condition[:, case.prompt_length : prefix] = 0.5 * torch.randn(
        1, case.block, 16, generator=generator
    )
    mixed = DiffusionState(
        x=x,
        t=t,
        attention_structure=state.attention_structure,
        position_ids=state.position_ids,
        self_condition=self_condition,
        clean_tokens=state.clean_tokens,
        log_snr=log_snr,
    )
    _compare_cached_and_uncached(model, mixed, prefix)


# --- the references catch a wrong order or precision ---------------------------


def _regrouped_ancestral(z: Tensor, clean: Tensor, now: Any, then: Any, fresh: Tensor):
    c = -torch.expm1(then.gamma - now.gamma)
    kept = (1.0 - c) * ((then.signal / now.signal).sqrt() * z)
    moved = c * (then.alpha * clean)
    spread = (c * (1.0 - then.signal)).clamp(min=0).sqrt() * fresh
    return kept + (moved + spread)


def _single_precision_estimate(
    z: Tensor, estimate: Tensor, now: Any, score_temp: float
):
    clean = estimate.float().double()
    noise = ((z.float() - now.alpha.float() * estimate) / now.sigma.float()).double()
    if score_temp != 1.0:
        noise = noise / score_temp
        clean = (z - now.sigma * noise) / now.alpha
    return clean, noise


def _tempered_after(z: Tensor, estimate: Tensor, now: Any, score_temp: float):
    # The clean state kept, then the noise tempered: another order.
    clean = estimate.double()
    noise = (z - now.alpha * clean) / now.sigma.clamp(min=1e-8)
    return clean, noise / score_temp


def _float32_levels(clean_end: Tensor, noisy_end: Tensor, steps: int) -> Tensor:
    return torch.linspace(
        float(noisy_end), float(clean_end), steps + 1, dtype=torch.float32
    ).double()


MUTATIONS: dict[str, tuple[str, Callable[..., Any], str]] = {
    "ancestral regrouped": ("_ancestral", _regrouped_ancestral, "ddpm-two-blocks"),
    "estimate in float32": (
        "_clean_and_noise",
        _single_precision_estimate,
        "ddim-guided",
    ),
    "temperature after the clean state": (
        "_clean_and_noise",
        _tempered_after,
        "ddim-guided",
    ),
    "grid in float32": (
        "_noise_levels",
        _float32_levels,
        "ddpm-guided-gamma-bounds",
    ),
}


@pytest.mark.parametrize("mutation", sorted(MUTATIONS))
def test_the_references_catch_another_order_or_precision(
    mutation: str, one_thread: None
) -> None:
    attribute, replacement, name = MUTATIONS[mutation]
    case = CASES[name]
    recorded = _reference(case)["runs"]["float32"]
    with mock.patch.object(nemotron_sigma, attribute, replacement):
        _, probes, _ = _run(case, torch.float32)
    states = [step["z"] for step in probes["steps"]]
    expected = [step["z"] for step in recorded["steps"]]
    # The first state is drawn, the others follow the arithmetic.
    assert states[0] == expected[0]
    assert states != expected


def test_the_nominal_time_is_positive_and_the_cosine_schedules() -> None:
    """The time written at a noise level is the cosine schedule's: ``gamma
    = 2 log tan(pi t / 2)``."""
    gamma = torch.linspace(-5.0, 6.0, 12, dtype=torch.float64)
    time = nemotron_sigma._nominal_time(gamma)
    assert time.dtype == torch.float64
    assert bool((time > 0).all() & (time < 1).all())
    torch.testing.assert_close(2 * torch.log(torch.tan(math.pi * time / 2)), gamma)
