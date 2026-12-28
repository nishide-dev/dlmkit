"""``NemotronDiffusionSampler(use_cache=True)`` inside DLMKit, on a small
random Nemotron-Labs-Diffusion port.

The three kinds of calls keep their states; each passes a transformers
``DynamicCache`` made for the run: the prompt call keeps the prompt
(``commit_until = P``), a block call only reads the prefix before its block,
and the causal call after a block keeps that block (``commit_until = hi``).
So the call plan is that of the run without the cache, and the prediction of
a cached call holds only the positions after the cache's length before it.

The comparison that is promised is teacher-forced: each cached call's
prediction against the uncached prediction of the same state (float64 to an
absolute 1e-10, float32 to ``torch.testing.assert_close``'s defaults; the
thresholds of these small configurations, not bounds for every input). When
the same call plan is carried out to the same point, ``nfe`` is the same with
and without the cache. Token equality between a cached and an uncached run,
and so the point where a run with the end-of-sequence rule stops and its
``nfe``, is not promised (a small numerical difference can change a
discrete choice); the fixed-seed float64 comparison below is a regression
observation, not a proof of equivalence. Where a bias gives every decision
a margin far above that rounding, equal runs follow from the promise, and
are tested as such.

The comparisons with a reference of the publisher's routine are in
``test_nemotron_diffusion_routine.py``.
"""

from typing import Any, cast

import pytest
import torch
from torch import Tensor
from transformers import DynamicCache

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional import eos_end
from dlmkit.methods import BoundMethod, nemotron_diffusion_method
from dlmkit.models import NemotronLabsDiffusionModel
from dlmkit.models._prefix_cache import layer_lengths
from dlmkit.parameterizations import SoftmaxParameterization
from dlmkit.registry import from_config, register, to_config
from dlmkit.samplers import NemotronDiffusionSampler, Sampler, SamplerOutput
from dlmkit.types import DiffusionState, Prediction
from tests.samplers.networks import swapped
from tests.support.nemotron_reference import (
    EOS,
    MASK,
    PAD,
    Bias,
    Rule,
    install,
    network_config,
    network_of,
)
from tests.support.nemotron_reference import bound as model

FLOAT64_ATOL = 1e-10
DTYPES = [torch.float64, torch.float32]
BLOCKS = 3
# A prompt length and a block length that differ, both nonzero, so that a
# misread coordinate (absolute against cache-relative) shows.
SHAPES = [(3, 4), (5, 2), (2, 1)]


def _prompt(batch: int, length: int, seed: int = 0) -> Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(3, MASK, (batch, length), generator=generator)


def _cache_length(cache: DynamicCache) -> int:
    lengths = set(layer_lengths(cache))
    assert len(lengths) <= 1
    return lengths.pop() if lengths else 0


class _Calls:
    """Wraps ``model.predict`` and records each call: the state, the cache,
    its length before and after the call, the keywords, the prediction's
    logits and the logits of the uncached prediction of the same state (made
    right after the call, under the same hooks)."""

    def __init__(self, bound: BoundMethod, monkeypatch: pytest.MonkeyPatch) -> None:
        self.original = bound.predict
        self.calls: list[dict[str, Any]] = []
        monkeypatch.setattr(bound, "predict", self._predict)

    def _predict(self, state: DiffusionState, **options: Any) -> Prediction:
        cache = options.get("cache")
        before = None if cache is None else _cache_length(cache)
        prediction = self.original(state, **options)
        with torch.no_grad():
            uncached = cast(Tensor, self.original(state).logits)
        self.calls.append(
            {
                "state": state,
                "cache": cache,
                "options": dict(options),
                "before": before,
                "after": None if cache is None else _cache_length(cache),
                "logits": cast(Tensor, prediction.logits).clone(),
                "uncached": uncached,
            }
        )
        return prediction


def _is_lower_triangular(state: DiffusionState) -> bool:
    structure = state.attention_structure
    assert structure is not None
    return torch.equal(structure, torch.ones_like(structure).tril())


def _sample(
    bound: BoundMethod,
    prompt: Tensor,
    block_length: int,
    *,
    seed: int = 0,
    bias: Bias | None = None,
    blocks: int = BLOCKS,
    **options: Any,
) -> SamplerOutput:
    handle = install(network_of(bound), bias or Bias())
    try:
        return NemotronDiffusionSampler(block_length, **options).sample_bound(
            bound,
            prompt_ids=prompt,
            seq_len=prompt.shape[1] + block_length * blocks,
            generator=torch.Generator().manual_seed(seed),
        )
    finally:
        handle.remove()


# --- each call against the uncached call on its state --------------------------


@pytest.mark.parametrize("temperature", [0.0, 0.8])
@pytest.mark.parametrize("threshold", [None, 0.5])
@pytest.mark.parametrize(("prompt_length", "block_length"), SHAPES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_each_cached_call_agrees_with_the_uncached_call_on_its_state(
    dtype: torch.dtype,
    prompt_length: int,
    block_length: int,
    threshold: float | None,
    temperature: float,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two rows, three blocks. The prompt call keeps the prompt; a causal
    call after a block starts at that block's start and keeps it; a block
    call starts at its block's start and keeps nothing. Each prediction holds
    the positions from the cache's length before the call on, and agrees
    with those positions of the uncached prediction of the same state."""
    bound = model(dtype)
    calls = _Calls(bound, monkeypatch)
    out = _sample(
        bound,
        _prompt(2, prompt_length, 1),
        block_length,
        threshold=threshold,
        temperature=temperature,
        use_cache=True,
    )
    assert out.nfe == len(calls.calls)
    caches = {id(call["cache"]) for call in calls.calls}
    assert len(caches) == 1
    kinds = []
    for index, call in enumerate(calls.calls):
        state, n = call["state"], call["state"].x.shape[1]
        assert isinstance(call["cache"], DynamicCache)
        if index == 0:
            assert n == prompt_length and _is_lower_triangular(state)
            kind, start, kept = "prompt", 0, prompt_length
        elif _is_lower_triangular(state) and n > calls.calls[index - 1]["after"]:
            # A causal call after the block that ends at n.
            kind, start, kept = "causal", n - block_length, n
        else:
            kind, start, kept = "block", n - block_length, n - block_length
        kinds.append(kind)
        assert call["before"] == start
        assert call["after"] == kept
        if kind == "block":
            assert call["options"] == {"cache": call["cache"]}
        else:
            assert call["options"] == {"cache": call["cache"], "commit_until": n}
        logits = call["logits"]
        assert logits.shape[:2] == (2, n - start)
        expected = call["uncached"][:, start:]
        if dtype == torch.float64:
            torch.testing.assert_close(logits, expected, rtol=0.0, atol=FLOAT64_ATOL)
        else:
            torch.testing.assert_close(logits, expected)
    # Two blocks or more ran, each after a causal call (the prompt call for the
    # first) and none after the last.
    assert kinds[0] == "prompt" and kinds.count("causal") == BLOCKS - 1
    if block_length > 1:
        assert kinds[-1] == "block"


@pytest.mark.parametrize("use_cache", [False, True])
@pytest.mark.parametrize("temperature", [0.0, 0.8])
@pytest.mark.parametrize(("prompt_length", "block_length"), [(3, 4), (5, 2), (6, 3)])
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_the_tokens_come_from_the_positions_they_are_read_at(
    dtype: torch.dtype,
    prompt_length: int,
    block_length: int,
    temperature: float,
    use_cache: bool,
) -> None:
    """A bias makes the output of every position decisive: each seed comes
    from the last output of a causal call and each other token from the
    output of a block call at its own position. The tokens are where the
    bias puts them, so the reads (relative to the cache with it) are at the
    right coordinates."""
    rules = []
    expected: dict[int, int] = {}
    for b in range(BLOCKS):
        lo = prompt_length + b * block_length
        expected[lo] = 3 + (lo * 7) % 50
        rules.append(Rule(causal=True, position=lo - 1, token=expected[lo]))
        for position in range(lo + 1, lo + block_length):
            expected[position] = 3 + (position * 11) % 50
            rules.append(
                Rule(causal=False, position=position, token=expected[position])
            )
    out = _sample(
        model(dtype),
        _prompt(2, prompt_length, 2),
        block_length,
        bias=Bias(rules),
        temperature=temperature,
        use_cache=use_cache,
    )
    for position, token in expected.items():
        assert out.tokens[:, position].tolist() == [token, token]


# --- the number of calls --------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("temperature", [0.0, 0.8])
@pytest.mark.parametrize("threshold", [None, 0.0])
@pytest.mark.parametrize(("prompt_length", "block_length"), SHAPES)
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
def test_the_same_plan_makes_the_same_number_of_calls(
    dtype: torch.dtype,
    prompt_length: int,
    block_length: int,
    threshold: float | None,
    temperature: float,
    seed: int,
) -> None:
    """With the mask token kept away from every output (no seed or candidate
    is the mask), the plan does not depend on the tokens: a block of ``n``
    positions takes ``n - 1`` calls by count, or one with a threshold of 0
    (nothing is below it). Both runs carry it out in full: the prompt call,
    the block calls, and a causal call between blocks."""
    prompt = _prompt(2, prompt_length, seed)
    runs = [
        _sample(
            model(dtype),
            prompt,
            block_length,
            seed=seed,
            threshold=threshold,
            temperature=temperature,
            use_cache=use_cache,
        )
        for use_cache in (False, True)
    ]
    calls_per_block = {False: block_length - 1, True: 1}[threshold == 0.0]
    per_block = min(calls_per_block, block_length - 1)
    planned = 1 + BLOCKS * per_block + (BLOCKS - 1)
    assert runs[0].nfe == runs[1].nfe == planned


@pytest.mark.parametrize("offset", [1, 3], ids=["inside", "last"])
@pytest.mark.parametrize("block", [0, 1])
def test_an_eos_placed_in_both_runs_stops_them_at_the_same_call(
    block: int, offset: int
) -> None:
    """An EOS that the bias places stops both runs after the same call: the
    same plan carried out to the same point."""
    prompt_length, block_length = 3, 4
    position = prompt_length + block * block_length + offset
    bias = Bias([Rule(causal=False, position=position, token=EOS)])
    runs = [
        _sample(
            model(),
            _prompt(2, prompt_length, 4),
            block_length,
            bias=bias,
            eos_token_id=EOS,
            pad_token_id=PAD,
            use_cache=use_cache,
        )
        for use_cache in (False, True)
    ]
    for out in runs:
        assert out.lengths is not None
        assert out.lengths.tolist() == [position + 1] * 2
    # The calls up to the one that reveals the EOS: the prompt call, three
    # block calls and a causal call per earlier block, then ``offset`` calls
    # of this block (one reveal each, by count).
    assert runs[0].nfe == runs[1].nfe == 1 + block * (block_length - 1 + 1) + offset


# --- the end-of-sequence rule with the cache -----------------------------------------


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("temperature", [0.0, 0.9])
@pytest.mark.parametrize("threshold", [None, 0.6])
@pytest.mark.parametrize("block_length", [1, 3])
def test_with_the_cache_the_rule_gives_the_cached_run_without_it_cut_afterwards(
    block_length: int, threshold: float | None, temperature: float, seed: int
) -> None:
    """Bit for bit, between two cached runs: the tokens up to each row's end
    and the lengths are those of the cached run without the rule from the
    same generator state, cut with the same rule; the rule makes no more
    calls. The EOS ids and the mask token are not kept away."""
    bound = model()
    prompt = _prompt(3, 4, seed)
    bias = Bias(suppressed=())
    eos = [EOS, 3, 4]
    ruled = _sample(
        bound,
        prompt,
        block_length,
        seed=seed,
        bias=bias,
        blocks=4,
        threshold=threshold,
        temperature=temperature,
        eos_token_id=eos,
        pad_token_id=PAD,
        use_cache=True,
    )
    free_run = _sample(
        bound,
        prompt,
        block_length,
        seed=seed,
        bias=bias,
        blocks=4,
        threshold=threshold,
        temperature=temperature,
        use_cache=True,
    )
    tokens = free_run.tokens
    free = torch.zeros_like(tokens, dtype=torch.bool)
    free[:, prompt.shape[1] :] = True
    _, lengths = eos_end(tokens, free & (tokens != MASK), free, eos)
    assert ruled.lengths is not None and torch.equal(ruled.lengths, lengths)
    for row, end in enumerate(lengths.tolist()):
        assert torch.equal(ruled.tokens[row, :end], tokens[row, :end])
        assert bool((ruled.tokens[row, end:] == PAD).all())
    assert ruled.nfe is not None and free_run.nfe is not None
    assert ruled.nfe <= free_run.nfe


# --- an observation, not a promise ---------------------------------------------------


@pytest.mark.parametrize("eos", [False, True], ids=["no_rule", "rule"])
@pytest.mark.parametrize("temperature", [0.0, 0.8])
@pytest.mark.parametrize("threshold", [None, 0.5])
def test_runs_whose_decisions_have_a_wide_margin_are_the_same_with_the_cache(
    threshold: float | None, temperature: float, eos: bool
) -> None:
    """A bias of 100 on the chosen token at every generated position (and an
    EOS placed in the second block) gives every argmax, reveal order,
    threshold comparison and seed a margin far above the rounding that the
    per-call comparison bounds. So the cached run gives the uncached run's
    tokens, lengths and number of calls because of that margin, not by
    chance."""
    prompt_length, block_length = 3, 4
    eos_position = prompt_length + block_length + 2
    rules = []
    for b in range(BLOCKS):
        lo = prompt_length + b * block_length
        rules.append(Rule(causal=True, position=lo - 1, token=3 + lo % 50))
        for position in range(lo + 1, lo + block_length):
            token = EOS if position == eos_position else 3 + (position * 11) % 50
            rules.append(Rule(causal=False, position=position, token=token))
    options: dict[str, Any] = {"threshold": threshold, "temperature": temperature}
    if eos:
        options.update(eos_token_id=EOS, pad_token_id=PAD)
    runs = [
        _sample(
            model(),
            _prompt(2, prompt_length, 6),
            block_length,
            bias=Bias(rules),
            use_cache=use_cache,
            **options,
        )
        for use_cache in (False, True)
    ]
    assert torch.equal(runs[0].tokens, runs[1].tokens)
    assert runs[0].nfe == runs[1].nfe
    if eos:
        assert runs[0].lengths is not None and runs[1].lengths is not None
        assert torch.equal(runs[0].lengths, runs[1].lengths)
        assert runs[1].lengths.tolist() == [eos_position + 1] * 2


# Shown when an observation below fails: its decisions are left to the random
# network, so their margins are not controlled.
OBSERVATION = (
    "an observation in float64 on the CPU with the locked versions, not a "
    "promise: check a mismatch against the decision margins (the per-call "
    "comparison bounds the cache's rounding) before treating it as a defect"
)

OBSERVED: list[dict[str, Any]] = [
    {"threshold": None, "temperature": 0.0},
    {"threshold": 0.5, "temperature": 0.0},
    {"threshold": 0.9, "temperature": 0.8},
    {"threshold": None, "temperature": 0.8, "eos": True},
    {"threshold": 0.5, "temperature": 0.0, "eos": True},
]


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("block_length", [1, 4])
@pytest.mark.parametrize("case", range(len(OBSERVED)))
def test_tokens_and_calls_of_a_cached_float64_run_as_a_fixed_seed_regression(
    case: int, block_length: int, seed: int
) -> None:
    """A regression observation, not a promise: on this float64 model and
    these seeds the cached run gives the uncached run's tokens, lengths and
    number of calls (EOS and the mask token are not kept away). A small
    numerical difference at a discrete choice can make two runs differ, and
    with the end-of-sequence rule stop on different calls. The runs above
    whose decisions have a wide margin are the ones that follow from the
    cache's promise."""
    options = dict(OBSERVED[case])
    eos = options.pop("eos", False)
    if eos:
        options.update(eos_token_id=[EOS, 3, 4], pad_token_id=PAD)
    bound = model()
    prompt = _prompt(3, 5, 10 + seed)
    runs = [
        _sample(
            bound,
            prompt,
            block_length,
            seed=seed,
            bias=Bias(suppressed=()),
            use_cache=use_cache,
            **options,
        )
        for use_cache in (False, True)
    ]
    assert torch.equal(runs[0].tokens, runs[1].tokens), OBSERVATION
    assert runs[0].nfe == runs[1].nfe, OBSERVATION
    if eos:
        assert runs[0].lengths is not None and runs[1].lengths is not None
        assert torch.equal(runs[0].lengths, runs[1].lengths), OBSERVATION


# --- refusals ------------------------------------------------------------------------


def _refused(
    bound: BoundMethod,
    monkeypatch: pytest.MonkeyPatch,
    match: str,
) -> None:
    """``sample`` with the cache raises before any draw from its generator or
    the global one, and before any prediction; without the cache the model
    samples."""
    calls = _Calls(bound, monkeypatch)
    generator = torch.Generator().manual_seed(3)
    before, global_before = generator.get_state(), torch.get_rng_state()
    with pytest.raises(IncompatibleComponentsError, match=match):
        NemotronDiffusionSampler(3, temperature=1.0, use_cache=True).sample_bound(
            bound, prompt_ids=_prompt(2, 4), seq_len=10, generator=generator
        )
    assert torch.equal(generator.get_state(), before)
    assert torch.equal(torch.get_rng_state(), global_before)
    assert not calls.calls
    out = NemotronDiffusionSampler(3, temperature=1.0).sample_bound(
        bound, prompt_ids=_prompt(2, 4), seq_len=10, generator=generator
    )
    assert out.nfe == len(calls.calls) > 0


def test_a_network_without_the_cache_is_refused_before_any_draw_or_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The port under a rotary embedding that changes with the call
    (``"dynamic"``) declares structures and positions but not the cache."""
    config = network_config()
    config.rope_parameters = {
        "rope_type": "dynamic",
        "rope_theta": 10000.0,
        "factor": 2.0,
        "llama_4_scaling_beta": 0.1,
        "original_max_position_embeddings": config.max_position_embeddings,
    }
    network = NemotronLabsDiffusionModel(config)
    bound = nemotron_diffusion_method(mask_token_id=MASK).bind(network)
    bound = bound.to(torch.float64).eval()
    assert "prefix_cache" not in network.capabilities
    assert "position_ids" in network.capabilities
    _refused(bound, monkeypatch, "prefix_cache")


class _Mean(SoftmaxParameterization):
    """Averages the logits over the positions, and does not declare again."""

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: Any
    ) -> Prediction:
        mean = raw.mean(dim=1, keepdim=True).expand_as(raw)
        return super().forward(mean, state, process=process)


@register("test_nemotron_diffusion_cache_mean")
class _RegisteredMean(_Mean):
    pass


def test_a_parameterization_that_is_not_positionwise_is_refused_before_any_draw_or_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bound = swapped(model(), parameterization=_RegisteredMean())
    _refused(bound, monkeypatch, "positionwise")


# --- the options -----------------------------------------------------------------


def test_use_cache_is_kept_in_the_configuration() -> None:
    sampler = NemotronDiffusionSampler(4, use_cache=True)
    assert sampler.use_cache is True
    assert "prefix_cache" in sampler.requires_network
    assert "prefix_cache" not in NemotronDiffusionSampler(4).requires_network
    config = to_config(sampler)
    assert config["use_cache"] is True
    rebuilt = cast(NemotronDiffusionSampler, from_config(config, kind=Sampler))
    assert rebuilt.use_cache is True
    assert "prefix_cache" in rebuilt.requires_network


def test_the_step_form_is_refused_with_the_cache_too() -> None:
    with pytest.raises(ValueError, match="step form"):
        NemotronDiffusionSampler(3, use_cache=True).scheduler_bound(model())


def test_each_run_has_its_own_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    """A new cache for every run, empty at its first call: two runs of one
    sampler give the same tokens."""
    bound = model()
    calls = _Calls(bound, monkeypatch)
    sampler = NemotronDiffusionSampler(2, use_cache=True)
    prompt = _prompt(2, 3)
    first = sampler.sample_bound(bound, prompt_ids=prompt, seq_len=9)
    count = len(calls.calls)
    second = sampler.sample_bound(bound, prompt_ids=prompt, seq_len=9)
    assert torch.equal(first.tokens, second.tokens)
    assert calls.calls[0]["before"] == calls.calls[count]["before"] == 0
    assert calls.calls[0]["cache"] is not calls.calls[count]["cache"]
