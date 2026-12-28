"""Specification tests of ``NemotronDiffusionSampler``: its tokens, number of
calls and calls against a reference of the publisher's routine written in
the tests from a description of that routine (``tests/support/
nemotron_reference.py``), on a small random Nemotron-Labs-Diffusion port.

These are not comparisons with the publisher's code or outputs: the
reference is a specification, run on DLMKit's port of the network in the
publisher's call shape (a causal call on the prompt filling a transformers
cache, block calls on the cache, causal calls keeping each block). The
sampler computes each call in one pass under an attention structure
instead, so the two agree within rounding; in float64 on the CPU, with
these small random models, every decision was far enough from it for the
tokens to agree exactly (not promised for other environments). The cached
form (``use_cache=True``) is compared with the same reference, and every
input of its calls with the description of that form.

The comparisons of tokens and counts run one row, where the routine's batch
behaviour (one row's EOS ending the block of every row) and the
end-of-sequence rule of the sampler cannot differ. The number of calls
differs from the routine's count by design: the sampler counts the call on
the prompt and makes no causal call after the last block it runs, and when a
seed is EOS it ends there, where the routine still calls the block once when
the block holds more positions. A bias on the output layer (``Bias``) places
EOS and the mask token where a case needs them, and keeps them away
elsewhere.
"""

from typing import Any, cast

import pytest
import torch
from torch import Tensor
from transformers import DynamicCache

from dlmkit.protocols import HasMaskingSchedule
from dlmkit.samplers import NemotronDiffusionSampler, SamplerOutput
from dlmkit.types import DiffusionState
from tests.support.nemotron_reference import (
    EOS,
    MASK,
    PAD,
    Bias,
    Reference,
    Rule,
    install,
    network_of,
    record_calls,
    reference,
)
from tests.support.nemotron_reference import bound as model

BLOCKS = 3


def _prompt(length: int, seed: int = 0) -> Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(3, MASK, (1, length), generator=generator)


def _run(
    prompt: Tensor,
    block_length: int,
    *,
    bias: Bias | None = None,
    seed: int = 0,
    eos: int | None = None,
    blocks: int = BLOCKS,
    use_cache: bool = False,
    **options: Any,
) -> tuple[SamplerOutput, Reference]:
    """The sampler's output (with the cache or not) and the reference's, with
    the same bias and a generator of the same seed each."""
    bound = model()
    bias = bias or Bias()
    new = block_length * blocks
    expected = reference(
        network_of(bound),
        prompt,
        new,
        block_length,
        eos_token_id=eos,
        generator=torch.Generator().manual_seed(seed),
        bias=bias,
        **options,
    )
    sampler = NemotronDiffusionSampler(
        block_length,
        eos_token_id=eos,
        pad_token_id=None if eos is None else PAD,
        use_cache=use_cache,
        **options,
    )
    handle = install(network_of(bound), bias)
    try:
        out = sampler.sample_bound(
            bound,
            prompt_ids=prompt,
            seq_len=prompt.shape[1] + new,
            generator=torch.Generator().manual_seed(seed),
        )
    finally:
        handle.remove()
    return out, expected


def _output(out: SamplerOutput) -> Tensor:
    """The row's output: cut at its end with the rule, whole without it."""
    if out.lengths is None:
        return out.tokens[0]
    return out.tokens[0, : int(out.lengths[0])]


# --- tokens and calls -----------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("temperature", [0.0, 0.8])
@pytest.mark.parametrize("threshold", [None, 0.3, 0.9])
@pytest.mark.parametrize("block_length", [1, 2, 4])
@pytest.mark.parametrize("prompt_length", [1, 3, 6])
def test_tokens_and_calls_are_the_routines(
    prompt_length: int,
    block_length: int,
    threshold: float | None,
    temperature: float,
    seed: int,
) -> None:
    """Without EOS, the run goes to the last block in both, and the sampler's
    count (the call on the prompt included, no causal call after the last
    block) equals the routine's (the causal call after the last block
    included, the call on the prompt not)."""
    out, expected = _run(
        _prompt(prompt_length, seed),
        block_length,
        seed=seed,
        threshold=threshold,
        temperature=temperature,
    )
    assert torch.equal(out.tokens[0], expected.tokens[0])
    assert out.nfe == expected.nfe
    assert out.lengths is None
    assert out.num_masked is not None and int(out.num_masked[0]) == 0


@pytest.mark.parametrize("threshold", [None, 0.5])
@pytest.mark.parametrize("block_length", [1, 3])
def test_the_calls_are_the_routines_without_the_last_causal_call(
    block_length: int, threshold: float | None
) -> None:
    """The prompt call and each causal call between blocks are lower
    triangular; a block call is not, unless the block has one position (it
    then sees the prefix and itself, as a causal call does)."""
    prompt = _prompt(4, 3)
    bound = model()
    new = block_length * BLOCKS
    expected = reference(
        network_of(bound), prompt, new, block_length, threshold=threshold
    )
    kinds, handle = record_calls(network_of(bound))
    try:
        out = NemotronDiffusionSampler(block_length, threshold=threshold).sample_bound(
            bound, prompt_ids=prompt, seq_len=4 + new
        )
    finally:
        handle.remove()
    block_kind = "causal" if block_length == 1 else "block"
    names = {"prompt": "causal", "block": block_kind, "commit": "causal"}
    assert expected.calls[-1] == "commit"
    assert kinds == [names[call] for call in expected.calls[:-1]]
    assert out.nfe == len(kinds)


def _expected_structure(kind: str, lo: int, hi: int) -> Tensor:
    """The structure the description gives each kind of call: lower
    triangular for the prompt call and a causal call; for a block call,
    lower triangular over the positions before the block and every position
    up to the block's end for the block's rows."""
    allowed = torch.ones(hi, hi, dtype=torch.bool).tril()
    if kind == "block":
        allowed[lo:hi] = True
    return allowed


@pytest.mark.parametrize("threshold", [None, 0.5])
@pytest.mark.parametrize("block_length", [1, 3])
def test_every_call_state_is_the_description(
    block_length: int, threshold: float | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every state given to ``model.predict``: the tokens the reference's
    call stands for, the structure of its kind, the positions ``0 .. n - 1``
    and one time per row: 0 for the prompt call and the causal calls; for a
    block call, the schedule's time at the masked fraction of the positions
    to generate (the positions after the block are all masked). The tiny
    network reads neither the time nor explicit positions, so only this
    test pins them."""
    prompt_length, blocks, batch = 4, 3, 2
    prompt = torch.cat([_prompt(prompt_length, 21), _prompt(prompt_length, 22)])
    bound = model()
    new = block_length * blocks
    length = prompt_length + new
    expected = reference(
        network_of(bound), prompt, new, block_length, threshold=threshold
    )
    states: list[DiffusionState] = []
    predict = bound.predict

    def recording(state: DiffusionState, **options: Any) -> Any:
        states.append(state)
        return predict(state, **options)

    monkeypatch.setattr(bound, "predict", recording)
    NemotronDiffusionSampler(block_length, threshold=threshold).sample_bound(
        bound, prompt_ids=prompt, seq_len=length
    )
    calls, inputs = expected.calls[:-1], expected.inputs[:-1]
    assert len(states) == len(calls)
    schedule = cast(HasMaskingSchedule, bound.process).schedule
    for state, kind, tokens in zip(states, calls, inputs, strict=True):
        n = tokens.shape[1]
        lo = n - block_length if kind == "block" else n
        assert torch.equal(state.x, tokens)
        assert state.attention_mask is None
        structure = state.attention_structure
        assert structure is not None
        assert torch.equal(
            structure.expand(batch, 1, n, n),
            _expected_structure(kind, lo, n).expand(batch, 1, n, n),
        )
        assert state.position_ids is not None
        assert torch.equal(
            state.position_ids.expand(batch, n), torch.arange(n).expand(batch, n)
        )
        assert state.t.shape == (batch,)
        if kind == "block":
            masked = (tokens[:, prompt_length:] == MASK).sum(-1) + (length - n)
            fraction = masked.double() / new
            time = schedule.time_at_masked_fraction(fraction)
            torch.testing.assert_close(state.t.double(), time.double())
            assert bool((state.t > 0).all())
        else:
            assert bool((state.t == 0).all())


# --- the end of a row, and the number of calls ------------------------------------


def _eos_in_block(
    prompt_length: int, block_length: int, block: int, offset: int
) -> Bias:
    position = prompt_length + block * block_length + offset
    return Bias([Rule(causal=block_length == 1, position=position, token=EOS)])


@pytest.mark.parametrize("threshold", [None, 0.5])
@pytest.mark.parametrize("block", [0, 1])
@pytest.mark.parametrize("offset", [1, 3], ids=["inside", "last"])
def test_an_eos_revealed_in_a_block_ends_the_row_with_the_routines_tokens_and_calls(
    offset: int, block: int, threshold: float | None
) -> None:
    """An EOS revealed by a block call: at the block's second position (the
    row ends after the call that reveals it, as the routine's check ends the
    block) or at its last (the row ends once the block is full). The routine
    then makes one more causal call and returns; the sampler stops, and
    counts the call on the prompt instead: the same number."""
    prompt_length, block_length = 3, 4
    bias = _eos_in_block(prompt_length, block_length, block, offset)
    out, expected = _run(
        _prompt(prompt_length, 5),
        block_length,
        bias=bias,
        eos=EOS,
        threshold=threshold,
    )
    end = prompt_length + block * block_length + offset + 1
    assert out.lengths is not None and int(out.lengths[0]) == end
    assert torch.equal(_output(out), expected.tokens[0])
    assert expected.calls[-1] == "commit"
    assert out.nfe == expected.nfe
    # Padding after the end, and no mask before it.
    assert bool((out.tokens[0, end:] == PAD).all())
    assert out.num_masked is not None and int(out.num_masked[0]) == 0


@pytest.mark.parametrize("block", [0, 1], ids=["from_the_prompt", "after_a_block"])
def test_an_eos_seed_of_a_longer_block_ends_the_row_one_call_earlier(
    block: int,
) -> None:
    """A seed that is EOS ends the row where it is placed. With more than one
    position in the block, the routine still calls the block once (the block
    holds masks), then makes its causal call: the sampler's count is one
    below the routine's."""
    prompt_length, block_length = 3, 4
    seed_position = prompt_length + block * block_length
    bias = Bias([Rule(causal=True, position=seed_position - 1, token=EOS)])
    out, expected = _run(_prompt(prompt_length, 7), block_length, bias=bias, eos=EOS)
    assert out.lengths is not None and int(out.lengths[0]) == seed_position + 1
    assert torch.equal(_output(out), expected.tokens[0])
    assert out.nfe == expected.nfe - 1
    # The prompt call, each earlier block's calls and its causal call.
    assert out.nfe == 1 + block * (block_length - 1 + 1)
    assert expected.calls[-2:] == ["block", "commit"]


@pytest.mark.parametrize("block", [0, 2], ids=["from_the_prompt", "after_blocks"])
def test_an_eos_seed_of_a_one_position_block_has_the_routines_count(block: int) -> None:
    """With one position per block, the routine makes no block call for a
    seed (the block holds no mask) and its causal call stands for the
    sampler's call on the prompt: the same number."""
    prompt_length = 3
    seed_position = prompt_length + block
    bias = Bias([Rule(causal=True, position=seed_position - 1, token=EOS)])
    out, expected = _run(_prompt(prompt_length, 8), 1, bias=bias, eos=EOS, blocks=4)
    assert out.lengths is not None and int(out.lengths[0]) == seed_position + 1
    assert torch.equal(_output(out), expected.tokens[0])
    assert out.nfe == expected.nfe == 1 + block
    assert "block" not in expected.calls


def test_an_eos_that_never_comes_leaves_the_full_width() -> None:
    out, expected = _run(_prompt(5, 9), 2, eos=EOS, threshold=0.4)
    assert out.lengths is not None and int(out.lengths[0]) == out.tokens.shape[1]
    assert torch.equal(_output(out), expected.tokens[0])
    assert out.nfe == expected.nfe


# --- masks left in a block ------------------------------------------------------------


def test_a_mask_before_an_eos_keeps_the_row_going_and_is_counted() -> None:
    """A position whose candidate is always the mask token stays masked
    through the block's calls (each reveals it as a mask, up to the cap of
    ``block_length`` calls), and the block is kept with it. An EOS revealed
    in the next block is after that mask, so the row does not end: the run
    makes every call of the run without the rule, and the mask is counted.
    (The routine returns after that block instead, as its check after a
    block reads only whether an EOS was generated.)"""
    prompt_length, block_length = 3, 4
    lo = prompt_length
    bias = Bias(
        [
            Rule(causal=False, position=lo + 1, token=MASK),
            Rule(causal=False, position=lo + 2, token=7, strength=30.0),
            Rule(causal=False, position=lo + 3, token=8, strength=20.0),
            Rule(causal=False, position=lo + block_length + 1, token=EOS),
        ]
    )
    prompt = _prompt(prompt_length, 11)
    out, expected = _run(prompt, block_length, bias=bias, eos=EOS, threshold=0.5)
    without, _ = _run(prompt, block_length, bias=bias, threshold=0.5)
    length = prompt_length + block_length * BLOCKS
    assert out.lengths is not None and int(out.lengths[0]) == length
    assert int(out.tokens[0, lo + 1]) == MASK
    assert int(out.tokens[0, lo + block_length + 1]) == EOS
    assert out.num_masked is not None and int(out.num_masked[0]) == 1
    assert torch.equal(out.tokens, without.tokens)
    assert out.nfe == without.nfe
    # The routine stops after the second block: outside the correspondence.
    assert expected.tokens.shape[1] < length


def test_a_mask_only_after_the_eos_ends_the_row_without_counting_it() -> None:
    """The mask token chosen after an EOS: the EOS and every position before
    it are committed, so the row ends; the mask after its end is not
    counted, and the routine's tokens and count are the sampler's."""
    prompt_length, block_length = 3, 4
    lo = prompt_length
    bias = Bias(
        [
            Rule(causal=False, position=lo + 3, token=MASK),
            Rule(causal=False, position=lo + 1, token=7, strength=30.0),
            Rule(causal=False, position=lo + 2, token=EOS, strength=20.0),
        ]
    )
    out, expected = _run(
        _prompt(prompt_length, 12), block_length, bias=bias, eos=EOS, threshold=0.5
    )
    assert out.lengths is not None and int(out.lengths[0]) == lo + 3
    assert out.num_masked is not None and int(out.num_masked[0]) == 0
    assert torch.equal(_output(out), expected.tokens[0])
    assert out.nfe == expected.nfe == 2


# --- a seed that is the mask token --------------------------------------------------


@pytest.mark.parametrize("eos", [False, True], ids=["no_eos", "eos_later"])
def test_a_mask_seed_of_a_one_position_block_takes_one_call_and_may_stay_masked(
    eos: bool,
) -> None:
    """The seed of the first block is the mask token and so is the block
    call's candidate there: the block takes its one call (its cap) and keeps
    the mask, and the next seed (read from the same output) is a mask too,
    which its block call reveals. An EOS seed later is after a mask, so the
    row does not end."""
    prompt_length, blocks = 3, 5
    rules = [
        Rule(causal=True, position=prompt_length - 1, token=MASK),
        Rule(causal=True, position=prompt_length, token=MASK),
    ]
    if eos:
        rules.append(Rule(causal=True, position=prompt_length + 2, token=EOS))
    prompt = _prompt(prompt_length, 13)
    out, expected = _run(
        prompt, 1, bias=Bias(rules), eos=EOS if eos else None, blocks=blocks
    )
    assert int(out.tokens[0, prompt_length]) == MASK
    assert int(out.tokens[0, prompt_length + 1]) not in (MASK, EOS)
    assert out.num_masked is not None and int(out.num_masked[0]) == 1
    # The prompt call, one block call for each of the two mask seeds, and a
    # causal call before each later block.
    assert out.nfe == 1 + 2 + (blocks - 1)
    if eos:
        assert int(out.tokens[0, prompt_length + 3]) == EOS
        assert out.lengths is not None and int(out.lengths[0]) == prompt_length + blocks
    else:
        assert out.lengths is None
        assert torch.equal(out.tokens[0], expected.tokens[0])
        assert out.nfe == expected.nfe


@pytest.mark.parametrize("eos", [False, True], ids=["no_eos", "eos_later"])
def test_a_mask_seed_of_a_longer_block_is_revealed_by_the_block_calls(
    eos: bool,
) -> None:
    """A mask seed in a block of four: the block starts with four masks,
    split over its four calls, and the block calls reveal the seed's
    position as any other (their candidates are not the mask token here)."""
    prompt_length, block_length = 3, 4
    rules = [Rule(causal=True, position=prompt_length - 1, token=MASK)]
    if eos:
        rules.append(
            Rule(causal=False, position=prompt_length + block_length + 1, token=EOS)
        )
    out, expected = _run(
        _prompt(prompt_length, 14),
        block_length,
        bias=Bias(rules),
        eos=EOS if eos else None,
    )
    assert int(out.tokens[0, prompt_length]) != MASK
    assert out.num_masked is not None and int(out.num_masked[0]) == 0
    assert torch.equal(_output(out), expected.tokens[0])
    assert out.nfe == expected.nfe
    # Four calls for the first block: one reveal each.
    assert expected.calls[1:6] == ["block"] * 4 + ["commit"]
    if eos:
        end = prompt_length + block_length + 2
        assert out.lengths is not None and int(out.lengths[0]) == end


# --- the cached form ----------------------------------------------------------------
#
# The same comparisons with the sampler's cache of the clean prefix: the prompt
# call keeps the prompt, a block call reads the cache and keeps nothing, and
# the causal call after a block keeps it. Its calls then have the reference's
# shapes (queries on the prompt or the block, keys on the cache and them).
# As for the uncached comparisons, the exact agreement of tokens and counts is
# what was seen in float64 on the CPU with the locked versions, not a promise.

SCOPE = (
    "seen in float64 on the CPU with the locked versions, not promised: check "
    "a mismatch against the decision margins before treating it as a defect"
)


def _cached(
    prompt: Tensor, block_length: int, **options: Any
) -> tuple[SamplerOutput, Reference]:
    return _run(prompt, block_length, use_cache=True, **options)


@pytest.mark.parametrize("temperature", [0.0, 0.8])
@pytest.mark.parametrize("threshold", [None, 0.3, 0.9])
@pytest.mark.parametrize("block_length", [1, 2, 4])
@pytest.mark.parametrize("prompt_length", [1, 3, 6])
def test_cached_tokens_and_calls_are_the_routines(
    prompt_length: int, block_length: int, threshold: float | None, temperature: float
) -> None:
    out, expected = _cached(
        _prompt(prompt_length, 2),
        block_length,
        seed=2,
        threshold=threshold,
        temperature=temperature,
    )
    assert torch.equal(out.tokens[0], expected.tokens[0]), SCOPE
    assert out.nfe == expected.nfe, SCOPE
    assert out.num_masked is not None and int(out.num_masked[0]) == 0


@pytest.mark.parametrize("threshold", [None, 0.5])
@pytest.mark.parametrize("block", [0, 1])
@pytest.mark.parametrize("offset", [1, 3], ids=["inside", "last"])
def test_a_cached_run_ends_at_a_revealed_eos_with_the_routines_tokens_and_calls(
    offset: int, block: int, threshold: float | None
) -> None:
    prompt_length, block_length = 3, 4
    bias = _eos_in_block(prompt_length, block_length, block, offset)
    out, expected = _cached(
        _prompt(prompt_length, 5), block_length, bias=bias, eos=EOS, threshold=threshold
    )
    end = prompt_length + block * block_length + offset + 1
    assert out.lengths is not None and int(out.lengths[0]) == end
    assert torch.equal(_output(out), expected.tokens[0]), SCOPE
    assert out.nfe == expected.nfe, SCOPE


@pytest.mark.parametrize("block_length", [1, 4])
@pytest.mark.parametrize("block", [0, 1])
def test_a_cached_run_ends_at_an_eos_seed_with_the_routines_tokens(
    block: int, block_length: int
) -> None:
    """One call fewer than the routine with more than one position per block,
    the same number with one, as without the cache."""
    prompt_length = 3
    seed_position = prompt_length + block * block_length
    bias = Bias([Rule(causal=True, position=seed_position - 1, token=EOS)])
    out, expected = _cached(
        _prompt(prompt_length, 7), block_length, bias=bias, eos=EOS, blocks=4
    )
    assert out.lengths is not None and int(out.lengths[0]) == seed_position + 1
    assert torch.equal(_output(out), expected.tokens[0]), SCOPE
    assert out.nfe == expected.nfe - (1 if block_length > 1 else 0), SCOPE


def test_a_cached_run_keeps_a_mask_before_an_eos_as_without_the_cache() -> None:
    """A block kept in the cache with a mask in it: the mask stays, the row
    does not end at the later EOS, and the run is the cached run without the
    rule (the routine returns after that block: outside the correspondence)."""
    prompt_length, block_length = 3, 4
    lo = prompt_length
    bias = Bias(
        [
            Rule(causal=False, position=lo + 1, token=MASK),
            Rule(causal=False, position=lo + 2, token=7, strength=30.0),
            Rule(causal=False, position=lo + 3, token=8, strength=20.0),
            Rule(causal=False, position=lo + block_length + 1, token=EOS),
        ]
    )
    prompt = _prompt(prompt_length, 11)
    out, expected = _cached(prompt, block_length, bias=bias, eos=EOS, threshold=0.5)
    without, _ = _cached(prompt, block_length, bias=bias, threshold=0.5)
    length = prompt_length + block_length * BLOCKS
    assert out.lengths is not None and int(out.lengths[0]) == length
    assert int(out.tokens[0, lo + 1]) == MASK
    assert out.num_masked is not None and int(out.num_masked[0]) == 1
    assert torch.equal(out.tokens, without.tokens)
    assert out.nfe == without.nfe
    assert expected.tokens.shape[1] < length


@pytest.mark.parametrize("eos", [False, True], ids=["no_eos", "eos_later"])
def test_a_cached_mask_seed_of_a_one_position_block_takes_one_call(eos: bool) -> None:
    prompt_length, blocks = 3, 5
    rules = [
        Rule(causal=True, position=prompt_length - 1, token=MASK),
        Rule(causal=True, position=prompt_length, token=MASK),
    ]
    if eos:
        rules.append(Rule(causal=True, position=prompt_length + 2, token=EOS))
    out, expected = _cached(
        _prompt(prompt_length, 13),
        1,
        bias=Bias(rules),
        eos=EOS if eos else None,
        blocks=blocks,
    )
    assert int(out.tokens[0, prompt_length]) == MASK
    assert out.num_masked is not None and int(out.num_masked[0]) == 1
    assert out.nfe == 1 + 2 + (blocks - 1)
    if not eos:
        assert torch.equal(out.tokens[0], expected.tokens[0]), SCOPE
        assert out.nfe == expected.nfe, SCOPE


@pytest.mark.parametrize("threshold", [None, 0.5])
@pytest.mark.parametrize("block_length", [1, 3])
def test_every_cached_call_is_the_description(
    block_length: int, threshold: float | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every input of ``model.predict`` with the cache, against the
    description of the cached form: the state of the call without the cache
    (tokens, structure, positions ``0 .. n - 1``, time), one
    ``DynamicCache`` made for the run and passed to every call, empty at the
    first; the prompt call keeps the prompt (``commit_until = P``), a block
    call on ``x[:, :hi]`` starts at ``lo`` and passes no ``commit_until``,
    and the causal call after a block starts at that block's ``lo`` and
    keeps it (``commit_until = hi``). The prediction holds the positions from
    the cache's length before the call on."""
    prompt_length, blocks, batch = 4, 3, 2
    prompt = torch.cat([_prompt(prompt_length, 21), _prompt(prompt_length, 22)])
    bound = model()
    new = block_length * blocks
    length = prompt_length + new
    expected = reference(
        network_of(bound), prompt, new, block_length, threshold=threshold
    )
    records: list[dict[str, Any]] = []
    predict = bound.predict

    def recording(state: DiffusionState, **options: Any) -> Any:
        cache = options.get("cache")
        before = None if cache is None else cache.get_seq_length()
        prediction = predict(state, **options)
        records.append(
            {
                "state": state,
                "options": dict(options),
                "before": before,
                "after": None if cache is None else cache.get_seq_length(),
                "logits": prediction.logits,
            }
        )
        return prediction

    monkeypatch.setattr(bound, "predict", recording)
    NemotronDiffusionSampler(
        block_length, threshold=threshold, use_cache=True
    ).sample_bound(bound, prompt_ids=prompt, seq_len=length)
    calls, inputs = expected.calls[:-1], expected.inputs[:-1]
    assert len(records) == len(calls)
    cache = records[0]["options"]["cache"]
    assert type(cache) is DynamicCache
    assert records[0]["before"] == 0
    schedule = cast(HasMaskingSchedule, bound.process).schedule
    for record, kind, tokens in zip(records, calls, inputs, strict=True):
        state, n = record["state"], tokens.shape[1]
        if kind == "prompt":
            lo, start, commit, kept = n, 0, n, n
        elif kind == "block":
            lo = n - block_length
            start, commit, kept = lo, None, lo
        else:
            lo = n
            start, commit, kept = n - block_length, n, n
        assert record["options"]["cache"] is cache
        assert set(record["options"]) == (
            {"cache"} if commit is None else {"cache", "commit_until"}
        )
        assert record["options"].get("commit_until") == commit
        assert record["before"] == start
        assert record["after"] == kept
        assert record["logits"].shape[:2] == (batch, n - start)
        assert torch.equal(state.x, tokens)
        assert state.attention_mask is None
        structure = state.attention_structure
        assert structure is not None
        assert torch.equal(
            structure.expand(batch, 1, n, n),
            _expected_structure(kind, lo, n).expand(batch, 1, n, n),
        )
        assert state.position_ids is not None
        assert torch.equal(
            state.position_ids.expand(batch, n), torch.arange(n).expand(batch, n)
        )
        assert state.t.shape == (batch,)
        if kind == "block":
            masked = (tokens[:, prompt_length:] == MASK).sum(-1) + (length - n)
            time = schedule.time_at_masked_fraction(masked.double() / new)
            torch.testing.assert_close(state.t.double(), time.double())
        else:
            assert bool((state.t == 0).all())
