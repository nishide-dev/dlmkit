"""``FLUNGBlockSampler`` against the publisher's generation routine for FLUNG
8B, at small sizes with seeded random weights, on the CPU.

The references in
``tests/models/ports/references/flung-8b-generation.<run>.json`` were
recorded with ``generate_flung_references.py`` from the publisher's own
``generate`` (``black-forest-labs/flung-8b``, at the revision in
``flung_cases.py``), run in a throwaway environment on the runs of
``flung_cases.GENERATION_CASES``: the weights of ``flung_cases.py`` (plainly
drawn, or shaped into a rough denoiser so that the argmax changes in the
early steps and settles in the late ones), a prompt drawn there, the
routine's settings and seed, with float32 weights (no autocast) and with
bf16 weights (under the CPU autocast the routine enters for them), with one
intra-op thread. The tests run the sampler on the composed model of
``flung_8b_config`` with the same weights, prompt, settings and a CPU
generator of the same seed, and require, bit for bit:

- the output: the routine's ``reply_ids`` followed by its end token in
  ``tokens[0, P:lengths]`` when the run stops at it, or its ``ids`` in
  ``tokens[0, P:]`` when the budget ends it; the prompt before; the padding
  after; ``lengths``; ``nfe`` the number of calls;
- the calls, in order: whether each has a target time (a denoising step) or
  not (a write), its first position and number of positions (so the calls
  by kind and block), the SHA-256, shape and dtype of its time, target time
  and logits at the positions it computes and of the keys and values it
  computes in each layer, and those of its state and self-conditioning
  input there: the sampler gives these two in float32, which must be the
  exact float32 values of the routine's tensors (rounding them to the
  routine's dtype changes nothing and gives its SHA-256);
- every estimate of the clean state (the tempered and filtered logits it
  reads, and the estimate) and the table of normalised embeddings it reads,
  with the dtype of the probabilities it was made for: on the bf16 path,
  the dtypes the autocast produces;
- a probe outside the routine and without autocast: the estimate of fixed
  float32 logits and its table, with float32 and with bf16 weights (the
  table normalised in the weights' dtype, then cast).

It is a regression target for these sizes, weights and runs, not a bound for
every input. Separately, every call of a run must show each cached position
with the state, self-conditioning input and time it was written with (same
shape, dtype and value), as ``predict``'s cache requires.
"""

import contextlib
import hashlib
import json
from collections.abc import Generator, Iterator
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
import torch
from torch import Tensor
from transformers import DynamicCache

from dlmkit.models import (
    DiffusionLanguageModel,
    EmbeddingRepresentation,
    FLUNGConfig,
    flung_8b_config,
)
from dlmkit.samplers import FLUNGBlockSampler, SamplerOutput, flung_block
from dlmkit.types import DiffusionState
from tests.models.ports import flung_cases as cases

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
    return json.loads(
        (REFERENCES / f"flung-8b-generation.{case.name}.json").read_text()
    )


def _sha256(tensor: Tensor) -> str:
    data = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(data).hexdigest()


def _described(tensor: Tensor | None) -> dict[str, Any] | None:
    if tensor is None:
        return None
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype).removeprefix("torch."),
        "sha256": _sha256(tensor),
    }


def _model(dtype: torch.dtype, setting: cases.Setting) -> DiffusionLanguageModel:
    """The composed model of ``flung_8b_config`` with the network and the
    embedding table of ``setting``, rounded to ``dtype``."""
    torch.manual_seed(0)
    model = DiffusionLanguageModel(
        flung_8b_config(network=FLUNGConfig(**setting.sizes()))
    )
    model.network.load_state_dict(cases.weights(torch.float32, setting), strict=True)
    representation = model.representation
    assert isinstance(representation, EmbeddingRepresentation)
    table = cases.published_only(torch.float32, setting)["embed_table.weight"]
    representation.embedding.load_state_dict({"weight": table}, strict=True)
    return model.to(dtype).eval()


def _sampler(case: cases.GenerationCase) -> FLUNGBlockSampler:
    return FLUNGBlockSampler(
        case.steps,
        stable_stop=case.stable_stop,
        temperature=case.temperature,
        top_p=case.top_p,
        max_new_tokens=case.max_new_tokens,
        eos_token_id=case.end_id,
        pad_token_id=case.pad_id,
    )


def _budget(case: cases.GenerationCase) -> int:
    return min(case.max_new_tokens, 16384 - case.prompt_length)


@contextlib.contextmanager
def _probes(model: DiffusionLanguageModel) -> Generator[dict[str, list[Any]]]:
    """Record every ``model.predict`` call (its whole state, the cache's
    length before it, and at the positions it computes its logits and the
    keys and values of each layer), every estimate of the clean state and
    every table the sampler makes."""
    record: dict[str, list[Any]] = {"calls": [], "estimates": [], "tables": []}
    predict = model.predict

    def recorded_predict(
        state: DiffusionState, *, cache: DynamicCache, commit_until: int | None = None
    ):
        start = cache.get_seq_length()
        computed: list[dict[str, Any]] = []
        update = cache.update

        def recorded_update(keys: Tensor, values: Tensor, *args: Any, **kwargs: Any):
            computed.append({"keys": _described(keys), "values": _described(values)})
            return update(keys, values, *args, **kwargs)

        with mock.patch.object(cache, "update", recorded_update):
            prediction = predict(state, cache=cache, commit_until=commit_until)
        record["calls"].append(
            {
                "state": state,
                "start": start,
                "commit_until": commit_until,
                "logits": _described(prediction.logits),
                "cache": computed,
            }
        )
        return prediction

    expected = flung_block._expected_state

    def recorded_expected(logits: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        out = expected(logits, *args, **kwargs)
        record["estimates"].append(
            {"logits": _described(logits), "estimate": _described(out)}
        )
        return out

    normalized = flung_block._normalized_table

    def recorded_table(*args: Any, **kwargs: Any) -> Tensor:
        out = normalized(*args, **kwargs)
        record["tables"].append(
            {
                "probabilities_dtype": str(out.dtype).removeprefix("torch."),
                "table": _described(out),
            }
        )
        return out

    with (
        mock.patch.object(model, "predict", recorded_predict),
        mock.patch.object(flung_block, "_expected_state", recorded_expected),
        mock.patch.object(flung_block, "_normalized_table", recorded_table),
    ):
        yield record


def _as_recorded(tensor: Tensor, recorded: dict[str, Any]) -> dict[str, Any] | None:
    """``tensor`` (float32) described in the dtype of the routine's tensor
    ``recorded``, after checking that rounding to that dtype is exact."""
    assert tensor.dtype == torch.float32
    rounded = tensor.to(getattr(torch, recorded["dtype"]))
    assert torch.equal(rounded.to(torch.float32), tensor)
    return _described(rounded)


def _compared(call: dict[str, Any], recorded: dict[str, Any]) -> dict[str, Any]:
    """A recorded ``predict`` call in the form of the reference ``recorded``."""
    state: DiffusionState = call["state"]
    start = call["start"]
    assert state.position_ids is not None and state.self_condition is not None
    target = state.target_time
    return {
        "kind": "write" if target is None else "step",
        "positions": [int(state.position_ids[0, start]), state.x.shape[1] - start],
        "x": _as_recorded(state.x[:, start:], recorded["x"]),
        "t": _described(state.t[:, start:]),
        "target_time": None if target is None else _described(target[:, start:]),
        "self_condition": _as_recorded(
            state.self_condition[:, start:], recorded["self_condition"]
        ),
        "logits": call["logits"],
        "cache": call["cache"],
    }


def _run(
    case: cases.GenerationCase, dtype: torch.dtype
) -> tuple[SamplerOutput, dict[str, list[Any]]]:
    model = _model(dtype, case.setting)
    prompt = cases.prompt(case)
    generator = torch.Generator().manual_seed(case.seed)
    length = case.prompt_length + _budget(case)
    with _probes(model) as probes:
        if case.prompt_length:
            output = _sampler(case).sample(
                model, prompt_ids=prompt[None], seq_len=length, generator=generator
            )
        else:
            output = _sampler(case).sample(
                model, batch_size=1, seq_len=length, generator=generator
            )
    return output, probes


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", CASES)
def test_the_tokens_and_calls_are_the_publishers(
    name: str, dtype: str, one_thread: None
) -> None:
    case = CASES[name]
    recorded = _reference(case)
    run = recorded["runs"][dtype]
    output, probes = _run(case, DTYPES[dtype])
    prompt_length = case.prompt_length
    ids = run["generation"]["result"]["ids"]
    reply = run["generation"]["result"]["reply_ids"]
    tokens = output.tokens[0].tolist()
    length = prompt_length + _budget(case)
    assert output.tokens.shape == (1, length)
    assert tokens[:prompt_length] == recorded["prompt"]["ids"]
    assert output.lengths is not None
    end = int(output.lengths[0])
    if case.end_id in ids:
        # The routine stopped at the block holding its end token.
        assert end == prompt_length + len(reply) + 1
        assert tokens[prompt_length:end] == [*reply, case.end_id]
        assert tokens[end:] == [case.pad_id] * (length - end)
    else:
        # The budget ended it.
        assert end == length
        assert tokens[prompt_length:] == ids == reply
    # The calls in order: their kind, positions and every input and output.
    calls = run["generation"]["calls"]
    assert len(probes["calls"]) == len(calls)
    for index, (call, expected) in enumerate(zip(probes["calls"], calls, strict=True)):
        assert _compared(call, expected) == expected, index
    assert output.nfe == len(run["generation"]["calls"])
    assert probes["estimates"] == run["generation"]["estimates"]
    assert probes["tables"] == run["generation"]["tables"]


def _same(shown: Tensor, written: Tensor) -> bool:
    return (
        shown.shape == written.shape
        and shown.dtype == written.dtype
        and torch.equal(shown, written)
    )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", CASES)
def test_every_call_shows_the_cached_positions_as_they_were_written(
    name: str, dtype: str, one_thread: None
) -> None:
    """The whole state of every call of a run: each cached position has the
    state, self-conditioning input and time (0) of the call that wrote it,
    in shape, dtype and value; only writes commit, exactly the positions
    they add."""
    _, probes = _run(CASES[name], DTYPES[dtype])
    written: dict[str, Tensor] = {}
    reads = 0
    for index, call in enumerate(probes["calls"]):
        state: DiffusionState = call["state"]
        start, commit = call["start"], call["commit_until"]
        assert state.self_condition is not None
        fields = {"x": state.x, "self_condition": state.self_condition, "t": state.t}
        if start:
            reads += 1
            for field, value in fields.items():
                assert _same(value[:, :start], written[field]), (index, field)
        if state.target_time is None:
            assert commit == state.x.shape[1], index
            assert bool((state.t[:, start:] == 0).all()), index
            for field, value in fields.items():
                part = value[:, start:commit]
                written[field] = (
                    torch.cat([written[field], part], 1) if field in written else part
                )
        else:
            assert commit is None, index
    # Every case but the one without a prompt reads cached positions.
    assert (reads > 0) == (CASES[name].prompt_length > 0)


def _counts(calls: list[dict[str, Any]]) -> dict[tuple[str, int], int]:
    """The number of calls by kind and by the block (first position) they
    compute."""
    counts: dict[tuple[str, int], int] = {}
    for call in calls:
        key = (call["kind"], call["positions"][0])
        counts[key] = counts.get(key, 0) + 1
    return counts


def test_the_runs_cover_the_cases_the_comparison_needs() -> None:
    """What the recorded runs show (so that a change of the cases or weights
    that loses one is seen): the early stop ending blocks and not, the end
    token in the middle of a block, a short last block, a prompt not a
    multiple of the block longer and shorter than one, a prompt of one block,
    no prompt, and the argmax changing between steps and settling."""
    stopped_early = full_blocks = 0
    for case in cases.GENERATION_CASES:
        for run in _reference(case)["runs"].values():
            counts = _counts(run["generation"]["calls"])
            steps = [n for (kind, _), n in counts.items() if kind == "step"]
            stopped_early += sum(n < case.steps for n in steps)
            full_blocks += sum(n == case.steps for n in steps)
            result = run["generation"]["result"]
            if case.name == "block-prompt-end-in-block":
                position = result["ids"].index(case.end_id)
                assert 128 < position < 256 - 1
            else:
                assert case.end_id not in result["ids"]
            if case.name == "short-prompt-early-stop":
                assert all(n < case.steps for n in steps)
            if case.name == "plain-weights-two-token-block":
                assert case.stable_stop > 0
                assert steps == [case.steps, case.steps]
                assert counts[("step", 384)] == case.steps
            if case.name == "long-prompt-short-last-block":
                assert [kind for kind, _ in counts].count("write") == 4
                assert len(result["ids"]) == 128 + 128 + 44
    assert stopped_early > 0 and full_blocks > 0
    assert {case.prompt_length % 128 == 0 for case in cases.GENERATION_CASES} == {
        True,
        False,
    }
    lengths = {case.prompt_length for case in cases.GENERATION_CASES}
    assert 0 in lengths and min(lengths - {0}) < 128 < max(lengths)


def test_the_argmax_changes_and_settles_within_a_block() -> None:
    """The readout weights give runs whose argmax changes between steps (the
    logits of consecutive steps differ in argmax) and settles (it stays the
    same for several steps), so that the early stop has something to do."""
    case = CASES["short-prompt-early-stop"]
    run = _reference(case)["runs"]["float32"]["generation"]
    # The routine's early stop compares whole-block argmaxes; the recorded
    # block lengths show that it fired, after the argmax had changed in the
    # first steps of every block (each block ran more than stable_stop + 1
    # steps).
    counts = _counts(run["calls"])
    steps = [n for (kind, _), n in counts.items() if kind == "step"]
    assert all(case.stable_stop + 1 < n < case.steps for n in steps)


@pytest.mark.parametrize("dtype", DTYPES)
def test_the_table_and_estimate_outside_the_routine(dtype: str) -> None:
    """The estimate of float32 logits without autocast, with float32 and
    with bf16 weights: the table is normalised in the weights' dtype and then
    cast to the probabilities' (float32)."""
    case = CASES["no-prompt"]
    probe = _reference(case)["runs"][dtype]["table_probe"]
    model = _model(DTYPES[dtype], case.setting)
    representation = model.representation
    assert isinstance(representation, EmbeddingRepresentation)
    logits = cases.probe_logits(case.setting)
    assert _described(logits) == probe["logits"]
    table = flung_block._Table(representation, torch.device("cpu"))
    with torch.no_grad():
        estimate = flung_block._expected_state(logits, table, 1.2)
    assert _described(estimate) == probe["estimate"]
    [made] = probe["tables"]
    assert made["probabilities_dtype"] == "float32"
    assert _described(table(torch.float32)) == made["table"]


def test_the_table_follows_the_weights_between_runs(one_thread: None) -> None:
    """The table is made in each run from the weights it reads then: a
    change of the embedding between two runs changes the second run's
    table."""
    case = CASES["no-prompt"]
    model = _model(torch.float32, case.setting)
    representation = model.representation
    assert isinstance(representation, EmbeddingRepresentation)
    sampler = _sampler(case)
    tables: list[Tensor] = []
    normalized = flung_block._normalized_table

    def recorded(*args: Any, **kwargs: Any) -> Tensor:
        tables.append(normalized(*args, **kwargs))
        return tables[-1]

    with mock.patch.object(flung_block, "_normalized_table", recorded):
        sampler.sample(
            model, batch_size=1, seq_len=20, generator=torch.Generator().manual_seed(0)
        )
        with torch.no_grad():
            representation.embedding.weight.mul_(-1)
        sampler.sample(
            model, batch_size=1, seq_len=20, generator=torch.Generator().manual_seed(0)
        )
    assert len(tables) == 2
    assert torch.equal(tables[1], -tables[0])
