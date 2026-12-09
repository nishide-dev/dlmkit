"""The logic of the comparison of ``NemotronDiffusionSampler`` with the
publisher's generation routine (``compare_nemotron_generation.py``), on
synthetic data and on a small random Nemotron-Labs-Diffusion port, and the
consistency of the fixed cases (``nemotron_generation_cases.py``).

No weights and no publisher code: the "routine" of the end-to-end tests is
the specification written in ``tests/support/nemotron_routine.py`` from a
description of the routine, run on the small port, and its logits are the
sampler's own teacher-forced predictions. So these tests check the
bookkeeping (calls, pairing, the correction of ``nfe``, teacher forcing,
decisions, classification), not any agreement with the publisher.
"""

from typing import Any

import pytest
import torch
from torch import Tensor

from tests.models.ports import compare_nemotron_generation as compare
from tests.support.nemotron_routine import (
    EOS,
    MASK,
    Bias,
    Rule,
    install,
    model,
    network_of,
    reference,
)

# The module the comparison itself reads.
cases = compare.cases
Call = compare.Call
OPERATIONS = compare.sampler_operations(MASK)

# --- the fixed cases -------------------------------------------------------------


def test_every_fixed_run_is_a_whole_number_of_blocks_within_the_lengths() -> None:
    for case_set in cases.SETS.values():
        names = [run.name for run in case_set.runs]
        assert len(names) == len(set(names))
        for run in case_set.runs:
            setting = cases.SETTINGS[run.setting]
            assert run.prompt in cases.PROMPTS
            assert 64 <= run.max_new_tokens <= 256
            assert run.max_new_tokens % setting.block_length == 0


def test_the_two_gpu_sets_share_no_prompt() -> None:
    exploratory = {run.prompt for run in cases.SETS["gpu-exploratory"].runs}
    confirmation = {run.prompt for run in cases.SETS["gpu-confirmation"].runs}
    assert not exploratory & confirmation


def test_each_set_has_the_three_primary_settings_and_a_secondary_one() -> None:
    for case_set in cases.SETS.values():
        settings = {run.setting for run in case_set.runs}
        assert {"card", "eval", "count", "seed1", "seed2"} <= settings
        assert any(not cases.SETTINGS[s].primary for s in settings)
        assert set(case_set.required) == set(cases.REQUIRED)
    assert cases.SETTINGS["card"] == cases.Setting(32, 0.9)
    assert cases.SETTINGS["eval"] == cases.Setting(8, 0.9)
    assert cases.SETTINGS["count"] == cases.Setting(32, None)
    for setting in cases.SETTINGS.values():
        assert (setting.seed is None) == setting.primary


def test_development_cases_are_not_fixed_cases() -> None:
    fixed_prompts = {p.input_ids for p in cases.PROMPTS.values()}
    for name, prompt in cases.DEVELOPMENT_PROMPTS.items():
        assert name not in cases.PROMPTS
        assert prompt.input_ids not in fixed_prompts
    assert not set(cases.DEVELOPMENT_SETS) & set(cases.SETS)
    assert not set(cases.DEVELOPMENT_SETTINGS) & set(cases.SETTINGS)
    assert all(not cases.is_fixed(name) for name in cases.DEVELOPMENT_SETS)


def test_the_pinned_commit_is_unset_or_a_full_hash() -> None:
    pinned = cases.DLMKIT_COMMIT
    assert pinned is None or (len(pinned) == 40 and int(pinned, 16) >= 0)


# --- tokens and nfe --------------------------------------------------------------

P = 3  # prompt length of the synthetic rows


def test_cut_at_eos_keeps_the_first_eos_after_the_prompt() -> None:
    assert compare.cut_at_eos([EOS, 5, 6, 7, EOS, 9, EOS], P, EOS) == [
        EOS,
        5,
        6,
        7,
        EOS,
    ]
    assert compare.cut_at_eos([1, 2, 3, 4, 5], P, EOS) == [1, 2, 3, 4, 5]


def test_mask_before_eos() -> None:
    assert compare.mask_before_eos([1, 1, 1, 4, MASK, EOS], P, EOS, MASK)
    assert not compare.mask_before_eos([1, 1, 1, 4, EOS, MASK], P, EOS, MASK)
    assert not compare.mask_before_eos([1, 1, 1, MASK, 4], P, EOS, MASK)


@pytest.mark.parametrize(
    ("generated", "block_length", "masked_seeds", "end", "difference"),
    [
        # No EOS, up to the last block: equal counts.
        ([4, 5, 6, 7], 2, set(), "no_eos", 0),
        # EOS revealed by a block call: equal counts.
        ([4, EOS, 6, 7], 2, set(), "eos_reveal", 0),
        # EOS as the seed of the second block, blocks of 2: the routine
        # still calls that block once.
        ([4, 5, EOS, 7], 2, set(), "eos_seed", -1),
        # The same with blocks of one position: no block call.
        ([4, EOS], 1, set(), "eos_seed", 0),
        # A seed that was the mask token, revealed as EOS by a block call.
        ([4, 5, EOS, 7], 2, {1}, "eos_reveal", 0),
    ],
)
def test_the_ending_and_the_corrected_nfe_follow_the_four_cases(
    generated: list[int],
    block_length: int,
    masked_seeds: set[int],
    end: str,
    difference: int,
) -> None:
    tokens = [1, 1, 1, *generated]
    assert compare.ending(tokens, P, block_length, EOS, masked_seeds) == end
    assert compare.expected_nfe(10, end, block_length) == 10 + difference


def test_masked_seed_blocks_are_read_from_the_block_calls() -> None:
    calls = [
        Call("prompt", (1, 1, 1), 0),
        Call("block", (1, 1, 1, MASK, MASK), 3),
        Call("commit", (1, 1, 1, 4, 5), 3),
        Call("block", (1, 1, 1, 4, 5, 6, MASK), 5),
    ]
    assert compare.masked_seed_blocks(calls, P, 2, MASK) == {0}


def test_publisher_calls_rebuild_the_tokens_from_the_cache_history() -> None:
    record = {
        "calls": [
            {"kind": "prompt", "cache_length": 0, "input_ids": [1, 2, 3]},
            {"kind": "block", "cache_length": 3, "input_ids": [4, MASK]},
            {"kind": "commit", "cache_length": 3, "input_ids": [4, 5]},
            {"kind": "block", "cache_length": 5, "input_ids": [6, MASK]},
        ]
    }
    assert compare.publisher_calls(record) == [
        Call("prompt", (1, 2, 3), 0),
        Call("block", (1, 2, 3, 4, MASK), 3),
        Call("commit", (1, 2, 3, 4, 5), 3),
        Call("block", (1, 2, 3, 4, 5, 6, MASK), 5),
    ]
    record["calls"][3]["cache_length"] = 3
    with pytest.raises(ValueError, match="cache lengths"):
        compare.publisher_calls(record)


# --- pairing ---------------------------------------------------------------------

PROMPT_CALL = Call("prompt", (1, 2, 3), 0)
BLOCK = Call("block", (1, 2, 3, 4, MASK), 3)
COMMIT = Call("commit", (1, 2, 3, 4, 5), 3)
EXTRA = Call("block", (1, 2, 3, 4, 5, EOS, MASK), 5)
LAST = Call("commit", (1, 2, 3, 4, 5, EOS, 6), 5)


def test_the_routines_causal_call_after_the_last_block_is_not_paired() -> None:
    pairing = compare.pair_calls(
        [PROMPT_CALL, BLOCK], [PROMPT_CALL, BLOCK, COMMIT], False
    )
    assert pairing.pairs == [(0, 0), (1, 1)]
    assert pairing.diverged_at is None
    assert pairing.publisher_only == [2]
    assert pairing.publisher_only_expected


def test_the_block_call_after_an_eos_seed_is_not_paired() -> None:
    dlmkit = [PROMPT_CALL, BLOCK, COMMIT]
    publisher = [PROMPT_CALL, BLOCK, COMMIT, EXTRA, LAST]
    pairing = compare.pair_calls(dlmkit, publisher, True)
    assert pairing.pairs == [(0, 0), (1, 1), (2, 2)]
    assert pairing.publisher_only == [3, 4]
    assert pairing.publisher_only_expected
    # Without an EOS seed, a block call there is not by design.
    assert not compare.pair_calls(dlmkit, publisher, False).publisher_only_expected


def test_pairing_stops_where_kind_tokens_or_start_differ() -> None:
    other = Call("block", (1, 2, 3, 7, MASK), 3)
    pairing = compare.pair_calls(
        [PROMPT_CALL, other], [PROMPT_CALL, BLOCK, COMMIT], False
    )
    assert pairing.pairs == [(0, 0)]
    assert pairing.diverged_at == 1
    assert not pairing.publisher_only_expected
    shifted = Call("block", BLOCK.tokens, 0)
    assert compare.pair_calls([shifted], [BLOCK], False).diverged_at == 0
    commit = Call("commit", BLOCK.tokens, 3)
    assert compare.pair_calls([commit], [BLOCK], False).diverged_at == 0


# --- decisions -------------------------------------------------------------------

V = 8


def _logits(*rows: dict[int, float]) -> Tensor:
    out = torch.zeros(len(rows), V)
    for i, row in enumerate(rows):
        for token, value in row.items():
            out[i, token] = value
    return out


def test_a_seed_flip_is_reproduced_with_the_two_values() -> None:
    publisher = _logits({3: 5.0, 4: 4.9999})[0]
    dlmkit = _logits({3: 5.0, 4: 5.0001})[0]
    record = compare.explain_seed(publisher, dlmkit, 0.0, OPERATIONS)
    assert record["publisher_result"] == 3
    assert record["dlmkit_result"] == 4
    assert record["tokens"] == [3, 4]
    assert record["publisher_values"] == [5.0, pytest.approx(4.9999)]
    assert record["undecidable"] is None
    assert record["flip_reproduced"]
    assert record["flip_level"] == "values"


def test_a_tie_at_the_seed_is_undecidable() -> None:
    publisher = _logits({3: 5.0, 4: 5.0})[0]
    dlmkit = _logits({3: 5.0, 4: 5.0001})[0]
    record = compare.explain_seed(publisher, dlmkit, 0.0, OPERATIONS)
    assert record["undecidable"] == "tie at the largest logit"


def test_a_candidate_flip_in_a_block_is_reproduced_with_the_two_values() -> None:
    block = torch.tensor([3, MASK % V, MASK % V])
    mask = MASK % V
    publisher = _logits({3: 9.0}, {1: 6.0, 2: 5.9999}, {5: 9.0})
    dlmkit = _logits({3: 9.0}, {1: 6.0, 2: 6.0001}, {5: 9.0})
    operations = compare.sampler_operations(mask)
    record = compare.explain_reveal(
        publisher, dlmkit, block, torch.tensor([2]), 0.0, None, mask, operations
    )
    assert record["decision"] == "candidate"
    assert record["positions"] == [1]
    assert record["publisher_candidates"] == [1]
    assert record["dlmkit_candidates"] == [2]
    assert record["flip_reproduced"]
    assert record["flip_level"] == "values"


def test_a_threshold_flip_is_told_from_an_order_flip() -> None:
    mask = 7
    operations = compare.sampler_operations(mask)
    block = torch.tensor([3, mask, mask])
    # The same candidates and order; position 2's confidence crosses 0.5.
    publisher = _logits({3: 9.0}, {1: 9.0}, {2: 0.97})
    dlmkit = _logits({3: 9.0}, {1: 9.0}, {2: 0.99})
    p = publisher[2].softmax(-1)[2]
    d = dlmkit[2].softmax(-1)[2]
    threshold = float((p + d) / 2)
    assert p < threshold <= d
    record = compare.explain_reveal(
        publisher, dlmkit, block, torch.tensor([2]), 0.0, threshold, mask, operations
    )
    assert record["decision"] == "threshold"
    assert record["positions"] == [2]
    assert record["flip_reproduced"]
    assert record["flip_level"] == "positions"
    # Without a threshold, one reveal: the higher confidence goes first.
    publisher = _logits({3: 9.0}, {1: 5.0}, {2: 4.999})
    dlmkit = _logits({3: 9.0}, {1: 5.0}, {2: 5.001})
    record = compare.explain_reveal(
        publisher, dlmkit, block, torch.tensor([1]), 0.0, None, mask, operations
    )
    assert record["decision"] == "topk_order"
    assert sorted(record["positions"]) == [1, 2]
    assert record["flip_reproduced"]


def test_equal_confidences_at_an_involved_position_are_undecidable() -> None:
    mask = 7
    operations = compare.sampler_operations(mask)
    block = torch.tensor([3, mask, mask])
    publisher = _logits({3: 9.0}, {1: 5.0}, {2: 5.0})
    dlmkit = _logits({3: 9.0}, {1: 5.0}, {2: 5.001})
    record = compare.explain_reveal(
        publisher, dlmkit, block, torch.tensor([1]), 0.0, None, mask, operations
    )
    assert record["undecidable"] == "tie between confidences"


def test_decisions_find_the_first_differing_call_and_check_the_routines() -> None:
    mask = 7
    operations = compare.sampler_operations(mask)
    setting = cases.Setting(block_length=2, threshold=None)
    calls = [
        Call("prompt", (1, 2), 0),
        Call("block", (1, 2, 3, mask), 2),
        Call("commit", (1, 2, 3, 4), 2),
        Call("block", (1, 2, 3, 4, 5, mask), 4),
        Call("commit", (1, 2, 3, 4, 5, 6), 4),
    ]
    publisher = [
        _logits({0: 1.0}, {3: 9.0})[None],
        _logits({3: 9.0}, {4: 9.0})[None],
        _logits({4: 9.0}, {5: 9.0})[None],
        _logits({5: 9.0}, {6: 6.0, 1: 5.9999})[None],
        _logits({5: 9.0}, {0: 9.0})[None],
    ]
    dlmkit = [t.clone() for t in publisher]
    dlmkit[3][0, 1, 1] = 6.0001
    records, first = compare.decisions(
        publisher, dlmkit, calls, setting, mask, operations, skip={4}
    )
    assert [r["consistent"] for r in records] == [True] * 5
    assert [r["differs"] for r in records] == [False, False, False, True, False]
    assert first is not None
    assert first["call"] == 3
    assert first["decision"] == "candidate"
    assert first["flip_reproduced"]
    # An operation that does not give the routine's own decision is reported.
    calls[2] = Call("commit", (1, 2, 3, 4), 2)
    publisher[2] = _logits({4: 9.0}, {6: 9.0})[None]
    dlmkit[2] = publisher[2].clone()
    records, first = compare.decisions(
        publisher, dlmkit, calls, setting, mask, operations, skip={4}
    )
    assert not records[2]["consistent"]
    assert first == {"call": 2, "decision": "seed", "consistent": False}


# --- classification --------------------------------------------------------------


def _classify(
    publisher: list[int], nfe: int, dlmkit: list[int], dlmkit_nfe: int, **options: Any
) -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "prompt_length": P,
        "block_length": 2,
        "eos": EOS,
        "mask": MASK,
        "masked_seeds": set(),
        "first_difference": None,
    }
    return compare.classify(
        publisher, nfe, dlmkit, dlmkit_nfe, **{**defaults, **options}
    )


def test_a_match_needs_equal_tokens_and_the_corrected_nfe() -> None:
    run = [1, 1, 1, 4, 5, EOS]
    assert _classify(run, 5, run, 4)["classification"] == "match"
    result = _classify(run, 5, run, 5)
    assert result["classification"] == "unexplained"
    assert result["publisher_nfe_corrected"] == 4
    assert result["tokens_equal"] and not result["nfe_equal"]


def test_a_mask_before_the_eos_is_out_of_scope() -> None:
    run = [1, 1, 1, MASK, 5, EOS]
    result = _classify(run, 5, run, 4)
    assert result["classification"] == "out of scope"
    assert "routine" in result["reason"]


def test_differences_are_explained_only_by_a_reproduced_decidable_flip() -> None:
    publisher, dlmkit = [1, 1, 1, 4, 5, EOS], [1, 1, 1, 4, 6, EOS]
    flip = {
        "call": 3,
        "decision": "candidate",
        "consistent": True,
        "undecidable": None,
        "flip_reproduced": True,
        "flip_level": "values",
    }
    result = _classify(publisher, 3, dlmkit, 3, first_difference=flip)
    assert result["classification"] == "numerically explained"
    assert result["first_token_difference"] == 4
    for change, reason in [
        ({"consistent": False}, "does not give the routine's decision"),
        ({"undecidable": "tie between confidences"}, "tie between confidences"),
        ({"flip_reproduced": False}, "does not flip"),
    ]:
        result = _classify(publisher, 3, dlmkit, 3, first_difference={**flip, **change})
        assert result["classification"] == "unexplained"
        assert reason in result["reason"]
    result = _classify(publisher, 3, dlmkit, 3)
    assert result["classification"] == "unexplained"
    assert result["reason"] == "no decision differs under teacher forcing"


# --- end to end on a small random port ------------------------------------------


def _record(found: Any, prompt: Tensor, block_length: int) -> dict[str, Any]:
    """A record in the recording's format from the specification's calls."""
    calls = []
    for kind, tokens in zip(found.calls, found.inputs, strict=True):
        start = 0 if kind == "prompt" else tokens.shape[1] - block_length
        calls.append(
            {
                "kind": kind,
                "cache_length": start,
                "input_ids": tokens[0, start:].tolist(),
            }
        )
    return {
        "input_ids": prompt[0].tolist(),
        "output_ids": found.tokens[0].tolist(),
        "nfe": found.nfe,
        "calls": calls,
    }


@pytest.mark.parametrize(
    ("block_length", "threshold", "rules", "end"),
    [
        (2, None, (), "no_eos"),
        (3, 0.5, (Rule(causal=False, position=9, token=EOS),), "eos_reveal"),
        # The causal call after the second block predicts EOS for the third
        # block's first position.
        (2, None, (Rule(causal=True, position=8, token=EOS),), "eos_seed"),
        (1, None, (Rule(causal=True, position=6, token=EOS),), "eos_seed"),
    ],
)
def test_a_run_against_the_specification_matches_and_pairs(
    block_length: int, threshold: float | None, rules: tuple[Rule, ...], end: str
) -> None:
    composed = model(torch.float64)
    prompt = torch.randint(3, MASK, (1, 5), generator=torch.Generator().manual_seed(0))
    max_new = block_length * 3
    setting = cases.Setting(block_length, threshold)
    bias = Bias(rules)
    found = reference(
        network_of(composed),
        prompt,
        max_new,
        block_length,
        threshold=threshold,
        eos_token_id=EOS,
        bias=bias,
    )
    record = _record(found, prompt, block_length)
    calls = compare.publisher_calls(record)
    handle = install(network_of(composed), bias)
    try:
        # The "routine's" logits: the cached form's teacher-forced
        # predictions on its states.
        tensors = compare.teacher_forced(
            composed, calls, 5, max_new, block_length, True
        )
        result = compare.compare_run(
            composed,
            "run",
            setting,
            max_new,
            record,
            tensors,
            ["cached", "uncached"],
            True,
            eos=EOS,
        )
    finally:
        handle.remove()
    assert result["ending"] == end
    for form in ("cached", "uncached"):
        found_form = result["forms"][form]
        behaviour = found_form["behaviour"]
        assert behaviour["classification"] == "match", (form, behaviour)
        assert found_form["first_difference"] is None
        assert all(
            r["consistent"] and not r["differs"] for r in found_form["decisions"]
        )
        pairing = found_form["pairing"]
        assert pairing["diverged_at"] is None
        assert pairing["publisher_only_expected"]
        assert len(pairing["publisher_only"]) == (
            2 if end == "eos_seed" and block_length > 1 else 1
        )
    cached = result["forms"]["cached"]
    assert cached["strict"] == {"applies": True, "passed": True}
    assert cached["teacher_forced"]["bitwise_equal"] == len(calls)
    assert cached["pairing"]["bitwise_equal"] == cached["pairing"]["pairs"]
    assert "strict" not in result["forms"]["uncached"]


def test_a_changed_logit_breaks_the_strict_criterion_and_shows_in_decisions() -> None:
    composed = model(torch.float64)
    prompt = torch.randint(3, MASK, (1, 5), generator=torch.Generator().manual_seed(0))
    found = reference(network_of(composed), prompt, 4, 2, eos_token_id=EOS, bias=Bias())
    record = _record(found, prompt, 2)
    calls = compare.publisher_calls(record)
    handle = install(network_of(composed), Bias())
    try:
        tensors = compare.teacher_forced(composed, calls, 5, 4, 2, True)
        # The "routine" chose another first seed: its logits favour another
        # token by a hair, and its recorded calls follow that token.
        seed = record["calls"][1]["input_ids"][0]
        last = tensors[0][0, -1]
        other = int(last.topk(2).indices[1])
        tensors[0] = tensors[0].clone()
        tensors[0][0, -1, other] = last[seed] + 1e-9
        result = compare.compare_run(
            composed,
            "run",
            cases.Setting(2, None),
            4,
            record,
            tensors,
            ["cached"],
            True,
            eos=EOS,
        )
    finally:
        handle.remove()
    cached = result["forms"]["cached"]
    assert not cached["strict"]["passed"]
    assert cached["teacher_forced"]["bitwise_equal"] == len(calls) - 1
    # The operation on the changed logits no longer gives the decision the
    # routine's next call shows.
    assert cached["first_difference"]["call"] == 0
    assert not cached["first_difference"]["consistent"]
    assert not cached["decisions"][0]["consistent"]
