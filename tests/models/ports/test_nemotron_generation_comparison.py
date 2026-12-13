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

import copy
import dataclasses
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import save_file
from torch import Tensor

from tests.models.ports import compare_nemotron_generation as compare
from tests.support.nemotron_routine import (
    BIG,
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


def test_a_development_set_runs_the_gpu_conditions_end_to_end() -> None:
    # The GPU sets' device and dtype, on development cases only: a check that
    # the tooling runs there, never a validation result.
    smoke = cases.case_set("smoke-gpu")
    gpu = cases.SETS["gpu-exploratory"]
    assert (smoke.device, smoke.dtype, smoke.threads) == (
        gpu.device,
        gpu.dtype,
        gpu.threads,
    )
    assert not cases.is_fixed("smoke-gpu")
    assert not compare.strict_applies(smoke)
    names = [run.name for run in smoke.runs]
    assert len(names) == len(set(names))
    assert guard.select_runs("smoke-gpu", None) == names
    settings = [cases.setting_of(run) for run in smoke.runs]
    # A threshold, a count and a positive temperature: each path the fixed
    # GPU sets take, the generator on the device included.
    assert any(s.threshold is not None for s in settings)
    assert any(s.threshold is None and s.primary for s in settings)
    assert any(not s.primary and s.seed is not None for s in settings)
    for run, setting in zip(smoke.runs, settings, strict=True):
        assert run.prompt in cases.DEVELOPMENT_PROMPTS
        assert run.max_new_tokens % setting.block_length == 0
        assert (setting.seed is None) == setting.primary


def test_the_strict_criterion_applies_to_the_cpu_sets_only() -> None:
    applies = [
        name
        for name, case_set in cases.SETS.items()
        if compare.strict_applies(case_set)
    ]
    assert applies == ["cpu", "cpu-2"]
    for name in applies:
        case_set = cases.SETS[name]
        assert (case_set.device, case_set.dtype, case_set.threads) == (
            "cpu",
            "float32",
            1,
        )
    # A set marked strict on another device, dtype or thread count does not
    # get the criterion.
    loose = dataclasses.replace(cases.SETS["cpu"], threads=4)
    assert not compare.strict_applies(loose)


# The digest of the first CPU set's definition, as its committed records
# carry it: adding sets, prompts or settings must leave it unchanged.
FIRST_CPU_SET_DIGEST = (
    "89ba8e2e09d3c73d2e3999872ffe8fd106130979e04c4de5d73ce6eacd0c70d0"
)


def test_the_first_cpu_set_is_defined_as_when_it_was_run() -> None:
    assert guard.set_digest("cpu") == FIRST_CPU_SET_DIGEST
    assert [run.name for run in cases.SETS["cpu"].runs] == [
        f"{prompt}-{setting}-64"
        for prompt, settings in [
            ("capital", ("card", "eval", "count", "seed1", "seed2")),
            ("colors", ("card", "eval", "count", "seed1", "seed2")),
            ("sky", ("seed2",)),
            ("numbers", ("card", "eval", "count")),
            ("capital", ("card_t05", "eval_t05")),
        ]
        for setting in settings
    ]
    assert not cases.SETS["cpu"].replayed


SECOND = cases.SETS["cpu-2"]
REPLAYED = {"capital-seed1-64", "colors-seed1-64"}


def test_the_second_cpu_set_replays_the_two_failing_runs_and_marks_them() -> None:
    names = [run.name for run in SECOND.runs]
    assert set(SECOND.replayed) == REPLAYED
    assert set(names) >= REPLAYED
    first = {run.name for run in cases.SETS["cpu"].runs}
    # Only the marked runs repeat a run of the first set.
    assert set(names) & first == REPLAYED
    for note in SECOND.replayed.values():
        assert "replayed in development before this set was fixed" in note


def _new_prompts() -> set[str]:
    """The prompts of the second CPU set that no other set or development
    case uses."""
    others = {
        run.prompt
        for name, case_set in cases.SETS.items()
        if name != "cpu-2"
        for run in case_set.runs
    }
    return {run.prompt for run in SECOND.runs} - others


def test_the_second_cpu_set_rests_on_new_prompts() -> None:
    new = _new_prompts()
    assert len(new) >= 3
    # The prompts of the replayed runs are the only ones not new.
    assert {run.prompt for run in SECOND.runs} - new == {"capital", "colors"}
    used = {
        cases.PROMPTS[run.prompt].input_ids
        for name, case_set in cases.SETS.items()
        if name != "cpu-2"
        for run in case_set.runs
    }
    development = {p.input_ids for p in cases.DEVELOPMENT_PROMPTS.values()}
    for prompt in new:
        assert cases.PROMPTS[prompt].input_ids not in used | development
    settings = {
        prompt: {run.setting for run in SECOND.runs if run.prompt == prompt}
        for prompt in new
    }
    # Block length 1 on every new prompt.
    assert all("seed1" in found for found in settings.values())
    # Every primary setting on a new prompt at least once.
    on_new = set().union(*settings.values())
    assert {"card", "eval", "count", "seed1", "seed2"} <= on_new
    # One secondary run, at block length 1, on a new prompt.
    secondary = [run for run in SECOND.runs if not cases.SETTINGS[run.setting].primary]
    assert len(secondary) == 1
    assert secondary[0].prompt in new
    assert cases.SETTINGS[secondary[0].setting].block_length == 1
    # At least one long answer that is expected to reach the last block.
    assert any({"card", "eval", "count"} <= found for found in settings.values()), (
        "a long-answer prompt with the three primary block settings"
    )


def test_the_second_cpu_set_has_the_size_and_conventions_of_the_first() -> None:
    first = cases.SETS["cpu"]
    assert 14 <= len(SECOND.runs) <= 18
    assert {run.max_new_tokens for run in SECOND.runs} == {64}
    assert (SECOND.device, SECOND.dtype, SECOND.threads) == (
        first.device,
        first.dtype,
        first.threads,
    )
    assert SECOND.strict and first.strict
    assert set(SECOND.required) == set(cases.REQUIRED)
    assert cases.pinned_commit("cpu-2") is cases.CPU_2_COMMIT
    assert guard.set_digest("cpu-2") != guard.set_digest("cpu")
    for setting in {cases.SETTINGS[run.setting] for run in SECOND.runs}:
        if setting.primary:
            assert setting.seed is None
    for phrase in ("pass", "fail", "divergence", "unmatched", "not run"):
        assert phrase in cases.CPU_2_REPORTING


def test_the_pinned_commits_are_unset_or_full_hashes() -> None:
    for name in cases.SETS:
        pinned = cases.pinned_commit(name)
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
    record = compare.explain_seed(publisher, dlmkit, OPERATIONS)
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
    record = compare.explain_seed(publisher, dlmkit, OPERATIONS)
    assert record["undecidable"] == "tie at the largest logit"


def test_a_candidate_flip_in_a_block_is_reproduced_with_the_two_values() -> None:
    block = torch.tensor([3, MASK % V, MASK % V])
    mask = MASK % V
    publisher = _logits({3: 9.0}, {1: 6.0, 2: 5.9999}, {5: 9.0})
    dlmkit = _logits({3: 9.0}, {1: 6.0, 2: 6.0001}, {5: 9.0})
    operations = compare.sampler_operations(mask)
    record = compare.explain_reveal(
        publisher, dlmkit, block, torch.tensor([2]), None, mask, operations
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
        publisher, dlmkit, block, torch.tensor([2]), threshold, mask, operations
    )
    assert record["decision"] == "threshold"
    assert record["positions"] == [2]
    assert record["flip_reproduced"]
    assert record["flip_level"] == "positions"
    # Without a threshold, one reveal: the higher confidence goes first.
    publisher = _logits({3: 9.0}, {1: 5.0}, {2: 4.999})
    dlmkit = _logits({3: 9.0}, {1: 5.0}, {2: 5.001})
    record = compare.explain_reveal(
        publisher, dlmkit, block, torch.tensor([1]), None, mask, operations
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
        publisher, dlmkit, block, torch.tensor([1]), None, mask, operations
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
        "divergence_call": None,
    }
    return compare.classify(
        publisher, nfe, dlmkit, dlmkit_nfe, **{**defaults, **options}
    )


FLIP = {
    "call": 3,
    "decision": "candidate",
    "consistent": True,
    "dlmkit_consistent": True,
    "undecidable": None,
    "flip_reproduced": True,
    "flip_level": "values",
}


def test_a_match_needs_equal_tokens_and_the_corrected_nfe() -> None:
    run = [1, 1, 1, 4, 5, EOS]
    result = _classify(run, 5, run, 4)
    assert result["classification"] == "match"
    assert (result["publisher_nfe"], result["dlmkit_nfe"]) == (5, 4)
    assert result["nfe_correspondence"] == {
        "available": True,
        "expected": 4,
        "equal": True,
    }


def test_an_unrelated_nfe_mismatch_is_unexplained() -> None:
    run = [1, 1, 1, 4, 5, EOS]
    # The same decisions everywhere, yet another count.
    result = _classify(run, 5, run, 5)
    assert result["classification"] == "unexplained"
    assert result["reason"] == "no decision differs under teacher forcing"
    assert result["nfe_correspondence"]["equal"] is False
    # A decision differs, but not the one at which the sampler's run parted.
    result = _classify(run, 5, run, 5, first_difference=FLIP, divergence_call=6)
    assert result["classification"] == "unexplained"
    assert "parted" in result["reason"]
    assert not result["nfe_correspondence"]["available"]


def test_an_nfe_mismatch_from_the_parting_decision_is_explained() -> None:
    run = [1, 1, 1, 4, 5, EOS]
    result = _classify(run, 5, run, 5, first_difference=FLIP, divergence_call=3)
    assert result["classification"] == "numerically explained"
    assert result["nfe_correspondence"] == {
        "available": False,
        "reason": "the sampler's run parted from the routine's calls",
    }


def test_matching_runs_match_whatever_teacher_forcing_shows() -> None:
    # The routine and the sampler's own run chose token 3 at the prompt
    # call; the teacher-forced replay chose 4. Both runs give the same
    # tokens and counts, and followed the same calls throughout.
    run = [1, 2, 3, 4]
    replay = {
        "call": 0,
        "decision": "seed",
        "consistent": True,
        "dlmkit_consistent": False,
        "publisher_result": 3,
        "dlmkit_result": 4,
    }
    result = compare.classify(
        run,
        2,
        run,
        2,
        prompt_length=2,
        block_length=1,
        eos=EOS,
        mask=MASK,
        masked_seeds=set(),
        first_difference=replay,
        divergence_call=None,
    )
    assert result["classification"] == "match"
    assert result["nfe_correspondence"] == {
        "available": True,
        "expected": 2,
        "equal": True,
    }
    assert result["teacher_forced_anomaly"]["call"] == 0
    assert (
        _classify([1, 1, 1, 4, EOS], 3, [1, 1, 1, 4, EOS], 3)["teacher_forced_anomaly"]
        is None
    )


def test_a_mask_before_the_eos_is_out_of_scope_without_an_nfe_verdict() -> None:
    run = [1, 1, 1, MASK, 5, EOS]
    result = _classify(run, 5, run, 4)
    assert result["classification"] == "out of scope"
    assert "routine" in result["reason"]
    assert result["nfe_correspondence"]["available"] is False
    assert "nfe_equal" not in result
    assert "equal" not in result["nfe_correspondence"]


def test_differences_are_explained_only_by_a_reproduced_decidable_flip() -> None:
    publisher, dlmkit = [1, 1, 1, 4, 5, EOS], [1, 1, 1, 4, 6, EOS]
    options = {"first_difference": FLIP, "divergence_call": 3}
    result = _classify(publisher, 3, dlmkit, 3, **options)
    assert result["classification"] == "numerically explained"
    assert result["first_token_difference"] == 4
    result = _classify(
        publisher,
        3,
        dlmkit,
        3,
        first_difference={**FLIP, "flip_level": "positions"},
        divergence_call=3,
    )
    assert result["classification"] == "numerically explained"
    for change, reason in [
        ({"consistent": False}, "does not give the routine's decision"),
        ({"dlmkit_consistent": False}, "decision of the sampler's run"),
        ({"undecidable": "tie between confidences"}, "tie between confidences"),
        ({"flip_reproduced": False, "flip_level": None}, "does not flip"),
        # A flip that only the whole tensor reproduces explains nothing.
        (
            {"flip_reproduced": False, "flip_level": "whole"},
            "only by the whole tensor",
        ),
    ]:
        result = _classify(
            publisher,
            3,
            dlmkit,
            3,
            first_difference={**FLIP, **change},
            divergence_call=3,
        )
        assert result["classification"] == "unexplained", change
        assert reason in result["reason"]
    result = _classify(publisher, 3, dlmkit, 3)
    assert result["classification"] == "unexplained"
    assert result["reason"] == "no decision differs under teacher forcing"


def test_no_explanation_is_attempted_at_a_positive_temperature() -> None:
    publisher, dlmkit = [1, 1, 1, 4, 5, EOS], [1, 1, 1, 4, 6, EOS]
    result = _classify(
        publisher,
        3,
        dlmkit,
        3,
        temperature=0.5,
        **{"first_difference": FLIP, "divergence_call": 3},
    )
    assert result["classification"] == "unexplained"
    assert result["reason"] == "no explanation attempted at positive temperature"


def test_a_flip_that_only_the_whole_tensor_reproduces_is_a_diagnostic() -> None:
    mask = 7
    block = torch.tensor([3, mask, mask])
    publisher = _logits({3: 9.0}, {1: 5.0}, {2: 4.999})
    # A difference outside the positions involved too, which only the
    # whole tensor carries.
    dlmkit = _logits({3: 9.001}, {1: 5.0}, {2: 5.001})

    def whole_only(
        logits: Tensor,
        block: Tensor,
        counts: Tensor,
        temperature: float,
        threshold: float | None,
        generator: torch.Generator | None,
    ) -> Tensor:
        """A stand-in operation whose decision follows the sampler's whole
        tensor only, so that no partial substitution flips it."""
        out = block.clone()
        if torch.equal(logits[0], dlmkit):
            out[0, 1] = 1
        else:
            out[0, 2] = 2
        return out

    operations = compare.Operations(seed=OPERATIONS.seed, reveal=whole_only)
    record = compare.explain_reveal(
        publisher, dlmkit, block, torch.tensor([1]), None, mask, operations
    )
    assert record["flip_level"] == "whole"
    assert record["flip_reproduced"] is False
    result = _classify(
        [1, 1, 1, 4, 5, EOS],
        3,
        [1, 1, 1, 4, 6, EOS],
        3,
        first_difference={
            "call": 3,
            "consistent": True,
            "dlmkit_consistent": True,
            **record,
        },
        divergence_call=3,
    )
    assert result["classification"] == "unexplained"
    assert "only by the whole tensor" in result["reason"]


def test_non_finite_values_outside_the_chosen_tokens_are_undecidable() -> None:
    # The seed: -inf at a token that is neither side's choice.
    publisher = torch.tensor([-torch.inf, 5.0, 4.999, 0.0])
    dlmkit = torch.tensor([-torch.inf, 5.0, 5.001, 0.0])
    record = compare.explain_seed(publisher, dlmkit, OPERATIONS)
    assert record["tokens"] == [1, 2]
    assert record["undecidable"] == compare.NON_FINITE
    # A reveal: -inf in a row that is not involved, and NaN at a vocabulary
    # entry of an involved row that is neither candidate.
    mask = 7
    operations = compare.sampler_operations(mask)
    block = torch.tensor([3, mask, mask])
    publisher = _logits({3: 9.0, 0: -torch.inf}, {1: 6.0, 2: 5.9999}, {5: 9.0})
    dlmkit = _logits({3: 9.0, 0: -torch.inf}, {1: 6.0, 2: 6.0001}, {5: 9.0})
    record = compare.explain_reveal(
        publisher, dlmkit, block, torch.tensor([2]), None, mask, operations
    )
    assert record["positions"] == [1]
    assert record["undecidable"] == compare.NON_FINITE
    publisher = _logits({3: 9.0}, {1: 6.0, 2: 5.9999, 6: torch.nan}, {5: 9.0})
    dlmkit = _logits({3: 9.0}, {1: 6.0, 2: 6.0001}, {5: 9.0})
    record = compare.explain_reveal(
        publisher, dlmkit, block, torch.tensor([2]), None, mask, operations
    )
    assert record["undecidable"] == compare.NON_FINITE


def test_the_explanation_records_the_difference_and_the_margins() -> None:
    publisher = _logits({3: 5.0, 4: 4.9999})[0]
    dlmkit = _logits({3: 5.0, 4: 5.0001})[0]
    record = compare.explain_seed(publisher, dlmkit, OPERATIONS)
    assert record["measured_difference"] == [0.0, pytest.approx(2e-4, rel=1e-2)]
    assert record["margins"]["publisher"] == pytest.approx(1e-4, rel=1e-2)
    assert record["margins"]["dlmkit"] == pytest.approx(1e-4, rel=1e-2)
    assert record["max_abs_difference"] == pytest.approx(2e-4, rel=1e-2)


# --- per-call statistics ------------------------------------------------------------

STATISTICS_MASK = 7


def _block_call(length: int, masked: int) -> Call:
    """A block call over positions 3 to 3 + length, the last ``masked`` of
    them masked."""
    tokens = (1, 1, 1) + (5,) * (length - masked) + (STATISTICS_MASK,) * masked
    return Call("block", tokens, 3)


def _previous_statistics(
    publisher: Tensor, dlmkit: Tensor, call: Call, threshold: float | None
) -> dict[str, Any]:
    """The decision statistics as they were computed for the recorded CPU
    sets: on the stored tensors, the threshold margin against the threshold
    as a Python float."""
    out: dict[str, Any] = {}
    candidate = publisher[0].argmax(-1, keepdim=True)
    confidence_publisher = publisher[0].softmax(-1).gather(-1, candidate)[:, 0]
    confidence_dlmkit = dlmkit[0].softmax(-1).gather(-1, candidate)[:, 0]
    out["max_abs_confidence_difference"] = float(
        (confidence_publisher.double() - confidence_dlmkit.double()).abs().max()
    )
    rows = torch.tensor(call.tokens[call.start :]) == STATISTICS_MASK
    top = publisher[0][rows].double().topk(2, dim=-1).values
    out["argmax_margin"] = float((top[:, 0] - top[:, 1]).min())
    confidences = confidence_publisher[rows].double().sort(descending=True).values
    out["rank_margin"] = float((confidences[:-1] - confidences[1:]).min())
    if threshold is not None:
        out["threshold_margin"] = float((confidences - threshold).abs().min())
    return out


def test_float32_statistics_on_the_cpu_are_those_of_the_recorded_sets() -> None:
    # Everything but the threshold margin is computed as before, bit for
    # bit; the threshold margin is now measured against the threshold in
    # the confidences' dtype, as the comparison that decides is made, which
    # moves it by at most the float32 rounding of the threshold.
    g = torch.Generator().manual_seed(0)
    call = _block_call(6, 4)
    publisher = torch.randn(1, 6, 50, generator=g) * 3
    dlmkit = publisher + 1e-5 * torch.randn(1, 6, 50, generator=g)
    for threshold in (None, 0.9, 0.3):
        found = compare.call_statistics(
            publisher, dlmkit, call, threshold, STATISTICS_MASK
        )
        before = _previous_statistics(publisher, dlmkit, call, threshold)
        for key in ("max_abs_confidence_difference", "argmax_margin", "rank_margin"):
            assert found[key] == before[key], key
        if threshold is None:
            assert "threshold_margin" not in found
        else:
            rounding = abs(float(torch.tensor(threshold)) - threshold)
            assert abs(found["threshold_margin"] - before["threshold_margin"]) <= (
                rounding
            )


def test_the_threshold_margin_is_measured_in_the_logits_dtype() -> None:
    # A bfloat16 confidence of 0.8984375 is the bfloat16 value of 0.9, so the
    # comparison that decides keeps it (it is not below the threshold); its
    # margin is 0, not the 0.0015625 a comparison in double reports.
    call = _block_call(2, 2)
    logits = torch.zeros(1, 2, 2, dtype=torch.bfloat16)
    logits[0, :, 0] = 2.171875
    logits[0, 1, 0] = 4.0
    confidence = logits[0].softmax(-1)[:, 0]
    assert float(confidence[0]) == 0.8984375
    assert not bool(confidence[0] < 0.9)
    found = compare.call_statistics(logits, logits, call, 0.9, STATISTICS_MASK)
    assert found["threshold_margin"] == 0.0
    assert found["max_abs_confidence_difference"] == 0.0


def test_the_decision_statistics_run_on_the_given_device() -> None:
    # The stored tensors are on the CPU; the confidences behind a decision
    # are computed where the decision is made. On the CPU the result is the
    # same as without a device.
    g = torch.Generator().manual_seed(1)
    call = _block_call(4, 3)
    publisher = torch.randn(1, 4, 30, generator=g).to(torch.bfloat16)
    dlmkit = publisher.clone()
    dlmkit[0, 1, 2] += 0.125
    default = compare.call_statistics(publisher, dlmkit, call, 0.5, STATISTICS_MASK)
    on_cpu = compare.call_statistics(
        publisher, dlmkit, call, 0.5, STATISTICS_MASK, device="cpu"
    )
    assert default == on_cpu


def test_the_environment_records_the_cublas_workspace_setting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.models.ports.generate_references import environment

    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    assert environment("cpu")["cublas_workspace_config"] is None
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    assert environment("cpu")["cublas_workspace_config"] == ":4096:8"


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
        # The sampler's actual decision at every call it made is the one
        # the operation gives on its own logits.
        checks = [c["consistent"] for c in found_form["sampler_decisions"]]
        assert len(checks) == len(found_form["dlmkit_calls"])
        assert set(checks) <= {True, None} and True in checks
        assert len(pairing["publisher_only"]) == (
            2 if end == "eos_seed" and block_length > 1 else 1
        )
    cached = result["forms"]["cached"]
    assert cached["strict"] == {"applies": True, "passed": True}
    assert cached["teacher_forced"]["bitwise_equal"] == len(calls)
    assert cached["pairing"]["bitwise_equal"] == cached["pairing"]["pairs"]
    assert "strict" not in result["forms"]["uncached"]


def test_a_positive_temperature_run_of_one_position_blocks_matches_and_pairs() -> None:
    # The second CPU set's secondary setting: every token is a seed drawn by
    # ``multinomial``, from generators seeded alike on both sides.
    setting = cases.SETTINGS["seed1_t05"]
    assert (setting.block_length, setting.threshold) == (1, None)
    assert setting.temperature > 0 and setting.seed is not None
    composed = model(torch.float64)
    prompt = torch.randint(3, MASK, (1, 5), generator=torch.Generator().manual_seed(0))
    max_new = 6
    found = reference(
        network_of(composed),
        prompt,
        max_new,
        1,
        temperature=setting.temperature,
        eos_token_id=EOS,
        generator=torch.Generator().manual_seed(setting.seed),
    )
    record = _record(found, prompt, 1)
    calls = compare.publisher_calls(record)
    tensors = compare.teacher_forced(composed, calls, 5, max_new, 1, True)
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
    for form in ("cached", "uncached"):
        behaviour = result["forms"][form]["behaviour"]
        assert behaviour["classification"] == "match", (form, behaviour)
    cached = result["forms"]["cached"]
    assert cached["strict"] == {"applies": True, "passed": True}
    assert cached["teacher_forced"]["bitwise_equal"] == len(calls)


P5 = 5  # prompt length of the end-to-end runs below


def _judged_end_to_end(
    block_length: int,
    threshold: float | None,
    rules: tuple[Rule, ...],
    max_new: int,
    dtype: torch.dtype = torch.float64,
) -> tuple[dict[str, Any], cases.Setting]:
    """A run of the specification (the stand-in for the publisher's
    routine) and of the sampler on the small random port, compared in both
    forms as the comparison script compares them."""
    composed = model(dtype)
    prompt = torch.randint(3, MASK, (1, P5), generator=torch.Generator().manual_seed(0))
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
        tensors = compare.teacher_forced(
            composed, calls, P5, max_new, block_length, True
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
    return result, setting


END_TO_END = {
    "mask_seed_1": (1, None, (Rule(True, P5 - 1, MASK), Rule(True, P5, MASK)), 5),
    "mask_seed_1_eos_later": (
        1,
        None,
        (Rule(True, P5 - 1, MASK), Rule(True, P5, MASK), Rule(True, P5 + 2, EOS)),
        5,
    ),
    "mask_seed_4": (4, None, (Rule(True, P5 - 1, MASK),), 8),
    "mask_seed_4_eos_later": (
        4,
        None,
        (Rule(True, P5 - 1, MASK), Rule(False, P5 + 5, EOS)),
        8,
    ),
    "eos_revealed_in_block": (4, None, (Rule(False, P5 + 1, EOS),), 8),
    "eos_revealed_in_block_threshold": (4, 0.5, (Rule(False, P5 + 5, EOS),), 8),
    "eos_seed_1": (1, None, (Rule(True, P5 + 1, EOS),), 4),
    "eos_seed_4": (4, None, (Rule(True, P5 + 3, EOS),), 12),
    "early_block_end": (4, 1e-6, (), 8),
    "every_call_of_a_block": (4, None, (), 8),
    "threshold_reveals_only_the_first": (4, 0.999, (), 8),
    "last_block_without_eos": (2, None, (), 6),
}


@pytest.mark.parametrize(
    ("name", "dtype"),
    [(name, dtype) for name in END_TO_END for dtype in (torch.float64, torch.bfloat16)],
)
def test_the_sampler_checks_hold_on_correct_runs_end_to_end(
    name: str, dtype: torch.dtype
) -> None:
    block_length, threshold, rules, max_new = END_TO_END[name]
    result, setting = _judged_end_to_end(block_length, threshold, rules, max_new, dtype)
    for form, found in result["forms"].items():
        checks = found["sampler_decisions"]
        assert [c["call"] for c in checks] == list(range(len(found["dlmkit_calls"])))
        for check in checks:
            assert check["consistent"] is True or (
                check["consistent"] is None and not check["observable"]
            ), (form, check)
        judged = compare.judge_form(found, setting, dtype, result["ending"])
        if found["behaviour"]["classification"] == "out of scope":
            # A mask before an EOS: the two routines part by design there,
            # so the form is not accepted by the rule; the sampler's own
            # checks still hold.
            assert judged["verdict"] == "not accepted"
            assert any(r.startswith("out of scope") for r in judged["reasons"])
            assert not any("sampler call" in r for r in judged["reasons"])
        else:
            assert (judged["verdict"], judged["reasons"]) == ("accepted", []), (
                form,
                judged,
            )


# --- the producer driven with perturbed logits: near-ties and margins --------------


@dataclasses.dataclass(frozen=True)
class _Overwrite(Bias):
    """A bias that sets given logits exactly at given positions of the calls
    of one kind (causal or not), first setting those positions' whole rows to
    ``fill`` when it is given, and keeps EOS and the mask token out
    elsewhere."""

    causal: bool = True
    rows: dict[int, dict[int, float]] = dataclasses.field(default_factory=dict)
    fill: float | None = None

    def __call__(
        self, logits: Tensor, first_tokens: Tensor, offset: int, causal: bool
    ) -> Tensor:
        out = logits.clone()
        out[..., list(self.suppressed)] -= BIG
        if causal != self.causal:
            return out
        for position, values in self.rows.items():
            index = position - offset
            if not 0 <= index < out.shape[1]:
                continue
            if self.fill is not None:
                out[:, index, :] = self.fill
            for token, value in values.items():
                out[:, index, token] = value
        return out


def _perturbed(
    publisher_bias: _Overwrite,
    sampler_bias: _Overwrite,
    block_length: int,
    max_new: int,
    dtype: torch.dtype,
    threshold: float | None = None,
) -> dict[str, Any]:
    """The routine's specification run under one bias and the sampler
    under another, compared in both forms; each form's judgement."""
    composed = model(dtype)
    network = network_of(composed)
    prompt = torch.randint(3, MASK, (1, P5), generator=torch.Generator().manual_seed(0))
    setting = cases.Setting(block_length, threshold)
    found = reference(
        network,
        prompt,
        max_new,
        block_length,
        threshold=threshold,
        eos_token_id=EOS,
        bias=publisher_bias,
    )
    record = _record(found, prompt, block_length)
    calls = compare.publisher_calls(record)
    handle = install(network, publisher_bias)
    try:
        tensors = compare.teacher_forced(
            composed, calls, P5, max_new, block_length, True
        )
    finally:
        handle.remove()
    handle = install(network, sampler_bias)
    try:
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
    return {
        form: compare.judge_form(found_form, setting, dtype, result["ending"])
        for form, found_form in result["forms"].items()
    }


# (routine's margin, sampler's margin) in spacings of the logits' dtype, and
# whether the decision is accepted: one side within one spacing and the other
# within four. 40 stands for a clear margin. Both sides exactly tied (0, 0)
# cannot make the two sides decide differently (a tie breaks the same way on
# both), so it is checked on a recorded explanation below.
MARGINS = {
    "1_0": (1, 0, True),
    "0_1": (0, 1, True),
    "1_3": (1, 3, True),
    "1_4": (1, 4, True),
    "0_4": (0, 4, True),
    "4_0": (4, 0, True),
    "2_0": (2, 0, True),
    "1_5": (1, 5, False),
    "0_5": (0, 5, False),
    "5_0": (5, 0, False),
    "2_2": (2, 2, False),
    "5_2": (5, 2, False),
    "0_40": (0, 40, False),
    "40_40": (40, 40, False),
}
A, B = 3, 4  # the two tokens at stake


def _assert_judged(judged: dict[str, Any], accepted: bool, kind: str) -> None:
    for form, result in judged.items():
        decisions = result["decisions"]
        assert decisions, form
        expected = "near_tie" if accepted else "failing"
        assert decisions[0]["judgement"] == expected, (form, result["reasons"])
        if accepted:
            assert result["verdict"] == "accepted", (form, result["reasons"])
        else:
            assert result["verdict"] == "not accepted", form
            assert f"not a near-tie in {kind}" in " ".join(result["reasons"])


def _two_tokens(
    k_routine: int, k_sampler: int, base: float, dtype: torch.dtype
) -> tuple[dict[int, float], dict[int, float]]:
    """The two sides' logits of tokens A and B: each side's own choice ahead
    of the other's by its margin. A tie picks A (the first) on either side,
    so a side tied at zero margin chooses A and the other side B."""
    step = compare.spacing(base, dtype)
    if k_sampler == 0:
        return {A: base, B: base + k_routine * step}, {A: base, B: base}
    return {A: base + k_routine * step, B: base}, {A: base, B: base + k_sampler * step}


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("case", list(MARGINS))
def test_a_seed_is_accepted_only_as_a_near_tie(case: str, dtype: torch.dtype) -> None:
    k_routine, k_sampler, accepted = MARGINS[case]
    routine_row, sampler_row = _two_tokens(k_routine, k_sampler, 30.0, dtype)
    # The prompt call's seed.
    routine = _Overwrite(causal=True, rows={P5 - 1: routine_row})
    sampler = _Overwrite(causal=True, rows={P5 - 1: sampler_row})
    judged = _perturbed(routine, sampler, 2, 4, dtype)
    _assert_judged(judged, accepted, "seed")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_a_seed_driven_by_a_large_error_on_one_side_is_not_accepted(
    dtype: torch.dtype,
) -> None:
    # The routine ties A and B at 30 exactly; the sampler puts B at 60. One
    # side is an exact tie, but the other's margin is far above four
    # spacings.
    routine = _Overwrite(causal=True, rows={P5 - 1: {A: 30.0, B: 30.0}})
    sampler = _Overwrite(causal=True, rows={P5 - 1: {A: 30.0, B: 60.0}})
    judged = _perturbed(routine, sampler, 2, 4, dtype)
    _assert_judged(judged, False, "seed")


def test_the_bounds_do_not_bound_the_difference_between_the_two_sides() -> None:
    # The routine ties A and B at 30; the sampler has A at 60 and B one
    # bfloat16 spacing above it. Each side's competing values are within the
    # bounds (0 and 1 spacing), so the seed is a near-tie, although the two
    # sides' logits differ by about 30; that difference is reported beside
    # the verdict, not bounded by it.
    routine = _Overwrite(causal=True, rows={P5 - 1: {A: 30.0, B: 30.0}})
    sampler = _Overwrite(causal=True, rows={P5 - 1: {A: 60.0, B: 60.25}})
    judged = _perturbed(routine, sampler, 2, 4, torch.bfloat16)
    _assert_judged(judged, True, "seed")
    for result in judged.values():
        assert result["max_abs_logit_difference"] >= 29


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("case", list(MARGINS))
def test_a_candidate_is_accepted_only_as_a_near_tie(
    case: str, dtype: torch.dtype
) -> None:
    k_routine, k_sampler, accepted = MARGINS[case]
    routine_row, sampler_row = _two_tokens(k_routine, k_sampler, 30.0, dtype)
    # The first block call of blocks of three: position P5 + 1 is the most
    # confident on both sides and revealed, with different tokens; position
    # P5 + 2 is uniform.
    routine = _Overwrite(causal=False, rows={P5 + 1: routine_row, P5 + 2: {}}, fill=0.0)
    sampler = _Overwrite(causal=False, rows={P5 + 1: sampler_row, P5 + 2: {}}, fill=0.0)
    judged = _perturbed(routine, sampler, 3, 6, dtype)
    _assert_judged(judged, accepted, "candidate")


def _confidences(dtype: torch.dtype, vocabulary: int) -> dict[float, float]:
    """The confidences that a row of zeros with token A at logit ``L``
    gives, for 400 consecutive ``L`` of ``dtype`` from 4, and for 8 (a
    clear margin above them): confidence -> L."""
    values = [torch.tensor(4.0, dtype=dtype)]
    for _ in range(399):
        values.append(torch.nextafter(values[-1], torch.tensor(100.0, dtype=dtype)))
    values.append(torch.tensor(8.0, dtype=dtype))
    rows = torch.zeros(len(values), vocabulary, dtype=dtype)
    rows[:, A] = torch.stack(values)
    confidences = rows.softmax(-1)[:, A].tolist()
    found: dict[float, float] = {}
    for confidence, value in zip(confidences, values, strict=True):
        found.setdefault(confidence, float(value))
    return found


def _pair(found: dict[float, float], spacings: int, dtype: torch.dtype) -> tuple:
    """Two achievable confidences ``spacings`` apart (at the larger), with
    their logits: (higher, lower); for 0, one confidence twice."""
    if spacings == 0:
        return (found[min(found)],) * 2
    if spacings == 40:
        return (found[max(found)], found[min(found)])
    for high in sorted(found):
        low = high - spacings * compare.spacing(high, dtype)
        if low in found:
            return (found[high], found[low])
    raise AssertionError(f"no confidences {spacings} spacings apart")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("case", list(MARGINS))
def test_a_top_k_order_is_accepted_only_as_a_near_tie(
    case: str, dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The judgement reads the unrevealed positions by the mask token; the
    # small port's is not the published model's.
    monkeypatch.setattr(cases, "MASK_TOKEN_ID", MASK)
    k_routine, k_sampler, accepted = MARGINS[case]
    found = _confidences(dtype, model(dtype).network.config.vocab_size)
    high_r, low_r = _pair(found, k_routine, dtype)
    high_s, low_s = _pair(found, k_sampler, dtype)
    # Blocks of three, one reveal per call: each side reveals the position it
    # is more confident at; a side tied at zero margin reveals P5 + 1 (the
    # first), so the other side then reveals P5 + 2.
    if k_sampler == 0:
        routine_rows = {P5 + 1: {A: low_r}, P5 + 2: {A: high_r}}
        sampler_rows = {P5 + 1: {A: high_s}, P5 + 2: {A: low_s}}
    else:
        routine_rows = {P5 + 1: {A: high_r}, P5 + 2: {A: low_r}}
        sampler_rows = {P5 + 1: {A: low_s}, P5 + 2: {A: high_s}}
    routine = _Overwrite(causal=False, rows=routine_rows, fill=0.0)
    sampler = _Overwrite(causal=False, rows=sampler_rows, fill=0.0)
    judged = _perturbed(routine, sampler, 3, 6, dtype)
    _assert_judged(judged, accepted, "topk_order")


def _threshold_logit(
    target: float, dtype: torch.dtype, vocabulary: int
) -> float | None:
    """A logit of ``dtype`` at which a row of zeros with token A there gives
    token A exactly the confidence ``target`` in ``dtype``, or ``None``
    (the confidence is then one over the row's sum, and in float32 not every
    number near the threshold is reached)."""
    estimate = math.log(target / (1 - target) * (vocabulary - 1))
    logits = [torch.tensor(estimate, dtype=dtype)]
    for direction in (100.0, -100.0):
        value = logits[0]
        for _ in range(3000):
            value = torch.nextafter(value, torch.tensor(direction, dtype=dtype))
            logits.append(value)
    rows = torch.zeros(len(logits), vocabulary, dtype=dtype)
    rows[:, A] = torch.stack(logits)
    hits = (rows.softmax(-1)[:, A] == target).nonzero()
    return float(logits[int(hits[0, 0])]) if len(hits) else None


# Thresholds tried in turn: the first at which both sides' confidences are
# reached is used (the rule does not depend on the threshold's value).
THRESHOLDS = (0.9, 0.875, 0.8, 0.85, 0.75, 0.7, 0.6, 0.95, 0.65, 0.55)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("case", list(MARGINS))
def test_a_threshold_comparison_is_accepted_only_as_a_near_tie(
    case: str, dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cases, "MASK_TOKEN_ID", MASK)
    k_routine, k_sampler, accepted = MARGINS[case]
    # A clear margin: ten spacings from the threshold.
    k_routine, k_sampler = (10 if k == 40 else k for k in (k_routine, k_sampler))
    vocabulary = model(dtype).network.config.vocab_size
    # Blocks of three with a threshold: position P5 + 1 is certain on both
    # sides (revealed first); P5 + 2 is kept by one side only, its confidence
    # that side's margin above (or at) the threshold, or below it. A side
    # exactly at the threshold keeps it, so with the sampler at zero margin
    # the sampler keeps and the routine drops.
    for threshold in THRESHOLDS:
        bound = compare.threshold_in_dtype(threshold, dtype)
        step = compare.spacing(bound, dtype)
        if k_sampler == 0:
            confidences = (bound - k_routine * step, bound)
        else:
            confidences = (bound + k_routine * step, bound - k_sampler * step)
        found = [_threshold_logit(c, dtype, vocabulary) for c in confidences]
        logits = [logit for logit in found if logit is not None]
        if len(logits) == 2:
            break
    else:
        raise AssertionError(f"no threshold reaches the confidences of {case}")
    routine, sampler = (
        _Overwrite(causal=False, rows={P5 + 1: {A: 30.0}, P5 + 2: {A: logit}}, fill=0.0)
        for logit in logits
    )
    judged = _perturbed(routine, sampler, 3, 6, dtype, threshold=threshold)
    _assert_judged(judged, accepted, "threshold")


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


# --- the GPU criterion -------------------------------------------------------------

BF16 = torch.bfloat16
PRIMARY = cases.Setting(block_length=2, threshold=None)
OPERATIONS_MASK7 = compare.sampler_operations(cases.MASK_TOKEN_ID)


M7 = cases.MASK_TOKEN_ID  # the mask token the recorded results hold


def _reveal_record(
    results: tuple[list[int], list[int]],
    candidates: dict[int, tuple[int, int]],
    logits: dict[int, tuple[list[float], list[float]]],
    confidences: tuple[list[float], list[float]],
    respects: list[dict[str, Any]],
) -> dict[str, Any]:
    """The fields a reveal's explanation records, consistent with each
    other: results, the values at the positions recorded, every masked
    position's confidences, and the respects they show."""
    publisher, dlmkit = results
    positions = sorted(candidates)
    differ = [
        i for i, (a, b) in enumerate(zip(publisher, dlmkit, strict=True)) if a != b
    ]
    return {
        "publisher_result": publisher,
        "dlmkit_result": dlmkit,
        "positions": positions,
        "publisher_candidates": [candidates[p][0] for p in positions],
        "dlmkit_candidates": [candidates[p][1] for p in positions],
        "publisher_logits": [logits[p][0] for p in positions],
        "dlmkit_logits": [logits[p][1] for p in positions],
        "publisher_confidences": [confidences[0][p] for p in positions],
        "dlmkit_confidences": [confidences[1][p] for p in positions],
        "criterion": {
            "positions": differ,
            "respects": respects,
            "masked": list(range(len(publisher))),
            "confidences": {"publisher": confidences[0], "dlmkit": confidences[1]},
        },
    }


# Three bfloat16 spacings away: above 1.0 for logits, below 0.5 for
# confidences (the spacing taken at the larger value, 2**-7 and 2**-8).
THREE = 1.0 + 3 * 2.0**-7
HALF_THREE = 0.5 - 3 * 2.0**-8


def _explanation(
    decision: str = "seed",
    undecidable: str | None = None,
    flip_level: str | None = "values",
    dlmkit_consistent: bool | None = True,
    tie: tuple[bool, bool] = (False, False),
    **extra: Any,
) -> dict[str, Any]:
    """A self-consistent explanation of a seed, or of a reveal differing in
    one respect of ``decision``'s kind, its values tied on the sides
    ``tie`` names and three bfloat16 spacings apart on the others (within
    the bound of four on the other side, outside the bound of one; a
    threshold one needs the setting's threshold 0.9 in bfloat16)."""
    record: dict[str, Any] = {
        "decision": decision,
        "undecidable": undecidable,
        "flip_level": flip_level,
        "flip_reproduced": flip_level in ("values", "positions"),
        "dlmkit_consistent": dlmkit_consistent,
    }
    a, b = tie
    if decision == "seed":
        record.update(
            tokens=[5, 6],
            publisher_result=5,
            dlmkit_result=6,
            publisher_values=[1.0, 1.0] if a else [THREE, 1.0],
            dlmkit_values=[1.0, 1.0] if b else [1.0, THREE],
            tie={"publisher": a, "dlmkit": b},
        )
    elif decision == "candidate":
        record.update(
            _reveal_record(
                ([5, M7], [6, M7]),
                {0: (5, 6)},
                {
                    0: (
                        [1.0, 1.0] if a else [THREE, 1.0],
                        [1.0, 1.0] if b else [1.0, THREE],
                    )
                },
                ([0.9, 0.1], [0.9, 0.1]),
                [
                    {
                        "kind": "candidate",
                        "positions": [0],
                        "tie": {"publisher": a, "dlmkit": b},
                    }
                ],
            )
        )
    elif decision == "topk_order":
        record.update(
            _reveal_record(
                ([5, M7], [M7, 5]),
                {0: (5, 5), 1: (5, 5)},
                {0: ([1.0, 0.0], [1.0, 0.0]), 1: ([1.0, 0.0], [1.0, 0.0])},
                ([0.5, 0.5] if a or b else [0.5, HALF_THREE], [HALF_THREE, 0.5]),
                [
                    {
                        "kind": "topk_order",
                        "positions": [0, 1],
                        "tie": {"across": a or b},
                    }
                ],
            )
        )
    else:  # a threshold respect at position 1, revealed by the routine only
        record.update(
            _reveal_record(
                ([5, 5], [5, M7]),
                {1: (5, 5)},
                {1: ([1.0, 0.0], [1.0, 0.0])},
                (
                    [0.99609375, 0.90234375 if a else 0.91015625],
                    [0.99609375, 0.89453125 if b else 0.88671875],
                ),
                [
                    {
                        "kind": "threshold",
                        "positions": [1],
                        "tie": {"publisher": a, "dlmkit": b},
                    }
                ],
            )
        )
    if decision != "seed":
        record["criterion"]["non_finite"] = undecidable == compare.NON_FINITE
        record["criterion"]["flip_level"] = flip_level
    record.update(extra)
    return record


THRESHOLD_SETTING = cases.Setting(block_length=2, threshold=0.9)


def _differing(
    call: int, explanation: Any, consistent: bool = True, skipped: bool = False
) -> dict:
    return {
        "call": call,
        "differs": True,
        "consistent": consistent,
        "skipped": skipped,
        "explanation": explanation,
    }


def _same(call: int, consistent: bool = True, skipped: bool = False) -> dict:
    return {
        "call": call,
        "differs": False,
        "consistent": consistent,
        "skipped": skipped,
    }


SAMPLER_CALLS = ("prompt", "block", "commit", "block")
SAMPLER_SPANS = ([0, 3], [3, 5], [3, 5], [5, 7])


def _own(call: int, consistent: bool | None = True, shown: bool = True) -> dict:
    """One entry of the sampler's own decisions, for the four calls of
    ``_form``'s sampler run."""
    start, end = SAMPLER_SPANS[call]
    # The last call's decision is what the output (``_form``'s tokens 1..7)
    # shows; the others' as their next calls would show them.
    decision = [6, 7] if call == 3 else [1]
    return {
        "call": call,
        "kind": SAMPLER_CALLS[call],
        "start": start,
        "end": end,
        "observable": shown,
        "unobservable": None if shown else "a seed past the sampler's output",
        "decision": decision if shown else None,
        "operation": [9] if consistent is False else decision,
        "consistent": consistent if shown else None,
    }


def _form(
    classification: str = "unexplained",
    decisions: tuple[dict, ...] = (),
    diverged_at: int | None = None,
    tokens_equal: bool = True,
    sampler: tuple[dict, ...] | None = None,
) -> dict[str, Any]:
    calls = max([d["call"] for d in decisions] + [3]) + 1
    given = {d["call"]: d for d in decisions}
    decisions = tuple(given.get(i, _same(i)) for i in range(calls))
    if sampler is None:
        sampler = tuple(_own(i) for i in range(4))
    return {
        "behaviour": {
            "classification": classification,
            "tokens_equal": tokens_equal,
            "publisher_nfe": 4,
            "dlmkit_nfe": 4,
            "reason": None,
        },
        "decisions": list(decisions),
        "first_difference": None,
        "pairing": {
            "pairs": 2,
            "diverged_at": diverged_at,
            "publisher_only": [],
            "publisher_only_expected": diverged_at is None,
            "bitwise_equal": 0,
        },
        "dlmkit_calls": list(SAMPLER_CALLS),
        "dlmkit_call_spans": [list(span) for span in SAMPLER_SPANS],
        "dlmkit_tokens": [1, 2, 3, 4, 5, 6, 7],
        "sampler_decisions": list(sampler),
        "teacher_forced": {
            "max_abs_logit_difference": 0.25,
            "max_abs_confidence_difference": 0.0039,
            "per_call": [{"kind": "block", "start": 3} for _ in range(calls)],
        },
    }


def _verdict(
    form: dict[str, Any], setting: cases.Setting = PRIMARY, ending: str = "eos_reveal"
) -> dict:
    return compare.judge_form(form, setting, BF16, ending)


def _reasons(judged: dict[str, Any]) -> str:
    return " | ".join(judged["reasons"])


def test_a_match_with_no_differing_decision_is_accepted() -> None:
    judged = _verdict(_form("match", (_same(0), _same(1), _same(2))))
    assert (judged["verdict"], judged["reasons"]) == ("accepted", [])


def test_the_calls_past_the_end_are_derived_from_the_record_not_a_flag() -> None:
    form = _form("match", (_same(0), _same(1), _same(2)))
    per_call = [
        {"kind": "prompt", "start": 0},
        {"kind": "block", "start": 3},
        {"kind": "commit", "start": 3},
        {"kind": "block", "start": 5},
        {"kind": "commit", "start": 5},
    ]
    form["teacher_forced"]["per_call"] = per_call
    assert compare.recorded_skipped(form, "eos_reveal", 2) == {4}
    assert compare.recorded_skipped(form, "eos_seed", 2) == {3, 4}
    assert compare.recorded_skipped(form, "eos_seed", 1) == {4}
    assert compare.recorded_skipped(form, None, 2) == set()
    # A differing decision flagged as past the end, which the record does
    # not show to be, is judged like any other.
    failing = _explanation("seed", None, None)
    flagged = _form("unexplained", (_differing(1, failing, skipped=True),), 2)
    flagged["teacher_forced"]["per_call"] = per_call
    assert _verdict(flagged, ending="eos_reveal")["verdict"] == "not accepted"
    # A recorded ending past which a call lies excuses it.
    late = _form("match", (_same(0), _differing(4, failing)))
    late["teacher_forced"]["per_call"] = per_call
    assert _verdict(late, ending="eos_reveal")["verdict"] == "accepted"


def test_a_match_is_not_accepted_before_the_parting_and_sampler_checks() -> None:
    # A behavioural match whose runs parted at the first call.
    first = _form("match", (_same(0), _same(1)), diverged_at=0)
    assert "parted at their first call" in _reasons(_verdict(first))
    # ... or at a call whose decision does not differ.
    later = _form("match", (_same(0), _same(1)), diverged_at=2)
    assert "parted at call 1" in _reasons(_verdict(later))
    # A match whose sampler took, at a call of its own run, a decision
    # other than the one the operation gives on its own logits.
    wrong = _form(
        "match",
        (_same(0), _same(1)),
        sampler=(_own(0), _own(1, False), _own(2), _own(3)),
    )
    judged = _verdict(wrong)
    assert judged["verdict"] == "not accepted"
    assert "sampler call 1: its run did not take" in _reasons(judged)
    # A call whose decision nothing shows carries no check.
    unseen = _form(
        "match",
        (_same(0),),
        sampler=(_own(0), _own(1), _own(2), _own(3, shown=False)),
    )
    # The last call's block starts where the output ends: nothing shows it.
    unseen["dlmkit_tokens"] = [1, 2, 3, 4, 5]
    assert _verdict(unseen)["verdict"] == "accepted"
    # A check missing where the decision is shown is unevaluable, reported
    # together with a failing one.
    both = _form(
        "match", (_same(0),), sampler=(_own(0, None), _own(1, False), _own(2), _own(3))
    )
    text = _reasons(_verdict(both))
    assert "sampler call 1: its run did not take" in text
    assert "unevaluable: sampler call 0: no check is recorded" in text


@pytest.mark.parametrize(
    "defect",
    ["duplicated", "gap", "reordered", "shown_turned_none", "no_spans", "kind"],
)
def test_the_sampler_checks_must_cover_its_calls_exactly_once_in_order(
    defect: str,
) -> None:
    checks = [_own(i) for i in range(4)]
    if defect == "duplicated":
        checks[2] = _own(1)
    elif defect == "gap":
        checks = [_own(0), _own(1), _own(3), _own(3)]
    elif defect == "reordered":
        checks[1], checks[2] = checks[2], checks[1]
    elif defect == "shown_turned_none":
        checks[3] = _own(3, shown=False)
    elif defect == "kind":
        checks[1] = {**checks[1], "kind": "commit"}
    form = _form("match", (_same(0),), sampler=tuple(checks))
    if defect == "no_spans":
        del form["dlmkit_call_spans"]
    judged = _verdict(form)
    assert judged["verdict"] == "unevaluable", defect
    assert any(r.startswith("unevaluable: ") for r in judged["reasons"])


def test_a_numerically_explained_clear_margin_is_not_accepted() -> None:
    # Reproduced by the measured difference, but with a margin above one
    # spacing on both sides: not a near-tie, so not accepted.
    form = _form("numerically explained", (_same(0), _differing(1, _explanation())), 2)
    judged = _verdict(form)
    assert judged["verdict"] == "not accepted"
    assert "not a near-tie in seed" in _reasons(judged)


@pytest.mark.parametrize(
    ("decision", "level", "tie", "reason"),
    [
        ("seed", "values", (False, True), "tie at the largest logit"),
        ("topk_order", "positions", (True, False), "tie between confidences"),
        ("candidate", "values", (True, True), "tie at the largest logit"),
        ("threshold", "positions", (False, True), "tie between confidences"),
    ],
)
def test_a_tie_decision_flipped_at_the_decision_is_accepted(
    decision: str, level: str, tie: tuple[bool, bool], reason: str
) -> None:
    expl = _explanation(decision, reason, level, tie=tie)
    setting = THRESHOLD_SETTING if decision == "threshold" else PRIMARY
    judged = _verdict(_form("unexplained", (_same(0), _differing(1, expl)), 2), setting)
    assert judged["verdict"] == "accepted"
    assert judged["differing_decisions"]["near_tie"] == 1
    # The class is reported as the existing rules give it.
    assert judged["class"] == "unexplained"


@pytest.mark.parametrize(
    ("explanation", "reason"),
    [
        (
            _explanation(
                "seed", "tie at the largest logit", "whole", tie=(True, False)
            ),
            "only by the whole tensor",
        ),
        (_explanation("seed", None, None), "does not flip"),
        (_explanation("seed", compare.NON_FINITE, "values"), "non-finite"),
        (
            _explanation("seed", None, "values", dlmkit_consistent=False),
            "teacher-forced logits",
        ),
        (
            _explanation("threshold", "tie between confidences", "positions"),
            "not a near-tie in threshold",
        ),
    ],
)
def test_a_differing_decision_of_another_kind_fails(
    explanation: dict[str, Any], reason: str
) -> None:
    setting = THRESHOLD_SETTING if explanation["decision"] == "threshold" else PRIMARY
    judged = _verdict(_form("unexplained", (_differing(0, explanation),), 1), setting)
    assert judged["verdict"] == "not accepted"
    assert reason in _reasons(judged)


def test_a_decision_differing_in_two_respects_needs_both_accepted() -> None:
    def two(candidate_tie: bool, order_tie: bool) -> dict[str, Any]:
        # Position 0 revealed on both sides with different tokens; 1 by the
        # routine only, 2 by the sampler only.
        record = _explanation("candidate", "tie at the largest logit", "positions")
        record.update(
            _reveal_record(
                ([5, 5, M7], [6, M7, 5]),
                {0: (5, 6), 1: (5, 5), 2: (5, 5)},
                {
                    0: ([1.0, 1.0] if candidate_tie else [THREE, 1.0], [1.0, THREE]),
                    1: ([1.0, 0.0], [1.0, 0.0]),
                    2: ([1.0, 0.0], [1.0, 0.0]),
                },
                # Positions 1 and 2: tied (or three spacings apart) on the
                # routine's side, three spacings apart on the sampler's.
                ([0.9, 0.5, 0.5 if order_tie else HALF_THREE], [0.9, HALF_THREE, 0.5]),
                [
                    {
                        "kind": "candidate",
                        "positions": [0],
                        "tie": {"publisher": candidate_tie, "dlmkit": False},
                    },
                    {
                        "kind": "topk_order",
                        "positions": [1, 2],
                        "tie": {"across": order_tie},
                    },
                ],
            )
        )
        record["criterion"].update(non_finite=False, flip_level="positions")
        return record

    for candidate_tie, order_tie, verdict in [
        (True, True, "accepted"),
        (True, False, "not accepted"),
        (False, True, "not accepted"),
    ]:
        form = _form("unexplained", (_differing(0, two(candidate_tie, order_tie)),), 1)
        assert _verdict(form)["verdict"] == verdict, (candidate_tie, order_tie)


def test_every_differing_decision_counts_not_only_the_first() -> None:
    accepted = _explanation(
        "seed", "tie at the largest logit", "values", tie=(True, False)
    )
    failing = _explanation("topk_order", None, None)
    form = _form(
        "unexplained", (_differing(0, accepted), _same(1), _differing(2, failing)), 1
    )
    judged = _verdict(form)
    assert judged["verdict"] == "not accepted"
    assert [d["judgement"] for d in judged["decisions"]] == ["near_tie", "failing"]


def test_a_match_with_a_teacher_forced_difference_is_judged_too() -> None:
    form = _form("match", (_differing(1, _explanation("seed", None, None)),))
    assert _verdict(form)["verdict"] == "not accepted"


def test_a_routine_decision_the_operation_does_not_give_fails() -> None:
    judged = _verdict(_form("match", (_same(0, consistent=False),)))
    assert judged["verdict"] == "not accepted"
    assert "routine's decision" in _reasons(judged)


def test_parting_or_a_difference_without_differing_decision_fails() -> None:
    form = _form("unexplained", (_same(0), _same(1), _differing(2, _explanation())), 2)
    assert "parted at call 1" in _reasons(_verdict(form))
    assert _verdict(_form("unexplained", (), 0))["verdict"] == "not accepted"
    nothing = _form("unexplained", (_same(0), _same(1)), None, tokens_equal=False)
    assert "no decision differs" in _reasons(_verdict(nothing))
    scope = _form("out of scope", (_same(0),))
    assert "out of scope" in _reasons(_verdict(scope))


def test_every_reason_is_kept_unevaluable_included() -> None:
    form = _form(
        "unexplained",
        (_differing(0, None), _differing(1, _explanation("seed", None, None))),
        1,
    )
    judged = _verdict(form)
    assert judged["verdict"] == "not accepted"
    text = _reasons(judged)
    assert "call 1: the measured difference does not flip it" in text
    assert "unevaluable: call 0" in text
    alone = _verdict(_form("unexplained", (_differing(0, None),), 1))
    assert alone["verdict"] == "unevaluable"
    # A record made before the sampler's actual decisions were recorded.
    legacy = _form("match", (_same(0),))
    del legacy["sampler_decisions"]
    assert "not recorded" in _reasons(_verdict(legacy))


def test_a_positive_temperature_does_not_decide() -> None:
    sampled = cases.Setting(block_length=2, threshold=None, temperature=0.5, seed=0)
    form = _secondary()
    form["behaviour"]["classification"] = "unexplained"
    form["decisions"][0] = _differing(0, "not attempted")
    judged = _verdict(form, sampled)
    assert judged["decides"] is False
    assert judged["verdict"] is None


def test_the_spacing_at_zero_is_the_smallest_subnormal_number() -> None:
    info = torch.finfo(BF16)
    assert compare.spacing(0.0, BF16) == info.tiny * info.eps
    assert compare.spacing(0.8984375, BF16) == 2.0**-8
    bound = compare.threshold_in_dtype(0.9, torch.float32)
    assert compare.spacing(bound, torch.float32) == 2.0**-24
    # Near-ties: the spacing at the larger magnitude, inclusive.
    assert compare.near(1.0, 1.0, BF16)
    assert compare.near(0.99609375, 1.0, BF16)  # adjacent bfloat16 numbers
    assert compare.near(21.125, 21.25, BF16)  # one spacing at 21.25
    assert not compare.near(21.0, 21.25, BF16)  # two spacings
    assert compare.near(0.0, 0.0, BF16)


def _reveal(
    publisher: list[list[float]],
    dlmkit: list[list[float]],
    count: int = 1,
    threshold: float | None = None,
    dtype: torch.dtype = torch.float32,
) -> dict[str, Any]:
    """The explanation of a reveal over a block of masked positions (mask
    token 7)."""
    record = compare.explain_reveal(
        torch.tensor(publisher, dtype=dtype),
        torch.tensor(dlmkit, dtype=dtype),
        torch.full((len(publisher),), M7),
        torch.tensor([count]),
        threshold,
        M7,
        OPERATIONS_MASK7,
    )
    return record


# Float32 values three spacings above 1.0, and above 2.0 such that the
# confidences of [2.0, 0] and [F32_2_3, 0] are three spacings apart.
F32_1_3 = 1.0 + 3 * 2.0**-23
F32_2_3 = 2.0 + 5 * 2.0**-22


def _judge_reveal(
    record: dict[str, Any], threshold: float | None = None, dtype=torch.float32
) -> dict[str, Any]:
    setting = cases.Setting(
        block_length=len(record["publisher_result"]), threshold=threshold
    )
    # As the comparison records it: with the check of the sampler's own run.
    explained = {"dlmkit_consistent": True, **record}
    form = _form("unexplained", (_differing(0, explained),), 1)
    return compare.judge_form(form, setting, dtype)


def test_an_unrelated_candidate_tie_does_not_make_an_order_disagreement_a_tie() -> None:
    # The routine reveals position 0, the sampler position 2; position 1 is
    # revealed by neither, its candidate changes and its routine logits tie.
    record = _reveal([[4, 0], [1, 1], [2, 0]], [[2, 0], [1, 1.1], [4, 0]])
    assert record["publisher_result"] == [0, M7, M7]
    assert record["dlmkit_result"] == [M7, M7, 0]
    # The fields the behavioural classes use are as designed.
    assert record["decision"] == "candidate"
    assert record["undecidable"] == "tie at the largest logit"
    # The criterion judges what differs in the outputs: an order, untied.
    criterion = record["criterion"]
    assert criterion["positions"] == [0, 2]
    assert [r["kind"] for r in criterion["respects"]] == ["topk_order"]
    assert criterion["respects"][0]["tie"] == {"across": False}
    judged = _judge_reveal(record)
    assert judged["verdict"] == "not accepted"
    assert "not a near-tie in topk_order" in _reasons(judged)
    # The mirror: the tie on the sampler's side.
    mirror = _reveal([[2, 0], [1, 1.1], [4, 0]], [[4, 0], [1, 1], [2, 0]])
    assert mirror["criterion"]["positions"] == [0, 2]
    assert _judge_reveal(mirror)["verdict"] == "not accepted"


def test_a_candidate_tie_counts_where_the_revealed_token_differs() -> None:
    # Both reveal position 0, the routine token 0 (a tie with token 1 on its
    # logits), the sampler token 1, three spacings ahead.
    record = _reveal([[1, 1, -5], [0, 0, 0]], [[1, F32_1_3, -5], [0, 0, 0]])
    assert record["publisher_result"] == [0, M7]
    assert record["dlmkit_result"] == [1, M7]
    respects = record["criterion"]["respects"]
    assert [r["kind"] for r in respects] == ["candidate"]
    assert respects[0]["tie"] == {"publisher": True, "dlmkit": False}
    assert record["criterion"]["flip_level"] == "values"
    assert _judge_reveal(record)["verdict"] == "accepted"
    # With the sampler's token ahead by a clear margin, the tie on the
    # routine's side does not suffice.
    clear = _reveal([[1, 1, -5], [0, 0, 0]], [[1, 1.1, -5], [0, 0, 0]])
    assert clear["criterion"]["respects"][0]["tie"] == {
        "publisher": True,
        "dlmkit": False,
    }
    assert _judge_reveal(clear)["verdict"] == "not accepted"
    # The mirror.
    mirror = _reveal([[1, F32_1_3, -5], [0, 0, 0]], [[1, 1, -5], [0, 0, 0]])
    assert mirror["criterion"]["respects"][0]["tie"] == {
        "publisher": False,
        "dlmkit": True,
    }
    assert _judge_reveal(mirror)["verdict"] == "accepted"


def test_a_top_k_tie_counts_only_across_the_selection_boundary() -> None:
    # The routine reveals 0, the sampler 1; they tie on the routine's side
    # and are three spacings apart on the sampler's.
    tied = _reveal([[2.0, 0], [2.0, 0], [0.5, 0]], [[2.0, 0], [F32_2_3, 0], [0.5, 0]])
    respect = tied["criterion"]["respects"][0]
    assert (respect["routine_only"], respect["sampler_only"]) == ([0], [1])
    assert respect["matching"] == [[0, 1]]
    assert _judge_reveal(tied)["verdict"] == "accepted"
    # Apart by a clear margin on the sampler's side: not accepted.
    clear = _reveal([[2.0, 0], [2.0, 0], [0.5, 0]], [[2.0, 0], [2.1, 0], [0.5, 0]])
    assert clear["criterion"]["respects"][0]["matching"] == [[0, 1]]
    assert _judge_reveal(clear)["verdict"] == "not accepted"
    # Position 0 ties only with position 2, whose reveal does not differ:
    # undecidable for the classes, but not a tie for the criterion.
    other = _reveal([[2.0, 0], [1.5, 0], [2.0, 0]], [[1.0, 0], [2.5, 0], [1.5, 0]])
    assert other["undecidable"] == "tie between confidences"
    assert other["criterion"]["respects"][0]["tie"] == {"across": False}
    assert _judge_reveal(other)["verdict"] == "not accepted"


# --- probes: a clear-margin disagreement next to a tie must not pass ----------


def test_probe_candidates_are_judged_per_position() -> None:
    # Both reveal positions 0 and 1 with different tokens; position 0 ties
    # on the routine's side, position 1 has a clear margin on both sides.
    record = _reveal([[1, 1], [4, 0]], [[0, 2], [0, 4]], count=2)
    assert (record["publisher_result"], record["dlmkit_result"]) == ([0, 0], [1, 1])
    respects = record["criterion"]["respects"]
    assert [(r["kind"], r["positions"]) for r in respects] == [
        ("candidate", [0]),
        ("candidate", [1]),
    ]
    assert [any(r["tie"].values()) for r in respects] == [True, False]
    assert _judge_reveal(record)["verdict"] == "not accepted"


def test_probe_a_candidate_tie_must_be_between_the_two_candidates() -> None:
    # The routine's candidate 0 ties with token 1, which neither side
    # chooses; the sampler chooses token 2 with a clear margin.
    record = _reveal([[5, 5, 4.5], [0, 0, 0]], [[4, 3, 4.75], [0, 0, 0]])
    assert (record["publisher_result"][0], record["dlmkit_result"][0]) == (0, 2)
    assert record["criterion"]["respects"][0]["tie"] == {
        "publisher": False,
        "dlmkit": False,
    }
    assert _judge_reveal(record)["verdict"] == "not accepted"


def test_probe_thresholds_are_judged_per_position() -> None:
    # bfloat16, threshold 0.9 (0.8984375): position 0 kept by both; the
    # routine also keeps 1 (0.90234375, one spacing above) and 2 (0.98046875),
    # the sampler drops 1 (0.88671875) and 2 (0.890625, two spacings below).
    # Position 3, revealed by neither, has candidates that differ and tie on
    # the routine's side, so the decision is undecidable for the classes.
    record = _reveal(
        [[5.15625, 0], [2.21875, 0], [3.84375, 0], [-3, -3]],
        [[5.15625, 0], [2.0625, 0], [2.09375, 0], [-3, -2.875]],
        count=4,
        threshold=0.9,
        dtype=BF16,
    )
    assert record["publisher_result"] == [0, 0, 0, M7]
    assert record["dlmkit_result"] == [0, M7, M7, M7]
    assert record["undecidable"] == "tie at the largest logit"
    respects = record["criterion"]["respects"]
    assert [(r["kind"], r["positions"]) for r in respects] == [
        ("threshold", [1]),
        ("threshold", [2]),
    ]
    assert [any(r["tie"].values()) for r in respects] == [True, False]
    judged = _judge_reveal(record, 0.9, BF16)
    assert judged["verdict"] == "not accepted"
    assert "not a near-tie in threshold" in _reasons(judged)


def test_probe_a_tie_on_one_side_of_the_boundary_is_not_a_tie() -> None:
    # The routine reveals 0 and 1 (tied with each other), the sampler 2 and
    # 3: no tie across the boundary.
    record = _reveal(
        [[4, 0], [4, 0], [2, 0], [1, 0]], [[2, 0], [1, 0], [4, 0], [3, 0]], count=2
    )
    assert record["publisher_result"] == [0, 0, M7, M7]
    assert record["dlmkit_result"] == [M7, M7, 0, 0]
    respect = record["criterion"]["respects"][0]
    assert (respect["routine_only"], respect["sampler_only"]) == ([0, 1], [2, 3])
    assert respect["matching"] is None
    assert _judge_reveal(record)["verdict"] == "not accepted"


def test_probe_every_position_across_the_boundary_must_be_matched() -> None:
    # The routine reveals 1 and 0 (0 tied with 2 on its side), the sampler
    # 2 and 3: 0 matches 2, but 1 matches nothing.
    record = _reveal(
        [[4, 0], [4.5, 0], [4, 0], [1, 0]], [[1, 0], [0.5, 0], [4, 0], [3, 0]], count=2
    )
    # Which of the tied 0 and 2 the routine's top-k takes is its own; either
    # way one position across the boundary is left without a tied partner.
    assert record["dlmkit_result"] == [M7, M7, 0, 0]
    assert record["publisher_result"] in ([0, 0, M7, M7], [M7, 0, 0, M7])
    respect = record["criterion"]["respects"][0]
    assert len(respect["routine_only"]) == len(respect["sampler_only"])
    assert respect["matching"] is None
    assert _judge_reveal(record)["verdict"] == "not accepted"


def test_probe_groups_of_unequal_size_are_not_a_tie() -> None:
    # A threshold, and orders that differ: the routine reveals 0 and 1, the
    # sampler 1 only; 0 ties with 1 on the routine's side, but 1 is revealed
    # by both, and nothing is revealed by the sampler alone.
    record = _reveal(
        [[2.0, 0], [2.0, 0], [-3, 0]],
        [[0.1, 0], [3.0, 0], [-3, 0]],
        count=3,
        threshold=0.6,
    )
    respect = record["criterion"]["respects"][-1]
    assert respect["kind"] == "topk_order"
    assert (respect["routine_only"], respect["sampler_only"]) == ([0], [])
    assert respect["matching"] is None
    assert _judge_reveal(record, 0.6)["verdict"] == "not accepted"


def test_probe_a_seed_tie_must_be_between_the_two_tokens_chosen() -> None:
    publisher = torch.tensor([5.0, 5.0, 4.5])
    dlmkit = torch.tensor([4.0, 3.0, 4.75])
    record = compare.explain_seed(publisher, dlmkit, OPERATIONS)
    assert (record["publisher_result"], record["dlmkit_result"]) == (0, 2)
    # Undecidable for the classes (the routine's two largest tie) ...
    assert record["undecidable"] == "tie at the largest logit"
    # ... but not a tie between the tokens chosen.
    assert record["tie"] == {"publisher": False, "dlmkit": False}
    explained = {"dlmkit_consistent": True, **record}
    judged = _verdict(_form("unexplained", (_differing(0, explained),), 1))
    assert judged["verdict"] == "not accepted"


@pytest.mark.parametrize(
    ("dtype", "steps", "accepted"),
    [
        (BF16, 1, True),
        (BF16, 2, False),
        (torch.float32, 1, True),
        (torch.float32, 2, False),
    ],
)
def test_a_threshold_comparison_is_a_tie_within_one_spacing(
    dtype: torch.dtype, steps: int, accepted: bool
) -> None:
    # Recorded before the outputs-based record existed: read from the
    # confidences at the positions whose output differs.
    bound = compare.threshold_in_dtype(0.9, dtype)
    step = compare.spacing(bound, dtype)
    confidence = bound + steps * step
    assert float(torch.tensor(confidence, dtype=dtype)) == confidence
    legacy = {
        "decision": "threshold",
        "undecidable": "tie between confidences",
        "flip_level": "positions",
        "dlmkit_consistent": True,
        "positions": [1],
        "publisher_result": [5, 6],
        "dlmkit_result": [5, 7],
        "publisher_confidences": [confidence],
        "dlmkit_confidences": [bound - 3 * step],
    }
    setting = cases.Setting(block_length=2, threshold=0.9)
    form = _form("unexplained", (_differing(0, legacy),), 1)
    verdict = compare.judge_form(form, setting, dtype)["verdict"]
    assert (verdict == "accepted") is accepted


def test_a_bfloat16_threshold_decision_is_judged_in_the_dtype() -> None:
    # Confidences 0.90234375 (one bfloat16 spacing above 0.9 in bfloat16)
    # and 0.88671875 at position 1, candidate 0 on both sides.
    record = _reveal(
        [[9.0, 0.0], [2.21875, 0.0]],
        [[9.0, 0.0], [2.0625, 0.0]],
        count=2,
        threshold=0.9,
        dtype=BF16,
    )
    assert record["decision"] == "threshold"
    assert record["margins"]["publisher_threshold"] == [0.00390625]
    assert record["margins"]["dlmkit_threshold"] == [-0.01171875]
    criterion = record["criterion"]
    assert (criterion["threshold_in_dtype"], criterion["spacing"]) == (
        0.8984375,
        2.0**-8,
    )
    assert criterion["respects"][0]["kind"] == "threshold"
    assert criterion["respects"][0]["tie"] == {"publisher": True, "dlmkit": False}


def test_every_differing_decision_gets_an_explanation_record() -> None:
    # Two seed calls of blocks of one position, both differing between the
    # routine's and the sampler's teacher-forced logits.
    calls = [Call("prompt", (1, 2, 3), 0), Call("commit", (1, 2, 3, 4), 3)]
    calls.append(Call("commit", (1, 2, 3, 4, 5), 4))
    publisher = [_logits({4: 2.0, 6: 1.0})[None], _logits({5: 2.0, 6: 1.0})[None]]
    publisher.append(_logits({1: 1.0})[None])
    dlmkit = [_logits({4: 1.0, 6: 2.0})[None], _logits({5: 1.0, 6: 1.5})[None]]
    dlmkit.append(_logits({1: 1.0})[None])
    setting = cases.Setting(block_length=1, threshold=None)
    records, first = compare.decisions(
        publisher, dlmkit, calls, setting, MASK, OPERATIONS, {2}, own_logits=[dlmkit[0]]
    )
    assert first is not None and first["call"] == 0
    explained = [r for r in records if r["differs"]]
    assert [r["call"] for r in explained] == [0, 1]
    assert explained[0]["explanation"]["dlmkit_consistent"] is True
    assert explained[1]["explanation"]["dlmkit_consistent"] is None


def test_the_sampler_checks_cover_its_whole_run_after_parting_too() -> None:
    # The sampler's own run: a prompt call, then two causal calls of blocks
    # of one position; its logits and the seeds its states show.
    calls = [
        Call("prompt", (1, 2, 3), 0),
        Call("commit", (1, 2, 3, 6), 3),
        Call("commit", (1, 2, 3, 6, 5), 4),
    ]
    logits = [
        _logits({6: 2.0})[None],
        _logits({5: 2.0})[None],
        _logits({4: 2.0})[None],
    ]
    setting = cases.Setting(block_length=1, threshold=None)
    output = [1, 2, 3, 6, 5, 4]
    checks = compare.sampler_checks(calls, logits, output, setting, MASK, OPERATIONS)
    assert [c["consistent"] for c in checks] == [True, True, True]
    # At its second call, the state shows a seed its logits do not give
    # (whether or not that call paired with the routine's).
    wrong = [*calls[:2], Call("commit", (1, 2, 3, 6, 9), 4)]
    checks = compare.sampler_checks(wrong, logits, output, setting, MASK, OPERATIONS)
    assert [c["consistent"] for c in checks] == [True, False, True]
    # A seed past the output shows nothing.
    checks = compare.sampler_checks(
        calls, logits, output[:5], setting, MASK, OPERATIONS
    )
    assert [c["consistent"] for c in checks] == [True, True, None]


def test_the_sampler_decision_is_read_from_its_next_state() -> None:
    calls = [Call("prompt", (1, 2, 3), 0), Call("block", (1, 2, 3, 4, 7), 3)]
    calls.append(Call("commit", (1, 2, 3, 4, 9), 3))
    output = [1, 2, 3, 4, 9, 11]
    assert compare.sampler_decision(calls, 0, output, False) == [4]
    assert compare.sampler_decision(calls, 1, output, True) == [4, 9]
    assert compare.sampler_decision(calls, 2, output, False) == [11]
    assert compare.sampler_decision(calls, 2, output[:5], False) is None


def _secondary() -> dict[str, Any]:
    """A matching form at a positive temperature: the sampler's checks
    record its decisions, no replayed operation."""
    checks = []
    for i in range(4):
        check = _own(i)
        check.update(operation=None, consistent=None)
        checks.append(check)
    return _form("match", sampler=tuple(checks))


def _comparison(forms: dict[str, dict[str, Any]], set_name: str) -> dict[str, Any]:
    case_set = cases.SETS[set_name]
    runs = []
    for run in case_set.runs:
        primary = cases.setting_of(run).primary
        found = forms.get(run.name) or {
            "cached": _form("match") if primary else _secondary(),
            "uncached": _form("match") if primary else _secondary(),
        }
        runs.append({"name": run.name, "ending": "eos_reveal", "forms": found})
    return {"set": set_name, "dtype": "bfloat16", "runs": runs}


def test_the_set_passes_only_if_every_primary_form_is_accepted() -> None:
    comparison = _comparison({}, "gpu-confirmation")
    judged = compare.judge_set(comparison)
    assert (judged["verdict"], judged["reasons"]) == ("pass", [])
    assert judged["criterion"] == cases.GPU_CONFIRMATION_CRITERION
    assert judged["tokens_equal"] == {"cached": 11, "uncached": 11}
    assert judged["required_cases"]["reaches_last_block"] == []
    runs = cases.SETS["gpu-confirmation"].runs
    primary = next(r.name for r in runs if r.setting == "card")
    secondary = next(r.name for r in runs if r.setting == "card_t05")
    failing = _form(
        "unexplained", (_differing(0, _explanation("seed", None, None)),), 1
    )
    different = _secondary()
    different["behaviour"]["classification"] = "unexplained"
    different["decisions"][0] = _differing(0, _explanation("seed", None, None))
    sampled = _comparison(
        {secondary: {"cached": different, "uncached": different}}, "gpu-confirmation"
    )
    assert compare.judge_set(sampled)["verdict"] == "pass"
    one = _comparison(
        {primary: {"cached": _form("match"), "uncached": failing}}, "gpu-confirmation"
    )
    assert compare.judge_set(one)["verdict"] == "fail"
    missing = _form("unexplained", (_differing(0, None),), 1)
    forms = {primary: {"cached": missing, "uncached": failing}}
    judged = compare.judge_set(_comparison(forms, "gpu-confirmation"))
    assert judged["verdict"] == "fail"
    text = " | ".join(judged["reasons"])
    assert "unevaluable: call 0" in text and "does not flip" in text
    forms = {primary: {"cached": missing, "uncached": _form("match")}}
    judged = compare.judge_set(_comparison(forms, "gpu-confirmation"))
    assert judged["verdict"] == "fail"
    exploratory = next(
        r.name for r in cases.SETS["gpu-exploratory"].runs if r.setting == "card"
    )
    forms = {exploratory: {"cached": missing, "uncached": _form("match")}}
    assert compare.judge_set(_comparison(forms, "gpu-exploratory"))["verdict"] == (
        "unevaluable"
    )


def test_a_record_without_exactly_the_fixed_runs_fails() -> None:
    complete = _comparison({}, "gpu-confirmation")
    cases_ = {
        "a primary run missing": complete["runs"][1:],
        "no runs": [],
        "an extra run": [
            *complete["runs"],
            {**complete["runs"][0], "name": "x-card-1"},
        ],
        "a duplicate": [*complete["runs"], complete["runs"][0]],
        "a form missing": [
            {**complete["runs"][0], "forms": {"cached": _form("match")}},
            *complete["runs"][1:],
        ],
    }
    for label, runs in cases_.items():
        judged = compare.judge_set({**complete, "runs": runs})
        assert judged["verdict"] == "fail", label
        assert judged["reasons"][0].startswith("unevaluable: "), label
    several = [*complete["runs"][2:], complete["runs"][2], {"name": "x-card-1"}]
    judged = compare.judge_set({**complete, "runs": several})
    text = " | ".join(judged["reasons"])
    for defect in ("more than once", "missing runs", "not the set's", "not both forms"):
        assert defect in text, defect


def test_an_incomplete_record_still_reports_the_forms_it_holds() -> None:
    complete = _comparison({}, "gpu-confirmation")
    runs = cases.SETS["gpu-confirmation"].runs
    primary = next(r.name for r in runs if r.setting == "card")
    secondary = next(r.name for r in runs if r.setting == "card_t05")
    failing = _form(
        "unexplained", (_differing(0, _explanation("seed", None, None)),), 1
    )
    kept = [
        {**run, "forms": {"cached": _form("match"), "uncached": failing}}
        if run["name"] == primary
        else run
        for run in complete["runs"]
        if run["name"] != secondary
    ]
    judged = compare.judge_set({**complete, "runs": kept})
    assert judged["verdict"] == "fail"
    text = " | ".join(judged["reasons"])
    assert f"missing runs: ['{secondary}']" in text
    assert (
        f"{primary} uncached: call 0: the measured difference does not flip it" in text
    )


def test_each_occurrence_of_a_repeated_run_is_judged() -> None:
    complete = _comparison({}, "gpu-confirmation")
    first = complete["runs"][0]
    failing = _form(
        "unexplained", (_differing(0, _explanation("seed", None, None)),), 1
    )
    again = {**first, "forms": {"cached": _form("match"), "uncached": failing}}
    judged = compare.judge_set({**complete, "runs": [*complete["runs"], again]})
    assert judged["verdict"] == "fail"
    text = " | ".join(judged["reasons"])
    assert "recorded more than once" in text
    assert f"{first['name']}#2 uncached: call 0: the measured difference" in text


def test_a_shortened_span_list_or_no_runs_is_unevaluable_not_an_error() -> None:
    form = _form("match")
    form["dlmkit_call_spans"] = form["dlmkit_call_spans"][:2]
    judged = _verdict(form)
    assert judged["verdict"] == "unevaluable"
    assert "2 spans for 4 calls" in _reasons(judged)
    empty = compare.judge_set({"set": "gpu-confirmation", "dtype": "bfloat16"})
    assert empty["verdict"] == "fail"
    text = " | ".join(empty["reasons"])
    assert "no list of runs" in text and "missing runs" in text
    assert "the judgement raised" not in text


def _accepted_comparison() -> dict[str, Any]:
    """A well-formed record of the confirmation set that passes: every
    form a match, but one primary form whose one differing decision is a
    tie (so the judgement reads an explanation too)."""
    runs = cases.SETS["gpu-confirmation"].runs
    primary = next(r.name for r in runs if r.setting == "card")
    tie = _explanation("seed", "tie at the largest logit", "values", tie=(True, False))
    tied = _form("unexplained", (_same(0), _differing(1, tie)), 2)
    comparison = _comparison(
        {primary: {"cached": tied, "uncached": _form("match")}}, "gpu-confirmation"
    )
    assert compare.judge_set(comparison)["verdict"] == "pass"
    return comparison


# Fields under ``runs`` that the judgement reports or does not read, so that
# changing them may leave the verdict a pass; and fields where ``None`` is a
# legitimate value that may also leave it one.
REPORTED_OR_UNREAD = {
    "reason",  # behaviour's reason: reported (out of scope) only
    "skipped",  # the producer's flag: never trusted, recomputed
    "pairs",
    "publisher_only",
    "bitwise_equal",  # pairing: reported only
    "unobservable",  # why a decision does not show: reported only
    "flip_reproduced",  # derived from flip_level, which is read
}
NONE_IS_VALID = {"undecidable", "dlmkit_consistent", "first_difference", "diverged_at"}


def _paths(value: Any, path: tuple = ()) -> list[tuple]:
    found = [path]
    if isinstance(value, dict):
        for key, item in value.items():
            found += _paths(item, (*path, key))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found += _paths(item, (*path, index))
    return found


def _wrong(value: Any) -> Any:
    if isinstance(value, dict):
        return [1]
    if isinstance(value, list):
        return {"x": 1}
    if isinstance(value, str):
        return 7
    return "x"


def _confused(value: Any, rng: Any) -> Any:
    """A value of a type easily taken for the original's: a boolean for 0
    or 1, a float or a string of the same number, an integer for a
    boolean, a list holding a mapping."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        options = [float(value), str(value)]
        if value in (0, 1):
            options.append(bool(value))
        return rng.choice(options)
    if isinstance(value, float):
        return str(value)
    if isinstance(value, dict):
        return [value]
    return _wrong(value)


def _mutate(original: dict[str, Any], rng: Any) -> tuple[dict, tuple, str]:
    import copy

    paths = [p for p in _paths(original["runs"]) if p]
    mutated = copy.deepcopy(original)
    path = rng.choice(paths)
    parent: Any = mutated["runs"]
    for key in path[:-1]:
        parent = parent[key]
    key = path[-1]
    value = parent[key]
    operations = ["none", "wrong", "confused"]
    if isinstance(parent, dict):
        operations.append("delete")
    if isinstance(value, list):
        operations += ["truncate", "extend"]
    if isinstance(value, str):
        operations.append("bogus")
    operation = rng.choice(operations)
    if operation == "none":
        parent[key] = None
    elif operation == "wrong":
        parent[key] = _wrong(value)
    elif operation == "confused":
        parent[key] = _confused(value, rng)
    elif operation == "delete":
        del parent[key]
    elif operation == "truncate":
        parent[key] = value[:-1]
    elif operation == "extend":
        parent[key] = [*value, None]
    else:
        parent[key] = "bogus"
    return mutated, path, operation


def _legacy_comparison() -> dict[str, Any]:
    """An exploratory-shaped record (no verdict) that the judgement accepts
    through the first-difference fallback: one primary form whose differing
    decision carries no explanation of its own, its first difference does."""
    runs = cases.SETS["gpu-exploratory"].runs
    primary = next(r.name for r in runs if r.setting == "card")
    tie = _explanation("seed", "tie at the largest logit", "values", tie=(True, False))
    entry = _differing(1, tie)
    del entry["explanation"]
    tied = _form("unexplained", (_same(0), entry), 2)
    tied["first_difference"] = {"call": 1, "consistent": True, **tie}
    comparison = _comparison(
        {primary: {"cached": tied, "uncached": _form("match")}}, "gpu-exploratory"
    )
    assert compare.judge_set(comparison)["verdict"] == "pass"
    return comparison


def _assert_never_passes_malformed(original: dict[str, Any], seed: int) -> None:
    import random

    rng = random.Random(seed)
    passed = []
    for _ in range(400):
        mutated, path, operation = _mutate(original, rng)
        if mutated == original:
            continue
        judged = compare.judge_set(mutated)
        assert isinstance(judged["reasons"], list)
        assert not any("the judgement raised" in r for r in judged["reasons"]), (
            path,
            operation,
            judged["reasons"],
        )
        if judged["verdict"] == "pass":
            names = [k for k in path if isinstance(k, str)]
            allowed = (
                any(n in REPORTED_OR_UNREAD for n in names)
                or (operation == "none" and names and names[-1] in NONE_IS_VALID)
                # A seed's tie flag is recomputed from its recorded values,
                # and only cross-checked when present.
                or (
                    operation == "delete"
                    and names[-1:] == ["tie"]
                    and len(names) >= 2
                    and names[-2] in ("explanation", "first_difference")
                )
            )
            assert allowed, (path, operation)
            passed.append((path, operation))
        else:
            assert judged["reasons"], (path, operation)
    assert passed


def test_a_malformed_record_never_raises_and_never_passes() -> None:
    _assert_never_passes_malformed(_accepted_comparison(), 1234)


def test_a_malformed_legacy_record_never_passes_either() -> None:
    _assert_never_passes_malformed(_legacy_comparison(), 4321)


def test_a_mutation_elsewhere_never_hides_a_well_formed_failure() -> None:
    import random

    runs = cases.SETS["gpu-confirmation"].runs
    primary = next(r.name for r in runs if r.setting == "card")
    index = next(i for i, r in enumerate(runs) if r.name == primary)
    failing = _explanation("seed", None, None)
    tie = _explanation("seed", "tie at the largest logit", "values", tie=(True, False))
    form = _form("unexplained", (_differing(1, failing), _differing(2, tie)), 1)
    original = _comparison(
        {primary: {"cached": form, "uncached": _form("match")}}, "gpu-confirmation"
    )
    where = (index, "forms", "cached", "decisions", 1)
    reason = f"{primary} cached: call 1: the measured difference does not flip it"
    assert reason in compare.judge_set(original)["reasons"]
    rng = random.Random(99)
    checked = 0
    for _ in range(400):
        mutated, path, operation = _mutate(original, rng)
        # Mutations of the failing entry itself, of what holds it, or of the
        # run's name (without which the run's setting is unknown) may remove
        # it; any other must leave its failure reported.
        if (
            path[: len(where)] == where
            or where[: len(path)] == path
            or path == (index, "name")
        ):
            continue
        judged = compare.judge_set(mutated)
        assert judged["verdict"] == "fail", (path, operation)
        assert reason in judged["reasons"], (path, operation, judged["reasons"])
        checked += 1
    assert checked > 100


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_a_seed_is_accepted_exactly_within_the_two_sided_bounds(
    dtype: torch.dtype,
) -> None:
    import random

    rng = random.Random(7)
    seen = set()
    for _ in range(400):
        sides = {}
        for side in ("publisher", "dlmkit"):
            magnitude = rng.choice([0.75, 1.0, 3.0, 21.25, 40.0, 900.0])
            first = float(torch.tensor(magnitude * rng.uniform(0.5, 2), dtype=dtype))
            steps = rng.choice([0, 1, 2, 3, 4, 5, 50])
            second = float(
                torch.tensor(first - steps * compare.spacing(first, dtype), dtype=dtype)
            )
            # The side's own token ahead (or tied, the routine's coming first).
            sides[side] = [first, second] if side == "publisher" else [second, first]
        explanation = _explanation("seed", None, "values")
        explanation.update(
            publisher_values=sides["publisher"], dlmkit_values=sides["dlmkit"]
        )
        del explanation["tie"]
        judged = compare.judge_form(
            _form("unexplained", (_same(0), _differing(1, explanation)), 2),
            PRIMARY,
            dtype,
            "eos_reveal",
        )
        # In spacings at the larger magnitude of the two values, inclusive.
        margins = [
            abs(a - b) / compare.spacing(max(abs(a), abs(b)), dtype)
            for a, b in sides.values()
        ]
        expected = min(margins) <= 1 and max(margins) <= 4
        seen.add(expected)
        assert (judged["verdict"] == "accepted") == expected, (sides, judged)
    assert seen == {True, False}


def test_a_differing_decision_without_its_own_explanation_is_unevaluable() -> None:
    # A confirmation record: no fallback to the first difference, even one
    # whose call is the boolean True (equal to 1 in Python).
    tie = _explanation("seed", None, "values", tie=(True, False))
    entry = _differing(1, tie)
    del entry["explanation"]
    form = _form("unexplained", (_same(0), entry), 2)
    for call in (1, True):
        form["first_difference"] = {"call": call, "consistent": True, **tie}
        judged = _verdict(form)
        assert judged["verdict"] == "unevaluable", call
        assert "call 1: no explanation of this decision is recorded" in _reasons(judged)
    # A record without a verdict may still be read through its first
    # difference, but only one whose call is that integer.
    form["first_difference"] = {"call": 1, "consistent": True, **tie}
    legacy = compare.judge_form(form, PRIMARY, BF16, "eos_reveal", legacy=True)
    assert legacy["verdict"] == "accepted"
    form["first_difference"] = {"call": True, "consistent": True, **tie}
    legacy = compare.judge_form(form, PRIMARY, BF16, "eos_reveal", legacy=True)
    assert legacy["verdict"] == "unevaluable"
    assert "first_difference.call" in " | ".join(legacy["reasons"])


def test_one_malformed_decision_does_not_hide_a_failing_one() -> None:
    failing = _differing(2, _explanation("seed", None, None))
    broken = _same(1)
    broken["consistent"] = "yes"
    judged = _verdict(_form("unexplained", (_same(0), broken, failing), 2))
    text = _reasons(judged)
    assert judged["verdict"] == "not accepted"
    assert "call 2: the measured difference does not flip it" in text
    assert "decisions[1].consistent" in text


def test_an_out_of_scope_reason_is_read_guarded() -> None:
    form = _form("out of scope", (_same(0),))
    del form["behaviour"]["reason"]
    text = _reasons(_verdict(form))
    assert "out of scope: None" not in text
    assert "behaviour lacks 'reason'" in text
    form["behaviour"]["reason"] = "the sampler's output holds a mask before its EOS"
    assert "out of scope: the sampler's output" in _reasons(_verdict(form))
    form["behaviour"]["reason"] = "anything else"
    assert "behaviour.reason" in _reasons(_verdict(form))


def test_the_last_resort_keeps_the_runs_judged_before_the_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    comparison = _comparison({}, "gpu-confirmation")
    original = compare.judge_form
    calls = {"n": 0}

    def flaky(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == 5:
            raise ZeroDivisionError("a bug in the judge")
        return original(*args, **kwargs)

    monkeypatch.setattr(compare, "judge_form", flaky)
    judged = compare.judge_set(comparison)
    assert judged["verdict"] == "fail"
    assert "the judgement raised ZeroDivisionError" in " | ".join(judged["reasons"])
    assert len(judged["runs"]) >= 2


def test_the_differing_positions_are_derived_from_the_recorded_outputs() -> None:
    # Position 0 ties on the routine's side, position 1 has a clear margin.
    record = _reveal([[1, 1], [4, 0]], [[0, 2], [0, 4]], count=2)
    assert _judge_reveal(record)["verdict"] == "not accepted"
    # Dropping the clear position from the recorded positions and respects
    # does not hide it: the outputs still differ there.
    edited = copy.deepcopy(record)
    edited["criterion"]["positions"] = [0]
    edited["criterion"]["respects"] = edited["criterion"]["respects"][:1]
    judged = _judge_reveal(edited)
    assert judged["verdict"] == "unevaluable"
    assert "positions" in _reasons(judged)


def test_a_seed_tie_flag_is_recomputed_from_the_recorded_values() -> None:
    record = compare.explain_seed(
        torch.tensor([5.0, 4.5, 0.0]), torch.tensor([4.5, 5.0, 0.0]), OPERATIONS
    )
    explained = {"dlmkit_consistent": True, **record}
    explained["undecidable"] = "tie at the largest logit"
    form = _form("unexplained", (_differing(0, explained),), 1)
    assert _verdict(form)["verdict"] == "not accepted"
    explained["tie"] = {"publisher": True, "dlmkit": False}
    judged = _verdict(_form("unexplained", (_differing(0, explained),), 1))
    assert judged["verdict"] == "unevaluable"
    assert "tie" in _reasons(judged)


def test_a_candidate_tie_is_recomputed_from_the_recorded_logits() -> None:
    record = _reveal([[1, 1, -5], [0, 0, 0]], [[1, F32_1_3, -5], [0, 0, 0]])
    assert _judge_reveal(record)["verdict"] == "accepted"
    edited = copy.deepcopy(record)
    edited["publisher_logits"][0] = [4.0, 1.0]
    judged = _judge_reveal(edited)
    assert judged["verdict"] == "unevaluable"
    assert "tie" in _reasons(judged)


def test_a_respect_kind_is_derived_not_read() -> None:
    record = _reveal([[1, 1, -5], [0, 0, 0]], [[1, 1.1, -5], [0, 0, 0]])
    for kind in ("seed", "threshold", "topk_order"):
        edited = copy.deepcopy(record)
        edited["criterion"]["respects"][0]["kind"] = kind
        judged = _judge_reveal(edited)
        assert judged["verdict"] == "unevaluable", kind
    # An order respect recorded as a threshold one in a setting without one.
    order = _reveal([[2.0, 0], [2.0, 0], [0.5, 0]], [[2.0, 0], [2.1, 0], [0.5, 0]])
    edited = copy.deepcopy(order)
    edited["criterion"]["respects"][0]["kind"] = "threshold"
    assert _judge_reveal(edited)["verdict"] == "unevaluable"


def test_a_top_k_matching_is_recomputed_from_the_recorded_confidences() -> None:
    record = _reveal([[2.0, 0], [2.0, 0], [0.5, 0]], [[2.0, 0], [F32_2_3, 0], [0.5, 0]])
    assert _judge_reveal(record)["verdict"] == "accepted"
    edited = copy.deepcopy(record)
    masked = edited["criterion"]["masked"]
    edited["criterion"]["confidences"]["publisher"][masked.index(1)] = 0.5
    judged = _judge_reveal(edited)
    assert judged["verdict"] != "accepted"


def test_the_gpu_criterion_is_carried_by_the_confirmation_set_only() -> None:
    assert [n for n, s in cases.SETS.items() if s.gpu_criterion] == ["gpu-confirmation"]
    text = cases.GPU_CONFIRMATION_CRITERION
    assert text and "pass only if" in text
    for phrase in (
        "out of scope",
        "at the first call",
        "routine's logits gives the routine's decision",
        "never counts",
        "only by this rule",
        "inclusive",
        "next state",
        "own logits of that call",
        "independently of any pairing",
        "exactly the set's fixed runs",
        "every defect is reported",
        "never taken from a flag",
        "unevaluable form makes",
        "revealed output differs",
        "within one spacing on at least one side and within four spacings on the other",
        "max(|x|, |y|)",
        "within one spacing on neither side",
        "above four on the other",
        "four is that plus one",
        "do not bound how far the two sides' values are from each other",
        "the token the routine's logits rank first",
        "not between each side's own decision confidence",
        "recorded as a failure",
        "across the selection boundary",
        "matched one to one",
        "the two tokens chosen",
        "not only at the positions that differ",
    ):
        assert phrase in text, phrase
    assert "malformed in shape" in text and "each occurrence" in text
    for phrase in (
        "does not show",
        "after seeing",
        "disjoint",
        "no third outcome",
        "only as far as the run's output shows it",
        "recomputes from the recorded values what the record allows",
        "a pass is not a statement about their size",
        "the token the routine's logits rank first",
        "not between each side's own decision confidence",
    ):
        assert phrase in cases.GPU_CONFIRMATION_REPORTING, phrase
    guard.check_confirmation_order(
        "gpu-confirmation",
        cases.GPU_CONFIRMATION_CRITERION,
        guard.record_paths(guard.HERE / "references", "gpu-exploratory"),
    )


# --- the guards before a fixed set -----------------------------------------------

guard = compare.guard
GIT_IDENTITY = {
    "GIT_AUTHOR_NAME": "test",
    "GIT_AUTHOR_EMAIL": "test@example.invalid",
    "GIT_COMMITTER_NAME": "test",
    "GIT_COMMITTER_EMAIL": "test@example.invalid",
}
CASES_TEMPLATE = """PROMPT = 1
CPU_COMMIT: str | None = None
CPU_2_COMMIT: str | None = None
GPU_EXPLORATORY_COMMIT: str | None = None
GPU_CONFIRMATION_COMMIT: str | None = None
GPU_CONFIRMATION_CRITERION: str | None = None
"""


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, **GIT_IDENTITY},
    ).stdout.strip()


def _assign(root: Path, name: str, value: str) -> None:
    """Set ``name`` in the throwaway cases file, over several lines for the
    criterion as a formatter would wrap a long string."""
    path = root / "cases.py"
    lines = path.read_text().splitlines()
    index = next(i for i, line in enumerate(lines) if line.startswith(name))
    end = index + 1
    while end < len(lines) and lines[end].startswith((" ", ")")):
        end += 1
    lines[index:end] = [f"{name}: str | None = {value}"]
    path.write_text("\n".join(lines) + "\n")


def _commit(root: Path, message: str) -> str:
    _git(root, "commit", "-q", "-am", message)
    return _git(root, "rev-parse", "HEAD")


@pytest.fixture
def repository(tmp_path: Path) -> Path:
    """A throwaway repository with a cases file and a tool."""
    root = tmp_path / "repository"
    root.mkdir()
    _git(root, "init", "-q")
    (root / "cases.py").write_text(CASES_TEMPLATE)
    (root / "tool.py").write_text("TOOL = 1\n")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "cases")
    return root


@pytest.fixture
def pinned_repository(repository: Path) -> tuple[Path, str]:
    """The repository with the CPU set pinned at its first commit."""
    pinned = _git(repository, "rev-parse", "HEAD")
    _assign(repository, "CPU_COMMIT", f'"{pinned}"')
    _commit(repository, "pin cpu")
    return repository, pinned


def _check(root: Path, pinned: str | None, running: str = "cpu") -> None:
    guard.check_pinned(pinned, running, root, ("cases.py", "tool.py"), "cases.py")


def test_the_pins_are_the_only_change_allowed(
    pinned_repository: tuple[Path, str],
) -> None:
    root, pinned = pinned_repository
    _check(root, pinned)
    with pytest.raises(guard.Refused, match="not set"):
        _check(root, None)


def test_each_set_keeps_its_records_through_the_whole_sequence(
    repository: Path,
) -> None:
    root = repository
    # Pin the CPU set: its records are valid.
    cpu = _git(root, "rev-parse", "HEAD")
    _assign(root, "CPU_COMMIT", f'"{cpu}"')
    _commit(root, "pin cpu")
    _check(root, cpu, "cpu")
    # The library may move between sets; pin and run the second CPU set.
    (root / "library.py").write_text("LIBRARY = 2\n")
    _git(root, "add", "library.py")
    second = _commit(root, "library")
    _assign(root, "CPU_2_COMMIT", f'"{second}"')
    _commit(root, "pin cpu-2")
    _check(root, cpu, "cpu")
    _check(root, second, "cpu-2")
    # Pin and run the exploratory set.
    (root / "library.py").write_text("LIBRARY = 3\n")
    exploratory = _commit(root, "library")
    _assign(root, "GPU_EXPLORATORY_COMMIT", f'"{exploratory}"')
    _commit(root, "pin exploratory")
    _check(root, cpu, "cpu")
    _check(root, second, "cpu-2")
    _check(root, exploratory, "gpu-exploratory")
    # Commit the criterion, then pin the confirmation set.
    _assign(root, "GPU_CONFIRMATION_CRITERION", '(\n    "a bound"\n    " in words"\n)')
    confirmation = _commit(root, "criterion")
    _assign(root, "GPU_CONFIRMATION_COMMIT", f'"{confirmation}"')
    _commit(root, "pin confirmation")
    _check(root, cpu, "cpu")
    _check(root, second, "cpu-2")
    _check(root, exploratory, "gpu-exploratory")
    _check(root, confirmation, "gpu-confirmation")
    # The criterion may not change after the confirmation set's pin.
    _assign(root, "GPU_CONFIRMATION_CRITERION", '"another bound"')
    _commit(root, "change the criterion")
    _check(root, cpu, "cpu")
    _check(root, second, "cpu-2")
    _check(root, exploratory, "gpu-exploratory")
    with pytest.raises(guard.Refused, match="cases have changed"):
        _check(root, confirmation, "gpu-confirmation")
    # A change to the definitions invalidates every set.
    path = root / "cases.py"
    path.write_text(path.read_text().replace("PROMPT = 1", "PROMPT = 2"))
    _commit(root, "change a prompt")
    for pinned, running in [
        (cpu, "cpu"),
        (second, "cpu-2"),
        (exploratory, "gpu-exploratory"),
        (confirmation, "gpu-confirmation"),
    ]:
        with pytest.raises(guard.Refused, match="cases have changed"):
            _check(root, pinned, running)


@pytest.mark.parametrize(
    "state", ["unstaged", "staged", "staged_cancelled", "untracked"]
)
def test_uncommitted_cases_or_tooling_are_refused(
    pinned_repository: tuple[Path, str], state: str
) -> None:
    root, pinned = pinned_repository
    if state == "untracked":
        _git(root, "rm", "-q", "--cached", "tool.py")
        _git(root, "commit", "-q", "-m", "untrack")
        with pytest.raises(guard.Refused, match="not committed"):
            _check(root, pinned)
        return
    path = root / "cases.py"
    committed = path.read_text()
    path.write_text(committed.replace("PROMPT = 1", "PROMPT = 2"))
    if state != "unstaged":
        _git(root, "add", "cases.py")
    if state == "staged_cancelled":
        # The working tree is back to HEAD, but the index still differs.
        path.write_text(committed)
    with pytest.raises(guard.Refused, match="not committed"):
        _check(root, pinned)


@pytest.mark.parametrize("name", ["cases.py", "tool.py"])
def test_committed_changes_since_the_pin_are_refused(
    pinned_repository: tuple[Path, str], name: str
) -> None:
    root, pinned = pinned_repository
    path = root / name
    path.write_text(path.read_text().replace("= 1", "= 2"))
    _git(root, "commit", "-q", "-am", "change")
    with pytest.raises(guard.Refused, match="changed since"):
        _check(root, pinned)


def test_a_pin_that_is_not_an_ancestor_is_refused(
    pinned_repository: tuple[Path, str],
) -> None:
    root, _ = pinned_repository
    with pytest.raises(guard.Refused, match="not an ancestor"):
        _check(root, "0" * 40)


def test_adding_a_set_after_a_pin_refuses_the_pinned_set(repository: Path) -> None:
    # A set pinned while the cases file had no line for a later set's pin
    # (as the first CPU set was): adding that set changes more than the
    # pins, so the pinned set can no longer be recorded or compared, while
    # its committed records stay checked by their digest.
    root = repository
    path = root / "cases.py"
    path.write_text(path.read_text().replace("CPU_2_COMMIT: str | None = None\n", ""))
    pinned = _commit(root, "cases without the second set")
    _assign(root, "CPU_COMMIT", f'"{pinned}"')
    _commit(root, "pin cpu")
    path.write_text(
        path.read_text().replace(
            "GPU_EXPLORATORY", "CPU_2_COMMIT: str | None = None\nGPU_EXPLORATORY", 1
        )
    )
    _commit(root, "add the second set")
    # The pin of the later set is assigned at HEAD and not at the pin: the
    # two trees differ in that assignment.
    with pytest.raises(guard.Refused, match="cases have changed since the pin"):
        _check(root, pinned, "cpu")


def test_the_protected_files_are_the_cases_and_the_tooling() -> None:
    names = {Path(name).name for name in guard.PROTECTED}
    assert names == {
        "nemotron_generation_cases.py",
        "nemotron_generation_guard.py",
        "generate_nemotron_generation_references.py",
        "compare_nemotron_generation.py",
        "generate_references.py",
    }
    assert all((guard.ROOT / name).is_file() for name in guard.PROTECTED)
    assert {name: cases.pinned_commit(name) for name in cases.SETS} == {
        "cpu": cases.CPU_COMMIT,
        "cpu-2": cases.CPU_2_COMMIT,
        "gpu-exploratory": cases.GPU_EXPLORATORY_COMMIT,
        "gpu-confirmation": cases.GPU_CONFIRMATION_COMMIT,
        "gpu-confirmation-2": cases.GPU_CONFIRMATION_2_COMMIT,
    }
    assert all(hasattr(cases, name) for name in cases.PIN_NAMES)
    assert set(cases.PIN_NAMES) == {
        "CPU_COMMIT",
        "CPU_2_COMMIT",
        "GPU_EXPLORATORY_COMMIT",
        "GPU_CONFIRMATION_COMMIT",
        "GPU_CONFIRMATION_2_COMMIT",
    }


def test_a_record_of_another_definition_of_the_set_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    digest = guard.set_digest("cpu")
    assert digest == guard.set_digest("cpu")
    assert digest != guard.set_digest("gpu-exploratory")
    guard.check_digest({"set_digest": digest}, "cpu")
    with pytest.raises(guard.Refused, match="another definition"):
        guard.check_digest({"set_digest": "0" * 64}, "cpu")
    monkeypatch.setitem(
        cases.SETTINGS, "card", cases.Setting(block_length=32, threshold=0.8)
    )
    with pytest.raises(guard.Refused, match="another definition"):
        guard.check_digest({"set_digest": digest}, "cpu")


def test_the_confirmation_set_waits_for_the_exploratory_one(tmp_path: Path) -> None:
    exploratory = guard.record_paths(tmp_path, "gpu-exploratory")
    guard.check_confirmation_order("cpu", None, exploratory)
    guard.check_confirmation_order("gpu-exploratory", None, exploratory)
    with pytest.raises(guard.Refused, match="CRITERION"):
        guard.check_confirmation_order("gpu-confirmation", None, exploratory)
    with pytest.raises(guard.Refused, match="CRITERION"):
        guard.check_confirmation_order("gpu-confirmation", "", exploratory)
    with pytest.raises(guard.Refused, match="no records"):
        guard.check_confirmation_order("gpu-confirmation", "a bound", exploratory)
    exploratory[0].write_text("{}")
    with pytest.raises(guard.Refused, match="no records"):
        guard.check_confirmation_order("gpu-confirmation", "a bound", exploratory)
    exploratory[1].write_text("{}")
    guard.check_confirmation_order("gpu-confirmation", "a bound", exploratory)


def test_the_tensors_stay_outside_the_repository_or_ignored(tmp_path: Path) -> None:
    root = tmp_path / "repository"
    root.mkdir()
    _git(root, "init", "-q")
    (root / ".gitignore").write_text("/outputs/\n")
    assert (
        guard.check_tensor_path(tmp_path / "elsewhere", root)
        == (tmp_path / "elsewhere").resolve()
    )
    assert (
        guard.check_tensor_path(root / "outputs" / "tensors", root)
        == (root / "outputs" / "tensors").resolve()
    )
    for refused in (root / "tests" / "references", root / "outputs" / ".." / "x"):
        with pytest.raises(guard.Refused, match="not ignored"):
            guard.check_tensor_path(refused, root)


def test_versions_and_weights_other_than_pinned_are_refused(tmp_path: Path) -> None:
    pinned = {"python": "3.11", "torch": "2.15.0", "transformers": "5.26.0"}
    guard.check_versions(
        {"python": "3.11.17", "torch": "2.15.0+cu132", "transformers": "5.26.0"},
        pinned,
    )
    for package, version in [
        ("python", "3.12.1"),
        ("torch", "2.14.0"),
        ("transformers", "5.0.0"),
    ]:
        found = {"python": "3.11.17", "torch": "2.15.0", "transformers": "5.26.0"}
        with pytest.raises(guard.Refused, match=package):
            guard.check_versions({**found, package: version}, pinned)
    (tmp_path / "model.safetensors").write_bytes(b"weights")
    digest = hashlib.sha256(b"weights").hexdigest()
    assert guard.check_weights(tmp_path, {"model.safetensors": digest}) == {
        "model.safetensors": digest
    }
    with pytest.raises(guard.Refused, match="SHA-256"):
        guard.check_weights(tmp_path, {"model.safetensors": "0" * 64})
    with pytest.raises(guard.Refused, match="safetensors files"):
        guard.check_weights(tmp_path, {"other.safetensors": digest})


# --- what the comparison verifies in the records ---------------------------------


def _summary(tensor: Tensor) -> dict[str, Any]:
    return {
        "dtype": str(tensor.dtype).removeprefix("torch."),
        "shape": list(tensor.shape),
        "sha256": compare.sha256(tensor),
    }


def test_each_tensor_must_be_the_recorded_one(tmp_path: Path) -> None:
    tensors = [torch.randn(1, 3, 5), torch.randn(1, 2, 5)]
    path = tmp_path / "run.safetensors"
    save_file({f"call_{i:04d}": t for i, t in enumerate(tensors)}, str(path))
    run = {"calls": [{"logits": _summary(t)} for t in tensors]}
    loaded = compare.load_tensors(path, run)
    assert all(torch.equal(a, b) for a, b in zip(loaded, tensors, strict=True))
    for change, message in [
        ({"dtype": "bfloat16"}, "recorded"),
        ({"shape": [1, 3, 6]}, "recorded"),
        ({"sha256": "0" * 64}, "does not hash"),
    ]:
        changed = {"calls": [{"logits": {**run["calls"][0]["logits"], **change}}]}
        changed["calls"].append(run["calls"][1])
        with pytest.raises(guard.Refused, match=message):
            compare.load_tensors(path, changed)
    with pytest.raises(guard.Refused, match="tensors for"):
        compare.load_tensors(path, {"calls": run["calls"][:1]})


def _fixed_record(name: str) -> dict[str, Any]:
    return {
        "revision": cases.REVISION,
        "set": name,
        "eos_token_id": cases.EOS_TOKEN_ID,
        "set_digest": guard.set_digest(name),
        "dlmkit_commit": cases.pinned_commit(name),
        "runs": [
            {
                "name": run.name,
                "prompt": run.prompt,
                "setting": run.setting,
                "setting_values": dataclasses.asdict(cases.setting_of(run)),
                "max_new_tokens": run.max_new_tokens,
                "input_ids": list(cases.prompt_of(run).input_ids),
            }
            for run in cases.SETS[name].runs
        ],
    }


@pytest.mark.parametrize(
    "change",
    [
        "revision",
        "set",
        "eos",
        "digest",
        "pin",
        "runs",
        "prompt",
        "setting",
        "new_tokens",
    ],
)
def test_a_record_that_is_not_of_the_fixed_cases_is_refused(change: str) -> None:
    record = _fixed_record("cpu")
    compare.verify_record(record, "cpu")
    run = record["runs"][0]
    if change == "revision":
        record["revision"] = "0" * 40
    elif change == "set":
        record["set"] = "gpu-exploratory"
    elif change == "eos":
        record["eos_token_id"] = 2
    elif change == "digest":
        record["set_digest"] = "0" * 64
    elif change == "pin":
        record["dlmkit_commit"] = "0" * 40
    elif change == "runs":
        record["runs"] = record["runs"][1:]
    elif change == "prompt":
        run["input_ids"] = [*run["input_ids"][:-1], 14]
    elif change == "setting":
        run["setting_values"] = {**run["setting_values"], "threshold": 0.8}
    else:
        run["max_new_tokens"] = 128
    with pytest.raises(guard.Refused):
        compare.verify_record(record, "cpu")


def test_runs_that_part_at_their_first_call_never_match() -> None:
    parted = compare.Pairing(pairs=[], diverged_at=0, publisher_only_expected=False)
    first = compare.divergence_call(parted, 3)
    assert first == compare.PARTED_AT_FIRST_CALL
    assert first is not None
    assert compare.divergence_call(compare.Pairing([], None, [0], False), 0) == (
        compare.PARTED_AT_FIRST_CALL
    )
    assert compare.divergence_call(compare.Pairing([(0, 0)], 1, [], False), 2) == 0
    assert (
        compare.divergence_call(compare.Pairing([(0, 0)], None, [1], True), 1) is None
    )
    # Different first calls, yet the same output tokens and the expected
    # count: not a match, and no decision explains it.
    run = [1, 1, 1, 4, 5, EOS]
    result = _classify(run, 5, run, 4, divergence_call=first)
    assert result["classification"] == "unexplained"
    assert not result["nfe_correspondence"]["available"]
    result = _classify(
        run, 5, run, 4, divergence_call=first, first_difference={**FLIP, "call": 0}
    )
    assert result["classification"] == "unexplained"


@pytest.mark.parametrize(
    ("criterion", "refused"),
    [
        ('(\n    "a bound"\n    " in words"\n)', None),
        ('"a" + str(PROMPT)', "None or a string constant"),
        ("1.5", "None or a string constant"),
    ],
)
def test_the_criterion_must_be_a_plain_literal(
    pinned_repository: tuple[Path, str], criterion: str, refused: str | None
) -> None:
    root, pinned = pinned_repository
    _assign(root, "GPU_CONFIRMATION_CRITERION", criterion)
    _commit(root, "criterion")
    if refused is None:
        _check(root, pinned)
    else:
        with pytest.raises(guard.Refused, match=refused):
            _check(root, pinned)


@pytest.mark.parametrize(
    "extra",
    [
        'GPU_CONFIRMATION_CRITERION = "again"\n',
        'def f() -> None:\n    global CPU_COMMIT\n    CPU_COMMIT = "x"\n',
        "if True:\n    GPU_EXPLORATORY_COMMIT = None\n",
    ],
)
def test_each_permitted_name_is_assigned_once_at_module_level(
    pinned_repository: tuple[Path, str], extra: str
) -> None:
    root, pinned = pinned_repository
    path = root / "cases.py"
    path.write_text(path.read_text() + extra)
    _commit(root, "assign again")
    with pytest.raises(guard.Refused, match="exactly once"):
        _check(root, pinned)


# --- runs split over processes -----------------------------------------------------


def test_a_subset_of_runs_is_selected_in_the_sets_order() -> None:
    names = [run.name for run in cases.SETS["cpu"].runs]
    assert guard.select_runs("cpu", None) == names
    assert guard.select_runs("cpu", f"{names[3]},{names[0]}") == [names[0], names[3]]
    for requested in ("not-a-run", f"{names[0]},not-a-run", ","):
        with pytest.raises(guard.Refused, match="not runs of cpu"):
            guard.select_runs("cpu", requested)


def _environment(pinned: dict[str, str], threads: int | None) -> dict[str, Any]:
    return {
        "python": pinned["python"] + ".17",
        "torch": pinned["torch"] + "+cu132",
        "transformers": pinned["transformers"],
        "threads": threads,
    }


def _common(name: str) -> dict[str, Any]:
    case_set = cases.SETS[name]
    return {
        "set": name,
        "revision": cases.REVISION,
        "set_digest": guard.set_digest(name),
        "device": case_set.device,
        "dtype": case_set.dtype,
        "weights_sha256": dict(cases.WEIGHTS_SHA256),
        "attention_implementation": cases.ATTENTION_IMPLEMENTATION,
    }


def _record_header(name: str = "cpu") -> dict[str, Any]:
    return {
        **_common(name),
        "dlmkit_commit": cases.pinned_commit(name),
        "code_md5": dict(cases.CODE_MD5),
        "eos_token_id": cases.EOS_TOKEN_ID,
        "environment": _environment(
            cases.PUBLISHER_ENVIRONMENT, cases.SETS[name].threads
        ),
    }


def _record_run(run: Any) -> dict[str, Any]:
    return {
        "name": run.name,
        "prompt": run.prompt,
        "setting": run.setting,
        "setting_values": dataclasses.asdict(cases.setting_of(run)),
        "max_new_tokens": run.max_new_tokens,
        "input_ids": list(cases.prompt_of(run).input_ids),
        "output_ids": [1, 2],
    }


def _write_records(
    parts: Path, runs: list[Any], header: dict[str, Any] | None = None
) -> None:
    for run in runs:
        guard.write_part(
            parts, "record", "cpu", header or _record_header(), _record_run(run)
        )


RUNS = list(cases.SETS["cpu"].runs)
NAMES = [run.name for run in RUNS]


def test_finished_runs_are_skipped_and_the_parts_assemble(tmp_path: Path) -> None:
    assert guard.pending_runs(tmp_path, "record", "cpu", NAMES) == NAMES
    # Two processes, each with some runs, in any order.
    _write_records(tmp_path, RUNS[::2][::-1])
    assert guard.pending_runs(tmp_path, "record", "cpu", NAMES) == NAMES[1::2]
    with pytest.raises(guard.Refused, match="without a part"):
        guard.assemble(tmp_path, "record", "cpu")
    _write_records(tmp_path, RUNS[1::2])
    assert guard.pending_runs(tmp_path, "record", "cpu", NAMES) == []
    assert not list(tmp_path.rglob("*" + guard.INCOMPLETE))
    record = guard.assemble(tmp_path, "record", "cpu")
    assert [run["name"] for run in record["runs"]] == NAMES
    assert {key: record[key] for key in _record_header()} == _record_header()
    # The comparison's parts are kept apart from the record's.
    assert guard.pending_runs(tmp_path, "comparison", "cpu", NAMES) == NAMES


def test_a_published_part_is_never_replaced(tmp_path: Path) -> None:
    _write_records(tmp_path, RUNS[:1])
    path = guard.part_path(tmp_path, "record", "cpu", NAMES[0])
    first = path.read_text()
    second = {**_record_run(RUNS[0]), "output_ids": [9, 9]}
    with pytest.raises(guard.Refused, match="never replaced"):
        guard.write_part(tmp_path, "record", "cpu", _record_header(), second)
    assert path.read_text() == first
    assert not list(tmp_path.rglob("*" + guard.INCOMPLETE))
    # The same for any published file, a tensor file included.
    tensor = tmp_path / "tensors" / "run.abc.safetensors"
    guard.publish_new(tensor, lambda temporary: temporary.write_bytes(b"first"))
    with pytest.raises(guard.Refused, match="never replaced"):
        guard.publish_new(tensor, lambda temporary: temporary.write_bytes(b"second"))
    assert tensor.read_bytes() == b"first"


def test_an_interrupted_writer_publishes_nothing(tmp_path: Path) -> None:
    path = guard.part_path(tmp_path, "record", "cpu", NAMES[0])

    def interrupted(temporary: Path) -> None:
        temporary.write_text("{")
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        guard.publish_new(path, interrupted)
    assert not path.exists()
    assert not list(tmp_path.rglob("*" + guard.INCOMPLETE))
    # A temporary file that a killed writer left is not a part.
    (path.parent / f".{path.name}.x{guard.INCOMPLETE}").write_text("{")
    assert guard.pending_runs(tmp_path, "record", "cpu", NAMES) == NAMES


@pytest.mark.parametrize(
    "change",
    [
        "threads",
        "torch",
        "python",
        "weights",
        "code",
        "inputs",
        "pin",
        "digest",
        "kind",
    ],
)
def test_uniformly_wrong_parts_are_refused_on_resume_and_assembly(
    tmp_path: Path, change: str
) -> None:
    header = _record_header()
    runs = [_record_run(run) for run in RUNS]
    if change == "threads":
        header["environment"]["threads"] = 4
    elif change == "torch":
        header["environment"]["torch"] = "2.14.0"
    elif change == "python":
        header["environment"]["python"] = "3.12.1"
    elif change == "weights":
        header["weights_sha256"] = {"model.safetensors": "0" * 64}
    elif change == "code":
        header["code_md5"] = {**header["code_md5"], "modeling_ministral.py": "0"}
    elif change == "inputs":
        for run in runs:
            run["input_ids"] = run["input_ids"][:-1]
    elif change == "pin":
        header["dlmkit_commit"] = "0" * 40
    elif change == "digest":
        header["set_digest"] = "0" * 64
    for run in runs:
        guard.write_part(tmp_path, "record", "cpu", header, run)
    if change == "kind":
        for path in (tmp_path / "record" / "cpu").iterdir():
            part = json.loads(path.read_text())
            path.write_text(json.dumps({**part, "kind": "comparison"}))
    with pytest.raises(guard.Refused, match="does not fit"):
        guard.pending_runs(tmp_path, "record", "cpu", NAMES)
    with pytest.raises(guard.Refused, match="does not fit"):
        guard.assemble(tmp_path, "record", "cpu")


def test_unexpected_files_among_the_parts_are_refused(tmp_path: Path) -> None:
    _write_records(tmp_path, RUNS)
    guard.assemble(tmp_path, "record", "cpu")
    (tmp_path / "record" / "cpu" / "notes.txt").write_text("x")
    with pytest.raises(guard.Refused, match="unexpected files"):
        guard.assemble(tmp_path, "record", "cpu")
    with pytest.raises(guard.Refused, match="unexpected files"):
        guard.pending_runs(tmp_path, "record", "cpu", NAMES)


def _comparison_header(publisher: dict[str, Any]) -> dict[str, Any]:
    return {
        **_common("cpu"),
        "pinned_commit": cases.pinned_commit("cpu"),
        "environment": _environment(cases.DLMKIT_ENVIRONMENT, 1),
        "forms": ["cached", "uncached"],
        "publisher_record_sha256": guard.digest_of(publisher),
    }


def _write_comparisons(parts: Path, publisher: dict[str, Any], runs: list[Any]) -> None:
    entries = {entry["name"]: entry for entry in publisher["runs"]}
    for run in runs:
        guard.write_part(
            parts,
            "comparison",
            "cpu",
            _comparison_header(publisher),
            {
                "name": run.name,
                "forms": {},
                "publisher_run_sha256": guard.digest_of(entries[run.name]),
            },
        )


def test_comparison_parts_are_bound_to_the_routines_record(tmp_path: Path) -> None:
    publisher = {**_record_header(), "runs": [_record_run(run) for run in RUNS]}
    _write_comparisons(tmp_path, publisher, RUNS)
    assembled = guard.assemble(tmp_path, "comparison", "cpu", publisher)
    assert assembled["forms"] == ["cached", "uncached"]
    other = json.loads(json.dumps(publisher))
    other["runs"][3]["output_ids"] = [7]
    for check in (
        lambda: guard.assemble(tmp_path, "comparison", "cpu", other),
        lambda: guard.pending_runs(tmp_path, "comparison", "cpu", NAMES, other),
        lambda: guard.assemble(tmp_path, "comparison", "cpu"),
    ):
        with pytest.raises(guard.Refused, match="does not fit"):
            check()


def test_one_process_and_several_give_the_same_file(tmp_path: Path) -> None:
    one, several = tmp_path / "one", tmp_path / "several"
    _write_records(one, RUNS)
    _write_records(several, RUNS[5:])
    _write_records(several, RUNS[:5][::-1])
    files = []
    for parts in (one, several):
        out = parts / "record.json"
        guard.write_json(out, guard.assemble(parts, "record", "cpu"))
        files.append(out.read_bytes())
    assert files[0] == files[1]


def _written(record: Any, tmp_path: Path) -> str:
    out = tmp_path / "written.json"
    guard.write_json(out, record)
    return out.read_text()


def test_the_writer_keeps_the_contents_of_strings(tmp_path: Path) -> None:
    texts = [
        "the whole logits tensor [1, n, V]; done",
        "[ 1 ,\n 2 ]",
        'quoted ["a", b] and an escaped quote \\" [3, 4]',
        "[]",
    ]
    record = {"texts": texts, "nested": {"text": "a [b, c] d", "list": texts}}
    written = _written(record, tmp_path)
    assert json.loads(written) == record
    for text in texts:
        assert json.dumps(text) in written


def test_the_writer_puts_arrays_of_scalars_on_one_line(tmp_path: Path) -> None:
    record = {
        "ids": [1, 2, 3],
        "values": [1.5, -0.0, True, None],
        "empty": [],
        "matrix": [[1, 2], [3, 4]],
        "names": ["a", "b"],
        "runs": [{"calls": [5, 6]}],
    }
    assert _written(record, tmp_path) == (
        "{\n"
        ' "ids": [1,2,3],\n'
        ' "values": [1.5,-0.0,true,null],\n'
        ' "empty": [],\n'
        ' "matrix": [\n'
        "  [1,2],\n"
        "  [3,4]\n"
        " ],\n"
        ' "names": [\n'
        '  "a",\n'
        '  "b"\n'
        " ],\n"
        ' "runs": [\n'
        "  {\n"
        '   "calls": [5,6]\n'
        "  }\n"
        " ]\n"
        "}\n"
    )


def test_a_fixed_comparison_needs_both_forms(tmp_path: Path) -> None:
    publisher = {**_record_header(), "runs": [_record_run(run) for run in RUNS]}
    entries = {entry["name"]: entry for entry in publisher["runs"]}
    header = {**_comparison_header(publisher), "forms": ["cached"]}
    for run in RUNS:
        guard.write_part(
            tmp_path,
            "comparison",
            "cpu",
            header,
            {
                "name": run.name,
                "forms": {},
                "publisher_run_sha256": guard.digest_of(entries[run.name]),
            },
        )
    with pytest.raises(guard.Refused, match="forms"):
        guard.pending_runs(tmp_path, "comparison", "cpu", NAMES, publisher)
    with pytest.raises(guard.Refused, match="forms"):
        guard.assemble(tmp_path, "comparison", "cpu", publisher)


# --- the two-sided bound on recorded explanations ---------------------------------

BF16_ONE = 1.0  # a bfloat16 logit whose spacing (2**-7) holds up to 1.0390625
BF16_HALF = 0.5  # a bfloat16 confidence whose spacing is 2**-8


def _margin_explanation(kind: str, routine: int, sampler: int) -> dict[str, Any]:
    """A recorded explanation of a ``kind`` decision whose values on the
    routine's and the sampler's sides are ``routine`` and ``sampler``
    bfloat16 spacings apart (its recorded one-spacing flags consistent)."""
    if kind in ("seed", "candidate"):
        step = compare.spacing(BF16_ONE + 8 * 2.0**-7, BF16)
        pair_r = [BF16_ONE + routine * step, BF16_ONE]
        pair_s = [BF16_ONE, BF16_ONE + sampler * step]
        tie = (compare.near(*pair_r, BF16), compare.near(*pair_s, BF16))
        record = _explanation(kind, None, "values", tie=tie)
        if kind == "seed":
            record.update(publisher_values=pair_r, dlmkit_values=pair_s)
        else:
            record.update(publisher_logits=[pair_r], dlmkit_logits=[pair_s])
        return record
    if kind == "threshold":
        bound = compare.threshold_in_dtype(0.9, BF16)
        step = compare.spacing(bound, BF16)
        conf_r, conf_s = bound + routine * step, bound - sampler * step
        tie = (abs(conf_r - bound) <= step, abs(conf_s - bound) <= step)
        record = _explanation(kind, None, "positions", tie=tie)
        record.update(publisher_confidences=[conf_r], dlmkit_confidences=[conf_s])
        record["criterion"]["confidences"] = {
            "publisher": [0.99609375, conf_r],
            "dlmkit": [0.99609375, conf_s],
        }
        return record
    step = compare.spacing(BF16_HALF, BF16)
    # Position 0 revealed by the routine only, 1 by the sampler only.
    conf_r = [BF16_HALF, BF16_HALF - routine * step]
    conf_s = [BF16_HALF - sampler * step, BF16_HALF]
    across = compare.near(*conf_r, BF16) or compare.near(*conf_s, BF16)
    record = _explanation(kind, None, "positions", tie=(across, False))
    record.update(publisher_confidences=conf_r, dlmkit_confidences=conf_s)
    record["criterion"]["confidences"] = {"publisher": conf_r, "dlmkit": conf_s}
    return record


TWO_SIDED = [
    ((0, 0), True),
    ((1, 0), True),
    ((0, 1), True),
    ((1, 3), True),
    ((1, 4), True),
    ((0, 4), True),
    ((4, 1), True),
    ((1, 5), False),
    ((0, 5), False),
    ((5, 0), False),
    ((2, 2), False),
    ((5, 2), False),
    ((2, 5), False),
]


@pytest.mark.parametrize("kind", ["seed", "candidate", "threshold", "topk_order"])
@pytest.mark.parametrize(("margins", "accepted"), TWO_SIDED)
def test_one_side_within_one_spacing_and_the_other_within_four(
    kind: str, margins: tuple[int, int], accepted: bool
) -> None:
    explanation = _margin_explanation(kind, *margins)
    setting = THRESHOLD_SETTING if kind == "threshold" else PRIMARY
    judged = _verdict(_form("unexplained", (_differing(0, explanation),), 1), setting)
    expected = "near_tie" if accepted else "failing"
    assert judged["decisions"][0]["judgement"] == expected, judged["reasons"]
    assert (judged["verdict"] == "accepted") is accepted
    if not accepted:
        assert f"not a near-tie in {kind}" in _reasons(judged)


def _two_candidates(first: tuple[int, int], second: tuple[int, int]) -> dict:
    """A reveal differing in candidates at positions 0 and 1, the two
    tokens' logits ``first`` and ``second`` bfloat16 spacings apart on the
    routine's and the sampler's sides."""
    step = compare.spacing(BF16_ONE + 8 * 2.0**-7, BF16)
    logits = {}
    ties = []
    for p, (routine, sampler) in enumerate((first, second)):
        pair_r = [BF16_ONE + routine * step, BF16_ONE]
        pair_s = [BF16_ONE, BF16_ONE + sampler * step]
        logits[p] = (pair_r, pair_s)
        ties.append(
            {
                "kind": "candidate",
                "positions": [p],
                "tie": {
                    "publisher": compare.near(*pair_r, BF16),
                    "dlmkit": compare.near(*pair_s, BF16),
                },
            }
        )
    record = _explanation("candidate", None, "positions")
    record.update(
        _reveal_record(
            ([5, 5], [6, 6]),
            {0: (5, 6), 1: (5, 6)},
            logits,
            ([0.9, 0.8], [0.9, 0.8]),
            ties,
        )
    )
    record["criterion"].update(non_finite=False, flip_level="positions")
    return record


@pytest.mark.parametrize(
    ("first", "second", "accepted"),
    [
        ((1, 3), (0, 4), True),
        ((1, 3), (1, 5), False),
        ((1, 5), (0, 1), False),
        ((2, 2), (0, 0), False),
    ],
)
def test_every_respect_of_one_call_must_be_within_the_bounds(
    first: tuple[int, int], second: tuple[int, int], accepted: bool
) -> None:
    record = _two_candidates(first, second)
    judged = _verdict(_form("unexplained", (_differing(0, record),), 1))
    assert (judged["verdict"] == "accepted") is accepted, judged["reasons"]
    if not accepted:
        assert "not a near-tie in candidate" in _reasons(judged)
