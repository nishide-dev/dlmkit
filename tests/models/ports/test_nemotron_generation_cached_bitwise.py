"""The second GPU confirmation criterion (``GPU_CONFIRMATION_2_CRITERION``)
and its tooling: bit-pattern equality, the evidence of each paired call, the
counts, the judgement and what it reports, the determinism probe, the kernel
diagnostics, the ordering of the pin, and the fixed set itself.

The runs are produced end to end on a small random Nemotron-Labs-Diffusion
port, with the routine's specification (``tests/support/nemotron_routine.py``)
standing in for the publisher's routine and the sampler's teacher-forced
predictions for the routine's logits, as in
``test_nemotron_generation_comparison.py``; a judgement branch is reached by
changing what the producer is given (a bias, a logit, a zero's sign) or, for
the evidence the tooling itself writes, the evidence afterwards.
"""

import copy
import dataclasses
import subprocess
from collections.abc import Callable
from pathlib import Path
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

cases = compare.cases
guard = compare.guard
PROMPT_LENGTH = 5

# --- bit-pattern equality ----------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float64])
def test_bit_equality_tells_the_signs_of_zero_apart(dtype: torch.dtype) -> None:
    positive = torch.tensor([0.0, 1.0], dtype=dtype)
    negative = torch.tensor([-0.0, 1.0], dtype=dtype)
    assert torch.equal(positive, negative)  # numerically equal
    assert not compare.bit_equal(positive, negative)
    assert compare.bit_equal(positive, positive.clone())


def test_bit_equality_of_nan_follows_the_bits() -> None:
    nan = torch.tensor([float("nan"), 1.0])
    same = nan.clone()
    assert not torch.equal(nan, same)  # NaN is not numerically equal
    assert compare.bit_equal(nan, same)
    other = nan.clone()
    other.view(torch.int32)[0] += 1  # another NaN payload
    assert torch.isnan(other[0])
    assert not compare.bit_equal(nan, other)


def test_bit_equality_needs_the_same_dtype_and_shape() -> None:
    values = torch.arange(6, dtype=torch.float32)
    assert not compare.bit_equal(values, values.to(torch.float64))
    assert not compare.bit_equal(values, values.reshape(2, 3))
    assert not compare.bit_equal(values, values.view(torch.int32))
    assert compare.bit_equal(values.reshape(2, 3).t(), values.reshape(2, 3).t())


def test_the_paired_evidence_reads_bit_equality_from_hashes() -> None:
    positive = torch.zeros(1, 2, 3)
    negative = positive.clone()
    negative[0, 0, 0] = -0.0
    entry = compare.paired_evidence(4, 5, positive, negative)
    assert entry["bit_equal"] is False
    assert entry["sha256"] == compare.sha256(negative) != compare.sha256(positive)
    assert (entry["dtype"], entry["shape"]) == ("float32", [1, 2, 3])
    assert entry["publisher_finite"] and entry["dlmkit_finite"]
    infinite = positive.clone()
    infinite[0, 1, 1] = float("inf")
    assert (
        compare.paired_evidence(0, 0, infinite, positive)["publisher_finite"] is False
    )


# --- producing a set on the small port ---------------------------------------------

# The four primary runs of the small set and what each brings: (block
# length, threshold, the specification's rules, the ending).
RUNS = {
    # Blocks of two to the end: the prompt, blocks of two, commits after
    # the cache; the last block reached without an EOS.
    "no_eos": (2, None, (), "no_eos"),
    # Blocks of three with a threshold: an EOS revealed by a block call.
    "eos_reveal": (3, 0.5, (Rule(causal=False, position=9, token=EOS),), "eos_reveal"),
    # Blocks of two: the causal call after the second block seeds the EOS.
    "eos_seed_2": (2, None, (Rule(causal=True, position=8, token=EOS),), "eos_seed"),
    # Blocks of one: every call after the prompt is a call of one position.
    "eos_seed_1": (1, None, (Rule(causal=True, position=6, token=EOS),), "eos_seed"),
}


@dataclasses.dataclass
class Produced:
    setting: cases.Setting
    recorded: dict[str, Any]
    compared: dict[str, Any]


def _summary(logits: Tensor) -> dict[str, Any]:
    return {
        "shape": list(logits.shape),
        "dtype": str(logits.dtype).removeprefix("torch."),
        "sha256": compare.sha256(logits),
    }


def _produce(
    name: str,
    *,
    sampler_bias: bool = True,
    change: Callable[[list[Tensor]], None] | None = None,
    hook: Callable[[Tensor], None] | None = None,
    probe: bool = False,
    diagnostics: bool = False,
    temperature: float = 0.0,
) -> Produced:
    """One run of the small set, recorded and compared as the tooling does:
    the routine's logits are the sampler's teacher-forced predictions on the
    routine's states (``change`` alters them before they are recorded); the
    sampler runs under the same bias unless ``sampler_bias`` is off;
    ``hook`` rewrites every network output on both sides."""
    block_length, threshold, rules, _ = RUNS[name]
    composed = model(torch.float64)
    network = network_of(composed)
    handles = []
    if hook is not None:

        def rewrite(module: Any, args: Any, kwargs: Any, output: Any) -> Any:
            hook(output.logits)
            return output

        handles.append(network.register_forward_hook(rewrite, with_kwargs=True))
    prompt = torch.randint(
        3, MASK, (1, PROMPT_LENGTH), generator=torch.Generator().manual_seed(0)
    )
    max_new = block_length * 3
    setting = cases.Setting(block_length, threshold, temperature)
    bias = Bias(rules)
    found = reference(
        network,
        prompt,
        max_new,
        block_length,
        threshold=threshold,
        eos_token_id=EOS,
        bias=bias,
    )
    calls: list[dict[str, Any]] = []
    for kind, tokens in zip(found.calls, found.inputs, strict=True):
        start = 0 if kind == "prompt" else tokens.shape[1] - block_length
        calls.append(
            {
                "kind": kind,
                "cache_length": start,
                "input_ids": tokens[0, start:].tolist(),
            }
        )
    recorded: dict[str, Any] = {
        "name": name,
        "input_ids": prompt[0].tolist(),
        "output_ids": found.tokens[0].tolist(),
        "nfe": found.nfe,
        "calls": calls,
    }
    handle = install(network, bias)
    try:
        tensors = compare.teacher_forced(
            composed,
            compare.publisher_calls(recorded),
            PROMPT_LENGTH,
            max_new,
            block_length,
            True,
        )
        if change is not None:
            change(tensors)
        for call, logits in zip(calls, tensors, strict=True):
            call["logits"] = _summary(logits)
        if not sampler_bias:
            handle.remove()
        compared = compare.compare_run(
            composed,
            name,
            setting,
            max_new,
            recorded,
            tensors,
            ["cached", "uncached"],
            False,
            eos=EOS,
            probe=probe,
            diagnostics=diagnostics,
        )
    finally:
        handle.remove()
        for extra in handles:
            extra.remove()
    compared["publisher_run_sha256"] = guard.digest_of(recorded)
    compared["publisher_run_evidence_sha256"] = guard.digest_of(
        compare.routine_evidence(recorded)
    )
    return Produced(setting, recorded, compared)


def _setting_name(name: str, temperature: float = 0.0) -> str:
    return f"bitwise_{name}" + ("_t" if temperature else "")


@pytest.fixture
def small_set(monkeypatch: pytest.MonkeyPatch) -> Callable[..., Any]:
    """Builds a set of produced runs and judges it: returns the judgement,
    the comparison and the record."""

    def build(
        produced: dict[str, Produced],
        *,
        edit: Callable[[dict[str, Any], dict[str, Any]], None] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        runs = []
        for name, run in produced.items():
            setting = _setting_name(name, run.setting.temperature)
            monkeypatch.setitem(cases.DEVELOPMENT_SETTINGS, setting, run.setting)
            runs.append(cases.Run("small", setting, run.setting.block_length * 3))
        case_set = cases.CaseSet(
            device="cpu",
            dtype="float64",
            threads=None,
            runs=tuple(runs),
            cached_bitwise=True,
        )
        # Registered as a development set, so that the earlier two-sided
        # criterion, reported beside the verdict, can read it too.
        monkeypatch.setitem(cases.DEVELOPMENT_SETS, "small", case_set)
        record = {"set": "small", "runs": []}
        comparison: dict[str, Any] = {"set": "small", "dtype": "float32", "runs": []}
        for run, (_, made) in zip(runs, produced.items(), strict=True):
            recorded = copy.deepcopy(made.recorded)
            compared = copy.deepcopy(made.compared)
            recorded["name"] = compared["name"] = run.name
            compared["publisher_run_sha256"] = guard.digest_of(recorded)
            compared["publisher_run_evidence_sha256"] = guard.digest_of(
                compare.routine_evidence(recorded)
            )
            record["runs"].append(recorded)
            comparison["runs"].append(compared)
        if edit is not None:
            edit(comparison, record)
        judged = compare.judge_cached_bitwise(
            comparison, record, case_set, eos=EOS, mask=MASK
        )
        return judged, comparison, record

    return build


@pytest.fixture(scope="module")
def produced() -> dict[str, Produced]:
    return {name: _produce(name) for name in RUNS}


def _run(comparison: dict[str, Any], record: dict[str, Any], index: int) -> Any:
    return comparison["runs"][index], record["runs"][index]


def _resign(comparison: dict[str, Any], record: dict[str, Any], index: int) -> None:
    """The comparison of run ``index`` made against its edited record."""
    recorded = record["runs"][index]
    comparison["runs"][index]["publisher_run_sha256"] = guard.digest_of(recorded)
    try:
        evidence = compare.routine_evidence(recorded)
    except KeyError:
        return  # evidence the judgement refuses before its digest
    comparison["runs"][index]["publisher_run_evidence_sha256"] = guard.digest_of(
        evidence
    )


# --- the judgement ----------------------------------------------------------------


def test_a_set_that_meets_the_criterion_passes(
    produced: dict[str, Produced], small_set: Any
) -> None:
    judged, _, _ = small_set(produced)
    assert judged["verdict"] == "pass", judged["reasons"]
    assert judged["reasons"] == []
    assert all(r["outcome"] == compare.MEETS for r in judged["runs"].values())
    coverage = judged["coverage"]
    assert all(coverage["routes"].values()) and all(coverage["endings"].values())
    assert coverage["routes"]["single_query"] == ["small-bitwise_eos_seed_1-3"]
    assert judged["headline"].startswith("GPU, confirmation set: fail")
    assert "pass in the cached form" in judged["headline"]
    # The routine-only calls excepted, as the criterion states them.
    only = {n: r["routine_only"] for n, r in judged["runs"].items()}
    assert only["small-bitwise_eos_seed_2-6"] == ["block", "commit"]
    assert only["small-bitwise_no_eos-6"] == ["commit"]
    reported = judged["reported"]
    assert set(reported) >= {
        "uncached",
        "corrected_nfe",
        "two_sided_criterion",
        "secondary_runs",
        "determinism",
        "kernels",
    }
    assert reported["two_sided_criterion"]["verdict"] in ("pass", "fail")


def test_a_stored_verdict_is_never_read(
    produced: dict[str, Produced], small_set: Any
) -> None:
    def edit(comparison: dict[str, Any], record: dict[str, Any]) -> None:
        comparison["cached_bitwise_criterion"] = {"verdict": "fail"}
        for run in comparison["runs"]:
            run["forms"]["cached"]["strict"] = {"passed": False}
            run["forms"]["cached"]["pairing"]["bitwise_equal"] = 0

    judged, _, _ = small_set(produced, edit=edit)
    assert judged["verdict"] == "pass"


def test_the_sign_of_a_zero_fails_a_run(small_set: Any) -> None:
    """Both sides' logits hold +0.0 at one coordinate; the routine's record
    is made with -0.0 there. torch.equal still holds; the bits do not."""

    def zero(logits: Tensor) -> None:
        logits[..., 7] = 0.0

    def flip(tensors: list[Tensor]) -> None:
        tensors[1][..., 7] = -0.0

    run = _produce("no_eos", hook=zero, change=flip)
    cached = run.compared["forms"]["cached"]
    assert cached["pairing"]["paired"][1]["bit_equal"] is False
    judged, _, _ = small_set({"no_eos": run})
    assert judged["verdict"] == "fail"
    (only,) = judged["runs"].values()
    assert only["reasons"] == ["the bits differ at routine calls [1]"]


def test_a_changed_logit_fails_a_run(
    produced: dict[str, Produced], small_set: Any
) -> None:
    def change(tensors: list[Tensor]) -> None:
        tensors[0][0, -1, 3] += 1e-12

    run = _produce("no_eos", change=change)
    judged, _, _ = small_set({**produced, "no_eos": run})
    assert judged["verdict"] == "fail"
    assert any("bits differ at routine calls [0]" in r for r in judged["reasons"])


def test_a_divergence_fails_a_run(
    produced: dict[str, Produced], small_set: Any
) -> None:
    # The sampler runs without the bias the routine had: it parts from the
    # routine's calls and its tokens differ.
    run = _produce("eos_reveal", sampler_bias=False)
    judged, _, _ = small_set({**produced, "eos_reveal": run})
    assert judged["verdict"] == "fail"
    reasons = judged["runs"]["small-bitwise_eos_reveal-9"]["reasons"]
    assert any("does not pair" in r or "remaining calls" in r for r in reasons)
    assert "the tokens differ" in reasons


def _drop_last_sampler_call(comparison: dict[str, Any], record: dict[str, Any]) -> None:
    cached = comparison["runs"][0]["forms"]["cached"]
    cached["dlmkit_call_inputs"].pop()
    cached["pairing"]["paired"].pop()
    cached["dlmkit_nfe"] -= 1


def test_routine_calls_left_over_outside_the_exceptions_fail_a_run(
    produced: dict[str, Produced], small_set: Any
) -> None:
    judged, _, _ = small_set(
        {"no_eos": produced["no_eos"]}, edit=_drop_last_sampler_call
    )
    assert judged["verdict"] == "fail"
    (only,) = judged["runs"].values()
    assert only["reasons"] == ["the routine's remaining calls are ['block', 'commit']"]


def test_an_extra_sampler_call_fails_a_run(
    produced: dict[str, Produced], small_set: Any
) -> None:
    def edit(comparison: dict[str, Any], record: dict[str, Any]) -> None:
        cached = comparison["runs"][0]["forms"]["cached"]
        calls = cached["dlmkit_call_inputs"]
        last = calls[-1]
        calls.append(
            {
                "kind": "commit",
                "cache_length": last["cache_length"],
                "input_ids": last["input_ids"],
            }
        )
        cached["dlmkit_nfe"] += 1

    judged, _, _ = small_set({"no_eos": produced["no_eos"]}, edit=edit)
    assert judged["verdict"] == "fail"
    (only,) = judged["runs"].values()
    assert any("does not pair" in r for r in only["reasons"])


def test_no_pair_fails_a_run(produced: dict[str, Produced], small_set: Any) -> None:
    def edit(comparison: dict[str, Any], record: dict[str, Any]) -> None:
        cached = comparison["runs"][0]["forms"]["cached"]
        cached["dlmkit_call_inputs"][0]["input_ids"][0] += 1
        cached["pairing"]["paired"] = []

    judged, _, _ = small_set({"no_eos": produced["no_eos"]}, edit=edit)
    assert judged["verdict"] == "fail"
    (only,) = judged["runs"].values()
    assert "no pair" in only["reasons"]
    assert any("call 0 does not pair" in r for r in only["reasons"])


def test_different_tokens_fail_a_run(
    produced: dict[str, Produced], small_set: Any
) -> None:
    def edit(comparison: dict[str, Any], record: dict[str, Any]) -> None:
        comparison["runs"][0]["forms"]["cached"]["dlmkit_tokens"][-1] += 1

    judged, _, _ = small_set({"no_eos": produced["no_eos"]}, edit=edit)
    (only,) = judged["runs"].values()
    assert judged["verdict"] == "fail"
    assert only["reasons"] == ["the tokens differ"]


def test_the_routines_count_must_be_its_calls_less_one(
    produced: dict[str, Produced], small_set: Any
) -> None:
    def edit(comparison: dict[str, Any], record: dict[str, Any]) -> None:
        record["runs"][0]["nfe"] += 1
        _resign(comparison, record, 0)

    judged, _, _ = small_set({"no_eos": produced["no_eos"]}, edit=edit)
    (only,) = judged["runs"].values()
    assert judged["verdict"] == "fail"
    assert any("the routine's nfe" in r for r in only["reasons"])


def test_the_samplers_count_must_be_its_calls(
    produced: dict[str, Produced], small_set: Any
) -> None:
    def edit(comparison: dict[str, Any], record: dict[str, Any]) -> None:
        comparison["runs"][0]["forms"]["cached"]["dlmkit_nfe"] += 1

    judged, _, _ = small_set({"no_eos": produced["no_eos"]}, edit=edit)
    (only,) = judged["runs"].values()
    assert judged["verdict"] == "fail"
    assert any("the sampler's nfe" in r for r in only["reasons"])
    assert any("the corrected nfe" in r for r in only["reasons"])


def _mask_before_eos(comparison: dict[str, Any], record: dict[str, Any]) -> None:
    """Both outputs of the EOS-reveal run with a mask before their EOS (the
    same tokens on both sides, so that only the scope differs)."""
    compared, recorded = _run(comparison, record, 1)
    output = recorded["output_ids"]
    position = output.index(EOS, PROMPT_LENGTH) - 1
    output[position] = MASK
    compared["forms"]["cached"]["dlmkit_tokens"][position] = MASK
    _resign(comparison, record, 1)


def test_an_out_of_scope_run_makes_the_set_inconclusive(
    produced: dict[str, Produced], small_set: Any
) -> None:
    judged, _, _ = small_set(produced, edit=_mask_before_eos)
    assert judged["verdict"] == "inconclusive"
    assert judged["out_of_scope"] == ["small-bitwise_eos_reveal-9"]
    assert "out of scope: small-bitwise_eos_reveal-9" in judged["reasons"]
    assert "inconclusive" in judged["headline"]


def test_a_failing_run_outweighs_an_out_of_scope_one(
    produced: dict[str, Produced], small_set: Any
) -> None:
    def edit(comparison: dict[str, Any], record: dict[str, Any]) -> None:
        _mask_before_eos(comparison, record)
        comparison["runs"][0]["forms"]["cached"]["dlmkit_tokens"][-1] += 1

    judged, _, _ = small_set(produced, edit=edit)
    assert judged["verdict"] == "fail"


@pytest.mark.parametrize(
    ("runs", "unobserved"),
    [
        (
            ("no_eos", "eos_reveal", "eos_seed_2"),
            ["single_query"],
        ),
        (
            ("no_eos", "eos_seed_1", "eos_seed_2"),
            ["eos_reveal"],
        ),
        (
            ("eos_reveal", "eos_seed_1", "eos_seed_2"),
            ["no_eos"],
        ),
        (
            ("no_eos", "eos_reveal", "eos_seed_1"),
            ["eos_seed_block_length_2"],
        ),
        (
            ("eos_seed_1",),
            [
                "all_keys_block",
                "causal_after_cache",
                "eos_reveal",
                "eos_seed_block_length_2",
                "no_eos",
            ],
        ),
    ],
)
def test_a_route_or_ending_not_observed_makes_the_set_inconclusive(
    produced: dict[str, Produced],
    small_set: Any,
    runs: tuple[str, ...],
    unobserved: list[str],
) -> None:
    judged, _, _ = small_set({name: produced[name] for name in runs})
    assert judged["verdict"] == "inconclusive"
    assert judged["reasons"] == [f"not observed: {item}" for item in unobserved]


def test_a_secondary_run_decides_nothing(
    produced: dict[str, Produced], small_set: Any
) -> None:
    secondary = dataclasses.replace(
        produced["no_eos"],
        setting=dataclasses.replace(produced["no_eos"].setting, temperature=0.5),
    )

    def edit(comparison: dict[str, Any], record: dict[str, Any]) -> None:
        comparison["runs"][-1]["forms"]["cached"]["dlmkit_tokens"][-1] += 1

    judged, _, _ = small_set({**produced, "secondary": secondary}, edit=edit)
    assert judged["verdict"] == "pass"
    secondary_name = "small-bitwise_secondary_t-6"
    assert judged["runs"][secondary_name]["outcome"] == compare.FAILS
    assert judged["reported"]["secondary_runs"] == [secondary_name]


@pytest.mark.parametrize(
    ("edit", "reason"),
    [
        (
            lambda c, r: c["runs"][0]["forms"]["cached"].pop("dlmkit_call_inputs"),
            "no dlmkit_call_inputs",
        ),
        (
            lambda c, r: c["runs"][0].update(publisher_run_evidence_sha256="0" * 64),
            "not of this record",
        ),
        (
            lambda c, r: c["runs"][0]["forms"]["cached"]["pairing"]["paired"].pop(0),
            "stored pairs are not those",
        ),
        (
            lambda c, r: c["runs"][0]["forms"]["cached"]["pairing"]["paired"][0].update(
                dlmkit_finite=False
            ),
            "non-finite logits",
        ),
        (
            lambda c, r: c["runs"][0].update(ending="no_eos_at_all"),
            "is not the record's",
        ),
        (
            lambda c, r: r["runs"][0]["calls"][0].pop("logits"),
            "no logits",
        ),
    ],
)
def test_malformed_evidence_fails_a_run(
    produced: dict[str, Produced],
    small_set: Any,
    edit: Callable[[dict[str, Any], dict[str, Any]], Any],
    reason: str,
) -> None:
    def resign_after(comparison: dict[str, Any], record: dict[str, Any]) -> None:
        stored = comparison["runs"][0].get("publisher_run_evidence_sha256")
        edit(comparison, record)
        if comparison["runs"][0].get("publisher_run_evidence_sha256") == stored:
            _resign(comparison, record, 0)

    judged, _, _ = small_set({"no_eos": produced["no_eos"]}, edit=resign_after)
    assert judged["verdict"] == "fail"
    (only,) = judged["runs"].values()
    assert len(only["reasons"]) == 1 and only["reasons"][0].startswith("malformed")
    assert reason in only["reasons"][0]


@pytest.mark.parametrize(
    ("edit", "reason"),
    [
        (lambda c, r: c["runs"].pop(), "missing runs"),
        (lambda c, r: c["runs"].append(copy.deepcopy(c["runs"][0])), "more than once"),
        (lambda c, r: c["runs"][0].update(name="another"), "not the set's"),
        (lambda c, r: c["runs"][0]["forms"].pop("uncached"), "both forms"),
        (lambda c, r: r["runs"].pop(0), "not in the routine's record"),
    ],
)
def test_an_incomplete_comparison_fails_the_set(
    produced: dict[str, Produced],
    small_set: Any,
    edit: Callable[[dict[str, Any], dict[str, Any]], Any],
    reason: str,
) -> None:
    judged, _, _ = small_set(produced, edit=edit)
    assert judged["verdict"] == "fail"
    assert any(reason in r for r in judged["reasons"])


def test_a_judgement_that_raises_fails_the_set(produced: dict[str, Produced]) -> None:
    judged = compare.judge_cached_bitwise({"set": 3}, {})
    assert judged["verdict"] == "fail"
    assert judged["reasons"][0].startswith("malformed")
    assert judged["headline"].startswith("GPU, confirmation set: fail")


# --- the probe and the kernel diagnostics -----------------------------------------


def test_the_probe_and_the_diagnostics_are_recorded_and_decide_nothing(
    produced: dict[str, Produced], small_set: Any
) -> None:
    run = _produce("no_eos", probe=True, diagnostics=True)
    determinism = run.compared["determinism"]
    assert determinism["repeated"] and determinism["bit_for_bit"]
    assert determinism["calls_bit_equal"] == determinism["calls"] > 0
    kernels = run.compared["kernels"]
    assert kernels["replay"] == "separate, logits not compared"
    assert set(kernels["routes"]) == {"prompt", "all_keys_block", "causal_after_cache"}
    assert all(entry["kernels"] for entry in kernels["routes"].values())
    # Neither changes the compared evidence.
    assert run.compared["forms"] == produced["no_eos"].compared["forms"]

    def broken(comparison: dict[str, Any], record: dict[str, Any]) -> None:
        comparison["runs"][0]["determinism"]["bit_for_bit"] = False
        comparison["runs"][0]["kernels"] = {"routes": {"prompt": {"kernels": []}}}

    judged, _, _ = small_set({**produced, "no_eos": run}, edit=broken)
    assert judged["verdict"] == "pass"
    prompt = judged["reported"]["kernels"]["sampler"]["prompt"]
    assert prompt["state"] == "unavailable" and "call" in prompt["reason"]


# --- the ordering of the pin ------------------------------------------------------


def _git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True, check=True
    ).stdout.strip()


@pytest.fixture
def history(tmp_path: Path) -> tuple[Path, list[str]]:
    """A repository with three commits in a row."""
    root = tmp_path / "repository"
    root.mkdir()
    _git(root, "init", "-q")
    commits = []
    for index in range(3):
        (root / "file").write_text(str(index))
        _git(root, "add", "file")
        _git(
            root,
            "-c",
            "user.name=test",
            "-c",
            "user.email=test@example.invalid",
            "commit",
            "-q",
            "-m",
            f"commit {index}",
        )
        commits.append(_git(root, "rev-parse", "HEAD"))
    return root, commits


def test_the_pin_must_follow_the_ports_change(
    history: tuple[Path, list[str]], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, commits = history
    name = "gpu-confirmation-2"
    monkeypatch.setattr(cases, "GPU_CONFIRMATION_2_AFTER", commits[1])
    criterion = cases.GPU_CONFIRMATION_2_CRITERION
    for pin in commits[1:]:
        guard.check_second_confirmation(name, pin, criterion, root)
    with pytest.raises(guard.Refused, match="does not have the port's change"):
        guard.check_second_confirmation(name, commits[0], criterion, root)
    with pytest.raises(guard.Refused, match="CRITERION is not set"):
        guard.check_second_confirmation(name, commits[2], None, root)
    with pytest.raises(guard.Refused, match="pinned commit"):
        guard.check_second_confirmation(name, None, criterion, root)
    # The other sets are not concerned.
    guard.check_second_confirmation("gpu-confirmation", commits[0], None, root)


def test_the_criterion_may_not_change_after_the_pin() -> None:
    """Only the pins and the first confirmation set's criterion are left out
    of the comparison of the cases file with its version at a pin."""
    assert "GPU_CONFIRMATION_2_CRITERION" not in cases.PIN_NAMES
    assert guard.CRITERION == "GPU_CONFIRMATION_CRITERION"


# --- the fixed set -----------------------------------------------------------------

SECOND = "gpu-confirmation-2"
EARLIER = ("cpu", "cpu-2", "gpu-exploratory", "gpu-confirmation")


def test_the_second_confirmation_set_is_as_the_criterion_states() -> None:
    case_set = cases.SETS[SECOND]
    assert (case_set.device, case_set.dtype, case_set.threads) == (
        "cuda",
        "bfloat16",
        None,
    )
    assert case_set.cached_bitwise and case_set.diagnostics
    assert not case_set.gpu_criterion and not case_set.strict
    primary = [r for r in case_set.runs if cases.setting_of(r).primary]
    secondary = [r for r in case_set.runs if not cases.setting_of(r).primary]
    assert len(primary) == 12 and len(secondary) == 2
    by_prompt: dict[str, list[str]] = {}
    for run in primary:
        by_prompt.setdefault(run.prompt, []).append(run.setting)
    assert by_prompt == {
        "planets": ["card", "eval", "count", "seed2", "seed1"],
        "freezing": ["card", "eval", "count", "seed2"],
        "triples": ["card", "eval", "count"],
    }
    assert {(r.prompt, r.setting) for r in secondary} == {
        ("planets", "card_t05"),
        ("planets", "eval_t05"),
    }
    for run in case_set.runs:
        assert run.max_new_tokens == (256 if run.prompt == "triples" else 128)
    assert case_set.probe == "triples-eval-256"
    assert case_set.probe in {run.name for run in case_set.runs}
    assert cases.pinned_commit(SECOND) is cases.GPU_CONFIRMATION_2_COMMIT


def test_the_second_sets_prompts_are_new() -> None:
    new = {"planets", "freezing", "triples"}
    earlier = {run.prompt for name in EARLIER for run in cases.SETS[name].runs}
    assert not new & earlier
    assert not new & set(cases.DEVELOPMENT_PROMPTS)
    questions = [cases.PROMPTS[name].question for name in new]
    others = [p.question for n, p in cases.PROMPTS.items() if n not in new]
    assert not set(questions) & set(others)


def test_the_earlier_sets_keep_their_digests() -> None:
    references = Path(guard.HERE) / "references"
    for name in EARLIER:
        path, comparison_path = guard.record_paths(references, name)
        import json

        for stored in (
            json.loads(path.read_text()),
            json.loads(comparison_path.read_text()),
        ):
            assert stored["set_digest"] == guard.set_digest(name)


def test_the_criterion_text_states_the_decided_rules() -> None:
    text = cases.GPU_CONFIRMATION_2_CRITERION
    assert text is not None
    for phrase in (
        "+0.0 and -0.0 differ",
        "exactly a block call then a commit call",
        "exactly one commit call",
        "recorded calls less its prompt call",
        "a mask token before the first generated EOS",
        "inconclusive",
        "never rerun or altered after its pin",
        "A stored verdict is never trusted",
        "the comparison or the routine's record does not hold exactly",
        "are taken from the comparison as its process wrote them",
        "the verdict depends on that tooling being correct in those values",
        "a digest of the verdict-bearing fields of the routine's record",
        "are read only for what is reported beside the verdict",
    ):
        assert phrase in text, phrase
    reporting = cases.GPU_CONFIRMATION_2_REPORTING
    assert "had not been replayed on a GPU" not in reporting
    assert "a fail shows that the bitwise prediction" not in reporting
    for phrase in (
        "GPU, confirmation set: fail",
        "pass in the cached form",
        "fail in the cached form",
        "inconclusive: followed by",
        "triples-eval-256",
        "limited to that run and that process",
        "never a condition of the verdict",
        "GPU_CONFIRMATION_CRITERION",
        "the teacher-forced logits of the same routine call",
        "with the pairs found to differ",
        "does not remove the dependence on that tooling",
        "for a call of each route, in a separate profiled replay",
        "reported as far as the records allow",
        "what cannot be read is reported as unavailable rather than as a result",
        "None of it changes the verdict or its reasons",
        "a fail means either that the evidence was incomplete or malformed, or "
        "that the prediction (the same calls, bit for bit equal logits, equal "
        "tokens and equal corrected nfe in the cached form) did not hold for the "
        "tested setup (the reasons say which)",
        "only in development runs on a short development prompt, which do not "
        "count as a result",
    ):
        assert phrase in reporting, phrase
    assert (
        tuple(cases.GPU_CONFIRMATION_2_ROUTES)
        == compare.ROUTES
        == (
            "prompt",
            "all_keys_block",
            "causal_after_cache",
            "single_query",
        )
    )
    assert tuple(cases.GPU_CONFIRMATION_2_ENDINGS) == compare.REQUIRED_ENDINGS


# --- the recording's side ----------------------------------------------------------


def _recorder() -> Any:
    import importlib
    import sys

    sys.path.insert(0, str(guard.HERE))
    return importlib.import_module("generate_nemotron_generation_references")


def test_the_recording_reads_the_routes_as_the_comparison_does() -> None:
    recorder = _recorder()
    for kind, cache_length, length in [
        ("prompt", 0, 5),
        ("block", 5, 2),
        ("block", 5, 1),
        ("commit", 5, 2),
        ("commit", 5, 1),
        ("commit", 0, 3),
    ]:
        call = compare.Call(kind, tuple(range(cache_length + length)), cache_length)
        assert recorder.route_of(kind, cache_length, length) == compare.route_of(call)


def _call(kind: str, start: int, ids: list[int], sha: str) -> dict[str, Any]:
    return {
        "kind": kind,
        "cache_length": start,
        "input_ids": ids,
        "logits": {"sha256": sha, "dtype": "bfloat16", "shape": [1, len(ids), 8]},
    }


def test_the_recordings_probe_compares_calls_bits_output_and_count() -> None:
    recorder = _recorder()
    first = [_call("prompt", 0, [1, 2], "a"), _call("commit", 2, [3, 4], "b")]
    same = recorder.routine_determinism(
        first, [1, 2, 3], 1, copy.deepcopy(first), [1, 2, 3], 1
    )
    assert same["bit_for_bit"] and same["calls_bit_equal"] == 2
    changed = copy.deepcopy(first)
    changed[1]["logits"]["sha256"] = "c"
    found = recorder.routine_determinism(first, [1, 2, 3], 1, changed, [1, 2, 3], 1)
    assert not found["bit_for_bit"] and found["calls_bit_equal"] == 1
    other = recorder.routine_determinism(first, [1, 2, 3], 1, first, [1, 2, 4], 2)
    assert not other["bit_for_bit"]
    assert (other["output_equal"], other["nfe_equal"]) == (False, False)


class _Attention(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.diffusion_lm = True


class _Layer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = _Attention()


class _Cache:
    def __init__(self, length: int) -> None:
        self.length = length

    def get_seq_length(self) -> int:
        return self.length


class _Encoder(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList([_Layer(), _Layer()])


class _Routine(torch.nn.Module):
    """A stand-in with the publisher's model's call signature and its layers'
    attention direction, which its "routine" switches off around causal
    calls as the publisher's does."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = _Encoder()
        self.attentions: list[_Attention] = [
            layer.self_attn
            for layer in self.encoder.layers
            if isinstance(layer, _Layer)
        ]

    def forward(
        self, ids: Tensor, past_key_values: Any = None, use_cache: bool = False
    ) -> Tensor:
        states = torch.ones(1, 1, ids.shape[1], 4)
        return torch.nn.functional.scaled_dot_product_attention(states, states, states)

    def routine(self) -> None:
        for attention in self.attentions:
            attention.diffusion_lm = False
        self(torch.zeros(1, 4, dtype=torch.long))  # the prompt call
        self(torch.zeros(1, 2, dtype=torch.long), past_key_values=_Cache(4))
        self(
            torch.zeros(1, 2, dtype=torch.long),
            past_key_values=_Cache(4),
            use_cache=True,
        )
        for attention in self.attentions:
            attention.diffusion_lm = True


def test_the_recordings_kernel_replay_stops_and_restores_the_directions() -> None:
    recorder = _recorder()
    routine = _Routine()
    calls = [
        _call("prompt", 0, [0] * 4, "a"),
        _call("block", 4, [0] * 2, "b"),
        _call("commit", 4, [0] * 2, "c"),
    ]
    found = recorder.routine_kernels(routine, calls, routine.routine)
    assert found["replay"] == "separate, logits not compared"
    assert set(found["routes"]) == {"prompt", "all_keys_block", "causal_after_cache"}
    assert all(entry["kernels"] for entry in found["routes"].values())
    # The replay stopped inside the routine, at its last call, before the
    # routine put the directions back: the recording put them back.
    assert all(attention.diffusion_lm for attention in routine.attentions)
    only_prompt = recorder.routine_kernels(routine, calls[:1], routine.routine)
    assert set(only_prompt["routes"]) == {"prompt"}
    assert all(attention.diffusion_lm for attention in routine.attentions)


# --- reporting never decides -------------------------------------------------------


def _unavailable(value: Any, path: tuple[str, ...] = ()) -> dict[tuple[str, ...], str]:
    """Every reported item or sub-item marked unavailable, by its path, with
    its reason."""
    found: dict[tuple[str, ...], str] = {}
    if isinstance(value, dict):
        if value.get("state") == "unavailable":
            found[path] = value["reason"]
        for key, inner in value.items():
            found.update(_unavailable(inner, (*path, str(key))))
    return found


def _break_uncached(comparison: dict[str, Any], record: dict[str, Any]) -> None:
    comparison["runs"][0]["forms"]["uncached"]["behaviour"] = None


def _break_kernels(comparison: dict[str, Any], record: dict[str, Any]) -> None:
    comparison["runs"][0]["kernels"] = {"routes": {"prompt": None}}


def _out_of_scope(comparison: dict[str, Any], record: dict[str, Any]) -> None:
    _mask_before_eos(comparison, record)


def _failing(comparison: dict[str, Any], record: dict[str, Any]) -> None:
    comparison["runs"][0]["forms"]["cached"]["dlmkit_tokens"][-1] += 1


@pytest.mark.parametrize(
    ("base", "verdict"),
    [(None, "pass"), (_out_of_scope, "inconclusive"), (_failing, "fail")],
)
@pytest.mark.parametrize("broken", [_break_uncached, _break_kernels])
def test_a_reporting_problem_leaves_the_verdict_as_computed(
    produced: dict[str, Produced],
    small_set: Any,
    base: Callable[[dict[str, Any], dict[str, Any]], None] | None,
    verdict: str,
    broken: Callable[[dict[str, Any], dict[str, Any]], None],
) -> None:
    def edit(comparison: dict[str, Any], record: dict[str, Any]) -> None:
        if base is not None:
            base(comparison, record)
        broken(comparison, record)

    judged, _, _ = small_set(produced, edit=edit)
    reference_judged, _, _ = small_set(produced, edit=base)
    assert judged["verdict"] == verdict
    for key in ("verdict", "reasons", "runs", "coverage", "out_of_scope", "headline"):
        assert judged[key] == reference_judged[key], key
    found = _unavailable(judged["reported"])
    before = _unavailable(reference_judged["reported"])
    new = {path: reason for path, reason in found.items() if before.get(path) != reason}
    # The corrected nfe of both forms and the earlier two-sided criterion
    # read the uncached behaviour too.
    expected = (
        {"uncached", "corrected_nfe", "two_sided_criterion"}
        if broken is _break_uncached
        else {"kernels"}
    )
    assert {path[0] for path in new} == expected
    assert all(new.values())


# --- the headlines are the prescribed ones ----------------------------------------


def test_the_headlines_are_the_prescribed_wording() -> None:
    headlines = cases.GPU_CONFIRMATION_2_HEADLINES
    reporting = cases.GPU_CONFIRMATION_2_REPORTING
    primary = sum(
        cases.setting_of(run).primary for run in cases.SETS["gpu-confirmation-2"].runs
    )
    first = headlines["first"]
    passed = headlines["pass"].format(primary=primary)
    for prescribed in (
        first,
        passed,
        headlines["fail"].split("{reasons}")[0],
        headlines["inconclusive"].split("{reasons}")[0],
    ):
        assert prescribed in reporting, prescribed
    assert "in the 12 fixed primary runs" in passed
    assert compare.headline("pass", [], primary) == f"{first} {passed}"
    reasons = ["a: b", "c"]
    for verdict in ("fail", "inconclusive"):
        assert compare.headline(verdict, reasons, primary) == (
            f"{first} " + headlines[verdict].format(reasons="; ".join(reasons))
        )


def test_the_judgement_uses_the_prescribed_headline(
    produced: dict[str, Produced], small_set: Any
) -> None:
    judged, _, _ = small_set(produced)
    headlines = cases.GPU_CONFIRMATION_2_HEADLINES
    assert judged["headline"] == (
        headlines["first"] + " " + headlines["pass"].format(primary=len(produced))
    )


# --- the routine's record holds exactly the set's runs ---------------------------


@pytest.mark.parametrize(
    ("edit", "reason"),
    [
        (lambda c, r: r["runs"].append(copy.deepcopy(r["runs"][0])), "more than once"),
        (
            lambda c, r: r["runs"].append({**copy.deepcopy(r["runs"][0]), "name": "x"}),
            "not the set's",
        ),
        (lambda c, r: r["runs"].pop(), "missing"),
    ],
)
def test_the_routines_record_must_hold_exactly_the_sets_runs(
    produced: dict[str, Produced],
    small_set: Any,
    edit: Callable[[dict[str, Any], dict[str, Any]], Any],
    reason: str,
) -> None:
    judged, _, _ = small_set(produced, edit=edit)
    assert judged["verdict"] == "fail"
    assert any(
        r.startswith("malformed: the routine's record") and reason in r
        for r in judged["reasons"]
    ), judged["reasons"]


# --- the cross-check with the teacher-forced logits ---------------------------


def test_the_cross_check_reports_equal_hashes(
    produced: dict[str, Produced], small_set: Any
) -> None:
    judged, _, _ = small_set(produced)
    found = judged["reported"]["teacher_forced_cross_check"]
    pairs = sum(r["pairs"] for r in judged["runs"].values())
    assert len(found["pairs"]) == found["counts"]["equal"] == pairs > 0
    assert found["differences"] == [] and found["state"] == "positive"


def test_a_differing_cross_check_is_reported_and_decides_nothing(
    produced: dict[str, Produced], small_set: Any
) -> None:
    def edit(comparison: dict[str, Any], record: dict[str, Any]) -> None:
        per_call = comparison["runs"][1]["forms"]["cached"]["teacher_forced"]
        per_call["per_call"][2]["dlmkit_sha256"] = "0" * 64

    judged, _, _ = small_set(produced, edit=edit)
    reference_judged, _, _ = small_set(produced)
    assert judged["verdict"] == "pass"
    for key in ("verdict", "reasons", "runs", "coverage", "headline"):
        assert judged[key] == reference_judged[key], key
    found = judged["reported"]["teacher_forced_cross_check"]
    assert found["counts"]["equal"] == len(found["pairs"]) - 1
    assert found["differences"] == [
        {"run": "small-bitwise_eos_reveal-9", "dlmkit_call": 2, "publisher_call": 2}
    ]


def test_a_missing_teacher_forced_entry_makes_the_cross_check_unavailable(
    produced: dict[str, Produced], small_set: Any
) -> None:
    def edit(comparison: dict[str, Any], record: dict[str, Any]) -> None:
        # The entries of the paired calls (the last ones are routine-only).
        comparison["runs"][0]["forms"]["cached"]["teacher_forced"]["per_call"].clear()

    judged, _, _ = small_set(produced, edit=edit)
    assert judged["verdict"] == "pass"
    found = judged["reported"]["teacher_forced_cross_check"]
    assert found["state"] == "unavailable" and found["reason"]


# --- verdict-bearing and reporting-only evidence, systematically ---------------

# Mutations of fields no branch of the criterion reads, on both sides: each
# leaves the verdict and all that is computed with it unchanged.
REPORTING_ONLY: dict[str, Callable[[dict[str, Any], dict[str, Any]], None]] = {
    "routine kernels": lambda c, r: r["runs"][0].update(kernels={"routes": None}),
    "routine determinism": lambda c, r: r["runs"][0].update(determinism=[1]),
    "routine text": lambda c, r: r["runs"][0].update(text=None),
    "routine tensors": lambda c, r: r["runs"][0].update(tensors=3),
    "routine setting": lambda c, r: r["runs"][0].update(setting_values=None),
    "routine unknown key": lambda c, r: r["runs"][0].update(anything="else"),
    "routine call flags": lambda c, r: r["runs"][0]["calls"][0].update(
        use_cache=None, use_causal_mask=None, bidirectional=None
    ),
    "routine logits argmax": lambda c, r: r["runs"][0]["calls"][0]["logits"].update(
        argmax=None, samples=None
    ),
    "comparison kernels": lambda c, r: c["runs"][0].update(kernels=None),
    "comparison determinism": lambda c, r: c["runs"][0].update(determinism="x"),
    "comparison whole-run digest": lambda c, r: c["runs"][0].update(
        publisher_run_sha256="0" * 64
    ),
    "comparison uncached form": lambda c, r: c["runs"][0]["forms"].update(uncached={}),
    "comparison cached behaviour": lambda c, r: c["runs"][0]["forms"]["cached"].update(
        behaviour=None, first_difference=None, decisions=None, sampler_decisions=None
    ),
    "comparison cached teacher forcing": lambda c, r: c["runs"][0]["forms"][
        "cached"
    ].update(teacher_forced=None),
    "comparison cached bookkeeping": lambda c, r: c["runs"][0]["forms"][
        "cached"
    ].update(
        dlmkit_calls=None,
        dlmkit_call_spans=None,
        dlmkit_num_masked=None,
        counters=None,
        strict=None,
    ),
    "comparison pairing summary": lambda c, r: c["runs"][0]["forms"]["cached"][
        "pairing"
    ].update(
        pairs=None,
        diverged_at=None,
        publisher_only=None,
        publisher_only_expected=None,
        bitwise_equal=None,
    ),
    "comparison pair flag": lambda c, r: c["runs"][0]["forms"]["cached"]["pairing"][
        "paired"
    ][0].update(bit_equal=None),
}


def _resign_evidence(comparison: dict[str, Any], record: dict[str, Any]) -> None:
    for compared, recorded in zip(comparison["runs"], record["runs"], strict=False):
        compared["publisher_run_evidence_sha256"] = guard.digest_of(
            compare.routine_evidence(recorded)
        )


@pytest.mark.parametrize("mutation", list(REPORTING_ONLY))
@pytest.mark.parametrize(
    ("base", "verdict"),
    [(None, "pass"), (_out_of_scope, "inconclusive"), (_failing, "fail")],
)
def test_reporting_only_fields_never_change_the_verdict(
    produced: dict[str, Produced],
    small_set: Any,
    base: Callable[[dict[str, Any], dict[str, Any]], None] | None,
    verdict: str,
    mutation: str,
) -> None:
    def prepared(comparison: dict[str, Any], record: dict[str, Any]) -> None:
        if base is not None:
            base(comparison, record)
            _resign_evidence(comparison, record)

    def edit(comparison: dict[str, Any], record: dict[str, Any]) -> None:
        prepared(comparison, record)
        REPORTING_ONLY[mutation](comparison, record)

    judged, _, _ = small_set(produced, edit=edit)
    reference_judged, _, _ = small_set(produced, edit=prepared)
    assert reference_judged["verdict"] == verdict
    for key in ("verdict", "reasons", "runs", "coverage", "out_of_scope", "headline"):
        assert judged[key] == reference_judged[key], key


# Mutations of each field of the routine's run that the criterion reads:
# each fails the set (the comparison was not made against this evidence).
VERDICT_BEARING: dict[str, Callable[[dict[str, Any]], None]] = {
    "input_ids": lambda run: run["input_ids"].__setitem__(0, run["input_ids"][0] + 1),
    "output_ids": lambda run: run["output_ids"].__setitem__(-1, 1),
    "nfe": lambda run: run.update(nfe=run["nfe"] + 1),
    "call kind": lambda run: run["calls"][1].update(kind="commit"),
    "call cache length": lambda run: run["calls"][1].update(cache_length=0),
    "call input ids": lambda run: run["calls"][1]["input_ids"].append(3),
    "call logits sha256": lambda run: run["calls"][1]["logits"].update(sha256="0"),
    "call logits dtype": lambda run: run["calls"][1]["logits"].update(dtype="x"),
    "call logits shape": lambda run: run["calls"][1]["logits"].update(shape=[1]),
    "a call removed": lambda run: run["calls"].pop(),
}


@pytest.mark.parametrize("mutation", list(VERDICT_BEARING))
def test_each_verdict_bearing_field_of_the_routines_run_is_checked(
    produced: dict[str, Produced], small_set: Any, mutation: str
) -> None:
    def edit(comparison: dict[str, Any], record: dict[str, Any]) -> None:
        VERDICT_BEARING[mutation](record["runs"][0])

    judged, _, _ = small_set(produced, edit=edit)
    assert judged["verdict"] == "fail"
    (reason,) = judged["runs"]["small-bitwise_no_eos-6"]["reasons"]
    assert reason.startswith("malformed")


def test_the_enumeration_names_every_field_the_tooling_writes(
    produced: dict[str, Produced],
) -> None:
    """Every field of a produced run is named, as verdict-bearing or as
    reporting-only, on both sides."""
    run = _produce("no_eos", probe=True, diagnostics=True)
    roles = compare.EVIDENCE_ROLES
    compared: dict[str, Any] = {
        **run.compared,
        "publisher_run_sha256": "",
        "kernels": {},
    }
    assert set(compared) <= set(roles["comparison run"]) | set(
        roles["comparison run reported"]
    )
    cached = compared["forms"]["cached"]
    assert set(cached) <= set(roles["comparison cached"]) | set(
        roles["comparison cached reported"]
    )
    assert set(cached["pairing"]) <= set(roles["comparison pairing"]) | set(
        roles["comparison pairing reported"]
    )
    for entry in cached["pairing"]["paired"]:
        assert set(entry) <= set(roles["comparison pair"]) | set(
            roles["comparison pair reported"]
        )
    recorded = {**run.recorded, "kernels": {}, "determinism": {}, "text": ""}
    assert set(recorded) - set(roles["routine run"]) <= {
        "kernels",
        "determinism",
        "text",
        "prompt",
        "setting",
        "setting_values",
        "max_new_tokens",
        "tensors",
    }


# --- the three states of a reported item ------------------------------------------


def test_an_absent_probe_is_unavailable_not_a_failed_repeat(
    produced: dict[str, Produced], small_set: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, comparison, record = small_set(produced)
    case_set = dataclasses.replace(
        cases.CaseSet("cpu", "float64", None, ()), probe=comparison["runs"][0]["name"]
    )
    case_set = dataclasses.replace(
        case_set,
        runs=tuple(
            cases.Run("small", r["name"].split("-")[1], int(r["name"].split("-")[2]))
            for r in comparison["runs"]
        ),
    )
    found = compare._reported_determinism(comparison, record, case_set)
    assert found["state"] == "unavailable"
    assert found["routine"]["state"] == found["sampler"]["state"] == "unavailable"
    comparison["runs"][0]["determinism"] = {**SAMPLER_PROBE, "bit_for_bit": False}
    record["runs"][0]["determinism"] = dict(ROUTINE_PROBE)
    found = compare._reported_determinism(comparison, record, case_set)
    assert (found["routine"]["state"], found["sampler"]["state"]) == (
        "positive",
        "negative",
    )
    assert found["state"] == "negative"
    comparison["runs"][0]["determinism"]["bit_for_bit"] = True
    assert compare._reported_determinism(comparison, record, case_set)["state"] == (
        "positive"
    )


def test_a_route_without_a_kernel_record_is_unavailable(
    produced: dict[str, Produced], small_set: Any
) -> None:
    judged, _, _ = small_set(produced)
    kernels = judged["reported"]["kernels"]
    for side in ("routine", "sampler"):
        assert set(kernels[side]) == set(compare.ROUTES)
        for entry in kernels[side].values():
            assert entry["state"] == "unavailable" and entry["reason"]

    def edit(comparison: dict[str, Any], record: dict[str, Any]) -> None:
        comparison["runs"][0]["kernels"] = {
            "routes": {"prompt": {"call": 0, "kind": "prompt", "kernels": ["sdpa"]}}
        }
        record["runs"][0]["kernels"] = {
            "routes": {"prompt": {"call": 0, "kind": "prompt", "kernels": []}}
        }

    judged, _, _ = small_set(produced, edit=edit)
    kernels = judged["reported"]["kernels"]
    assert kernels["sampler"]["prompt"]["state"] == "positive"
    assert kernels["routine"]["prompt"]["state"] == "negative"
    assert kernels["sampler"]["single_query"]["state"] == "unavailable"


# --- the cross-check lists every differing pair --------------------------------


def test_the_cross_check_lists_every_differing_pair(
    produced: dict[str, Produced], small_set: Any
) -> None:
    def edit(comparison: dict[str, Any], record: dict[str, Any]) -> None:
        for index, call in ((1, 2), (2, 0)):
            per_call = comparison["runs"][index]["forms"]["cached"]["teacher_forced"]
            per_call["per_call"][call]["dlmkit_sha256"] = "0" * 64

    judged, _, _ = small_set(produced, edit=edit)
    found = judged["reported"]["teacher_forced_cross_check"]
    assert found["state"] == "negative"
    assert found["counts"]["equal"] == len(found["pairs"]) - 2
    assert found["differences"] == [
        {"run": "small-bitwise_eos_reveal-9", "dlmkit_call": 2, "publisher_call": 2},
        {"run": "small-bitwise_eos_seed_2-6", "dlmkit_call": 0, "publisher_call": 0},
    ]
    assert judged["verdict"] == "pass"


# --- every displayed value present, or the item is unavailable ------------------

ROUTINE_PROBE = {
    "repeated": True,
    "calls": 4,
    "calls_again": 4,
    "same_calls": True,
    "calls_bit_equal": 4,
    "output_equal": True,
    "nfe_equal": True,
    "bit_for_bit": True,
}
SAMPLER_PROBE = {
    "repeated": True,
    "calls": 4,
    "calls_again": 4,
    "same_calls": True,
    "calls_bit_equal": 4,
    "tokens_equal": True,
    "bit_for_bit": True,
}
KERNEL_ENTRY = {"call": 0, "kind": "prompt", "kernels": ["sdpa"]}


def _cached(comparison: dict[str, Any]) -> dict[str, Any]:
    return comparison["runs"][0]["forms"]["cached"]


def _uncached(comparison: dict[str, Any]) -> dict[str, Any]:
    return comparison["runs"][0]["forms"]["uncached"]


# (where the value lives, its key, the reported path that must become
# unavailable), for every value a reported item displays that only the report
# reads (a paired call's own hash and indices are verdict-bearing).
DISPLAYED: dict[str, tuple[Callable[[dict[str, Any]], dict[str, Any]], str, tuple]] = {
    "uncached class": (
        lambda c: _uncached(c)["behaviour"],
        "classification",
        ("uncached", 0),
    ),
    "uncached tokens": (
        lambda c: _uncached(c)["behaviour"],
        "tokens_equal",
        ("uncached", 0),
    ),
    "uncached logit difference": (
        lambda c: _uncached(c)["teacher_forced"],
        "max_abs_logit_difference",
        ("uncached", 0),
    ),
    "uncached confidence difference": (
        lambda c: _uncached(c)["teacher_forced"],
        "max_abs_confidence_difference",
        ("uncached", 0),
    ),
    "nfe correspondence": (
        lambda c: _cached(c)["behaviour"],
        "nfe_correspondence",
        ("corrected_nfe", 0, "cached"),
    ),
    "nfe available": (
        lambda c: _cached(c)["behaviour"]["nfe_correspondence"],
        "available",
        ("corrected_nfe", 0, "cached"),
    ),
    "nfe expected": (
        lambda c: _cached(c)["behaviour"]["nfe_correspondence"],
        "expected",
        ("corrected_nfe", 0, "cached"),
    ),
    "nfe equal": (
        lambda c: _cached(c)["behaviour"]["nfe_correspondence"],
        "equal",
        ("corrected_nfe", 0, "cached"),
    ),
    "sampler nfe": (
        lambda c: _cached(c)["behaviour"],
        "dlmkit_nfe",
        ("corrected_nfe", 0, "cached"),
    ),
    "kernel call": (
        lambda c: c["runs"][0]["kernels"]["routes"]["prompt"],
        "call",
        ("kernels", "sampler", "prompt"),
    ),
    "kernel kind": (
        lambda c: c["runs"][0]["kernels"]["routes"]["prompt"],
        "kind",
        ("kernels", "sampler", "prompt"),
    ),
    "kernel names": (
        lambda c: c["runs"][0]["kernels"]["routes"]["prompt"],
        "kernels",
        ("kernels", "sampler", "prompt"),
    ),
    "teacher-forced hash": (
        lambda c: _cached(c)["teacher_forced"]["per_call"][0],
        "dlmkit_sha256",
        ("teacher_forced_cross_check", "pairs", 0),
    ),
}


def _at(reported: Any, path: tuple) -> Any:
    for key in path:
        if isinstance(key, int) and isinstance(reported, dict):
            key = list(reported)[key]
        reported = reported[key]
    return reported


@pytest.mark.parametrize("how", ["null", "removed"])
@pytest.mark.parametrize("value", list(DISPLAYED))
def test_a_displayed_value_missing_makes_its_item_unavailable(
    produced: dict[str, Produced], small_set: Any, value: str, how: str
) -> None:
    where, key, path = DISPLAYED[value]

    def prepared(comparison: dict[str, Any], record: dict[str, Any]) -> None:
        comparison["runs"][0]["kernels"] = {"routes": {"prompt": dict(KERNEL_ENTRY)}}

    def edit(comparison: dict[str, Any], record: dict[str, Any]) -> None:
        prepared(comparison, record)
        container = where(comparison)
        if how == "null":
            container[key] = None
        else:
            del container[key]

    judged, _, _ = small_set(produced, edit=edit)
    reference_judged, _, _ = small_set(produced, edit=prepared)
    for item in ("verdict", "reasons", "runs", "coverage", "out_of_scope", "headline"):
        assert judged[item] == reference_judged[item], item
    assert _at(reference_judged["reported"], path)["state"] != "unavailable"
    found = _at(judged["reported"], path)
    assert found["state"] == "unavailable"
    assert key in found["reason"]
    # Nothing else becomes unavailable but what reads the same value (the
    # earlier two-sided criterion reads the forms' records too).
    shown = {
        p
        for p, r in _unavailable(judged["reported"]).items()
        if _unavailable(reference_judged["reported"]).get(p) != r
    }
    assert all(p[0] in (path[0], "two_sided_criterion") for p in shown), shown


@pytest.mark.parametrize("side", ["routine", "sampler"])
@pytest.mark.parametrize("how", ["null", "removed"])
def test_a_probe_value_missing_makes_that_side_unavailable(
    produced: dict[str, Produced], small_set: Any, side: str, how: str
) -> None:
    _, comparison, record = small_set(produced)
    case_set = cases.CaseSet(
        "cpu",
        "float64",
        None,
        tuple(
            cases.Run("small", r["name"].split("-")[1], int(r["name"].split("-")[2]))
            for r in comparison["runs"]
        ),
        probe=comparison["runs"][0]["name"],
    )
    fields = ROUTINE_PROBE if side == "routine" else SAMPLER_PROBE
    for key in fields:
        record["runs"][0]["determinism"] = dict(ROUTINE_PROBE)
        comparison["runs"][0]["determinism"] = dict(SAMPLER_PROBE)
        target = (record if side == "routine" else comparison)["runs"][0]["determinism"]
        if how == "null":
            target[key] = None
        else:
            del target[key]
        found = compare._reported_determinism(comparison, record, case_set)
        assert found[side]["state"] == "unavailable" and key in found[side]["reason"]
        other = "sampler" if side == "routine" else "routine"
        assert found[other]["state"] == "positive"
        assert found["state"] == "unavailable"


# --- the earlier criterion's result: negative only on evaluated evidence ------


def test_the_two_sided_result_tells_a_failure_from_unevaluable_evidence(
    produced: dict[str, Produced], small_set: Any
) -> None:
    def unevaluable(comparison: dict[str, Any], record: dict[str, Any]) -> None:
        _cached(comparison)["decisions"] = None

    judged, _, _ = small_set(produced, edit=unevaluable)
    found = judged["reported"]["two_sided_criterion"]
    assert found["state"] == "unavailable" and "unevaluable" in found["reason"]
    assert judged["verdict"] == "pass"
    judged, _, _ = small_set(produced)
    assert judged["reported"]["two_sided_criterion"]["state"] == "positive"
    assert (
        compare.two_sided_state(
            {
                "verdict": "fail",
                "reasons": ["r f: x"],
                "runs": {"r": {"cached": {"decides": True, "verdict": "not accepted"}}},
            }
        )
        == "negative"
    )
    assert (
        compare.two_sided_state(
            {"verdict": "fail", "reasons": ["unevaluable: y"], "runs": {}}
        )
        == "unavailable"
    )
    assert (
        compare.two_sided_state({"verdict": "pass", "reasons": [], "runs": {}})
        == "positive"
    )


# --- the cross-check keeps every pair it read ----------------------------------


def test_the_cross_check_keeps_a_known_difference_beside_an_unreadable_pair(
    produced: dict[str, Produced], small_set: Any
) -> None:
    def edit(comparison: dict[str, Any], record: dict[str, Any]) -> None:
        per_call = _cached(comparison)["teacher_forced"]["per_call"]
        per_call[0]["dlmkit_sha256"] = "0" * 64  # a known difference, first
        per_call[2]["dlmkit_sha256"] = None  # a later pair cannot be read

    judged, _, _ = small_set(produced, edit=edit)
    found = judged["reported"]["teacher_forced_cross_check"]
    assert found["state"] == "negative"
    assert found["differences"] == [
        {"run": "small-bitwise_no_eos-6", "dlmkit_call": 0, "publisher_call": 0}
    ]
    states = [pair["state"] for pair in found["pairs"]]
    assert states.count("differs") == 1 and states.count("unavailable") == 1
    assert found["counts"] == {
        "equal": states.count("equal"),
        "differs": 1,
        "unavailable": 1,
    }
    assert judged["verdict"] == "pass"


def test_a_run_that_cannot_be_read_keeps_the_other_runs_results(
    produced: dict[str, Produced], small_set: Any
) -> None:
    def edit(comparison: dict[str, Any], record: dict[str, Any]) -> None:
        comparison["runs"][0]["forms"]["uncached"] = {}
        _cached(comparison)["teacher_forced"] = None

    judged, _, _ = small_set(produced, edit=edit)
    reported = judged["reported"]
    states = [value["state"] for value in reported["uncached"].values()]
    assert states[0] == "unavailable" and "unavailable" not in states[1:]
    pairs = reported["teacher_forced_cross_check"]["pairs"]
    first_run = [p for p in pairs if p["run"] == "small-bitwise_no_eos-6"]
    others = [p for p in pairs if p["run"] != "small-bitwise_no_eos-6"]
    assert all(p["state"] == "unavailable" for p in first_run)
    assert others and all(p["state"] == "equal" for p in others)


# --- runs that cannot be named are set aside, the others kept ------------------

UNUSABLE_NAMES: dict[str, Callable[[dict[str, Any]], None]] = {
    "a list": lambda run: run.update(name=[]),
    "None": lambda run: run.update(name=None),
    "missing": lambda run: run.pop("name"),
}


@pytest.mark.parametrize("unusable", list(UNUSABLE_NAMES))
def test_a_comparison_run_without_a_usable_name_keeps_the_others(
    produced: dict[str, Produced], small_set: Any, unusable: str
) -> None:
    def edit(comparison: dict[str, Any], record: dict[str, Any]) -> None:
        UNUSABLE_NAMES[unusable](comparison["runs"][0])

    judged, _, _ = small_set(produced, edit=edit)
    assert judged["verdict"] == "fail"  # the verdict already refuses it
    reported = judged["reported"]
    first = "small-bitwise_no_eos-6"
    check = reported["teacher_forced_cross_check"]
    assert check["state"] == "unavailable"
    assert first in check["runs_unread"] and "runs[0]" in check["runs_unread"]
    others = [p for p in check["pairs"] if p["run"] != first]
    assert others and all(p["state"] == "equal" for p in others)
    uncached = reported["uncached"]
    assert uncached[first]["state"] == "unavailable"
    assert all(v["state"] == "positive" for n, v in uncached.items() if n != first)
    nfe = reported["corrected_nfe"]
    assert all(
        v["state"] == "positive"
        for n, forms in nfe.items()
        if n != first
        for v in forms.values()
    )


def test_a_duplicated_run_is_unread_for_reporting(
    produced: dict[str, Produced], small_set: Any
) -> None:
    def edit(comparison: dict[str, Any], record: dict[str, Any]) -> None:
        comparison["runs"].append(copy.deepcopy(comparison["runs"][0]))

    judged, _, _ = small_set(produced, edit=edit)
    assert judged["verdict"] == "fail"
    reported = judged["reported"]
    first = "small-bitwise_no_eos-6"
    check = reported["teacher_forced_cross_check"]
    assert "more than once" in check["runs_unread"][first]
    assert all(p["run"] != first for p in check["pairs"])
    assert reported["uncached"][first]["state"] == "unavailable"
    assert "more than once" in reported["uncached"][first]["reason"]
    others = [v for n, v in reported["uncached"].items() if n != first]
    assert others and all(v["state"] == "positive" for v in others)


@pytest.mark.parametrize("unusable", list(UNUSABLE_NAMES))
def test_a_routine_run_without_a_usable_name_keeps_the_others(
    produced: dict[str, Produced], small_set: Any, unusable: str
) -> None:
    def edit(comparison: dict[str, Any], record: dict[str, Any]) -> None:
        for run in comparison["runs"]:
            run["kernels"] = {"routes": {"prompt": dict(KERNEL_ENTRY)}}
        for run in record["runs"]:
            run["kernels"] = {"routes": {"prompt": dict(KERNEL_ENTRY)}}
        UNUSABLE_NAMES[unusable](record["runs"][0])

    judged, _, _ = small_set(produced, edit=edit)
    kernels = judged["reported"]["kernels"]
    # The first run of the routine's record cannot be named: its record is
    # set aside and the next run's is read.
    assert kernels["routine"]["prompt"]["state"] == "positive"
    assert kernels["routine"]["prompt"]["run"] == "small-bitwise_eos_reveal-9"
    assert kernels["sampler"]["prompt"]["run"] == "small-bitwise_no_eos-6"


def test_an_unreadable_kernel_record_falls_through_to_the_next_run(
    produced: dict[str, Produced], small_set: Any
) -> None:
    def edit(comparison: dict[str, Any], record: dict[str, Any]) -> None:
        comparison["runs"][0]["kernels"] = {"routes": {"prompt": {"call": 0}}}
        comparison["runs"][1]["kernels"] = {"routes": {"prompt": dict(KERNEL_ENTRY)}}

    judged, _, _ = small_set(produced, edit=edit)
    prompt = judged["reported"]["kernels"]["sampler"]["prompt"]
    assert prompt["state"] == "positive"
    assert prompt["run"] == "small-bitwise_eos_reveal-9"
    assert "kernels" in prompt["unread"]["small-bitwise_no_eos-6"]


def test_an_unreadable_run_alone_makes_the_cross_check_unavailable(
    produced: dict[str, Produced], small_set: Any
) -> None:
    def edit(comparison: dict[str, Any], record: dict[str, Any]) -> None:
        _cached(comparison)["pairing"] = None

    judged, _, _ = small_set(produced, edit=edit)
    check = judged["reported"]["teacher_forced_cross_check"]
    assert check["counts"]["unavailable"] == 0 and check["runs_unread"]
    assert check["state"] == "unavailable"


# --- nothing the report raises can reach the verdict ------------------------------


class _Unprintable(Exception):
    """An exception whose message cannot be formatted."""

    def __str__(self) -> str:
        raise RuntimeError("no message")


class _Hostile(dict):
    """A mapping whose ``get("runs")`` raises an unprintable exception from
    its ``after``-th call on (the judgement's own reading comes first)."""

    def __init__(self, data: dict[str, Any], after: int) -> None:
        super().__init__(data)
        self.after = after
        self.calls = 0

    def get(self, key: Any, default: Any = None) -> Any:
        if key == "runs":
            self.calls += 1
            if self.calls > self.after:
                raise _Unprintable
        return super().get(key, default)


@pytest.mark.parametrize(
    ("base", "verdict"),
    [(None, "pass"), (_out_of_scope, "inconclusive"), (_failing, "fail")],
)
def test_a_report_that_raises_unprintably_leaves_the_verdict(
    produced: dict[str, Produced],
    small_set: Any,
    base: Callable[[dict[str, Any], dict[str, Any]], None] | None,
    verdict: str,
) -> None:
    reference_judged, comparison, record = small_set(produced, edit=base)
    case_set = cases.DEVELOPMENT_SETS["small"]
    judged = compare.judge_cached_bitwise(
        _Hostile(comparison, after=1),
        _Hostile(record, after=1),
        case_set,
        eos=EOS,
        mask=MASK,
    )
    assert reference_judged["verdict"] == verdict
    for key in ("verdict", "reasons", "runs", "coverage", "out_of_scope", "headline"):
        assert judged[key] == reference_judged[key], key
    # The report could not read the runs: its items say so, with a reason
    # that could be formatted.
    reported = judged["reported"]
    assert reported.get("state") == "unavailable" or (
        reported["uncached"]["state"] == "unavailable"
        and "cannot be formatted" in reported["uncached"]["reason"]
    )


def test_the_last_resort_survives_an_unprintable_error(
    produced: dict[str, Produced], small_set: Any
) -> None:
    _, comparison, record = small_set(produced)
    case_set = cases.DEVELOPMENT_SETS["small"]
    judged = compare.judge_cached_bitwise(
        _Hostile(comparison, after=0),
        _Hostile(record, after=0),
        case_set,
        eos=EOS,
        mask=MASK,
    )
    assert judged["verdict"] == "fail"
    assert judged["reasons"][0].startswith("malformed: the judgement raised")
    assert "reported" in judged


def test_a_kernel_container_that_cannot_be_read_is_listed(
    produced: dict[str, Produced], small_set: Any
) -> None:
    def edit(comparison: dict[str, Any], record: dict[str, Any]) -> None:
        comparison["runs"][0]["kernels"] = None
        comparison["runs"][1]["kernels"] = {"routes": {"prompt": dict(KERNEL_ENTRY)}}

    judged, _, _ = small_set(produced, edit=edit)
    prompt = judged["reported"]["kernels"]["sampler"]["prompt"]
    assert prompt["state"] == "positive"
    assert "kernel record" in prompt["unread"]["small-bitwise_no_eos-6"]


# --- no positive on empty evidence ---------------------------------------------


def test_a_cross_check_without_any_pair_is_unavailable(
    produced: dict[str, Produced], small_set: Any
) -> None:
    def edit(comparison: dict[str, Any], record: dict[str, Any]) -> None:
        for run in comparison["runs"]:
            run["forms"]["cached"]["pairing"]["paired"] = []

    judged, _, _ = small_set(produced, edit=edit)
    assert judged["verdict"] == "fail"  # no pair fails the runs
    check = judged["reported"]["teacher_forced_cross_check"]
    assert check["state"] == "unavailable"
    assert check["reason"] == "no paired call to compare"


def test_an_empty_comparison_has_no_positive_item(
    produced: dict[str, Produced], small_set: Any
) -> None:
    def edit(comparison: dict[str, Any], record: dict[str, Any]) -> None:
        comparison["runs"] = []
        record["runs"] = []

    judged, _, _ = small_set(produced, edit=edit)
    assert judged["verdict"] == "fail"

    def states(value: Any) -> list[str]:
        if isinstance(value, dict):
            own = [value["state"]] if "state" in value else []
            return own + [s for inner in value.values() for s in states(inner)]
        if isinstance(value, list):
            return [s for inner in value for s in states(inner)]
        return []

    assert "positive" not in states(judged["reported"])
