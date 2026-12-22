"""The pure parts of the FLUNG 8B comparison scripts (the cases, the inputs,
the judgement, the record schema and the guards) and the ``compare`` command
on the tiny seeded checkpoint on the CPU, against the publisher's record of
the same tiny run (``references/flung-8b-validation.tiny.json``, written by
``generate_flung_8b_references.py --tiny`` with the publisher's code, which
this repository does not hold)."""

import copy
import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
import torch

from tests.models.ports import compare_flung_8b as compare
from tests.models.ports import flung_validation as v

FIXTURE = compare.TINY_REFERENCE


# --- the cases ----------------------------------------------------------------------


def test_case_names_are_unique_and_name_known_prompts() -> None:
    v.check_names()


def test_the_cases_cover_the_registered_forms() -> None:
    lengths = {prompt.name: prompt.length for prompt in v.PROMPTS}
    # A prompt of exactly two blocks (no shift), and one at the top of the
    # context.
    assert lengths["library-256"] == 256
    assert lengths["long-context"] == 16100
    assert {setting.name: setting.overrides() for setting in v.SETTINGS} == {
        "default": {},
        "steps-32-no-early-stop": {"steps": 32, "stable_stop": 0},
    }
    assert len(v.generation_cases(tiny=False)) == 8
    assert [
        step.estimate for step in (*v.STEPS_BEFORE_WRITE, *v.STEPS_AFTER_WRITE)
    ] == [
        False,
        True,
        True,
        False,
        True,
    ]
    assert v.block_length(2) < v.BLOCK


@pytest.mark.parametrize(
    ("length", "expected"),
    [
        (19, [(0, 19)]),
        (251, [(0, 123), (123, 251)]),
        (256, [(0, 128), (128, 256)]),
        (300, [(0, 44), (44, 172), (172, 300)]),
    ],
)
def test_the_prompt_is_written_in_chunks_of_the_shifted_grid(
    length: int, expected: list[tuple[int, int]]
) -> None:
    assert v.chunks(length) == expected
    assert all((end + v.shift(length)) % v.BLOCK == 0 for _, end in expected[:-1])


@pytest.mark.parametrize("prompt", [p for p in v.PROMPTS if p.tiny_length is not None])
def test_tiny_prompts_have_their_exact_length(prompt: v.Prompt) -> None:
    ids = v.prompt_ids(v.TinyTokenizer(v.TINY.vocab), prompt, tiny=True)
    assert len(ids) == prompt.tiny_length


def test_the_step_states_are_seeded_and_on_the_path() -> None:
    step = v.STEPS_BEFORE_WRITE[1]
    first = v.step_state(3, step, 7, 16)
    assert torch.equal(first, v.step_state(3, step, 7, 16))
    assert not torch.equal(first, v.step_state(4, step, 7, 16))
    time, target = v.step_times(step.grid_index)
    grid = v.cases.grid_times(v.GRID_STEPS)
    # The backtrack moves the time up from the grid's time.
    assert grid[step.grid_index] <= time <= 1.0
    assert target == grid[step.grid_index + 1]
    assert torch.tensor(time, dtype=torch.float32).item() == time


# --- describing and judging ----------------------------------------------------------


def test_presented_inputs_match_the_routines_dtype_only_when_exact() -> None:
    exact = torch.tensor([[1.0, 0.5, -2.0]])
    assert v.input_equal(
        v.describe(exact.to(torch.bfloat16)), v.describe_presented(exact)
    )
    assert v.input_equal(v.describe(exact), v.describe_presented(exact))
    inexact = torch.tensor([[1.0 + 2.0**-12]])
    presented = v.describe_presented(inexact)
    assert presented is not None and presented["bfloat16"] is None
    assert not v.input_equal(v.describe(inexact.to(torch.bfloat16)), presented)
    assert v.input_equal(None, None)
    assert not v.input_equal(v.describe(exact), None)


def test_the_routines_output_maps_to_the_ports_tokens() -> None:
    tokens, length = v.expected_tokens([1, 2], [5, 9, 6, 7], [5], 9, 0, 8)
    assert (tokens, length) == ([1, 2, 5, 9, 0, 0, 0, 0], 4)
    tokens, length = v.expected_tokens([1, 2], [5, 6, 7], [5, 6, 7], 9, 0, 5)
    assert (tokens, length) == ([1, 2, 5, 6, 7], 5)


def test_calls_are_counted_by_kind_and_block() -> None:
    calls = [
        {"kind": "write", "positions": [5, 3]},
        {"kind": "step", "positions": [8, 4]},
        {"kind": "step", "positions": [8, 4]},
        {"kind": "step", "positions": [12, 4]},
    ]
    assert v.call_counts(calls) == {"write@5": 1, "step@8": 2, "step@12": 1}
    assert v.early_stopped_blocks(calls, steps=2) == 1


def test_a_missing_call_fails_every_check() -> None:
    assert v.compare_call(None, {"kind": "write"}) == {"present_on_both_sides": False}


def test_items_fail_with_their_false_checks() -> None:
    passed = v.item("a", {"x": True})
    failed = v.item("b", {"x": True, "y": False})
    assert passed["verdict"] == "pass" and failed["verdict"] == "fail"
    assert failed["reasons"] == ["y is false"]
    assert v.summary_of([passed, failed])["verdict"] == "fail"


# --- the guards ---------------------------------------------------------------------


def test_a_record_of_another_schema_or_kind_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "reference.json"
    path.write_text(json.dumps({"schema": v.SCHEMA - 1, "kind": "reference"}))
    with pytest.raises(SystemExit, match="schema"):
        v.load_record(path, "reference")
    path.write_text(json.dumps({"schema": v.SCHEMA, "kind": "port"}))
    with pytest.raises(SystemExit, match="not a reference one"):
        v.load_record(path, "reference")
    with pytest.raises(SystemExit, match="no reference"):
        v.load_record(tmp_path / "missing.json", "reference")


def test_the_environment_guard_refuses_differences_and_missing_fields() -> None:
    here = v.environment(torch.device("cpu"))
    v.check_environment(here, copy.deepcopy(here))
    other = copy.deepcopy(here)
    other["compared_versions"]["torch"] = "0.0.0"
    with pytest.raises(SystemExit, match="compared_versions"):
        v.check_environment(here, other)
    missing = {key: value for key, value in here.items() if key != "cudnn"}
    with pytest.raises(SystemExit, match="cudnn"):
        v.check_environment(here, missing)
    with pytest.raises(SystemExit, match="settings"):
        v.check_torch_settings({"threads": 1}, {"threads": 2})


def test_the_weights_are_found_through_the_cache_links(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    content = b"weights"
    store = tmp_path / "store"
    store.write_bytes(content)
    blob = tmp_path / "blob-sha"
    blob.symlink_to(store)
    snapshot = tmp_path / "model.safetensors"
    snapshot.symlink_to(blob)
    monkeypatch.setattr(v, "WEIGHT_SIZE", len(content))
    monkeypatch.setattr(v, "WEIGHT_SHA256", "blob-sha")
    assert v.check_weight_file(snapshot)["size"] == len(content)
    monkeypatch.setattr(v, "WEIGHT_SHA256", "another")
    with pytest.raises(SystemExit, match="not the pinned file"):
        v.check_weight_file(snapshot)


def test_a_token_in_the_environment_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HF_TOKEN", "x")
    with pytest.raises(SystemExit, match="HF_TOKEN"):
        v.check_no_token()


def test_a_published_run_needs_exactly_one_visible_gpu() -> None:
    assert v.device_for(tiny=True) == torch.device("cpu")
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "device_count", return_value=2),
        pytest.raises(SystemExit, match="one GPU"),
    ):
        v.device_for(tiny=False)


def test_peak_memory_initialises_cuda_before_resetting() -> None:
    order: list[str] = []
    with (
        mock.patch.object(torch.cuda, "init", side_effect=lambda: order.append("init")),
        mock.patch.object(
            torch.cuda,
            "reset_peak_memory_stats",
            side_effect=lambda device: order.append("reset"),
        ),
    ):
        v.PeakMemory([torch.device("cuda", 0)])
    assert order == ["init", "reset"]


def test_the_ports_names_cover_the_published_tensors() -> None:
    from tests.models.ports.test_flung_published import PUBLISHED_SHAPES

    names = {compare.port_name(name) for name in PUBLISHED_SHAPES}
    assert None in names
    assert "representation.embedding.weight" in names
    assert "network.blocks.33.attention_out.weight" in names


# --- the tiny comparison ------------------------------------------------------------


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, Any]]:
    """``compare --tiny`` against the publisher's tiny record. The record's
    environment is the one it was made in; the guard that requires the same
    one is tested above, and here only the mode is required."""
    output = tmp_path_factory.mktemp("comparison")
    threads = torch.get_num_threads()
    tf32 = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    args = compare.parser().parse_args(
        ["compare", "--tiny", "--reference", str(FIXTURE), "--output", str(output)]
    )
    reference = json.loads(FIXTURE.read_text())

    def mode_only(record: Any, tiny: bool, device: torch.device) -> None:
        assert record["mode"] == "tiny" and tiny

    try:
        with (
            mock.patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}),
            mock.patch.object(compare, "check_against_reference", mode_only),
        ):
            compare.compare(args)
    finally:
        torch.set_num_threads(threads)
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
    yield {
        "reference": reference,
        "port": json.loads((output / "port.json").read_text()),
        "comparison": json.loads((output / "comparison.json").read_text()),
    }


def test_the_tiny_reference_was_made_by_the_publishers_code() -> None:
    record = json.loads(FIXTURE.read_text())
    assert record["schema"] == v.SCHEMA and record["mode"] == "tiny"
    assert record["publisher_files"] == v.PUBLISHER_FILES
    assert record["determinism"]["network"]["equal"]
    assert record["determinism"]["generation"]["equal"]


def test_the_port_meets_the_publishers_tiny_record(tiny: dict[str, Any]) -> None:
    result = tiny["comparison"]
    v.check_result(result)
    assert result["summary"]["overall"]["verdict"] == "pass"
    assert result["summary"]["overall"]["failed"] == 0
    names = [entry["item"] for entry in result["checks"]]
    for expected in (
        "checks/weights",
        "checks/generator",
        "checks/autocast",
        "checks/sampler_defaults",
        "checks/determinism/reference/generation",
        "checks/determinism/port/network",
    ):
        assert expected in names
    kinds = {
        entry["item"].rsplit("/", 1)[-1].split("@")[0] for entry in result["network"]
    }
    assert {"write", "step"} <= kinds
    # Every layer's keys and values and the attention's layouts are judged.
    judged = [
        entry
        for entry in result["network"]
        if "keys_and_values_equal" in entry["checks"]
    ]
    assert judged and all(
        "attention_layouts_equal" in entry["checks"] for entry in judged
    )
    assert {entry["item"] for entry in result["generation"]} == {
        f"generation/{case.name}" for case in v.generation_cases(tiny=True)
    }


def _judged(items: list[dict[str, Any]]) -> dict[str, str]:
    return {
        entry["item"]: entry["verdict"] for entry in items if entry["role"] == "judged"
    }


def test_a_changed_logit_fails_its_call(tiny: dict[str, Any]) -> None:
    reference = copy.deepcopy(tiny["reference"])
    call = reference["network"]["sky"]["calls"][2]
    call["logits"]["sha256"] = "0" * 64
    found = _judged(compare.judge_network(tiny["port"], reference))
    failed = [name for name, verdict in found.items() if verdict == "fail"]
    assert failed == ["network/sky/002/step@128"]


def test_a_changed_key_fails_its_call(tiny: dict[str, Any]) -> None:
    reference = copy.deepcopy(tiny["reference"])
    reference["network"]["library-256"]["calls"][0]["cache"][1]["keys"]["sha256"] = (
        "0" * 64
    )
    found = _judged(compare.judge_network(tiny["port"], reference))
    assert [name for name, verdict in found.items() if verdict == "fail"] == [
        "network/library-256/000/write@0"
    ]


def test_missing_calls_and_cases_fail(tiny: dict[str, Any]) -> None:
    reference = copy.deepcopy(tiny["reference"])
    reference["network"]["sky"]["calls"].append(
        copy.deepcopy(reference["network"]["sky"]["calls"][-1])
    )
    port = copy.deepcopy(tiny["port"])
    del port["network"]["long-context"]
    found = _judged(compare.judge_network(port, reference))
    assert found["network/sky/calls"] == "fail"
    assert found["network/sky/007/step@256"] == "fail"
    assert found["network/long-context/calls"] == "fail"
    del port["generation"]["sky.default"]
    runs = _judged(compare.judge_generation(port, reference))
    assert runs["generation/sky.default"] == "fail"


def test_a_changed_generation_call_is_located(tiny: dict[str, Any]) -> None:
    reference = copy.deepcopy(tiny["reference"])
    run = reference["generation"]["sky.default"]
    run["calls"][10]["logits"]["sha256"] = "0" * 64
    (entry,) = [
        item
        for item in compare.judge_generation(tiny["port"], reference)
        if item["item"] == "generation/sky.default"
    ]
    assert entry["verdict"] == "fail"
    assert entry["first_differing_call"] == 10
    assert entry["reasons"] == ["calls_equal is false"]


def test_changed_tokens_fail_the_run(tiny: dict[str, Any]) -> None:
    reference = copy.deepcopy(tiny["reference"])
    run = reference["generation"]["harbour-summary.default"]
    run["result"]["ids"][3] += 1
    run["result"]["reply_ids"] = run["result"]["ids"]
    (entry,) = [
        item
        for item in compare.judge_generation(tiny["port"], reference)
        if item["item"] == "generation/harbour-summary.default"
    ]
    assert entry["verdict"] == "fail"
    assert entry["checks"]["tokens_equal"] is False
    prompt = len(run["prompt_ids"])
    assert entry["first_differing_token"] == prompt + 3


def test_the_checkpoint_is_not_validated_until_a_comparison_is_kept() -> None:
    from dlmkit.models.flung.published import FORMAT

    (checkpoint,) = FORMAT.checkpoints
    assert checkpoint.name == v.NAME
    manifest = FIXTURE.with_name(f"{v.NAME}.records-manifest.json")
    assert checkpoint.validated is manifest.is_file()


# The prompts' lengths on the published weights, made with the published
# tokenizer (the documented registration states them and the counts below).
PUBLISHED_LENGTHS = {
    "sky": 19,
    "bread": 18,
    "rivers": 28,
    "harbour-summary": 251,
    "library-256": 256,
    "long-context": 16100,
}


def test_the_registered_counts_follow_from_the_cases() -> None:
    steps = len(v.STEPS_BEFORE_WRITE) + len(v.STEPS_AFTER_WRITE)
    calls = sum(
        len(v.chunks(PUBLISHED_LENGTHS[case.prompt])) + steps + 1
        for case in v.network_cases(tiny=False)
    )
    assert calls == 155
    checks = len(v.PROMPTS) + len({case.answer for case in v.NETWORK_CASES}) + 5 + 4
    network = calls + len(v.network_cases(tiny=False))
    generation = len(v.generation_cases(tiny=False))
    assert (checks, network, generation) == (19, 159, 8)
    assert checks + network + generation == 186
    for name, length in PUBLISHED_LENGTHS.items():
        prompt = v.PROMPT_NAMES[name]
        assert prompt.length in (None, length)
