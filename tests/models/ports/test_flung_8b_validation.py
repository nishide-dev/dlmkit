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
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

import pytest
import torch

from dlmkit.methods import BoundMethod
from tests.models.ports import compare_flung_8b as compare
from tests.models.ports import flung_validation as v
from tests.models.ports.registered_records import (
    Identity,
    identity_of,
    registered_reference,
)
from tests.support.published_checkpoints import CHECKPOINTS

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


def _write(first: int, count: int) -> dict[str, Any]:
    return {"kind": "write", "positions": [first, count]}


def _steps(first: int, count: int, number: int) -> list[dict[str, Any]]:
    return [{"kind": "step", "positions": [first, count]}] * number


# A prompt of 200 tokens (shift 56, chunks of 72 and 128) and a budget of
# 150 (blocks of 128 and 22).
SETTINGS = {"steps": 8, "stable_stop": 2, "max_new_tokens": 150}
LEGAL = [
    _write(56, 72),
    _write(128, 128),
    *_steps(256, 128, 8),
    _write(256, 128),
    *_steps(384, 22, 3),
]


def test_a_legal_trace_of_the_routine() -> None:
    trace = v.routine_trace(LEGAL, 200, SETTINGS)
    assert trace == v.Trace((8, 3), (128, 22), complete=True)
    assert trace.calls == 8 + 1 + 3
    # A block of all its steps makes no estimate at its last; a block the
    # early stop ends makes one at every step.
    assert trace.estimates(8) == [128] * 7 + [22] * 3
    # Stopped at the end token in the first block: no write, no more blocks.
    stopped = v.routine_trace(LEGAL[:-4], 200, SETTINGS)
    assert stopped == v.Trace((8,), (128,), complete=False)
    assert v.call_counts(LEGAL)["step@256"] == 8


@pytest.mark.parametrize(
    "calls",
    [
        pytest.param([*LEGAL[:10], *LEGAL[11:]], id="the write between blocks removed"),
        pytest.param(LEGAL[1:], id="a prompt chunk removed"),
        pytest.param(
            [*LEGAL[:11], *_steps(384, 128, 3)], id="a wrong length of the last block"
        ),
        pytest.param([*LEGAL, _write(384, 22)], id="a write after the last block"),
        pytest.param([*LEGAL[:11], *_steps(384, 22, 2)], id="an early stop too early"),
        pytest.param(LEGAL[:11], id="written but no next block"),
        pytest.param([], id="no call"),
    ],
)
def test_traces_the_routine_cannot_make_are_refused(calls: list[Any]) -> None:
    assert v.routine_trace(calls, 200, SETTINGS) is None


def test_without_the_early_stop_every_block_runs_every_step() -> None:
    settings = {**SETTINGS, "stable_stop": 0}
    assert v.routine_trace(LEGAL, 200, settings) is None
    full = [*LEGAL[:11], *_steps(384, 22, 8)]
    assert v.routine_trace(full, 200, settings) == v.Trace((8, 8), (128, 22), True)


def test_tensor_descriptions_must_be_well_formed() -> None:
    good = v.describe(torch.ones(2, 3))
    assert good is not None
    assert v.well_formed(good, [2, 3]) and v.well_formed(good, [None, 3])
    assert not v.well_formed(good, [3, 2])
    assert not v.well_formed(good, [2, 3, 1])
    assert not v.well_formed(good, [2, 3], frozenset({"bfloat16"}))
    for broken in (
        None,
        {},
        {**good, "sha256": "0" * 63},
        {**good, "sha256": "A" * 64},
        {**good, "sha256": "z" * 64},
        {**good, "dtype": ""},
        {**good, "dtype": "complex32"},
        {**good, "shape": None},
        {**good, "shape": []},
        {**good, "shape": [2, -3]},
        {**good, "shape": [2, 0]},
        {**good, "shape": [2, 3.0]},
        {**good, "shape": [2, True]},
        {key: value for key, value in good.items() if key != "sha256"},
    ):
        assert not v.well_formed(broken, [None, None])


def test_layouts_must_be_well_formed() -> None:
    good = v.layout(torch.ones(2, 3).t())
    assert v.layout_well_formed(good, [3, 2])
    for broken in (
        {**good, "stride": [1]},
        {**good, "stride": [1, -2]},
        {**good, "stride": [1, 2.0]},
        {**good, "shape": [3]},
        {**good, "contiguous": None},
        {key: value for key, value in good.items() if key != "contiguous"},
        {key: value for key, value in good.items() if key != "dtype"},
        {**good, "dtype": "int64"},
    ):
        assert not v.layout_well_formed(broken, [3, 2])


def test_two_absent_calls_do_not_compare_equal() -> None:
    expected = v.ExpectedCall("write", 0, 3)
    checks = v.compare_call(None, None, expected, v.dimensions(tiny=True), True)
    assert checks == {"reference_well_formed": False, "port_well_formed": False}
    assert v.item("x", checks)["verdict"] == "fail"


def test_determinism_probes_need_their_evidence() -> None:
    record: dict[str, Any] = {"network": {"sky": {"calls": [{"a": 1}]}}}
    record["determinism"] = {
        "network": v.determinism_probe(record, "network", "sky", [{"a": 1}])
    }
    assert all(v.probe_checks(record, "network", "sky").values())
    assert not all(v.probe_checks(record, "network", "bread").values())
    probe = record["determinism"]["network"]
    for broken in (
        {"case": "sky", "equal": True},
        {**probe, "repeat_sha256": v.material_digest([{"a": 2}])},
        {**probe, "separate_execution": False},
        {**probe, "first_sha256": probe["first_sha256"].upper()},
    ):
        record["determinism"]["network"] = broken
        assert not all(v.probe_checks(record, "network", "sky").values())
    # The first recording's digest is recomputed from the record itself.
    record["determinism"]["network"] = probe
    record["network"]["sky"]["calls"][0]["a"] = 3
    assert not all(v.probe_checks(record, "network", "sky").values())
    record["network"]["sky"]["calls"] = []
    assert not all(v.probe_checks(record, "network", "sky").values())


def test_the_ports_generation_probes_do_not_hash_the_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Stop(Exception):
        pass

    class Cache:
        def get_seq_length(self) -> int:
            return 0

        def update(self) -> None:
            pass

    patched: list[bool] = []

    def predict(
        self: Any, state: Any, *, cache: Cache, commit_until: int | None = None
    ) -> Any:
        patched.append("update" in vars(cache))
        raise Stop

    monkeypatch.setattr(BoundMethod, "predict", predict)
    model: Any = SimpleNamespace(network=object())
    state: Any = SimpleNamespace(x=torch.zeros(1, 1))
    other: Any = SimpleNamespace(network=object())
    for with_cache in (False, True):
        with compare.probes(model, [], with_cache=with_cache):
            with pytest.raises(Stop):
                BoundMethod.predict(model, state, cache=cast(Any, Cache()))
            with pytest.raises(SystemExit, match="another model"):
                BoundMethod.predict(other, state, cache=cast(Any, Cache()))
    assert patched == [False, True]


def test_items_fail_with_their_false_checks() -> None:
    passed = v.item("a", {"x": True})
    failed = v.item("b", {"x": True, "y": False})
    assert passed["verdict"] == "pass" and failed["verdict"] == "fail"
    assert failed["reasons"] == ["y is false"]
    assert v.item("c", {})["verdict"] == "fail"
    assert v.summary_of([passed, failed])["verdict"] == "fail"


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


def test_the_registered_total_of_the_published_comparison() -> None:
    assert v.REGISTERED_LENGTHS == PUBLISHED_LENGTHS
    calls = {
        case.name: len(v.expected_calls(case, tiny=False))
        for case in v.network_cases(tiny=False)
    }
    assert calls == {
        "sky": 1 + 3 + 1 + 2,
        "harbour-summary": 2 + 3 + 1 + 2,
        "library-256": 2 + 3 + 1 + 2,
        "long-context": 126 + 3 + 1 + 2,
    }
    checks = len(v.check_names_of(tiny=False))
    # Six prompts, four answers, the end token, the weights file, the
    # files, the tensors, the generator, the autocast, the sampler's
    # defaults, four determinism probes and the clean code.
    assert checks == 6 + 4 + 1 + 1 + 1 + 1 + 1 + 1 + 1 + 4 + 1 == 22
    network = sum(calls.values()) + len(calls)
    assert network == 155 + 4 == 159
    assert len(v.generation_cases(tiny=False)) == 8
    assert v.registered_total(tiny=False) == 22 + 159 + 8 == 189
    # The longest case runs last among the network cases.
    assert v.network_cases(tiny=False)[-1].prompt == "long-context"


def test_the_registered_total_of_the_tiny_comparison() -> None:
    assert v.registered_total(tiny=True) == 50


def test_the_overall_verdict_needs_the_registered_number_of_items(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = json.loads(FIXTURE.read_text())
    total = v.registered_total(tiny=True)
    monkeypatch.setattr(v, "registered_total", lambda tiny: total + 1)
    overall = v.judge(record, record, tiny=True)["summary"]["overall"]
    assert overall["judged"] == total and overall["verdict"] == "fail"


def test_a_run_with_allow_dirty_fails_the_registered_verdict() -> None:
    clean = {"commit": "a" * 40, "clean": True, "allow_dirty": False}
    dirty = {"commit": "a" * 40, "clean": False, "allow_dirty": True}

    registered = registered_reference(v.NAME)
    record: Identity | None = registered

    def clean_code(reference: dict[str, Any], port: dict[str, Any]) -> str:
        items = v.judge_checks({"code": reference}, {"code": port}, False, record)
        (entry,) = [e for e in items if e["item"] == "checks/clean_code"]
        return entry["verdict"]

    assert clean_code(clean, clean) == "pass"
    assert clean_code(dirty, clean) == "fail"
    assert clean_code(clean, dirty) == "fail"
    assert clean_code(clean, {**clean, "allow_dirty": True}) == "fail"
    assert clean_code({}, clean) == "fail"
    # The record may come from another commit; the port must name its own.
    assert clean_code({**clean, "commit": "b" * 40}, clean) == "pass"
    assert clean_code(clean, {**clean, "commit": ""}) == "fail"
    for other in (None, {**registered, "sha256": "0" * 64}, {**registered, "size": 1}):
        record = other
        assert clean_code(clean, clean) == "fail"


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


def test_the_weights_file_is_hashed_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "model.safetensors"
    path.write_bytes(b"weights")
    digest = v.file_sha256(path)
    monkeypatch.setattr(v, "WEIGHT_SIZE", 7)
    monkeypatch.setattr(v, "WEIGHT_SHA256", digest)
    found = v.check_weight_file(path)
    assert found == {"file": v.WEIGHT_FILE, "sha256": digest, "size": 7, "hashed": True}
    # The same size and another content: no file name stands for the bytes.
    path.write_bytes(b"weighty")
    with pytest.raises(SystemExit, match="SHA-256"):
        v.check_weight_file(path)
    path.write_bytes(b"weight")
    with pytest.raises(SystemExit, match="bytes"):
        v.check_weight_file(path)


def test_the_ports_configuration_and_tokenizer_files_are_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = {}
    pins = dict(v.PUBLISHER_FILES)
    for name in v.PORT_FILES:
        paths[name] = tmp_path / name
        paths[name].write_text(name)
        pins[name] = v.file_sha256(paths[name])
    monkeypatch.setattr(v, "PUBLISHER_FILES", pins)
    assert v.check_files(paths) == {name: pins[name] for name in v.PORT_FILES}
    paths["vocab.json"].write_text("another")
    with pytest.raises(SystemExit, match=r"vocab\.json"):
        v.check_files(paths)
    del paths["vocab.json"]
    with pytest.raises(SystemExit, match=r"vocab\.json"):
        v.check_files(paths)


def test_the_default_dtype_must_be_float32() -> None:
    v.check_default_dtype()
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        with pytest.raises(SystemExit, match="float32"):
            v.check_default_dtype()
    finally:
        torch.set_default_dtype(previous)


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
    assert "model.embed_table.weight" in names
    assert "model.blocks.33.attn.proj.weight" in names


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


@pytest.mark.recorded_cpu
def test_the_port_meets_the_publishers_tiny_record(tiny: dict[str, Any]) -> None:
    result = tiny["comparison"]
    v.check_result(result)
    overall = result["summary"]["overall"]
    assert overall["verdict"] == "pass" and overall["failed"] == 0
    assert overall["judged"] == overall["registered"] == v.registered_total(tiny=True)
    names = [entry["item"] for entry in result["checks"]]
    assert names == v.check_names_of(tiny=True)
    # Every layer's keys and values and the attention's layouts are judged,
    # and the autocast in effect inside every call.
    judged = [entry for entry in result["network"] if entry["role"] == "judged"]
    calls = [entry for entry in judged if not entry["item"].endswith("/calls")]
    assert calls and all(
        {"keys_and_values_equal", "attention_layouts_equal", "autocast_equal"}
        <= set(entry["checks"])
        for entry in calls
    )
    assert {entry["item"] for entry in result["generation"]} == {
        f"generation/{case.name}" for case in v.generation_cases(tiny=True)
    }


def _verdicts(reference: dict[str, Any], port: dict[str, Any]) -> dict[str, Any]:
    judged = v.judge(reference, port, tiny=True)
    items = judged["checks"] + judged["network"] + judged["generation"]
    return {
        "failed": {e["item"] for e in items if e["verdict"] == "fail"},
        "overall": judged["summary"]["overall"],
    }


def _call(record: dict[str, Any], case: str, index: int) -> dict[str, Any]:
    return record["network"][case]["calls"][index]


def _step(record: dict[str, Any]) -> dict[str, Any]:
    return _call(record, "sky", 1)


# Each removes or empties one kind of material from a record, and names the
# item that must then fail.
MUTATIONS: dict[str, tuple[Any, str]] = {
    "network case": (
        lambda r: r["network"].pop("library-256"),
        "network/library-256/calls",
    ),
    "network calls": (
        lambda r: r["network"]["sky"]["calls"].clear(),
        "network/sky/calls",
    ),
    "one call": (
        lambda r: r["network"]["sky"]["calls"].pop(),
        "network/sky/006/step@256",
    ),
    "a call's keys and values": (
        lambda r: _call(r, "sky", 0)["cache"].clear(),
        "network/sky/000/write@81",
    ),
    "one layer": (
        lambda r: _call(r, "sky", 0)["cache"].pop(),
        "network/sky/000/write@81",
    ),
    "a layer's keys": (
        lambda r: _call(r, "sky", 0)["cache"][0].pop("keys"),
        "network/sky/000/write@81",
    ),
    "a call's layouts": (
        lambda r: _call(r, "sky", 0)["attention"].clear(),
        "network/sky/000/write@81",
    ),
    "a step's estimate": (
        lambda r: _step(r).pop("estimate"),
        "network/sky/001/step@128",
    ),
    "a call's logits": (
        lambda r: _step(r)["logits"].pop("sha256"),
        "network/sky/001/step@128",
    ),
    "a call's autocast": (
        lambda r: _step(r).pop("autocast"),
        "network/sky/001/step@128",
    ),
    "a call's input": (
        lambda r: _step(r)["inputs"].pop("self_condition"),
        "network/sky/001/step@128",
    ),
    "generation run": (
        lambda r: r["generation"].pop("sky.default"),
        "generation/sky.default",
    ),
    "generation calls": (
        lambda r: r["generation"]["sky.default"]["calls"].clear(),
        "generation/sky.default",
    ),
    "generation estimates": (
        lambda r: r["generation"]["sky.default"]["estimates"].clear(),
        "generation/sky.default",
    ),
    "one generation estimate": (
        lambda r: r["generation"]["sky.default"]["estimates"].pop(),
        "generation/sky.default",
    ),
    "generation tables": (
        lambda r: r["generation"]["sky.default"]["tables"].clear(),
        "generation/sky.default",
    ),
    "prompt": (lambda r: r["prompts"].pop("bread"), "checks/prompt/bread"),
    "answer": (lambda r: r["answers"].pop("harbour"), "checks/answer/harbour"),
    "tensors": (lambda r: r["tensors"].clear(), "checks/tensors"),
    "generator": (lambda r: r.pop("generator"), "checks/generator"),
    "weights": (lambda r: r["weights"].pop("sha256"), "checks/weights_file"),
    "determinism": (
        lambda r: r["determinism"].pop("generation"),
        "checks/determinism/reference/generation",
    ),
}


@pytest.mark.parametrize("side", ["reference", "port"])
@pytest.mark.parametrize("material", sorted(MUTATIONS))
def test_missing_or_empty_material_fails_on_either_side(
    tiny: dict[str, Any], side: str, material: str
) -> None:
    mutate, failing = MUTATIONS[material]
    reference = copy.deepcopy(tiny["reference"])
    port = copy.deepcopy(tiny["port"])
    if material == "tensors" and side == "reference":
        failing = "checks/tensors"
    if material == "determinism" and side == "port":
        failing = "checks/determinism/port/generation"
    mutate(reference if side == "reference" else port)
    found = _verdicts(reference, port)
    assert failing in found["failed"]
    assert found["overall"]["verdict"] == "fail"
    # The items come from the registry: none is lost with the material.
    assert found["overall"]["judged"] == v.registered_total(tiny=True)


def test_an_autocast_off_inside_the_calls_fails(tiny: dict[str, Any]) -> None:
    reference = copy.deepcopy(tiny["reference"])
    port = copy.deepcopy(tiny["port"])
    for record in (reference, port):
        for run in record["generation"].values():
            for call in run["calls"]:
                call["autocast"] = {"enabled": False, "dtype": None}
    assert "checks/autocast" in _verdicts(reference, port)["failed"]


@pytest.mark.recorded_cpu
def test_a_changed_logit_fails_its_call(tiny: dict[str, Any]) -> None:
    reference = copy.deepcopy(tiny["reference"])
    _call(reference, "sky", 2)["logits"]["sha256"] = "0" * 64
    # The record's material changed, so the first recording's digest of the
    # determinism probe (the sky case) no longer matches either.
    assert _verdicts(reference, tiny["port"])["failed"] == {
        "network/sky/002/step@128",
        "checks/determinism/reference/network",
    }


@pytest.mark.recorded_cpu
def test_a_changed_key_fails_its_call(tiny: dict[str, Any]) -> None:
    reference = copy.deepcopy(tiny["reference"])
    _call(reference, "library-256", 0)["cache"][1]["keys"]["sha256"] = "0" * 64
    assert _verdicts(reference, tiny["port"])["failed"] == {
        "network/library-256/000/write@0"
    }


@pytest.mark.recorded_cpu
def test_an_extra_call_fails_the_case(tiny: dict[str, Any]) -> None:
    reference = copy.deepcopy(tiny["reference"])
    calls = reference["network"]["sky"]["calls"]
    calls.append(copy.deepcopy(calls[-1]))
    assert _verdicts(reference, tiny["port"])["failed"] == {
        "network/sky/calls",
        "checks/determinism/reference/network",
    }


@pytest.mark.recorded_cpu
def test_a_changed_generation_call_is_located(tiny: dict[str, Any]) -> None:
    reference = copy.deepcopy(tiny["reference"])
    run = reference["generation"]["sky.default"]
    run["calls"][10]["logits"]["sha256"] = "0" * 64
    (entry,) = [
        item
        for item in v.judge_generation(reference, tiny["port"], tiny=True)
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
        for item in v.judge_generation(reference, tiny["port"], tiny=True)
        if item["item"] == "generation/harbour-summary.default"
    ]
    assert entry["verdict"] == "fail"
    assert entry["checks"]["tokens_equal"] is False
    prompt = len(run["prompt_ids"])
    assert entry["first_differing_token"] == prompt + 3


# --- the kept records of the run on the published weights ----------------------

MANIFEST = FIXTURE.with_name(f"{v.NAME}.records-manifest.json")
RECORDS = {
    "reference": "outputs/flung-8b/reference/reference.json",
    "port": "outputs/flung-8b/comparison/port.json",
    "comparison": "outputs/flung-8b/comparison/comparison.json",
}


def _manifest() -> dict[str, Any]:
    return json.loads(MANIFEST.read_text())


def test_the_records_manifest_lists_the_kept_records() -> None:
    manifest = _manifest()
    assert set(manifest) == {"code_commit", "description", "summary", "files"}
    assert len(manifest["code_commit"]) == 40
    assert {entry["role"]: entry["path"] for entry in manifest["files"]} == RECORDS
    for entry in manifest["files"]:
        assert set(entry) == {"path", "role", "sha256", "size"}
        assert v.digest_well_formed(entry["sha256"])
        assert entry["size"] > 0
    overall = manifest["summary"]["overall"]
    assert overall["verdict"] == "pass" and overall["failed"] == 0
    assert overall["judged"] == overall["registered"] == v.registered_total(tiny=False)


def test_the_compared_files_are_the_ones_the_table_pins() -> None:
    (row,) = [row for row in CHECKPOINTS if row["name"] == v.NAME]
    assert row["revision"] == v.REVISION


@pytest.mark.experiment_records
def test_the_kept_records_give_the_manifest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from tests.experiment_records import VARIABLE, mismatches

    manifest = _manifest()
    base = Path(os.environ[VARIABLE])
    assert mismatches(base, manifest["files"]) == []
    paths = {entry["role"]: base / entry["path"] for entry in manifest["files"]}
    files = {role: json.loads(path.read_text()) for role, path in paths.items()}
    comparison, reference, port = (
        files["comparison"],
        files["reference"],
        files["port"],
    )
    v.check_result(comparison)
    # The judgement made again from the two sides' records. It was made when the
    # code item asked for one commit instead of the registered record, which is
    # now that of the later comparison.
    identity = identity_of(paths["reference"].read_bytes())
    monkeypatch.setattr(v, "registered_reference", lambda _: identity)
    judged = v.judge(reference, port, tiny=False, identity=identity)
    for section in ("network", "generation"):
        assert comparison[section] == judged[section]
    for before, now in zip(comparison["checks"], judged["checks"], strict=True):
        if before["item"] == "checks/clean_code":
            assert before["checks"]["same_commit"] is True
            before = {**before, "checks": now["checks"]}
        assert before == now
    assert comparison["summary"] == judged["summary"] == manifest["summary"]
    assert comparison["reference"]["sha256"] == v.file_sha256(paths["reference"])
    assert comparison["port"]["sha256"] == v.file_sha256(paths["port"])
    for record in (reference, port, comparison):
        assert record["schema"] == v.SCHEMA and record["mode"] == "published"
        assert record["code"] == {
            "commit": manifest["code_commit"],
            "clean": True,
            "allow_dirty": False,
        }
    assert reference["repository"] == v.REPOSITORY
    assert reference["revision"] == v.REVISION
    assert reference["weights"]["sha256"] == v.WEIGHT_SHA256


@pytest.mark.experiment_records
def test_the_kept_reference_gives_the_ignored_tensors_digests() -> None:
    """Those that ``compare_8b.py`` pins."""
    from tests.experiment_records import VARIABLE, mismatches

    (entry,) = (e for e in _manifest()["files"] if e["role"] == "reference")
    base = Path(os.environ[VARIABLE])
    assert mismatches(base, [entry]) == []
    reference = json.loads((base / entry["path"]).read_text())
    held = {"flung-8b": reference["tensors"]}
    file = Path(__file__).parent / "references" / "8b.ignored-tensors.json"
    kept = json.loads(file.read_text())["families"]["flung"]
    assert kept["source"]["sha256"] == entry["sha256"]
    assert set(kept["checkpoints"]) == set(held)
    for key, tensors in kept["checkpoints"].items():
        for name, pin in tensors.items():
            assert held[key][name] == pin["bfloat16_sha256"]


def _drop_step(run: dict[str, Any], port: bool) -> None:
    """Remove the last step call of the first block (and on the port's
    side one function evaluation), leaving the estimates as they are."""
    calls = run["calls"]
    last = max(
        i
        for i, c in enumerate(calls)
        if c["positions"][0] == 128 and c["kind"] == "step"
    )
    del calls[last]
    if port:
        run["nfe"] -= 1


def test_a_step_removed_from_both_sides_fails(tiny: dict[str, Any]) -> None:
    reference = copy.deepcopy(tiny["reference"])
    port = copy.deepcopy(tiny["port"])
    name = "sky.steps-32-no-early-stop"
    _drop_step(reference["generation"][name], port=False)
    _drop_step(port["generation"][name], port=True)
    (entry,) = [
        e
        for e in v.judge_generation(reference, port, tiny=True)
        if e["item"] == f"generation/{name}"
    ]
    assert entry["verdict"] == "fail"
    assert entry["checks"]["reference_legal_trace"] is False
    assert entry["checks"]["port_legal_trace"] is False


@pytest.mark.parametrize("side", ["reference", "port"])
@pytest.mark.parametrize(
    "change",
    ["a write removed", "a prompt chunk removed", "a wrong block length"],
)
def test_an_illegal_generation_trace_fails_on_its_side(
    tiny: dict[str, Any], side: str, change: str
) -> None:
    records = {
        "reference": copy.deepcopy(tiny["reference"]),
        "port": copy.deepcopy(tiny["port"]),
    }
    run = records[side]["generation"]["harbour-summary.default"]
    calls = run["calls"]
    if change == "a write removed":
        index = max(i for i, c in enumerate(calls) if c["kind"] == "write")
        del calls[index]
    elif change == "a prompt chunk removed":
        del calls[0]
    else:
        for call in calls:
            if call["kind"] == "step" and call["positions"][1] == 22:
                call["positions"] = [call["positions"][0], 21]
    if side == "port":
        run["nfe"] = len(calls)
    (entry,) = [
        e
        for e in v.judge_generation(records["reference"], records["port"], tiny=True)
        if e["item"] == "generation/harbour-summary.default"
    ]
    assert entry["verdict"] == "fail"
    assert entry["checks"][f"{side}_legal_trace"] is False
    other = "port" if side == "reference" else "reference"
    assert entry["checks"][f"{other}_legal_trace"] is True


@pytest.mark.parametrize("side", ["reference", "port"])
@pytest.mark.parametrize(
    "change",
    [
        "empty shape",
        "negative size",
        "unknown dtype",
        "uppercase digest",
        "layout strides of another rank",
        "layout without contiguity",
        "layout without dtype",
    ],
)
def test_malformed_descriptions_fail_even_when_both_sides_match(
    tiny: dict[str, Any], side: str, change: str
) -> None:
    records = {
        "reference": copy.deepcopy(tiny["reference"]),
        "port": copy.deepcopy(tiny["port"]),
    }
    targets = [records["reference"], records["port"]]
    for record in targets:
        call = record["network"]["sky"]["calls"][0]
        keys = call["cache"][0]["keys"]
        query = call["attention"][0]["query"]
        if change == "empty shape":
            keys["shape"] = []
        elif change == "negative size":
            keys["shape"] = [1, -4, 47, 16]
        elif change == "unknown dtype":
            keys["dtype"] = "float8"
        elif change == "uppercase digest":
            keys["sha256"] = keys["sha256"].upper()
        elif change == "layout strides of another rank":
            query["stride"] = query["stride"][:-1]
        elif change == "layout without contiguity":
            del query["contiguous"]
        else:
            del query["dtype"]
    found = _verdicts(records["reference"], records["port"])
    assert "network/sky/000/write@81" in found["failed"]
