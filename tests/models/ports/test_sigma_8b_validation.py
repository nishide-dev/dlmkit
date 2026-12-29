"""The pure parts of the Nemotron-Labs-Sigma 8B comparison scripts (the
registry, the inputs, the judgement, the record schema and the guards) and
the ``compare`` command on the tiny seeded checkpoints on the CPU, against
the publisher's record of the same tiny run
(``references/nemotron-labs-sigma-8b-validation.tiny.json``, written by
``generate_sigma_8b_references.py --tiny`` with the publisher's code, which
this repository does not hold)."""

import copy
import json
import os
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
import torch

from tests.models.ports import compare_sigma_8b as compare
from tests.models.ports import sigma_cases as cases
from tests.models.ports import sigma_validation as v
from tests.models.ports.registered_records import (
    Identity,
    identity_of,
    registered_reference,
)
from tests.support.published_checkpoints import CHECKPOINTS

FIXTURE = compare.TINY_REFERENCE


# --- the registry ------------------------------------------------------------------


def test_run_names_are_unique_and_the_probes_name_registered_material() -> None:
    v.check_names()


def test_the_sets_are_the_registered_settings() -> None:
    g1, g2, g3 = v.SETS
    # The Instruct model card's example, as the publisher's arguments.
    assert dict(g1.arguments) == {
        "steps": 32,
        "block_length": 32,
        "sampler": "ddim",
        "time_schedule": "log_snr",
        "guidance_scale": 3.0,
        "score_temp": 0.3,
    }
    # The publisher's defaults, and the distilled checkpoint's own: no
    # setting is given to the publisher's routine.
    assert dict(g2.arguments) == {} and dict(g3.arguments) == {}
    assert (g2.method, g2.steps, g2.block, g2.guidance, g2.score_temp) == (
        "ddpm",
        32,
        64,
        1.0,
        0.75,
    )
    assert (g3.method, g3.steps, g3.block, g3.guidance, g3.score_temp) == (
        "fresh_x0",
        4,
        32,
        1.0,
        1.0,
    )
    assert [run.name for run in v.RUNS] == [
        "G1.chat",
        "G1.code",
        "G2.chat",
        "G2.code",
        "G3.chat",
        "G3.code",
    ]
    assert v.default_sampler_settings(v.INSTRUCT) == g2.port_sampler(128)
    assert v.default_sampler_settings(v.DISTILLED) == g3.port_sampler(128)


def test_the_prompts_take_the_chat_template_only_on_the_instruct_model() -> None:
    words = v.TinyWords(384, bos=True)
    chat, code = v.PROMPTS
    assert v.prompt_ids(words, v.INSTRUCT, chat)[0] == 2
    assert v.prompt_ids(words, v.INSTRUCT, code)[0] == 1
    assert v.prompt_ids(words, v.DISTILLED, chat)[0] == 1
    raw = v.TinyWords(384, bos=False)
    assert v.prompt_ids(raw, v.INSTRUCT, code) == raw.raw(code.text)


def test_the_network_cases_inputs_are_seeded() -> None:
    for step in v.NETWORK_STEPS:
        z = v.network_state(step)
        assert z.dtype == torch.float64 and z.shape == (1, v.BLOCK, 16)
        assert torch.equal(z, v.network_state(step))
        gamma = v.network_gamma(step)
        assert gamma.dtype == torch.float64 and gamma.tolist() == [step.gamma]
        estimate = v.network_estimate(step)
        assert (estimate is not None) == step.estimate
        if estimate is not None:
            assert estimate.dtype == torch.float32
            assert bool((estimate.norm(dim=-1) < 1).all())
    first, second, _ = v.NETWORK_STEPS
    assert not torch.equal(v.network_state(first), v.network_state(second))
    # Two guided steps before the write, one unguided step after it.
    assert [step.guidance for step in v.NETWORK_STEPS] == [3.0, 3.0, 1.0]


def test_the_network_case_ends_at_the_instruct_models_context() -> None:
    calls, steps = v.network_trace(tiny=False)
    last = calls[-1]
    assert last.first + last.count == 8192
    assert [call.label for call in calls] == [
        "write@0",
        "conditional@8128",
        "unconditional@8128",
        "conditional@8128",
        "unconditional@8128",
        "write@8128",
        "conditional@8160",
    ]
    assert steps == [v.StepKey(2, False), v.StepKey(2, True), v.StepKey(1, True)]


@pytest.mark.parametrize(
    ("name", "prompt", "calls", "publisher_nfe"),
    [
        # 8 blocks of 32 (the last cut), 33 guided steps each.
        ("G1", 40, 1 + 8 * 33 * 2 + 7, 8 * 33 * 2),
        # 4 blocks of 64 (the last cut), 33 steps each.
        ("G2", 40, 1 + 4 * 33 + 3, 4 * 33),
        # 8 blocks of 32, 5 steps each.
        ("G3", 25, 1 + 8 * 5 + 7, 8 * 5),
    ],
)
def test_the_routines_calls_on_the_published_weights(
    name: str, prompt: int, calls: int, publisher_nfe: int
) -> None:
    entry = v.SET_NAMES[name]
    found, steps = v.routine_trace(entry, prompt, v.MAX_NEW_TOKENS)
    assert len(found) == calls
    assert sum(call.kind != "write" for call in found) == publisher_nfe
    assert len(steps) == v.blocks(v.MAX_NEW_TOKENS, entry.block) * (entry.steps + 1)
    # The first step of each block has no estimate.
    assert [step.estimate for step in steps[: entry.steps + 2]] == [
        False,
        *[True] * entry.steps,
        False,
    ]


def test_the_registered_total_of_the_published_comparison() -> None:
    assert v.REGISTERED_LENGTHS == {
        "instruct/chat": 40,
        "instruct/code": 78,
        "distilled/chat": 25,
        "distilled/code": 79,
    }
    checks = len(v.check_names_of(tiny=False))
    # Four prompts, the network case's prompt and block, the weights, files
    # and tensors of two checkpoints, the generator, the sampler's defaults,
    # the sections, three determinism probes on each side and the clean
    # code.
    assert checks == 4 + 2 + 6 + 1 + 1 + 1 + 6 + 1 == 22
    # The trace, seven calls and three steps.
    assert len(v.network_item_names(tiny=False)) == 1 + 7 + 3 == 11
    assert v.registered_total(tiny=False) == 22 + 11 + 6 == 39


def test_the_registered_total_of_the_tiny_comparison() -> None:
    assert v.registered_total(tiny=True) == 38


# --- describing and judging -----------------------------------------------------------


def test_tensor_descriptions_must_be_well_formed() -> None:
    good = v.describe(torch.ones(2, 3))
    assert good is not None
    assert v.well_formed(good, [2, 3], v.F32)
    assert not v.well_formed(good, [3, 2], v.F32)
    assert not v.well_formed(good, [2, 3], v.BF16)
    for broken in (
        None,
        {},
        {**good, "sha256": "0" * 63},
        {**good, "sha256": "A" * 64},
        {**good, "dtype": "complex32"},
        {**good, "shape": []},
        {**good, "shape": [2, -3]},
        {**good, "shape": [2, True]},
        {**good, "extra": 1},
        {key: value for key, value in good.items() if key != "sha256"},
    ):
        assert not v.well_formed(broken, [None, None], v.F32)


def test_layouts_must_be_well_formed() -> None:
    good = v.layout(torch.ones(2, 3).t())
    assert v.layout_well_formed(good, [3, 2], v.F32)
    for broken in (
        {**good, "stride": [1]},
        {**good, "stride": [1, -2]},
        {**good, "shape": [3]},
        {**good, "contiguous": None},
        {**good, "extra": 1},
        {key: value for key, value in good.items() if key != "dtype"},
    ):
        assert not v.layout_well_formed(broken, [3, 2], v.F32)


def test_items_fail_with_their_false_checks() -> None:
    passed = v.item("a", {"x": True})
    failed = v.item("b", {"x": True, "y": False})
    assert passed["verdict"] == "pass" and failed["verdict"] == "fail"
    assert failed["reasons"] == ["y is false"]
    assert v.item("c", {})["verdict"] == "fail"
    unsure = v.item("d", {"x": True}, "a reason")
    assert unsure["verdict"] == "inconclusive" and unsure["reasons"] == ["a reason"]
    assert v.summary_of([passed, unsure])["verdict"] == "inconclusive"
    assert v.summary_of([passed, unsure, failed])["verdict"] == "fail"


def test_determinism_probes_need_their_evidence() -> None:
    material = {"calls": [{"a": 1}], "steps": []}
    record: dict[str, Any] = {"network": {v.LONG: material}}
    probe = v.determinism_probe(material, copy.deepcopy(material))
    record["determinism"] = {"network": probe}
    for side in v.SIDES:
        assert v.probe_item("x", record, "network", side)["verdict"] == "pass"
    for broken in (
        {"equal": True},
        {**probe, "separate_execution": False},
        {**probe, "equal": False},
        {**probe, "first_sha256": probe["first_sha256"].upper()},
    ):
        record["determinism"]["network"] = broken
        assert v.probe_item("x", record, "network", "reference")["verdict"] == "fail"
    # The first recording's digest is recomputed from the record itself.
    record["determinism"]["network"] = probe
    record["network"][v.LONG] = {"calls": [{"a": 2}], "steps": []}
    assert v.probe_item("x", record, "network", "reference")["verdict"] == "fail"


def test_a_repeat_that_differs_is_inconclusive_for_the_publisher_only() -> None:
    material = {"calls": [{"a": 1}], "steps": []}
    record: dict[str, Any] = {"network": {v.LONG: material}}
    other = {"calls": [{"a": 2}], "steps": []}
    record["determinism"] = {"network": v.determinism_probe(material, other)}
    reference = v.probe_item("x", record, "network", "reference")
    assert reference["verdict"] == "inconclusive"
    assert v.probe_item("x", record, "network", "port")["verdict"] == "fail"


@pytest.mark.recorded_cpu
def test_out_of_memory_makes_its_material_inconclusive(tiny: dict[str, Any]) -> None:
    record = tiny["reference"]
    port = copy.deepcopy(tiny["port"])
    port["generation"]["G2.code"] = dict(v.OUT_OF_MEMORY)
    judged = v.judge(record, port, tiny=True)
    (entry,) = [e for e in judged["generation"] if e["item"] == "generation/G2.code"]
    assert entry["verdict"] == "inconclusive"
    overall = judged["summary"]["overall"]
    assert overall["verdict"] == "inconclusive" and overall["failed"] == 0
    assert overall["judged"] == v.registered_total(tiny=True)
    # A failure elsewhere still fails the comparison.
    port["prompts"]["instruct/chat"] = []
    assert v.judge(record, port, tiny=True)["summary"]["overall"]["verdict"] == "fail"


@pytest.mark.recorded_cpu
def test_out_of_memory_on_loading_makes_the_checkpoints_material_inconclusive(
    tiny: dict[str, Any],
) -> None:
    record = tiny["reference"]
    port = copy.deepcopy(tiny["port"])
    entry = port["checkpoints"]["distilled"]
    for field in (
        "tensors",
        "table",
        "gamma_endpoints",
        "sampler_defaults",
        "placement",
    ):
        entry.pop(field, None)
    entry["tensors"] = dict(v.OUT_OF_MEMORY)
    for name in ("G3.chat", "G3.code"):
        port["generation"][name] = dict(v.OUT_OF_MEMORY)
    port["determinism"]["G3.chat"] = dict(v.OUT_OF_MEMORY)
    judged = v.judge(record, port, tiny=True)
    items = judged["checks"] + judged["network"] + judged["generation"]
    inconclusive = {e["item"] for e in items if e["verdict"] == "inconclusive"}
    assert inconclusive == {
        "checks/tensors/distilled",
        "checks/sampler_defaults",
        "checks/determinism/port/G3.chat",
        "generation/G3.chat",
        "generation/G3.code",
    }
    assert judged["summary"]["overall"]["verdict"] == "inconclusive"


def test_the_overall_verdict_needs_the_registered_number_of_items(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = json.loads(FIXTURE.read_text())
    total = v.registered_total(tiny=True)
    monkeypatch.setattr(v, "registered_total", lambda tiny: total + 1)
    overall = v.judge(record, record, tiny=True)["summary"]["overall"]
    assert overall["judged"] == total and overall["verdict"] == "fail"


def test_the_clean_code_check_needs_clean_trees_and_the_registered_record() -> None:
    clean = {"commit": "a" * 40, "clean": True}

    registered = registered_reference(v.NAME)
    record: Identity | None = registered

    def clean_code(reference: dict[str, Any], port: dict[str, Any]) -> str:
        items = v.judge_checks({"code": reference}, {"code": port}, False, record)
        (entry,) = [e for e in items if e["item"] == "checks/clean_code"]
        return entry["verdict"]

    assert clean_code(clean, clean) == "pass"
    assert clean_code({**clean, "clean": False}, clean) == "fail"
    assert clean_code(clean, {**clean, "clean": False}) == "fail"
    assert clean_code({}, clean) == "fail"
    # The record may come from another commit; the port must name its own.
    assert clean_code({**clean, "commit": "b" * 40}, clean) == "pass"
    assert clean_code(clean, {**clean, "commit": ""}) == "fail"
    for other in (None, {**registered, "sha256": "0" * 64}, {**registered, "size": 1}):
        record = other
        assert clean_code(clean, clean) == "fail"


def test_the_published_checks_compare_with_the_pins() -> None:
    pinned = {
        name: {"sha256": digest, "size": size}
        for name, (digest, size) in v.INSTRUCT.shards.items()
    }
    entry = {"weights": pinned, "files": dict(v.INSTRUCT.files)}
    port_entry = {"weights": pinned, "files": v.INSTRUCT.port_files}
    reference = {"checkpoints": {"instruct": entry}}
    port = {"checkpoints": {"instruct": port_entry}}
    items = {e["item"]: e for e in v.judge_checks(reference, port, tiny=False)}
    assert items["checks/weights/instruct"]["verdict"] == "pass"
    assert items["checks/files/instruct"]["verdict"] == "pass"
    # The port reads the configuration and tokenizer files, not the code.
    assert set(v.INSTRUCT.files) - set(v.INSTRUCT.port_files) == set(v.CODE_FILES)
    shard = next(iter(pinned))
    port_entry["weights"] = {**pinned, shard: {**pinned[shard], "size": 1}}
    items = {e["item"]: e for e in v.judge_checks(reference, port, tiny=False)}
    assert items["checks/weights/instruct"]["verdict"] == "fail"


# --- the guards ---------------------------------------------------------------------


def test_a_record_of_another_schema_or_kind_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "reference.json"
    path.write_text(json.dumps({"schema": v.SCHEMA + 1, "kind": "reference"}))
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
    assert set(here["compared_versions"]) == set(v.COMPARED_VERSIONS)
    for name in v.COMPARED_VERSIONS:
        other = copy.deepcopy(here)
        other["compared_versions"][name] = "0.0.0"
        with pytest.raises(SystemExit, match="compared_versions"):
            v.check_environment(here, other)
    missing = {key: value for key, value in here.items() if key != "cudnn"}
    with pytest.raises(SystemExit, match="cudnn"):
        v.check_environment(here, missing)
    with pytest.raises(SystemExit, match="settings"):
        v.check_torch_settings({"threads": 1}, {"threads": 2})


def _shards(tmp_path: Path, contents: dict[str, bytes]) -> v.Checkpoint:
    pins = {}
    for name, content in contents.items():
        (tmp_path / name).write_bytes(content)
        pins[name] = (v.file_sha256(tmp_path / name), len(content))
    return v.Checkpoint(
        key="instruct",
        name=v.INSTRUCT.name,
        repository=v.INSTRUCT.repository,
        revision=v.INSTRUCT.revision,
        shards=pins,
        files={},
        chat=True,
        distilled=False,
    )


def test_every_weight_shard_is_hashed_whole(tmp_path: Path) -> None:
    checkpoint = _shards(tmp_path, {"a.safetensors": b"one", "b.safetensors": b"two"})

    def resolve(name: str) -> Path:
        return tmp_path / name

    found = v.check_shards(resolve, checkpoint)
    assert found == {
        name: {"sha256": digest, "size": size}
        for name, (digest, size) in checkpoint.shards.items()
    }
    # The same size and another content: no file name stands for the bytes.
    (tmp_path / "b.safetensors").write_bytes(b"twO")
    with pytest.raises(SystemExit, match="not the pinned file"):
        v.check_shards(resolve, checkpoint)
    (tmp_path / "b.safetensors").write_bytes(b"tw")
    with pytest.raises(SystemExit, match="bytes"):
        v.check_shards(resolve, checkpoint)
    (tmp_path / "b.safetensors").unlink()
    with pytest.raises(SystemExit, match="not there"):
        v.check_shards(resolve, checkpoint)


def test_the_files_read_are_the_pinned_ones(tmp_path: Path) -> None:
    pins = {}
    for name in ("config.json", "tokenizer.json"):
        (tmp_path / name).write_text(name)
        pins[name] = v.file_sha256(tmp_path / name)

    def resolve(name: str) -> Path:
        return tmp_path / name

    assert v.check_files(resolve, v.INSTRUCT, pins) == pins
    (tmp_path / "tokenizer.json").write_text("another")
    with pytest.raises(SystemExit, match=r"tokenizer\.json"):
        v.check_files(resolve, v.INSTRUCT, pins)
    (tmp_path / "tokenizer.json").unlink()
    with pytest.raises(SystemExit, match=r"tokenizer\.json"):
        v.check_files(resolve, v.INSTRUCT, pins)
    # Another code file than the pinned one is refused.
    for name in v.CODE_FILES:
        (tmp_path / name).write_text("not the publisher's")
    with pytest.raises(SystemExit, match="pinned"):
        v.check_code_files(tmp_path)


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
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        with monkeypatch.context() as patched:
            patched.setenv(name, "x")
            with pytest.raises(SystemExit, match=name):
                v.check_no_token()


def test_a_published_run_needs_exactly_one_visible_gpu() -> None:
    assert v.device_for(tiny=True) == torch.device("cpu")
    with (
        mock.patch.object(torch.cuda, "is_available", return_value=True),
        mock.patch.object(torch.cuda, "device_count", return_value=2),
        pytest.raises(SystemExit, match="one GPU"),
    ):
        v.device_for(tiny=False)


def test_a_published_run_refuses_a_tree_that_is_not_clean() -> None:
    dirty = {"commit": "a" * 40, "clean": False}
    with mock.patch.object(v, "code_state", return_value=dirty):
        assert v.check_clean(tiny=True) == dirty
        with pytest.raises(SystemExit, match="commit first"):
            v.check_clean(tiny=False)


def test_out_of_memory_is_recorded_and_the_side_goes_on() -> None:
    def fails() -> Any:
        raise torch.OutOfMemoryError("out of memory")

    found = v.or_out_of_memory(torch.device("cpu"), "material", fails)
    assert found == v.OUT_OF_MEMORY and v.is_out_of_memory(found)
    assert v.or_out_of_memory(torch.device("cpu"), "material", lambda: 3) == 3
    probe = v.determinism_probe({"a": 1}, found)
    assert probe == v.OUT_OF_MEMORY


def test_the_ports_names_cover_the_published_tensors() -> None:
    setting = v.TINY_SETTINGS["distilled"]
    published = cases.published_checkpoint(torch.float32, setting)
    published[cases.AR_HEAD] = cases.ar_head(setting)
    names = {compare.port_name(name) for name in published}
    assert None in names
    expected = {
        f"model.{name}"
        for name in published
        if name not in compare.NEMOTRON_SIGMA_IGNORED_KEYS
    }
    assert len(expected) == len(cases.weights(torch.float32, setting))
    assert names - {None} == expected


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
    for checkpoint in v.CHECKPOINTS:
        assert record["checkpoints"][checkpoint.key]["files"] == v.CODE_SHA256
    for probe in v.PROBES:
        assert record["determinism"][probe]["equal"]
    assert record["generate_defaults"] == v.SIGNATURE_DEFAULTS


@pytest.mark.recorded_cpu
def test_the_port_meets_the_publishers_tiny_record(tiny: dict[str, Any]) -> None:
    result = tiny["comparison"]
    v.check_result(result)
    overall = result["summary"]["overall"]
    assert overall["verdict"] == "pass" and overall["failed"] == 0
    assert overall["judged"] == overall["registered"] == v.registered_total(tiny=True)
    assert [entry["item"] for entry in result["checks"]] == v.check_names_of(tiny=True)
    network = [e["item"] for e in result["network"] if e["role"] == "judged"]
    assert network == v.network_item_names(tiny=True)
    calls = [e for e in result["network"] if "/call/" in e["item"]]
    assert calls and all(
        {
            "backbone_input_equal",
            "backbone_output_equal",
            "head_output_equal",
            "cache_equal",
            "attention_layouts_equal",
        }
        <= set(entry["checks"])
        for entry in calls
    )
    assert [entry["item"] for entry in result["generation"]] == [
        f"generation/{run.name}" for run in v.RUNS
    ]
    # Every run made more than one block, so a block was written in each.
    assert all(entry["blocks"] > 1 for entry in result["generation"])


def _verdicts(reference: dict[str, Any], port: dict[str, Any]) -> dict[str, Any]:
    judged = v.judge(reference, port, tiny=True)
    items = judged["checks"] + judged["network"] + judged["generation"]
    return {
        "failed": {e["item"] for e in items if e["verdict"] == "fail"},
        "overall": judged["summary"]["overall"],
    }


def _network(record: dict[str, Any]) -> dict[str, Any]:
    return record["network"][v.LONG]


CALL_0 = f"network/{v.LONG}/call/00/write@0"
CALL_1 = f"network/{v.LONG}/call/01/conditional@300"
STEP_1 = f"network/{v.LONG}/step/block_1_step_1"
TRACE = f"network/{v.LONG}/trace"

# Each removes, empties or adds one kind of material in a record, and names
# an item that must then fail.
MUTATIONS: dict[str, tuple[Callable[[dict[str, Any]], Any], str]] = {
    "network case": (lambda r: r["network"].pop(v.LONG), TRACE),
    "network calls": (lambda r: _network(r)["calls"].clear(), TRACE),
    "one call": (
        lambda r: _network(r)["calls"].pop(),
        f"network/{v.LONG}/call/06/conditional@332",
    ),
    "one step": (
        lambda r: _network(r)["steps"].pop(),
        f"network/{v.LONG}/step/block_2_step_1",
    ),
    "a write's cache": (lambda r: _network(r)["calls"][0]["cache"].clear(), CALL_0),
    "one layer": (lambda r: _network(r)["calls"][0]["cache"].pop(), CALL_0),
    "a layer's keys": (
        lambda r: _network(r)["calls"][0]["cache"][0].pop("keys"),
        CALL_0,
    ),
    "a call's layouts": (
        lambda r: _network(r)["calls"][0]["attention"].clear(),
        CALL_0,
    ),
    "a call's head output": (
        lambda r: _network(r)["calls"][1].update(head_output=None),
        CALL_1,
    ),
    "a write's head output": (
        lambda r: _network(r)["calls"][0].update(
            head_output=_network(r)["calls"][1]["head_output"]
        ),
        CALL_0,
    ),
    "a call's extra field": (lambda r: _network(r)["calls"][1].update(extra=1), CALL_1),
    "a step's logits": (
        lambda r: _network(r)["steps"][0]["logits"].pop("sha256"),
        STEP_1,
    ),
    "a step's state": (lambda r: _network(r)["steps"][0].pop("z"), STEP_1),
    "generation run": (
        lambda r: r["generation"].pop("G2.chat"),
        "generation/G2.chat",
    ),
    "generation calls": (
        lambda r: r["generation"]["G2.chat"]["calls"].clear(),
        "generation/G2.chat",
    ),
    "generation steps": (
        lambda r: r["generation"]["G2.chat"]["steps"].pop(),
        "generation/G2.chat",
    ),
    "generation tokens": (
        lambda r: r["generation"]["G3.code"]["tokens"].pop(),
        "generation/G3.code",
    ),
    "generation settings": (
        lambda r: r["generation"]["G1.code"].pop(
            "arguments" if "arguments" in r["generation"]["G1.code"] else "sampler"
        ),
        "generation/G1.code",
    ),
    "prompt": (
        lambda r: r["prompts"].pop("distilled/code"),
        "checks/prompt/distilled/code",
    ),
    "answer": (lambda r: r["prompts"].pop(v.ANSWER), "checks/answer/instruct/workshop"),
    "tensors": (
        lambda r: r["checkpoints"]["instruct"]["tensors"].clear(),
        "checks/tensors/instruct",
    ),
    "table": (
        lambda r: r["checkpoints"]["distilled"].pop("table"),
        "checks/tensors/distilled",
    ),
    "weights": (
        lambda r: r["checkpoints"]["distilled"]["weights"].clear(),
        "checks/weights/distilled",
    ),
    "generator": (lambda r: r.pop("generator"), "checks/generator"),
    "an extra generation run": (
        lambda r: r["generation"].update(extra={}),
        "checks/sections",
    ),
}


@pytest.mark.parametrize("side", ["reference", "port"])
@pytest.mark.parametrize("material", sorted(MUTATIONS))
def test_missing_extra_or_empty_material_fails_on_either_side(
    tiny: dict[str, Any], side: str, material: str
) -> None:
    mutate, failing = MUTATIONS[material]
    reference = copy.deepcopy(tiny["reference"])
    port = copy.deepcopy(tiny["port"])
    if material == "tensors" and side == "reference":
        # The port's tensors are counted; the reference must hold each.
        failing = "checks/tensors/instruct"
    mutate(reference if side == "reference" else port)
    found = _verdicts(reference, port)
    assert failing in found["failed"]
    assert found["overall"]["verdict"] == "fail"
    # The items come from the registry: none is lost with the material.
    assert found["overall"]["judged"] == v.registered_total(tiny=True)


def test_a_probe_missing_on_either_side_fails(tiny: dict[str, Any]) -> None:
    for side in v.SIDES:
        records = {s: copy.deepcopy(tiny[s]) for s in v.SIDES}
        records[side]["determinism"].pop("G3.chat")
        failed = _verdicts(records["reference"], records["port"])["failed"]
        assert f"checks/determinism/{side}/G3.chat" in failed


@pytest.mark.recorded_cpu
def test_a_changed_logit_fails_its_step(tiny: dict[str, Any]) -> None:
    reference = copy.deepcopy(tiny["reference"])
    _network(reference)["steps"][1]["logits"]["sha256"] = "0" * 64
    # The record's material changed, so the first recording's digest of the
    # network case's determinism probe no longer matches either.
    assert _verdicts(reference, tiny["port"])["failed"] == {
        f"network/{v.LONG}/step/block_1_step_2",
        "checks/determinism/reference/network",
    }


@pytest.mark.recorded_cpu
def test_a_changed_key_fails_its_call(tiny: dict[str, Any]) -> None:
    port = copy.deepcopy(tiny["port"])
    _network(port)["calls"][5]["cache"][1]["keys"]["sha256"] = "0" * 64
    assert _verdicts(tiny["reference"], port)["failed"] == {
        f"network/{v.LONG}/call/05/write@300",
        "checks/determinism/port/network",
    }


@pytest.mark.recorded_cpu
def test_an_extra_call_fails_the_trace(tiny: dict[str, Any]) -> None:
    reference = copy.deepcopy(tiny["reference"])
    calls = _network(reference)["calls"]
    calls.append(copy.deepcopy(calls[-1]))
    assert _verdicts(reference, tiny["port"])["failed"] == {
        TRACE,
        "checks/determinism/reference/network",
    }


def _generation_item(
    reference: dict[str, Any], port: dict[str, Any], name: str
) -> dict[str, Any]:
    return v.compare_run(reference, port, v.RUN_NAMES[name], tiny=True)


@pytest.mark.recorded_cpu
def test_a_changed_generation_call_is_located(tiny: dict[str, Any]) -> None:
    port = copy.deepcopy(tiny["port"])
    port["generation"]["G2.code"]["calls"][10]["backbone_output"]["sha256"] = "0" * 64
    entry = _generation_item(tiny["reference"], port, "G2.code")
    assert entry["verdict"] == "fail"
    assert entry["first_differing_call"] == 10
    assert entry["reasons"] == ["calls_equal is false"]


@pytest.mark.recorded_cpu
def test_changed_tokens_fail_the_run(tiny: dict[str, Any]) -> None:
    # A token of the last block, which no write writes.
    last = v.blocks(v.TINY_MAX_NEW_TOKENS, 32) - 1
    index = last * 32 + 2
    reference = copy.deepcopy(tiny["reference"])
    tokens = reference["generation"]["G3.chat"]["tokens"]
    tokens[index] = (tokens[index] + 1) % v.TINY_SIZES["vocab"]
    entry = _generation_item(reference, tiny["port"], "G3.chat")
    assert entry["verdict"] == "fail"
    assert entry["reasons"] == ["tokens_equal is false"]
    assert entry["first_differing_token"] == index


def test_tokens_that_are_not_those_written_fail_their_side(
    tiny: dict[str, Any],
) -> None:
    # A token of the first block, which the block's write wrote.
    for side in v.SIDES:
        records = {s: copy.deepcopy(tiny[s]) for s in v.SIDES}
        tokens = records[side]["generation"]["G3.chat"]["tokens"]
        tokens[3] = (tokens[3] + 1) % v.TINY_SIZES["vocab"]
        entry = _generation_item(records["reference"], records["port"], "G3.chat")
        assert entry["verdict"] == "fail"
        assert entry["checks"][f"{side}_writes_registered"] is False


def test_the_ports_count_of_calls_must_add_one_write_per_block(
    tiny: dict[str, Any],
) -> None:
    for side, change in (("port", -1), ("reference", 1)):
        records = {s: copy.deepcopy(tiny[s]) for s in v.SIDES}
        records[side]["generation"]["G1.chat"]["nfe"] += change
        entry = _generation_item(records["reference"], records["port"], "G1.chat")
        assert entry["verdict"] == "fail"
        assert entry["checks"][f"{side}_nfe_follows_trace"] is False


@pytest.mark.parametrize("side", ["reference", "port"])
@pytest.mark.parametrize(
    "change",
    [
        "a write removed",
        "the prompt's write removed",
        "a wrong block length",
        "a step removed",
        "an estimate at a block's first step",
    ],
)
def test_an_illegal_generation_trace_fails_on_its_side(
    tiny: dict[str, Any], side: str, change: str
) -> None:
    records = {s: copy.deepcopy(tiny[s]) for s in v.SIDES}
    run = records[side]["generation"]["G1.code"]
    calls, steps = run["calls"], run["steps"]
    if change == "a write removed":
        index = max(i for i, c in enumerate(calls) if c["kind"] == "write")
        del calls[index]
    elif change == "the prompt's write removed":
        del calls[0]
    elif change == "a wrong block length":
        for call in calls:
            if call["kind"] != "write":
                call["positions"] = [call["positions"][0], 31]
    elif change == "a step removed":
        del steps[3]
    else:
        steps[0]["self_condition"] = steps[1]["self_condition"]
    entry = _generation_item(records["reference"], records["port"], "G1.code")
    assert entry["verdict"] == "fail"
    assert not (
        entry["checks"][f"{side}_legal_trace"]
        and entry["checks"][f"{side}_well_formed"]
    )
    other = "port" if side == "reference" else "reference"
    assert entry["checks"][f"{other}_legal_trace"] is True


def test_a_step_removed_from_both_sides_fails(tiny: dict[str, Any]) -> None:
    records = {s: copy.deepcopy(tiny[s]) for s in v.SIDES}
    for record in records.values():
        run = record["generation"]["G3.code"]
        last = max(i for i, c in enumerate(run["calls"]) if c["kind"] != "write")
        del run["calls"][last]
        del run["steps"][-1]
        run["nfe"] -= 1
    entry = _generation_item(records["reference"], records["port"], "G3.code")
    assert entry["verdict"] == "fail"
    assert entry["checks"]["reference_legal_trace"] is False
    assert entry["checks"]["port_legal_trace"] is False


@pytest.mark.parametrize(
    "change",
    [
        "empty shape",
        "negative size",
        "another dtype",
        "uppercase digest",
        "layout strides of another rank",
        "layout without contiguity",
        "a mask of another dtype",
    ],
)
def test_malformed_descriptions_fail_even_when_both_sides_match(
    tiny: dict[str, Any], change: str
) -> None:
    records = [copy.deepcopy(tiny[s]) for s in v.SIDES]
    for record in records:
        call = _network(record)["calls"][0]
        keys = call["cache"][0]["keys"]
        attention = call["attention"][0]
        if change == "empty shape":
            keys["shape"] = []
        elif change == "negative size":
            keys["shape"] = [1, -2, 300, 16]
        elif change == "another dtype":
            keys["dtype"] = "float32"
        elif change == "uppercase digest":
            keys["sha256"] = keys["sha256"].upper()
        elif change == "layout strides of another rank":
            attention["query"]["stride"] = attention["query"]["stride"][:-1]
        elif change == "layout without contiguity":
            del attention["query"]["contiguous"]
        else:
            attention["mask"]["dtype"] = "float32"
    found = _verdicts(records[0], records[1])
    assert CALL_0 in found["failed"]


# --- binding to the registration -------------------------------------------------


def test_the_registered_inputs_are_those_the_constructors_make() -> None:
    for step in v.NETWORK_STEPS:
        estimate = v.network_estimate(step)
        assert v.REGISTERED_NETWORK_INPUTS[step.name] == {
            "z": v.describe(v.network_state(step)),
            "gamma": v.describe(v.network_gamma(step)),
            "self_condition": None if estimate is None else v.describe(estimate),
        }
    for checkpoint in v.CHECKPOINTS:
        words = v.tiny_words(checkpoint)
        for prompt in v.PROMPTS:
            key = f"{checkpoint.key}/{prompt.name}"
            ids = v.prompt_ids(words, checkpoint, prompt)
            assert v.matches_registered(ids, key, tiny=True)
    words = v.tiny_words(v.INSTRUCT)
    assert v.matches_registered(v.long_ids(words, True), v.LONG, tiny=True)
    assert v.matches_registered(v.answer_ids(words), v.ANSWER, tiny=True)


def _both(tiny: dict[str, Any], change: Callable[[dict[str, Any]], Any]) -> Any:
    records = {side: copy.deepcopy(tiny[side]) for side in v.SIDES}
    for record in records.values():
        change(record)
    return _verdicts(records["reference"], records["port"])


def _other_id(ids: list[int]) -> None:
    ids[-1] = (ids[-1] + 1) % v.TINY_SIZES["vocab"]


def test_equal_but_unregistered_prompts_fail(tiny: dict[str, Any]) -> None:
    def change(record: dict[str, Any]) -> None:
        _other_id(record["prompts"]["distilled/code"])
        _other_id(record["generation"]["G3.code"]["prompt_ids"])

    failed = _both(tiny, change)["failed"]
    assert {"checks/prompt/distilled/code", "generation/G3.code"} <= failed


@pytest.mark.recorded_cpu
def test_a_run_whose_prompt_is_not_its_prompt_item_fails(tiny: dict[str, Any]) -> None:
    # The run's prompt is changed on both sides, the prompt item is not.
    def change(record: dict[str, Any]) -> None:
        _other_id(record["generation"]["G2.chat"]["prompt_ids"])

    assert "generation/G2.chat" in _both(tiny, change)["failed"]
    entry = _generation_item(tiny["reference"], tiny["port"], "G2.chat")
    assert entry["verdict"] == "pass"
    records = {s: copy.deepcopy(tiny[s]) for s in v.SIDES}
    for record in records.values():
        _other_id(record["generation"]["G2.chat"]["prompt_ids"])
    entry = _generation_item(records["reference"], records["port"], "G2.chat")
    assert entry["checks"]["reference_prompt_registered"] is False
    assert entry["checks"]["port_prompt_registered"] is False


@pytest.mark.parametrize("field", ["z", "gamma", "self_condition"])
def test_equal_but_unregistered_synthetic_inputs_fail(
    tiny: dict[str, Any], field: str
) -> None:
    def change(record: dict[str, Any]) -> None:
        _network(record)["steps"][1][field]["sha256"] = "0" * 64

    assert f"network/{v.LONG}/step/block_1_step_2" in _both(tiny, change)["failed"]


@pytest.mark.parametrize("index", [0, 5])
def test_equal_but_unregistered_written_ids_fail(
    tiny: dict[str, Any], index: int
) -> None:
    def change(record: dict[str, Any]) -> None:
        _network(record)["calls"][index]["ids"]["sha256"] = "0" * 64

    names = v.network_item_names(tiny=True)
    name = next(n for n in names if f"/call/{index:02d}/" in n)
    assert name in _both(tiny, change)["failed"]


def test_equal_but_wrong_writes_of_a_run_fail(tiny: dict[str, Any]) -> None:
    def change(record: dict[str, Any]) -> None:
        calls = record["generation"]["G1.code"]["calls"]
        write = [c for c in calls if c["kind"] == "write"][1]
        write["ids"]["sha256"] = "0" * 64

    assert "generation/G1.code" in _both(tiny, change)["failed"]


@pytest.mark.parametrize("side", ["reference", "port"])
def test_position_ids_other_than_the_registered_fail(
    tiny: dict[str, Any], side: str
) -> None:
    records = {s: copy.deepcopy(tiny[s]) for s in v.SIDES}
    call = _network(records[side])["calls"][2]
    call["position_ids"] = v.expected_ids(range(0, 32))
    failed = _verdicts(records["reference"], records["port"])["failed"]
    assert {TRACE, f"network/{v.LONG}/call/02/unconditional@300"} <= failed
    records = {s: copy.deepcopy(tiny[s]) for s in v.SIDES}
    run = records[side]["generation"]["G1.chat"]
    first, count = run["calls"][3]["positions"]
    run["calls"][3]["position_ids"] = v.expected_ids(
        range(first + 1, first + count + 1)
    )
    entry = _generation_item(records["reference"], records["port"], "G1.chat")
    assert entry["checks"][f"{side}_legal_trace"] is False


def test_equal_but_wrong_position_ids_fail(tiny: dict[str, Any]) -> None:
    def change(record: dict[str, Any]) -> None:
        _network(record)["calls"][6]["position_ids"] = v.expected_ids(range(300, 332))

    failed = _both(tiny, change)["failed"]
    assert {TRACE, f"network/{v.LONG}/call/06/conditional@332"} <= failed


# --- strictness ----------------------------------------------------------------------


def test_contiguity_follows_torchs_rule() -> None:
    for tensor in (
        torch.ones(2, 3),
        torch.ones(2, 3).t(),
        torch.ones(1, 4, 1, 2)[:, :, :, :1],
        torch.ones(3, 1, 4).transpose(0, 1),
        torch.ones(0, 3).t(),
        torch.ones(4, 6)[:, ::2],
    ):
        found = v.layout(tensor)
        assert v.contiguous(found["shape"], found["stride"]) is tensor.is_contiguous()


@pytest.mark.parametrize("side", ["reference", "port"])
@pytest.mark.parametrize(
    "change",
    [
        "an extra key in the network case",
        "an extra key in the record",
        "an extra key in a checkpoint",
        "an extra key in the code state",
        "an extra reference tensor",
        "a missing ignored tensor",
        "a contiguity flag against the strides",
        "position ids of another shape",
    ],
)
def test_extra_or_inconsistent_material_fails(
    tiny: dict[str, Any], side: str, change: str
) -> None:
    records = {s: copy.deepcopy(tiny[s]) for s in v.SIDES}
    record = records[side]
    tensors = record["checkpoints"]["distilled"]["tensors"]
    if change == "an extra key in the network case":
        _network(record)["extra"] = []
        failing = TRACE
    elif change == "an extra key in the record":
        record["extra"] = {}
        failing = "checks/sections"
    elif change == "an extra key in a checkpoint":
        record["checkpoints"]["instruct"]["extra"] = {}
        failing = "checks/sections"
    elif change == "an extra key in the code state":
        record["code"]["extra"] = True
        failing = "checks/sections"
    elif change == "an extra reference tensor":
        tensors["extra.weight"] = "0" * 64
        failing = "checks/tensors/distilled"
    elif change == "a missing ignored tensor":
        if side == "port":
            # The port holds no ignored tensor: one of its own is missing.
            tensors.pop(sorted(tensors)[0])
        else:
            tensors.pop("ar_head.weight")
        failing = "checks/tensors/distilled"
    elif change == "a contiguity flag against the strides":
        entry = _network(record)["calls"][0]["attention"][0]["query"]
        entry["contiguous"] = not entry["contiguous"]
        failing = CALL_0
    else:
        call = _network(record)["calls"][0]
        call["position_ids"] = {
            **call["position_ids"],
            "shape": [call["position_ids"]["count"]],
        }
        failing = CALL_0
    assert failing in _verdicts(records["reference"], records["port"])["failed"]


def test_the_ports_tensor_names_are_registered() -> None:
    record = json.loads(FIXTURE.read_text())
    names = [
        sorted(set(record["checkpoints"][key]["tensors"]) - v.IGNORED_TENSORS[key])
        for key in ("instruct", "distilled")
    ]
    assert names[0] == names[1]
    assert v.material_digest(names[0]) == v.PORT_TENSOR_NAMES[True]


# --- the lock file and the clean tree --------------------------------------------


def test_the_port_side_refuses_releases_other_than_the_lock_files() -> None:
    here = v.environment(torch.device("cpu"))
    v.check_locked(here)
    locked = v.locked_versions()
    assert set(locked) == set(v.LOCKED_VERSIONS)
    with_label = copy.deepcopy(here)
    with_label["versions"]["torch"] = f"{locked['torch']}+cu132"
    v.check_locked(with_label)
    for name in v.LOCKED_VERSIONS:
        other = copy.deepcopy(here)
        other["versions"][name] = "0.0.1"
        with pytest.raises(SystemExit, match=name):
            v.check_locked(other)


def test_the_clean_state_covers_the_whole_tree() -> None:
    calls = []

    def git(*args: str) -> Any:
        calls.append(args)
        return mock.Mock(returncode=0, stdout="")

    with mock.patch.object(v, "_git", git):
        v.code_state()
    (status,) = [args for args in calls if args[0] == "status"]
    assert "--" not in status and "--untracked-files=all" in status


# --- the kept records of the run on the published weights ----------------------

# Named after the comparison, not a checkpoint: the 8B Base checkpoint's name
# is the comparison's, and it was not compared.
MANIFEST = FIXTURE.with_name(f"{v.NAME}-validation.records-manifest.json")
RECORDS = {
    "reference": f"outputs/{v.NAME}/reference/reference.json",
    "port": f"outputs/{v.NAME}/comparison/port.json",
    "comparison": f"outputs/{v.NAME}/comparison/comparison.json",
}


def _manifest() -> dict[str, Any]:
    return json.loads(MANIFEST.read_text())


def test_the_records_manifest_lists_the_kept_records() -> None:
    manifest = _manifest()
    assert set(manifest) == {
        "code_commit",
        "description",
        "checkpoints",
        "summary",
        "files",
    }
    assert manifest["checkpoints"] == [checkpoint.name for checkpoint in v.CHECKPOINTS]
    assert len(manifest["code_commit"]) == 40
    assert {entry["role"]: entry["path"] for entry in manifest["files"]} == RECORDS
    for entry in manifest["files"]:
        assert set(entry) == {"path", "role", "sha256", "size"}
        assert v.digest_well_formed(entry["sha256"])
        assert entry["size"] > 0
    overall = manifest["summary"]["overall"]
    assert overall["verdict"] == "pass"
    assert overall["failed"] == overall["inconclusive"] == 0
    assert overall["judged"] == overall["registered"] == v.registered_total(tiny=False)


def test_the_compared_files_are_the_ones_the_table_pins() -> None:
    revisions = {checkpoint.name: checkpoint.revision for checkpoint in v.CHECKPOINTS}
    assert set(revisions) == {
        "nemotron-labs-sigma-8b-instruct",
        "nemotron-labs-sigma-distill-8b-nfe4",
    }
    rows = {row["name"]: row["revision"] for row in CHECKPOINTS}
    for name, revision in revisions.items():
        assert rows[name] == revision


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
        assert record["code"] == {"commit": manifest["code_commit"], "clean": True}
    assert reference["kind"] == "reference" and port["kind"] == "port"
    for checkpoint in v.CHECKPOINTS:
        pinned = {
            name: {"sha256": digest, "size": size}
            for name, (digest, size) in checkpoint.shards.items()
        }
        for record in (reference, port):
            assert record["checkpoints"][checkpoint.key]["weights"] == pinned


@pytest.mark.experiment_records
def test_the_kept_reference_gives_the_ignored_tensors_digests() -> None:
    """Those that ``compare_8b.py`` pins."""
    from tests.experiment_records import VARIABLE, mismatches

    (entry,) = (e for e in _manifest()["files"] if e["role"] == "reference")
    base = Path(os.environ[VARIABLE])
    assert mismatches(base, [entry]) == []
    reference = json.loads((base / entry["path"]).read_text())
    held = {key: record["tensors"] for key, record in reference["checkpoints"].items()}
    file = Path(__file__).parent / "references" / "8b.ignored-tensors.json"
    kept = json.loads(file.read_text())["families"]["sigma"]
    assert kept["source"]["sha256"] == entry["sha256"]
    assert set(kept["checkpoints"]) == set(held)
    for key, tensors in kept["checkpoints"].items():
        for name, pin in tensors.items():
            assert held[key][name] == pin["bfloat16_sha256"]
