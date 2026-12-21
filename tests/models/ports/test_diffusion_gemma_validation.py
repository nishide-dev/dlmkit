"""The pure parts of the DiffusionGemma comparison scripts (metrics, the
judgement, the result schema, the inputs and the device placement) and their
whole pipeline on a tiny random checkpoint on the CPU."""

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
from safetensors.torch import load_file, save_file
from transformers.models.diffusion_gemma import (
    DiffusionGemmaConfig,
    DiffusionGemmaForBlockDiffusion,
)

from dlmkit.models import DiffusionLanguageModel, diffusion_gemma_config
from dlmkit.models.diffusion_gemma.published import (
    diffusion_gemma_config_from_published,
)
from tests.models.ports import diffusion_gemma_validation as v
from tests.models.ports.test_diffusion_gemma_published import write_published

SCRIPT = Path(__file__).with_name("compare_diffusion_gemma.py")

# --- metrics ------------------------------------------------------------------


def _logits(seed: int, shape: tuple[int, int, int] = (2, 5, 11)) -> torch.Tensor:
    return torch.randn(shape, generator=torch.Generator().manual_seed(seed)) * 4


def test_equal_tensors_have_no_difference() -> None:
    a = _logits(0)
    metrics = v.compare_tensors(a, a.clone())
    assert metrics["bit_equal"] and metrics["nonfinite_positions_equal"]
    assert metrics["max_abs_diff"] == 0.0 and metrics["fraction_differing"] == 0.0
    assert metrics["argmax_agreement"] == 1.0
    assert metrics["first_argmax_difference"] is None
    assert metrics["max_tv_t1.0"] == 0.0 and metrics["max_tv_t0.4"] == 0.0


def test_metrics_locate_the_largest_difference() -> None:
    a = _logits(1)
    b = a.clone()
    b[1, 3, 7] += 0.5
    b[0, 2, 1] += 0.25
    metrics = v.compare_tensors(a, b)
    assert not metrics["bit_equal"]
    assert metrics["max_abs_diff"] == pytest.approx(0.5)
    assert metrics["max_abs_diff_at"] == [1, 3, 7]
    assert metrics["fraction_differing"] == pytest.approx(2 / a.numel())
    assert metrics["mean_abs_diff"] == pytest.approx(0.75 / a.numel())
    largest = float(a.abs().max())
    assert metrics["max_relative_diff"] == pytest.approx(0.5 / largest)


def test_argmax_agreement_counts_positions() -> None:
    a = torch.zeros(1, 4, 3)
    a[..., 0] = 1.0
    b = a.clone()
    b[0, 2, 2] = 5.0
    metrics = v.compare_tensors(a, b)
    assert metrics["argmax_agreement"] == pytest.approx(3 / 4)
    assert metrics["first_argmax_difference"] == [0, 2]


def test_nonfinite_positions_must_match_in_kind_and_place() -> None:
    a = _logits(2)
    a[0, 1, 2] = float("-inf")
    same = a.clone()
    assert v.compare_tensors(a, same)["nonfinite_positions_equal"]
    moved = a.clone()
    moved[0, 1, 2] = 0.0
    moved[0, 1, 3] = float("-inf")
    assert not v.compare_tensors(a, moved)["nonfinite_positions_equal"]
    other_kind = a.clone()
    other_kind[0, 1, 2] = float("nan")
    assert not v.compare_tensors(a, other_kind)["nonfinite_positions_equal"]


def test_differences_skip_nonfinite_entries() -> None:
    a = _logits(3)
    a[1, 0, 0] = float("inf")
    b = a.clone()
    b[1, 0, 1] += 1.0
    metrics = v.compare_tensors(a, b)
    assert math.isfinite(metrics["max_abs_diff"])
    assert metrics["max_abs_diff"] == pytest.approx(1.0)


def test_shape_or_dtype_differences_stop_the_metrics() -> None:
    a = _logits(4)
    assert v.compare_tensors(a, a[:, :4]) == {"shape_equal": False, "dtype_equal": True}
    assert v.compare_tensors(a, a.double())["dtype_equal"] is False


def test_total_variation_is_zero_for_equal_and_bounded() -> None:
    a = _logits(5)
    assert v.total_variation(a, a, 1.0) == 0.0
    b = torch.full_like(a, -1e4)
    b[..., 0] = 0.0
    found = v.total_variation(a, b, 1.0)
    assert 0.0 < found <= 1.0


def test_bit_equal_distinguishes_signed_zeros() -> None:
    assert v.bit_equal(torch.tensor([0.0]), torch.tensor([0.0]))
    assert not v.bit_equal(torch.tensor([0.0]), torch.tensor([-0.0]))


def test_softcap_bounds_the_logits() -> None:
    raw = torch.tensor([-1e4, 0.0, 1e4], dtype=torch.bfloat16)
    capped = v.softcap(raw, 30.0)
    assert capped.dtype == torch.float32
    assert capped.abs().max() <= 30.0 and capped[1] == 0.0


def test_summaries_compare_as_the_tensors() -> None:
    a = _logits(6)
    summary = v.summarise(a)
    json.dumps(summary)
    same = v.compare_summaries(summary, a.clone())
    assert same["bit_equal"] and same["argmax_agreement"] == 1.0
    assert same["max_abs_diff_at_samples"] == 0.0
    b = a.clone()
    b[0, 0] = -b[0, 0]
    other = v.compare_summaries(summary, b)
    assert not other["bit_equal"]
    assert other["from_summary"]


def _with_nonfinite(seed: int) -> torch.Tensor:
    a = _logits(seed, (2, 9, 13))
    a[0, 3, 4] = float("nan")
    a[1, 7, 0] = float("-inf")
    return a


def test_chunked_metrics_equal_the_whole_tensor_metrics() -> None:
    a = _with_nonfinite(7)
    b = a.clone()
    b[1, 2, 5] += 0.75
    b[0, 8, 12] -= 0.125
    b[0, 3, 4] = float("inf")
    whole = v.compare_tensors(a, b, chunk=10**6)
    for chunk in (1, 2, 5):
        found = v.compare_tensors(a, b, chunk=chunk)
        assert found.pop("mean_abs_diff") == pytest.approx(whole["mean_abs_diff"])
        assert found == {k: x for k, x in whole.items() if k != "mean_abs_diff"}


def test_histogram_keeps_zeros_apart_from_exponent_zero() -> None:
    a = torch.zeros(1, 2, 3)
    b = a.clone()
    b[0, 0, 0] = 0.75
    histogram = v.compare_tensors(a, b)["histogram"]
    assert histogram == {"zero": 5, "0": 1}


def test_chunked_softcap_is_bitwise_the_whole_softcap() -> None:
    raw = (_logits(8, (2, 7, 5)) * 20).to(torch.bfloat16)
    for chunk in (1, 3, 100):
        found = v.softcap_to_cpu(raw, 30.0, chunk=chunk)
        assert v.bit_equal(found, v.softcap(raw, 30.0))


# --- the judgement ------------------------------------------------------------


def _metrics(**changes: Any) -> dict[str, Any]:
    return {
        "shape_equal": True,
        "dtype_equal": True,
        "nonfinite_positions_equal": True,
        "bit_equal": True,
        "max_abs_diff": 0.0,
        **changes,
    }


def test_tensors_are_judged_bitwise() -> None:
    assert v.judge_tensor(_metrics()) == {"verdict": "pass", "reasons": []}
    failed = v.judge_tensor(_metrics(bit_equal=False, max_abs_diff=2.0**-20))
    assert failed["verdict"] == "fail"
    assert failed["reasons"] == ["not bit for bit equal"]


@pytest.mark.parametrize("field", v.STRUCTURE)
def test_structural_differences_fail(field: str) -> None:
    verdict = v.judge_tensor(_metrics(**{field: False}))
    assert verdict["verdict"] == "fail"
    assert any(field in reason for reason in verdict["reasons"])


def test_a_summary_is_judged_bitwise_by_its_hash() -> None:
    assert v.item_verdict(_metrics(from_summary=True), True)["verdict"] == "pass"
    failed = v.item_verdict(_metrics(from_summary=True, bit_equal=False), True)
    assert failed["role"] == "judged" and failed["verdict"] == "fail"


def test_the_same_computation_is_judged_and_the_rest_observed() -> None:
    assert v.same_computation("cached", 1) and v.same_computation("cached", 2)
    assert v.same_computation("uncached", 1)
    assert not v.same_computation("uncached", 2)
    observed = v.item_verdict(_metrics(bit_equal=False), False)
    assert observed["role"] == "observation" and observed["verdict"] is None
    assert observed["would_be"]["verdict"] == "fail"


def test_generation_is_judged_by_tokens_and_calls() -> None:
    tokens = [[5, 6, 7]]
    judged = v.judge_generation(tokens, [[5, 6, 7]], 4, 4, True)
    assert judged["verdict"] == "pass" and judged["role"] == "judged"
    differing = v.judge_generation(tokens, [[5, 9, 7]], 4, 4, True)
    assert differing["verdict"] == "fail"
    assert differing["first_difference"] == [0, 1]
    assert v.judge_generation(tokens, tokens, 4, 5, True)["verdict"] == "fail"
    observed = v.judge_generation(tokens, [[5, 9, 7]], 4, 4, False)
    assert observed["verdict"] is None and observed["role"] == "observation"
    assert observed["would_be"] == "fail"


def test_generation_of_another_width_fails_with_the_shapes() -> None:
    shorter = v.judge_generation([[5, 6, 7]], [[5, 6]], 4, 4, True)
    assert shorter["verdict"] == "fail" and not shorter["tokens_equal"]
    assert shorter["first_difference"] == [0, 2]
    assert shorter["shapes"] == {"reference": [3], "port": [2]}
    fewer = v.judge_generation([[5, 6], [7, 8]], [[5, 6]], 4, 4, True)
    assert fewer["verdict"] == "fail" and fewer["first_difference"] == [1, 0]
    assert fewer["shapes"] == {"reference": [2, 2], "port": [2]}


def test_first_differing_index_covers_unequal_lengths() -> None:
    assert v.first_differing_index(["a", "b"], ["a", "b"]) is None
    assert v.first_differing_index(["a", "x"], ["a", "b"]) == 1
    assert v.first_differing_index(["a", "b"], ["a", "b", "c"]) == 2
    assert v.first_differing_index(["a", "b", "c"], ["a"]) == 1


def test_failed_reconstruction_fails_the_item_and_the_summary() -> None:
    passing = v.item_verdict(_metrics(), True)
    assert passing["verdict"] == "pass"
    failed = _metrics(from_summary=True, reconstruction_failed=True)
    for judged in (True, False):
        verdict = v.item_verdict(failed, judged)
        assert verdict["verdict"] == "fail" and verdict["role"] == "judged"
        assert any("reconstruct" in reason for reason in verdict["reasons"])
        assert v.summary_of([passing, verdict])["verdict"] == "fail"


def test_a_missing_empty_row_is_located() -> None:
    found = v.judge_generation([[1], []], [[1]], 4, 4, True)
    assert found["first_difference"] == [1, 0] and found["verdict"] == "fail"


def test_the_plan_charges_the_softcap_chunk_the_code_uses() -> None:
    from tests.models.ports import generate_diffusion_gemma_references as ref

    text = {
        "hidden_size": 4,
        "vocab_size": 10,
        "num_attention_heads": 1,
        "layer_types": ["sliding_attention"],
        "head_dim": 2,
        "global_head_dim": 2,
        "num_key_value_heads": 1,
        "num_global_key_value_heads": 1,
        "top_k_experts": 1,
        "moe_intermediate_size": 2,
        "num_experts": 2,
        "intermediate_size": 2,
        "sliding_window": 4,
    }
    first = ref.counted_call_bytes(text, "publisher", 1, 3, 2, [], True)
    other = ref.counted_call_bytes(text, "publisher", 1, 3, 2, [], False)
    assert first - other == 14 * 2 * 10 + 2 * 3 * 10 + 12 * v.SOFTCAP_CHUNK * 10


def test_the_plan_counts_the_cache_transformers_keeps() -> None:
    from tests.models.ports import generate_diffusion_gemma_references as ref

    text = {
        "layer_types": ["sliding_attention", "full_attention"],
        "head_dim": 2,
        "global_head_dim": 3,
        "num_key_value_heads": 1,
        "num_global_key_value_heads": 2,
        "sliding_window": 4,
    }
    # Keys and values, bfloat16: 2 x 2 bytes per kept position and channel.
    assert ref.counted_cache_bytes(text, 1, 2, [0]) == 4 * 2 * 2
    assert ref.counted_cache_bytes(text, 1, 10, [0]) == 4 * 3 * 2
    assert ref.counted_cache_bytes(text, 2, 10, [1]) == 4 * 2 * 10 * 2 * 3


def test_summary_counts_verdicts() -> None:
    items = [{"verdict": "pass"}, {"verdict": None}, {"verdict": "fail"}]
    summary = v.summary_of(items)
    assert summary == {
        "judged": 2,
        "passed": 1,
        "failed": 1,
        "observations": 1,
        "verdict": "fail",
    }
    assert v.summary_of(items[:2])["verdict"] == "pass"
    assert v.summary_of(items[1:2])["verdict"] is None


# --- the result schema --------------------------------------------------------


def _record() -> dict[str, Any]:
    tensor = {
        "case": "p512",
        "call": "noise-1.0",
        "output": "noise-1.0.canvas",
        "kind": "canvas",
        "form": "cached",
        "clean_length": 512,
        "window_active": False,
        "prefix_writes": 1,
        "metrics": {},
        "verdict": "pass",
    }
    return {
        "schema": v.SCHEMA,
        "kind": "comparison",
        "mode": "tiny",
        "code": {},
        "environment": {},
        "reference": {},
        "tensors": [tensor],
        "summary": {},
        "generation": [
            {
                "case": "sky-0",
                "seed": 0,
                "form": "cached",
                "window_active": False,
                "prefix_writes": 1,
                "tokens_equal": True,
                "nfe": {},
                "role": "judged",
                "verdict": "pass",
            }
        ],
    }


def test_well_formed_records_pass_the_schema() -> None:
    v.check_result(_record())


def test_schema_refuses_malformed_records() -> None:
    record = _record()
    del record["generation"]
    with pytest.raises(ValueError, match="generation"):
        v.check_result(record)
    record = _record()
    record["tensors"][0]["verdict"] = "maybe"
    with pytest.raises(ValueError, match="verdict"):
        v.check_result(record)
    record = _record()
    record["tensors"][0]["window_active"] = "no"
    with pytest.raises(ValueError):
        v.check_result(record)
    record = _record()
    del record["generation"][0]["prefix_writes"]
    with pytest.raises(ValueError, match="prefix_writes"):
        v.check_result(record)
    record = _record()
    record["kind"] = "calibration"
    with pytest.raises(ValueError, match="kind"):
        v.check_result(record)


# --- inputs -------------------------------------------------------------------


def test_case_names_are_unique() -> None:
    v.check_names()
    with pytest.raises(ValueError, match="same name"):
        v.check_names((*v.LOGITS_CASES, v.LOGITS_CASES[0]))


def test_the_cases_cover_the_window_boundary_and_beyond() -> None:
    lengths = {case.length for case in v.LOGITS_CASES}
    assert {1022, 1023, 1024, 1025} <= lengths
    assert len([length for length in lengths if (length or 0) > 1025]) >= 2
    assert any(case.length and case.length > 1024 for case in v.GENERATION_CASES)
    # The tiny lengths fall on both sides of the tiny window of 8 too.
    tiny = {case.tiny_length for case in v.LOGITS_CASES}
    assert min(tiny) <= 7 < max(tiny)


@pytest.mark.parametrize("case", v.LOGITS_CASES, ids=lambda case: case.name)
def test_prompts_have_the_exact_length(case: v.LogitsCase) -> None:
    tokenizer = v.TinyTokenizer(97)
    ids = v.prompt_ids(tokenizer, case.passages, case.tiny_length, case.question)
    if case.tiny_length is not None:
        assert len(ids) == case.tiny_length
    assert ids[: len(tokenizer.HEAD)] == list(tokenizer.HEAD)
    assert ids[-len(tokenizer.TAIL) :] == list(tokenizer.TAIL)


def test_prompts_keep_the_end_of_the_text() -> None:
    tokenizer = v.TinyTokenizer(300)
    ids = v.prompt_ids(tokenizer, ("harbour",), 80, suffix=v.LONG_QUESTION)
    suffix = tokenizer.text_ids(v.LONG_QUESTION)
    assert ids[-1 - len(suffix) : -1] == suffix


def test_window_activity_starts_past_window_minus_one() -> None:
    assert not v.window_active(1023, 1024)
    assert v.window_active(1024, 1024)
    assert not v.generation_window_active(767, 2, 256, 1024)
    assert v.generation_window_active(768, 2, 256, 1024)


# --- device placement ---------------------------------------------------------


def test_layers_split_at_the_given_index() -> None:
    devices = [0, 1]
    placed = [v.layer_device(index, 30, devices, 15) for index in range(30)]
    assert placed == [0] * 15 + [1] * 15
    assert {v.layer_device(index, 30, [0], 15) for index in range(30)} == {0}


def _tiny_models(directory: Path) -> tuple[DiffusionLanguageModel, Any]:
    write_published(directory, seed=3)
    raw = json.loads((directory / "config.json").read_text())
    with torch.device("meta"):
        port = DiffusionLanguageModel(
            diffusion_gemma_config(network=diffusion_gemma_config_from_published(raw))
        )
        publisher = DiffusionGemmaForBlockDiffusion(
            DiffusionGemmaConfig.from_pretrained(directory)
        )
    return port, publisher


def test_tiny_placements_cover_every_tensor_and_agree(tmp_path: Path) -> None:
    port, publisher = _tiny_models(tmp_path)
    port_map = v.device_map(port, ["first", "second"], 2)
    publisher_map = v.device_map(publisher, ["first", "second"], 2)
    assert v.uncovered(v.tensor_names(port), port_map) == []
    assert v.uncovered(v.tensor_names(publisher), publisher_map) == []
    assert v.placement_differences(port_map, publisher_map) == []
    assert port_map["network.decoder.layers.3"] == "second"
    assert port_map["network.decoder.norm"] == "second"
    assert port_map["network.lm_head"] == "first"
    vision = [name for name in publisher_map if "vision" in name]
    assert vision and all(publisher_map[name] == "first" for name in vision)
    counted = v.bytes_per_device(port, port_map, 2)
    assert set(counted) == {"first", "second"}


def _published_config() -> dict[str, Any]:
    """The published configuration from the local Hub cache (no weights);
    the test is skipped without it."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        path = hf_hub_download(
            v.REPOSITORY, "config.json", revision=v.REVISION, local_files_only=True
        )
    except LocalEntryNotFoundError:
        pytest.skip("the published configuration is not in the local Hub cache")
    return json.loads(Path(path).read_text())


def test_published_placements_cover_every_tensor_and_agree() -> None:
    raw = _published_config()
    with torch.device("meta"):
        port = DiffusionLanguageModel(
            diffusion_gemma_config(network=diffusion_gemma_config_from_published(raw))
        )
        publisher = DiffusionGemmaForBlockDiffusion(DiffusionGemmaConfig(**raw))
    port_map = v.device_map(port, [0, 1], 15)
    publisher_map = v.device_map(publisher, [0, 1], 15)
    assert v.uncovered(v.tensor_names(port), port_map) == []
    assert v.uncovered(v.tensor_names(publisher), publisher_map) == []
    assert v.placement_differences(port_map, publisher_map) == []
    layers = [name for name in port_map if name.startswith("network.decoder.layers.")]
    assert len(layers) == 30
    assert [port_map[f"network.decoder.layers.{i}"] for i in (14, 15)] == [0, 1]


def test_placement_differences_are_reported() -> None:
    port = {"network.decoder.layers.0": 0, "network.lm_head": 0}
    publisher = {"model.decoder.layers.0": 1, "lm_head": 0, "model.decoder.norm": 1}
    found = v.placement_differences(port, publisher)
    assert any("layers.0" in entry for entry in found)
    assert any("model.decoder.norm" in entry for entry in found)


# --- guards -------------------------------------------------------------------


def test_environment_records_device_kinds_for_integer_devices(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: f"GPU {device}")
    monkeypatch.setattr(torch.version, "cuda", "12.0")
    found = v.environment([0, 1])
    assert found["devices"] == ["first", "second"]
    assert found["device_kinds"] == {"first": "GPU 0", "second": "GPU 1"}
    assert found["cuda"] == "12.0"
    assert "cudnn" in found
    assert "0" not in json.dumps(found["devices"])


def test_environment_records_every_field_on_the_cpu() -> None:
    found = v.environment(["cpu", "cpu"])
    assert set(v.ENVIRONMENT_FIELDS) <= set(found)
    assert found["device_kinds"] == {"first": "cpu", "second": "cpu"}


def test_environment_guard_refuses_differences_and_missing_fields() -> None:
    here = v.environment(["cpu", "cpu"])
    v.check_environment(here, json.loads(json.dumps(here)))
    for field in v.ENVIRONMENT_FIELDS:
        missing = {key: value for key, value in here.items() if key != field}
        with pytest.raises(SystemExit, match=field):
            v.check_environment(here, missing)
        with pytest.raises(SystemExit, match=field):
            v.check_environment(missing, here)
    with pytest.raises(SystemExit, match="device_kinds"):
        v.check_environment(here, {**here, "device_kinds": {"first": "other"}})


def test_records_name_devices_by_position() -> None:
    assert v.device_labels(2) == ["first", "second"]
    assert v.device_labels(5)[-1] == "device-5"


def test_peak_memory_initialises_cuda_before_resetting(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(torch.cuda, "init", lambda: calls.append("init"))
    monkeypatch.setattr(
        torch.cuda, "reset_peak_memory_stats", lambda device: calls.append("reset")
    )
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda device: 7)
    memory = v.PeakMemory([0, 1])
    assert calls == ["init", "reset", "reset"]
    assert memory.segment() == {"first": 7, "second": 7}
    calls.clear()
    v.PeakMemory(["cpu", "cpu"])
    assert calls == []


def test_the_port_runs_the_experts_the_reference_asked_for(tmp_path: Path) -> None:
    from tests.models.ports.compare_diffusion_gemma import load_port
    from tests.models.ports.generate_diffusion_gemma_references import (
        load_publisher,
    )

    write_published(tmp_path, seed=3)
    name = str(tmp_path)
    for experts in (None, "eager", "grouped_mm"):
        publisher, _ = load_publisher(name, None, ["cpu", "cpu"], 2, experts)
        port, _ = load_port(name, None, ["cpu", "cpu"], 2, experts)
        expected = v.implementation_in_effect(publisher)
        assert v.implementation_in_effect(port) == expected
        if experts is None:
            # What a user gets without asking: transformers' default.
            assert expected["experts"] == "grouped_mm"
        else:
            assert expected["experts"] == experts


def test_the_implementations_must_be_one_each(tmp_path: Path) -> None:
    import types

    write_published(tmp_path, seed=3)
    port = DiffusionLanguageModel.from_pretrained(str(tmp_path))
    module = next(
        module for module in port.modules() if type(module).__name__.endswith("Experts")
    )
    # A stand-in configuration, so that one experts module reads another value.
    vars(module)["config"] = types.SimpleNamespace(_experts_implementation="eager")
    with pytest.raises(SystemExit, match="experts"):
        v.implementation_in_effect(port)


@pytest.mark.parametrize("schema", [None, v.SCHEMA - 1, v.SCHEMA + 1, str(v.SCHEMA)])
def test_a_reference_of_another_schema_is_refused_when_loaded(
    tmp_path: Path, schema: object
) -> None:
    from tests.models.ports import compare_diffusion_gemma as compare

    record: dict[str, Any] = {"kind": "reference"}
    if schema is not None:
        record["schema"] = schema
    (tmp_path / "reference.json").write_text(json.dumps(record))
    with pytest.raises(SystemExit, match="schema"):
        compare._load_reference(tmp_path)
    record["schema"] = v.SCHEMA
    (tmp_path / "reference.json").write_text(json.dumps(record))
    assert compare._load_reference(tmp_path) == record
    # The command refuses it before anything else, the output included.
    (tmp_path / "reference.json").write_text(json.dumps({"schema": 1}))
    with pytest.raises(SystemExit, match="schema"):
        compare.main(
            [
                "compare",
                "--tiny",
                "--reference",
                str(tmp_path),
                "--output",
                str(tmp_path / "comparison"),
            ]
        )
    assert not (tmp_path / "comparison").exists()


def test_a_reference_without_the_requested_experts_is_refused() -> None:
    from tests.models.ports.compare_diffusion_gemma import check_against_reference

    with pytest.raises(SystemExit, match="experts implementation asked for"):
        check_against_reference({"mode": "tiny"}, ["cpu", "cpu"], tiny=True)


def test_outputs_must_be_new_or_empty(tmp_path: Path) -> None:
    assert v.check_output(tmp_path / "new") == (tmp_path / "new").resolve()
    (tmp_path / "used").mkdir()
    (tmp_path / "used" / "file").write_text("x")
    with pytest.raises(SystemExit):
        v.check_output(tmp_path / "used")


def test_outputs_inside_the_repository_must_be_ignored() -> None:
    with pytest.raises(SystemExit, match="not ignored"):
        v.check_output(v.ROOT / "tests" / "models" / "ports" / "not-ignored-output")


def test_records_are_written_atomically_as_json(tmp_path: Path) -> None:
    path = tmp_path / "record.json"
    v.write_json(path, {"a": [[1, 2], [3, 4]], "b": None})
    assert json.loads(path.read_text()) == {"a": [[1, 2], [3, 4]], "b": None}
    assert [item.name for item in tmp_path.iterdir()] == ["record.json"]


# --- the pipeline -------------------------------------------------------------


def test_smoke_pipeline_on_the_cpu(tmp_path: Path) -> None:
    output = tmp_path / "smoke"
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1"}
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "smoke", "--output", str(output)],
        cwd=v.ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, (
        completed.stdout[-4000:] + completed.stderr[-4000:]
    )
    assert "smoke: pass" in completed.stdout
    reference = json.loads((output / "reference" / "reference.json").read_text())
    comparison = json.loads((output / "comparison" / "comparison.json").read_text())
    v.check_result(comparison)
    assert reference["mode"] == comparison["mode"] == "tiny"
    judged = [item for item in comparison["tensors"] if item["role"] == "judged"]
    assert all(item["metrics"]["bit_equal"] for item in judged)
    # Judged bitwise beyond the window too, by tensor and by hash, in both
    # forms; the uncached second canvas is the only observation.
    for form in v.FORMS:
        for kept in (True, False):
            assert any(
                item["form"] == form
                and item["window_active"]
                and ("from_summary" in item["metrics"]) == kept
                for item in judged
            )
    observed = {
        (item["form"], item["call"])
        for item in comparison["tensors"]
        if item["role"] == "observation"
    }
    assert observed == {("uncached", "second")}
    # The estimate as generation passes it (every row, no mask) and the
    # mixed batch are judged apart, in both forms.
    for call in ("estimate-all", "estimate-mixed"):
        for form in v.FORMS:
            assert any(item["call"] == call and item["form"] == form for item in judged)
    runs = comparison["generation"]
    assert all(run["tokens_equal"] for run in runs if run["role"] == "judged")
    assert any(run["window_active"] and run["role"] == "judged" for run in runs)
    assert {
        (run["form"], run["prefix_writes"]) for run in runs if run["role"] != "judged"
    } == {("uncached", 2)}
    assert comparison["generator_check"]["randint_equal"]
    assert not list(output.glob("reference/tiny-checkpoint-*"))
    assert set(comparison["memory"]["peak_allocated_bytes"]) == {"first", "second"}

    # A saved reference tensor changed after the reference was recorded no
    # longer reconstructs its SHA-256: the comparison fails.
    case = next(case for case in reference["logits"] if case["tensors"] is not None)
    path = output / "reference" / "tensors" / f"{case['name']}.safetensors"
    tensors = load_file(path)
    key = sorted(tensors)[0]
    tensors[key] = tensors[key].clone()
    tensors[key].view(-1)[0] += 1
    save_file(tensors, path)
    corrupted = tmp_path / "corrupted"
    completed = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "compare",
            "--tiny",
            "--reference",
            str(output / "reference"),
            "--output",
            str(corrupted),
        ],
        cwd=v.ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr[-4000:]
    result = json.loads((corrupted / "comparison.json").read_text())
    assert result["summary"]["overall"]["verdict"] == "fail"
    failed = [
        item
        for item in result["tensors"]
        if item["metrics"].get("reconstruction_failed")
    ]
    assert failed and all(item["verdict"] == "fail" for item in failed)
    assert {item["case"] for item in failed} == {case["name"]}


# --- the kept records of the run on the published weights ----------------------

MANIFEST = Path(__file__).parent / "references" / f"{v.NAME}.records-manifest.json"
RECORDS = {
    "reference": "outputs/diffusion-gemma/reference-4/reference.json",
    "comparison": "outputs/diffusion-gemma/comparison-4/comparison.json",
    "tokenizer": "outputs/diffusion-gemma/tokenizer-2/tokenizer.json",
    "superseded calibration": "outputs/diffusion-gemma/calibration-2/calibration.json",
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
        assert len(entry["sha256"]) == 64 and int(entry["sha256"], 16) >= 0
        assert entry["size"] > 0
    assert manifest["summary"]["overall"]["verdict"] == "pass"
    assert manifest["summary"]["overall"]["failed"] == 0


def test_the_checkpoint_is_validated_by_the_kept_comparison() -> None:
    from dlmkit.models.diffusion_gemma.published import FORMAT

    (checkpoint,) = FORMAT.checkpoints
    assert checkpoint.name == v.NAME
    verdict = _manifest()["summary"]["overall"]["verdict"]
    assert checkpoint.validated is (verdict == "pass")


@pytest.mark.experiment_records
def test_the_kept_records_give_the_manifest() -> None:
    from tests.experiment_records import VARIABLE, mismatches

    manifest = _manifest()
    base = Path(os.environ[VARIABLE])
    assert mismatches(base, manifest["files"]) == []
    paths = {entry["role"]: base / entry["path"] for entry in manifest["files"]}
    files = {role: json.loads(path.read_text()) for role, path in paths.items()}
    comparison, reference = files["comparison"], files["reference"]
    v.check_result(comparison)
    tensors = v.summary_of(comparison["tensors"])
    generation = v.summary_of(comparison["generation"])
    overall = v.summary_of(comparison["tensors"] + comparison["generation"])
    expected = {"tensors": tensors, "generation": generation, "overall": overall}
    assert comparison["summary"] == expected == manifest["summary"]
    assert comparison["reference"]["sha256"] == v.file_sha256(paths["reference"])
    for role in ("reference", "comparison", "tokenizer"):
        assert files[role]["code"] == {
            "commit": manifest["code_commit"],
            "clean": True,
            "allow_dirty": False,
        }
    assert reference["repository"] == v.REPOSITORY
    assert reference["revision"] == v.REVISION
    assert files["tokenizer"]["all_equal"] is True
    assert files["superseded calibration"]["kind"] == "calibration"
