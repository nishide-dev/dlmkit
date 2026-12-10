"""``NemotronDiffusionSampler`` on the published Nemotron-Labs-Diffusion 8B
Instruct weights against the recorded comparison with the publisher's
generation routine (the records in ``tests/models/ports/references``:
``*.generation.<set>.json`` from ``generate_nemotron_generation_references.py``,
``*.generation-comparison.<set>.json`` from ``compare_nemotron_generation.py``;
the fixed cases in ``nemotron_generation_cases.py``).

While a set has not been recorded and compared, its tests are skipped (the
CPU set has been; the GPU sets have not; docs/validation.md). The records'
consistency with the fixed cases (including the set's own pinned commit and
the digest of its definition) needs no weights and runs in the normal suite
once the records exist. The tests that need the weights are marked
``published_ports`` and configured as ``test_published_ports.py``. With the
weights, the sampler is run again on each run of the set, in each form, and
must give the tokens and ``nfe`` that the comparison recorded for the
sampler; where the comparison classified a run as matching the routine,
those are also the routine's (its output, and its ``nfe`` corrected as the
comparison corrects it). On the CPU set, the cached form's teacher-forced
calls must hash as recorded, and as many of them must equal the routine's
bit for bit as the comparison found. The CPU set runs in float32 with one
thread, the GPU sets in bfloat16 on the first visible CUDA device; with an
8B network these runs are long.
"""

import json
from typing import Any

import pytest
import torch

from tests.models.ports import compare_nemotron_generation as compare
from tests.models.ports.test_published_ports import REFERENCES, _weights
from tests.support.published import from_directory

cases = compare.cases
SETS = tuple(cases.SETS)


def _records(name: str) -> tuple[dict[str, Any], dict[str, Any]]:
    record = REFERENCES / f"{cases.NAME}.generation.{name}.json"
    comparison = REFERENCES / f"{cases.NAME}.generation-comparison.{name}.json"
    if not record.is_file() or not comparison.is_file():
        pytest.skip(f"the set {name} has not been recorded and compared yet")
    return json.loads(record.read_text()), json.loads(comparison.read_text())


@pytest.mark.parametrize("name", SETS)
def test_the_records_are_of_the_fixed_cases(name: str) -> None:
    record, comparison = _records(name)
    case_set = cases.SETS[name]
    assert record["revision"] == comparison["revision"] == cases.REVISION
    assert record["set"] == comparison["set"] == name
    assert record["fixed"] and comparison["fixed"]
    assert record["code_md5"] == cases.CODE_MD5
    assert record["weights_sha256"] == cases.WEIGHTS_SHA256
    assert record["eos_token_id"] == cases.EOS_TOKEN_ID
    assert (record["device"], record["dtype"]) == (case_set.device, case_set.dtype)
    assert record["attention_implementation"] == cases.ATTENTION_IMPLEMENTATION
    assert not record["training"] and not comparison["training"]
    for side, pinned in [
        (record["environment"], cases.PUBLISHER_ENVIRONMENT),
        (comparison["environment"], cases.DLMKIT_ENVIRONMENT),
    ]:
        for package in ("torch", "transformers"):
            assert side[package].split("+")[0] == pinned[package]
        if case_set.threads is not None:
            assert side["threads"] == case_set.threads
    pinned = cases.pinned_commit(name)
    assert pinned is not None
    assert comparison["pinned_commit"] == record["dlmkit_commit"] == pinned
    assert (
        record["set_digest"]
        == comparison["set_digest"]
        == (compare.guard.set_digest(name))
    )
    assert comparison["weights_sha256"] == cases.WEIGHTS_SHA256
    assert comparison["forms"] == ["cached", "uncached"]
    assert comparison["publisher_record_sha256"] == compare.guard.digest_of(record)
    for recorded, compared in zip(record["runs"], comparison["runs"], strict=True):
        assert compared["publisher_run_sha256"] == compare.guard.digest_of(recorded)
    assert [run["name"] for run in record["runs"]] == [
        run.name for run in case_set.runs
    ]
    assert [run["name"] for run in comparison["runs"]] == [
        run.name for run in case_set.runs
    ]
    for run, recorded in zip(case_set.runs, record["runs"], strict=True):
        assert tuple(recorded["input_ids"]) == cases.PROMPTS[run.prompt].input_ids


def _model(name: str) -> Any:
    weights = _weights(cases.NAME)
    case_set = cases.SETS[name]
    if case_set.device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA device")
    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[case_set.dtype]
    return from_directory(cases.NAME, weights, dtype=dtype).to(case_set.device)


@pytest.fixture
def set_threads(request: pytest.FixtureRequest) -> Any:
    threads = torch.get_num_threads()
    wanted = cases.SETS[request.node.callspec.params["name"]].threads
    if wanted is not None:
        torch.set_num_threads(wanted)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


@pytest.mark.published_ports
@pytest.mark.parametrize("name", SETS)
def test_the_sampler_gives_the_compared_tokens_and_nfe(
    name: str,
    set_threads: None,
) -> None:
    record, comparison = _records(name)
    model = _model(name)
    device = next(model.parameters()).device
    failures = []
    with torch.no_grad():
        for run, recorded, compared in zip(
            cases.SETS[name].runs, record["runs"], comparison["runs"], strict=True
        ):
            setting = cases.SETTINGS[run.setting]
            prompt = torch.tensor([recorded["input_ids"]], device=device)
            for form, found in compared["forms"].items():
                output, _, _ = compare.run_sampler(
                    model, prompt, run.max_new_tokens, setting, form == "cached"
                )
                assert output.lengths is not None
                tokens = output.tokens[0, : int(output.lengths[0])].tolist()
                if (tokens, int(output.nfe)) != (
                    found["dlmkit_tokens"],
                    found["dlmkit_nfe"],
                ):
                    failures.append(f"{run.name} {form}: not the compared run")
                behaviour = found["behaviour"]
                if behaviour["classification"] == "match" and (
                    tokens
                    != compare.cut_at_eos(
                        recorded["output_ids"],
                        len(recorded["input_ids"]),
                        cases.EOS_TOKEN_ID,
                    )
                    or int(output.nfe) != behaviour["nfe_correspondence"]["expected"]
                ):
                    failures.append(f"{run.name} {form}: not the routine's run")
    assert not failures, "\n".join(failures)


@pytest.mark.published_ports
@pytest.mark.parametrize("name", ["cpu"])
def test_the_cached_teacher_forced_calls_hash_as_compared(
    name: str, set_threads: None
) -> None:
    record, comparison = _records(name)
    model = _model(name)
    failures = []
    with torch.no_grad():
        for run, recorded, compared in zip(
            cases.SETS[name].runs, record["runs"], comparison["runs"], strict=True
        ):
            calls = compare.publisher_calls(recorded)
            forced = compare.teacher_forced(
                model,
                calls,
                len(recorded["input_ids"]),
                run.max_new_tokens,
                cases.SETTINGS[run.setting].block_length,
                True,
            )
            statistics = compared["forms"]["cached"]["teacher_forced"]
            hashes = [compare.sha256(logits) for logits in forced]
            if hashes != [call["dlmkit_sha256"] for call in statistics["per_call"]]:
                failures.append(f"{run.name}: not the compared logits")
            equal = sum(
                found == call["logits"]["sha256"]
                for found, call in zip(hashes, recorded["calls"], strict=True)
            )
            if equal != statistics["bitwise_equal"]:
                failures.append(
                    f"{run.name}: {equal} calls equal to the routine's, "
                    f"{statistics['bitwise_equal']} compared"
                )
    assert not failures, "\n".join(failures)
