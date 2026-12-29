"""``NemotronDiffusionSampler`` on the published Nemotron-Labs-Diffusion 8B
Instruct weights against the recorded comparison with the publisher's
generation routine (the records in ``tests/models/ports/references``:
``*.generation.<set>.json`` from ``generate_nemotron_generation_references.py``,
``*.generation-comparison.<set>.json`` from ``compare_nemotron_generation.py``;
the fixed cases in ``nemotron_generation_cases.py``).

While a set has not been recorded and compared, its tests are skipped (all
five sets have been: the two CPU sets and the three GPU sets;
docs/validation/published-ports.md). The records' consistency with the fixed cases
(including the set's own pinned commit and the digest of its definition)
needs no weights and runs in the normal suite once the records exist. The
tests that need the weights are marked ``published_ports`` and configured as
``test_published_ports.py``. With the weights, the tokenizer must give every
fixed prompt's ids (as the recording checks before it runs), and the sampler
is run again on each run of the replayed sets, in each form, and must give
the tokens and ``nfe`` that the comparison recorded for the sampler; where the
comparison classified a run as matching the routine, those are also the
routine's (its output, and its ``nfe`` corrected as the comparison corrects
it). On the CPU sets, the cached form's teacher-forced calls must hash as
recorded, and as many of them must equal the routine's bit for bit as the
comparison found, except, in the first CPU set, the two runs with
``block_length = 1``, whose one-position calls the port has made without a
mask since the records were made (strict expected failures; the records are
kept as they are). Each test runs per run of the set. The CPU sets run in
float32 with one thread, the GPU sets in bfloat16 on the first visible CUDA
device; with an 8B network these runs are long.

The three GPU records (exploratory, confirmation and second confirmation)
are each evidence of one comparison, not a deterministic regression
baseline. Replaying one checks repeatability of the sampler's recorded
run, not agreement with the publisher; a different result is not by itself
a sampler failure. Only the second confirmation set is replayed, and only
when ``DLMKIT_REPLAY_GPU_RECORDS=1`` is set: the exploratory and the
confirmation set were recorded before the port changed how it passes
all-allowed and causal attention structures, and are kept as records. The
check of all three against the fixed cases needs no weights and always runs.
For the confirmation set,
the verdict the comparison stored (``gpu_criterion``) must also be the
criterion's own result recomputed from the record, which needs no weights;
for the second confirmation set, likewise the verdict and the report it
stored (``cached_bitwise_criterion``), recomputed from both records.
"""

import json
import os
import re
from pathlib import Path
from typing import Any

import pytest
import torch
from transformers import PreTrainedTokenizerFast

from tests.models.ports import compare_nemotron_generation as compare
from tests.models.ports.complete_loading import read_complete
from tests.models.ports.test_published_ports import REFERENCES, _weights
from tests.support.published_checkpoints import method_of

cases = compare.cases
SETS = tuple(cases.SETS)
# Sets kept as records only: they were recorded before the port changed how it
# passes all-allowed and causal attention structures.
NOT_REPLAYED = ("gpu-exploratory", "gpu-confirmation")
REPLAYED = tuple(name for name in SETS if name not in NOT_REPLAYED)
# A replayed set whose record is not a regression baseline for the sampler.
GPU_RECORD = "gpu-confirmation-2"
REPLAY_GPU_RECORDS = "DLMKIT_REPLAY_GPU_RECORDS"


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


def test_the_stored_gpu_verdict_is_the_criterions_own_result() -> None:
    """The confirmation set's stored verdict is what the criterion gives on
    the comparison as recorded; nothing is re-judged by hand."""
    _, comparison = _records("gpu-confirmation")
    stored = comparison.pop("gpu_criterion")
    assert stored["criterion"] == cases.GPU_CONFIRMATION_CRITERION
    assert stored["reporting"] == cases.GPU_CONFIRMATION_REPORTING
    assert compare.judge_set(comparison) == stored


def _as_the_first_writer_stored_it(text: str) -> str:
    """``text`` as the records' writer stored a JSON string up to and
    including the second confirmation set's records: it put every bracketed
    run of characters without quotes, brackets or braces on one line, inside
    strings too (the writer now keeps strings unchanged)."""
    written = json.dumps({"text": text}, indent=1)
    written = re.sub(
        r"\[[^\[\]{}\"]*\]", lambda m: re.sub(r"\s+", "", m.group()), written
    )
    return json.loads(written)["text"]


def test_the_first_writer_joined_a_bracketed_list_inside_a_string() -> None:
    assert (
        _as_the_first_writer_stored_it("tensor [1, n, V]; ok") == "tensor [1,n,V]; ok"
    )
    assert _as_the_first_writer_stored_it('a ["b", c]') == 'a ["b", c]'


@pytest.mark.parametrize(
    "path",
    sorted(REFERENCES.glob(f"{cases.NAME}.generation*.json")),
    ids=lambda path: path.name,
)
def test_the_writer_gives_each_committed_record_byte_for_byte(
    path: Path, tmp_path: Path
) -> None:
    out = tmp_path / path.name
    compare.guard.write_json(out, json.loads(path.read_text()))
    assert out.read_bytes() == path.read_bytes()


def test_the_stored_second_confirmation_verdict_is_the_criterions_own_result() -> None:
    """The second confirmation set's stored verdict, reasons, per-run
    results, coverage, headline and report are what the criterion gives on
    the two records as committed; nothing is re-judged by hand."""
    record, comparison = _records("gpu-confirmation-2")
    stored = comparison["cached_bitwise_criterion"]
    criterion = cases.GPU_CONFIRMATION_2_CRITERION
    assert criterion is not None
    assert stored["criterion"] == _as_the_first_writer_stored_it(criterion)
    assert stored["reporting"] == cases.GPU_CONFIRMATION_2_REPORTING
    judged = compare.judge_cached_bitwise(comparison, record)
    assert judged["criterion"] == criterion
    assert {key: value for key, value in judged.items() if key != "criterion"} == {
        key: value for key, value in stored.items() if key != "criterion"
    }
    assert (stored["verdict"], stored["reasons"]) == ("pass", [])


@pytest.mark.published_ports
def test_the_tokenizer_gives_the_fixed_prompt_ids() -> None:
    # The class the published tokenizer_config.json names, read directly,
    # and the chat template as the recording applies it (no model is run).
    tokenizer = PreTrainedTokenizerFast.from_pretrained(_weights(cases.NAME))
    prompts = {**cases.PROMPTS, **cases.DEVELOPMENT_PROMPTS}
    found = {}
    for name, prompt in prompts.items():
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt.question}],
            add_generation_prompt=True,
            tokenize=False,
        )
        found[name] = tuple(tokenizer(text, add_special_tokens=False)["input_ids"])
    assert found == {name: prompt.input_ids for name, prompt in prompts.items()}


_MODELS: dict[str, Any] = {}


def _model(name: str) -> Any:
    """The set's model, loaded once per module (a test runs per run of the
    set, and the network has 8B parameters)."""
    if name not in _MODELS:
        weights = _weights(cases.NAME)
        case_set = cases.SETS[name]
        if case_set.device == "cuda" and not torch.cuda.is_available():
            pytest.skip("no CUDA device")
        dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[case_set.dtype]
        _MODELS.clear()
        network = read_complete(cases.NAME, weights, dtype=dtype)
        bound = method_of(cases.NAME, network).bind(network)
        _MODELS[name] = bound.to(case_set.device)
    return _MODELS[name]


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


def _runs(
    names: tuple[str, ...], expected_to_fail: dict[tuple[str, str], str] | None = None
):
    """``(name, index)`` for every run of the sets, with the set's and the
    run's names as the test id; the runs in ``expected_to_fail``, by set and
    run name, are strict expected failures, with the reason given there."""
    params = []
    for name in names:
        for index, run in enumerate(cases.SETS[name].runs):
            marks = []
            reason = (expected_to_fail or {}).get((name, run.name))
            if reason is not None:
                marks = [pytest.mark.xfail(strict=True, reason=reason)]
            params.append(
                pytest.param(name, index, id=f"{name}-{run.name}", marks=marks)
            )
    return params


@pytest.mark.published_ports
@pytest.mark.parametrize(("name", "index"), _runs(REPLAYED))
def test_the_sampler_gives_the_compared_tokens_and_nfe(
    name: str,
    index: int,
    set_threads: None,
) -> None:
    if name == GPU_RECORD and os.environ.get(REPLAY_GPU_RECORDS) != "1":
        pytest.skip(
            f"{name} is a GPU record: its replay checks repeatability, not agreement "
            f"with the publisher (set {REPLAY_GPU_RECORDS}=1 to run it)"
        )
    record, comparison = _records(name)
    model = _model(name)
    device = next(model.parameters()).device
    run = cases.SETS[name].runs[index]
    recorded, compared = record["runs"][index], comparison["runs"][index]
    assert recorded["name"] == compared["name"] == run.name
    failures = []
    with torch.no_grad():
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
                print("mismatch:", failures[-1], flush=True)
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
                print("mismatch:", failures[-1], flush=True)
    assert not failures, "\n".join(failures)


# The two runs of the first CPU set with block_length = 1 (the second CPU
# set has runs of the same names, recorded after the change and not expected
# to fail). Every call after the prompt in them is a one-position
# causal call over the cache, which the port now makes without an attention
# mask (the call transformers' own decoding makes); under the transformers
# release of the records that rounds differently from the all-zero bias it
# passed when they were recorded, so the logits no longer equal the
# recorded ones. The records are kept as the evidence of the comparison as
# it was made.
_UNMASKED_SINGLE_QUERY = (
    "the port now makes this run's one-position calls without a mask, so its "
    "logits no longer equal the ones recorded before that change; the record "
    "is kept as the evidence of the recorded comparison"
)
CHANGED_SINCE_RECORDED = {
    ("cpu", "capital-seed1-64"): _UNMASKED_SINGLE_QUERY,
    ("cpu", "colors-seed1-64"): _UNMASKED_SINGLE_QUERY,
}


@pytest.mark.published_ports
@pytest.mark.parametrize(
    ("name", "index"),
    _runs(("cpu", "cpu-2"), expected_to_fail=CHANGED_SINCE_RECORDED),
)
def test_the_cached_teacher_forced_calls_hash_as_compared(
    name: str, index: int, set_threads: None
) -> None:
    record, comparison = _records(name)
    model = _model(name)
    run = cases.SETS[name].runs[index]
    recorded, compared = record["runs"][index], comparison["runs"][index]
    assert recorded["name"] == compared["name"] == run.name
    failures = []
    with torch.no_grad():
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
            f"{run.name}: {equal} of {len(hashes)} calls equal to the routine's, "
            f"{statistics['bitwise_equal']} compared"
        )
    assert not failures, "\n".join(failures)
