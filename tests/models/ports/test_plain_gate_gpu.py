"""The comparisons of ``plain_gate_families.py --device cuda``, proven on the
CPU: tiny checkpoints in bfloat16, with references of the GPU's kinds recorded
here from the composed model and, for the generation set, from the reference
of the routine (``test_plain_gate_families.py`` says how).

What this establishes: every registered GPU comparison is planned and the
registered GPU references are the ones the entrance expects; the comparisons
pass when the plain model reproduces them, and do not when it computes
otherwise, when the composed entrance does not reproduce them, or when a run
raises; what the registered criterion does not judge decides nothing; and how
the results of the two devices are checked as sets. What it does not:
anything about a GPU, which no test here uses.
"""

import dataclasses
import json
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import torch

from dlmkit.models._plain_registry import register_plain_models
from dlmkit.models.dream._plain_modeling import DreamModel
from dlmkit.models.nemotron_diffusion._plain_modeling import (
    NemotronLabsDiffusionModel,
)
from tests.models.ports import plain_gate
from tests.models.ports import plain_gate_families as gate
from tests.models.ports import test_nemotron_diffusion as nemotron_ports
from tests.models.ports import test_plain_gate_families as families
from tests.models.ports import test_ports as dream_ports
from tests.models.ports import test_published_generation as published_generation
from tests.support.published import checkpoints, from_directory

Register = Callable[[Callable[[], object]], None]

cases = gate.cases
DREAM, NEMOTRON, PASSED = families.DREAM, families.NEMOTRON, families.PASSED
DIFFUCODER = "diffucoder-7b-cpgrpo"
# The GPU's comparisons on the CPU, whose references record its settings.
MODE = dataclasses.replace(gate.GPU, device="cpu", conditions=plain_gate.CPU_CONDITIONS)
# Every route of the registered criterion, over the runs at temperature 0.
RUNS = (
    cases.Run("spider", "seed2", 8),
    cases.Run("gold", "eval", 16),
    cases.Run("gold", "seed1", 4),
    cases.Run("spider", "card_t05", 32),
)
ENDINGS = gate.compare.REQUIRED_ENDINGS
ARISING_ENDINGS = tuple(end for end in ENDINGS if end != "eos_reveal")


def _dream_generation(weights: Path) -> dict[str, Any]:
    model = from_directory(DREAM, weights, dtype=MODE.dtype)
    options: dict[str, dict[str, Any]] = {
        name: {"max_new_tokens": 4, "steps": 4, "alg": "entropy", "temperature": 0.0}
        for name in published_generation.DREAM_RUNS
    }
    options["defaults"] = {"max_new_tokens": 4}
    options["origin_t02"] = {
        "max_new_tokens": 4,
        "steps": 4,
        "alg": "origin",
        "temperature": 0.2,
    }
    runs = []
    for seed, (name, chosen) in enumerate(options.items()):
        sampler, new_tokens = published_generation.dream_sampler(chosen)
        prompt = torch.tensor([[1, 2, 3, 4, 5], [1, 1, 6, 7, 8]])
        mask = torch.tensor([[1, 1, 1, 1, 1], [0, 0, 1, 1, 1]])
        out = sampler.sample(
            model,
            prompt_ids=prompt,
            attention_mask=mask,
            seq_len=5 + new_tokens,
            generator=torch.Generator().manual_seed(seed),
        )
        runs.append(
            {
                "name": name,
                "seed": seed,
                "options": chosen,
                "input_ids": prompt.tolist(),
                "attention_mask": mask.tolist(),
                "output_ids": out.tokens.tolist(),
            }
        )
    return {**families._header(DREAM, MODE), "runs": runs}


@pytest.fixture(scope="module")
def dream_files(tmp_path_factory: pytest.TempPathFactory) -> Path:
    root = tmp_path_factory.mktemp("dream")
    weights = root / "weights"
    dream_ports._write_published(weights, "dream")
    families._dream_tokenizer(weights)
    families._write(root, DREAM, "gpu", families._dream_reference(weights, MODE))
    families._write(root, DREAM, "generation", _dream_generation(weights))
    return root


@pytest.fixture(scope="module")
def nemotron_files(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    root = tmp_path_factory.mktemp("nemotron")
    weights = root / "weights"
    nemotron_ports._write_published(weights, torch_dtype="float32", eos_token_id=11)
    families._nemotron_tokenizer(weights)
    with pytest.MonkeyPatch.context() as patch, torch.random.fork_rng(devices=[]):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            families._use_small_set(patch, weights, MODE, RUNS)
            inputs = families._nemotron_reference(weights)
            record, comparison = families._generation_references(weights, MODE)
        finally:
            torch.set_num_threads(threads)
    # Read for its inputs and chat only: recorded elsewhere.
    inputs["environment"]["torch"] = "0.0.0"
    families._write(root, NEMOTRON, "cpu", inputs)
    families._write(root, NEMOTRON, f"generation.{gate.GPU_SET}", record)
    families._write(root, NEMOTRON, f"generation-comparison.{gate.GPU_SET}", comparison)
    yield root


@pytest.fixture
def dream(dream_files: Path, plain_auto: Register) -> Path:
    plain_auto(register_plain_models)
    return dream_files


@pytest.fixture
def nemotron(
    nemotron_files: Path, plain_auto: Register, monkeypatch: pytest.MonkeyPatch
) -> Path:
    """The random model gives no EOS on demand: only the endings that arise
    are required, except where a test says otherwise."""
    plain_auto(register_plain_models)
    families._use_small_set(monkeypatch, nemotron_files / "weights", MODE, RUNS)
    monkeypatch.setattr(gate.compare, "REQUIRED_ENDINGS", ARISING_ENDINGS)
    return nemotron_files


def _run(name: str, root: Path, **options: Any) -> dict[str, Any]:
    return families._run(name, root, **{"mode": MODE, **options})


# --- what is planned ----------------------------------------------------------------


@pytest.mark.parametrize("name", [DREAM, "dream-v0-base-7b", DIFFUCODER])
def test_the_planned_dream_comparisons_are_complete(name: str) -> None:
    planned = gate.planned_comparisons(gate.DREAM, gate.GPU, name)
    runs = published_generation.RUNS[name]
    inputs = ["s16", "m16", "m128", "m512b2", "pad", "chat", "chatpad"]
    for entrance in ("composed", "plain"):
        for kind in ("logits", "shift"):
            assert [k[2] for k in planned if k[:2] == (entrance, kind)] == inputs
        assert (entrance, "tokenizer", "chat", None) in planned
        assert [k[2:] for k in planned if k[:2] == (entrance, "generation")] == [
            (run, form) for run in runs for form in ("loop", "step")
        ]
    assert [k[2] for k in planned if k[1] == "prediction"] == inputs
    shared = 7 + 7 + 1 + 2 * len(runs)
    assert len(planned) == len(set(planned)) == 2 * shared + 1 + 7 + 3
    assert {k[1] for k in planned} == set(gate.criteria_of(gate.DREAM, gate.GPU))


def test_the_planned_nemotron_comparisons_are_complete() -> None:
    """The primary runs are judged, as the registered criterion has it; the
    runs at a positive temperature are not among the comparisons."""
    planned = gate.planned_comparisons(gate.NEMOTRON, gate.GPU, NEMOTRON)
    runs = [run.name for run in cases.SETS["gpu-confirmation-2"].runs]
    primary = [name for name in runs if "_t05" not in name]
    assert (len(runs), len(primary)) == (14, 12)
    for entrance in ("composed", "plain"):
        found = [k for k in planned if k[0] == entrance]
        assert [k[2] for k in found if k[1] == "tokenizer"] == ["chat", "prompts"]
        assert [k[2] for k in found if k[1] == "confirmation"] == primary
        assert [k[2] for k in found if k[1] == "confirmation_set"] == [
            "gpu-confirmation-2"
        ]
    assert [k[:3] for k in planned if k[1] == "generate"] == [
        ("plain", "generate", name) for name in primary
    ]
    shared = 2 + 12 + 1
    assert len(planned) == len(set(planned)) == 2 * shared + 1 + 12 + 2 + 3
    assert {k[1] for k in planned} == set(gate.criteria_of(gate.NEMOTRON, gate.GPU))


@pytest.mark.parametrize("name", sorted(gate.CHECKPOINTS))
def test_the_registered_gpu_references_are_the_expected_ones(name: str) -> None:
    family = gate.CHECKPOINTS[name]
    references = {}
    for kind, suffix in family.files(gate.GPU).items():
        path = plain_gate.REFERENCES / f"{name}.{suffix}.json"
        reference, problems, _ = plain_gate.read_reference(kind, path)
        assert not problems and reference is not None
        references[kind] = reference
    assert gate.validate(family, references, gate.GPU, name) == []
    environments = gate._environments(references)
    assert {found["dtype"] for found in environments} == {"bfloat16"}
    for field in gate.GPU.conditions:
        assert field in environments[0]["environment"]


def test_the_stored_verdict_of_the_gpu_set_is_a_pass() -> None:
    path = plain_gate.REFERENCES / f"{gate.GPU_HISTORY}.{gate.GPU_SET}.json"
    stored = json.loads(path.read_text())["cached_bitwise_criterion"]
    assert stored["verdict"] == "pass"
    text = gate.GPU_CRITERIA["confirmation"]
    assert cases.GPU_CONFIRMATION_2_CRITERION is not None
    assert text.endswith(cases.GPU_CONFIRMATION_2_CRITERION)
    assert "not a rerun" in text


@pytest.mark.parametrize("name", [DREAM, DIFFUCODER])
def test_a_run_of_the_defaults_uses_the_familys_preset(name: str) -> None:
    reference = published_generation._reference(name)
    build = gate.dream_samplers(name)
    recorded = (
        published_generation.diffucoder_sampler
        if name == DIFFUCODER
        else published_generation.dream_sampler
    )
    for run in reference["runs"]:
        sampler, length = build(run["options"])
        expected, expected_length = recorded(run["options"])
        assert type(sampler) is type(expected)
        assert (vars(sampler), length) == (vars(expected), expected_length)


# --- the comparisons ----------------------------------------------------------------


def test_it_passes_when_the_plain_dream_reproduces_the_references(dream: Path) -> None:
    result = _run(DREAM, dream)
    assert families._not_passed(result) == []
    assert [plain_gate._key(item) for item in result["comparisons"]] == (
        gate.planned_comparisons(gate.DREAM, MODE, DREAM)
    )
    assert (result["verdict"], result["composed_verdict"]) == (PASSED, PASSED)
    assert result["dtype"] == "bfloat16"
    assert set(result["references"]) == {"gpu", "generation"}


def test_it_passes_when_the_plain_nemotron_reproduces_the_references(
    nemotron: Path,
) -> None:
    result = _run(NEMOTRON, nemotron)
    assert families._not_passed(result) == []
    assert [plain_gate._key(item) for item in result["comparisons"]] == (
        gate.planned_comparisons(gate.NEMOTRON, MODE, NEMOTRON)
    )
    assert result["generation_set"]["verdict"] == {"composed": PASSED, "plain": PASSED}
    first = result["generation_set"]["first_set"]
    assert (first["verdict"], first["run_here"]) == ("fail", False)
    # The secondary run and the uncached form are observed, not judged.
    secondary = "spider-card_t05-32"
    assert secondary not in {item["case"] for item in result["comparisons"]}
    for entrance, seen in result["observations"]["generation"].items():
        assert list(seen) == [run.name for run in RUNS]
        assert all({"uncached", "teacher_forced"} <= set(run) for run in seen.values())
        assert seen[secondary]["primary"] is False
        assert seen[secondary]["cached"]["judged"] == gate.compare.MEETS
        assert ("generate" in seen[secondary]) == (entrance == "plain")


def test_a_required_ending_that_does_not_arise_leaves_the_set_inconclusive(
    nemotron: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gate.compare, "REQUIRED_ENDINGS", ENDINGS)
    result = _run(NEMOTRON, nemotron)
    for entrance in ("composed", "plain"):
        found = {"entrance": entrance, "kind": "confirmation_set"}
        assert families._verdicts(result, **found) == {"inconclusive"}
    (item,) = [
        item
        for item in result["comparisons"]
        if (item["entrance"], item["kind"]) == ("composed", "confirmation_set")
    ]
    assert item["details"]["reasons"] == ["not observed: eos_reveal"]
    assert result["verdict"] == "inconclusive"


@pytest.mark.parametrize("name", [DREAM, NEMOTRON])
def test_a_plain_model_that_computes_otherwise_fails(
    dream: Path, nemotron: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    forward_of: Any = DreamModel if name == DREAM else NemotronLabsDiffusionModel
    forward = forward_of.forward

    def moved(self: Any, *args: Any, **kwargs: Any) -> Any:
        out = forward(self, *args, **kwargs)
        out.logits[..., 0] += 1.0
        return out

    monkeypatch.setattr(forward_of, "forward", moved)
    result = _run(name, dream if name == DREAM else nemotron)
    assert (result["composed_verdict"], result["verdict"]) == (PASSED, "fail")
    kinds = ["logits"] if name == DREAM else ["confirmation", "confirmation_set"]
    for kind in kinds:
        assert families._verdicts(result, entrance="plain", kind=kind) == {"fail"}
    if name == NEMOTRON:
        assert result["generation_set"]["verdict"]["plain"] == "fail"


def test_a_dream_run_with_other_tokens_fails_in_both_forms(
    dream: Path, tmp_path: Path
) -> None:
    root = Path(shutil.copytree(dream, tmp_path / "copy"))
    path = root / "references" / f"{DREAM}.generation.json"
    reference = json.loads(path.read_text())
    reference["runs"][1]["output_ids"][0][-1] += 1
    path.write_text(json.dumps(reference))
    result = _run(DREAM, root)
    name = published_generation.DREAM_RUNS[1]
    assert families._not_passed(result) == [
        (entrance, "generation", name, form, verdict)
        for entrance, verdict in (("composed", "fail"), ("plain", "inconclusive"))
        for form in ("loop", "step")
    ]
    assert result["verdict"] == "inconclusive"


def _with_the_comparison(root: Path, tmp_path: Path, edit: Callable[..., Any]) -> Path:
    copy = Path(shutil.copytree(root, tmp_path / "copy"))
    file = f"{NEMOTRON}.generation-comparison.{gate.GPU_SET}.json"
    path = copy / "references" / file
    comparison = json.loads(path.read_text())
    edit(comparison)
    path.write_text(json.dumps(comparison))
    return copy


def test_the_uncached_form_and_teacher_forcing_decide_nothing(
    nemotron: Path, tmp_path: Path
) -> None:
    def edit(comparison: dict[str, Any]) -> None:
        for run in comparison["runs"]:
            run["forms"]["uncached"]["dlmkit_tokens"][-1] += 1
            for call in run["forms"]["cached"]["teacher_forced"]["per_call"]:
                call["dlmkit_sha256"] = "0" * 64

    result = _run(NEMOTRON, _with_the_comparison(nemotron, tmp_path, edit))
    assert families._not_passed(result) == []
    for seen in result["observations"]["generation"].values():
        for run in seen.values():
            assert not run["uncached"]["tokens_equal_the_recorded_comparisons"]
            assert not run["teacher_forced"]["equal_the_recorded_comparisons"]


def test_evidence_the_criterion_refuses_fails_the_composed_and_decides_no_plain(
    nemotron: Path, tmp_path: Path
) -> None:
    """Logits of the routine that the registered comparison did not find
    finite are malformed evidence, a fail by the criterion."""

    def edit(comparison: dict[str, Any]) -> None:
        pair = comparison["runs"][0]["forms"]["cached"]["pairing"]["paired"][0]
        pair["publisher_finite"] = False

    result = _run(NEMOTRON, _with_the_comparison(nemotron, tmp_path, edit))
    run = RUNS[0].name
    assert families._verdicts(result, entrance="composed", case=run) == {"fail"}
    for kind in ("confirmation", "generate"):
        found = {"entrance": "plain", "kind": kind, "case": run}
        assert families._verdicts(result, **found) == {"inconclusive"}
    assert result["generation_set"]["verdict"] == {
        "composed": "fail",
        "plain": "inconclusive",
    }


def test_a_run_out_of_the_criterions_scope_is_inconclusive(
    nemotron: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(gate.compare, "mask_before_eos", lambda *_: True)
    result = _run(NEMOTRON, nemotron)
    assert families._verdicts(result, kind="confirmation") == {"inconclusive"}
    assert families._verdicts(result, kind="confirmation_set") == {"inconclusive"}


# --- computations that do not finish ------------------------------------------------


def test_a_generate_that_raises_is_not_run_alone(
    nemotron: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raising = families._raising(RuntimeError(families.SECRET))
    monkeypatch.setattr(NemotronLabsDiffusionModel, "generate", raising)
    result = _run(NEMOTRON, nemotron)
    assert {found[1] for found in families._not_passed(result)} == {"generate"}
    assert families._verdicts(result, kind="generate") == {"not_run"}
    assert result["verdict"] == "not_run"
    assert families.SECRET not in json.dumps(result)


def test_a_sampler_that_raises_leaves_the_run_and_the_set_not_run(
    nemotron: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_sampler = gate.compare.run_sampler

    def broken(model: Any, prompt: Any, new_tokens: int, *rest: Any) -> Any:
        if new_tokens == RUNS[1].max_new_tokens:
            raise RuntimeError(families.SECRET)
        return run_sampler(model, prompt, new_tokens, *rest)

    monkeypatch.setattr(gate.compare, "run_sampler", broken)
    result = _run(NEMOTRON, nemotron)
    found = {(i[1], i[2]) for i in families._not_passed(result) if i[4] == "not_run"}
    assert found == {
        ("confirmation", RUNS[1].name),
        ("confirmation_set", gate.GPU_SET),
    }
    assert families.SECRET not in json.dumps(result)


# --- what is refused ----------------------------------------------------------------


def test_the_gpus_settings_are_compared_before_loading(
    dream: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """References that record no GPU are not those of a GPU run."""
    raising = families._raising(AssertionError("loaded"))
    monkeypatch.setattr(gate, "_run", raising)
    result = _run(DREAM, dream, conditions=gate.GPU.conditions)
    assert result["skipped"]["reason"] == "conditions"
    assert "gpu" in result["conditions"]["differences"]


@pytest.mark.parametrize("kind", ["generation", "generation-comparison"])
def test_a_gpu_reference_of_another_set_loads_nothing(
    nemotron: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    root = families._edited(
        nemotron,
        tmp_path,
        NEMOTRON,
        f"{kind}.{gate.GPU_SET}",
        lambda r: r.update(set_digest="0"),
    )
    raising = families._raising(AssertionError("loaded"))
    monkeypatch.setattr(gate, "_run", raising)
    result = _run(NEMOTRON, root)
    assert result["skipped"]["reason"] == "reference_invalid"


@pytest.mark.parametrize("visible", [0, 2])
def test_the_command_needs_exactly_one_gpu(
    dream: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, visible: int
) -> None:
    monkeypatch.setattr(torch.cuda, "device_count", lambda: visible)
    command = families._command(dream, tmp_path / "result.json", "--device", "cuda")
    with pytest.raises(SystemExit, match="exactly one"):
        gate.main(command)


def test_the_command_runs_the_gpu_in_one_process(dream: Path, tmp_path: Path) -> None:
    extra = ("--device", "cuda", "--workers", "2")
    with pytest.raises(SystemExit, match="one process"):
        gate.main(families._command(dream, tmp_path / "result.json", *extra))


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_the_command_gives_the_mode_of_the_device(
    dream: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    seen = []

    def run_gate(*_: Any, mode: gate.Mode, **__: Any) -> dict[str, Any]:
        seen.append(mode)
        return {"comparisons": [], "verdict": "not_run"}

    monkeypatch.setattr(plain_gate, "hub_offline", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(gate, "run_gate", run_gate)
    output = tmp_path / "result.json"
    assert gate.main(families._command(dream, output, "--device", device)) == 1
    assert seen == [{"cpu": gate.CPU, "cuda": gate.GPU}[device]]


# --- a set of results ---------------------------------------------------------------

DIFFUSION_GEMMA = "diffusiongemma-26b-a4b-it"


def _results() -> list[dict[str, Any]]:
    results = [{**result, "device": "cuda"} for result in families._results()]
    gemma = {**results[0], "model": DIFFUSION_GEMMA}
    del gemma["composed_verdict"]
    return [*results, gemma]


def test_a_gpu_set_also_holds_diffusion_gemma() -> None:
    assert checkpoints()[DIFFUSION_GEMMA].validated
    assert gate.result_set_problems(_results()) == []
    assert gate.result_set_problems(_results()[:-1]) == [
        f"{DIFFUSION_GEMMA}: 0 results"
    ]
    failed = _results()
    failed[-1]["verdict"] = "fail"
    assert gate.result_set_problems(failed) == [f"{DIFFUSION_GEMMA}: verdict is fail"]
    # Only DiffusionGemma has no composed entrance.
    lacking = _results()
    del lacking[0]["composed_verdict"]
    assert gate.result_set_problems(lacking) == [f"{DREAM}: composed_verdict is None"]


def test_a_cpu_set_holds_no_diffusion_gemma() -> None:
    results = [{**result, "device": "cpu"} for result in _results()]
    assert gate.result_set_problems(results[:-1]) == []
    assert gate.result_set_problems(results) == [
        "1 results of no validated checkpoint of the two families"
    ]


@pytest.mark.parametrize("other", ["cpu", "another", None])
def test_results_of_two_devices_are_not_one_set(other: str | None) -> None:
    results = _results()
    results[0]["device"] = other
    assert gate.result_set_problems(results) == [
        "the results are not all of the CPU or all of the GPU"
    ]
