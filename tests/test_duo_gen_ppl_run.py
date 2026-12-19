"""The Duo generative-perplexity experiment's script: the publisher's
decoding and precision path, generation in seeded chunks and its scoring,
the pilot and its registration, the guard, the registered run with its
records and the single judgement, and the smoke test. A tiny random Duo
model, the tiny stand-in scorer of the evaluation tests and temporary git
repositories on the CPU; no network."""

import importlib.util
import json
import random
import shutil
import subprocess
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch
from transformers import PreTrainedTokenizerBase

from dlmkit.functional.uniform import plug_in_log_probs
from dlmkit.types import DiffusionState

REPOSITORY = Path(__file__).resolve().parents[1]
SCRIPT = REPOSITORY / "experiments" / "duo_gen_ppl" / "run.py"
CPU = torch.device("cpu")
RUNS = ["main", "pair"]

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


@pytest.fixture(scope="module")
def run() -> ModuleType:
    spec = importlib.util.spec_from_file_location("duo_gen_ppl_run", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _scorer(run: ModuleType) -> Any:
    scorer, _ = run.stand_in_scorer(REPOSITORY)
    return scorer


def _config(run: ModuleType) -> dict[str, Any]:
    """The configuration scaled to the tiny model and the stand-in scorer
    (257 ids, the Duo model's extra id 257): 8 steps, canvases of 12,
    batches of 4, a pilot of 8 samples, 12 main and 8 pair samples."""
    _, pin = run.stand_in_scorer(REPOSITORY)
    config = run.smoke_config(
        run.CONFIG,
        steps=8,
        sequence_length=12,
        batch_size=4,
        pilot_samples=8,
        num_samples={"main": 12, "pair": 8},
        scoring={
            "scorer": pin,
            "vocab_size": 257,
            "generated_vocab_size": 258,
            "special_id": 257,
            "max_length": 16,
        },
    )
    config["checkpoint"] = {"name": "tiny"}
    config["rule"]["provisional"] = False
    return config


def _generate(
    run: ModuleType, seed: int, precision: str = "fp32", model: Any = None
) -> torch.Tensor:
    config = _config(run)
    return run.generate_chunk(
        model or run.tiny_model(258),
        run.make_sampler(config["runs"]["main"]["sampler"]),
        count=4,
        sequence_length=12,
        seed=seed,
        precision=precision,
        device=CPU,
    )


# The decoding.


def test_the_clean_up_is_transformers_clean_up_of_tokenization_spaces(
    run: ModuleType,
) -> None:
    draw = random.Random(0)
    pieces = [" ", ".", "?", "!", ",", "'", "n", "t", "m", "s", "v", "e", "r", "a"]
    for _ in range(2000):
        text = "".join(draw.choice(pieces) for _ in range(draw.randint(0, 24)))
        expected = PreTrainedTokenizerBase.clean_up_tokenization(
            None,  # ty: ignore[invalid-argument-type]  # the method reads no attribute
            text,
        )
        assert run.clean_up_tokenization(text) == expected


def test_the_extra_id_is_decoded_as_pad_text_and_the_spaces_cleaned(
    run: ModuleType,
) -> None:
    scorer = _scorer(run)
    scoring = _config(run)["scoring"]
    decode = run.make_decode(scorer.tokenizer, scoring)
    ids = scorer.tokenizer.encode("ab . c ?").ids
    assert decode(ids) == "ab. c?"
    assert decode([*ids[:2], 257, *ids[2:], 256]) == "ab[PAD]. c?<|endoftext|>"
    assert decode([257, 257]) == "[PAD][PAD]"
    without = run.make_decode(
        scorer.tokenizer, {**scoring, "clean_up_tokenization_spaces": False}
    )
    assert without(ids) == "ab . c ?"
    # The scorer's own tokenizer is unchanged: it reads [PAD] as plain text.
    assert scorer.tokenizer.get_vocab_size(with_added_tokens=True) == 257
    ids = scorer.tokenizer.encode("[PAD]").ids
    assert len(ids) == 5 and all(i < 256 for i in ids)


def test_a_pad_text_that_does_not_get_the_extra_id_is_refused(
    run: ModuleType,
) -> None:
    scorer = _scorer(run)
    scoring = _config(run)["scoring"]
    with pytest.raises(ValueError, match="not 300"):
        run.make_decode(scorer.tokenizer, {**scoring, "special_id": 300})
    with pytest.raises(ValueError, match="already holds"):
        run.make_decode(scorer.tokenizer, {**scoring, "special_text": "<|endoftext|>"})


# The precision paths.


def _prediction(run: ModuleType, model: Any, precision: str) -> Any:
    torch.manual_seed(1)
    x = torch.randint(0, 258, (2, 12))
    state = DiffusionState(x=x, t=torch.tensor([0.3, 0.7]))
    with run.precision_path(model, precision, CPU):
        return model.predict(state), state


def test_the_publisher_path_rounds_the_log_softmax_of_the_bf16_output(
    run: ModuleType,
) -> None:
    model = run.tiny_model(258)
    seen: list[torch.Tensor] = []
    # Registered first, so it sees the network's output before the rounding.
    handle = model.network.register_forward_hook(
        lambda module, args, output: seen.append(output.logits.clone())
    )
    try:
        prediction, state = _prediction(run, model, "publisher_bf16")
    finally:
        handle.remove()
    (raw,) = seen
    assert raw.dtype == torch.bfloat16
    rounded = raw.float().log_softmax(-1).to(torch.bfloat16)
    alpha = model.process.schedule.alpha(state.t.double())
    one_minus = model.process.schedule.one_minus_alpha(state.t.double())
    expected = plug_in_log_probs(
        rounded.float().log_softmax(-1), state.x, alpha, one_minus
    )
    torch.testing.assert_close(prediction.log_probs, expected, rtol=0, atol=0)
    assert torch.equal(prediction.logits, rounded)


def test_the_hook_is_removed_after_the_publisher_path(run: ModuleType) -> None:
    model = run.tiny_model(258)
    before, _ = _prediction(run, model, "fp32")
    _prediction(run, model, "publisher_bf16")
    after, _ = _prediction(run, model, "fp32")
    torch.testing.assert_close(after.log_probs, before.log_probs, rtol=0, atol=0)
    assert after.logits.dtype == torch.float32
    with (
        pytest.raises(RuntimeError, match="inside"),
        run.precision_path(model, "publisher_bf16", CPU),
    ):
        raise RuntimeError("inside")
    assert not model.network._forward_hooks


def test_the_paths_differ_and_an_unknown_precision_is_refused(
    run: ModuleType,
) -> None:
    model = run.tiny_model(258)
    fp32, _ = _prediction(run, model, "fp32")
    bf16, _ = _prediction(run, model, "publisher_bf16")
    assert not torch.equal(fp32.log_probs, bf16.log_probs)
    with (
        pytest.raises(ValueError, match="unknown precision"),
        run.precision_path(model, "bf16", CPU),
    ):
        pass


# Generation and scoring.


@pytest.mark.parametrize("precision", ["publisher_bf16", "fp32"])
def test_a_chunk_is_reproducible_from_its_seed(run: ModuleType, precision: str) -> None:
    first = _generate(run, 5, precision)
    assert first.shape == (4, 12) and first.dtype == torch.int64
    assert torch.equal(first, _generate(run, 5, precision))
    assert not torch.equal(first, _generate(run, 6, precision))


def test_the_scores_are_the_librarys_scores_of_the_publishers_text(
    run: ModuleType,
) -> None:
    from dlmkit.evaluation import UnconditionalGeneration

    config = _config(run)
    scorer = _scorer(run)
    tokens = _generate(run, 5)
    tokens[0, 3] = 257
    values = run.score_chunk(scorer, tokens, config["scoring"])
    assert sorted(values) == sorted(run.rule.VALUE_KEYS)
    task = UnconditionalGeneration(
        4,
        12,
        decode=run.make_decode(scorer.tokenizer, config["scoring"]),
        decoding="d",
        scorer=scorer,
        eos_targets="first",
        max_length=16,
        truncation="allow",
    )
    rows = task.score([{"index": i} for i in range(4)], tokens).per_example
    assert values["nll_sum"] == [row["nll_sum"] for row in rows]
    assert values["entropy"] == [row["entropy"] for row in rows]


def test_an_id_outside_the_generated_vocabulary_is_refused(run: ModuleType) -> None:
    tokens = torch.full((1, 12), 258)
    with pytest.raises(ValueError, match=r"outside \[0, 258\)"):
        run.score_chunk(_scorer(run), tokens, _config(run)["scoring"])


# A repository with a pilot and a registration.


def _git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=root,
        check=True,
        capture_output=True,
    )


def _repository(run: ModuleType, tmp_path: Path, register: bool = True) -> Path:
    root = tmp_path / "repo"
    (root / "experiments" / "duo_gen_ppl").mkdir(parents=True)
    (root / "src").mkdir()
    (root / "src" / "module.py").write_text("x = 1\n")
    (root / "uv.lock").write_text("lock\n")
    (root / ".gitignore").write_text("/outputs/\n")
    (root / run.CONFIG_PATH).write_text(json.dumps(_config(run), indent=2) + "\n")
    _git(root, "init", "-q")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "code")
    if register:
        content = (root / run.CONFIG_PATH).read_bytes()
        runs = run.pilot_runs(
            run.tiny_model(258), _scorer(run), config=_config(run), device=CPU
        )
        out = root / run.RELATIVE_OUT / "pilot"
        run.finish_pilot(
            out,
            runs,
            config_content=content,
            digest=run.code_digest(root),
            checkpoint={"name": "tiny"},
            environment={"versions": {}},
        )
        registered = root / run.REGISTERED_DIRECTORY
        registered.mkdir(parents=True)
        for name in ("pilot.json", "registration.json"):
            shutil.copy(out / name, registered / name)
        _git(root, "add", str(run.REGISTERED_DIRECTORY))
        _git(root, "commit", "-q", "-m", "registration")
    return root


def _setup(run: ModuleType) -> Any:
    def setup(registration: dict[str, Any]) -> tuple[Any, Any, Any, dict[str, Any]]:
        return run.tiny_model(258), _scorer(run), CPU, {}

    return setup


@needs_git
def test_the_pilot_registers_both_runs_without_timing(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path)
    out = root / run.RELATIVE_OUT / "pilot"
    pilot = json.loads((out / "pilot.json").read_text())
    registration = json.loads((out / "registration.json").read_text())
    for name in RUNS:
        entry = pilot["runs"][name]
        assert entry["status"] == "completed"
        assert entry["precision"] == _config(run)["runs"][name]["precision"]
        assert entry["samples"] == 8 and "seconds" not in entry
        assert (out / f"{name}.tokens.json").is_file()
        assert registration["runs"][name]["status"] == "registered"
    assert registration["runs"]["main"]["chunk_sizes"] == [4, 4, 4]
    assert registration["runs"]["pair"]["chunk_sizes"] == [4, 4]
    assert "second" not in json.dumps(pilot) + json.dumps(registration)
    timing = json.loads((out / "timing.json").read_text())
    assert set(timing["seconds"]) == set(RUNS)


def test_the_pilot_refuses_provisional_constants(run: ModuleType) -> None:
    run.check_not_provisional(run.CONFIG)
    config = _config(run)
    config["rule"]["provisional"] = True
    with pytest.raises(run.RegistrationError, match="provisional"):
        run.check_not_provisional(config)


def test_the_code_digest_covers_both_experiments() -> None:
    source = SCRIPT.read_text()
    assert (
        'CLEAN_PATHS = ("src", "experiments/duo_gen_ppl", "experiments/remdm", '
        '"uv.lock")' in source
    )


@needs_git
def test_the_guard_refuses_what_the_pilot_did_not_register(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path)
    run.check_registration(root)
    registration = root / run.REGISTERED_DIRECTORY / "registration.json"
    original = registration.read_text()
    registration.write_text(original.replace('"seed": 20268100', '"seed": 1'))
    _git(root, "commit", "-q", "-am", "edit")
    with pytest.raises(run.RegistrationError, match="recomputed"):
        run.check_registration(root)
    registration.write_text(original)
    _git(root, "commit", "-q", "-am", "restore")
    run.check_registration(root)
    (root / "src" / "module.py").write_text("x = 2\n")
    with pytest.raises(run.RegistrationError, match="not clean"):
        run.check_registration(root)
    _git(root, "commit", "-q", "-am", "other code")
    with pytest.raises(run.RegistrationError, match="code the pilot ran"):
        run.check_registration(root)


@needs_git
def test_the_guard_refuses_a_missing_registration(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path, register=False)
    with pytest.raises(run.RegistrationError, match="no registration"):
        run.run_all(root, setup=_setup(run))
    assert not (root / run.RELATIVE_OUT).exists()


@needs_git
def test_the_run_evaluates_and_the_judge_finalises_once(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path)
    with pytest.raises(run.RegistrationError, match="never attempted"):
        run.judge_all(root)
    invocation = run.run_all(root, setup=_setup(run))
    assert invocation["completed"] == RUNS and invocation["raised"] == {}
    out = root / run.RELATIVE_OUT
    for name, count in (("main", 3), ("pair", 2)):
        for index in range(count):
            record = json.loads(
                (out / "run" / name / f"chunk-{index}.json").read_text()
            )
            assert record["precision"] == _config(run)["runs"][name]["precision"]
            assert (out / "run" / name / f"chunk-{index}.tokens.json").is_file()
    again = run.run_all(root, setup=_setup(run))
    assert again["kept"] == RUNS
    judged = run.judge_all(root)
    assert set(judged["statuses"]) == {"duo/gen_ppl", "duo/entropy"}
    for name in RUNS:
        assert judged["runs"][name]["status"] == "completed"
    assert run.judge_all(root) == judged
    with pytest.raises(run.RegistrationError, match="judgement exists"):
        run.run_all(root, setup=_setup(run))


@needs_git
def test_a_tampered_chunk_is_drawn_again_by_the_run_and_failed_by_the_judge(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path)
    run.run_all(root, setup=_setup(run))
    directory = root / run.RELATIVE_OUT / "run" / "pair"
    path = directory / "chunk-1.tokens.json"
    rows = json.loads(path.read_text())
    original = json.dumps(rows) + "\n"
    rows[0][0] = (rows[0][0] + 1) % 258
    path.write_text(json.dumps(rows))
    judged = run.judge_all(root)
    assert judged == {"finalised": False, "would_be_failed": ["pair"]}
    invocation = run.run_all(root, setup=_setup(run))
    assert invocation["notes"]["pair"]["unverified_chunks_moved"]
    assert path.read_text() == original
    assert run.judge_all(root)["runs"]["pair"]["status"] == "completed"


@needs_git
def test_a_setup_failure_is_recorded_for_each_run(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path)

    def failing(registration: Any) -> Any:
        raise OSError("no checkpoint")

    with pytest.raises(OSError):
        run.run_all(root, setup=failing)
    out = root / run.RELATIVE_OUT / "run"
    for name in RUNS:
        failure = json.loads((out / name / "failure-1.json").read_text())
        assert failure["error"] == "OSError" and failure["setup"] is True
    judged = run.judge_all(root)
    assert judged == {"finalised": False, "would_be_failed": RUNS}
    final = run.judge_all(root, finalize_with_failures=True)
    assert final["statuses"] == {"duo/gen_ppl": "failed", "duo/entropy": "failed"}


# The smoke test.


@needs_git
def test_the_smoke_test_runs_the_whole_pipeline(
    run: ModuleType, tmp_path: Path
) -> None:
    out = tmp_path / "smoke"
    judged = run.smoke(
        REPOSITORY,
        out,
        published=False,
        steps=4,
        sequence_length=8,
        batch_size=4,
        pilot_samples=4,
        num_samples={"main": 8, "pair": 4},
    )
    assert judged == json.loads((out / "judgement.json").read_text())
    registration = json.loads((out / "pilot" / "registration.json").read_text())
    assert [registration["runs"][name]["status"] for name in RUNS] == [
        "registered",
        "registered",
    ]
    assert (out / "run" / "main" / "chunk-1.json").is_file()
    assert (out / "run" / "pair" / "chunk-0.json").is_file()
    assert set(judged["statuses"]) == {"duo/gen_ppl", "duo/entropy"}
    assert all(judged["runs"][name]["status"] == "completed" for name in RUNS)
