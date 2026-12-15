"""The ReMDM experiment's script: generation in seeded chunks and its
scoring, the pilot and its record, the registration guard, the registered
run with its resumption and records, and the single judgement. A tiny random
model, the tiny stand-in scorer of the evaluation tests and temporary git
repositories on the CPU; no network."""

import dataclasses
import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch

from dlmkit.evaluation import load_scorer
from dlmkit.evaluation.metrics.pins import ScorerPin
from dlmkit.models import DiffusionLanguageModel, mdlm_config

REPOSITORY = Path(__file__).resolve().parents[1]
SCRIPT = REPOSITORY / "experiments" / "remdm" / "run.py"
CPU = torch.device("cpu")
RUNS = ["mdlm", "remdm"]

sys.path.insert(0, str(Path(__file__).resolve().parent))
from golden import golden  # noqa: E402

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


@pytest.fixture(scope="module")
def run() -> ModuleType:
    spec = importlib.util.spec_from_file_location("remdm_run", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tiny() -> DiffusionLanguageModel:
    torch.manual_seed(0)
    config = mdlm_config(
        vocab_size=9, hidden_size=16, num_layers=1, num_heads=2, cond_dim=8
    )
    return DiffusionLanguageModel(config)


def _pin() -> ScorerPin:
    recorded = golden.load_evaluation("tiny")
    files = {
        n: (int(e[0]), str(e[1])) for n, e in recorded.values["scorer_files"].items()
    }
    return ScorerPin(
        repository="test/tiny-gpt2",
        revision="0123456789abcdef0123456789abcdef01234567",
        files=files,
    )


def _scorer(pin: ScorerPin | None = None) -> Any:
    return load_scorer(pin or _pin(), golden.EVALUATION / "scorer")


def _config(run: ModuleType) -> dict[str, Any]:
    """The experiment's configuration, scaled to the tiny model and scorer:
    8 steps, canvases of 12, batches of 4, the tiny scorer (16 positions),
    a pilot of 8 samples and 24 samples per run."""
    config = json.loads((SCRIPT.parent / "config.json").read_text())
    for entry in config["runs"].values():
        entry["sampler"]["time_grid"]["num_steps"] = 8
    config["generation"].update(
        sequence_length=12, batch_size=4, precision="fp32", device="cpu"
    )
    pin = _pin()
    config["scoring"].update(
        max_length=16,
        vocab_size=257,
        scorer={
            "repository": pin.repository,
            "revision": pin.revision,
            "files": {n: list(e) for n, e in pin.files.items()},
        },
    )
    config["rule"].update(num_samples=24, pilot_samples=8, provisional=False)
    return config


def _generate(run: ModuleType, seed: int, count: int = 4, model: Any = None) -> Any:
    config = _config(run)
    sampler = run.make_sampler(config["runs"]["remdm"]["sampler"])
    return run.generate_chunk(
        model or _tiny(),
        sampler,
        count=count,
        sequence_length=12,
        seed=seed,
        precision="fp32",
        device=CPU,
    )


# Generation and scoring.


def test_a_chunk_is_reproducible_from_its_seed(run: ModuleType) -> None:
    first = _generate(run, 5)
    assert first.shape == (4, 12) and first.dtype == torch.int64
    assert torch.equal(first, _generate(run, 5))
    assert not torch.equal(first, _generate(run, 6))


def test_a_chunk_does_not_depend_on_the_draws_before_it(run: ModuleType) -> None:
    # Each chunk has its own generator: drawing other chunks first (or
    # torch's global generator) changes nothing.
    expected = _generate(run, 7)
    _generate(run, 3)
    torch.rand(5)
    assert torch.equal(_generate(run, 7), expected)


def test_the_scores_are_the_librarys_unconditional_generation_scores(
    run: ModuleType,
) -> None:
    from dlmkit.evaluation import (
        UnconditionalGeneration,
        generative_perplexity,
        sequence_unigram_entropy,
    )

    config = _config(run)
    scorer = _scorer()
    tokens = _generate(run, 5)
    values = run.score_chunk(scorer, tokens, config["scoring"])
    assert sorted(values) == sorted(run.rule.VALUE_KEYS)
    assert all(isinstance(v, int) for v in values["scored_tokens"])
    task = UnconditionalGeneration(
        4,
        12,
        decode=lambda ids: scorer.tokenizer.decode(ids, skip_special_tokens=False),
        decoding="tiny",
        scorer=scorer,
        eos_targets="first",
        reduction="tokens",
        max_length=16,
        truncation="allow",
    )
    rows = task.score([{"index": i} for i in range(4)], tokens).per_example
    assert values["nll_sum"] == [row["nll_sum"] for row in rows]
    assert values["entropy"] == sequence_unigram_entropy(tokens).tolist()
    texts = [
        scorer.tokenizer.decode(r, skip_special_tokens=False) for r in tokens.tolist()
    ]
    whole = generative_perplexity(
        scorer,
        texts,
        eos_targets="first",
        reduction="tokens",
        max_length=16,
        truncation="allow",
    )
    found = run.rule.gen_ppl_estimate(values["nll_sum"], values["scored_tokens"])
    assert found["value"] == pytest.approx(whole.perplexity, rel=1e-12)


def test_a_mask_left_in_the_output_is_refused(run: ModuleType) -> None:
    class Masking:
        """The tiny model, predicting the mask token everywhere."""

        def __init__(self) -> None:
            self.inner: Any = _tiny()

        def __getattr__(self, name: str) -> Any:
            return getattr(self.inner, name)

        def predict(self, state: Any) -> Any:
            prediction = self.inner.predict(state)
            log_probs = torch.full_like(prediction.log_probs, -torch.inf)
            log_probs[..., int(self.inner.process.mask_token_id)] = 0.0
            return dataclasses.replace(prediction, log_probs=log_probs)

    sampler = run.make_sampler(
        {
            "type": "masked_ancestral",
            "time_grid": {"type": "linear_time_grid", "num_steps": 2},
            "final_step": "reveal",
        }
    )
    model = Masking()
    with pytest.raises(ValueError, match="mask"):
        run.generate_chunk(
            model,
            sampler,
            count=2,
            sequence_length=12,
            seed=1,
            precision="fp32",
            device=CPU,
        )


def test_an_id_outside_the_scorers_vocabulary_is_refused(run: ModuleType) -> None:
    config = _config(run)
    tokens = torch.full((2, 12), 300, dtype=torch.int64)
    with pytest.raises(ValueError, match="vocabulary"):
        run.score_chunk(_scorer(), tokens, config["scoring"])


# Records.


def test_a_record_is_written_once_without_leftovers(
    run: ModuleType, tmp_path: Path
) -> None:
    path = tmp_path / "a" / "record.json"
    content = run.write_record(path, {"x": float("nan")})
    assert path.read_bytes() == content
    assert json.loads(content) == {"x": "nan"}
    with pytest.raises(FileExistsError):
        run.write_record(path, {"x": 2})
    assert sorted(p.name for p in path.parent.iterdir()) == ["record.json"]


# A repository with a pilot and a registration.


def _git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=root,
        check=True,
        capture_output=True,
    )


class _Clock:
    """A clock that advances by ``step`` seconds at each reading."""

    def __init__(self, step: float = 0.001) -> None:
        self.now = 0.0
        self.step = step
        self.readings = 0

    def __call__(self) -> float:
        self.readings += 1
        self.now += self.step
        return self.now


def _pilot(
    run: ModuleType, root: Path, model: Any = None, clock: Any = None
) -> dict[str, Any]:
    config = json.loads((root / run.CONFIG_PATH).read_text())
    runs = run.pilot_runs(
        model or _tiny(), _scorer(), config=config, device=CPU, clock=clock or _Clock()
    )
    return run.finish_pilot(
        root, runs, checkpoint=config["checkpoint"], environment={"versions": {}}
    )


def _commit_registration(run: ModuleType, root: Path) -> None:
    registered = root / run.REGISTERED_DIRECTORY
    registered.mkdir(parents=True)
    for name in ("pilot.json", "registration.json"):
        shutil.copy(root / "outputs" / "remdm" / "pilot" / name, registered / name)
    _git(root, "add", str(run.REGISTERED_DIRECTORY))
    _git(root, "commit", "-q", "-m", "registration")


def _repository(
    run: ModuleType, tmp_path: Path, register: bool = True, name: str = "repo"
) -> Path:
    root = tmp_path / name
    (root / "experiments" / "remdm").mkdir(parents=True)
    (root / "src").mkdir()
    (root / "src" / "module.py").write_text("x = 1\n")
    (root / "uv.lock").write_text("lock\n")
    (root / ".gitignore").write_text("/outputs/\n")
    (root / run.CONFIG_PATH).write_text(json.dumps(_config(run), indent=2) + "\n")
    _git(root, "init", "-q")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "code")
    if register:
        _pilot(run, root)
        _commit_registration(run, root)
    return root


def _setup(model: Any = None, scorer: Any = None) -> Any:
    def setup(registration: dict[str, Any]) -> tuple[Any, Any, Any, dict[str, Any]]:
        return model or _tiny(), scorer or _scorer(), CPU, {}

    return setup


def _run(run: ModuleType, root: Path, model: Any = None, scorer: Any = None) -> Any:
    return run.run_all(root, setup=_setup(model, scorer))


def _keys(value: Any) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {k for v in value.values() for k in _keys(v)}
    if isinstance(value, list):
        return {k for v in value for k in _keys(v)}
    return set()


def _timing_keys(value: Any) -> set[str]:
    words = ("second", "throughput", "clock", "elapsed", "memory", "time_per")
    return {k for k in _keys(value) if any(w in k for w in words)}


@needs_git
def test_the_pilot_record_and_registration_hold_no_timing(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path)
    out = root / "outputs" / "remdm" / "pilot"
    for name in ("pilot.json", "registration.json"):
        record = json.loads((out / name).read_text())
        # The rule's constants (the budget in seconds among them) are
        # configuration, not timing.
        assert not _timing_keys({k: v for k, v in record.items() if k != "rule"})
    timing = json.loads((out / "timing.json").read_text())
    assert set(timing["seconds_per_sample"]) == set(RUNS)
    assert all(v > 0 for v in timing["seconds_per_sample"].values())
    pilot = json.loads((out / "pilot.json").read_text())
    for name in RUNS:
        entry = pilot["runs"][name]
        assert entry["seed"] == run.rule.pilot_seed(name)
        assert len(entry["values"]["nll_sum"]) == 8
        # The pilot's tokens are kept apart, in the git-ignored outputs.
        tokens = json.loads((out / f"{name}.tokens.json").read_text())
        assert entry["tokens_sha256"] == run.tokens_sha256(torch.tensor(tokens))
        assert entry["tokens_sha256"] == run.rule.tokens_sha256(tokens)


def test_the_warm_up_is_not_timed_and_each_run_is_timed(run: ModuleType) -> None:
    log: list[str] = []

    class Logged:
        def __init__(self) -> None:
            self.inner = _tiny()

        def __getattr__(self, name: str) -> Any:
            return getattr(self.inner, name)

        def predict(self, state: Any) -> Any:
            log.append("predict")
            return self.inner.predict(state)

    class LoggedClock(_Clock):
        def __call__(self) -> float:
            log.append("clock")
            return super().__call__()

    config = _config(run)
    clock = LoggedClock()
    runs = run.pilot_runs(Logged(), _scorer(), config=config, device=CPU, clock=clock)
    # Per run: one untimed warm-up batch (8 steps and the argmax call), then
    # the timed generation of 8 samples in 2 chunks, then the timed scoring.
    calls = 9
    first = log.index("clock")
    assert log[:first] == ["predict"] * calls
    per_run = ["predict"] * calls + ["clock"] + ["predict"] * 2 * calls + ["clock"] * 3
    assert log == per_run + per_run
    for name in RUNS:
        assert runs[name]["seconds"] == {
            "generation": pytest.approx(0.001),
            "scoring": pytest.approx(0.001),
        }


@pytest.mark.parametrize("seconds", [1.0, 1e6, float("nan")])
def test_the_number_of_samples_is_the_rules_whatever_the_timing(
    run: ModuleType, tmp_path: Path, seconds: float
) -> None:
    root = _repository(run, tmp_path, register=False)
    config = json.loads((root / run.CONFIG_PATH).read_text())
    runs = run.pilot_runs(_tiny(), _scorer(), config=config, device=CPU, clock=_Clock())
    for name in RUNS:
        runs[name]["seconds"] = {"generation": 8 * seconds, "scoring": 0.0}
    registration = run.finish_pilot(
        root, runs, checkpoint=config["checkpoint"], environment={}
    )
    pilot = json.loads((root / "outputs/remdm/pilot/pilot.json").read_text())
    for name in RUNS:
        entry = registration["runs"][name]
        assert entry["num_samples"] == 24
        assert entry["chunk_sizes"] == [4] * 6
        assert "num_samples_reason" not in entry
        assert set(entry["predicted"]) == {"gen_ppl", "entropy"}
        assert "num_samples" not in pilot["runs"][name]
        assert "num_samples_reason" not in pilot["runs"][name]
    # The timing is still measured, and kept apart in the git-ignored file.
    timing = json.loads((root / "outputs/remdm/pilot/timing.json").read_text())
    assert set(timing["seconds_per_sample"]) == set(RUNS)


def test_the_pilot_refuses_provisional_constants(run: ModuleType) -> None:
    # The committed constants are fixed; the guard stays for a later change.
    run.check_not_provisional(run.CONFIG)
    config = _config(run)
    config["rule"]["provisional"] = True
    with pytest.raises(run.RegistrationError, match="provisional"):
        run.check_not_provisional(config)
    config["rule"]["provisional"] = False
    run.check_not_provisional(config)


def _superseded(run: ModuleType, root: Path) -> None:
    """Commit the first pilot's record and registration, as the repository
    keeps them, in ``registered/superseded/``."""
    source = REPOSITORY / run.REGISTERED_DIRECTORY / "superseded"
    target = root / run.REGISTERED_DIRECTORY / "superseded"
    target.mkdir(parents=True)
    for name in ("pilot.json", "registration.json"):
        shutil.copy(source / name, target / name)
    _git(root, "add", str(target))
    _git(root, "commit", "-q", "-m", "superseded")


@needs_git
def test_the_superseded_files_are_not_read_as_the_registration(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path, register=False)
    before = run.code_digest(root)
    _superseded(run, root)
    assert run.code_digest(root) == before
    with pytest.raises(run.RegistrationError, match="no registration"):
        run.check_registration(root)
    with pytest.raises(run.RegistrationError, match="no registration"):
        run.judge_all(root)


@needs_git
def test_the_superseded_files_beside_a_registration_change_nothing(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path)
    registration, digest, pilot = run.check_registration(root)
    _superseded(run, root)
    assert run.check_registration(root) == (registration, digest, pilot)
    _run(run, root)
    judged = run.judge_all(root)
    assert set(judged["runs"]) == set(RUNS)
    assert all(r["status"] == "completed" for r in judged["runs"].values())


@needs_git
def test_a_committed_registration_is_accepted(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(run, tmp_path)
    registration, digest, pilot = run.check_registration(root)
    path = root / run.REGISTERED_DIRECTORY / "registration.json"
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    assert pilot["code_digest"] == registration["code_digest"]
    assert registration["runs"]["mdlm"]["num_samples"] == 24


@needs_git
def test_a_missing_registration_is_refused(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(run, tmp_path, register=False)
    with pytest.raises(run.RegistrationError, match="no registration"):
        run.check_registration(root)


@needs_git
def test_an_uncommitted_registration_is_refused(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path, register=False)
    _pilot(run, root)
    registered = root / run.REGISTERED_DIRECTORY
    registered.mkdir(parents=True)
    for name in ("pilot.json", "registration.json"):
        shutil.copy(root / "outputs" / "remdm" / "pilot" / name, registered / name)
    with pytest.raises(run.RegistrationError, match="not committed"):
        run.check_registration(root)


@pytest.mark.parametrize(
    "relative", ["src/new.py", "uv.lock", "experiments/remdm/extra.py"]
)
@needs_git
def test_a_dirty_tree_is_refused(
    run: ModuleType, tmp_path: Path, relative: str
) -> None:
    root = _repository(run, tmp_path)
    (root / relative).write_text("changed\n")
    with pytest.raises(run.RegistrationError, match="working tree"):
        run.check_registration(root)


@pytest.mark.parametrize(
    "edit",
    [
        lambda r: r["runs"]["mdlm"].update(num_samples=12),
        lambda r: r["runs"]["mdlm"].update(chunk_sizes=[4, 4]),
        lambda r: r["runs"]["mdlm"].update(seed=1),
        lambda r: r["runs"]["remdm"]["sampler"].update(eta=0.02),
        lambda r: r["runs"]["remdm"]["predicted"]["gen_ppl"].update(
            relative_standard_error=0.0
        ),
        lambda r: r.update(batch_size=8),
        lambda r: r.update(precision="bf16"),
        lambda r: r["scoring"].update(eos_targets="exclude"),
        lambda r: r["rule"]["gen_ppl"].update(gate=0.5),
        lambda r: r["targets"]["mdlm"].update(gen_ppl=60.0),
    ],
)
@needs_git
def test_an_edited_registration_is_refused(
    run: ModuleType, tmp_path: Path, edit: Any
) -> None:
    root = _repository(run, tmp_path)
    path = root / run.REGISTERED_DIRECTORY / "registration.json"
    registration = json.loads(path.read_text())
    edit(registration)
    path.write_text(json.dumps(registration))
    _git(root, "commit", "-q", "-am", "edit")
    with pytest.raises(run.RegistrationError, match="recomputed"):
        run.check_registration(root)


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (lambda p: p["runs"]["mdlm"].update(seed=1), r"mdlm.*seed"),
        (lambda p: p["runs"]["mdlm"]["values"]["entropy"].pop(), "entropy"),
        (lambda p: p["runs"]["remdm"]["sampler"].update(top_p=0.95), "sampler"),
    ],
)
@needs_git
def test_a_tampered_pilot_record_is_refused(
    run: ModuleType, tmp_path: Path, edit: Any, match: str
) -> None:
    root = _repository(run, tmp_path)
    registered = root / run.REGISTERED_DIRECTORY
    pilot = json.loads((registered / "pilot.json").read_text())
    edit(pilot)
    content = (json.dumps(pilot, indent=1) + "\n").encode()
    (registered / "pilot.json").write_bytes(content)
    # The registration's own digest of the pilot record follows the change:
    # the refusal comes from the recomputation's checks.
    registration = json.loads((registered / "registration.json").read_text())
    registration["pilot_sha256"] = hashlib.sha256(content).hexdigest()
    (registered / "registration.json").write_text(json.dumps(registration, indent=1))
    _git(root, "commit", "-q", "-am", "tampered pilot")
    with pytest.raises(ValueError, match=match):
        run.check_registration(root)


@needs_git
def test_a_changed_configuration_is_refused(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(run, tmp_path)
    config = _config(run)
    config["targets"]["remdm"]["entropy"] = 5.0
    (root / run.CONFIG_PATH).write_text(json.dumps(config))
    _git(root, "commit", "-q", "-am", "another target")
    with pytest.raises(run.RegistrationError, match="recomputed"):
        run.check_registration(root)


@needs_git
def test_other_code_than_the_pilots_is_refused(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(run, tmp_path)
    (root / "src" / "module.py").write_text("x = 2\n")
    _git(root, "commit", "-q", "-am", "another code")
    with pytest.raises(run.RegistrationError, match="code the pilot ran"):
        run.check_registration(root)


# The registered run and the judgement.


def _chunk_names(root: Path, name: str) -> list[str]:
    directory = root / "outputs" / "remdm" / "run" / name
    return sorted(p.name for p in directory.glob("chunk-*.json"))


@needs_git
def test_the_run_evaluates_and_the_judge_finalises(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path)
    invocation = _run(run, root)
    assert invocation["completed"] == RUNS and invocation["raised"] == {}
    # 24 samples in 6 chunks of 4, with the tokens apart from each record.
    for name in RUNS:
        names = _chunk_names(root, name)
        assert len([n for n in names if not n.endswith(".tokens.json")]) == 6
        assert len([n for n in names if n.endswith(".tokens.json")]) == 6
    path = root / "outputs" / "remdm" / "judgement.json"
    assert not path.exists()
    judged = run.judge_all(root)
    for name in RUNS:
        assert judged["runs"][name]["status"] == "completed"
        for metric in ("gen_ppl", "entropy"):
            assert judged["runs"][name]["metrics"][metric]["samples"] == 24
            assert judged["statuses"][f"{name}/{metric}"] in run.rule.EVALUATED
    assert run.judge_all(root) == judged
    with pytest.raises(run.RegistrationError, match="judgement exists"):
        _run(run, root)
    stored = json.loads(path.read_text())
    stored["summary"] = "changed"
    path.write_text(json.dumps(stored))
    with pytest.raises(ValueError, match="differs"):
        run.judge_all(root)


@needs_git
def test_no_record_of_the_run_holds_timing(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(run, tmp_path)
    _run(run, root)
    run.judge_all(root)
    records = [
        json.loads(p.read_text())
        for p in (root / "outputs" / "remdm").rglob("*.json")
        if p.parent.name != "pilot" and not p.name.endswith(".tokens.json")
    ]
    assert records and all(not _timing_keys(r) for r in records)


@needs_git
def test_a_chunk_record_binds_its_evidence(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(run, tmp_path)
    _run(run, root)
    registration, _, _ = run.check_registration(root)
    directory = root / "outputs" / "remdm" / "run" / "remdm"
    record = json.loads((directory / "chunk-2.json").read_text())
    entry = registration["runs"]["remdm"]
    assert record["seed"] == entry["seed"] == 20263101
    assert record["chunk_seed"] == run.rule.chunk_seed(20263101, 2)
    assert record["sampler"] == entry["sampler"]
    assert record["scoring"]["scorer"]["revision"] == _pin().revision
    assert record["checkpoint"] == registration["checkpoint"]
    assert record["code_digest"] == registration["code_digest"]
    tokens = json.loads((directory / "chunk-2.tokens.json").read_text())
    assert record["tokens_sha256"] == run.tokens_sha256(torch.tensor(tokens))
    # The tokens are the chunk generated alone from its seed.
    config = json.loads((root / run.CONFIG_PATH).read_text())
    alone = run.generate_chunk(
        _tiny(),
        run.make_sampler(config["runs"]["remdm"]["sampler"]),
        count=4,
        sequence_length=12,
        seed=run.rule.chunk_seed(20263101, 2),
        precision="fp32",
        device=CPU,
    )
    assert tokens == alone.tolist()


@needs_git
def test_a_second_invocation_keeps_the_chunks(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(run, tmp_path)
    _run(run, root)
    path = root / "outputs" / "remdm" / "run" / "mdlm" / "chunk-0.json"
    first = path.read_bytes()
    second = _run(run, root)
    assert second["kept"] == RUNS and second["completed"] == []
    assert path.read_bytes() == first
    invocations = sorted(
        p.name for p in (root / "outputs" / "remdm" / "run").glob("invocation-*.json")
    )
    assert invocations == ["invocation-1.json", "invocation-2.json"]


class _Interrupting:
    """The tiny model's predictions, interrupted at the ``limit``-th."""

    def __init__(self, limit: int) -> None:
        self.inner = _tiny()
        self.calls = 0
        self.limit = limit

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def predict(self, state: Any) -> Any:
        self.calls += 1
        if self.calls == self.limit:
            raise KeyboardInterrupt
        return self.inner.predict(state)


def _stored(root: Path) -> dict[str, Any]:
    """Every chunk record's values and every tokens file, by path."""
    directory = root / "outputs" / "remdm" / "run"
    found = {}
    for path in sorted(directory.rglob("chunk-*.json")):
        if ".unreadable-" in path.name:
            continue
        content = json.loads(path.read_text())
        key = str(path.relative_to(directory))
        found[key] = content if isinstance(content, list) else content["values"]
    return found


@needs_git
def test_a_resumed_run_draws_what_an_uninterrupted_run_draws(
    run: ModuleType, tmp_path: Path
) -> None:
    whole = _repository(run, tmp_path, name="whole")
    _run(run, whole)
    resumed = _repository(run, tmp_path, name="resumed")
    # Interrupted in the third chunk of the second run (9 calls per chunk).
    model = _Interrupting(limit=6 * 9 + 2 * 9 + 4)
    with pytest.raises(KeyboardInterrupt):
        _run(run, resumed, model=model)
    directory = resumed / "outputs" / "remdm" / "run"
    failure = json.loads((directory / "remdm" / "failure-1.json").read_text())
    assert failure["error"] == "KeyboardInterrupt" and failure["chunk"] == 2
    interrupted = json.loads((directory / "invocation-1.json").read_text())
    assert interrupted["interrupted"] == "KeyboardInterrupt"
    assert len([n for n in _chunk_names(resumed, "remdm") if "tokens" not in n]) == 2
    _run(run, resumed)
    assert _stored(resumed) == _stored(whole)
    judged = run.judge_all(resumed)
    assert judged["runs"]["remdm"]["errors"] == ["KeyboardInterrupt"]
    expected = run.judge_all(whole)
    for name in RUNS:
        assert judged["runs"][name]["metrics"] == expected["runs"][name]["metrics"]


@needs_git
def test_a_failed_run_is_retried_and_otherwise_judged_failed(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path)
    other = ScorerPin(
        repository="test/other", revision="1" * 40, files=dict(_pin().files)
    )
    wrong = _scorer(other)
    first = _run(run, root, scorer=wrong)
    # The scorer is checked against the registration before any draw.
    assert first["raised"] == {"mdlm": "ValueError", "remdm": "ValueError"}
    assert _chunk_names(root, "mdlm") == []
    assert run.judge_all(root) == {
        "finalised": False,
        "would_be_failed": RUNS,
        "no_evaluated_run": True,
    }
    judged = run.judge_all(root, finalize_with_failures=True)
    assert judged["runs"]["mdlm"] == {
        "status": "failed",
        "reason": "no valid result",
        "missing_chunks": 6,
        "errors": ["ValueError"],
    }
    assert judged["summary"].startswith("Of 0 evaluated")


@needs_git
def test_a_retry_after_a_failure_completes_the_run(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path)
    other = ScorerPin(
        repository="test/other", revision="1" * 40, files=dict(_pin().files)
    )
    _run(run, root, scorer=_scorer(other))
    second = _run(run, root)
    assert second["completed"] == RUNS
    judged = run.judge_all(root)
    assert judged["runs"]["mdlm"]["status"] == "completed"
    assert judged["runs"]["mdlm"]["errors"] == ["ValueError"]


@pytest.mark.parametrize(
    "edit",
    [
        lambda r: r["sampler"].update(eta=0.02),
        lambda r: r.update(seed=r["seed"] + 1),
        lambda r: r.update(chunk_seed=float(r["chunk_seed"])),
        lambda r: r.update(samples=3),
        lambda r: r["checkpoint"].update(name="other"),
        lambda r: r["scoring"]["scorer"].update(revision="2" * 40),
        lambda r: r["values"]["entropy"].pop(),
    ],
)
@needs_git
def test_a_tampered_chunk_is_judged_failed(
    run: ModuleType, tmp_path: Path, edit: Any
) -> None:
    root = _repository(run, tmp_path)
    _run(run, root)
    path = root / "outputs" / "remdm" / "run" / "remdm" / "chunk-1.json"
    record = json.loads(path.read_text())
    edit(record)
    path.write_text(json.dumps(record))
    assert run.judge_all(root) == {
        "finalised": False,
        "would_be_failed": ["remdm"],
        "no_evaluated_run": False,
    }
    judged = run.judge_all(root, finalize_with_failures=True)
    assert (
        judged["runs"]["remdm"]["reason"] == "evidence does not match the registration"
    )
    assert judged["statuses"]["remdm/gen_ppl"] == "failed"
    assert judged["runs"]["mdlm"]["status"] == "completed"


@needs_git
def test_non_finite_scores_are_a_result_not_a_failure(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path)
    scorer = _scorer()
    with torch.no_grad():
        for parameter in scorer.model.parameters():
            parameter.fill_(float("nan"))
    invocation = _run(run, root, scorer=scorer)
    assert invocation["raised"] == {}
    judged = run.judge_all(root)
    assert judged["statuses"]["mdlm/gen_ppl"] == "no verdict"
    assert judged["statuses"]["mdlm/entropy"] in run.rule.EVALUATED


@needs_git
def test_an_unreadable_chunk_is_moved_aside_and_drawn_again(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path)
    _run(run, root)
    directory = root / "outputs" / "remdm" / "run" / "mdlm"
    good = (directory / "chunk-3.json").read_bytes()
    (directory / "chunk-3.json").write_bytes(good[: len(good) // 2])
    (directory / ".chunk-3.json.tmp-123").write_text("partial")
    invocation = _run(run, root)
    assert invocation["completed"] == ["mdlm"]
    assert invocation["notes"]["mdlm"] == {
        "unreadable_chunks_moved": ["chunk-3.unreadable-1.json"]
    }
    assert invocation["temporaries_ignored"] == ["mdlm/.chunk-3.json.tmp-123"]
    assert json.loads((directory / "chunk-3.json").read_text()) == json.loads(good)
    judged = run.judge_all(root)
    assert "temporary file ignored: mdlm/.chunk-3.json.tmp-123" in judged["notes"]
    assert (
        "unreadable record moved aside: mdlm/chunk-3.unreadable-1.json"
        in (judged["notes"])
    )


@needs_git
def test_a_record_for_no_run_is_refused(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(run, tmp_path)
    _run(run, root)
    stray = root / "outputs" / "remdm" / "run" / "sedd"
    stray.mkdir()
    (stray / "chunk-0.json").write_text("{}")
    with pytest.raises(ValueError, match="no run"):
        run.judge_all(root)


@needs_git
def test_the_judge_refuses_before_any_run(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(run, tmp_path)
    with pytest.raises(run.RegistrationError, match=r"never attempted.*`run`"):
        run.judge_all(root, finalize_with_failures=True)
    assert not (root / "outputs" / "remdm" / "judgement.json").exists()


@needs_git
def test_an_interrupted_run_counts_as_attempted(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path)
    with pytest.raises(KeyboardInterrupt):
        _run(run, root, model=_Interrupting(limit=1))
    with pytest.raises(run.RegistrationError, match=r"never attempted.*remdm"):
        run.judge_all(root, finalize_with_failures=True)


@needs_git
def test_a_setup_failure_is_recorded(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(run, tmp_path)

    def setup(registration: dict[str, Any]) -> Any:
        raise OSError("no checkpoint")

    with pytest.raises(OSError):
        run.run_all(root, setup=setup)
    directory = root / "outputs" / "remdm" / "run"
    invocation = json.loads((directory / "invocation-1.json").read_text())
    assert invocation["setup_failed"] == "OSError"
    assert invocation["attempted"] == []
    # The runs it prevented are recorded, so that they can be finalised.
    assert invocation["raised"] == {"mdlm": "OSError", "remdm": "OSError"}
    for name in RUNS:
        failure = json.loads((directory / name / "failure-1.json").read_text())
        assert failure["error"] == "OSError" and failure["setup"] is True
    assert run.judge_all(root) == {
        "finalised": False,
        "would_be_failed": RUNS,
        "no_evaluated_run": True,
    }
    judged = run.judge_all(root, finalize_with_failures=True)
    assert judged["runs"]["mdlm"]["errors"] == ["OSError"]
    assert judged["statuses"]["remdm/gen_ppl"] == "failed"


@needs_git
def test_a_setup_failure_after_a_complete_run_prevents_nothing(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path)
    _run(run, root)

    def setup(registration: dict[str, Any]) -> Any:
        raise OSError("no checkpoint")

    with pytest.raises(OSError):
        run.run_all(root, setup=setup)
    invocation = json.loads(
        (root / "outputs" / "remdm" / "run" / "invocation-2.json").read_text()
    )
    assert invocation["raised"] == {}
    assert run.judge_all(root)["runs"]["mdlm"]["status"] == "completed"


@needs_git
def test_a_refused_invocation_writes_nothing(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(run, tmp_path)
    (root / "src" / "new.py").write_text("x = 3\n")
    with pytest.raises(run.RegistrationError):
        _run(run, root)
    assert not (root / "outputs" / "remdm" / "run").exists()


@needs_git
def test_a_pilot_failure_is_registered_and_needs_the_flag(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path, register=False)
    config = json.loads((root / run.CONFIG_PATH).read_text())
    config["runs"]["remdm"]["sampler"]["eta"] = 2.0  # the constructor refuses it
    runs = run.pilot_runs(_tiny(), _scorer(), config=config, device=CPU, clock=_Clock())
    assert runs["remdm"] == {
        "status": "failed",
        "error": "ComponentConfigError",
        "detail": runs["remdm"]["detail"],
    }
    run.finish_pilot(root, runs, checkpoint=config["checkpoint"], environment={})
    _commit_registration(run, root)
    registration, _, _ = run.check_registration(root)
    assert registration["runs"]["remdm"]["status"] == "failed"
    invocation = _run(run, root)
    assert invocation["attempted"] == ["mdlm"]
    assert run.judge_all(root) == {
        "finalised": False,
        "would_be_failed": ["remdm"],
        "no_evaluated_run": False,
    }
    judged = run.judge_all(root, finalize_with_failures=True)
    assert judged["statuses"]["remdm/entropy"] == "failed"


# The tokens of each chunk are evidence.


def _tokens_path(root: Path, name: str, index: int) -> Path:
    return root / "outputs" / "remdm" / "run" / name / f"chunk-{index}.tokens.json"


def _missing(path: Path) -> None:
    path.unlink()


def _changed(path: Path) -> None:
    tokens = json.loads(path.read_text())
    tokens[0][0] = (tokens[0][0] + 1) % 8
    path.write_text(json.dumps(tokens))


@pytest.mark.parametrize("damage", [_missing, _changed])
@needs_git
def test_a_chunk_whose_tokens_do_not_match_is_failed_at_judgement(
    run: ModuleType, tmp_path: Path, damage: Any
) -> None:
    root = _repository(run, tmp_path)
    _run(run, root)
    damage(_tokens_path(root, "remdm", 2))
    assert run.judge_all(root) == {
        "finalised": False,
        "would_be_failed": ["remdm"],
        "no_evaluated_run": False,
    }
    judged = run.judge_all(root, finalize_with_failures=True)
    assert judged["runs"]["remdm"]["reason"] == run.rule.MISMATCH
    assert any(
        m.startswith("chunk 2: tokens") for m in judged["runs"]["remdm"]["mismatches"]
    )


@pytest.mark.parametrize("damage", [_missing, _changed])
@needs_git
def test_a_chunk_whose_tokens_do_not_match_is_drawn_again_by_the_run(
    run: ModuleType, tmp_path: Path, damage: Any
) -> None:
    root = _repository(run, tmp_path)
    _run(run, root)
    directory = root / "outputs" / "remdm" / "run" / "remdm"
    record = (directory / "chunk-2.json").read_bytes()
    tokens = _tokens_path(root, "remdm", 2).read_bytes()
    damage(_tokens_path(root, "remdm", 2))
    invocation = _run(run, root)
    assert invocation["completed"] == ["remdm"] and invocation["kept"] == ["mdlm"]
    assert invocation["notes"]["remdm"] == {
        "unverified_chunks_moved": ["chunk-2.unverified-1.json"]
    }
    assert (directory / "chunk-2.json").read_bytes() == record
    assert _tokens_path(root, "remdm", 2).read_bytes() == tokens
    judged = run.judge_all(root)
    assert judged["runs"]["remdm"]["status"] == "completed"
    assert "record set aside: remdm/chunk-2.unverified-1.json" in judged["notes"]


@needs_git
def test_a_pilot_record_with_another_checkpoint_is_refused(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path)
    registered = root / run.REGISTERED_DIRECTORY
    pilot = json.loads((registered / "pilot.json").read_text())
    pilot["checkpoint"]["model_sha256"] = "0" * 64
    (registered / "pilot.json").write_text(json.dumps(pilot, indent=1))
    _git(root, "commit", "-q", "-am", "another checkpoint")
    with pytest.raises(ValueError, match=r"checkpoint.*not the configured"):
        run.check_registration(root)


@needs_git
def test_a_setup_failure_counts_a_chunk_with_unverified_tokens_as_still_to_draw(
    run: ModuleType, tmp_path: Path
) -> None:
    # A chunk is done exactly when resumption would skip it: a readable
    # record and a tokens file that matches it.
    root = _repository(run, tmp_path)
    _run(run, root)
    _tokens_path(root, "remdm", 2).unlink()

    def setup(registration: dict[str, Any]) -> Any:
        raise OSError("no checkpoint")

    with pytest.raises(OSError):
        run.run_all(root, setup=setup)
    directory = root / "outputs" / "remdm" / "run"
    invocation = json.loads((directory / "invocation-2.json").read_text())
    assert invocation["raised"] == {"remdm": "OSError"}
    failure = json.loads((directory / "remdm" / "failure-1.json").read_text())
    assert failure["error"] == "OSError" and failure["setup"] is True
    assert not (directory / "mdlm" / "failure-1.json").exists()
    judged = run.judge_all(root, finalize_with_failures=True)
    assert judged["runs"]["remdm"]["status"] == "failed"
    assert judged["runs"]["remdm"]["errors"] == ["OSError"]
    assert judged["runs"]["mdlm"]["status"] == "completed"


@needs_git
def test_a_failed_warm_up_fails_only_its_own_run(
    run: ModuleType, tmp_path: Path
) -> None:
    # The warm-up is per run: the other run's pilot is timed and recorded.
    root = _repository(run, tmp_path, register=False)
    config = json.loads((root / run.CONFIG_PATH).read_text())
    calls = {"n": 0}

    class FailingSecondWarmUp:
        def __init__(self) -> None:
            self.inner: Any = _tiny()

        def __getattr__(self, name: str) -> Any:
            return getattr(self.inner, name)

        def predict(self, state: Any) -> Any:
            calls["n"] += 1
            # MDLM: 9 warm-up calls and 2 chunks of 9; the next is ReMDM's.
            if calls["n"] == 9 + 2 * 9 + 1:
                raise RuntimeError("out of memory")
            return self.inner.predict(state)

    runs = run.pilot_runs(
        FailingSecondWarmUp(), _scorer(), config=config, device=CPU, clock=_Clock()
    )
    assert runs["mdlm"]["status"] == "completed"
    assert runs["remdm"]["status"] == "failed"
    assert runs["remdm"]["error"] == "RuntimeError"
    registration = run.finish_pilot(
        root, runs, checkpoint=config["checkpoint"], environment={}
    )
    assert registration["runs"]["mdlm"]["status"] == "registered"
    assert registration["runs"]["remdm"]["status"] == "failed"
