"""The Duo OpenWebText bound experiment's script: the validation rows and
their check, the per-row values in seeded batches and their paired
precisions, the pilot and its record, the registration guard, the
registered run with its resumption and records, and the single judgement. A
tiny random Duo model and temporary git repositories on the CPU; no
network."""

import hashlib
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch

from dlmkit.evaluation import score_entropy_nelbo
from dlmkit.methods import BoundMethod, duo_method
from dlmkit.models import DDiTConfig, DDiTModel

REPOSITORY = Path(__file__).resolve().parents[1]
SCRIPT = REPOSITORY / "experiments" / "duo_owt_bound" / "run.py"
CPU = torch.device("cpu")
VOCAB = 23
LENGTH = 8
ROWS = 10

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


@pytest.fixture(scope="module")
def run() -> ModuleType:
    spec = importlib.util.spec_from_file_location("duo_owt_bound_run", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tiny() -> BoundMethod:
    """A tiny Duo model with every parameter perturbed (the output layer
    starts at zero, which would make every prediction uniform)."""
    torch.manual_seed(0)
    config = DDiTConfig(
        vocab_size=VOCAB,
        hidden_size=16,
        num_layers=1,
        num_heads=2,
        cond_dim=8,
        time_conditioning=True,
        rotary_frequencies="reciprocal",
    )
    network = DDiTModel(config)
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.add_(0.3 * torch.randn_like(parameter))
    return duo_method(vocab_size=VOCAB).bind(network)


def _rows() -> torch.Tensor:
    generator = torch.Generator().manual_seed(4)
    return torch.randint(0, VOCAB, (ROWS, LENGTH), generator=generator).to(torch.int32)


def _rows_sha256(rows: torch.Tensor) -> str:
    return hashlib.sha256(rows.numpy().tobytes()).hexdigest()


def _config(run: ModuleType) -> dict[str, Any]:
    """The experiment's configuration, scaled to the tiny model: 10 rows of
    8 tokens in chunks of 4 (the last of 2), batches of 2, a pilot of 4
    rows, one paired chunk, on the CPU."""
    config = json.loads((SCRIPT.parent / "config.json").read_text())
    config["data"].update(
        rows=ROWS, sequence_length=LENGTH, rows_sha256=_rows_sha256(_rows())
    )
    config["estimator"].update(batch_size=2, chunk_rows=4, device="cpu")
    config["rule"].update(
        pilot_rows=4, pair_chunks=1, provisional=False, gate=10.0, consistent_floor=0.5
    )
    return config


def _values(
    run: ModuleType, seed: int, precision: str = "fp32", model: Any = None
) -> Any:
    return run.row_values(
        model or _tiny(),
        _rows()[:4].long(),
        num_time_samples=2,
        t_min=1e-3,
        seed=seed,
        precision=precision,
        device=CPU,
        batch_size=2,
    )


# The rows.


def test_the_rows_are_checked_against_the_configuration(
    run: ModuleType, tmp_path: Path
) -> None:
    data = _config(run)["data"]
    path = tmp_path / "rows.pt"
    torch.save(_rows(), path)
    rows = run.load_rows(path, data)
    assert rows.dtype == torch.int64 and torch.equal(rows, _rows().long())
    changed = _rows()
    changed[3, 2] = (changed[3, 2] + 1) % VOCAB
    torch.save(changed, path)
    with pytest.raises(ValueError, match="SHA-256"):
        run.load_rows(path, data)
    torch.save(_rows()[:9], path)
    with pytest.raises(ValueError, match="rows"):
        run.load_rows(path, data)


# The per-row values.


def test_the_values_are_the_librarys_bound_per_row(run: ModuleType) -> None:
    values, prior, _ = _values(run, 5)
    model = _tiny()
    generator = torch.Generator().manual_seed(5)
    expected: list[float] = []
    priors: list[float] = []
    with torch.no_grad():
        for start in (0, 2):
            bound = score_entropy_nelbo(
                model.model,
                _rows()[start : start + 2].long(),
                method=model.method,
                num_time_samples=2,
                num_replicates=1,
                generator=generator,
                t_min=1e-3,
            )
            expected += (bound.diffusion[0] / LENGTH).tolist()
            priors += (bound.prior / LENGTH).tolist()
    assert values == expected and prior == priors
    assert len(values) == 4 and all(v > 0 for v in values)


def test_the_values_are_reproducible_from_their_seed_alone(run: ModuleType) -> None:
    first = _values(run, 5)
    torch.rand(3)
    _values(run, 6)
    assert _values(run, 5) == first
    assert _values(run, 6)[0] != first[0]


def test_the_precisions_see_the_same_inputs(run: ModuleType) -> None:
    fp32 = _values(run, 5, "fp32")
    bf16 = _values(run, 5, "bf16")
    assert fp32[2] == bf16[2]
    assert fp32[0] != bf16[0]
    assert _values(run, 6, "fp32")[2] != fp32[2]


def test_an_unknown_precision_is_refused(run: ModuleType) -> None:
    with pytest.raises(ValueError, match="precision"):
        _values(run, 5, "fp16")


# Records.


def _git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=root,
        check=True,
        capture_output=True,
    )


def test_a_record_is_written_once_without_leftovers(
    run: ModuleType, tmp_path: Path
) -> None:
    path = tmp_path / "records" / "a.json"
    run.write_record(path, {"x": float("nan")})
    assert json.loads(path.read_text()) == {"x": "nan"}
    with pytest.raises(FileExistsError):
        run.write_record(path, {"x": 2})
    assert sorted(p.name for p in path.parent.iterdir()) == ["a.json"]


# The pilot and the registration guard.


def _keys(value: Any) -> set[str]:
    if isinstance(value, dict):
        return set(value) | {k for v in value.values() for k in _keys(v)}
    if isinstance(value, list):
        return {k for v in value for k in _keys(v)}
    return set()


def _forbidden_keys(value: Any) -> set[str]:
    words = ("second", "throughput", "clock", "elapsed", "time_per", "host", "path")
    return {k for k in _keys(value) if any(w in k for w in words)}


def _pilot(run: ModuleType, root: Path, model: Any = None) -> dict[str, Any]:
    config = json.loads((root / run.CONFIG_PATH).read_text())
    found = run.pilot_values(
        model or _tiny(), _rows().long(), config=config, device=CPU
    )
    return run.finish_pilot(
        root, found, checkpoint=config["checkpoint"], environment={"versions": {}}
    )


def _commit_registration(run: ModuleType, root: Path) -> None:
    registered = root / run.REGISTERED_DIRECTORY
    registered.mkdir(parents=True)
    for name in ("pilot.json", "registration.json"):
        shutil.copy(root / run.RELATIVE_OUT / "pilot" / name, registered / name)
    _git(root, "add", str(run.REGISTERED_DIRECTORY))
    _git(root, "commit", "-q", "-m", "registration")


def _repository(run: ModuleType, tmp_path: Path, register: bool = True) -> Path:
    root = tmp_path / "repo"
    for directory in run.CLEAN_PATHS:
        if directory != "uv.lock":
            (root / directory).mkdir(parents=True, exist_ok=True)
    (root / "src" / "module.py").write_text("x = 1\n")
    (root / "experiments" / "mdlm_owt_bound" / "run.py").write_text("x = 1\n")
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


def _setup(model: Any = None) -> Any:
    def setup(registration: dict[str, Any]) -> tuple[Any, Any, Any, dict[str, Any]]:
        return model or _tiny(), _rows().long(), CPU, {}

    return setup


def _run(run: ModuleType, root: Path, model: Any = None) -> Any:
    return run.run_all(root, setup=_setup(model))


@needs_git
def test_the_pilot_writes_its_record_and_the_registration(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path, register=False)
    registration = _pilot(run, root)
    out = root / run.RELATIVE_OUT / "pilot"
    pilot = json.loads((out / "pilot.json").read_text())
    assert json.loads((out / "registration.json").read_text()) == registration
    assert sorted(pilot["passes"]) == ["1", "2", "4"]
    assert all(len(p["values"]) == 4 for p in pilot["passes"]["2"])
    assert pilot["pair"]["inputs_sha256"] == pilot["passes"]["1"][0]["inputs_sha256"]
    assert pilot["pair"]["values"] != pilot["passes"]["1"][0]["values"]
    assert registration["num_time_samples"] in (1, 2, 4)
    assert registration["chunks"] == [[0, 4], [4, 8], [8, 10]]
    assert not _forbidden_keys(pilot) and not _forbidden_keys(registration)


@needs_git
def test_the_pilots_rows_are_the_rules_draw(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(run, tmp_path, register=False)
    _pilot(run, root)
    pilot = json.loads((root / run.RELATIVE_OUT / "pilot" / "pilot.json").read_text())
    indices = run.pilot_row_indices(ROWS, 4, seed=run.rule.pilot_rows_seed())
    assert pilot["rows"]["indices_sha256"] == run.rule.sha256_ints(indices)
    assert pilot["rows"]["indices"] == indices


@needs_git
def test_the_pilot_refuses_provisional_constants(
    run: ModuleType, tmp_path: Path
) -> None:
    config = _config(run)
    config["rule"]["provisional"] = True
    with pytest.raises(run.RegistrationError, match="provisional"):
        run.check_not_provisional(config)
    assert run.CONFIG["rule"]["provisional"] is False


@needs_git
def test_a_committed_registration_is_accepted(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(run, tmp_path)
    registration, _, _ = run.check_registration(root)
    assert registration["code_digest"] == run.code_digest(root)


@needs_git
def test_a_missing_or_uncommitted_registration_is_refused(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path, register=False)
    with pytest.raises(run.RegistrationError, match="no registration"):
        run.check_registration(root)
    _pilot(run, root)
    registered = root / run.REGISTERED_DIRECTORY
    registered.mkdir(parents=True)
    for name in ("pilot.json", "registration.json"):
        shutil.copy(root / run.RELATIVE_OUT / "pilot" / name, registered / name)
    with pytest.raises(run.RegistrationError, match="not committed"):
        run.check_registration(root)


@needs_git
def test_an_edited_registration_or_pilot_is_refused(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path)
    path = root / run.REGISTERED_DIRECTORY / "registration.json"
    registration = json.loads(path.read_text())
    registration["bands"]["consistent"] = 0.9
    path.write_text(json.dumps(registration))
    _git(root, "commit", "-q", "-am", "edit")
    with pytest.raises(run.RegistrationError, match="recomputed"):
        run.check_registration(root)


@needs_git
def test_a_dirty_tree_or_other_code_is_refused(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(run, tmp_path)
    (root / "src" / "module.py").write_text("x = 2\n")
    with pytest.raises(run.RegistrationError, match="clean"):
        run.check_registration(root)
    _git(root, "commit", "-q", "-am", "change")
    with pytest.raises(run.RegistrationError, match="code"):
        run.check_registration(root)


@needs_git
def test_the_data_builder_is_part_of_the_code(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(run, tmp_path)
    (root / "experiments" / "mdlm_owt_bound" / "run.py").write_text("x = 2\n")
    _git(root, "commit", "-q", "-am", "change the builder")
    with pytest.raises(run.RegistrationError, match="code"):
        run.check_registration(root)


# The registered run and the judgement.


@needs_git
def test_the_run_evaluates_and_the_judge_finalises(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path)
    invocation = _run(run, root)
    assert invocation["completed"] == ["main", "pair"] and not invocation["raised"]
    judged = run.judge_all(root)
    assert judged["status"] in run.rule.STATUSES
    assert judged["runs"]["main"]["status"] == "completed"
    assert judged["runs"]["pair"]["status"] == "completed"
    path = root / run.RELATIVE_OUT / "judgement.json"
    assert json.loads(path.read_text()) == run.rule.normalized(judged)
    assert run.judge_all(root) == judged
    with pytest.raises(run.RegistrationError, match="judgement"):
        _run(run, root)


@needs_git
def test_a_chunk_record_binds_its_evidence(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(run, tmp_path)
    _run(run, root)
    registration, digest, _ = run.check_registration(root)
    directory = root / run.RELATIVE_OUT / "run"
    record = json.loads((directory / "main" / "chunk-1.json").read_text())
    assert record["registration_sha256"] == digest
    assert record["rows"] == [4, 8]
    assert record["rows_sha256"] == _rows_sha256(_rows()[4:8])
    assert record["chunk_seed"] == run.rule.chunk_seed(registration["seed"], 1)
    assert record["precision"] == "bf16"
    expected, prior, inputs = run.row_values(
        _tiny(),
        _rows()[4:8].long(),
        num_time_samples=registration["num_time_samples"],
        t_min=1e-3,
        seed=record["chunk_seed"],
        precision="bf16",
        device=CPU,
        batch_size=2,
    )
    assert record["values"] == expected and record["prior"] == prior
    assert record["inputs_sha256"] == inputs
    assert not _forbidden_keys(record)
    (pair,) = registration["pair_chunks"]
    paired = json.loads((directory / "pair" / f"chunk-{pair}.json").read_text())
    main = json.loads((directory / "main" / f"chunk-{pair}.json").read_text())
    assert paired["inputs_sha256"] == main["inputs_sha256"]
    assert paired["precision"] == "fp32" and paired["values"] != main["values"]


@needs_git
def test_a_second_invocation_keeps_the_chunks(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(run, tmp_path)
    _run(run, root)
    directory = root / run.RELATIVE_OUT / "run" / "main"
    before = (directory / "chunk-0.json").read_bytes()
    second = _run(run, root)
    assert second["kept"] == ["main", "pair"]
    assert (directory / "chunk-0.json").read_bytes() == before
    assert sorted(p.name for p in directory.parent.glob("invocation-*.json")) == [
        "invocation-1.json",
        "invocation-2.json",
    ]


class _Failing:
    """The tiny model, raising at its ``fail_at``-th prediction."""

    def __init__(self, fail_at: int) -> None:
        self.inner: Any = _tiny().eval()
        self.calls = 0
        self.fail_at = fail_at

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def predict(self, state: Any) -> Any:
        self.calls += 1
        if self.calls == self.fail_at:
            raise RuntimeError("out of memory")
        return self.inner.predict(state)


@needs_git
def test_a_resumed_run_draws_what_an_uninterrupted_run_draws(
    run: ModuleType, tmp_path: Path
) -> None:
    whole = _repository(run, tmp_path / "whole")
    _run(run, whole)
    resumed = _repository(run, tmp_path / "resumed")
    first = _run(run, resumed, model=_Failing(fail_at=6))
    assert first["raised"] == {"main": "RuntimeError"}
    failures = list((resumed / run.RELATIVE_OUT / "run" / "main").glob("failure-*"))
    assert sorted(p.name for p in failures) == ["failure-1.json", "failure-1.txt"]
    assert run.judge_all(resumed)["finalised"] is False
    _run(run, resumed)
    for name in ("main", "pair"):
        for path in sorted((whole / run.RELATIVE_OUT / "run" / name).glob("chunk-*")):
            other = resumed / run.RELATIVE_OUT / "run" / name / path.name
            assert (
                json.loads(other.read_text())["values"]
                == json.loads(path.read_text())["values"]
            )
    judged = run.judge_all(resumed)
    assert judged["runs"]["main"]["errors"] == ["RuntimeError"]
    assert judged["comparison"] == run.judge_all(whole)["comparison"]


@needs_git
def test_a_failed_run_is_judged_failed_only_with_the_flag(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path)
    # The first prediction fails the main run; the pair run still completes.
    _run(run, root, model=_Failing(fail_at=1))
    found = run.judge_all(root)
    assert found == {"finalised": False, "would_be_failed": ["main"]}
    assert not (root / run.RELATIVE_OUT / "judgement.json").exists()
    judged = run.judge_all(root, finalize_with_failures=True)
    assert judged["status"] == run.rule.FAILED


@needs_git
def test_a_tampered_chunk_is_judged_failed(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(run, tmp_path)
    _run(run, root)
    path = root / run.RELATIVE_OUT / "run" / "main" / "chunk-2.json"
    record = json.loads(path.read_text())
    record["values"] = record["values"][:1]
    path.write_text(json.dumps(record))
    judged = run.judge_all(root, finalize_with_failures=True)
    assert judged["runs"]["main"]["status"] == run.rule.FAILED
    assert judged["status"] == run.rule.FAILED


@needs_git
def test_an_unreadable_chunk_is_moved_aside_and_drawn_again(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path)
    _run(run, root)
    directory = root / run.RELATIVE_OUT / "run" / "main"
    expected = (directory / "chunk-1.json").read_bytes()
    (directory / "chunk-1.json").write_text("{")
    invocation = _run(run, root)
    assert invocation["notes"]["main"]["unreadable_chunks_moved"] == [
        "chunk-1.unreadable-1.json"
    ]
    assert (
        json.loads((directory / "chunk-1.json").read_bytes())["values"]
        == (json.loads(expected)["values"])
    )


@needs_git
def test_the_judge_refuses_before_any_run(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(run, tmp_path)
    with pytest.raises(run.RegistrationError, match="never attempted"):
        run.judge_all(root)


@needs_git
def test_a_setup_failure_is_recorded(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(run, tmp_path)

    def setup(registration: dict[str, Any]) -> Any:
        raise OSError("cannot load")

    with pytest.raises(OSError):
        run.run_all(root, setup=setup)
    directory = root / run.RELATIVE_OUT / "run"
    invocation = json.loads((directory / "invocation-1.json").read_text())
    assert invocation["setup_failed"] == "OSError"
    for name in ("main", "pair"):
        failure = json.loads((directory / name / "failure-1.json").read_text())
        assert failure["error"] == "OSError" and failure["setup"] is True


@needs_git
def test_a_refused_invocation_writes_nothing(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(run, tmp_path, register=False)
    with pytest.raises(run.RegistrationError):
        _run(run, root)
    assert not (root / run.RELATIVE_OUT / "run").exists()


@needs_git
def test_a_record_for_no_run_is_refused(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(run, tmp_path)
    _run(run, root)
    stray = root / run.RELATIVE_OUT / "run" / "other" / "chunk-0.json"
    stray.parent.mkdir()
    stray.write_text("{}")
    with pytest.raises(ValueError, match="no run"):
        run.judge_all(root)


def test_the_environment_holds_no_host_or_path(run: ModuleType) -> None:
    environment = run.environment(CPU)
    text = json.dumps(environment)
    assert "versions" in environment and "torch" in environment["versions"]
    assert str(Path.home()) not in text and str(REPOSITORY) not in text
    assert not _forbidden_keys(environment)


def test_the_input_log_hashes_the_calls_and_changes_nothing(run: ModuleType) -> None:
    from dlmkit.types import DiffusionState

    model, other = _tiny().eval(), _tiny().eval()
    state = DiffusionState(x=_rows()[:2].long(), t=torch.tensor([0.3, 0.7]))
    log = run.InputLog()
    with torch.no_grad():
        with log.attached(model):
            ours = model.predict(state)
        theirs = other.predict(state)
    assert "predict" not in vars(model)
    assert ours.log_score is not None and theirs.log_score is not None
    assert torch.equal(ours.log_score, theirs.log_score)
    assert log.calls == 1 and len(log.hexdigest()) == 64
    again = run.InputLog()
    with torch.no_grad(), again.attached(other):
        other.predict(DiffusionState(x=state.x, t=torch.tensor([0.3, 0.71])))
    assert again.hexdigest() != log.hexdigest()
