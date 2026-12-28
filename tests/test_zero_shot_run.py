"""The zero-shot comparison's script: the draws of one generator per dataset,
the pilot and its record, the registration guard, the registered run with
its resumption and records, and the single judgement. A tiny random model,
synthetic rows and temporary git repositories on the CPU; no network."""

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

from dlmkit.methods import BoundMethod, mdlm_method
from dlmkit.models import DDiTConfig, DDiTModel

REPOSITORY = Path(__file__).resolve().parents[1]
SCRIPT = REPOSITORY / "experiments" / "zero_shot" / "run.py"
ORDER = ["ptb", "wikitext", "lm1b", "lambada", "ag_news", "pubmed", "arxiv"]
CPU = torch.device("cpu")

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


@pytest.fixture(scope="module")
def run() -> ModuleType:
    spec = importlib.util.spec_from_file_location("zero_shot_run", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _tiny() -> BoundMethod:
    torch.manual_seed(0)
    config = DDiTConfig(
        vocab_size=9, hidden_size=16, num_layers=1, num_heads=2, cond_dim=8
    )
    return mdlm_method(mask_token_id=8).bind(DDiTModel(config))


def _rows(count: int = 5, length: int = 6) -> dict[str, Any]:
    ids = torch.randint(
        0, 8, (count, length), generator=torch.Generator().manual_seed(3)
    )
    mask = torch.ones(count, length, dtype=torch.bool)
    mask[:, 0] = False
    return {"input_ids": ids, "target_mask": mask}


def _build(name: str) -> dict[str, Any]:
    return {**_rows(), "counts": {"documents": 9, "dropped_tokens": 2, "rows": 5}}


def _evaluate(run: ModuleType, rows: dict[str, Any], **changes: Any) -> list:
    settings = {
        "num_time_samples": 2,
        "num_replicates": 2,
        "seed": 11,
        "batch_size": 2,
        "t_min": 1e-3,
        "precision": "fp32",
        "device": CPU,
        **changes,
    }
    values, _ = run.evaluate_rows(
        _tiny(), rows["input_ids"], rows["target_mask"], **settings
    )
    return values


def test_the_checkpoint_is_pinned(run: ModuleType) -> None:
    assert run.CONFIG["checkpoint"] == {
        "name": "mdlm-owt",
        "repository": "kuleshov-group/mdlm-owt",
        "revision": "d0958fa851335ece6c15260ce0025f030673c0fb",
        "file": "model.safetensors",
        "model_sha256": (
            "47149e73f7552f39ea9776dbe74d925d25237bcf2ed2e2ec03cdff9d51c82aa4"
        ),
    }


# The draws.


def test_the_values_are_per_row_and_per_replicate(run: ModuleType) -> None:
    values = _evaluate(run, _rows())
    assert len(values) == 5 and all(len(row) == 2 for row in values)


def test_the_same_seed_gives_the_same_values(run: ModuleType) -> None:
    assert _evaluate(run, _rows()) == _evaluate(run, _rows())


def test_another_seed_gives_other_values(run: ModuleType) -> None:
    assert _evaluate(run, _rows()) != _evaluate(run, _rows(), seed=12)


def test_the_values_depend_on_the_batch_size(run: ModuleType) -> None:
    # One generator advanced across the batches: the batch size changes
    # which draws each row gets, so it is part of the registration.
    assert _evaluate(run, _rows()) != _evaluate(run, _rows(), batch_size=3)


def test_the_estimate_of_a_row_is_per_scored_token(run: ModuleType) -> None:
    from dlmkit.evaluation import masked_diffusion_nelbo

    rows = _rows(count=2)
    model = _tiny()
    bound = masked_diffusion_nelbo(
        model.model,
        rows["input_ids"],
        method=model.method,
        target_mask=rows["target_mask"],
        num_time_samples=2,
        num_replicates=2,
        generator=torch.Generator().manual_seed(11),
        t_min=1e-3,
    )
    assert _evaluate(run, rows) == (bound.sequence_nll / 5).T.tolist()


# Records.


def test_a_record_is_written_once_without_leftovers(
    run: ModuleType, tmp_path: Path
) -> None:
    path = tmp_path / "a" / "record.json"
    content = run.write_record(path, {"x": float("nan")})
    assert path.read_bytes() == content
    assert json.loads(content) == {"x": "nan"}
    assert sorted(p.name for p in path.parent.iterdir()) == ["record.json"]
    with pytest.raises(FileExistsError):
        run.write_record(path, {"x": 2})
    assert sorted(p.name for p in path.parent.iterdir()) == ["record.json"]


def test_the_next_number_follows_the_largest(run: ModuleType, tmp_path: Path) -> None:
    assert run.next_number(tmp_path, "lm1b.failure-") == 1
    for n in (1, 3):
        (tmp_path / f"lm1b.failure-{n}.json").write_text("{}")
    assert run.next_number(tmp_path, "lm1b.failure-") == 4


def test_an_unparsable_record_reads_as_none(run: ModuleType, tmp_path: Path) -> None:
    (tmp_path / "r.json").write_text('{"values": [[1.0')
    assert run.read_record(tmp_path / "r.json") is None


# A repository with a pilot and a registration.


def _git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=root,
        check=True,
        capture_output=True,
    )


def _config() -> dict[str, Any]:
    config = json.loads((SCRIPT.parent / "config.json").read_text())
    config["evaluation"] = {
        "batch_size": 2,
        "precision": "fp32",
        "generator_device": "cpu",
    }
    return config


def _pilot_files(run: ModuleType, root: Path) -> None:
    datasets = run.pilot_datasets(
        _tiny(), _build, enable_ptb=False, batch_size=2, precision="fp32", device=CPU
    )
    run.finish_pilot(
        root,
        datasets,
        enable_ptb=False,
        checkpoint={"name": "tiny"},
        environment={"versions": {}},
    )
    registered = root / run.REGISTERED_DIRECTORY
    registered.mkdir(parents=True)
    for name in ("pilot.json", "registration.json"):
        shutil.copy(root / "outputs" / "zero_shot" / "pilot" / name, registered / name)


def _repository(run: ModuleType, tmp_path: Path, register: bool = True) -> Path:
    root = tmp_path / "repo"
    (root / "experiments" / "zero_shot").mkdir(parents=True)
    (root / "experiments" / "sedd_zero_shot").mkdir()
    (root / "src").mkdir()
    (root / "src" / "module.py").write_text("x = 1\n")
    (root / "uv.lock").write_text("lock\n")
    (root / "experiments" / "sedd_zero_shot" / "detokenize.py").write_text("y = 1\n")
    (root / ".gitignore").write_text("/outputs/\n")
    (root / run.CONFIG_PATH).write_text(json.dumps(_config(), indent=2) + "\n")
    _git(root, "init", "-q")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "code")
    if register:
        _pilot_files(run, root)
        _git(root, "add", str(run.REGISTERED_DIRECTORY))
        _git(root, "commit", "-q", "-m", "registration")
    return root


def _setup(model: Any = None, build: Any = _build) -> Any:
    def setup(registration: dict[str, Any]) -> tuple[Any, Any, Any, dict[str, Any]]:
        return model or _tiny(), build, CPU, {}

    return setup


def _run(run: ModuleType, root: Path, model: Any = None) -> dict[str, Any]:
    return run.run_all(root, setup=_setup(model))


@needs_git
def test_the_pilot_record_and_registration_hold_no_timing(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path)
    pilot_out = root / "outputs" / "zero_shot" / "pilot"

    def keys(value: Any) -> set[str]:
        if isinstance(value, dict):
            return set(value) | {k for v in value.values() for k in keys(v)}
        if isinstance(value, list):
            return {k for v in value for k in keys(v)}
        return set()

    for name in ("pilot.json", "registration.json"):
        record = json.loads((pilot_out / name).read_text())
        # The rule's constants (the budget in seconds among them) are
        # configuration, not timing.
        found = keys({k: v for k, v in record.items() if k != "rule"})
        assert not {k for k in found if "second" in k or "throughput" in k}
        assert not {k for k in found if "clock" in k or "elapsed" in k}
    timing = json.loads((pilot_out / "timing.json").read_text())
    per_evaluation = timing["seconds_per_row_evaluation"]
    assert set(per_evaluation) == set(ORDER[1:])
    assert all(value > 0 for value in per_evaluation.values())
    pilot = json.loads((pilot_out / "pilot.json").read_text())
    assert pilot["datasets"]["lm1b"]["k_cap"] >= 1
    assert pilot["datasets"]["ptb"]["status"] == "not evaluated"
    evaluations = pilot["datasets"]["lm1b"]["evaluations"]
    assert [e["num_time_samples"] for e in evaluations] == [1, 2, 4, 8]


@needs_git
def test_a_committed_registration_is_accepted(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(run, tmp_path)
    registration, digest, pilot = run.check_registration(root)
    path = root / run.REGISTERED_DIRECTORY / "registration.json"
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    assert pilot["code_digest"] == registration["code_digest"]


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
    _pilot_files(run, root)
    with pytest.raises(run.RegistrationError, match="not committed"):
        run.check_registration(root)


@pytest.mark.parametrize(
    "relative",
    [
        "src/new.py",
        "uv.lock",
        "experiments/zero_shot/extra.py",
        "experiments/sedd_zero_shot/detokenize.py",
    ],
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
        lambda r: r["datasets"]["lm1b"].update(
            num_time_samples=r["datasets"]["lm1b"]["num_time_samples"] % 128 + 1
        ),
        lambda r: r["datasets"]["lm1b"].update(seed=1),
        lambda r: r["datasets"]["lm1b"]["sigma2"].update(
            {"8": r["datasets"]["lm1b"]["sigma2"]["8"] / 4}
        ),
        lambda r: r["datasets"]["lm1b"]["sigma2"].update({"1": 1e-12}),
        lambda r: r["datasets"]["lm1b"].update(
            k_cap=r["datasets"]["lm1b"]["k_cap"] // 2
        ),
        lambda r: r["datasets"]["lm1b"].update(k_needed=1),
        lambda r: r.update(batch_size=64),
        lambda r: r.update(precision="bf16"),
        lambda r: r["rule"].update(gate=0.5),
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


def test_the_superseded_pilot_record_and_registration_are_kept() -> None:
    directory = REPOSITORY / "experiments" / "zero_shot" / "registered" / "superseded"
    pilot = json.loads((directory / "pilot.json").read_text())
    registration = json.loads((directory / "registration.json").read_text())
    # The pilot of the earlier sizing procedure: K = 1, its own seed constant.
    assert registration["rule"]["seed_constant"] == 20261213
    assert registration["rule"]["pilot_num_time_samples"] == 1
    assert pilot["code_digest"] == registration["code_digest"]
    pilot_sha256 = hashlib.sha256((directory / "pilot.json").read_bytes()).hexdigest()
    assert pilot_sha256 == registration["pilot_sha256"]


def _superseded(run: ModuleType, root: Path) -> None:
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


@needs_git
def test_the_superseded_files_beside_a_registration_change_nothing(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path)
    registration, digest, _ = run.check_registration(root)
    _superseded(run, root)
    assert run.check_registration(root)[:2] == (registration, digest)


@needs_git
def test_a_pilot_record_with_a_wrong_pilot_seed_is_refused(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path)
    registered = root / run.REGISTERED_DIRECTORY
    pilot = json.loads((registered / "pilot.json").read_text())
    evaluation = pilot["datasets"]["lm1b"]["evaluations"][1]
    assert evaluation["num_time_samples"] == 2
    evaluation["seed"] = 1
    content = (json.dumps(pilot, indent=1) + "\n").encode()
    (registered / "pilot.json").write_bytes(content)
    # The registration as recomputed from the changed record when the seeds
    # are not checked: the seeds enter it only through the record's digest.
    registration = json.loads((registered / "registration.json").read_text())
    registration["pilot_sha256"] = hashlib.sha256(content).hexdigest()
    (registered / "registration.json").write_text(json.dumps(registration, indent=1))
    _git(root, "commit", "-q", "-am", "another pilot seed")
    with pytest.raises(ValueError, match=r"lm1b.*K = 2.*seed"):
        run.check_registration(root)


@needs_git
def test_a_changed_configuration_is_refused(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(run, tmp_path)
    config = _config()
    config["targets"]["registered"]["perplexity"]["lm1b"] = 1.0
    (root / run.CONFIG_PATH).write_text(json.dumps(config))
    _git(root, "commit", "-q", "-am", "another target")
    with pytest.raises(run.RegistrationError, match="recomputed"):
        run.check_registration(root)


@pytest.mark.parametrize(
    "relative", ["src/module.py", "experiments/sedd_zero_shot/detokenize.py"]
)
@needs_git
def test_other_code_than_the_pilots_is_refused(
    run: ModuleType, tmp_path: Path, relative: str
) -> None:
    root = _repository(run, tmp_path)
    (root / relative).write_text("x = 2\n")
    _git(root, "commit", "-q", "-am", "another code")
    with pytest.raises(run.RegistrationError, match="code the pilot ran"):
        run.check_registration(root)


# The registered run and the judgement.


@needs_git
def test_the_run_evaluates_and_the_judge_finalises(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path)
    invocation = _run(run, root)
    assert invocation["completed"] == ORDER[1:]
    assert invocation["raised"] == {}
    path = root / "outputs" / "zero_shot" / "judgement.json"
    assert not path.exists()
    judged = run.judge_all(root)
    assert judged["datasets"]["ptb"]["status"] == "not evaluated"
    statuses = {v["status"] for v in judged["datasets"].values()}
    assert statuses <= set(run.rule.STATUSES)
    # Judging again only verifies.
    assert run.judge_all(root) == judged
    # After the judgement nothing is evaluated.
    with pytest.raises(run.RegistrationError, match="judgement exists"):
        _run(run, root)
    # A changed stored judgement is refused, not trusted.
    stored = json.loads(path.read_text())
    stored["summary"] = "changed"
    path.write_text(json.dumps(stored))
    with pytest.raises(ValueError, match="differs"):
        run.judge_all(root)


@needs_git
def test_a_second_invocation_keeps_the_results(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(run, tmp_path)
    _run(run, root)
    result = root / "outputs" / "zero_shot" / "run" / "lm1b.json"
    first = result.read_bytes()
    second = _run(run, root)
    assert second["kept"] == ORDER[1:] and second["completed"] == []
    assert result.read_bytes() == first
    names = sorted(p.name for p in result.parent.glob("invocation-*.json"))
    assert names == ["invocation-1.json", "invocation-2.json"]


class _Interrupting:
    """The tiny model, interrupted at the ``limit``-th call of its network."""

    def __init__(self, limit: int) -> None:
        self.inner = _tiny()
        self.inner.model.register_forward_pre_hook(self._count)
        self.calls = 0
        self.limit = limit

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def _count(self, *_: Any) -> None:
        self.calls += 1
        if self.calls == self.limit:
            raise KeyboardInterrupt


@needs_git
def test_a_run_interrupted_after_draws_resumes_with_the_same_values(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path)
    registration, _, _ = run.check_registration(root)
    entry = registration["datasets"]["wikitext"]
    calls_per_batch = entry["num_time_samples"] * entry["num_replicates"]
    model = _Interrupting(limit=calls_per_batch + 1)
    # Interrupted at the second batch of the first dataset, after the first
    # batch's draws.
    with pytest.raises(KeyboardInterrupt):
        _run(run, root, model=model)
    assert model.calls == calls_per_batch + 1
    directory = root / "outputs" / "zero_shot" / "run"
    failure = json.loads((directory / "wikitext.failure-1.json").read_text())
    assert failure["error"] == "KeyboardInterrupt"
    first = json.loads((directory / "invocation-1.json").read_text())
    assert first["interrupted"] == "KeyboardInterrupt"
    _run(run, root)
    resumed = json.loads((directory / "wikitext.json").read_text())
    expected = _evaluate(
        run, _rows(), num_time_samples=entry["num_time_samples"], seed=entry["seed"]
    )
    assert resumed["values"] == expected
    assert resumed["attempt"] == 2
    judged = run.judge_all(root)
    assert judged["datasets"]["wikitext"]["errors"] == ["KeyboardInterrupt"]
    assert judged["datasets"]["wikitext"]["status"] in run.rule.EVALUATED


@needs_git
def test_a_failed_dataset_is_retried_and_otherwise_judged_failed(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path)

    def broken(name: str) -> dict[str, Any]:
        if name == "arxiv":
            raise RuntimeError("out of memory")
        return _build(name)

    first = run.run_all(root, setup=_setup(build=broken))
    assert first["raised"] == {"arxiv": "RuntimeError"}
    second = run.run_all(root, setup=_setup(build=broken))
    assert second["raised"] == {"arxiv": "RuntimeError"}
    directory = root / "outputs" / "zero_shot" / "run"
    assert (directory / "arxiv.failure-2.json").exists()
    judged = run.judge_all(root, finalize_with_failures=True)
    assert judged["datasets"]["arxiv"] == {
        "status": "failed",
        "reason": "no valid result",
        "errors": ["RuntimeError", "RuntimeError"],
    }


@needs_git
def test_non_finite_values_are_a_result_not_a_failure(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path)
    model = _tiny()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.fill_(float("nan"))
    invocation = _run(run, root, model=model)
    assert invocation["raised"] == {}
    judged = run.judge_all(root)
    assert judged["datasets"]["lm1b"]["status"] == "no verdict"


@needs_git
def test_an_unreadable_result_is_moved_aside_and_evaluated_again(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path)
    _run(run, root)
    directory = root / "outputs" / "zero_shot" / "run"
    good = (directory / "lm1b.json").read_bytes()
    (directory / "lm1b.json").write_bytes(good[: len(good) // 2])
    (directory / ".lm1b.json.tmp-123").write_text("partial")
    invocation = _run(run, root)
    assert invocation["completed"] == ["lm1b"]
    assert invocation["notes"]["lm1b"] == {
        "unreadable_result_moved_to": "lm1b.unreadable-1.json"
    }
    assert invocation["temporaries_ignored"] == [".lm1b.json.tmp-123"]
    redone = json.loads((directory / "lm1b.json").read_text())
    assert redone["values"] == json.loads(good)["values"]
    judged = run.judge_all(root)
    assert "temporary file ignored: .lm1b.json.tmp-123" in judged["notes"]
    assert "unreadable result moved aside: lm1b.unreadable-1.json" in judged["notes"]


@needs_git
def test_a_tampered_result_is_judged_failed(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(run, tmp_path)
    _run(run, root)
    path = root / "outputs" / "zero_shot" / "run" / "lm1b.json"
    result = json.loads(path.read_text())
    result["values"] = result["values"][:1]
    path.write_text(json.dumps(result))
    assert run.judge_all(root) == {
        "finalised": False,
        "would_be_failed": ["lm1b"],
        "no_evaluated_dataset": False,
    }
    judged = run.judge_all(root, finalize_with_failures=True)
    assert judged["datasets"]["lm1b"]["status"] == "failed"
    assert judged["datasets"]["lm1b"]["reason"] == (
        "evidence does not match the registration"
    )


@needs_git
def test_a_record_for_no_dataset_is_refused(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(run, tmp_path)
    _run(run, root)
    (root / "outputs" / "zero_shot" / "run" / "c4.json").write_text("{}")
    with pytest.raises(ValueError, match="no dataset"):
        run.judge_all(root)


# The pilot.


def test_the_pilot_evaluates_the_first_rows_at_each_pilot_k(run: ModuleType) -> None:
    def build(name: str) -> dict[str, Any]:
        if name == "arxiv":
            raise OSError("no file")
        return _build(name)

    datasets = run.pilot_datasets(
        _tiny(), build, enable_ptb=False, batch_size=2, precision="fp32", device=CPU
    )
    assert datasets["ptb"]["status"] == "not evaluated"
    assert datasets["arxiv"]["status"] == "failed"
    assert datasets["arxiv"]["error"] == "OSError"
    lm1b = datasets["lm1b"]
    assert lm1b["num_replicates"] == 2
    # 5 rows, R = 2, K = 1 + 2 + 4 + 8.
    assert lm1b["pilot_rows"] == 5 and lm1b["row_evaluations"] == 5 * 2 * 15
    assert [e["num_time_samples"] for e in lm1b["evaluations"]] == [1, 2, 4, 8]
    for evaluation in lm1b["evaluations"]:
        k = evaluation["num_time_samples"]
        assert evaluation["seed"] == run.rule.pilot_seed("lm1b", k)
        expected = _evaluate(
            run, _rows(), num_time_samples=k, seed=run.rule.pilot_seed("lm1b", k)
        )
        assert evaluation["values"] == expected


class _Logged:
    """The tiny model, logging each call of its network (one a prediction)."""

    def __init__(self, log: list[str]) -> None:
        self.inner = _tiny()
        self.inner.model.register_forward_pre_hook(self._note)
        self.log = log

    def __getattr__(self, name: str) -> Any:
        return getattr(self.inner, name)

    def _note(self, *_: Any) -> None:
        self.log.append("predict")


def test_the_warm_up_is_not_timed(run: ModuleType) -> None:
    log: list[str] = []
    ticks = iter(range(10_000))

    def clock() -> float:
        log.append("clock")
        return float(next(ticks))

    datasets = run.pilot_datasets(
        _Logged(log),
        _build,
        enable_ptb=False,
        batch_size=2,
        precision="fp32",
        device=CPU,
        clock=clock,
    )
    # One untimed batch at K = 1 with R = 2 before the clock is first read.
    first = log.index("clock")
    assert log[:first] == ["predict"] * 2
    # Then four timed evaluations per dataset, each read once before and
    # once after its draws (one tick apart), and no other warm-up: 3 batches
    # of K R predictions per evaluation.
    assert log.count("clock") == 6 * 4 * 2
    assert log.count("predict") == 2 + 6 * 3 * 2 * 15
    for name in ORDER[1:]:
        assert datasets[name]["seconds"] == 4.0


def test_the_warm_up_precedes_the_first_timed_row_after_an_empty_dataset(
    run: ModuleType,
) -> None:
    log: list[str] = []
    ticks = iter(range(10_000))

    def clock() -> float:
        log.append("clock")
        return float(next(ticks))

    def build(name: str) -> dict[str, Any]:
        if name == "wikitext":
            return {**_rows(count=0), "counts": {"rows": 0}}
        return _build(name)

    datasets = run.pilot_datasets(
        _Logged(log),
        build,
        enable_ptb=False,
        batch_size=2,
        precision="fp32",
        device=CPU,
        clock=clock,
    )
    # The empty dataset's four evaluations read the clock but evaluate no
    # row; the untimed batch (2 predictions) comes before the first timed
    # evaluation of a row.
    first = log.index("predict")
    assert log[:first] == ["clock"] * 8
    assert log[first : first + 3] == ["predict", "predict", "clock"]
    assert all(e["values"] == [] for e in datasets["wikitext"]["evaluations"])
    assert log.count("predict") == 2 + 5 * 3 * 2 * 15


def test_the_warm_up_draws_do_not_change_the_pilot_values(run: ModuleType) -> None:
    def broken(name: str) -> dict[str, Any]:
        if name == "wikitext":
            raise OSError("no file")
        return _build(name)

    # The warm-up uses its own generator: the values are those of the
    # registered seeds, whichever dataset the warm-up batch came from.
    first = run.pilot_datasets(
        _tiny(), _build, enable_ptb=False, batch_size=2, precision="fp32", device=CPU
    )
    second = run.pilot_datasets(
        _tiny(), broken, enable_ptb=False, batch_size=2, precision="fp32", device=CPU
    )
    assert second["lm1b"]["evaluations"] == first["lm1b"]["evaluations"]


@needs_git
def test_each_dataset_is_capped_by_its_own_timing(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path, register=False)
    datasets = run.pilot_datasets(
        _tiny(), _build, enable_ptb=False, batch_size=2, precision="fp32", device=CPU
    )
    # lm1b is slow, 10 s per row-evaluation; the others take 1 microsecond.
    for name, entry in datasets.items():
        if entry["status"] == "completed":
            per_evaluation = 10.0 if name == "lm1b" else 1e-6
            entry["seconds"] = per_evaluation * entry["row_evaluations"]
    registration = run.finish_pilot(
        root, datasets, enable_ptb=False, checkpoint={}, environment={}
    )
    pilot_out = root / "outputs" / "zero_shot" / "pilot"
    timing = json.loads((pilot_out / "timing.json").read_text())
    assert timing["seconds_per_row_evaluation"]["lm1b"] == pytest.approx(10.0)
    pilot = json.loads((pilot_out / "pilot.json").read_text())
    entries = registration["datasets"]
    needed = {n: entries[n]["k_needed"] or 1 for n in ORDER[1:]}
    expected = run.rule.shared_budget(
        {
            n: {
                "rows": 5,
                "k_needed": needed[n],
                "seconds_per_evaluation": 10.0 if n == "lm1b" else 1e-6,
            }
            for n in ORDER[1:]
        }
    )
    for name in ORDER[1:]:
        assert pilot["datasets"][name]["k_cap"] == expected[name]["k_cap"]
        assert entries[name]["num_time_samples"] == min(
            needed[name], expected[name]["k_cap"]
        )
    # The tiny model's rows need more than 32 time samples, and 2 * K * 5 *
    # 10 s is within 3600 s up to K = 32.
    assert needed["lm1b"] > 32
    assert pilot["datasets"]["lm1b"]["k_cap"] == 32
    assert entries["lm1b"]["num_time_samples"] == 32
    assert all(pilot["datasets"][n]["k_cap"] == 128 for n in ORDER[1:] if n != "lm1b")


def test_the_pilot_reads_ptb_only_when_enabled(run: ModuleType) -> None:
    datasets = run.pilot_datasets(
        _tiny(), _build, enable_ptb=True, batch_size=2, precision="fp32", device=CPU
    )
    assert datasets["ptb"]["status"] == "completed"


def test_the_pilot_takes_at_most_64_rows(run: ModuleType) -> None:
    def build(name: str) -> dict[str, Any]:
        return {**_rows(count=70), "counts": {"rows": 70}}

    datasets = run.pilot_datasets(
        _tiny(), build, enable_ptb=False, batch_size=32, precision="fp32", device=CPU
    )
    assert datasets["wikitext"]["pilot_rows"] == 64
    for evaluation in datasets["wikitext"]["evaluations"]:
        assert len(evaluation["values"]) == 64
    assert datasets["wikitext"]["rows"] == 70


# Bindings of the rows and of the run's settings.


@needs_git
def test_a_swapped_target_mask_is_refused_by_the_run_and_the_judge(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path)

    def swapped(name: str) -> dict[str, Any]:
        built = _build(name)
        mask = built["target_mask"].clone()
        mask[:, [0, 1]] = mask[:, [1, 0]]
        return {**built, "target_mask": mask}

    invocation = run.run_all(root, setup=_setup(build=swapped))
    assert set(invocation["raised"].values()) == {"ValueError"}
    assert invocation["completed"] == []
    # A result whose mask was swapped after the fact is not judged either.
    _run(run, root)
    path = root / "outputs" / "zero_shot" / "run" / "lm1b.json"
    result = json.loads(path.read_text())
    result["target_mask_sha256"] = run.target_mask_sha256(
        swapped("lm1b")["target_mask"]
    )
    path.write_text(json.dumps(result))
    judged = run.judge_all(root, finalize_with_failures=True)
    assert judged["datasets"]["lm1b"]["reason"] == (
        "evidence does not match the registration"
    )


@needs_git
def test_a_result_records_every_binding(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(run, tmp_path)
    _run(run, root)
    registration, _, _ = run.check_registration(root)
    result = json.loads(
        (root / "outputs" / "zero_shot" / "run" / "lm1b.json").read_text()
    )
    entry = registration["datasets"]["lm1b"]
    assert result["rows_sha256"] == entry["rows_sha256"]
    assert result["target_mask_sha256"] == entry["target_mask_sha256"]
    assert result["generator_device"] == registration["generator_device"]
    assert result["checkpoint"] == registration["checkpoint"]
    assert result["code_digest"] == registration["code_digest"]
    assert result["t_min"] == registration["rule"]["t_min"]
    assert registration["rows"]["tokenizer_revision"] == (
        "607a30d783dfa663caf39e06633721c8d4cfcd7e"
    )


# Finalising.


@needs_git
def test_the_judge_refuses_before_any_run(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(run, tmp_path)
    with pytest.raises(run.RegistrationError, match=r"never attempted.*`run`"):
        run.judge_all(root, finalize_with_failures=True)
    assert not (root / "outputs" / "zero_shot" / "judgement.json").exists()


@needs_git
def test_finalising_with_failures_needs_the_flag(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path)

    def broken(name: str) -> dict[str, Any]:
        if name == "arxiv":
            raise RuntimeError("out of memory")
        return _build(name)

    run.run_all(root, setup=_setup(build=broken))
    pending = run.judge_all(root)
    assert pending == {
        "finalised": False,
        "would_be_failed": ["arxiv"],
        "no_evaluated_dataset": False,
    }
    assert not (root / "outputs" / "zero_shot" / "judgement.json").exists()
    judged = run.judge_all(root, finalize_with_failures=True)
    assert judged["datasets"]["arxiv"]["status"] == "failed"
    assert (root / "outputs" / "zero_shot" / "judgement.json").exists()


@needs_git
def test_a_failure_record_without_an_invocation_is_not_an_attempt(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path)
    _run(run, root)
    directory = root / "outputs" / "zero_shot" / "run"
    (directory / "arxiv.json").unlink()
    (directory / "arxiv.failure-1.json").write_text(
        json.dumps({"dataset": "arxiv", "error": "OSError"})
    )
    with pytest.raises(run.RegistrationError, match="never attempted"):
        run.judge_all(root, finalize_with_failures=True)


@needs_git
def test_an_interrupted_dataset_counts_as_attempted(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path)
    with pytest.raises(KeyboardInterrupt):
        _run(run, root, model=_Interrupting(limit=1))
    directory = root / "outputs" / "zero_shot" / "run"
    invocation = json.loads((directory / "invocation-1.json").read_text())
    assert invocation["raised"] == {"wikitext": "KeyboardInterrupt"}
    with pytest.raises(run.RegistrationError, match="never attempted"):
        run.judge_all(root, finalize_with_failures=True)


# Every invocation past the guard is recorded.


@needs_git
def test_a_setup_failure_is_recorded(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(run, tmp_path)

    def setup(registration: dict[str, Any]) -> Any:
        raise OSError("no checkpoint")

    with pytest.raises(OSError):
        run.run_all(root, setup=setup)
    directory = root / "outputs" / "zero_shot" / "run"
    invocation = json.loads((directory / "invocation-1.json").read_text())
    assert invocation["setup_failed"] == "OSError"
    assert invocation["attempted"] == []


@needs_git
def test_a_refused_invocation_writes_nothing(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(run, tmp_path)
    (root / "src" / "new.py").write_text("x = 3\n")
    with pytest.raises(run.RegistrationError):
        _run(run, root)
    assert not (root / "outputs" / "zero_shot" / "run").exists()


@needs_git
def test_other_counts_are_refused_by_the_run(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(run, tmp_path)

    def recounted(name: str) -> dict[str, Any]:
        built = _build(name)
        return {**built, "counts": {**built["counts"], "dropped_tokens": 7}}

    invocation = run.run_all(root, setup=_setup(build=recounted))
    assert set(invocation["raised"].values()) == {"ValueError"}


@needs_git
def test_a_judgement_of_pilot_failures_only_needs_the_flag(
    run: ModuleType, tmp_path: Path
) -> None:
    root = _repository(run, tmp_path, register=False)

    def broken(name: str) -> dict[str, Any]:
        raise OSError("no file")

    datasets = run.pilot_datasets(
        _tiny(), broken, enable_ptb=False, batch_size=2, precision="fp32", device=CPU
    )
    run.finish_pilot(root, datasets, enable_ptb=False, checkpoint={}, environment={})
    registered = root / run.REGISTERED_DIRECTORY
    registered.mkdir(parents=True)
    for name in ("pilot.json", "registration.json"):
        shutil.copy(root / "outputs" / "zero_shot" / "pilot" / name, registered / name)
    _git(root, "add", str(run.REGISTERED_DIRECTORY))
    _git(root, "commit", "-q", "-m", "registration")
    pending = run.judge_all(root)
    assert pending == {
        "finalised": False,
        "would_be_failed": ORDER[1:],
        "no_evaluated_dataset": True,
    }
    assert not (root / "outputs" / "zero_shot" / "judgement.json").exists()
    judged = run.judge_all(root, finalize_with_failures=True)
    assert judged["summary"].startswith("Of 0 evaluated datasets")


@needs_git
def test_a_pilot_failure_alone_needs_the_flag(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(run, tmp_path, register=False)

    def broken(name: str) -> dict[str, Any]:
        if name == "arxiv":
            raise OSError("no file")
        return _build(name)

    datasets = run.pilot_datasets(
        _tiny(), broken, enable_ptb=False, batch_size=2, precision="fp32", device=CPU
    )
    run.finish_pilot(root, datasets, enable_ptb=False, checkpoint={}, environment={})
    registered = root / run.REGISTERED_DIRECTORY
    registered.mkdir(parents=True)
    for name in ("pilot.json", "registration.json"):
        shutil.copy(root / "outputs" / "zero_shot" / "pilot" / name, registered / name)
    _git(root, "add", str(run.REGISTERED_DIRECTORY))
    _git(root, "commit", "-q", "-m", "registration")
    _run(run, root)
    assert run.judge_all(root) == {
        "finalised": False,
        "would_be_failed": ["arxiv"],
        "no_evaluated_dataset": False,
    }
