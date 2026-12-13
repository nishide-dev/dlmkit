"""The zero-shot comparison's script: the draws of one generator per dataset,
the registration guard, resumption per dataset and the judgement of stored
results. A tiny random model and synthetic rows on the CPU; no network."""

import hashlib
import importlib.util
import json
import math
import shutil
import subprocess
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch

from dlmkit.models import DiffusionLanguageModel, mdlm_config

SCRIPT = Path(__file__).resolve().parents[1] / "experiments" / "zero_shot" / "run.py"
ORDER = ["ptb", "wikitext", "lm1b", "lambada", "ag_news", "pubmed", "arxiv"]


@pytest.fixture(scope="module")
def run() -> ModuleType:
    spec = importlib.util.spec_from_file_location("zero_shot_run", SCRIPT)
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


def _rows(count: int = 5, length: int = 6) -> dict[str, Any]:
    ids = torch.randint(
        0, 8, (count, length), generator=torch.Generator().manual_seed(3)
    )
    mask = torch.ones(count, length, dtype=torch.bool)
    mask[:, 0] = False
    return {"input_ids": ids, "target_mask": mask}


def _evaluate(run: ModuleType, rows: dict[str, Any], **changes: Any) -> list:
    settings = {
        "num_time_samples": 2,
        "num_replicates": 2,
        "seed": 11,
        "batch_size": 2,
        "t_min": 1e-3,
        "precision": "fp32",
        "device": torch.device("cpu"),
        **changes,
    }
    values, _ = run.evaluate_rows(
        _tiny(), rows["input_ids"], rows["target_mask"], **settings
    )
    return values


# The draws.


def test_the_values_are_per_row_and_per_replicate(run: ModuleType) -> None:
    values = _evaluate(run, _rows())
    assert len(values) == 5 and all(len(row) == 2 for row in values)
    assert all(math.isfinite(v) for row in values for v in row)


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
    values = _evaluate(run, rows, batch_size=2)
    bound = masked_diffusion_nelbo(
        _tiny(),
        rows["input_ids"],
        target_mask=rows["target_mask"],
        num_time_samples=2,
        num_replicates=2,
        generator=torch.Generator().manual_seed(11),
        t_min=1e-3,
    )
    expected = (bound.sequence_nll / 5).T.tolist()
    assert values == expected


# The registration guard.


def _git(root: Path, *args: str) -> None:
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
        cwd=root,
        check=True,
        capture_output=True,
    )


def _repository(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    registered = root / "experiments" / "zero_shot" / "registered"
    registered.mkdir(parents=True)
    (root / "src").mkdir()
    (root / "src" / "module.py").write_text("x = 1\n")
    (root / "uv.lock").write_text("lock\n")
    config = root / "experiments" / "zero_shot" / "config.json"
    config.write_text('{"a": 1}\n')
    pilot = registered / "pilot.json"
    pilot.write_text('{"pilot": true}\n')
    registration = {
        "config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "pilot_sha256": hashlib.sha256(pilot.read_bytes()).hexdigest(),
    }
    (registered / "registration.json").write_text(json.dumps(registration) + "\n")
    _git(root, "init", "-q")
    _git(root, "add", ".")
    _git(root, "commit", "-q", "-m", "registration")
    return root


needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


@needs_git
def test_a_committed_registration_is_accepted(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(tmp_path)
    registration, digest = run.check_registration(root)
    path = root / "experiments" / "zero_shot" / "registered" / "registration.json"
    assert digest == hashlib.sha256(path.read_bytes()).hexdigest()
    assert "pilot_sha256" in registration


@needs_git
def test_a_missing_registration_is_refused(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(tmp_path)
    _git(root, "rm", "-q", "experiments/zero_shot/registered/registration.json")
    _git(root, "commit", "-q", "-m", "remove")
    with pytest.raises(run.RegistrationError, match="no registration"):
        run.check_registration(root)


@needs_git
def test_an_uncommitted_registration_is_refused(
    run: ModuleType, tmp_path: Path
) -> None:
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q")
    registered = root / "experiments" / "zero_shot" / "registered"
    registered.mkdir(parents=True)
    (registered / "registration.json").write_text("{}\n")
    (registered / "pilot.json").write_text("{}\n")
    with pytest.raises(run.RegistrationError, match="not committed"):
        run.check_registration(root)


@needs_git
def test_a_modified_registration_is_refused(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(tmp_path)
    path = root / "experiments" / "zero_shot" / "registered" / "registration.json"
    path.write_text(path.read_text().replace("}", ', "x": 1}'))
    with pytest.raises(run.RegistrationError, match="working tree"):
        run.check_registration(root)


@pytest.mark.parametrize(
    "relative", ["src/new.py", "uv.lock", "experiments/zero_shot/extra.py"]
)
@needs_git
def test_a_dirty_tree_is_refused(
    run: ModuleType, tmp_path: Path, relative: str
) -> None:
    root = _repository(tmp_path)
    (root / relative).write_text("changed\n")
    with pytest.raises(run.RegistrationError, match="working tree"):
        run.check_registration(root)


@needs_git
def test_another_pilot_record_is_refused(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(tmp_path)
    pilot = root / "experiments" / "zero_shot" / "registered" / "pilot.json"
    pilot.write_text('{"pilot": false}\n')
    _git(root, "commit", "-q", "-am", "another pilot")
    with pytest.raises(run.RegistrationError, match="pilot"):
        run.check_registration(root)


@needs_git
def test_a_changed_configuration_is_refused(run: ModuleType, tmp_path: Path) -> None:
    root = _repository(tmp_path)
    config = root / "experiments" / "zero_shot" / "config.json"
    config.write_text('{"a": 2}\n')
    _git(root, "commit", "-q", "-am", "another configuration")
    with pytest.raises(run.RegistrationError, match=r"config\.json"):
        run.check_registration(root)


# Resumption and the judgement.


def _registration(run: ModuleType) -> dict[str, Any]:
    entries: dict[str, Any] = {
        name: {
            "status": "registered",
            "seed": run.rule.registered_seed(name),
            "num_time_samples": 2,
            "num_replicates": 2,
            "rows": 5,
            "rows_sha256": run.rows_sha256(_rows()["input_ids"]),
        }
        for name in ORDER
    }
    entries["ptb"] = {"status": "not evaluated", "reason": "PTB not enabled"}
    return {
        "rule": dict(run.rule.RULE),
        "batch_size": 2,
        "precision": "fp32",
        "generator_device": "cpu",
        "datasets": entries,
    }


def _build(name: str) -> dict[str, Any]:
    rows = _rows()
    return {
        **rows,
        "counts": {"documents": 9, "stream_tokens": 30, "dropped_tokens": 2, "rows": 5},
    }


def _run_one(
    run: ModuleType, out: Path, name: str, build: Any = _build, model: Any = None
) -> str:
    registration = _registration(run)
    return run.run_dataset(
        name,
        registration,
        registration_sha256="r" * 64,
        out=out,
        model=model or _tiny(),
        build=build,
        device=torch.device("cpu"),
    )


def test_a_completed_dataset_is_kept_on_resumption(
    run: ModuleType, tmp_path: Path
) -> None:
    assert _run_one(run, tmp_path, "lm1b") == "completed"
    path = tmp_path / "run" / "lm1b.json"
    first = path.read_bytes()
    assert _run_one(run, tmp_path, "lm1b") == "kept"
    assert path.read_bytes() == first


def test_a_rerun_after_a_failure_gives_the_same_values(
    run: ModuleType, tmp_path: Path
) -> None:
    def broken(name: str) -> dict[str, Any]:
        raise OSError("interrupted download")

    assert _run_one(run, tmp_path / "a", "lm1b", build=broken) == "failed"
    failure = json.loads((tmp_path / "a" / "run" / "lm1b.failure-1.json").read_text())
    assert failure["error"] == "OSError" and failure["attempt"] == 1
    assert _run_one(run, tmp_path / "a", "lm1b") == "completed"
    assert _run_one(run, tmp_path / "b", "lm1b") == "completed"
    resumed = json.loads((tmp_path / "a" / "run" / "lm1b.json").read_text())
    fresh = json.loads((tmp_path / "b" / "run" / "lm1b.json").read_text())
    assert resumed["values"] == fresh["values"]
    assert resumed["attempt"] == 2 and resumed["previous_failures"] == 1
    assert fresh["attempt"] == 1


def test_other_rows_are_a_failure(run: ModuleType, tmp_path: Path) -> None:
    def other(name: str) -> dict[str, Any]:
        built = _build(name)
        built["input_ids"] = built["input_ids"].flip(0)
        return built

    assert _run_one(run, tmp_path, "lm1b", build=other) == "failed"
    failure = json.loads((tmp_path / "run" / "lm1b.failure-1.json").read_text())
    assert failure["error"] == "ValueError"


def test_the_judge_recomputes_from_the_stored_values(
    run: ModuleType, tmp_path: Path
) -> None:
    for name in ORDER[1:]:
        assert _run_one(run, tmp_path, name) == "completed"
    registration = _registration(run)
    judged = run.judge_command(tmp_path, registration)
    stored = json.loads((tmp_path / "judgement.json").read_text())
    assert stored == json.loads(json.dumps(run.json_value(judged)))
    assert judged["datasets"]["ptb"]["status"] == "not evaluated"
    statuses = {v["status"] for v in judged["datasets"].values()}
    assert statuses <= set(run.rule.STATUSES)
    # Judging again agrees with the stored judgement.
    assert run.judge_command(tmp_path, registration) == judged
    # A stored judgement that was changed is refused, not trusted.
    stored["datasets"]["lm1b"]["status"] = "consistent"
    stored["summary"] = "changed"
    (tmp_path / "judgement.json").write_text(json.dumps(stored))
    with pytest.raises(ValueError, match="differs"):
        run.judge_command(tmp_path, registration)


def test_a_failed_dataset_is_judged_failed(run: ModuleType, tmp_path: Path) -> None:
    def broken(name: str) -> dict[str, Any]:
        raise RuntimeError("out of memory")

    for name in ORDER[1:]:
        _run_one(run, tmp_path, name, build=broken if name == "arxiv" else _build)
    judged = run.judge_command(tmp_path, _registration(run))
    assert judged["datasets"]["arxiv"]["status"] == "failed"
    assert judged["datasets"]["arxiv"]["error"] == "RuntimeError"


# The pilot.


def test_the_pilot_evaluates_the_first_rows_with_k_one(
    run: ModuleType, tmp_path: Path
) -> None:
    def build(name: str) -> dict[str, Any]:
        if name == "arxiv":
            raise OSError("no file")
        return _build(name)

    datasets = run.pilot_datasets(
        _tiny(),
        build,
        enable_ptb=False,
        batch_size=2,
        precision="fp32",
        device=torch.device("cpu"),
    )
    assert datasets["ptb"]["status"] == "not evaluated"
    assert datasets["arxiv"]["status"] == "failed"
    assert datasets["arxiv"]["error"] == "OSError"
    lm1b = datasets["lm1b"]
    assert lm1b["status"] == "completed"
    assert lm1b["seed"] == run.rule.pilot_seed("lm1b")
    assert (lm1b["num_time_samples"], lm1b["num_replicates"]) == (1, 2)
    # Five rows, fewer than the pilot's 64: all of them.
    assert lm1b["pilot_rows"] == 5 and lm1b["row_evaluations"] == 10
    rows = _rows()
    expected, _ = run.evaluate_rows(
        _tiny(),
        rows["input_ids"],
        rows["target_mask"],
        num_time_samples=1,
        num_replicates=2,
        seed=run.rule.pilot_seed("lm1b"),
        batch_size=2,
        t_min=1e-3,
        precision="fp32",
        device=torch.device("cpu"),
    )
    assert lm1b["values"] == expected


def test_the_pilot_reads_ptb_only_when_enabled(run: ModuleType) -> None:
    datasets = run.pilot_datasets(
        _tiny(),
        _build,
        enable_ptb=True,
        batch_size=2,
        precision="fp32",
        device=torch.device("cpu"),
    )
    assert datasets["ptb"]["status"] == "completed"


def test_the_pilot_takes_at_most_64_rows(run: ModuleType) -> None:
    def build(name: str) -> dict[str, Any]:
        rows = _rows(count=70)
        return {**rows, "counts": {"rows": 70}}

    datasets = run.pilot_datasets(
        _tiny(),
        build,
        enable_ptb=False,
        batch_size=32,
        precision="fp32",
        device=torch.device("cpu"),
    )
    assert datasets["wikitext"]["pilot_rows"] == 64
    assert len(datasets["wikitext"]["values"]) == 64
    assert datasets["wikitext"]["rows"] == 70


def test_a_registration_is_built_from_the_json_pilot_record(
    run: ModuleType, tmp_path: Path
) -> None:
    pilot = {
        "datasets": {
            name: {
                "status": "completed",
                "values": [[1.0, "nan"], [2.0, 2.5]],
                "rows": 5,
                "rows_sha256": "0" * 64,
                "seconds": 1.0,
                "row_evaluations": 4,
            }
            for name in ORDER
        },
        "enable_ptb": True,
        "batch_size": 32,
        "precision": "bf16",
        "generator_device": "cuda",
        "checkpoint": {},
    }
    registration = run.rule.build_registration(
        json.loads(json.dumps(pilot)), config_sha256="c", pilot_sha256="p"
    )
    entry = registration["datasets"]["lm1b"]
    assert entry["num_time_samples"] == 1
    assert entry["reason"] == "unusable pilot variance"
