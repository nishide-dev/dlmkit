"""The fine-tuning experiment's summary gives a verdict only for records that
belong to one complete training run, and a non-finite loss fails the
criterion instead of breaking the record. Synthetic records, CPU only."""

import copy
import importlib.util
import json
import math
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[1] / "experiments" / "bd3lm_finetune" / "run.py"
)


@pytest.fixture(scope="module")
def run() -> ModuleType:
    spec = importlib.util.spec_from_file_location("bd3lm_finetune_run", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STEPS = 20
SNAPSHOTS = (10, 20)


def _saved(step: int) -> dict[str, Any]:
    return {"step": step}


def _train(run: ModuleType, *, bound: bool = True) -> dict[str, Any]:
    config = run.CONFIG
    accumulation = (
        config["training"]["global_batch_size"]
        // config["training"]["micro_batch_size"]
    )
    per_step = [3.4 - 0.01 * k for k in range(STEPS)]
    record: dict[str, Any] = {
        "objective": copy.deepcopy(config["objective"]),
        "training": copy.deepcopy(config["training"]),
        "budget_minutes": config["training"]["budget_minutes"],
        "max_steps": None,
        "optimizer_steps": STEPS,
        "training_seconds": 1.0,
        "peak_memory_allocated_bytes": 1,
        "steps": [
            {"step": k + 1, "micro_batches": accumulation, "loss": loss}
            for k, loss in enumerate(per_step)
        ],
        "micro_losses": [loss for loss in per_step for _ in range(accumulation)]
        + [3.0, 3.0],
        "micro_losses_after_last_step": [3.0, 3.0],
        "snapshots": [_saved(s) for s in SNAPSHOTS],
    }
    if bound:
        record["run_id"] = "run-a"
        record["all_micro_losses_finite"] = True
        record["non_finite_micro_losses"] = []
        for saved in record["snapshots"]:
            saved["model_sha256"] = f"hash-{saved['step']}"
    return record


def _evaluation(
    run: ModuleType, origin: dict[str, Any], value: float
) -> dict[str, Any]:
    return {
        "origin": origin,
        "validation": copy.deepcopy(run.CONFIG["validation"]),
        "validation_rows_sha256": run.CONFIG["validation"]["rows_sha256"],
        "truncated_nelbo": value,
        "standard_error": 0.003,
        "replicates": [value - 0.004, value - 0.001, value + 0.001, value + 0.004],
    }


def _evaluations(run: ModuleType, *, bound: bool = True) -> dict[str, dict[str, Any]]:
    config = run.CONFIG
    result = {
        "start": _evaluation(
            run, {"model_sha256": config["start"]["model_sha256"]}, 3.42
        ),
        "reference": _evaluation(
            run, {"model_sha256": config["reference"]["model_sha256"]}, 3.12
        ),
    }
    for step, value in zip(SNAPSHOTS, (3.30, 3.22), strict=True):
        origin: dict[str, Any] = {"model_sha256": f"hash-{step}"}
        if bound:
            origin["run_id"] = "run-a"
        result[f"step-{step:05d}"] = _evaluation(run, origin, value)
    if not bound:
        for record in result.values():
            del record["validation_rows_sha256"]
    return result


def _write(
    out: Path, train: dict[str, Any], evaluations: dict[str, dict[str, Any]]
) -> None:
    records = out / "records"
    records.mkdir(parents=True)
    (records / "train.json").write_text(json.dumps(train))
    for name, record in evaluations.items():
        (records / f"eval-{name}.json").write_text(json.dumps(record))


def _manifest(out: Path) -> None:
    """A manifest as ``write_manifest`` writes it, without snapshot files."""
    records = out / "records"
    manifest = {
        "snapshots": {
            f"step-{s:05d}": {"step": s, "model_sha256": f"hash-{s}"} for s in SNAPSHOTS
        },
        "records": {p.name: hashlib_sha256(p) for p in sorted(records.glob("*.json"))},
    }
    (out / "manifest.json").write_text(json.dumps(manifest))


def hashlib_sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_bound_records_get_a_verdict(run: ModuleType, tmp_path: Path) -> None:
    _write(tmp_path, _train(run), _evaluations(run))
    summary = run.summarize(tmp_path)
    assert summary["criterion_met"] is True
    assert summary["bindings"]["not_verifiable"] == []
    accumulation = 64
    micro = run.CONFIG["training"]["micro_batch_size"]
    assert summary["rows_in_completed_steps"] == STEPS * accumulation * micro
    assert (
        summary["rows_drawn_including_incomplete_step"]
        == (STEPS * accumulation + 2) * micro
    )


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda t, e: t.update(max_steps=2), "shortened"),
        (lambda t, e: t.update(budget_minutes=3), "shortened"),
        (lambda t, e: t["training"].update(warmup_steps=99), "settings"),
        (lambda t, e: t.update(optimizer_steps=21), "final step"),
        (lambda t, e: e["step-00020"]["origin"].update(model_sha256="x"), "hash"),
        (lambda t, e: e["step-00010"]["origin"].update(run_id="run-b"), "run id"),
        (lambda t, e: e["start"]["origin"].update(model_sha256="x"), "checkpoint"),
        (lambda t, e: e["step-00010"]["validation"].update(seed=7), "validation"),
        (lambda t, e: e["step-00010"].update(validation_rows_sha256="x"), "rows"),
        (lambda t, e: e.pop("step-00010"), "missing"),
    ],
)
def test_mismatched_records_get_no_verdict(
    run: ModuleType, tmp_path: Path, change: Any, reason: str
) -> None:
    train, evaluations = _train(run), _evaluations(run)
    change(train, evaluations)
    _write(tmp_path, train, evaluations)
    summary = run.summarize(tmp_path)
    assert summary["criterion_met"] is None
    assert any(reason in item for item in summary["no_verdict"]), summary


def test_unbound_records_without_manifest_get_no_verdict(
    run: ModuleType, tmp_path: Path
) -> None:
    _write(tmp_path, _train(run, bound=False), _evaluations(run, bound=False))
    summary = run.summarize(tmp_path)
    assert summary["criterion_met"] is None
    assert any("manifest" in item for item in summary["no_verdict"])


def test_unbound_records_with_manifest_get_a_verdict_and_say_what_is_unverified(
    run: ModuleType, tmp_path: Path
) -> None:
    _write(tmp_path, _train(run, bound=False), _evaluations(run, bound=False))
    _manifest(tmp_path)
    summary = run.summarize(tmp_path)
    assert summary["criterion_met"] is True
    unverified = " ".join(summary["bindings"]["not_verifiable"])
    assert "rows' hash" in unverified and "snapshot files" in unverified


def test_a_record_changed_after_the_manifest_gets_no_verdict(
    run: ModuleType, tmp_path: Path
) -> None:
    _write(tmp_path, _train(run, bound=False), _evaluations(run, bound=False))
    _manifest(tmp_path)
    path = tmp_path / "records" / "eval-step-00020.json"
    record = json.loads(path.read_text())
    record["truncated_nelbo"] = 3.0
    path.write_text(json.dumps(record))
    summary = run.summarize(tmp_path)
    assert summary["criterion_met"] is None
    assert any("changed" in item for item in summary["no_verdict"])


def test_manifest_is_not_replaced(run: ModuleType, tmp_path: Path) -> None:
    _write(tmp_path, _train(run, bound=False), _evaluations(run, bound=False))
    (tmp_path / "manifest.json").write_text("{}")
    with pytest.raises(SystemExit):
        run.write_manifest(tmp_path)


def test_non_finite_losses_are_recorded_and_fail_the_criterion(
    run: ModuleType, tmp_path: Path
) -> None:
    safe, flagged = run.json_safe_losses([1.0, math.nan, math.inf, -math.inf, 2.0])
    assert safe == [1.0, None, None, None, 2.0]
    assert flagged == [1, 2, 3]
    json.dumps(safe, allow_nan=False)
    train = _train(run)
    train["micro_losses"][5] = None
    train["all_micro_losses_finite"] = False
    train["non_finite_micro_losses"] = [5]
    train["steps"][0]["loss"] = None
    _write(tmp_path, train, _evaluations(run))
    summary = run.summarize(tmp_path)
    assert summary["training"]["all_finite"] is False
    assert summary["training"]["met"] is False
    assert summary["criterion_met"] is False
