"""Collect the records of the validation-training runs into one JSON file and
apply the rules fixed before the runs (docs/results/validation-training.md).

    uv run python experiments/validation_training/summarize.py

Reads ``outputs/validation_training/<run>/record.json`` for the runs below
and writes ``docs/results/validation-training.json``: each run's record and
the verdicts.
"""

import json
import math
from typing import Any

from common import ROOT

OUT = ROOT / "outputs" / "validation_training"
RESULT = ROOT / "docs" / "results" / "validation-training.json"

# Fixed before the runs: the earlier implementation's C1 P' runs (seeds 0 and
# 1), mean over validation seeds 0-4 of the EMA weights' diffusion_loss_bits.
EARLIER = {"seed 0": 1.86718, "seed 1": 1.86695}
TARGET = round((EARLIER["seed 0"] + EARLIER["seed 1"]) / 2, 5)
TOLERANCE = 0.03
BF16_TOLERANCE = 0.15


def _without_nan(value: Any) -> Any:
    """Records written before standard errors of one value became ``null``
    hold NaN there; JSON has no NaN, so it is written as ``null``."""
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {k: _without_nan(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_without_nan(v) for v in value]
    return value


def load(name: str) -> dict[str, Any] | None:
    path = OUT / name / "record.json"
    return _without_nan(json.loads(path.read_text())) if path.exists() else None


def finite_history(record: dict[str, Any]) -> bool:
    rows = record["train_history"]
    values = [v for row in rows for k, v in row.items() if k != "step"]
    values += [v for row in record.get("validation_history", []) for v in row.values()]
    return all(math.isfinite(v) for v in values)


def main_verdict(record: dict[str, Any]) -> dict[str, Any]:
    value = record["final_evaluation"]["ema_diffusion_loss_bits"]["mean"]
    return {
        "value": value,
        "target": TARGET,
        "tolerance": TOLERANCE,
        "difference": value - TARGET,
        "agrees": abs(value - TARGET) <= TOLERANCE,
        "global_step": record["global_step"],
    }


def main() -> None:
    summary: dict[str, Any] = {
        "rules": {
            "earlier_runs": EARLIER,
            "target": TARGET,
            "tolerance": TOLERANCE,
            "bf16_tolerance": BF16_TOLERANCE,
        },
        "runs": {},
        "verdicts": {},
    }
    for name in ("lightning", "trainer"):
        record = load(name)
        if record is None:
            continue
        summary["runs"][name] = record
        if record["global_step"] == record["config"]["max_steps"] == 8000:
            summary["verdicts"][name] = main_verdict(record) | {
                "finite": finite_history(record)
            }
    uninterrupted, first, resumed = (
        load("resume_uninterrupted"),
        load("resume_first"),
        load("resume_resumed"),
    )
    if uninterrupted and first and resumed:
        for name, record in (
            ("resume_uninterrupted", uninterrupted),
            ("resume_first", first),
            ("resume_resumed", resumed),
        ):
            summary["runs"][name] = record
        a, b = uninterrupted["final_weights_sha256"], resumed["final_weights_sha256"]
        summary["verdicts"]["resume"] = {
            "steps": [first["global_step"], resumed["global_step"]],
            "training_weights_equal": a["training"] == b["training"],
            "ema_weights_equal": a["ema"] == b["ema"],
        }
    bf16, fp32 = load("bf16_true"), load("float32")
    if bf16 and fp32:
        summary["runs"]["bf16_true"] = bf16
        summary["runs"]["float32"] = fp32
        x = bf16["final_evaluation"]["training"]["0"]["val/diffusion_loss_bits"]
        y = fp32["final_evaluation"]["training"]["0"]["val/diffusion_loss_bits"]
        summary["verdicts"]["bf16"] = {
            "steps": bf16["global_step"],
            "bf16_true": x,
            "float32": y,
            "difference": x - y,
            "finite": finite_history(bf16) and finite_history(fp32),
            "comparable": abs(x - y) <= BF16_TOLERANCE,
        }
    RESULT.write_text(json.dumps(summary, indent=1, allow_nan=False) + "\n")
    print(json.dumps(summary["verdicts"], indent=1))


if __name__ == "__main__":
    main()
