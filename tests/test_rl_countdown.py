"""The training prompt, the reward, the rule and the judgement of
experiments/rl_countdown/ on literal values, and the settings of its
config.json. CPU only; nothing published is read."""

import importlib.util
import json
import math
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch

EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "rl_countdown"
NUMBERS, TARGET = [45, 2, 15], 60


@pytest.fixture(scope="module")
def run() -> Any:
    spec = importlib.util.spec_from_file_location(
        "rl_countdown_run", EXPERIMENT / "run.py"
    )
    assert spec is not None and spec.loader is not None
    module: ModuleType = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_question_is_the_published_text(run: Any) -> None:
    assert run.tasks.question(NUMBERS, TARGET) == (
        "\nRespond in the following format:\n<reasoning>\n...\n</reasoning>\n"
        "<answer>\n...\n</answer>\n"
        "\nUsing only the numbers [45, 2, 15], create an arithmetic expression that "
        "evaluates to exactly 60. You must use all numbers from the list, and each "
        "number must be used exactly once. You may use the operations +, -, *, and / "
        "as needed. After reasoning, provide only your final expression inside "
        "<answer></answer> tags without including an equals sign or the target "
        "number. For example, if the numbers are [2, 3, 4] and the target is 5, a "
        "valid answer is: <answer>\n2*4-3\n</answer>"
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("<answer>\n45 + 15 * 2 / 2\n</answer>", 0.1),
        ("<answer>\n2 * 15 + 45\n</answer>", 0.1),
        ("<answer>\n(45 - 15) * 2\n</answer>", 1.0),
        ("<answer>(45 - 15) * 2 = 60</answer>", 0.1),
        ("<answer>\n45 + 15\n</answer>", 0.1),
        ("<answer>no idea</answer>", 0.1),
        ("<answer></answer>", 0.1),
        ("<answer>1</answer> <answer>(45-15)*2</answer>", 1.0),
        ("<answer>(45-15)*2</answer> <answer>1</answer>", 0.1),
        ("(45 - 15) * 2", 0.0),
        ("<answer>(45 - 15) * 2", 0.0),
        ("\\boxed{(45 - 15) * 2}", 0.0),
        ("", 0.0),
    ],
)
def test_the_reward(run: Any, text: str, expected: float) -> None:
    assert run.tasks.reward(text, NUMBERS, TARGET) == expected


def test_a_problem_is_the_same_in_any_order_of_its_numbers(run: Any) -> None:
    keys = run.tasks.test_keys([{"input": "30,100,93", "output": "23"}])
    assert run.tasks.problem_key([93, 30, 100], 23) in keys
    assert run.tasks.problem_key([93, 30, 100], 24) not in keys
    assert run.tasks.problem_key([93, 30, 30], 23) not in keys


def test_a_file_with_another_hash_is_refused(run: Any, tmp_path: Path) -> None:
    path = tmp_path / "data.jsonl"
    path.write_text("{}\n")
    with pytest.raises(ValueError, match=r"data\.jsonl is not the registered file"):
        run.checked(path, run.CONFIG["test"]["sha256"])


def test_the_completions_are_recorded_with_their_rewards(
    run: Any, tmp_path: Path
) -> None:
    path = tmp_path / "completions.jsonl"
    reward = run.recorded_reward(path)
    texts = ["<answer>(45-15)*2</answer>", "nothing"]
    given = {
        "prompts": [[], []],
        "completions": [[{"role": "assistant", "content": t}] for t in texts],
        "completion_ids": [[1, 2, 3], [4]],
        "numbers": [NUMBERS, NUMBERS],
        "target": [TARGET, TARGET],
    }
    assert reward(**given) == [1.0, 0.0]
    assert reward.__name__ == "countdown"
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(r["text"], r["reward"], r["tokens"]) for r in records] == [
        (texts[0], 1.0, 3),
        (texts[1], 0.0, 1),
    ]


def test_the_pilot_problems_are_solvable(run: Any) -> None:
    for row in run.tasks.PILOT_ROWS:
        a, b, c = (int(n) for n in row["input"].split(","))
        text = f"<answer>{a} * {b} + {c}</answer>"
        assert run.tasks.reward(text, [a, b, c], int(row["output"])) == 1.0


def test_the_hash_of_the_rows_depends_on_their_order(run: Any) -> None:
    rows = {"nums": [[1, 2, 3], [4, 5, 6]], "target": [6, 15]}
    turned = {name: values[::-1] for name, values in rows.items()}
    assert run.tasks.rows_sha256(rows) == run.tasks.rows_sha256(dict(rows))
    assert run.tasks.rows_sha256(rows) != run.tasks.rows_sha256(turned)


def test_a_layer_of_another_origin_is_refused(run: Any) -> None:
    model = torch.nn.Sequential(torch.nn.Linear(2, 2), torch.nn.SiLU())
    run.require_own_layers(model)

    def forward(x: torch.Tensor) -> torch.Tensor:
        return x

    forward.__module__ = "hub_kernel.layers"
    model[1].forward = forward
    with pytest.raises(ValueError, match="layer 1 is computed by hub_kernel"):
        run.require_own_layers(model)


# --- the rule ---------------------------------------------------------------------


def _scores(both: int, adapter: int, base: int) -> tuple[list[float], list[float]]:
    """256 problems: those that both models solve, only the adapter, only the
    base, and neither."""
    neither = 256 - both - adapter - base
    return (
        [1.0] * (both + adapter) + [0.0] * (base + neither),
        [1.0] * both + [0.0] * adapter + [1.0] * base + [0.0] * neither,
    )


@pytest.mark.parametrize(
    ("adapter", "base", "outcome"),
    [
        (60, 10, "improves"),
        (10, 60, "worse"),
        (30, 30, "no difference shown"),
        (0, 0, "no difference shown"),
        # With 40 problems solved by one model only, the gain must be above
        # about 1.96 * sqrt(40) = 12.4 problems (less the square of the mean).
        (26, 14, "no difference shown"),
        (27, 13, "improves"),
    ],
)
def test_the_outcome_of_a_length(
    run: Any, adapter: int, base: int, outcome: str
) -> None:
    given = run.rule.cell(*_scores(20, adapter, base), run.RULE)
    assert given["outcome"] == outcome
    assert (given["only_adapter_correct"], given["only_base_correct"]) == (
        adapter,
        base,
    )
    mean = (adapter - base) / 256
    variance = ((adapter + base) - 256 * mean**2) / 255
    assert given["gain"] == pytest.approx(100 * mean)
    assert given["margin"] == pytest.approx(196 * math.sqrt(variance / 256))
    assert given["base"] == pytest.approx(100 * (20 + base) / 256)
    assert given["adapter"] == pytest.approx(100 * (20 + adapter) / 256)


def test_the_rule_refuses_other_scores(run: Any) -> None:
    good, _ = _scores(1, 1, 1)
    with pytest.raises(ValueError, match="number of problems"):
        run.rule.cell(good[1:], good[1:], run.RULE)
    with pytest.raises(ValueError, match="neither 0 nor 1"):
        run.rule.cell([math.nan, *good[1:]], good, run.RULE)


def test_only_the_primary_length_enters_the_verdict(run: Any) -> None:
    cells = {n: {"outcome": "improves"} for n in (128, 256, 512)}
    assert run.rule.verdict(cells, run.RULE) == "improves"
    cells[256] = {"outcome": "no difference shown"}
    assert run.rule.verdict(cells, run.RULE) == "no difference shown"
    del cells[512]
    with pytest.raises(ValueError, match="lengths"):
        run.rule.verdict(cells, run.RULE)


# --- the judgement ----------------------------------------------------------------


@pytest.fixture
def records(run: Any, tmp_path: Path) -> Path:
    """The records of a whole run in which the adapter solves 50 problems more
    at 256 positions, and as many as the base model at the other lengths."""
    header = {
        "pilot": False,
        "commit": "c",
        "config_sha256": run.sha256(EXPERIMENT / "config.json"),
        "environment": {"gpu": "g"},
    }
    training = tmp_path / "training"
    run.write(
        training / "attempt-1.json",
        {**header, "resumed_from": None, "ended": "complete"},
    )
    run.write(
        training / "training.json", {**header, "steps": 1008, "adapter": {"f": "h"}}
    )
    for length in (128, 256, 512):
        pair = _scores(50, 50 if length == 256 else 0, 0)
        for model, scores in zip(("adapter", "base"), pair, strict=True):
            run.write(
                tmp_path / f"{model}-{length}.json",
                {
                    **header,
                    "model": model,
                    "length": length,
                    "adapter": {"f": "h"} if model == "adapter" else None,
                    "problems": ["p"],
                    "per_example": [{"correct": score} for score in scores],
                },
            )
    return tmp_path


def test_the_judgement_of_a_run(run: Any, records: Path) -> None:
    result = run.judgement(records)
    assert result["verdict"] == "improves"
    assert {n: c["outcome"] for n, c in result["cells"].items()} == {
        128: "no difference shown",
        256: "improves",
        512: "no difference shown",
    }
    assert (result["attempts"], result["commit"]) == (1, "c")


@pytest.mark.parametrize(
    ("name", "change", "message"),
    [
        ("training/training.json", {"steps": 996}, "number of steps"),
        ("training/training.json", {"pilot": True}, "one commit"),
        ("training/attempt-1.json", {"commit": "d"}, "one commit"),
        ("base-128.json", {"config_sha256": "x"}, "one commit"),
        ("base-512.json", {"environment": {"gpu": "h"}}, "one commit"),
        ("adapter-256.json", {"adapter": {"f": "other"}}, "not what its name says"),
        ("base-256.json", {"length": 128}, "not what its name says"),
        ("base-256.json", {"problems": ["q"]}, "same problems"),
    ],
)
def test_records_that_do_not_fit_are_refused(
    run: Any, records: Path, name: str, change: dict[str, Any], message: str
) -> None:
    run.write(records / name, {**run.read(records / name), **change}, new=False)
    with pytest.raises(ValueError, match=message):
        run.judgement(records)


def test_a_loss_that_is_not_finite_is_the_verdict(run: Any, records: Path) -> None:
    path = records / "training" / "attempt-1.json"
    run.write(path, {**run.read(path), "ended": run.NOT_FINITE}, new=False)
    assert run.judgement(records)["verdict"] == "training failed"


# --- the settings -----------------------------------------------------------------


def test_another_allocator_or_library_version_is_refused(
    run: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    name, value = "PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"
    monkeypatch.delenv("PYTORCH_ALLOC_CONF", raising=False)
    monkeypatch.delenv(name, raising=False)
    with pytest.raises(SystemExit, match="allocator"):
        run.provenance(pilot=True)
    monkeypatch.setenv(name, value)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "g")
    versions = {"torch": "0"}
    monkeypatch.setattr(run.importlib.metadata, "version", lambda name: versions[name])
    monkeypatch.setitem(run.CONFIG, "versions", {"torch": "0"})
    environment = run.provenance(pilot=True)["environment"]
    assert environment == {
        "torch": "0",
        name: value,
        "cuda": torch.version.cuda,
        "gpu": "g",
    }
    versions["torch"] = "1"
    with pytest.raises(SystemExit, match="library versions"):
        run.provenance(pilot=True)
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", value)
    with pytest.raises(SystemExit, match="allocator"):
        run.provenance(pilot=True)


def test_the_settings_are_those_of_the_readme(run: Any) -> None:
    """The values read in wd1's and d1's configurations."""
    config = run.CONFIG
    assert config["lora"] == {
        "r": 128,
        "lora_alpha": 64,
        "lora_dropout": 0.05,
        "target_modules": ["q_proj", "k_proj", "v_proj", "up_proj"],
    }
    assert config["sampler"] == {
        "num_steps": 128,
        "block_length": 32,
        "temperature": 0.9,
        "remasking": "low_confidence",
        "cfg_scale": 0.0,
    }
    assert config["arguments"] == {
        "max_completion_length": 256,
        "num_generations": 6,
        "per_device_train_batch_size": 6,
        "gradient_accumulation_steps": 8,
        "learning_rate": 3e-6,
        "lr_scheduler_type": "constant_with_warmup",
        "warmup_steps": 0.0001,
        "adam_beta1": 0.9,
        "adam_beta2": 0.99,
        "weight_decay": 0.1,
        "max_grad_norm": 0.2,
        "bf16": True,
        "seed": 42,
        "logging_steps": 1,
    }
    assert config["training"] == {
        "algorithm": "wd1",
        "settings": {"prompt_mask_prob": 0.15},
        "updates_per_rollout": 12,
        "rollouts": 84,
        "save_rollouts": 4,
    }
    assert config["rule"] == {
        "z": 1.96,
        "num_examples": 256,
        "primary_length": 256,
        "secondary_lengths": [128, 512],
    }
    assert config["base"]["use_kernels"] is False
    assert config["allocator"] == {
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"
    }
    readme = (EXPERIMENT / "README.md").read_text(encoding="utf-8")
    for key in ("revision", "sha256", "rows_sha256"):
        assert config["data"][key] in readme
    assert config["test"]["sha256"] in readme
    for version in config["versions"].values():
        assert version in readme
