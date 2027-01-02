"""The training prompt and the reward of experiments/rl_countdown/ on literal
values, and the settings of its config.json. CPU only; nothing published is
read."""

import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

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
        "gradient_accumulation_steps": 2,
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
    updates = {k: v["updates_per_rollout"] for k, v in config["algorithms"].items()}
    assert updates == {"wd1": 12, "d1": 8}
    readme = (EXPERIMENT / "README.md").read_text(encoding="utf-8")
    for key in ("revision", "sha256"):
        assert config["data"][key] in readme
    assert config["test"]["sha256"] in readme
