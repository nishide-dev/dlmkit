"""wd1 (or d1) on Countdown with LLaDA-8B-Instruct and a LoRA adapter, by
DLMKit's ``DiffusionRLTrainer``, and the evaluation of the base model and of a
trained adapter. README.md states the setup and where it differs from wd1's.

Run from the repository root, on one GPU:

    export HF_HUB_OFFLINE=1
    RUN="uv run --locked --all-extras python experiments/rl_countdown/run.py"
    $RUN train --rollouts 3 --base <dir> --data <file> --test <file> \\
        --output outputs/rl_countdown/<name>
    $RUN evaluate --length 256 --base <dir> --test <file> \\
        [--adapter <dir>] --output outputs/rl_countdown/<name>.json

``--base`` is a local copy of the base model, ``--data`` the training problems
and ``--test`` d1's test file, as config.json names them. The two data files
are checked against their SHA-256; nothing is downloaded and no publisher's
code is run or imported. ``train`` writes its checkpoints, the last adapter
(``adapter/``), every completion with its reward (``completions.jsonl``) and
what was logged (``log.json``); ``--resume`` continues from a checkpoint.
"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from types import ModuleType
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RECORDS = ROOT / "outputs" / "rl_countdown"
CONFIG = json.loads((HERE / "config.json").read_text())


def _load(name: str) -> ModuleType:
    """A module beside this file (the experiments are not a package)."""
    spec = importlib.util.spec_from_file_location(
        f"rl_countdown_{name}", HERE / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


tasks = _load("tasks")


def checked(path: Path, expected: str) -> Path:
    """The path, once the file has its registered SHA-256."""
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != expected:
            raise ValueError(f"{path.name} is not the registered file")
    return path


def load_base(directory: Path) -> Any:
    from dlmkit.models import LLaDAModelLM

    loader: Any = LLaDAModelLM
    return loader.from_pretrained(
        directory, dtype=getattr(torch, CONFIG["base"]["dtype"]), local_files_only=True
    )


def load_tokenizer(directory: Path) -> Any:
    from transformers import PreTrainedTokenizerFast

    return PreTrainedTokenizerFast.from_pretrained(str(directory))


def recorded_reward(path: Path) -> Any:
    """The reward function, which also appends each completion to ``path``."""

    def countdown(
        *,
        completions: list[Any],
        completion_ids: list[list[int]],
        numbers: list[list[int]],
        target: list[int],
        **columns: Any,
    ) -> list[float]:
        del columns
        rewards = []
        with path.open("a", encoding="utf-8") as file:
            for message, ids, nums, value in zip(
                completions, completion_ids, numbers, target, strict=True
            ):
                text = message[0]["content"]
                rewards.append(tasks.reward(text, nums, value))
                record = {
                    "numbers": nums,
                    "target": value,
                    "reward": rewards[-1],
                    "tokens": len(ids),
                    "text": text,
                }
                file.write(json.dumps(record) + "\n")
        return rewards

    return countdown


def build_trainer(
    network: Any,
    tokenizer: Any,
    dataset: Any,
    *,
    algorithm: str,
    rollouts: int,
    save_rollouts: int,
    output: Path,
    **overrides: Any,
) -> Any:
    """The trainer of ``rollouts`` rollouts that saves a checkpoint every
    ``save_rollouts``. ``overrides`` replace arguments of config.json."""
    from peft import LoraConfig, get_peft_model

    from dlmkit.methods import llada_method
    from dlmkit.rl import WD1, DiffuGRPO
    from dlmkit.samplers import LLaDASampler
    from dlmkit.training import DiffusionRLArguments, DiffusionRLTrainer

    chosen = CONFIG["algorithms"][algorithm]
    updates = chosen["updates_per_rollout"]
    arguments: dict[str, Any] = {**CONFIG["arguments"], **overrides}
    # The adapter's first weights are drawn from torch's default generator.
    torch.manual_seed(arguments["seed"])
    model = get_peft_model(network, LoraConfig(**CONFIG["lora"]))
    return DiffusionRLTrainer(
        model,
        llada_method(mask_token_id=network.config.mask_token_id),
        {"wd1": WD1, "d1": DiffuGRPO}[algorithm](**chosen["settings"]),
        DiffusionRLArguments(
            output_dir=str(output),
            max_steps=rollouts * updates,
            save_steps=save_rollouts * updates,
            updates_per_rollout=updates,
            report_to=[],
            **arguments,
        ),
        sampler=LLaDASampler(**CONFIG["sampler"]),
        reward_funcs=recorded_reward(output / "completions.jsonl"),
        train_dataset=dataset,
        processing_class=tokenizer,
    )


def load_prompts(data: Path, test: Path) -> tuple[Any, dict[str, int]]:
    """The training prompts and the row counts of their selection."""
    files = CONFIG["data"]
    excluded = tasks.test_keys(
        tasks.read_test_rows(checked(test, CONFIG["test"]["sha256"]))
    )
    rows, counts = tasks.training_rows(
        checked(data, files["sha256"]),
        count_of_numbers=files["count_of_numbers"],
        shuffle_seed=files["shuffle_seed"],
        held_out=files["held_out"],
        excluded=excluded,
    )
    return tasks.prompts(rows), counts


def train(arguments: argparse.Namespace) -> None:
    arguments.output.mkdir(parents=True, exist_ok=arguments.resume is not None)
    dataset, counts = load_prompts(arguments.data, arguments.test)
    trainer = build_trainer(
        load_base(arguments.base),
        load_tokenizer(arguments.base),
        dataset,
        algorithm=arguments.algorithm,
        rollouts=arguments.rollouts,
        save_rollouts=arguments.save_rollouts,
        output=arguments.output,
    )
    trainer.train(
        resume_from_checkpoint=None
        if arguments.resume is None
        else str(arguments.resume)
    )
    trainer.save_model(str(arguments.output / "adapter"))
    record = {"rows": counts, "log": trainer.state.log_history}
    (arguments.output / "log.json").write_text(json.dumps(record, indent=1) + "\n")


def evaluate(arguments: argparse.Namespace) -> None:
    """``CountdownPrompted`` (d1's evaluation prompt) on the test problems."""
    from dlmkit.evaluation import CountdownPrompted
    from dlmkit.evaluation import evaluate as run_evaluation
    from dlmkit.samplers import LLaDASampler

    settings = CONFIG["evaluation"]
    rows = tasks.read_test_rows(checked(arguments.test, CONFIG["test"]["sha256"]))
    tokenizer = load_tokenizer(arguments.base)
    task = CountdownPrompted.from_rows(
        rows,
        tokenizer=tokenizer,
        gen_length=arguments.length,
        limit=arguments.limit,
    )
    device = torch.device("cuda")
    model = load_base(arguments.base)
    if arguments.adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(arguments.adapter))
    model.to(device).eval()
    with torch.autocast(device.type, dtype=getattr(torch, settings["autocast"])):
        result = run_evaluation(
            model,
            task,
            sampler=LLaDASampler(arguments.length // 2, **settings["sampler"]),
            generator=torch.Generator(device).manual_seed(settings["seed"]),
            batch_size=settings["batch_size"],
            pad_token_id=tokenizer.pad_token_id,
            keep_tokens=True,
        )
    assert result.tokens is not None
    record = {
        "length": arguments.length,
        "adapter": arguments.adapter is not None,
        "metrics": result.metrics,
        "per_example": result.per_example,
        "answers": [task.answer_text(torch.tensor(row)) for row in result.tokens],
    }
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    with arguments.output.open("x") as file:
        file.write(json.dumps(record, indent=1) + "\n")


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(description=__doc__)
    commands = top.add_subparsers(dest="command", required=True)
    one = commands.add_parser("train")
    one.add_argument("--algorithm", choices=sorted(CONFIG["algorithms"]), default="wd1")
    one.add_argument("--rollouts", type=int, required=True)
    one.add_argument("--save-rollouts", type=int, default=1)
    one.add_argument("--data", type=Path, required=True)
    one.add_argument("--resume", type=Path)
    one.add_argument("--output", type=Path, default=RECORDS / "train")
    two = commands.add_parser("evaluate")
    two.add_argument("--length", type=int, choices=(128, 256, 512), required=True)
    two.add_argument("--adapter", type=Path)
    two.add_argument("--limit", type=int)
    two.add_argument("--output", type=Path, default=RECORDS / "evaluation.json")
    for each in (one, two):
        each.add_argument("--base", type=Path, required=True)
        each.add_argument("--test", type=Path, required=True)
    return top


def main() -> None:
    arguments = parser().parse_args()
    {"train": train, "evaluate": evaluate}[arguments.command](arguments)


if __name__ == "__main__":
    main()
