"""wd1 on Countdown with LLaDA-8B-Instruct and a LoRA adapter, by DLMKit's
``DiffusionRLTrainer``, and the comparison of the trained adapter with the
base model, by the rule of rule.py. README.md registers what is done.

Run from the repository root, on one GPU:

    export HF_HUB_OFFLINE=1
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    RUN="uv run --locked --all-extras python experiments/rl_countdown/run.py"
    $RUN train --base <dir> --data <file> --test <file>
    $RUN evaluate --model adapter --length 256 --base <dir> --test <file>
    $RUN judge

``--base`` is a local copy of the base model, ``--data`` the training problems
and ``--test`` d1's test file, as config.json names them. Every file is checked
against its registered SHA-256; nothing is downloaded and no publisher's code
is run or imported. ``train`` and ``evaluate`` refuse a tree with changes or
untracked files, and other library versions or another setting of torch's
memory allocator than the registered ones, and never replace a record. The same
``train`` command continues a run that stopped, from its last complete
checkpoint. ``--pilot`` runs something short outside the registered run, for a
check of the pipeline, and writes it apart. The records hold no path, host name
or timing.
"""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import subprocess
from collections.abc import Callable, Mapping
from pathlib import Path
from types import ModuleType
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RECORDS = ROOT / "outputs" / "rl_countdown"
CONFIG = json.loads((HERE / "config.json").read_text())
RULE = CONFIG["rule"]
LENGTHS = sorted([RULE["primary_length"], *RULE["secondary_lengths"]])
MODELS = ("base", "adapter")
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
NOT_FINITE = "the loss was not finite"


def _load(name: str) -> ModuleType:
    """A module beside this file (the experiments are not a package)."""
    spec = importlib.util.spec_from_file_location(
        f"rl_countdown_{name}", HERE / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rule = _load("rule")
tasks = _load("tasks")


# --- files and records ------------------------------------------------------


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def checked(path: Path, expected: str) -> Path:
    """The path, once the file has its registered SHA-256."""
    if sha256(path) != expected:
        raise ValueError(f"{path.name} is not the registered file")
    return path


def write(path: Path, record: Mapping[str, Any], *, new: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x" if new else "w", encoding="utf-8") as file:
        file.write(json.dumps(record, indent=1) + "\n")


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _git(*arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def provenance(*, pilot: bool) -> dict[str, Any]:
    """What a record states of the code and the environment, once the library
    versions and the allocator's setting are the registered ones and, outside
    a pilot, the tree is clean."""
    allocator = {name: os.environ.get(name) for name in CONFIG["allocator"]}
    # The newer name of the same variable.
    if allocator != CONFIG["allocator"] or "PYTORCH_ALLOC_CONF" in os.environ:
        raise SystemExit(f"set only the registered allocator: {CONFIG['allocator']}")
    versions = {name: importlib.metadata.version(name) for name in CONFIG["versions"]}
    if versions != CONFIG["versions"]:
        raise SystemExit(
            f"the library versions are not the registered ones: {versions}"
        )
    if not pilot and _git("status", "--porcelain"):
        raise SystemExit("the tree has changes or untracked files")
    return {
        "pilot": pilot,
        "commit": _git("rev-parse", "HEAD"),
        "config_sha256": sha256(HERE / "config.json"),
        "environment": {
            **versions,
            **allocator,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(),
        },
    }


# --- the model --------------------------------------------------------------


def load_base(directory: Path) -> Any:
    """The base network with transformers' Hub kernels turned off."""
    from dlmkit.models import LLaDAModelLM

    registered = CONFIG["base"]
    for name, expected in registered["files"].items():
        checked(directory / name, expected)
    loader: Any = LLaDAModelLM
    network, loading = loader.from_pretrained(
        directory,
        dtype=getattr(torch, registered["dtype"]),
        use_kernels=registered["use_kernels"],
        local_files_only=True,
        output_loading_info=True,
    )
    if any(loading.values()):
        raise ValueError(f"the checkpoint does not fit the network: {loading}")
    return network


def load_tokenizer(directory: Path) -> Any:
    from transformers import PreTrainedTokenizerFast

    return PreTrainedTokenizerFast.from_pretrained(str(directory))


def require_own_layers(model: torch.nn.Module) -> None:
    """Refuse a model of which a layer's ``forward`` is not that of an
    installed library or DLMKit, as after a replacement by a Hub kernel."""
    known = ("torch", "transformers", "peft", "accelerate", "dlmkit")
    for name, module in model.named_modules():
        forward: Any = module.forward
        origin = str(getattr(forward, "__module__", None))
        if origin.split(".")[0] not in known:
            raise ValueError(f"the layer {name} is computed by {origin}")


# --- training ---------------------------------------------------------------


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
    rollouts: int,
    save_rollouts: int,
    output: Path,
    completions: Path,
    **overrides: Any,
) -> Any:
    """The trainer of ``rollouts`` rollouts that saves a checkpoint every
    ``save_rollouts``. ``overrides`` replace arguments of config.json."""
    from peft import LoraConfig, get_peft_model
    from transformers import TrainerCallback

    from dlmkit.methods import llada_method
    from dlmkit.rl import WD1
    from dlmkit.samplers import LLaDASampler
    from dlmkit.training import DiffusionRLArguments, DiffusionRLTrainer

    class OwnLayers(TrainerCallback):
        def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            require_own_layers(kwargs["model"])

    updates = CONFIG["training"]["updates_per_rollout"]
    arguments: dict[str, Any] = {**CONFIG["arguments"], **overrides}
    # The adapter's first weights are drawn from torch's default generator.
    torch.manual_seed(arguments["seed"])
    model = get_peft_model(network, LoraConfig(**CONFIG["lora"]))
    return DiffusionRLTrainer(
        model,
        llada_method(mask_token_id=network.config.mask_token_id),
        WD1(**CONFIG["training"]["settings"]),
        DiffusionRLArguments(
            output_dir=str(output),
            max_steps=rollouts * updates,
            save_steps=save_rollouts * updates,
            updates_per_rollout=updates,
            report_to=[],
            **arguments,
        ),
        sampler=LLaDASampler(**CONFIG["sampler"]),
        reward_funcs=recorded_reward(completions),
        train_dataset=dataset,
        processing_class=tokenizer,
        callbacks=[OwnLayers()],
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
    if tasks.rows_sha256(rows) != files["rows_sha256"]:
        raise ValueError("the training problems are not the registered ones")
    return tasks.prompts(rows), counts


def last_checkpoint(directory: Path) -> Path | None:
    """The complete checkpoint with the most steps. The trainer writes
    ``trainer_state.json`` last, so one without it was not finished."""
    complete = [p.parent for p in directory.glob("checkpoint-*/trainer_state.json")]
    return max(complete, key=lambda p: int(p.name.split("-")[1]), default=None)


def attempt(
    directory: Path, build: Callable[[Path], Any], header: Mapping[str, Any]
) -> None:
    """Start the training in ``directory``, or continue it from its last
    complete checkpoint. ``build`` makes the trainer that records its
    completions in a given file. Each start is an ``attempt-<n>.json``, which
    states where it began and how it ended (null if the process was killed);
    ``training.json`` is written at the end of the whole run."""
    if (directory / "training.json").exists():
        raise SystemExit("the training is complete")
    before = [read(path) for path in attempts(directory)]
    if any(each["ended"] == NOT_FINITE for each in before):
        raise SystemExit(f"the training failed: {NOT_FINITE}")
    for each in before:
        if {name: each[name] for name in header} != dict(header):
            raise SystemExit("an earlier attempt had another commit or environment")
    resumed = last_checkpoint(directory)
    path = directory / f"attempt-{len(before) + 1}.json"
    record = {
        **header,
        "resumed_from": None if resumed is None else resumed.name,
        "ended": None,
    }
    write(path, record)
    try:
        trainer = build(directory / f"completions-{len(before) + 1}.jsonl")
        trainer.train(resume_from_checkpoint=None if resumed is None else str(resumed))
        steps = trainer.state.global_step
        if steps != trainer.args.max_steps:
            raise RuntimeError(f"the training ended after {steps} steps")
        adapter = directory / f"checkpoint-{steps}"
        result = {
            **header,
            "steps": steps,
            "attempts": len(before) + 1,
            "adapter": {name: sha256(adapter / name) for name in ADAPTER_FILES},
            "log": trainer.state.log_history,
        }
    except BaseException as error:
        ended = NOT_FINITE if isinstance(error, FloatingPointError) else None
        write(path, {**record, "ended": ended or type(error).__name__}, new=False)
        raise
    write(path, {**record, "ended": "complete"}, new=False)
    write(directory / "training.json", result)


def attempts(directory: Path) -> list[Path]:
    found = len(list(directory.glob("attempt-*.json")))
    return [directory / f"attempt-{i + 1}.json" for i in range(found)]


def train(arguments: argparse.Namespace) -> None:
    header = provenance(pilot=arguments.pilot is not None)
    dataset, counts = load_prompts(arguments.data, arguments.test)
    registered = CONFIG["training"]
    rollouts, save_rollouts = registered["rollouts"], registered["save_rollouts"]
    overrides = {}
    directory = arguments.records / "training"
    if arguments.pilot is not None:
        # Another seed: another order of the problems, other completions.
        rollouts = save_rollouts = arguments.pilot
        overrides = {"seed": CONFIG["arguments"]["seed"] + 1}
        directory = arguments.records / "pilot" / "training"

    def build(completions: Path) -> Any:
        return build_trainer(
            load_base(arguments.base),
            load_tokenizer(arguments.base),
            dataset,
            rollouts=rollouts,
            save_rollouts=save_rollouts,
            output=directory,
            completions=completions,
            **overrides,
        )

    attempt(directory, build, {**header, "rows": counts})


# --- evaluation -------------------------------------------------------------


def record_path(directory: Path, model: str, length: int) -> Path:
    return directory / f"{model}-{length}.json"


def trained_adapter(directory: Path) -> tuple[Path, dict[str, str]]:
    """The adapter of the last step, once its files are those that the end of
    the training recorded, and their SHA-256."""
    record = read(directory / "training.json")
    adapter = directory / f"checkpoint-{record['steps']}"
    for name, expected in record["adapter"].items():
        checked(adapter / name, expected)
    return adapter, record["adapter"]


def evaluate(arguments: argparse.Namespace) -> None:
    """``CountdownPrompted`` (d1's evaluation prompt) on the test problems."""
    from dlmkit.evaluation import CountdownPrompted
    from dlmkit.evaluation import evaluate as run_evaluation
    from dlmkit.samplers import LLaDASampler

    header = provenance(pilot=arguments.pilot)
    records = arguments.records / "pilot" if arguments.pilot else arguments.records
    path = record_path(records, arguments.model, arguments.length)
    if path.exists():
        raise SystemExit(f"{path.name} exists")
    settings = CONFIG["evaluation"]
    rows = tasks.PILOT_ROWS
    if not arguments.pilot:
        rows = tasks.read_test_rows(checked(arguments.test, CONFIG["test"]["sha256"]))
    tokenizer = load_tokenizer(arguments.base)
    task = CountdownPrompted.from_rows(
        rows, tokenizer=tokenizer, gen_length=arguments.length
    )
    device = torch.device("cuda")
    model = load_base(arguments.base)
    adapter = None
    if arguments.model == "adapter":
        from peft import PeftModel

        directory, adapter = trained_adapter(records / "training")
        model = PeftModel.from_pretrained(model, str(directory))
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
    require_own_layers(model)
    assert result.tokens is not None
    write(
        path,
        {
            **header,
            "model": arguments.model,
            "length": arguments.length,
            "adapter": adapter,
            "problems": rows,
            "metrics": result.metrics,
            "per_example": result.per_example,
            "answers": [task.answer_text(torch.tensor(row)) for row in result.tokens],
        },
    )


# --- the judgement ----------------------------------------------------------


def judgement(directory: Path) -> dict[str, Any]:
    """The verdict on the records of the registered run."""
    starts = [read(path) for path in attempts(directory / "training")]
    config = sha256(HERE / "config.json")

    def common(records: list[dict[str, Any]]) -> dict[str, Any]:
        first = {k: records[0][k] for k in ("commit", "config_sha256", "environment")}
        if first["config_sha256"] != config or any(
            r["pilot"] or any(r[k] != v for k, v in first.items()) for r in records
        ):
            raise ValueError(
                "the records are not of one commit, this configuration and one "
                "environment, outside a pilot"
            )
        return first

    if starts and starts[-1]["ended"] == NOT_FINITE:
        return {
            "verdict": rule.TRAINING_FAILED,
            "attempts": len(starts),
            **common(starts),
        }
    training = read(directory / "training" / "training.json")
    registered = CONFIG["training"]
    if training["steps"] != registered["rollouts"] * registered["updates_per_rollout"]:
        raise ValueError("not the registered number of steps")
    evaluations = {}
    for length in LENGTHS:
        for model in MODELS:
            record = read(record_path(directory, model, length))
            adapter = training["adapter"] if model == "adapter" else None
            named = (record["model"], record["length"], record["adapter"])
            if named != (model, length, adapter):
                raise ValueError(f"{model}-{length}.json is not what its name says")
            evaluations[model, length] = record
    if len({json.dumps(r["problems"]) for r in evaluations.values()}) != 1:
        raise ValueError("the evaluations are not of the same problems")
    cells = {
        length: rule.cell(
            *(
                [row["correct"] for row in evaluations[model, length]["per_example"]]
                for model in ("adapter", "base")
            ),
            RULE,
        )
        for length in LENGTHS
    }
    return {
        "verdict": rule.verdict(cells, RULE),
        "primary_length": RULE["primary_length"],
        "cells": cells,
        "attempts": len(starts),
        "adapter": training["adapter"],
        **common([*starts, training, *evaluations.values()]),
    }


def judge(arguments: argparse.Namespace) -> None:
    result = judgement(arguments.records)
    write(arguments.records / "judgement.json", result, new=False)
    print(json.dumps(result, indent=1))


def parser() -> argparse.ArgumentParser:
    top = argparse.ArgumentParser(description=__doc__)
    commands = top.add_subparsers(dest="command", required=True)
    one = commands.add_parser("train")
    one.add_argument("--data", type=Path, required=True)
    one.add_argument("--pilot", type=int, metavar="ROLLOUTS")
    two = commands.add_parser("evaluate")
    two.add_argument("--model", choices=MODELS, required=True)
    two.add_argument("--length", type=int, choices=LENGTHS, required=True)
    two.add_argument("--pilot", action="store_true")
    for each in (one, two):
        each.add_argument("--base", type=Path, required=True)
        each.add_argument("--test", type=Path, required=True)
    for each in (one, two, commands.add_parser("judge")):
        each.add_argument("--records", type=Path, default=RECORDS)
    return top


def main() -> None:
    arguments = parser().parse_args()
    commands = {"train": train, "evaluate": evaluate, "judge": judge}
    commands[arguments.command](arguments)


if __name__ == "__main__":
    main()
