"""ESPO's published LoRA adapters for LLaDA-8B-Instruct, evaluated with
DLMKit's classes, against the publisher's accuracies, by the rule of rule.py.
README.md registers what is compared and how.

Run from the repository root, on one GPU:

    export HF_HUB_OFFLINE=1
    RUN="uv run --locked --all-extras python experiments/espo_adapters/run.py"
    $RUN run --task countdown --model adapter --length 128 \\
        --base <dir> --adapters <dir> --data <dir>
    $RUN judge

``--base`` is a local copy of the base model, ``--adapters`` holds the two
adapter directories and ``--data`` the two test files, all as config.json
names them. Every file is checked against its registered SHA-256 before it is
read; nothing is downloaded and no publisher's code is run or imported.
``run`` evaluates one task with one model (``base`` or ``adapter``) at one
length, refuses a tree with changes or untracked files, and never replaces a
record. ``--pilot N`` evaluates N problems outside the registered ones, for a
check of the pipeline, and writes them apart. The records hold no path, host
name or timing.
"""

import argparse
import hashlib
import importlib.util
import json
import subprocess
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RECORDS = ROOT / "outputs" / "espo_adapters"
CONFIG = json.loads((HERE / "config.json").read_text())
TASKS = ("countdown", "sudoku")
MODELS = ("base", "adapter")


def _load(name: str) -> ModuleType:
    """A module beside this file (the experiments are not a package)."""
    spec = importlib.util.spec_from_file_location(
        f"espo_adapters_{name}", HERE / f"{name}.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rule = _load("rule")
tasks = _load("tasks")


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def checked(directory: Path, files: Mapping[str, str]) -> Path:
    """The directory, once each file has its registered SHA-256."""
    for name, expected in files.items():
        if sha256(directory / name) != expected:
            raise ValueError(f"{name} is not the registered file")
    return directory


def load_base(directory: Path, device: torch.device) -> Any:
    """The base network in bfloat16, with the weights of its linear layers
    cast to autocast's dtype: autocast makes the same cast at every call, so
    this saves time and changes no value."""
    from dlmkit.models import LLaDAModelLM

    loader: Any = LLaDAModelLM
    network, loading = loader.from_pretrained(
        directory, dtype=torch.bfloat16, local_files_only=True, output_loading_info=True
    )
    if any(loading.values()):
        raise ValueError(f"the checkpoint does not fit the network: {loading}")
    dtype = getattr(torch, CONFIG["autocast"])
    for module in network.modules():
        if isinstance(module, torch.nn.Linear):
            module.weight.data = module.weight.data.to(dtype)
    return network.to(device).eval()


def add_adapter(network: Any, directory: Path) -> Any:
    """The network with the published LoRA adapter, not merged, as the
    publisher's evaluation applies it. The published configuration names the
    task type of a causal language model; it is dropped, because PEFT's class
    for it asks for a method that DLMKit's network does not have. PEFT holds
    the adapter's weights in float32 (its default, also the publisher's)."""
    from peft import PeftConfig, PeftModel
    from safetensors.torch import load_file

    config = PeftConfig.from_pretrained(str(directory))
    config.task_type = None
    model = PeftModel.from_pretrained(network, str(directory), config=config)
    published = load_file(directory / "adapter_model.safetensors")
    held = {
        name.replace(".default.", "."): value
        for name, value in model.state_dict().items()
        if "lora_" in name
    }
    if held.keys() != published.keys() or any(
        not torch.equal(held[n].cpu(), v.to(held[n].dtype))
        for n, v in published.items()
    ):
        raise ValueError("the adapter does not fit the network")
    return model.eval()


def evaluate_one(task: Any, model: Any, length: int, device: torch.device) -> dict:
    """The task's result and the text of every answer, under the publisher's
    settings: half as many steps as positions, one problem at a time, and
    autocast to float16 around the network and the sampler."""
    from dlmkit.evaluation import evaluate
    from dlmkit.samplers import LLaDASampler

    sampler = LLaDASampler(num_steps=length // 2, **CONFIG["sampler"])
    dtype = getattr(torch, CONFIG["autocast"])
    with torch.autocast(device.type, dtype=dtype):
        result = evaluate(
            model,
            task,
            sampler=sampler,
            generator=torch.Generator(device).manual_seed(CONFIG["seed"]),
            batch_size=1,
            keep_tokens=True,
        )
    assert result.tokens is not None
    conditions = result.conditions
    conditions["model"].pop("name_or_path", None)
    conditions["task"]["arguments"]["tokenizer"].pop("name_or_path", None)
    conditions.pop("device")
    conditions["generator"].pop("device")
    conditions.pop("nfe_per_batch", None)
    conditions.pop("examples_per_batch", None)
    return {
        "metrics": result.metrics,
        "conditions": conditions,
        "per_example": result.per_example,
        "answers": [task.answer_text(torch.tensor(row)) for row in result.tokens],
        "tokens": [row[-length:] for row in result.tokens],
    }


def _git(*arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def record_name(task: str, model: str, length: int) -> str:
    return f"{task}-{model}-{length}.json"


def run(arguments: argparse.Namespace) -> None:
    import peft
    from transformers import PreTrainedTokenizerFast

    if not arguments.pilot and _git("status", "--porcelain"):
        raise SystemExit("the tree has changes or untracked files")
    directory = RECORDS / "pilot" if arguments.pilot else RECORDS
    path = directory / record_name(arguments.task, arguments.model, arguments.length)
    if path.exists():
        raise SystemExit(f"{path.name} exists")
    device = torch.device("cuda")
    data = CONFIG["data"]["files"][arguments.task]
    checked(arguments.data, {data["name"]: data["sha256"]})
    checked(arguments.base, CONFIG["base"]["files"])
    model = load_base(arguments.base, device)
    if arguments.model == "adapter":
        adapter = CONFIG["adapters"][arguments.task]
        model = add_adapter(
            model,
            checked(arguments.adapters / adapter["directory"], adapter["files"]),
        )
    task = tasks.make_task(
        arguments.task,
        arguments.data / data["name"],
        tokenizer=PreTrainedTokenizerFast.from_pretrained(str(arguments.base)),
        gen_length=arguments.length,
        pilot=arguments.pilot,
    )
    record = {
        "task": arguments.task,
        "model": arguments.model,
        "length": arguments.length,
        "pilot": arguments.pilot,
        "commit": _git("rev-parse", "HEAD"),
        "config_sha256": sha256(HERE / "config.json"),
        "environment": {
            "gpu": torch.cuda.get_device_name(device),
            "cuda": torch.version.cuda,
            "peft": peft.__version__,
        },
        "examples": task.examples(),
        **evaluate_one(task, model, arguments.length, device),
    }
    directory.mkdir(parents=True, exist_ok=True)
    with path.open("x") as file:
        file.write(json.dumps(record, indent=1) + "\n")
    print(path.name, "written")


def judgement(directory: Path) -> dict[str, Any]:
    """The verdict on the twelve records."""
    records = {}
    for task in TASKS:
        for length in CONFIG["lengths"]:
            for model in MODELS:
                name = record_name(task, model, length)
                record = json.loads((directory / name).read_text())
                named = (record["task"], record["model"], record["length"])
                if named != (task, model, length) or record["pilot"]:
                    raise ValueError(f"{name} is not the record it is named for")
                records[task, model, length] = record
    commits = {r["commit"] for r in records.values()}
    configs = {r["config_sha256"] for r in records.values()}
    if len(commits) != 1 or configs != {sha256(HERE / "config.json")}:
        raise ValueError("the records are not of one commit and this configuration")
    constants = CONFIG["rule"]
    cells = {}
    for task in TASKS:
        for length in CONFIG["lengths"]:
            pair = [records[task, model, length] for model in MODELS]
            if pair[0]["examples"] != pair[1]["examples"]:
                raise ValueError(f"{task} {length}: the two models' problems differ")
            base, adapter = (rule.example_scores(task, r["per_example"]) for r in pair)
            published = constants["published_percent"][task][str(length)]
            cells[f"{task}-{length}"] = {
                **rule.cell(published, adapter, base, constants),
                "metrics": {m: r["metrics"] for m, r in zip(MODELS, pair, strict=True)},
            }
    first = records[TASKS[0], MODELS[0], CONFIG["lengths"][0]]
    return {
        "verdict": rule.verdict(cells),
        "cells": cells,
        "commit": commits.pop(),
        "config_sha256": configs.pop(),
        "environment": {**first["conditions"]["environment"], **first["environment"]},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("run")
    one.add_argument("--task", choices=TASKS, required=True)
    one.add_argument("--model", choices=MODELS, required=True)
    one.add_argument("--length", type=int, choices=CONFIG["lengths"], required=True)
    one.add_argument("--pilot", type=int, default=0)
    for name in ("base", "adapters", "data"):
        one.add_argument(f"--{name}", type=Path, required=True)
    commands.add_parser("judge")
    arguments = parser.parse_args()
    if arguments.command == "run":
        run(arguments)
        return
    text = json.dumps(judgement(RECORDS), indent=1) + "\n"
    (RECORDS / "judgement.json").write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
