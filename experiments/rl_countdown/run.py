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
against its registered SHA-256, and the base's directory must hold no other;
nothing is downloaded and no publisher's code is run or imported. ``train`` and
``evaluate`` refuse a tree with changes or untracked files, and another
environment than the registered one (library versions, the setting of torch's
memory allocator, one visible GPU, one process), and never replace a record.
The same ``train`` command continues a run that stopped, from its last complete
checkpoint. ``evaluate`` needs the completed training. ``--pilot`` runs
something short outside the registered run, for a check of the pipeline, and
writes it apart. The records hold no path, host name or timing.
"""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import subprocess
from collections.abc import Callable, Mapping, Sequence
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
NOT_FINITE = "the loss was not finite"
COMPLETE = "complete"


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


def checked_directory(directory: Path, files: Mapping[str, str]) -> Path:
    """The directory, once it holds the named files with their SHA-256 and
    nothing else: a loader may read a file that is there and not named, such
    as a chat template."""
    found = {path.name for path in directory.iterdir()}
    if found != set(files):
        raise ValueError(
            f"{directory.name}: missing {sorted(set(files) - found)}, "
            f"not registered {sorted(found - set(files))}"
        )
    for name, expected in files.items():
        checked(directory / name, expected)
    return directory


def hashes(directory: Path) -> dict[str, str]:
    """The SHA-256 of every file of a directory."""
    return {path.name: sha256(path) for path in sorted(directory.iterdir())}


def write(path: Path, record: Mapping[str, Any], *, new: bool = True) -> None:
    """Write a record whole or not at all: to another name first, then renamed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if new and path.exists():
        raise FileExistsError(path.name)
    unfinished = path.with_name(f"{path.name}.unfinished")
    try:
        unfinished.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
        os.replace(unfinished, path)
    finally:
        unfinished.unlink(missing_ok=True)


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _git(*arguments: str) -> str:
    return subprocess.run(
        ["git", *arguments], cwd=ROOT, check=True, capture_output=True, text=True
    ).stdout.strip()


def required_environment() -> dict[str, Any]:
    """The part of a record's environment that is registered."""
    return {
        **CONFIG["versions"],
        **CONFIG["allocator"],
        "visible_gpus": 1,
        "world_size": 1,
    }


def provenance(*, pilot: bool) -> dict[str, Any]:
    """What a record states of the code and the environment, once the
    registered part of the environment is right and, outside a pilot, the tree
    is clean."""
    # The launchers' variables that accelerate reads.
    launchers = ("WORLD_SIZE", "OMPI_COMM_WORLD_SIZE", "PMI_SIZE")
    environment = {
        **{name: importlib.metadata.version(name) for name in CONFIG["versions"]},
        **{name: os.environ.get(name) for name in CONFIG["allocator"]},
        "visible_gpus": torch.cuda.device_count(),
        "world_size": max(int(os.environ.get(name, "1")) for name in launchers),
    }
    wrong = {
        name: environment[name]
        for name, value in required_environment().items()
        if environment[name] != value
    }
    # The newer name of the allocator's variable.
    if "PYTORCH_ALLOC_CONF" in os.environ:
        wrong["PYTORCH_ALLOC_CONF"] = os.environ["PYTORCH_ALLOC_CONF"]
    if wrong:
        raise SystemExit(f"not the registered environment: {wrong}")
    if not pilot and _git("status", "--porcelain"):
        raise SystemExit("the tree has changes or untracked files")
    return {
        "pilot": pilot,
        "commit": _git("rev-parse", "HEAD"),
        "config_sha256": sha256(HERE / "config.json"),
        "environment": {
            **environment,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(),
        },
    }


# --- the model --------------------------------------------------------------


def load(directory: Path) -> tuple[Any, Any]:
    """The base network, with transformers' Hub kernels turned off, and the
    tokenizer, from a directory that holds the registered files only."""
    from transformers import PreTrainedTokenizerFast

    from dlmkit.models import LLaDAModelLM

    registered = CONFIG["base"]
    checked_directory(directory, registered["files"])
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
    return network, PreTrainedTokenizerFast.from_pretrained(str(directory))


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
        # At the end of each step, which is before its checkpoint is written.
        def on_step_end(
            self, args: Any, state: Any, control: Any, **kwargs: Any
        ) -> None:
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
    ``training.json`` is written at the end of the whole run, and then the last
    start is marked as complete; if the process stops between the two, the next
    call only does the latter. After two starts
    in a row without a new checkpoint the run is over: the next call starts
    nothing and writes ``not-completed.json``."""
    before = [read(path) for path in attempts(directory)]
    for each in before:
        if {name: each[name] for name in header} != dict(header):
            raise SystemExit("an earlier attempt had another commit or environment")
    if (directory / "training.json").exists():
        if before and before[-1]["ended"] is None:
            same_run([header, training_record(directory, pending=True)])
            path = attempts(directory)[-1]
            write(path, {**before[-1], "ended": COMPLETE}, new=False)
            return
        raise SystemExit("the training is complete")
    if (directory / "not-completed.json").exists():
        raise SystemExit("the training has ended: not completed")
    if any(each["ended"] == NOT_FINITE for each in before):
        raise SystemExit(f"the training failed: {NOT_FINITE}")
    resumed = last_checkpoint(directory)
    last = None if resumed is None else resumed.name
    if [each["resumed_from"] for each in before[-2:]] == [last, last]:
        write(directory / "not-completed.json", {**header, "last_checkpoint": last})
        raise SystemExit("the training has ended: not completed")
    path = directory / f"attempt-{len(before) + 1}.json"
    record = {
        **header,
        "resumed_from": last,
        "ended": None,
    }
    write(path, record)
    try:
        trainer = build(directory / f"completions-{len(before) + 1}.jsonl")
        trainer.train(resume_from_checkpoint=None if resumed is None else str(resumed))
        steps = trainer.state.global_step
        if steps != trainer.args.max_steps:
            raise RuntimeError(f"the training ended after {steps} steps")
        result = {
            **header,
            "steps": steps,
            "attempts": len(before) + 1,
            "adapter": hashes(directory / f"checkpoint-{steps}"),
            "log": trainer.state.log_history,
        }
    except BaseException as error:
        ended = NOT_FINITE if isinstance(error, FloatingPointError) else None
        write(path, {**record, "ended": ended or type(error).__name__}, new=False)
        raise
    write(directory / "training.json", result)
    write(path, {**record, "ended": COMPLETE}, new=False)


def attempts(directory: Path) -> list[Path]:
    """The records of the starts, in order."""
    names = {path.name for path in directory.glob("attempt-*.json")}
    ordered = [f"attempt-{i + 1}.json" for i in range(len(names))]
    if set(ordered) != names:
        raise ValueError(f"the records of the starts are not complete: {sorted(names)}")
    return [directory / name for name in ordered]


def train(arguments: argparse.Namespace) -> None:
    header = provenance(pilot=arguments.pilot is not None)
    dataset, counts = load_prompts(arguments.data, arguments.test)
    # Here too, so that a wrong directory is not a start of the run.
    checked_directory(arguments.base, CONFIG["base"]["files"])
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
        network, tokenizer = load(arguments.base)
        trainer = build_trainer(
            network,
            tokenizer,
            dataset,
            rollouts=rollouts,
            save_rollouts=save_rollouts,
            output=directory,
            completions=completions,
            **overrides,
        )
        if (trainer.args.n_gpu, trainer.args.world_size) != (1, 1):
            raise ValueError("the trainer is not on one GPU in one process")
        return trainer

    attempt(directory, build, {**header, "rows": counts})


# --- evaluation -------------------------------------------------------------


def record_path(directory: Path, model: str, length: int) -> Path:
    return directory / f"{model}-{length}.json"


def same_run(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The commit, configuration and environment of the records, once they
    are all the same, registered and not of a pilot. The records of the
    training also agree on the counts of the rows."""
    names = ("commit", "config_sha256", "environment")
    first = {name: records[0][name] for name in names}
    rows = [record["rows"] for record in records if "rows" in record]
    if any(
        record["pilot"] or any(record[name] != first[name] for name in names)
        for record in records
    ) or any(each != rows[0] for each in rows):
        raise ValueError("the records are not of one commit and environment")
    if first["config_sha256"] != sha256(HERE / "config.json"):
        raise ValueError("the records are not of one commit: another config.json")
    environment = first["environment"]
    for name, value in required_environment().items():
        if environment.get(name) != value:
            raise ValueError(f"not the registered environment: {name}")
    return first


def training_starts(directory: Path, *, ended: str | None) -> list[dict[str, Any]]:
    """The records of the starts, once they can be those of one run: the first
    from the beginning, each later one from a registered checkpoint and not
    before the last one's, none after two in a row without a new checkpoint,
    and only the last with the end ``ended`` (None for a run without one)."""
    registered = CONFIG["training"]
    updates = registered["updates_per_rollout"]
    interval = registered["save_rollouts"] * updates
    allowed = range(0, registered["rollouts"] * updates + 1, interval)
    starts = [read(path) for path in attempts(directory)]
    steps = [
        0 if each["resumed_from"] is None else int(each["resumed_from"].split("-")[1])
        for each in starts
    ]
    final = [
        each["ended"] for each in starts if each["ended"] in (COMPLETE, NOT_FINITE)
    ]
    if (
        not starts
        or steps[0] != 0
        or steps != sorted(steps)
        or any(step not in allowed for step in steps)
        # Two starts that the next one's beginning shows to have saved nothing.
        or any(
            a == b == c for a, b, c in zip(steps, steps[1:], steps[2:], strict=False)
        )
        or final != ([] if ended is None else [ended])
        or (ended is not None and starts[-1]["ended"] != ended)
    ):
        raise ValueError("the records of the starts are not those of one run")
    return starts


def training_record(directory: Path, *, pending: bool = False) -> dict[str, Any]:
    """``training.json``, once it is the end of the registered run and agrees
    with the records of the starts. With ``pending``, the last start is not yet
    marked as complete."""
    record = read(directory / "training.json")
    registered = CONFIG["training"]
    if record["steps"] != registered["rollouts"] * registered["updates_per_rollout"]:
        raise ValueError("not the registered number of steps")
    starts = training_starts(directory, ended=None if pending else COMPLETE)
    if record["attempts"] != len(starts):
        raise ValueError("training.json counts other starts than there are records")
    same_run([record, *starts])
    return record


def completed_training(
    directory: Path, header: Mapping[str, Any]
) -> tuple[Path, dict[str, str]]:
    """The directory of the registered run's last checkpoint and the SHA-256
    of its files, once the training is complete, is of ``header``'s commit and
    environment, and the files are those that its end recorded."""
    if not (directory / "training.json").exists():
        raise SystemExit("the training is not complete")
    record = training_record(directory)
    same_run([header, record])
    return trained_adapter(directory, record), record["adapter"]


def trained_adapter(directory: Path, record: Mapping[str, Any]) -> Path:
    return checked_directory(
        directory / f"checkpoint-{record['steps']}", record["adapter"]
    )


def results(
    rows: Sequence[Mapping[str, str]],
    answers: Sequence[str],
    scores: Sequence[Mapping[str, float]],
) -> list[dict[str, Any]]:
    """Each problem with its answer and its scores."""
    return [
        {**row, "answer": answer, **each}
        for row, answer, each in zip(rows, answers, scores, strict=True)
    ]


def evaluate(arguments: argparse.Namespace) -> None:
    """``CountdownPrompted`` (d1's evaluation prompt) on the test problems,
    after the training, for the base model too."""
    from dlmkit.evaluation import CountdownPrompted
    from dlmkit.evaluation import evaluate as run_evaluation
    from dlmkit.samplers import LLaDASampler

    header = provenance(pilot=arguments.pilot)
    records = arguments.records / "pilot" if arguments.pilot else arguments.records
    path = record_path(records, arguments.model, arguments.length)
    if path.exists():
        raise SystemExit(f"{path.name} exists")
    training = records / "training"
    directory = None
    files = None
    if not arguments.pilot:
        directory, files = completed_training(training, header)
        rows = tasks.read_test_rows(checked(arguments.test, CONFIG["test"]["sha256"]))
    else:
        rows = tasks.PILOT_ROWS
        if arguments.model == "adapter":
            record = read(training / "training.json")
            directory, files = trained_adapter(training, record), record["adapter"]
    settings = CONFIG["evaluation"]
    model, tokenizer = load(arguments.base)
    task = CountdownPrompted.from_rows(
        rows, tokenizer=tokenizer, gen_length=arguments.length
    )
    device = torch.device("cuda")
    if arguments.model == "adapter":
        from peft import PeftModel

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
    assert result.tokens is not None and result.per_example is not None
    answers = [task.answer_text(torch.tensor(row)) for row in result.tokens]
    write(
        path,
        {
            **header,
            "model": arguments.model,
            "length": arguments.length,
            "adapter": files if arguments.model == "adapter" else None,
            "metrics": result.metrics,
            "results": results(rows, answers, result.per_example),
        },
    )


# --- the judgement ----------------------------------------------------------


def evaluation_record(
    directory: Path, model: str, length: int, adapter: Mapping[str, str]
) -> dict[str, Any]:
    """The record of one evaluation, once it is of this model, length and
    adapter, holds the registered test problems in their order, and each score
    is the one of the answer beside it."""
    record = read(record_path(directory, model, length))
    expected = (model, length, adapter if model == "adapter" else None)
    if (record["model"], record["length"], record["adapter"]) != expected:
        raise ValueError(f"{model}-{length}.json is not what its name says")
    given = record["results"]
    if tasks.problems_sha256(given) != CONFIG["test"]["problems_sha256"]:
        raise ValueError(
            f"{model}-{length}.json does not hold the registered test problems in "
            "their order"
        )
    for each in given:
        if each["correct"] != tasks.score(each):
            raise ValueError(
                f"{model}-{length}.json: a score is not that of its answer"
            )
    return record


def judgement(directory: Path) -> dict[str, Any]:
    """The verdict on the records of the registered run."""
    training = directory / "training"
    if (training / "not-completed.json").exists():
        if (training / "training.json").exists():
            raise ValueError("not-completed.json stands beside training.json")
        ended = read(training / "not-completed.json")
        starts = training_starts(training, ended=None)
        last = ended["last_checkpoint"]
        if [each["resumed_from"] for each in starts[-2:]] != [last, last]:
            raise ValueError("the records of the starts do not end the run")
        return {
            "verdict": None,
            "outcome": rule.NOT_COMPLETED,
            "attempts": len(starts),
            **same_run([ended, *starts]),
        }
    starts = [read(path) for path in attempts(training)]
    if starts and starts[-1]["ended"] == NOT_FINITE:
        if (training / "training.json").exists():
            raise ValueError("the records of the starts do not fit training.json")
        starts = training_starts(training, ended=NOT_FINITE)
        return {
            "verdict": rule.TRAINING_FAILED,
            "attempts": len(starts),
            **same_run(starts),
        }
    record = training_record(training)
    evaluations = {
        (model, length): evaluation_record(directory, model, length, record["adapter"])
        for length in LENGTHS
        for model in MODELS
    }
    run = same_run([record, *evaluations.values()])
    cells = {
        length: rule.cell(
            *(
                [each["correct"] for each in evaluations[model, length]["results"]]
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
        "accepted_forms": {
            f"{model}-{length}": tasks.accepted_forms(each["results"])
            for (model, length), each in evaluations.items()
        },
        "attempts": record["attempts"],
        "adapter": record["adapter"],
        **run,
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
