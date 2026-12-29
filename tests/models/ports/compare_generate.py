"""Compare what ``model.generate`` returns on the published weights with what
the publishers' own routines returned.

``test_published_generation.py`` and ``compare_8b.py`` compare the samplers;
this tool compares the entry a user calls first, ``generate``, which chooses the
method and the sampler itself. It has two kinds of reference:

- ``recorded``: LLaDA-8B-Instruct, Dream-v0-Instruct-7B or
  DiffuCoder-7B-cpGRPO against the runs of
  ``references/<checkpoint>.generation.json``;
- ``flung`` and ``sigma``: against the generation runs in the registered record of
  the publisher's code that ``compare_8b.py`` reads, identified by its size and
  SHA-256 (``registered_records.py``).

Nemotron-Labs-Diffusion's ``generate`` is compared by
``published_gate_families.py``.

Not run by the test suite (``test_compare_generate.py`` proves it on tiny models
on the CPU). From the repository root, in this repository's environment, on one
GPU, in bfloat16::

    CUDA_VISIBLE_DEVICES=<one device> HF_HUB_OFFLINE=1 uv run --locked python \\
        tests/models/ports/compare_generate.py recorded \\
        --checkpoint llada-8b-instruct --weights <directory of its files> \\
        --output outputs/generate/llada-8b-instruct.json
    CUDA_VISIBLE_DEVICES=<one device> HF_HUB_OFFLINE=1 uv run --locked python \\
        tests/models/ports/compare_generate.py flung \\
        --reference <the record> --output outputs/generate/flung-8b.json

The arguments ``generate`` is given are the ones the publisher's routine was
given, by the names ``generate`` has for them (``llada_arguments``,
``dream_arguments``, ``sigma_arguments``), and nothing for what the routine was
not given. The one addition is ``eps`` of the Dream and DiffuCoder models, which
``generate`` requires, from the row of the table of checkpoints. An option without
a name in ``generate`` is an error, not left out.

An item of a run passes only if the token ids are the routine's, all of them, and
the counts hold: for the recorded runs the number of mask tokens left; for FLUNG
and Sigma the number of model calls, by the rule of the registered comparison. A
``recorded`` run starts with the logits of one recorded input, which must be the
publisher's bit for bit: that shows the files, the dtype and the numerical
settings to be those of the record, and nothing is generated otherwise. For FLUNG
and Sigma the files are hashed against their pins before loading.

The items come from the plan, not from what was run: one that was not reached,
or whose run or loading raised, is ``not_run``, with the kind of the error. Each item
is kept in ``<output>.progress.jsonl`` before the next one begins (``progress.py``).
After an interruption nothing is taken over: the same command starts afresh if
nothing was judged, and else runs nothing and writes what the log holds. The verdict is
``fail`` if an item failed, ``pass`` only if every planned item passed, else
``not_run``; the command succeeds only on ``pass``. It refuses a tree that is not
clean, other torch or transformers releases than the lock file's, a GPU
or libraries other than the record's, and an output that exists. The result
holds no host name, path, device number or timing.
"""

import argparse
import functools
import json
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.models.ports import compare_flung_8b as flung  # noqa: E402
from tests.models.ports import compare_sigma_8b as sigma  # noqa: E402
from tests.models.ports import published_gate as base  # noqa: E402
from tests.models.ports.complete_loading import read_complete  # noqa: E402
from tests.models.ports.generate_references import environment  # noqa: E402
from tests.models.ports.progress import (  # noqa: E402
    EXTERNAL_HELP,
    ProgressLog,
    environment_summary,
    progress_path,
)
from tests.models.ports.registered_records import (  # noqa: E402
    read_reference,
    record_file,
    registered_reference,
)
from tests.models.ports.test_published_generation import RUNS  # noqa: E402
from tests.support.published_checkpoints import CHECKPOINTS  # noqa: E402

SCHEMA = 1
RECORDED = ("llada-8b-instruct", "dream-v0-instruct-7b", "diffucoder-7b-cpgrpo")
IDENTITY = "s16"
"""The recorded input whose logits are compared before anything is generated."""
SAME_ENVIRONMENT = ("torch", "gpu", "cuda", "cudnn")

LLADA_NAMES = {
    "steps": "steps",
    "gen_length": "max_new_tokens",
    "block_length": "block_length",
    "temperature": "temperature",
    "remasking": "remasking",
    "cfg_scale": "cfg_scale",
}
DREAM_NAMES = {
    "steps": "steps",
    "max_new_tokens": "max_new_tokens",
    "alg": "algorithm",
    "alg_temp": "algorithm_temperature",
    "temperature": "temperature",
    "top_p": "top_p",
    "top_k": "top_k",
}
SIGMA_NAMES = {
    "steps": "steps",
    "block_length": "block_length",
    "sampler": "transition",
    "guidance_scale": "guidance_scale",
    "score_temp": "score_temp",
}

Items = list[dict[str, Any]]


# --- the arguments ------------------------------------------------------------------


def renamed(options: Mapping[str, Any], names: Mapping[str, str]) -> dict[str, Any]:
    """The options of a publisher's routine by the names of ``generate``.

    Raises:
        ValueError: For an option that has none.
    """
    unknown = sorted(set(options) - set(names))
    if unknown:
        raise ValueError(f"generate has no argument for {', '.join(unknown)}")
    return {names[key]: value for key, value in options.items()}


def llada_arguments(options: Mapping[str, Any]) -> dict[str, Any]:
    return renamed(options, LLADA_NAMES)


def dream_arguments(options: Mapping[str, Any], eps: float) -> dict[str, Any]:
    return {**renamed(options, DREAM_NAMES), "eps": eps}


def sigma_arguments(options: Mapping[str, Any]) -> dict[str, Any]:
    """Without ``time_schedule``: DLMKit has the ``log_snr`` grid only.

    Raises:
        ValueError: As :func:`renamed`, and for another grid.
    """
    given = dict(options)
    if given.pop("time_schedule", "log_snr") != "log_snr":
        raise ValueError("generate has no argument for another time_schedule")
    return renamed(given, SIGMA_NAMES)


def recorded_arguments(name: str) -> Callable[[Mapping[str, Any]], dict[str, Any]]:
    """What turns the options of a run of the checkpoint ``name`` into the
    arguments of ``generate``."""
    if name.startswith("llada"):
        return llada_arguments
    (row,) = [row for row in CHECKPOINTS if row["name"] == name]
    return functools.partial(dream_arguments, eps=row["generate"]["eps"])


# --- the items ----------------------------------------------------------------------


def judged(name: str, checks: Mapping[str, bool], **details: Any) -> dict[str, Any]:
    """``pass`` only if there is a check and every one holds."""
    passed = bool(checks) and all(value is True for value in checks.values())
    verdict = "pass" if passed else "fail"
    return {"item": name, "verdict": verdict, "checks": dict(checks), **details}


def _raised(name: str, error: BaseException) -> dict[str, Any]:
    found = base.execution_error("generate", error)
    return {"item": name, "verdict": "not_run", "error": found}


def attempt(
    name: str, make: Callable[[], dict[str, Any]], log: ProgressLog
) -> dict[str, Any]:
    """The item that ``make`` gives, or ``not_run`` with the kind of what it
    raised (without its message, which can hold a path), logged."""
    try:
        item = make()
    except (Exception, SystemExit) as error:
        item = _raised(name, error)
        log.failed("item", item["error"], [name])
        return item
    log.judged({name: item})
    return item


def on_loaded(
    planned: Sequence[str],
    load: Callable[[], Any],
    items_of: Callable[[Any], Items],
    log: ProgressLog,
) -> Items:
    """The items of the model that ``load`` gives. When it raises, or refuses the
    files with ``SystemExit``, they are ``not_run`` with the kind of what it raised,
    so that what was judged on another checkpoint is still reported."""
    try:
        model = load()
    except (Exception, SystemExit) as error:
        log.failed("loading", _raised("loading", error)["error"], planned)
        return [_raised(name, error) for name in planned]
    return items_of(model)


def completed(planned: Sequence[str], found: Items) -> Items:
    """The planned items in order, ``not_run`` where nothing was found.

    Raises:
        RuntimeError: For an item twice or outside the plan.
    """
    names = [item["item"] for item in found]
    if len(names) != len(set(names)) or not set(names) <= set(planned):
        raise RuntimeError("an item was made twice or is not planned")
    by_name = dict(zip(names, found, strict=True))
    return [by_name.get(n, {"item": n, "verdict": "not_run"}) for n in planned]


def verdict_of(items: Items) -> str:
    verdicts = {item["verdict"] for item in items}
    if "fail" in verdicts:
        return "fail"
    return "pass" if verdicts == {"pass"} else "not_run"


def _called(model: Any, prompt: torch.Tensor, seed: int, **arguments: Any) -> Any:
    generator = torch.Generator(device=prompt.device).manual_seed(seed)
    return model.generate(
        prompt, generator=generator, return_dict_in_generate=True, **arguments
    )


def _compared(
    name: str,
    output: Any,
    expected: list[list[int]],
    checks: Mapping[str, bool],
    arguments: Mapping[str, Any],
) -> dict[str, Any]:
    tokens = output.sequences.tolist()
    differing = next(
        (
            [row, first]
            for row, (a, b) in enumerate(zip(tokens, expected, strict=False))
            if (first := flung.v.first_difference(b, a)) is not None
        ),
        None,
    )
    return judged(
        name,
        {"token_ids_equal": tokens == expected, **checks},
        arguments=dict(arguments),
        first_differing_token=differing,
        nfe=output.nfe,
    )


# --- the recorded runs ----------------------------------------------------------------


def recorded_plan(name: str) -> list[str]:
    return [f"identity/{IDENTITY}", *(f"generate/{run}" for run in RUNS[name])]


def identity_item(model: Any, logits: Mapping[str, Any]) -> dict[str, Any]:
    """The logits of one recorded input against the publisher's. Dream's
    class shifts its output; the record holds the unshifted one."""
    device = next(model.parameters()).device
    ids = torch.tensor(logits["inputs"][IDENTITY]["input_ids"], device=device)
    expected = logits["logits"][IDENTITY]
    shift = getattr(model.config, "shift_logits", None)
    if shift is not None:
        model.config.shift_logits = False
    try:
        with torch.no_grad():
            found = model(input_ids=ids).logits
    finally:
        if shift is not None:
            model.config.shift_logits = shift
    return judged(
        f"identity/{IDENTITY}",
        {
            "dtype_equal": str(found.dtype) == f"torch.{expected['dtype']}",
            "logits_equal": base.tensor_sha256(found) == expected["sha256"],
        },
    )


def recorded_item(
    model: Any,
    run: Mapping[str, Any],
    arguments_of: Callable[[Mapping[str, Any]], dict[str, Any]],
) -> dict[str, Any]:
    """One recorded run through ``model.generate``."""
    device = next(model.parameters()).device
    prompt = torch.tensor(run["input_ids"], device=device)
    mask = torch.tensor(run["attention_mask"], device=device)
    arguments = arguments_of(run["options"])
    output = _called(model, prompt, run["seed"] or 0, attention_mask=mask, **arguments)
    expected = run["output_ids"]
    width = prompt.shape[1]
    left = [row[width:].count(model.config.mask_token_id) for row in expected]
    counted = None if output.num_masked is None else output.num_masked.tolist()
    return _compared(
        f"generate/{run['name']}",
        output,
        expected,
        {"mask_tokens_left_equal": counted == left},
        arguments,
    )


def recorded_items(
    name: str,
    model: Any,
    logits: Mapping[str, Any],
    generation: Mapping[str, Any],
    log: ProgressLog | None = None,
) -> Items:
    """The items of the checkpoint ``name``; no run when the identity does
    not hold.

    Raises:
        SystemExit: If the record does not have the planned runs.
    """
    plan = recorded_plan(name)
    runs = generation["runs"]
    if [f"generate/{run['name']}" for run in runs] != plan[1:]:
        raise SystemExit("the record does not hold the registered runs")
    log = ProgressLog() if log is None else log
    found = [attempt(plan[0], lambda: identity_item(model, logits), log)]
    if found[0]["verdict"] == "pass":
        arguments_of = recorded_arguments(name)
        found += [
            attempt(
                f"generate/{run['name']}",
                functools.partial(recorded_item, model, run, arguments_of),
                log,
            )
            for run in runs
        ]
    return completed(plan, found)


# --- FLUNG and Sigma ------------------------------------------------------------------


def flung_plan(tiny: bool) -> list[str]:
    return [f"generate/{case.name}" for case in flung.v.generation_cases(tiny)]


def flung_item(
    model: Any, case: Any, reference: Mapping[str, Any], tiny: bool
) -> dict[str, Any]:
    """One run of the publisher's ``generate_chat``, on its prompt ids."""
    v = flung.v
    run = reference["generation"][case.name]
    ids, result = run["prompt_ids"], run["result"]
    settings = v.expected_settings(case, tiny)
    arguments: dict[str, Any] = case.setting.overrides()
    if tiny:
        # The tiny run's budget and end token; the published run has the
        # defaults of both sides.
        arguments["max_new_tokens"] = settings["max_new_tokens"]
        arguments["eos_token_id"] = v.registered_end(tiny)
    end = v.registered_end(tiny)
    width = len(ids) + v.budget(len(ids), settings["max_new_tokens"])
    tokens, length = v.expected_tokens(
        ids, result["ids"], result["reply_ids"], end, v.PADDING, width
    )
    device = next(model.parameters()).device
    output = _called(
        model, torch.tensor([ids], device=device), settings["seed"], **arguments
    )
    lengths = None if output.lengths is None else output.lengths.tolist()
    checks = {
        "length_equal": lengths == [length],
        "nfe_is_the_publishers_calls": output.nfe == len(run["calls"]),
    }
    name = f"generate/{case.name}"
    return _compared(name, output, [tokens[:length]], checks, arguments)


def flung_items(
    reference: Mapping[str, Any], tiny: bool, device: torch.device, log: ProgressLog
) -> Items:
    def load() -> Any:
        with tempfile.TemporaryDirectory() as directory:
            return flung.load_port(tiny, device, Path(directory))[0].network

    def judge(model: Any) -> Items:
        return [
            attempt(
                f"generate/{case.name}",
                functools.partial(flung_item, model, case, reference, tiny),
                log,
            )
            for case in flung.v.generation_cases(tiny)
        ]

    return on_loaded(flung_plan(tiny), load, judge, log)


def sigma_plan(tiny: bool) -> list[str]:
    del tiny
    return [f"generate/{run.name}" for run in sigma.v.RUNS]


def sigma_item(
    model: Any, run: Any, reference: Mapping[str, Any], tiny: bool
) -> dict[str, Any]:
    """One run of the publisher's ``generate``, on its prompt ids."""
    v = sigma.v
    recorded = reference["generation"][run.name]
    ids = recorded["prompt_ids"]
    new = v.max_new_tokens(tiny)
    arguments = sigma_arguments(run.set.arguments)
    device = next(model.parameters()).device
    output = _called(
        model,
        torch.tensor([ids], device=device),
        v.SEED,
        max_new_tokens=new,
        **arguments,
    )
    # The publisher does not count the write of a block.
    expected = recorded["nfe"] + v.blocks(new, run.set.block)
    return _compared(
        f"generate/{run.name}",
        output,
        [ids + recorded["tokens"]],
        {"nfe_is_the_publishers_and_one_write_per_block": output.nfe == expected},
        {"max_new_tokens": new, **arguments},
    )


def _sigma_model(checkpoint: Any, tiny: bool, device: torch.device) -> Any:
    v = sigma.v
    if tiny:
        with tempfile.TemporaryDirectory() as directory:
            v.write_tiny_checkpoint(Path(directory), checkpoint)
            return sigma.load_port(checkpoint, Path(directory), device).network
    resolve = functools.partial(sigma.cached, checkpoint)
    v.check_files(resolve, checkpoint, checkpoint.port_files)
    v.check_shards(resolve, checkpoint)
    return sigma.load_port(checkpoint, checkpoint.repository, device).network


def sigma_items(
    reference: Mapping[str, Any], tiny: bool, device: torch.device, log: ProgressLog
) -> Items:
    def judge(runs: Sequence[Any], model: Any) -> Items:
        return [
            attempt(
                f"generate/{run.name}",
                functools.partial(sigma_item, model, run, reference, tiny),
                log,
            )
            for run in runs
        ]

    items: Items = []
    for checkpoint in sigma.v.CHECKPOINTS:
        runs = [run for run in sigma.v.RUNS if run.checkpoint is checkpoint]
        items += on_loaded(
            [f"generate/{run.name}" for run in runs],
            functools.partial(_sigma_model, checkpoint, tiny, device),
            functools.partial(judge, runs),
            log,
        )
        sigma.v.release(device)
    return items


FAMILIES: dict[str, tuple[Any, Callable[[bool], list[str]], Callable[..., Items]]] = {
    "flung": (flung, flung_plan, flung_items),
    "sigma": (sigma, sigma_plan, sigma_items),
}


# --- the command ----------------------------------------------------------------------


def check_versions() -> None:
    """Refuse other torch or transformers releases than the lock file's.

    Raises:
        SystemExit: For another release.
    """
    for name, version in base.locked_versions().items():
        if base._version(name) != version:
            raise SystemExit(f"{name} is not the lock file's release")


def check_environment(here: Mapping[str, Any], there: Mapping[str, Any]) -> None:
    """Refuse another GPU, torch, CUDA or cuDNN than the record's.

    Raises:
        SystemExit: Naming what differs.
    """
    # A local build of torch names its CUDA release after a plus sign.
    differing = [
        field
        for field in SAME_ENVIRONMENT
        if str(here.get(field)).split("+")[0] != str(there.get(field)).split("+")[0]
    ]
    if differing:
        raise SystemExit(f"not the record's environment: {', '.join(differing)}")


def reference_digests(
    target: str, name: str, reference: Path | None, tiny: bool
) -> dict[str, Any]:
    """The SHA-256 of what the target is compared with, by kind; the registered
    record's is the manifest's, so it need not be there."""
    if target == "recorded":
        return {
            kind: flung.v.file_sha256(base.REFERENCES / f"{name}.{kind}.json")
            for kind in ("gpu", "generation")
        }
    if tiny and reference is not None:
        return {"reference": flung.v.file_sha256(record_file(reference))}
    return {"reference": registered_reference(name)["sha256"]}


def run_recorded(name: str, weights: Path, log: ProgressLog) -> dict[str, Any]:
    with log.during("preflight"):
        if not weights.is_dir():
            raise SystemExit("--weights is not a directory")
        references = {
            kind: json.loads((base.REFERENCES / f"{name}.{kind}.json").read_text())
            for kind in ("gpu", "generation")
        }
        here = environment("cuda")
        for reference in references.values():
            check_environment(here, reference["environment"])

    def load() -> Any:
        options = base.from_pretrained_options(dtype=torch.bfloat16)
        return read_complete(name, weights, **options).to("cuda").eval()

    def judge(model: Any) -> Items:
        logits, generation = references["gpu"], references["generation"]
        return recorded_items(name, model, logits, generation, log)

    return {
        "environment": here,
        "items": on_loaded(recorded_plan(name), load, judge, log),
    }


def run_family(
    family: str, reference_path: Path, tiny: bool, log: ProgressLog
) -> dict[str, Any]:
    tool, plan, items_of = FAMILIES[family]
    v = tool.v
    with log.during("preflight"):
        reference = read_reference(reference_path, v, tiny).record
        v.set_torch_settings()
        device = v.device_for(tiny)
        tool.check_against_reference(reference, tiny, device)
    return {
        "environment": v.environment(device),
        "items": completed(plan(tiny), items_of(reference, tiny, device, log)),
    }


def parser() -> argparse.ArgumentParser:
    made = argparse.ArgumentParser(description="generate against the publishers'.")
    commands = made.add_subparsers(dest="target", required=True)
    recorded = commands.add_parser("recorded")
    recorded.add_argument("--checkpoint", choices=RECORDED, required=True)
    recorded.add_argument("--weights", type=Path, required=True)
    for family in FAMILIES:
        command = commands.add_parser(family)
        command.add_argument("--reference", type=Path, required=True)
        command.add_argument(
            "--tiny", action="store_true", help="the tests' checkpoint"
        )
    for command in commands.choices.values():
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--external-failure", metavar="CAUSE", help=EXTERNAL_HELP)
    return made


def main(argv: Sequence[str] | None = None) -> int:
    args = parser().parse_args(argv)
    tiny = getattr(args, "tiny", False)
    v = sigma.v
    v.check_offline()
    v.check_no_token()
    v.check_default_dtype()
    if base.existing_entries(args.output):
        raise SystemExit("the output exists; a registered comparison is made once")
    code = v.check_clean(tiny)

    recorded = args.target == "recorded"
    name = args.checkpoint if recorded else FAMILIES[args.target][0].v.NAME
    reference = None if recorded else args.reference
    digests = reference_digests(args.target, name, reference, tiny)
    started = {
        "schema": SCHEMA,
        "name": name,
        "code": code,
        "references": digests,
        "planned": (
            recorded_plan(name) if recorded else FAMILIES[args.target][1](tiny)
        ),
        "command": {"target": args.target, "tiny": tiny},
        "environment": environment_summary(),
    }
    log = ProgressLog(progress_path(args.output), started, args.external_failure)
    try:
        if log.final:
            result = log.report(())
            base.write_json(args.output, result)
            print(f"verdict: {result['verdict']} ({log.final})", flush=True)
            return 1
        with log.during("other"):
            if not tiny:
                with log.during("preflight"):
                    check_versions()
                    if recorded:
                        v.device_for(False)
            if recorded:
                made = run_recorded(name, args.weights, log)
            else:
                made = run_family(args.target, args.reference, tiny, log)
    finally:
        log.close()
    items = made["items"]
    verdict = verdict_of(items)
    result = {
        "schema": SCHEMA,
        "kind": "generate",
        "name": name,
        "mode": "tiny" if tiny else "published",
        "code": code,
        "reference": digests,
        "attempts": log.attempts,
        **made,
        "verdict": verdict,
    }
    base.write_json(args.output, result)
    for item in items:
        if item["verdict"] != "pass":
            print(item["verdict"], item["item"], flush=True)
    passed = sum(item["verdict"] == "pass" for item in items)
    print(f"verdict: {verdict} ({passed} of {len(items)} items)", flush=True)
    return 0 if verdict == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
