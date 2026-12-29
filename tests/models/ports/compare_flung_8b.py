"""Compare DLMKit's FLUNG 8B port with the publisher's code on the published
weights, from the record of ``generate_flung_8b_references.py``. The cases,
the registry, the judgement and the guards are in ``flung_validation.py``.

Not run by the test suite (its tests run the ``compare`` command in the tiny
mode). It runs in this repository's environment, from the repository root,
on one GPU, with the registered record of the publisher's side::

    CUDA_VISIBLE_DEVICES=<one device> HF_HUB_OFFLINE=1 uv run --locked python \\
        tests/models/ports/compare_flung_8b.py compare \\
        --reference <the record> --output outputs/flung-8b/comparison

``compare`` hashes the whole ``model.safetensors`` of the pinned revision in
the local Hub cache, and the configuration and tokenizer files it reads, and
refuses any that is not the pinned file; then it loads the port
(``FlungModel``, read with ``AutoModel.from_pretrained`` from that snapshot,
bound to ``flung_method()``) in bfloat16 on the one visible GPU
(``device_map``), the tokenizer the way DLMKit documents it
(``Qwen2Tokenizer`` and ``apply_chat_template``), and makes the registered
cases with the port's sampler (``FLUNGBlockSampler``; the network cases
through its run's own write and call, under its autocast), recording each
``model.predict`` call with the autocast in effect inside it. It refuses to run without
``HF_HUB_OFFLINE=1``, with ``HF_TOKEN`` or ``HUGGING_FACE_HUB_TOKEN`` set
(the commands read the local Hub cache only; this is not an isolation from
the network), with torch's default dtype other than float32, with more than
one visible GPU, on a reference of another schema or mode, in an environment
other than the reference's (library versions, the GPU's model, CUDA, cuDNN,
the CPU capability) or with other torch settings, on a reference whose size or
SHA-256 is not the committed manifest's (``registered_records.py``; the commit
it was made at does not matter), on code that differs from its commit (unless
``--allow-dirty``, which is recorded and fails the registered verdict), or into
an output directory that is not new or empty, or that git tracks. An
out-of-memory error stops it with no record written.

It writes ``port.json`` (what the port computed, in the reference's form)
and ``comparison.json`` (every registered item, the observations and the
summary). The items come from the registry, not from the records: anything
missing, empty or malformed on either side fails its item, and the overall
verdict is ``pass`` only if every judged item passes and their number is the
registered total.

``smoke`` runs both commands in the tiny mode, each in its own process: the
reference with the throwaway environment's Python (``--python``) on the
publisher's files (``--publisher``), then ``compare``. It needs the
publisher's files and that environment, which the test suite does not have,
so the suite runs ``compare --tiny`` on a committed tiny reference record
(``references/flung-8b-validation.tiny.json``).
"""

import argparse
import contextlib
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable, Generator, Mapping, Sequence
from pathlib import Path
from typing import Any
from unittest import mock

import torch
from safetensors import safe_open
from torch import Tensor, nn
from transformers import AutoModel, DynamicCache

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dlmkit.methods import flung_method, flung_sampler  # noqa: E402
from dlmkit.methods.method import BoundMethod  # noqa: E402
from dlmkit.models import FlungModel  # noqa: E402
from dlmkit.models.flung.modeling_flung import FLUNG_IGNORED_KEYS  # noqa: E402
from dlmkit.samplers import FLUNGBlockSampler, flung_block  # noqa: E402
from dlmkit.samplers.base import Canvas  # noqa: E402
from dlmkit.types import DiffusionState  # noqa: E402
from tests.models.ports import flung_validation as v  # noqa: E402
from tests.models.ports.complete_loading import (  # noqa: E402
    IncompleteCheckpoint,
    check_complete,
)
from tests.models.ports.registered_records import (  # noqa: E402
    check_registered_reference,
    identity_of,
)

DTYPE = torch.bfloat16
TINY_REFERENCE = Path(__file__).parent / "references" / "flung-8b-validation.tiny.json"


# --- loading ----------------------------------------------------------------------


def cached(name: str) -> Path:
    """A file of the pinned revision in the local Hub cache.

    Raises:
        SystemExit: If it is not there.
    """
    from huggingface_hub import try_to_load_from_cache

    found = try_to_load_from_cache(v.REPOSITORY, name, revision=v.REVISION)
    if not isinstance(found, str):
        raise SystemExit(f"{name} of the pinned revision is not in the Hub cache")
    return Path(found)


def read_network(
    files: Sequence[Path], expected: type[nn.Module], **options: Any
) -> Any:
    """The publisher-named model of the directory of ``files`` (its
    safetensors files), read with ``AutoModel`` from local files, without
    remote code.

    Raises:
        SystemExit: If the files give another class than ``expected``, or a
            tensor is missing or unexpected.
    """
    (directory,) = {file.parent for file in files}
    loaded: Any = AutoModel.from_pretrained(
        directory,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        output_loading_info=True,
        **options,
    )
    model, info = loaded
    if type(model) is not expected:
        raise SystemExit(f"the files were read as {type(model).__name__}")
    try:
        check_complete(info)
    except IncompleteCheckpoint as incomplete:
        raise SystemExit(f"refused: {incomplete}") from None
    return model


def load_port(
    tiny: bool, device: torch.device, directory: Path
) -> tuple[BoundMethod, Path, dict[str, Any], dict[str, str] | None]:
    """The port, the weights file it read, what that file is (hashed before
    loading) and, on the published weights, the configuration and tokenizer
    files it reads (hashed and checked against the pins)."""
    options: dict[str, Any] = {"dtype": DTYPE}
    files: dict[str, str] | None = None
    if tiny:
        v.write_tiny_checkpoint(directory)
        path = directory / v.WEIGHT_FILE
        weights: dict[str, Any] = {
            "file": v.WEIGHT_FILE,
            "sha256": v.file_sha256(path),
            "size": path.stat().st_size,
            "hashed": True,
            "tiny": True,
        }
    else:
        path = cached(v.WEIGHT_FILE)
        weights = v.check_weight_file(path)
        files = v.check_files({name: cached(name) for name in v.PORT_FILES})
        options["device_map"] = {"": str(device)}
    network = read_network([path], FlungModel, **options)
    model = flung_method().bind(network).to(device).eval()
    v.check_placed(v.placement(model, device))
    return model, path, weights, files


def port_name(published: str) -> str | None:
    """The name of a published tensor in the bound model (``None`` for an
    ignored one): its own, under the bound object's child ``model``."""
    return None if published in FLUNG_IGNORED_KEYS else f"model.{published}"


def tensor_hashes(model: BoundMethod, path: Path) -> dict[str, str]:
    """The SHA-256 of every tensor the port loaded, by its published name
    (the names of ``path``'s header, the ignored ones left out)."""
    with safe_open(str(path), framework="pt") as handle:
        names = sorted(handle.keys())
    found = {}
    for published in names:
        name = port_name(published)
        if name is not None:
            found[published] = v.sha256(model.get_parameter(name))
    return found


class Words:
    """The port's tokenizer behind ``Tokenizer``: transformers' class that
    DLMKit documents, with ``apply_chat_template``."""

    def __init__(self) -> None:
        from transformers.models.qwen2 import Qwen2Tokenizer

        self.tokenizer = Qwen2Tokenizer.from_pretrained(
            v.REPOSITORY, revision=v.REVISION
        )
        self.hub = v.common.HubTokenizer(self.tokenizer)

    def chat_ids(self, text: str) -> list[int]:
        return self.hub.chat_ids(text)

    def text_ids(self, text: str) -> list[int]:
        return self.hub.text_ids(text)

    def end_id(self) -> int:
        return int(self.tokenizer.convert_tokens_to_ids("<|im_end|>"))


# --- recording ----------------------------------------------------------------------


@contextlib.contextmanager
def probes(
    model: BoundMethod, attention: list[dict[str, Any]], with_cache: bool
) -> Generator[dict[str, list[dict[str, Any]]]]:
    """Record every ``predict`` call of the model, bound by the caller or by the
    sampler's ``sample``, in the reference's form (the
    positions it computes, its inputs there as the port presents them, its
    logits, the autocast in effect inside the call, and with ``with_cache``
    the keys and values each layer computed and the attention's layouts),
    every estimate and every table the sampler makes. Not safe for concurrent or
    nested use: the method is replaced on the class, for every thread."""
    record: dict[str, list[dict[str, Any]]] = {
        "calls": [],
        "estimates": [],
        "tables": [],
    }
    # On the class: ``sampler.sample`` binds the model itself, so its calls are
    # not those of the object ``model``.
    predict = BoundMethod.predict

    def recorded_predict(
        bound: BoundMethod,
        state: DiffusionState,
        *,
        cache: DynamicCache,
        commit_until: int | None = None,
    ) -> Any:
        if bound.network is not model.network:
            raise SystemExit("another model was called")
        attention.clear()
        start = cache.get_seq_length()
        computed: list[dict[str, Any]] = []
        update = cache.update
        autocast = v.autocast_state(state.x.device.type)

        def recorded_update(
            keys: Tensor, values: Tensor, *args: Any, **kwargs: Any
        ) -> Any:
            computed.append({"keys": v.describe(keys), "values": v.describe(values)})
            return update(keys, values, *args, **kwargs)

        # Keys and values are hashed only where they are recorded (the
        # network cases), not in the generation runs.
        patched = (
            mock.patch.object(cache, "update", recorded_update)
            if with_cache
            else contextlib.nullcontext()
        )
        with patched:
            prediction = predict(bound, state, cache=cache, commit_until=commit_until)
        if state.position_ids is None or state.self_condition is None:
            raise SystemExit(
                "the sampler called the model without positions or condition"
            )
        target = state.target_time
        call: dict[str, Any] = {
            "kind": "write" if target is None else "step",
            "positions": [int(state.position_ids[0, start]), state.x.shape[1] - start],
            "inputs": {
                "x": v.describe_presented(state.x[:, start:]),
                "t": v.describe_presented(state.t[:, start:]),
                "target_time": None
                if target is None
                else v.describe_presented(target[:, start:]),
                "self_condition": v.describe_presented(state.self_condition[:, start:]),
            },
            "logits": v.describe(prediction.logits),
            "autocast": autocast,
        }
        if with_cache:
            call["cache"] = computed
            call["attention"] = list(attention)
        record["calls"].append(call)
        return prediction

    expected = flung_block._expected_state

    def recorded_expected(logits: Tensor, *args: Any, **kwargs: Any) -> Tensor:
        out = expected(logits, *args, **kwargs)
        record["estimates"].append(
            {"logits": v.describe(logits), "estimate": v.describe(out)}
        )
        return out

    normalized = flung_block._normalized_table

    def recorded_table(*args: Any, **kwargs: Any) -> Tensor:
        # The sampler's run makes the table once and keeps it, so each
        # table is hashed once.
        out = normalized(*args, **kwargs)
        record["tables"].append(
            {"probabilities_dtype": v.dtype_name(out.dtype), "table": v.describe(out)}
        )
        return out

    with (
        mock.patch.object(BoundMethod, "predict", recorded_predict),
        mock.patch.object(flung_block, "_expected_state", recorded_expected),
        mock.patch.object(flung_block, "_normalized_table", recorded_table),
    ):
        yield record


def projections(model: BoundMethod) -> list[Any]:
    """The attention's output projection of every layer."""
    count = len(list(model.network.get_submodule("blocks").children()))
    return [model.network.get_submodule(f"blocks.{i}.attn.proj") for i in range(count)]


def network_case(
    model: BoundMethod,
    case: v.NetworkCase,
    ids: list[int],
    answer: list[int],
    device: torch.device,
) -> dict[str, Any]:
    """The calls of one network case, made by the port's sampler's run (its
    write of clean tokens and its call of a step) under its autocast, on the
    case's seeded inputs."""
    representation: Any = model.representation
    width = representation.embedding_dim
    scale = representation._row_scale()
    length = len(ids)
    total = length + v.BLOCK + v.SECOND_BLOCK
    tokens = torch.zeros(1, total, dtype=torch.long, device=device)
    tokens[0, :length] = torch.tensor(ids, dtype=torch.long)
    fixed = torch.zeros(1, total, dtype=torch.bool, device=device)
    fixed[0, :length] = True
    canvas = Canvas(1, total, device, tokens, fixed, None)
    sampler = FLUNGBlockSampler(eos_token_id=v.PADDING, pad_token_id=v.PADDING)
    run = flung_block._Run(sampler, model, canvas, None)
    estimates: list[dict[str, Any] | None] = []

    def steps(block: int, steps: tuple[v.Step, ...]) -> None:
        size = v.block_length(block)
        hint: Tensor | None = None
        for step in steps:
            x = v.step_state(case.seed, step, size, width).to(device)
            if not step.estimate or hint is None:
                hint = torch.zeros_like(x)
            time, target = v.step_times(step.grid_index)
            logits = run._call(x, hint, time, target)
            tempered = flung_block._nucleus(logits / v.TEMPERATURE, v.TOP_P)
            hint = flung_block._expected_state(tempered, run.table, scale)
            estimates.append(v.describe(hint))

    with (
        torch.no_grad(),
        flung_block._autocast(representation, device),
        v.attention_layouts(projections(model)) as attention,
        probes(model, attention, with_cache=True) as record,
        v.dtype_census() as census,
    ):
        for start, end in v.chunks(length):
            run._write(tokens[:, start:end])
        steps(1, v.STEPS_BEFORE_WRITE)
        run._write(torch.tensor(answer, dtype=torch.long, device=device)[None])
        steps(2, v.STEPS_AFTER_WRITE)
    calls = record["calls"]
    step_calls = [call for call in calls if call["kind"] == "step"]
    for call, made in zip(step_calls, estimates, strict=True):
        call["estimate"] = made
    return {"prompt": case.prompt, "calls": calls, "census": census}


def sampler_for(overrides: Mapping[str, int], end_id: int) -> FLUNGBlockSampler:
    """The preset sampler with the run's settings (and the run's end token,
    which the tiny run gives)."""
    default = flung_sampler()
    return FLUNGBlockSampler(
        overrides.get("steps", default.steps),
        stable_stop=overrides.get("stable_stop", default.stable_stop),
        temperature=default.temperature,
        top_p=default.top_p,
        max_new_tokens=overrides.get("max_new_tokens", default.max_new_tokens),
        eos_token_id=end_id,
        pad_token_id=default.pad_token_id,
    )


def sampler_defaults() -> dict[str, Any]:
    """The settings of the preset sampler."""
    default = flung_sampler()
    fields = (
        "steps",
        "stable_stop",
        "temperature",
        "top_p",
        "max_new_tokens",
        "eos_token_id",
        "pad_token_id",
    )
    return {field: getattr(default, field, None) for field in fields}


def generation_run(
    model: BoundMethod,
    case: v.GenerationCase,
    ids: list[int],
    end_id: int,
    device: torch.device,
    tiny: bool,
) -> dict[str, Any]:
    """One registered run of the port's sampler (the run's settings and
    seed from the registry) on the port's prompt ids."""
    settings = v.expected_settings(case, tiny)
    overrides = {k: settings[k] for k in ("steps", "stable_stop", "max_new_tokens")}
    sampler = sampler_for(overrides, end_id)
    generator = torch.Generator(device=device).manual_seed(settings["seed"])
    prompt = torch.tensor(ids, dtype=torch.long, device=device)[None]
    width = len(ids) + v.budget(len(ids), sampler.max_new_tokens)
    with torch.no_grad(), probes(model, [], with_cache=False) as record:
        output = sampler.sample(
            model.network,
            method=model.method,
            prompt_ids=prompt,
            seq_len=width,
            generator=generator,
        )
    if output.lengths is None:
        raise SystemExit("the sampler returned no lengths")
    return {
        "prompt_ids": ids,
        "seed": settings["seed"],
        "tokens": output.tokens[0].tolist(),
        "length": int(output.lengths[0]),
        "nfe": int(output.nfe) if output.nfe is not None else None,
        **record,
    }


# --- commands -----------------------------------------------------------------------


def shown(path: Path) -> str:
    """A record's path as the comparison records it: relative to the
    repository root, or its name alone outside it (no host path)."""
    resolved = path.resolve()
    if resolved.is_relative_to(ROOT):
        return str(resolved.relative_to(ROOT))
    return resolved.name


def check_against_reference(
    record: Mapping[str, Any], tiny: bool, device: torch.device
) -> None:
    """The same mode as the reference, and the same environment and torch
    settings.

    Raises:
        SystemExit: Otherwise.
    """
    if record["mode"] != ("tiny" if tiny else "published"):
        raise SystemExit(f"the reference was made in the {record['mode']} mode")
    v.check_environment(v.environment(device), record["environment"])
    v.check_torch_settings(v.torch_settings(), record["torch_settings"])


def run_port(tiny: bool, code: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """Everything the port's side records."""
    peak = v.PeakMemory([device])
    segments: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as temporary:
        with v.loud_out_of_memory("loading"):
            model, weights_path, weights, files = load_port(
                tiny, device, Path(temporary)
            )
        segments["load"] = peak.segment()
        if tiny:
            words: Any = v.TinyTokenizer(v.TINY.vocab)
            end_id = v.TINY_END
        else:
            words = Words()
            end_id = words.end_id()
        prompts = {
            prompt.name: v.prompt_record(v.prompt_ids(words, prompt, tiny))
            for prompt in v.PROMPTS
        }
        answers = {name: v.answer_ids(words, name) for name in v.answers(tiny)}
        representation: Any = model.representation
        port: dict[str, Any] = {
            "schema": v.SCHEMA,
            "kind": "port",
            "name": v.NAME,
            "mode": "tiny" if tiny else "published",
            "code": code,
            "weights": weights,
            "files": files,
            "environment": v.environment(device),
            "torch_settings": v.torch_settings(),
            "dtype": v.dtype_name(DTYPE),
            "placement": v.placement(model, device),
            "tensors": tensor_hashes(model, weights_path),
            "end_id": end_id,
            "sampler_defaults": sampler_defaults(),
            "prompts": prompts,
            "answers": answers,
            "generator": v.generator_draw(device, v.SEED, representation.embedding_dim),
            "network": {},
            "generation": {},
            "determinism": {},
        }
        for case in v.network_cases(tiny):
            with v.loud_out_of_memory(f"the network case {case.name}"):
                found = network_case(
                    model,
                    case,
                    prompts[case.prompt]["ids"],
                    answers[case.answer],
                    device,
                )
            port["network"][case.name] = found
            segments[f"network/{case.name}"] = peak.segment()
            v.print_progress(case.name, len(found["calls"]))
        first = v.network_cases(tiny)[0]
        with v.loud_out_of_memory("the determinism probe"):
            again = network_case(
                model,
                first,
                prompts[first.prompt]["ids"],
                answers[first.answer],
                device,
            )
        port["determinism"]["network"] = v.determinism_probe(
            port, "network", first.name, again["calls"]
        )
        for case in v.generation_cases(tiny):
            with v.loud_out_of_memory(f"the generation run {case.name}"):
                found = generation_run(
                    model, case, prompts[case.prompt]["ids"], end_id, device, tiny
                )
            port["generation"][case.name] = found
            segments[f"generation/{case.name}"] = peak.segment()
            v.print_progress(case.name, len(found["calls"]))
        first_run = v.generation_cases(tiny)[0]
        with v.loud_out_of_memory("the determinism probe"):
            repeated = generation_run(
                model, first_run, prompts[first_run.prompt]["ids"], end_id, device, tiny
            )
        port["determinism"]["generation"] = v.determinism_probe(
            port, "generation", first_run.name, repeated
        )
        segments["determinism"] = peak.segment()
        port["peak_memory"] = {"segments": segments, "overall": peak.overall}
    return port


def compare(args: argparse.Namespace) -> Path:
    v.check_offline()
    v.check_no_token()
    v.check_default_dtype()
    v.check_names()
    reference_path = (
        args.reference
        if args.reference.is_file()
        else args.reference / "reference.json"
    )
    reference = v.load_record(reference_path, "reference")
    code = v.check_clean(args.allow_dirty or args.tiny)
    record = (
        identity_of(reference_path)
        if args.tiny
        else check_registered_reference(reference_path, v.NAME)
    )
    output = v.check_output(args.output)
    v.set_torch_settings()
    device = v.device_for(args.tiny)
    check_against_reference(reference, args.tiny, device)
    port = run_port(args.tiny, code, device)
    port_path = output / "port.json"
    v.write_json(port_path, port)
    judged = v.judge(reference, port, args.tiny, record)
    result = {
        "schema": v.SCHEMA,
        "kind": "comparison",
        "name": v.NAME,
        "mode": port["mode"],
        "code": code,
        "environment": port["environment"],
        "reference": {
            "path": shown(reference_path),
            **record,
            "code": reference["code"],
            "weights": reference["weights"],
        },
        "port": {
            "path": shown(port_path),
            "sha256": v.file_sha256(port_path),
            "weights": port["weights"],
        },
        **judged,
        "observations": {
            "peak_memory": {
                "reference": reference.get("peak_memory"),
                "port": port["peak_memory"],
            },
        },
    }
    v.check_result(result)
    path = output / "comparison.json"
    v.write_json(path, result)
    for entry in judged["checks"] + judged["network"] + judged["generation"]:
        if entry["verdict"] == "fail":
            v.print_progress("fail", entry["item"], "; ".join(entry["reasons"]))
    if args.tiny:
        v.print_progress("tiny mode: a smoke run, not the registered comparison")
    elif code["allow_dirty"] or reference["code"].get("allow_dirty") is not False:
        v.print_progress(
            "--allow-dirty was given on a side: checks/clean_code fails and the "
            "overall verdict cannot pass; this is not the registered comparison"
        )
    v.print_progress(json.dumps(judged["summary"]["overall"]))
    return path


def _stage(
    command: Sequence[str], environment: Mapping[str, str] | None = None
) -> None:
    completed = subprocess.run(
        list(command), check=False, cwd=ROOT, env=dict(environment or os.environ)
    )
    if completed.returncode != 0:
        raise SystemExit(f"{command[-1]} failed with {completed.returncode}")


def smoke(args: argparse.Namespace) -> Path:
    """The ``smoke`` command: both commands in the tiny mode, each in its own
    process (the reference with ``--python``, the throwaway environment's)."""
    output = v.check_output(args.output)
    reference = output / "reference"
    with tempfile.TemporaryDirectory() as modules:
        environment = {**os.environ, "HF_MODULES_CACHE": modules, "HF_HUB_OFFLINE": "1"}
        _stage(
            [
                str(args.python),
                "-I",
                str(Path(__file__).parent / "generate_flung_8b_references.py"),
                "--tiny",
                "--publisher",
                str(args.publisher),
                "--output",
                str(reference),
            ],
            environment,
        )
    comparison = output / "comparison"
    _stage(
        [
            sys.executable,
            str(Path(__file__)),
            "compare",
            "--tiny",
            "--reference",
            str(reference),
            "--output",
            str(comparison),
        ]
    )
    path = comparison / "comparison.json"
    verdict = json.loads(path.read_text())["summary"]["overall"]["verdict"]
    if verdict != "pass":
        raise SystemExit(f"the smoke comparison did not pass: {verdict}")
    v.print_progress("smoke: pass")
    return path


def parser() -> argparse.ArgumentParser:
    main_parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = main_parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("compare")
    command.add_argument("--reference", type=Path, required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--tiny", action="store_true")
    command.add_argument("--allow-dirty", action="store_true")
    command.set_defaults(run=compare)
    smoke_command = commands.add_parser("smoke")
    smoke_command.add_argument("--publisher", type=Path, required=True)
    smoke_command.add_argument("--python", type=Path, required=True)
    smoke_command.add_argument("--output", type=Path, required=True)
    smoke_command.set_defaults(run=smoke)
    return main_parser


def main(argv: Sequence[str] | None = None) -> None:
    args = parser().parse_args(argv)
    run: Callable[[argparse.Namespace], object] = args.run
    run(args)


if __name__ == "__main__":
    main()
