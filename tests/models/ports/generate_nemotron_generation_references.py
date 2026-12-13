"""Record what the generation routine of Nemotron-Labs-Diffusion's publisher
(``generate`` of its model class) does on the fixed cases of
``nemotron_generation_cases.py``, for the comparison with
``NemotronDiffusionSampler`` (``compare_nemotron_generation.py``).

Like ``generate_nemotron_diffusion_references.py``, this script is not run by
the test suite: it loads the publisher's code shipped with the weights
(``trust_remote_code``), which DLMKit itself never does. The routine is
called as it is; this script only observes its model calls from outside,
with a forward pre-hook and a forward hook on the model, and copies none of
its code::

    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=<an empty directory> \\
    CUDA_VISIBLE_DEVICES="" <throwaway environment>/bin/python -I \\
        tests/models/ports/generate_nemotron_generation_references.py cpu \\
        --weights <directory of the published files> \\
        --tensors outputs/nemotron-generation/tensors \\
        --parts outputs/nemotron-generation/parts \\
        --output tests/models/ports/references [--runs <name>,<name>]

A set's runs may be split over several processes side by side, each given
some run names with ``--runs`` (each process keeps the set's own threads).
Each finished run is published as a part under ``--parts`` (outside the
repository or ignored by git, as the tensors), and its tensors under a file
name of their own; neither is ever replaced (a second process given the same
run is refused). Every existing part is checked against the current set
(its pin and digest, the run's fixed inputs and settings, the pinned
versions, weights and code, the set's threads) before a process started
again skips its run, and again when the same command with ``--assemble`` (no
model is loaded) writes the set's one record to ``--output``; a part that
does not fit, a missing part or an unexpected file is refused. This guards
against mistakes, not against deliberate re-recording: recording a run again
after deleting its part is not prevented by the tooling and is ruled out by
procedure (each fixed run is recorded once; a part is never deleted).

What the script checks, and refuses to run without: isolated interpreter
mode (``python -I``); ``HF_HUB_OFFLINE=1`` and ``TRANSFORMERS_OFFLINE=1``; no
Hugging Face token in the environment variables or readable by
``huggingface_hub``; the pinned Python, torch and transformers
(``PUBLISHER_ENVIRONMENT``); that it is not running in this repository's own
environment (an interpreter under the repository, or one that can import
``dlmkit``); the MD5 of the publisher's code files and the SHA-256 of each
safetensors file against the pinned values; that the tokenizer gives the
fixed prompt ids; that the tensors' directory is outside the repository or
ignored by git. For a fixed set, also: that the cases and this tooling are
committed and unchanged since the set's pinned commit
(``nemotron_generation_cases.pinned_commit``; the pins and, for sets other
than ``gpu-confirmation``, the GPU criterion may differ), that a stored
record of the set is of the same definition (its digest), for
``gpu-confirmation``, that the exploratory set's records exist and
``GPU_CONFIRMATION_CRITERION`` is set, and, for ``gpu-confirmation-2``, that
``GPU_CONFIRMATION_2_CRITERION`` is set and the pin has the port's change
among its ancestors.

For a set with a determinism probe (``probe``), that run is made a second
time in the same process after its own is kept, and the two are compared
(``determinism``: the calls, the SHA-256, dtype and shape of each call's
logits, the output and ``nfe``). For a set with diagnostics, the attention
operators and kernels of the first call of each route of a run are recorded
(``kernels``) from a separate replay of the run under the profiler, whose
logits are not kept; the replay stops once every route of the run has been
seen, and the layers' attention directions are put back as they were.

What the script does not check and remains the operator's responsibility:
that the environment is a throwaway one made for this run, that the process
has no network access (the offline variables only ask the libraries not to
connect), that no other credentials are reachable from it, and that the
publisher's code was read before it is run.

The first argument names a set of ``nemotron_generation_cases.py`` (``cpu``,
``cpu-2``, ``gpu-exploratory``, ``gpu-confirmation``, or a development set,
``smoke`` on the CPU or ``smoke-gpu`` on a GPU in bfloat16, whose output
belongs in ``outputs/``, not in the repository).

For each run it records the routine's output and ``nfe`` and, for each model
call in order, its kind (``prompt``: the causal call on the prompt that
fills the cache; ``block``: a bidirectional call on the block that reads the
cache without keeping it; ``commit``: the causal call on the block that keeps
it), the cache's length before the call, the call's input ids (with the
cache's history, enough to rebuild the state of every call) and a summary of
its logits (the SHA-256 of the whole tensor, its dtype and shape, the argmax
at every position, the values at a few fixed coordinates). The whole logits
tensors go to ``--tensors``, one safetensors file per run (key
``call_NNNN``). The repository gets the JSON file only.
"""

import argparse
import dataclasses
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file
from transformers import AutoModel, PreTrainedTokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nemotron_generation_cases as cases
import nemotron_generation_guard as guard
from generate_references import environment, sha256

SAMPLES_PER_CALL = 8
TOKEN_VARIABLES = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN")


def check_environment() -> None:
    """Isolated mode, offline variables, no Hugging Face token, the pinned
    versions, and not this repository's own environment."""
    problems = []
    if not sys.flags.isolated:
        problems.append("run with python -I (isolated mode)")
    for variable in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        if os.environ.get(variable) != "1":
            problems.append(f"set {variable}=1")
    for variable in TOKEN_VARIABLES:
        if os.environ.get(variable):
            problems.append(f"unset {variable}")
    from huggingface_hub import get_token

    if get_token() is not None:
        problems.append("a Hugging Face token is readable; point HF_HOME elsewhere")
    if Path(sys.prefix).resolve().is_relative_to(guard.ROOT) or (
        importlib.util.find_spec("dlmkit") is not None
    ):
        problems.append("this is the repository's environment, not a throwaway one")
    try:
        guard.check_versions(
            {
                "python": guard.python_version(),
                "torch": importlib.metadata.version("torch"),
                "transformers": importlib.metadata.version("transformers"),
            },
            cases.PUBLISHER_ENVIRONMENT,
        )
    except guard.Refused as refused:
        problems.append(str(refused))
    if problems:
        raise SystemExit("environment: " + "; ".join(problems))


def check_files(weights: Path) -> dict[str, Any]:
    """The pinned code and weights, by hash."""
    found: dict[str, Any] = {"code_md5": {}, "weights_sha256": {}}
    for name, expected in cases.CODE_MD5.items():
        digest = hashlib.md5((weights / name).read_bytes()).hexdigest()
        if digest != expected:
            raise SystemExit(f"{name}: MD5 {digest}, pinned {expected}")
        found["code_md5"][name] = digest
    found["weights_sha256"] = guard.check_weights(weights)
    return found


def check_prompts(tokenizer: Any, runs: tuple[cases.Run, ...]) -> None:
    """The tokenizer gives the fixed ids of every prompt used."""
    for run in runs:
        prompt = cases.prompt_of(run)
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt.question}],
            add_generation_prompt=True,
            tokenize=False,
        )
        ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        if tuple(ids) != prompt.input_ids:
            raise SystemExit(f"prompt {run.prompt}: the tokenizer gives {ids}")


def summarise(logits: torch.Tensor, call: int) -> dict[str, Any]:
    """The SHA-256 of the whole tensor, its argmax at every position and its
    values at a few coordinates drawn from a generator seeded by the call's
    index."""
    _, length, vocab = logits.shape
    g = torch.Generator().manual_seed(call)
    positions = torch.randint(0, length, (SAMPLES_PER_CALL,), generator=g)
    tokens = torch.randint(0, vocab, (SAMPLES_PER_CALL,), generator=g)
    values = logits.detach().float().cpu()
    return {
        "shape": list(logits.shape),
        "dtype": str(logits.dtype).removeprefix("torch."),
        "sha256": sha256(logits),
        "argmax": logits.argmax(-1).cpu().tolist(),
        "samples": [
            [0, int(p), int(v), float(values[0, p, v])]
            for p, v in zip(positions.tolist(), tokens.tolist(), strict=True)
        ],
    }


class Observer:
    """Hooks on the publisher's model that record each call of a run."""

    def __init__(self, model: Any) -> None:
        self.model = model
        self.calls: list[dict[str, Any]] = []
        self.tensors: dict[str, torch.Tensor] = {}
        self._pending: dict[str, Any] | None = None
        self._handles = [
            model.register_forward_pre_hook(self._before, with_kwargs=True),
            model.register_forward_hook(self._after, with_kwargs=True),
        ]

    def reset(self) -> None:
        self.calls, self.tensors, self._pending = [], {}, None

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()

    def _directions(self) -> list[bool]:
        return [
            bool(layer.self_attn.diffusion_lm) for layer in self.model.encoder.layers
        ]

    def _before(self, module: Any, args: Any, kwargs: dict[str, Any]) -> None:
        ids = args[0] if args else kwargs["input_ids"]
        cache = kwargs.get("past_key_values")
        if cache is None:
            kind, cached = "prompt", 0
        else:
            kind = "commit" if kwargs.get("use_cache") else "block"
            cached = int(cache.get_seq_length())
        directions = set(self._directions())
        assert len(directions) == 1, "the layers' attention directions differ"
        self._pending = {
            "kind": kind,
            "cache_length": cached,
            "input_ids": ids[0].tolist(),
            "use_cache": bool(kwargs.get("use_cache")),
            "use_causal_mask": bool(kwargs.get("use_causal_mask", False)),
            "bidirectional": directions.pop(),
        }

    def _after(
        self, module: Any, args: Any, kwargs: dict[str, Any], output: Any
    ) -> None:
        assert self._pending is not None
        index = len(self.calls)
        logits = output.logits.detach()
        assert logits.shape[0] == 1, "the comparison runs one row"
        call = {**self._pending, "logits": summarise(logits, index)}
        self._pending = None
        self.calls.append(call)
        self.tensors[f"call_{index:04d}"] = logits.cpu().contiguous()


# Names of the operators and kernels that compute attention (as the
# comparison's ``attention_kernels``).
ATTENTION_NAMES = ("attention", "attn", "sdpa", "flash", "fmha", "softmax")


def route_of(kind: str, cache_length: int, length: int) -> str | None:
    """The route of a call (``GPU_CONFIRMATION_2_ROUTES``), as the
    comparison's ``route_of`` reads it."""
    if kind == "prompt":
        return "prompt"
    if length == 1:
        return "single_query"
    if kind == "block":
        return "all_keys_block"
    if kind == "commit" and cache_length > 0:
        return "causal_after_cache"
    return None


class StopReplay(Exception):
    """Ends a profiled replay once every route it was asked for is seen."""


class KernelObserver:
    """Hooks that profile the first call of each route of a replay and stop
    it once every route in ``wanted`` has been seen."""

    def __init__(self, model: Any, wanted: set[str]) -> None:
        self.model, self.wanted = model, wanted
        self.found: dict[str, Any] = {}
        self.index = 0
        self._profiler: Any = None
        self._route: str | None = None
        self._handles = [
            model.register_forward_pre_hook(self._before, with_kwargs=True),
            model.register_forward_hook(self._after, with_kwargs=True),
        ]

    def remove(self) -> None:
        for handle in self._handles:
            handle.remove()

    def _before(self, module: Any, args: Any, kwargs: dict[str, Any]) -> None:
        ids = args[0] if args else kwargs["input_ids"]
        cache = kwargs.get("past_key_values")
        if cache is None:
            kind, cached = "prompt", 0
        else:
            kind = "commit" if kwargs.get("use_cache") else "block"
            cached = int(cache.get_seq_length())
        route = route_of(kind, cached, int(ids.shape[1]))
        self._route = None
        if route is not None and route not in self.found:
            from torch.profiler import ProfilerActivity, profile

            activities = [ProfilerActivity.CPU]
            if torch.cuda.is_available():
                activities.append(ProfilerActivity.CUDA)
            self._route = route
            self._profiler = profile(activities=activities)
            self._profiler.start()
            self.found[route] = {"call": self.index, "kind": kind}

    def _after(
        self, module: Any, args: Any, kwargs: dict[str, Any], output: Any
    ) -> None:
        self.index += 1
        if self._route is None:
            return
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._profiler.stop()
        names: list[str] = []
        for event in self._profiler.events():
            name = str(event.name)
            if any(part in name.lower() for part in ATTENTION_NAMES) and (
                name not in names
            ):
                names.append(name)
        self.found[self._route]["kernels"] = names
        self._route = None
        if set(self.found) >= self.wanted:
            raise StopReplay


def routine_kernels(
    model: Any, calls: list[dict[str, Any]], generate: Any
) -> dict[str, Any]:
    """The attention operators and kernels of the first call of each route
    of a run, from a separate replay of the run (``generate``) whose logits
    are not kept; it stops once every route of the run's ``calls`` has been
    seen, and the layers' attention directions are put back as they were."""
    wanted = {
        route
        for call in calls
        if (
            route := route_of(
                call["kind"], call["cache_length"], len(call["input_ids"])
            )
        )
        is not None
    }
    layers = [layer.self_attn for layer in model.encoder.layers]
    directions = [attention.diffusion_lm for attention in layers]
    observer = KernelObserver(model, wanted)
    try:
        generate()
    except StopReplay:
        pass
    finally:
        observer.remove()
        for attention, direction in zip(layers, directions, strict=True):
            attention.diffusion_lm = direction
    return {"replay": "separate, logits not compared", "routes": observer.found}


def routine_determinism(
    first: list[dict[str, Any]],
    first_output: list[int],
    first_nfe: int,
    again: list[dict[str, Any]],
    again_output: list[int],
    again_nfe: int,
) -> dict[str, Any]:
    """The run made again in the same process against the first: its calls
    and the bits of their logits (by the SHA-256, dtype and shape of each
    whole tensor), its output and its nfe."""

    def key(call: dict[str, Any]) -> tuple[Any, ...]:
        return (call["kind"], call["cache_length"], tuple(call["input_ids"]))

    def bits(call: dict[str, Any]) -> tuple[Any, ...]:
        logits = call["logits"]
        return (logits["sha256"], logits["dtype"], tuple(logits["shape"]))

    same_calls = [key(c) for c in first] == [key(c) for c in again]
    equal = sum(bits(a) == bits(b) for a, b in zip(first, again, strict=False))
    return {
        "repeated": True,
        "calls": len(first),
        "calls_again": len(again),
        "same_calls": same_calls,
        "calls_bit_equal": equal,
        "output_equal": first_output == again_output,
        "nfe_equal": first_nfe == again_nfe,
        "bit_for_bit": same_calls
        and equal == len(first)
        and first_output == again_output
        and first_nfe == again_nfe,
    }


def check_calls(calls: list[dict[str, Any]]) -> None:
    """The calls are of the shapes the comparison assumes: a causal prompt
    call first, then block and commit calls whose inputs continue the
    cache's history, bidirectional for a block call and causal otherwise."""
    history: list[int] = []
    for index, call in enumerate(calls):
        assert (call["kind"] == "prompt") == (index == 0), index
        assert call["cache_length"] == len(history), index
        assert call["bidirectional"] == (call["kind"] == "block"), index
        assert call["use_causal_mask"] == (call["kind"] != "block"), index
        if call["kind"] != "block":
            history += call["input_ids"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("set", choices=[*cases.SETS, *cases.DEVELOPMENT_SETS])
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--tensors", type=Path, required=True)
    parser.add_argument("--parts", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--runs", help="comma-separated run names of the set (default: all)"
    )
    parser.add_argument(
        "--assemble",
        action="store_true",
        help="build the set's record from the parts of all its runs",
    )
    args = parser.parse_args()
    case_set = cases.case_set(args.set)
    fixed = cases.is_fixed(args.set)
    try:
        if not args.assemble:
            check_environment()
        tensor_root = guard.check_tensor_path(args.tensors)
        parts = guard.check_tensor_path(args.parts)
        digest = None
        out, _ = guard.record_paths(args.output, args.set)
        if fixed:
            guard.check_pinned(cases.pinned_commit(args.set), args.set)
            guard.check_confirmation_order(
                args.set,
                cases.GPU_CONFIRMATION_CRITERION,
                guard.record_paths(args.output, "gpu-exploratory"),
            )
            guard.check_second_confirmation(
                args.set,
                cases.pinned_commit(args.set),
                cases.GPU_CONFIRMATION_2_CRITERION,
            )
            digest = guard.set_digest(args.set)
            if out.is_file():
                guard.check_digest(json.loads(out.read_text()), args.set)
        if args.assemble:
            record = guard.assemble(parts, "record", args.set)
            if fixed:
                guard.check_digest(record, args.set)
            if record["dlmkit_commit"] != (
                cases.pinned_commit(args.set) if fixed else None
            ):
                raise guard.Refused("the parts were not made at the set's pin")
            guard.write_json(out, record)
            print("wrote", out)
            return
        selected = guard.select_runs(args.set, args.runs)
        pending = guard.pending_runs(parts, "record", args.set, selected)
        if not pending:
            print("every selected run has its part")
            return
        files = check_files(args.weights)
    except guard.Refused as refused:
        raise SystemExit(f"refused: {refused}") from None
    # The class the published tokenizer_config.json names, read directly so
    # that loading the tokenizer runs no code from the repository.
    tokenizer = PreTrainedTokenizerFast.from_pretrained(args.weights)
    check_prompts(tokenizer, case_set.runs)

    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[case_set.dtype]
    if case_set.threads is not None:
        torch.set_num_threads(case_set.threads)
    model = AutoModel.from_pretrained(
        args.weights,
        trust_remote_code=True,
        dtype=dtype,
        use_safetensors=True,
        attn_implementation=cases.ATTENTION_IMPLEMENTATION,
    )
    model = model.to(case_set.device).eval()
    assert model.config._attn_implementation == cases.ATTENTION_IMPLEMENTATION
    assert model.mask_token_id == cases.MASK_TOKEN_ID

    header = {
        "model": cases.NAME,
        "repository": cases.REPOSITORY,
        "revision": cases.REVISION,
        "routine": cases.ROUTINE,
        "set": args.set,
        "fixed": fixed,
        "set_digest": digest,
        "dlmkit_commit": cases.pinned_commit(args.set) if fixed else None,
        "device": case_set.device,
        "dtype": case_set.dtype,
        "attention_implementation": model.config._attn_implementation,
        "training": model.training,
        "environment": environment(case_set.device),
        **files,
        "eos_token_id": cases.EOS_TOKEN_ID,
    }
    observer = Observer(model)
    tensors = tensor_root / args.set
    tensors.mkdir(parents=True, exist_ok=True)
    for run in case_set.runs:
        if run.name not in pending:
            continue
        setting = cases.setting_of(run)
        prompt = torch.tensor([cases.prompt_of(run).input_ids], device=case_set.device)

        def generate(
            setting: cases.Setting = setting,
            run: cases.Run = run,
            prompt: torch.Tensor = prompt,
        ) -> Any:
            if setting.seed is not None:
                torch.manual_seed(setting.seed)
            return model.generate(
                prompt,
                max_new_tokens=run.max_new_tokens,
                block_length=setting.block_length,
                threshold=setting.threshold,
                temperature=setting.temperature,
                eos_token_id=cases.EOS_TOKEN_ID,
            )

        observer.reset()
        output, nfe = generate()
        check_calls(observer.calls)
        # A name of its own for each attempt: a published tensor file is
        # never replaced, whatever another process does with the same run.
        path = guard.publish_new(
            tensors / f"{run.name}.{uuid.uuid4().hex[:12]}.safetensors",
            lambda temporary: save_file(observer.tensors, str(temporary)),
        )
        output_ids = output[0].tolist()
        calls = observer.calls
        extra: dict[str, Any] = {}
        if run.name == case_set.probe:
            # The run again, in the same process, after its own is kept.
            observer.reset()
            again, again_nfe = generate()
            extra["determinism"] = routine_determinism(
                calls,
                output_ids,
                int(nfe),
                observer.calls,
                again[0].tolist(),
                int(again_nfe),
            )
        if case_set.diagnostics:
            observer.reset()
            extra["kernels"] = routine_kernels(model, calls, generate)
        record_run = {
            "name": run.name,
            "prompt": run.prompt,
            "setting": run.setting,
            "setting_values": dataclasses.asdict(setting),
            "max_new_tokens": run.max_new_tokens,
            "input_ids": list(cases.prompt_of(run).input_ids),
            "output_ids": output_ids,
            "nfe": int(nfe),
            "text": tokenizer.decode(output_ids[prompt.shape[1] :]),
            "tensors": path.name,
            "calls": calls,
            **extra,
        }
        guard.write_part(parts, "record", args.set, header, record_run)
        print(run.name, "nfe", int(nfe), "calls", len(calls), flush=True)
    observer.remove()


if __name__ == "__main__":
    main()
