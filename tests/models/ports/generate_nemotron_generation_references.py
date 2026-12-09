"""Record what the generation routine of Nemotron-Labs-Diffusion's publisher
(``generate`` of its model class) does on the fixed cases of
``nemotron_generation_cases.py``, for the comparison with
``NemotronDiffusionSampler`` (``compare_nemotron_generation.py``).

Like ``generate_nemotron_diffusion_references.py``, this script is not run by
the test suite and does not run in this repository's environment: it loads
the publisher's code shipped with the weights (``trust_remote_code``), which
DLMKit itself never does. The routine is called as it is; this script only
observes its model calls from outside, with a forward pre-hook and a forward
hook on the model, and copies none of its code. Run it after reading that
code, in a throwaway environment with the transformers of the published
``config.json`` and the torch of this repository's lock file (the versions
in ``PUBLISHER_ENVIRONMENT``), offline, with no credentials, in isolated
mode::

    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=<an empty directory> \\
    CUDA_VISIBLE_DEVICES="" python -I \\
        tests/models/ports/generate_nemotron_generation_references.py cpu \\
        --weights <directory of the published files> \\
        --tensors outputs/nemotron-generation/tensors \\
        --output tests/models/ports/references

The first argument names a set of ``nemotron_generation_cases.py`` (``cpu``,
``gpu-exploratory``, ``gpu-confirmation``, or the development set ``smoke``,
whose output belongs in ``outputs/``, not in the repository). Before loading
anything, the script checks the environment (isolated mode, offline
variables, no Hugging Face token, the pinned versions), the MD5 of the
publisher's code files and the SHA-256 of each safetensors file against the
pinned values, and that the tokenizer gives the fixed prompt ids.

For each run it records the routine's output and ``nfe`` and, for each model
call in order, its kind (``prompt``: the causal call on the prompt that
fills the cache; ``block``: a bidirectional call on the block that reads the
cache without keeping it; ``commit``: the causal call on the block that keeps
it), the cache's length before the call, the call's input ids (with the
cache's history, enough to rebuild the state of every call) and a summary of
its logits (the SHA-256 of the whole tensor, the argmax at every position,
the values at a few fixed coordinates). The whole logits tensors go to
``--tensors``, one safetensors file per run (key ``call_NNNN``); keep them out
of the repository (``outputs/`` is ignored by git). The repository gets the
JSON file only.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import save_file
from transformers import AutoModel, PreTrainedTokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nemotron_generation_cases as cases
from generate_references import environment, sha256

SAMPLES_PER_CALL = 8
TOKEN_VARIABLES = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN")


def check_environment() -> None:
    """Isolated mode, offline, no credentials, the pinned versions."""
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
    for package in ("torch", "transformers"):
        found = importlib.metadata.version(package).split("+")[0]
        if found != cases.PUBLISHER_ENVIRONMENT[package]:
            problems.append(
                f"{package} {found} instead of {cases.PUBLISHER_ENVIRONMENT[package]}"
            )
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
    present = sorted(path.name for path in weights.glob("*.safetensors"))
    if present != sorted(cases.WEIGHTS_SHA256):
        raise SystemExit(f"safetensors files {present}, pinned {cases.WEIGHTS_SHA256}")
    for name, expected in cases.WEIGHTS_SHA256.items():
        digest = hashlib.sha256()
        with (weights / name).open("rb") as handle:
            while chunk := handle.read(1 << 24):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise SystemExit(f"{name}: SHA-256 {digest.hexdigest()}, pinned {expected}")
        found["weights_sha256"][name] = expected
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
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    case_set = cases.case_set(args.set)

    check_environment()
    files = check_files(args.weights)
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

    observer = Observer(model)
    tensors = args.tensors / args.set
    tensors.mkdir(parents=True, exist_ok=True)
    runs = []
    for run in case_set.runs:
        setting = cases.setting_of(run)
        prompt = torch.tensor([cases.prompt_of(run).input_ids], device=case_set.device)
        observer.reset()
        if setting.seed is not None:
            torch.manual_seed(setting.seed)
        output, nfe = model.generate(
            prompt,
            max_new_tokens=run.max_new_tokens,
            block_length=setting.block_length,
            threshold=setting.threshold,
            temperature=setting.temperature,
            eos_token_id=cases.EOS_TOKEN_ID,
        )
        check_calls(observer.calls)
        path = tensors / f"{run.name}.safetensors"
        save_file(observer.tensors, str(path))
        output_ids = output[0].tolist()
        runs.append(
            {
                "name": run.name,
                "prompt": run.prompt,
                "setting": run.setting,
                "max_new_tokens": run.max_new_tokens,
                "input_ids": list(cases.prompt_of(run).input_ids),
                "output_ids": output_ids,
                "nfe": int(nfe),
                "text": tokenizer.decode(output_ids[prompt.shape[1] :]),
                "tensors": path.name,
                "calls": observer.calls,
            }
        )
        print(run.name, "nfe", int(nfe), "calls", len(observer.calls), flush=True)
    observer.remove()

    record = {
        "model": cases.NAME,
        "repository": cases.REPOSITORY,
        "revision": cases.REVISION,
        "routine": cases.ROUTINE,
        "set": args.set,
        "fixed": cases.is_fixed(args.set),
        "device": case_set.device,
        "dtype": case_set.dtype,
        "attention_implementation": model.config._attn_implementation,
        "training": model.training,
        "environment": environment(case_set.device),
        **files,
        "eos_token_id": cases.EOS_TOKEN_ID,
        "runs": runs,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    out = args.output / f"{cases.NAME}.generation.{args.set}.json"
    text = json.dumps(record, indent=1)
    # Innermost lists of numbers on one line each, to keep the file short.
    text = re.sub(r"\[[^\[\]{}\"]*\]", lambda m: re.sub(r"\s+", "", m.group()), text)
    out.write_text(text + "\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
