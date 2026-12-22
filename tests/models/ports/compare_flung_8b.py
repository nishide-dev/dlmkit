"""Compare DLMKit's FLUNG 8B port with the publisher's code on the published
weights, from the record of ``generate_flung_8b_references.py``. The cases,
the judgement and the guards are in ``flung_validation.py``.

Not run by the test suite (its tests run the ``compare`` command in the tiny
mode). It runs in this repository's environment, from the repository root,
on one GPU, after the reference run (the two sides never hold the device at
once)::

    CUDA_VISIBLE_DEVICES=<one device> HF_HUB_OFFLINE=1 uv run --locked python \\
        tests/models/ports/compare_flung_8b.py compare \\
        --reference outputs/flung-8b/reference --output outputs/flung-8b/comparison

``compare`` loads the port with ``DiffusionLanguageModel.from_pretrained``
at the pinned revision from the local Hub cache in bfloat16 on the one
visible GPU (``device_map``), the tokenizer the way DLMKit documents it
(``Qwen2Tokenizer``, the format's ``tokenizer_class``, and
``apply_chat_template``), and makes the calls of the reference's cases with
the port's sampler (``FLUNGBlockSampler``; the network cases through its
run's own write and call, under its autocast), recording each
``model.predict`` call. It refuses to run without ``HF_HUB_OFFLINE=1``, with
a Hub token in the environment, with a ``model.safetensors`` other than the
pinned one, with more than one visible GPU, on a reference of another schema
or mode, in an environment other than the reference's (library versions,
the GPU's model, CUDA, cuDNN, the CPU capability) or with other torch
settings, on code that differs from the reference's commit under the code
paths (``--allow-dirty`` runs anyway and records it), or into an output
directory that is not new or empty, or that git tracks.

It writes ``port.json`` (what the port computed, in the reference's form) and
``comparison.json`` (every judged item and observation, and the summary).
The judgement (no tolerance; ``flung_validation.py``):

- ``checks``: the prompts' ids, the written block's ids and the end token's
  id (the port's tokenizer against the publisher's); the SHA-256 of every
  loaded tensor, by published name; the generator's first draw on the
  device; the autocast in effect; the port's default sampler against the
  checkpoint's generation settings; the determinism of each side (a case and
  a run made twice);
- ``network``: every call of every network case, its kind, positions,
  inputs, logits, the keys and values of every layer, the attention's
  layouts and the estimate made from its logits; and the number of calls;
- ``generation``: every run's tokens, length, calls by kind and block,
  number of calls, and every call's inputs and logits, every estimate and
  every table.

A missing call, case or run on either side fails; nothing is skipped. The
observations are the kernels torch's dispatch chooses for the attention, the
output dtypes inside the calls, how each run ended and how many blocks the
early stop ended, and the peak memory.

``smoke`` runs both commands in the tiny mode, each in its own process:
the reference with the throwaway environment's Python (``--python``) on the
publisher's files (``--publisher``), then ``compare``; it needs the
publisher's files and that environment, which the test suite does not have,
so the suite runs ``compare --tiny`` on a committed tiny reference record
(``references/flung-8b-validation.tiny.json``).
"""

import argparse
import contextlib
import itertools
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Callable, Generator, Mapping, Sequence
from pathlib import Path
from typing import Any
from unittest import mock

import torch
from safetensors import safe_open
from torch import Tensor
from transformers import DynamicCache

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dlmkit.models import DiffusionLanguageModel  # noqa: E402
from dlmkit.models.flung.published import (  # noqa: E402
    FLUNG_IGNORED_KEYS,
    FLUNG_KEY_MAPPING,
)
from dlmkit.samplers import FLUNGBlockSampler, default_sampler, flung_block  # noqa: E402
from dlmkit.samplers.base import Canvas  # noqa: E402
from dlmkit.types import DiffusionState  # noqa: E402
from tests.models.ports import flung_validation as v  # noqa: E402

DTYPE = torch.bfloat16
TINY_REFERENCE = Path(__file__).parent / "references" / "flung-8b-validation.tiny.json"


# --- loading ----------------------------------------------------------------------


def cached_weights() -> Path:
    """The pinned ``model.safetensors`` in the local Hub cache.

    Raises:
        SystemExit: If it is not there.
    """
    from huggingface_hub import try_to_load_from_cache

    found = try_to_load_from_cache(v.REPOSITORY, v.WEIGHT_FILE, revision=v.REVISION)
    if not isinstance(found, str):
        raise SystemExit(
            f"{v.WEIGHT_FILE} of the pinned revision is not in the Hub cache"
        )
    return Path(found)


def load_port(
    tiny: bool, device: torch.device, directory: Path
) -> tuple[DiffusionLanguageModel, Path, dict[str, Any]]:
    """The port, the weights file it read and what the file is."""
    if tiny:
        digest = v.write_tiny_checkpoint(directory)
        model = DiffusionLanguageModel.from_pretrained(directory, dtype=DTYPE)
        model = model.to(device)
        path = directory / v.WEIGHT_FILE
        weights: dict[str, Any] = {
            "file": v.WEIGHT_FILE,
            "sha256": digest,
            "tiny": True,
        }
    else:
        path = cached_weights()
        weights = v.check_weight_file(path)
        model = DiffusionLanguageModel.from_pretrained(
            v.REPOSITORY, revision=v.REVISION, dtype=DTYPE, device_map={"": str(device)}
        )
        origin = model.checkpoint_origin
        # Not ``verified``: that also requires the checkpoint to be
        # output-validated, which this comparison decides.
        if origin is None or origin.checkpoint != v.NAME or origin.commit != v.REVISION:
            raise SystemExit(
                f"the loaded files are not those of the known checkpoint {v.NAME}"
            )
    model.eval()
    v.check_placed(v.placement(model, device))
    return model, path, weights


def port_name(published: str) -> str | None:
    """The name of a published tensor in the composed model (the format's
    ``key_mapping``; ``None`` for an ignored tensor)."""
    if published in FLUNG_IGNORED_KEYS:
        return None
    for pattern, replacement in FLUNG_KEY_MAPPING.items():
        if re.search(pattern, published):
            return re.sub(pattern, replacement, published)
    raise SystemExit(f"the published tensor {published} has no name in the port")


def tensor_hashes(model: DiffusionLanguageModel, path: Path) -> dict[str, str]:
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
    """The port's tokenizer behind ``Tokenizer``: transformers' class the
    format names, with ``apply_chat_template``."""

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
    model: DiffusionLanguageModel, attention: list[dict[str, Any]], with_cache: bool
) -> Generator[dict[str, list[dict[str, Any]]]]:
    """Record every ``model.predict`` call in the reference's form (the
    positions it computes, its inputs there as the port presents them, its
    logits, with ``with_cache`` the keys and values each layer computed and
    the attention's layouts), every estimate and every table the sampler
    makes."""
    record: dict[str, list[dict[str, Any]]] = {
        "calls": [],
        "estimates": [],
        "tables": [],
    }
    predict = model.predict

    def recorded_predict(
        state: DiffusionState, *, cache: DynamicCache, commit_until: int | None = None
    ) -> Any:
        attention.clear()
        start = cache.get_seq_length()
        computed: list[dict[str, Any]] = []
        update = cache.update

        def recorded_update(
            keys: Tensor, values: Tensor, *args: Any, **kwargs: Any
        ) -> Any:
            computed.append({"keys": v.describe(keys), "values": v.describe(values)})
            return update(keys, values, *args, **kwargs)

        with mock.patch.object(cache, "update", recorded_update):
            prediction = predict(state, cache=cache, commit_until=commit_until)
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
        out = normalized(*args, **kwargs)
        record["tables"].append(
            {"probabilities_dtype": v.dtype_name(out.dtype), "table": v.describe(out)}
        )
        return out

    with (
        mock.patch.object(model, "predict", recorded_predict),
        mock.patch.object(flung_block, "_expected_state", recorded_expected),
        mock.patch.object(flung_block, "_normalized_table", recorded_table),
    ):
        yield record


def projections(model: DiffusionLanguageModel) -> list[Any]:
    """The attention's output projection of every layer."""
    network = model.network
    count = len(list(network.get_submodule("blocks").children()))
    return [network.get_submodule(f"blocks.{i}.attention_out") for i in range(count)]


def network_case(
    model: DiffusionLanguageModel,
    case: v.NetworkCase,
    ids: list[int],
    answer: list[int],
    device: torch.device,
) -> dict[str, Any]:
    """The calls of one network case, made by the port's sampler's run (its
    write of clean tokens and its call of a step) under its autocast."""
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


def sampler_for(
    model: DiffusionLanguageModel, overrides: Mapping[str, int], end_id: int
) -> FLUNGBlockSampler:
    """The port's default sampler with the run's settings (and the run's end
    token, which the tiny run gives)."""
    default = default_sampler(model)
    if not isinstance(default, FLUNGBlockSampler):
        raise SystemExit(f"the port's default sampler is {type(default).__name__}")
    return FLUNGBlockSampler(
        overrides.get("steps", default.steps),
        stable_stop=overrides.get("stable_stop", default.stable_stop),
        temperature=default.temperature,
        top_p=default.top_p,
        max_new_tokens=overrides.get("max_new_tokens", default.max_new_tokens),
        eos_token_id=end_id,
        pad_token_id=default.pad_token_id,
    )


def generation_run(
    model: DiffusionLanguageModel,
    reference: Mapping[str, Any],
    ids: list[int],
    end_id: int,
    device: torch.device,
) -> dict[str, Any]:
    """One run of the port's sampler with the reference run's settings and
    seed, on the port's prompt ids."""
    sampler = sampler_for(model, reference["overrides"], end_id)
    seed = int(reference["result"]["settings"]["seed"])
    generator = torch.Generator(device=device).manual_seed(seed)
    prompt = torch.tensor(ids, dtype=torch.long, device=device)[None]
    width = len(ids) + v.budget(len(ids), sampler.max_new_tokens)
    with torch.no_grad(), probes(model, [], with_cache=False) as record:
        output = sampler.sample(
            model, prompt_ids=prompt, seq_len=width, generator=generator
        )
    if output.lengths is None:
        raise SystemExit("the sampler returned no lengths")
    return {
        "prompt_ids": ids,
        "seed": seed,
        "tokens": output.tokens[0].tolist(),
        "length": int(output.lengths[0]),
        "nfe": int(output.nfe) if output.nfe is not None else None,
        **record,
    }


# --- judging ------------------------------------------------------------------------


def observation(name: str, **details: Any) -> dict[str, Any]:
    return {
        "item": name,
        "checks": {},
        "role": "observation",
        "verdict": None,
        "reasons": [],
        **details,
    }


def defaults_match(
    model: DiffusionLanguageModel, reference: Mapping[str, Any], tiny: bool
) -> dict[str, bool]:
    """The port's default sampler against the publisher's generation
    settings (and its end and padding tokens against the publisher's, on the
    published weights)."""
    default = default_sampler(model)
    config = reference["generation_config"]
    checks = {
        field: getattr(default, field, None) == config[field]
        for field in ("steps", "stable_stop", "temperature", "top_p", "max_new_tokens")
    }
    checks["seed"] = config["seed"] == v.SEED
    if not tiny:
        checks["eos_token_id"] = (
            getattr(default, "eos_token_id", None) == reference["end_id"]
        )
        checks["pad_token_id"] = getattr(default, "pad_token_id", None) == v.PADDING
    return checks


def judge_checks(
    port: Mapping[str, Any],
    reference: Mapping[str, Any],
    model: DiffusionLanguageModel,
    tiny: bool,
) -> list[dict[str, Any]]:
    items = []
    for name, prompt in reference["prompts"].items():
        found = port["prompts"].get(name)
        items.append(
            v.item(
                f"checks/prompt/{name}",
                {"ids_equal": found is not None and found["ids"] == prompt["ids"]},
                length=prompt["length"],
                first_differing_index=None
                if found is None
                else v.first_difference(prompt["ids"], found["ids"]),
            )
        )
    for name, ids in reference["answers"].items():
        items.append(
            v.item(
                f"checks/answer/{name}", {"ids_equal": port["answers"].get(name) == ids}
            )
        )
    items.append(
        v.item("checks/end_token", {"id_equal": port["end_id"] == reference["end_id"]})
    )
    names = sorted(port["tensors"])
    held = reference["tensors"]
    differing = [name for name in names if held.get(name) != port["tensors"][name]]
    items.append(
        v.item(
            "checks/weights",
            {"every_tensor_present": bool(names), "every_tensor_equal": not differing},
            tensors=len(names),
            differing=differing[:10],
        )
    )
    items.append(
        v.item(
            "checks/generator",
            {"first_draw_equal": port["generator"] == reference["generator"]},
        )
    )
    autocast = port["autocast"]
    items.append(
        v.item(
            "checks/autocast",
            {
                "equal": autocast == reference["autocast"],
                "enabled": bool(autocast["enabled"]),
                "bfloat16": autocast["dtype"] == "bfloat16",
            },
            port=autocast,
            reference=reference["autocast"],
        )
    )
    items.append(
        v.item("checks/sampler_defaults", defaults_match(model, reference, tiny))
    )
    for side, record in (("reference", reference), ("port", port)):
        for kind in ("network", "generation"):
            probe = record["determinism"].get(kind)
            items.append(
                v.item(
                    f"checks/determinism/{side}/{kind}",
                    {"repeated_equal": bool(probe and probe["equal"])},
                    case=None if probe is None else probe["case"],
                )
            )
    return items


def judge_network(
    port: Mapping[str, Any], reference: Mapping[str, Any]
) -> list[dict[str, Any]]:
    items = []
    for name, case in reference["network"].items():
        found = port["network"].get(name)
        ref_calls = case["calls"]
        port_calls = [] if found is None else found["calls"]
        items.append(
            v.item(
                f"network/{name}/calls",
                {
                    "case_present": found is not None,
                    "count_equal": len(ref_calls) == len(port_calls),
                },
                reference=len(ref_calls),
                port=len(port_calls),
            )
        )
        for index, (a, b) in enumerate(itertools.zip_longest(ref_calls, port_calls)):
            shown_call = a if a is not None else b
            label = f"{shown_call['kind']}@{shown_call['positions'][0]}"
            items.append(
                v.item(f"network/{name}/{index:03d}/{label}", v.compare_call(a, b))
            )
        items.append(
            observation(
                f"network/{name}/kernels",
                reference=[
                    [entry.get("backend") for entry in call.get("attention", [])]
                    for call in ref_calls[:1]
                ],
                port=[
                    [entry.get("backend") for entry in call.get("attention", [])]
                    for call in port_calls[:1]
                ],
                reference_all=sorted(
                    {
                        str(e.get("backend"))
                        for c in ref_calls
                        for e in c.get("attention", [])
                    }
                ),
                port_all=sorted(
                    {
                        str(e.get("backend"))
                        for c in port_calls
                        for e in c.get("attention", [])
                    }
                ),
            )
        )
        items.append(
            observation(
                f"network/{name}/dtypes",
                reference=case["census"],
                port=None if found is None else found["census"],
            )
        )
    for name in sorted(set(port["network"]) - set(reference["network"])):
        items.append(v.item(f"network/{name}/calls", {"case_present": False}))
    return items


def judge_generation(
    port: Mapping[str, Any], reference: Mapping[str, Any]
) -> list[dict[str, Any]]:
    items = []
    for name, run in reference["generation"].items():
        found = port["generation"].get(name)
        if found is None:
            items.append(v.item(f"generation/{name}", {"run_present": False}))
            continue
        judged = v.compare_generation(run, found, v.PADDING)
        checks = {
            "run_present": True,
            "prompt_equal": found["prompt_ids"] == run["prompt_ids"],
            **judged.pop("checks"),
        }
        items.append(v.item(f"generation/{name}", checks, **judged))
    for name in sorted(set(port["generation"]) - set(reference["generation"])):
        items.append(v.item(f"generation/{name}", {"run_present": False}))
    return items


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


def compare(args: argparse.Namespace) -> Path:
    v.check_offline()
    v.check_no_token()
    v.check_names()
    reference_path = (
        args.reference
        if args.reference.is_file()
        else args.reference / "reference.json"
    )
    reference = v.load_record(reference_path, "reference")
    code = v.check_clean(args.allow_dirty or args.tiny)
    if not args.tiny:
        if not reference["code"]["clean"] and not args.allow_dirty:
            raise SystemExit("the reference was made from a tree that is not clean")
        v.check_same_code(reference["code"]["commit"], args.allow_dirty)
    output = v.check_output(args.output)
    v.set_torch_settings()
    device = v.device_for(args.tiny)
    check_against_reference(reference, args.tiny, device)
    peak = v.PeakMemory([device])
    segments: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as temporary:
        model, weights_path, weights = load_port(args.tiny, device, Path(temporary))
        segments["load"] = peak.segment()
        if args.tiny:
            words: Any = v.TinyTokenizer(v.TINY.vocab)
            end_id = v.TINY_END
        else:
            words = Words()
            end_id = words.end_id()
        prompts = {
            prompt.name: v.prompt_record(v.prompt_ids(words, prompt, args.tiny))
            for prompt in v.PROMPTS
        }
        answers = {
            case.answer: v.answer_ids(words, case.answer)
            for case in v.network_cases(args.tiny)
        }
        representation: Any = model.representation
        port: dict[str, Any] = {
            "schema": v.SCHEMA,
            "kind": "port",
            "name": v.NAME,
            "mode": "tiny" if args.tiny else "published",
            "code": code,
            "weights": weights,
            "environment": v.environment(device),
            "torch_settings": v.torch_settings(),
            "dtype": v.dtype_name(DTYPE),
            "placement": v.placement(model, device),
            "tensors": tensor_hashes(model, weights_path),
            "end_id": end_id,
            "prompts": prompts,
            "answers": answers,
            "generator": v.generator_draw(device, v.SEED, representation.embedding_dim),
            "autocast": v.autocast_in_effect(
                flung_block._autocast(representation, device), device
            ),
            "network": {},
            "generation": {},
            "determinism": {},
        }
        for case in v.network_cases(args.tiny):
            found = network_case(
                model, case, prompts[case.prompt]["ids"], answers[case.answer], device
            )
            port["network"][case.name] = found
            segments[f"network/{case.name}"] = peak.segment()
            v.print_progress(case.name, len(found["calls"]))
        first = v.network_cases(args.tiny)[0]
        again = network_case(
            model, first, prompts[first.prompt]["ids"], answers[first.answer], device
        )
        port["determinism"]["network"] = {
            "case": first.name,
            "equal": again["calls"] == port["network"][first.name]["calls"],
        }
        for case in v.generation_cases(args.tiny):
            run = reference["generation"].get(case.name)
            if run is None:
                continue
            port["generation"][case.name] = generation_run(
                model, run, prompts[case.prompt]["ids"], end_id, device
            )
            segments[f"generation/{case.name}"] = peak.segment()
            v.print_progress(case.name, len(port["generation"][case.name]["calls"]))
        first_run = v.generation_cases(args.tiny)[0]
        run = reference["generation"].get(first_run.name)
        if run is not None:
            repeated = generation_run(
                model, run, prompts[first_run.prompt]["ids"], end_id, device
            )
            port["determinism"]["generation"] = {
                "case": first_run.name,
                "equal": repeated == port["generation"][first_run.name],
            }
        segments["determinism"] = peak.segment()
        port["peak_memory"] = {"segments": segments, "overall": peak.overall}
        checks = judge_checks(port, reference, model, args.tiny)
    network = judge_network(port, reference)
    generation = judge_generation(port, reference)
    port_path = output / "port.json"
    v.write_json(port_path, port)
    result = {
        "schema": v.SCHEMA,
        "kind": "comparison",
        "name": v.NAME,
        "mode": port["mode"],
        "code": code,
        "environment": port["environment"],
        "reference": {
            "path": shown(reference_path),
            "sha256": v.file_sha256(reference_path),
            "code": reference["code"],
            "weights": reference["weights"],
        },
        "port": {
            "path": shown(port_path),
            "sha256": v.file_sha256(port_path),
            "weights": weights,
        },
        "checks": checks,
        "network": network,
        "generation": generation,
        "observations": {
            "peak_memory": {
                "reference": reference["peak_memory"],
                "port": port["peak_memory"],
            },
        },
        "summary": {
            "checks": v.summary_of(checks),
            "network": v.summary_of(network),
            "generation": v.summary_of(generation),
            "overall": v.summary_of(checks + network + generation),
        },
    }
    v.check_result(result)
    path = output / "comparison.json"
    v.write_json(path, result)
    for entry in checks + network + generation:
        if entry["verdict"] == "fail":
            v.print_progress("fail", entry["item"], "; ".join(entry["reasons"]))
    v.print_progress(json.dumps(result["summary"]["overall"]))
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
