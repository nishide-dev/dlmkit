"""Record what the publisher's FLUNG 8B code (``black-forest-labs/flung-8b``,
its own ``modeling_flung.py`` and ``generation_flung.py``) computes on the
published weights, for the comparison with DLMKit's port
(``compare_flung_8b.py``). The cases, the judgement and the guards are in
``flung_validation.py``.

Not run by the test suite. It runs in a throwaway environment that has
transformers, safetensors and tokenizers at the versions of this repository's
lock file and no DLMKit, from the repository root, on one GPU (the published
weights, 16.8 GiB in bfloat16, and the publisher's caches; the two sides run
one after the other, never on the device at once)::

    CUDA_VISIBLE_DEVICES=<one device> HF_HUB_OFFLINE=1 \\
        HF_MODULES_CACHE=<a new temporary directory> \\
        <environment>/bin/python -I \\
        tests/models/ports/generate_flung_8b_references.py \\
        --publisher <the snapshot directory of the pinned revision> \\
        --output outputs/flung-8b/reference

This file holds none of the publisher's code: it loads the publisher's
classes from ``--publisher`` (transformers' remote-code loading, which copies
the code files into ``HF_MODULES_CACHE``) and calls them as the publisher's
own ``generate`` and ``generate_chat`` do. It refuses to run without
``HF_HUB_OFFLINE=1`` or ``HF_MODULES_CACHE``, with ``HF_TOKEN`` or
``HUGGING_FACE_HUB_TOKEN`` set (the command reads local files only; this is
not an isolation from the network), with torch's default dtype other than
float32, with publisher files other than the pinned ones, with a
``model.safetensors`` whose bytes (hashed whole before loading) are not the
pinned file's, with more than one visible GPU, on a working tree that
differs from its commit under the code paths (``--allow-dirty`` runs anyway,
records it, and the comparison's verdict then fails), or into an output
directory that is not new or empty, or that git tracks. An out-of-memory
error stops it with no record written. Loading reads the weights into host
memory first (about 17 GiB) and then moves them to the GPU.

What it records (``reference.json`` in ``--output``):

- the prompts' token ids, made with the publisher's tokenizer
  (``AutoTokenizer`` on the snapshot) and the publisher's ``render`` (its
  chat formatting), and the end token ``<|im_end|>``'s id;
- the SHA-256 of every tensor of the loaded model, by published name;
- the first draw of a generator on the device seeded with the routine's seed;
- for every network case: each call in the form the routine makes it (the
  prompt written chunk by chunk by the publisher's ``prefill``, denoising
  steps called as its ``sample_block`` calls the model, a block written by
  its ``run_clean``), on seeded inputs (the states, the estimate fed back
  and the written block are the case's, not those of a run of the routine),
  with its inputs, logits, the autocast in effect inside
  ``forward_decode``, and the keys and values each layer computed (shape,
  dtype and SHA-256), the layouts of the attention's inputs
  and output, the kernel torch's dispatch chooses for them (an
  observation), and the estimate made from the logits by the publisher's
  ``clean_estimate``; the output dtypes of the normalisations, softmaxes,
  rotations, projections and attentions inside (an observation);
- for every generation run: the publisher's ``generate_chat`` (``generate``
  with the stand-in tokenizer's ids in the tiny run) with the run's
  settings, its result, and every network call (inputs, logits and the
  autocast in effect inside ``forward_decode``; no keys, values or
  layouts), every estimate and each distinct table of normalised embeddings
  it made, in order;
- a determinism probe: the first network case and the first generation run
  made a second time in the same process;
- the library versions, the GPU's model, CUDA and cuDNN, torch's settings,
  the largest memory allocated on the device per case and over the run.

``--tiny`` runs the same on the CPU on a tiny seeded checkpoint in the
publisher's layout (written into a temporary directory with the publisher's
code files) with a stand-in tokenizer, shorter prompts and a budget of
``flung_validation.TINY_MAX_NEW_TOKENS`` new tokens; it does not check the
tree. The record holds no host name, path, device number or timing.
"""

import argparse
import contextlib
import importlib
import json
import os
import sys
import tempfile
from collections.abc import Generator
from pathlib import Path
from typing import Any
from unittest import mock

import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.models.ports import flung_validation as v  # noqa: E402

DTYPE = torch.bfloat16


class PublisherTokenizer:
    """The publisher's tokenizer behind ``Tokenizer``: a one-message chat
    prompt made by the publisher's ``render``, and a plain text without
    special tokens."""

    def __init__(self, model: Any, tokenizer: Any) -> None:
        self.model = model
        self.tokenizer = tokenizer

    def chat_ids(self, text: str) -> list[int]:
        ids = self.model.render(self.tokenizer, [{"role": "user", "content": text}])
        return [int(i) for i in ids.tolist()]

    def text_ids(self, text: str) -> list[int]:
        return [
            int(i) for i in self.tokenizer(text, add_special_tokens=False)["input_ids"]
        ]


def publisher_tokenizer(publisher: Path) -> Any:
    """The publisher's tokenizer, read as its model card reads it."""
    return AutoTokenizer.from_pretrained(publisher, trust_remote_code=True)


def routine(model: Any) -> Any:
    """The publisher's generation module, loaded beside its model's."""
    package = type(model).__module__.rpartition(".")[0]
    return importlib.import_module(f"{package}.generation_flung")


def build(directory: Path, device: torch.device) -> Any:
    model = AutoModel.from_pretrained(directory, trust_remote_code=True, dtype=DTYPE)
    model = model.to(device).eval()
    v.check_placed(v.placement(model, device))
    return model


@contextlib.contextmanager
def probes(
    model: Any, attention: list[dict[str, Any]], with_cache: bool
) -> Generator[dict[str, list[dict[str, Any]]]]:
    """Record, in order, every network call (with the keys and values each
    layer computed when ``with_cache``, and the attention's layouts of the
    call), every estimate of the clean state and every table of normalised
    embeddings of the calls inside: the methods of the publisher's model
    that the routine calls through the model, wrapped on this instance."""
    record: dict[str, list[dict[str, Any]]] = {
        "calls": [],
        "estimates": [],
        "tables": [],
    }
    decode = model.forward_decode
    estimate = model.expected_state_from_logits
    normalized = model._normalized_embed_weight

    def forward_decode(
        x_t: Any, t: Any, position_ids: Any, caches: Any, **options: Any
    ) -> Any:
        attention.clear()
        autocast = v.autocast_state(x_t.device.type)
        out = decode(x_t, t, position_ids, caches, **options)
        target = options.get("t_ref")
        hint = options.get("self_cond")
        call: dict[str, Any] = {
            "kind": "write" if target is None else "step",
            "positions": [int(position_ids[0, 0]), int(position_ids.shape[1])],
            "inputs": {
                "x": v.describe(x_t),
                "t": v.describe(t),
                "target_time": v.describe(target),
                "self_condition": v.describe(hint),
            },
            "logits": v.describe(out[0]),
            "autocast": autocast,
        }
        if with_cache:
            call["cache"] = [
                {"keys": v.describe(keys), "values": v.describe(values)}
                for keys, values in out[1]
            ]
            call["attention"] = list(attention)
        record["calls"].append(call)
        return out

    def expected_state_from_logits(logits: Any, *args: Any, **kwargs: Any) -> Any:
        out = estimate(logits, *args, **kwargs)
        record["estimates"].append(
            {"logits": v.describe(logits), "estimate": v.describe(out)}
        )
        return out

    # The routine asks for the table at every estimate and the model keeps
    # it: each distinct table (object and version) is hashed once.
    seen: list[tuple[Any, int]] = []

    def normalized_embed_weight(dtype: torch.dtype) -> Any:
        out = normalized(dtype)
        if not any(table is out and version == out._version for table, version in seen):
            seen.append((out, out._version))
            record["tables"].append(
                {"probabilities_dtype": v.dtype_name(dtype), "table": v.describe(out)}
            )
        return out

    with (
        mock.patch.object(model, "forward_decode", forward_decode),
        mock.patch.object(
            model, "expected_state_from_logits", expected_state_from_logits
        ),
        mock.patch.object(model, "_normalized_embed_weight", normalized_embed_weight),
    ):
        yield record


def projections(model: Any) -> list[Any]:
    return [block.attn.proj for block in model.blocks]


def network_case(
    model: Any,
    case: v.NetworkCase,
    ids: list[int],
    answer: list[int],
    device: torch.device,
) -> dict[str, Any]:
    """The calls of one network case (see ``flung_validation.NetworkCase``),
    made with the publisher's functions and in the form its routine calls
    the model."""
    flung = routine(model)
    width = model.embed_rep_dim
    length = len(ids)
    pad = v.shift(length)
    prompt = torch.tensor(ids, dtype=torch.long, device=device)
    model.__dict__.pop("_normalized_embed_cache", None)
    estimates: list[dict[str, Any] | None] = []

    def steps(
        caches: list[Any], block: int, steps: tuple[v.Step, ...], start: int
    ) -> None:
        size = v.block_length(block)
        positions = torch.arange(start, start + size, device=device)[None]
        hint: torch.Tensor | None = None
        for step in steps:
            x = v.step_state(case.seed, step, size, width).to(device)
            if not step.estimate or hint is None:
                hint = torch.zeros_like(x)
            time, target = v.step_times(step.grid_index)
            sigma = torch.full(x.shape[:2], time, device=device, dtype=torch.float32)
            logits, _, _ = model(
                x,
                sigma,
                self_cond=hint,
                position_ids=positions,
                decode_caches=caches,
                t_ref=torch.full_like(sigma, target),
                return_flow=True,
            )
            hint = flung.clean_estimate(model, logits, v.TEMPERATURE, v.TOP_P)
            estimates.append(v.describe(hint))

    with (
        torch.no_grad(),
        model._autocast(device),
        v.attention_layouts(projections(model)) as attention,
        probes(model, attention, with_cache=True) as record,
        v.dtype_census() as census,
    ):
        caches = flung.prefill(model, prompt, pad)
        first = pad + length
        steps(caches, 1, v.STEPS_BEFORE_WRITE, first)
        written = torch.tensor(answer, dtype=torch.long, device=device)[None]
        positions = torch.arange(first, first + v.BLOCK, device=device)[None]
        flung.run_clean(model, written, positions, caches)
        steps(caches, 2, v.STEPS_AFTER_WRITE, first + v.BLOCK)
    calls = record["calls"]
    step_calls = [call for call in calls if call["kind"] == "step"]
    for call, made in zip(step_calls, estimates, strict=True):
        call["estimate"] = made
    return {"prompt": case.prompt, "calls": calls, "census": census}


def generation_run(
    model: Any,
    case: v.GenerationCase,
    tokenizer: Any,
    text: str | None,
    ids: list[int],
    end_id: int,
    overrides: dict[str, int],
) -> dict[str, Any]:
    """One run of the publisher's routine: ``generate_chat`` on the message
    ``text`` with the publisher's tokenizer, or ``generate`` on ``ids`` with
    ``end_id`` (the tiny run's stand-in tokenizer); the result of
    ``generate`` (its ``ids`` included) and the probes."""
    model.__dict__.pop("_normalized_embed_cache", None)
    generate = model.generate
    seen: dict[str, Any] = {}

    def spied(input_ids: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        result = generate(input_ids, **kwargs)
        seen.update(
            input_ids=input_ids.tolist(), end_id=kwargs.get("end_id"), result=result
        )
        return result

    with (
        probes(model, [], with_cache=False) as record,
        mock.patch.object(model, "generate", spied),
    ):
        if text is not None:
            model.generate_chat(
                [{"role": "user", "content": text}], tokenizer, **overrides
            )
        else:
            model.generate(
                torch.tensor(ids, dtype=torch.long), end_id=end_id, **overrides
            )
    result = seen["result"]
    if seen["input_ids"] != ids:
        raise SystemExit(
            f"{case.name}: the routine was given other ids than the prompt's"
        )
    v.print_progress(case.name, len(result["ids"]), len(record["calls"]))
    return {
        "prompt": case.prompt,
        "setting": case.setting.name,
        "overrides": overrides,
        "prompt_ids": seen["input_ids"],
        "end_id": int(seen["end_id"]),
        "result": {
            name: result[name]
            for name in ("ids", "reply_ids", "nfe_per_block", "settings")
        },
        **record,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--publisher", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()
    v.check_offline()
    v.check_no_token()
    v.check_default_dtype()
    if not os.environ.get("HF_MODULES_CACHE"):
        raise SystemExit(
            "set HF_MODULES_CACHE to a new temporary directory: the publisher's "
            "code is copied there"
        )
    v.check_names()
    code = v.check_clean(args.allow_dirty or args.tiny)
    output = v.check_output(args.output)
    publisher = args.publisher.resolve()
    files = v.check_publisher_files(publisher, v.PUBLISHER_FILES)
    v.set_torch_settings()
    device = v.device_for(args.tiny)
    peak = v.PeakMemory([device])
    segments: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as temporary:
        if args.tiny:
            directory = Path(temporary)
            v.write_tiny_checkpoint(directory, publisher)
            path = directory / v.WEIGHT_FILE
            weights: dict[str, Any] = {
                "file": v.WEIGHT_FILE,
                "sha256": v.file_sha256(path),
                "size": path.stat().st_size,
                "hashed": True,
                "tiny": True,
            }
        else:
            directory = publisher
            weights = v.check_weight_file(publisher / v.WEIGHT_FILE)
        with v.loud_out_of_memory("loading"):
            model = build(directory, device)
        segments["load"] = peak.segment()
        tokenizer: Any = None
        if args.tiny:
            words: v.common.Tokenizer = v.TinyTokenizer(v.TINY.vocab)
            end_id = v.TINY_END
        else:
            tokenizer = loaded = publisher_tokenizer(publisher)
            words = PublisherTokenizer(model, loaded)
            end_id = int(loaded.convert_tokens_to_ids("<|im_end|>"))
        prompts = {
            prompt.name: v.prompt_record(v.prompt_ids(words, prompt, args.tiny))
            for prompt in v.PROMPTS
        }
        answers = {name: v.answer_ids(words, name) for name in v.answers(args.tiny)}
        record: dict[str, Any] = {
            "schema": v.SCHEMA,
            "kind": "reference",
            "name": v.NAME,
            "mode": "tiny" if args.tiny else "published",
            "repository": v.REPOSITORY,
            "revision": v.REVISION,
            "code": code,
            "publisher_files": files,
            "weights": weights,
            "environment": v.environment(device),
            "torch_settings": v.torch_settings(),
            "dtype": v.dtype_name(DTYPE),
            "placement": v.placement(model, device),
            "tensors": v.tensor_hashes(model.state_dict().items()),
            "generation_config": dict(vars(model.flung_generation_config)),
            "end_id": end_id,
            "prompts": prompts,
            "answers": answers,
            "generator": v.generator_draw(device, v.SEED, model.embed_rep_dim),
            "network": {},
            "generation": {},
            "determinism": {},
        }
        for case in v.network_cases(args.tiny):
            with v.loud_out_of_memory(f"the network case {case.name}"):
                found = network_case(
                    model,
                    case,
                    prompts[case.prompt]["ids"],
                    answers[case.answer],
                    device,
                )
            record["network"][case.name] = found
            segments[f"network/{case.name}"] = peak.segment()
            v.print_progress(case.name, len(found["calls"]))
        first = v.network_cases(args.tiny)[0]
        with v.loud_out_of_memory("the determinism probe"):
            again = network_case(
                model,
                first,
                prompts[first.prompt]["ids"],
                answers[first.answer],
                device,
            )
        record["determinism"]["network"] = {
            "case": first.name,
            "equal": again["calls"] == record["network"][first.name]["calls"],
        }
        for case in v.generation_cases(args.tiny):
            prompt = v.PROMPT_NAMES[case.prompt]
            overrides = case.setting.overrides()
            if args.tiny:
                overrides["max_new_tokens"] = v.TINY_MAX_NEW_TOKENS
            text = None if args.tiny or prompt.length is not None else prompt.text()
            with v.loud_out_of_memory(f"the generation run {case.name}"):
                record["generation"][case.name] = generation_run(
                    model,
                    case,
                    tokenizer,
                    text,
                    prompts[case.prompt]["ids"],
                    end_id,
                    overrides,
                )
            segments[f"generation/{case.name}"] = peak.segment()
        first_run = v.generation_cases(args.tiny)[0]
        prompt = v.PROMPT_NAMES[first_run.prompt]
        overrides = first_run.setting.overrides()
        if args.tiny:
            overrides["max_new_tokens"] = v.TINY_MAX_NEW_TOKENS
        with v.loud_out_of_memory("the determinism probe"):
            repeated = generation_run(
                model,
                first_run,
                tokenizer,
                None if args.tiny else prompt.text(),
                prompts[first_run.prompt]["ids"],
                end_id,
                overrides,
            )
        record["determinism"]["generation"] = {
            "case": first_run.name,
            "equal": repeated == record["generation"][first_run.name],
        }
        segments["determinism"] = peak.segment()
    record["peak_memory"] = {"segments": segments, "overall": peak.overall}
    v.write_json(output / "reference.json", record)
    v.print_progress("wrote", output / "reference.json")
    v.print_progress(json.dumps(record["determinism"]))


if __name__ == "__main__":
    main()
