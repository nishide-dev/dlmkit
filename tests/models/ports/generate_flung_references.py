"""Record the outputs of the publisher's FLUNG 8B network and generation
routine at small sizes with DLMKit's seeded weights, for the bit-for-bit
tests of ``FlungModel`` (``test_flung.py``) and ``FLUNGBlockSampler``
(``test_flung_generation.py``).

This script is not run by the test suite, and it does not run in this
repository's environment: it builds the publisher's network from the
publisher's own code (``modeling_flung.py`` and the files it imports, from the
Hub repository ``black-forest-labs/flung-8b`` at the revision in
``flung_cases.py``, licensed CC BY-NC 4.0), which DLMKit never runs and does
not contain. Run it in a throwaway environment with the torch and transformers
releases of this repository's lock file, offline, without credentials in the
environment, and with the directory of the publisher's files as an
argument::

    HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= python -I \\
        tests/models/ports/generate_flung_references.py \\
        --publisher <directory of the publisher's files> \\
        --output tests/models/ports/references [--full <directory>] \\
        [--part network|generation]

For each setting of ``flung_cases.SETTINGS``, the script copies the
publisher's code files into a temporary directory next to a ``config.json``
of the setting's sizes (the published one with those sizes), builds the
network from them, and loads the setting's weights of ``flung_cases.py`` under
the published names. It never reads the published weights. On the CPU with
one intra-op thread, it makes the setting's calls of ``flung_cases.calls`` in
order, as the publisher's generation routine makes
them (the cache passed as the routine's list of keys and values per layer,
extended after the calls that keep it), twice:

- ``float32``: float32 weights, without autocast;
- ``bfloat16``: bf16 weights, under the autocast the publisher's routine
  enters on a device other than CUDA for bf16 weights (its own rule, called
  here).

The output is one small JSON file per setting
(``flung-8b-network.<setting>.json``, named after the network: the weights
are DLMKit's, so these are not outputs of the published checkpoint): the
provenance (repository, revision, SHA-256 of each publisher file read), the
environment, the SHA-256 of every
input and weight, and for every call of each run the SHA-256, shape and dtype
of the logits and of the keys and values the call computed in each layer
(the keys after the query-key normalisation and the rotation, as the cache
holds them), the argmax at every position and 32 logits at fixed
coordinates, and the memory layout (shape, strides, contiguity, dtype) of
the queries, keys and values given to
``torch.nn.functional.scaled_dot_product_attention`` in every layer, of its
output and of the input of the attention's output projection. Each run also
records a call on a whole state of three rows without a cache, with one
time and one target time per row (``flung_cases.row_time_call``). No tensor
is written to it. With ``--full``, the tensors are also saved there (not in
the repository), for a comparison of every element.

For each run of ``flung_cases.GENERATION_CASES``, the script builds the
network of the run's setting in the same way, with the setting's embedding
table, and calls the publisher's ``generate`` on the run's prompt with the
run's end token and settings, twice (float32 weights; bf16 weights, under
the autocast the routine enters itself). The output is one small JSON file
per run (``flung-8b-generation.<run>.json``): the provenance and
environment, the SHA-256 of the prompt, the weights and the table, the
routine's result (``ids``, ``reply_ids``, ``nfe_per_block``, the settings),
and, in the order the routine makes them, every call of its network (whether
it has a target time, the first position and the number of positions, the
SHA-256, shape and dtype of the state, the time, the target time, the
self-conditioning input and the logits, and of the keys and values it
computed in each layer), every estimate of the clean state
(those of the tempered and filtered logits it reads and of the estimate)
and the table of normalised embeddings the estimates read (with the dtype of
the probabilities it was made for). It also records a probe outside the
routine and without autocast: the estimate of the float32 logits of
``flung_cases.probe_logits`` and its table, in each weight dtype. With
``--part``, only the network or only the generation is recorded.
"""

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import platform
import re
import shutil
import sys
import tempfile
from collections.abc import Generator
from pathlib import Path
from typing import Any, Protocol, cast
from unittest import mock

import torch
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flung_cases as cases

CODE_FILES = ("configuration_flung.py", "modeling_flung.py", "generation_flung.py")
READ_FILES = (*CODE_FILES, "config.json", "generation_config.json")
SAMPLES = 32
PREFIX = "flung-8b-network"
GENERATION_PREFIX = "flung-8b-generation"


def sha256(tensor: torch.Tensor) -> str:
    """SHA-256 of the tensor's bytes (contiguous, on the CPU, in its dtype)."""
    data = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(data).hexdigest()


def describe(tensor: torch.Tensor) -> dict[str, Any]:
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype).removeprefix("torch."),
        "sha256": sha256(tensor),
    }


def layout(tensor: torch.Tensor) -> dict[str, Any]:
    """The memory layout of a tensor as an operation receives it."""
    return {
        "shape": list(tensor.shape),
        "stride": list(tensor.stride()),
        "contiguous": tensor.is_contiguous(),
        "dtype": str(tensor.dtype).removeprefix("torch."),
    }


@contextlib.contextmanager
def attention_layouts(model: Any, layers: int) -> Generator[list[dict[str, Any]]]:
    """Record, for every attention of the calls inside, the layouts of the
    queries, keys and values given to
    ``torch.nn.functional.scaled_dot_product_attention``, of its output, and
    of the input of the attention's output projection (in the order of the
    calls; the list is emptied by the caller after each call)."""
    record: list[dict[str, Any]] = []
    original = F.scaled_dot_product_attention

    def wrapped(query, key, value, *args, **kwargs):
        out = original(query, key, value, *args, **kwargs)
        record.append(
            {
                "query": layout(query),
                "key": layout(key),
                "value": layout(value),
                "output": layout(out),
            }
        )
        return out

    def projection_input(module, inputs):
        record[-1]["projection_input"] = layout(inputs[0])

    handles = [
        model.get_submodule(
            cases.published_name(f"blocks.{index}.attention_out.weight").removesuffix(
                ".weight"
            )
        ).register_forward_pre_hook(projection_input)
        for index in range(layers)
    ]
    try:
        with mock.patch.object(F, "scaled_dot_product_attention", wrapped):
            yield record
    finally:
        for handle in handles:
            handle.remove()


def summarise_logits(logits: torch.Tensor) -> dict[str, Any]:
    """SHA-256, shape and dtype, the argmax at every position (of the one
    row; of every row for several) and 32 values of the first row."""
    batch, length, vocab = logits.shape
    generator = torch.Generator().manual_seed(0)
    positions = torch.randint(0, length, (SAMPLES,), generator=generator)
    tokens = torch.randint(0, vocab, (SAMPLES,), generator=generator)
    values = logits.detach().float()
    return {
        **describe(logits),
        "argmax": logits.argmax(-1)[0].tolist()
        if batch == 1
        else logits.argmax(-1).tolist(),
        "samples": [
            [int(p), int(v), float(values[0, p, v])]
            for p, v in zip(positions.tolist(), tokens.tolist(), strict=True)
        ],
    }


def inputs_record(dtype: torch.dtype, setting: cases.Setting) -> dict[str, Any]:
    record: dict[str, Any] = {
        "weights": {
            name: sha256(tensor)
            for name, tensor in cases.weights(dtype, setting).items()
        },
        "calls": {},
    }
    for call in cases.calls(dtype, setting):
        record["calls"][call.name] = call_record(call)
    return record


def call_record(call: cases.Call) -> dict[str, Any]:
    return {
        "x": describe(call.x),
        "t": describe(call.t),
        "target_time": None if call.target_time is None else describe(call.target_time),
        "self_condition": describe(call.self_condition),
        "positions": call.positions[0].tolist(),
        "keep": call.keep,
    }


def small_config(publisher: Path, directory: Path, setting: cases.Setting) -> None:
    """The publisher's code files and a config.json of the setting's sizes."""
    for name in CODE_FILES:
        shutil.copyfile(publisher / name, directory / name)
    shutil.copyfile(
        publisher / "generation_config.json", directory / "generation_config.json"
    )
    config = json.loads((publisher / "config.json").read_text())
    config.update(
        vocab_size=setting.vocab,
        d_model=setting.hidden,
        embed_rep_dim=setting.hidden,
        depth=setting.layers,
        n_heads=setting.heads,
        # Outside a small vocabulary; no call of the network reads them.
        eos_token_id=None,
        pad_token_id=None,
    )
    (directory / "config.json").write_text(json.dumps(config, indent=1))


class PublisherNetwork(Protocol):
    """What this script uses of the publisher's network (built from its own
    code, whose class is not known here)."""

    def __call__(self, *args: Any, **kwargs: Any) -> Any: ...

    def _autocast(self, device: torch.device) -> contextlib.AbstractContextManager: ...


def build(
    directory: Path, dtype: torch.dtype, setting: cases.Setting
) -> PublisherNetwork:
    config = AutoConfig.from_pretrained(directory, trust_remote_code=True)
    # Built in float32 (the published config.json names bf16), so that the
    # weights are loaded exactly and then rounded to the run's dtype.
    model = AutoModel.from_config(config, trust_remote_code=True, dtype=torch.float32)
    state = {
        cases.published_name(name): tensor
        for name, tensor in cases.weights(torch.float32, setting).items()
    }
    state.update(cases.published_only(torch.float32, setting))
    model.load_state_dict(state, strict=True)
    model = model.to(dtype).eval()
    # The rounding of the float32 weights to the run's dtype, as the test does.
    for name, tensor in cases.weights(dtype, setting).items():
        held = model.get_parameter(cases.published_name(name))
        assert held.dtype == dtype and torch.equal(held, tensor), name
    return cast(PublisherNetwork, model)


def run(
    model: PublisherNetwork,
    dtype: torch.dtype,
    setting: cases.Setting,
    full: Path | None,
) -> dict:
    device = torch.device("cpu")
    autocast = model._autocast(device)
    under_autocast = not isinstance(autocast, contextlib.nullcontext)
    caches: list[Any] = [None] * setting.layers
    results: dict[str, Any] = {}
    tensors: dict[str, torch.Tensor] = {}
    with (
        torch.no_grad(),
        autocast,
        attention_layouts(model, setting.layers) as attention,
    ):
        for call in cases.calls(dtype, setting):
            attention.clear()
            options: dict[str, Any] = {
                "self_cond": call.self_condition,
                "position_ids": call.positions,
                "decode_caches": caches,
            }
            if call.target_time is not None:
                # The routine's denoising call: with the target time and the
                # velocity head, whose output it does not use here.
                options.update(t_ref=call.target_time, return_flow=True)
            logits, written, *_ = model(call.x, call.t, **options)
            layers = []
            for index, (keys, values) in enumerate(written):
                layers.append({"keys": describe(keys), "values": describe(values)})
                tensors[f"{call.name}/keys/{index}"] = keys
                tensors[f"{call.name}/values/{index}"] = values
            tensors[f"{call.name}/logits"] = logits
            results[call.name] = {
                "logits": summarise_logits(logits),
                "cache": layers,
                "attention": list(attention),
            }
            print(call.name, results[call.name]["logits"]["sha256"], flush=True)
            if call.keep:
                for index, (keys, values) in enumerate(written):
                    caches[index] = (
                        (keys, values)
                        if caches[index] is None
                        else (
                            torch.cat([caches[index][0], keys], 2),
                            torch.cat([caches[index][1], values], 2),
                        )
                    )
        # A whole state without a cache, with one time per row.
        call = cases.row_time_call(dtype, setting)
        attention.clear()
        logits, _ = model(
            call.x,
            call.t,
            self_cond=call.self_condition,
            position_ids=call.positions,
            t_ref=call.target_time,
            return_flow=True,
        )
        tensors[f"{call.name}/logits"] = logits
        whole: dict[str, Any] = {
            call.name: {
                "inputs": call_record(call),
                "logits": summarise_logits(logits),
                "attention": list(attention),
            }
        }
        print(call.name, whole[call.name]["logits"]["sha256"], flush=True)
    if full is not None:
        full.mkdir(parents=True, exist_ok=True)
        name = str(dtype).removeprefix("torch.")
        torch.save(tensors, full / f"{PREFIX}.{setting.name}.{name}.pt")
    return {"autocast": under_autocast, "calls": results, "whole_state": whole}


@contextlib.contextmanager
def generation_probes(model: Any) -> Generator[dict[str, list[dict[str, Any]]]]:
    """Record, in order, every network call, every estimate of the clean
    state and every table of normalised embeddings of the calls inside
    (each method of the publisher's model that the routine calls through
    the model, wrapped on this instance)."""
    record: dict[str, list[dict[str, Any]]] = {
        "calls": [],
        "estimates": [],
        "tables": [],
    }
    decode = model.forward_decode
    estimate = model.expected_state_from_logits
    normalized = model._normalized_embed_weight

    def forward_decode(x_t, t, position_ids, caches, **options):
        out = decode(x_t, t, position_ids, caches, **options)
        target = options.get("t_ref")
        hint = options.get("self_cond")
        record["calls"].append(
            {
                "kind": "write" if target is None else "step",
                "positions": [int(position_ids[0, 0]), int(position_ids.shape[1])],
                "x": describe(x_t),
                "t": describe(t),
                "target_time": None if target is None else describe(target),
                "self_condition": None if hint is None else describe(hint),
                "logits": describe(out[0]),
                # The keys and values the call computed, per layer.
                "cache": [
                    {"keys": describe(keys), "values": describe(values)}
                    for keys, values in out[1]
                ],
            }
        )
        return out

    def expected_state_from_logits(logits, *args, **kwargs):
        out = estimate(logits, *args, **kwargs)
        record["estimates"].append(
            {"logits": describe(logits), "estimate": describe(out)}
        )
        return out

    def normalized_embed_weight(dtype):
        out = normalized(dtype)
        entry = {
            "probabilities_dtype": str(dtype).removeprefix("torch."),
            "table": describe(out),
        }
        if not record["tables"] or record["tables"][-1] != entry:
            record["tables"].append(entry)
        return out

    with (
        mock.patch.object(model, "forward_decode", forward_decode),
        mock.patch.object(
            model, "expected_state_from_logits", expected_state_from_logits
        ),
        mock.patch.object(model, "_normalized_embed_weight", normalized_embed_weight),
    ):
        yield record


def generation_run(model: Any, case: cases.GenerationCase) -> dict[str, Any]:
    """One run of the publisher's ``generate``, with its probes."""
    # A table made earlier (by another run) is not reused.
    model.__dict__.pop("_normalized_embed_cache", None)
    with generation_probes(model) as probes:
        result = model.generate(
            cases.prompt(case), end_id=case.end_id, **case.options()
        )
    print(case.name, len(result["ids"]), len(probes["calls"]), flush=True)
    return {
        "result": {
            name: result[name]
            for name in ("ids", "reply_ids", "nfe_per_block", "settings")
        },
        **probes,
    }


def table_probe(model: Any, setting: cases.Setting) -> dict[str, Any]:
    """The estimate of the probe's float32 logits and its table, outside the
    routine and without autocast."""
    model.__dict__.pop("_normalized_embed_cache", None)
    logits = cases.probe_logits(setting)
    with torch.no_grad(), generation_probes(model) as probes:
        model.expected_state_from_logits(logits)
    return {
        "logits": describe(logits),
        "estimate": probes["estimates"][0]["estimate"],
        "tables": probes["tables"],
    }


def write_generation(
    case: cases.GenerationCase, publisher: Path, files: dict[str, str], output: Path
) -> None:
    """Record the runs of one generation case into its JSON file."""
    setting = case.setting
    runs: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        small_config(publisher, directory, setting)
        for dtype in (torch.float32, torch.bfloat16):
            model = build(directory, dtype, setting)
            weights = {
                cases.published_name(name): sha256(tensor)
                for name, tensor in cases.weights(dtype, setting).items()
            }
            weights.update(
                {
                    name: sha256(tensor)
                    for name, tensor in cases.published_only(dtype, setting).items()
                }
            )
            runs[str(dtype).removeprefix("torch.")] = {
                "weights": weights,
                "generation": generation_run(model, case),
                "table_probe": table_probe(model, setting),
            }
    prompt = cases.prompt(case)
    name = f"{GENERATION_PREFIX}.{case.name}"
    record = {
        "model": name,
        "repository": cases.REPOSITORY,
        "revision": cases.REVISION,
        "publisher_files": files,
        "setting": setting.name,
        "sizes": setting.sizes(),
        "case": {
            "prompt_length": case.prompt_length,
            "end_id": case.end_id,
            **case.options(),
        },
        "prompt": {**describe(prompt), "ids": prompt.tolist()},
        "device": "cpu",
        "environment": environment(),
        "runs": runs,
    }
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{name}.json"
    text = json.dumps(record, indent=1)
    text = re.sub(r"\[[^\[\]{}\"]*\]", lambda m: re.sub(r"\s+", "", m.group()), text)
    path.write_text(text + "\n")
    print("wrote", path)


def environment() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        **{
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "safetensors")
        },
        "threads": torch.get_num_threads(),
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "default_dtype": str(torch.get_default_dtype()).removeprefix("torch."),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
    }


def write(
    setting: cases.Setting,
    publisher: Path,
    files: dict[str, str],
    output: Path,
    full: Path | None,
) -> None:
    """Record the runs of one setting into its JSON file."""
    runs: dict[str, Any] = {}
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        small_config(publisher, directory, setting)
        for dtype in (torch.float32, torch.bfloat16):
            model = build(directory, dtype, setting)
            runs[str(dtype).removeprefix("torch.")] = {
                "inputs": inputs_record(dtype, setting),
                **run(model, dtype, setting, full),
            }
    name = f"{PREFIX}.{setting.name}"
    record = {
        "model": name,
        "repository": cases.REPOSITORY,
        "revision": cases.REVISION,
        "publisher_files": files,
        "sizes": setting.sizes(),
        "device": "cpu",
        "environment": environment(),
        "runs": runs,
    }
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{name}.json"
    text = json.dumps(record, indent=1)
    # Innermost lists of numbers on one line each, to keep the file short.
    text = re.sub(r"\[[^\[\]{}\"]*\]", lambda m: re.sub(r"\s+", "", m.group()), text)
    path.write_text(text + "\n")
    print("wrote", path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--publisher", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full", type=Path)
    parser.add_argument("--part", choices=("network", "generation"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    files = {
        name: hashlib.sha256((args.publisher / name).read_bytes()).hexdigest()
        for name in READ_FILES
    }
    if args.part in (None, "network"):
        for setting in cases.SETTINGS:
            print(setting.name, flush=True)
            write(setting, args.publisher, files, args.output, args.full)
    if args.part in (None, "generation"):
        for case in cases.GENERATION_CASES:
            write_generation(case, args.publisher, files, args.output)


if __name__ == "__main__":
    main()
