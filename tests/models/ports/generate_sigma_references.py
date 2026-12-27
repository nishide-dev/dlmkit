"""Record the outputs of the publisher's Nemotron-Labs-Sigma network at small
sizes with DLMKit's seeded weights, for the bit-for-bit tests of
``NemotronLabsSigmaModel`` (``test_nemotron_sigma.py``).

This script is not run by the test suite, and it does not run in this
repository's environment: it builds the publisher's network from the
publisher's own code (``modeling_nemotron_labs_sigma.py`` and
``configuration_nemotron_labs_sigma.py``, from the Hub repository
``nvidia/Nemotron-Labs-Sigma-8B`` at the revision in ``sigma_cases.py``),
which DLMKit never runs and does not contain. Run it in a throwaway
environment with the torch and transformers releases of this repository's
lock file, offline, without credentials in the environment, and with the
directory of the publisher's files as an argument::

    HF_HUB_OFFLINE=1 CUDA_VISIBLE_DEVICES= python -I \\
        tests/models/ports/generate_sigma_references.py \\
        --publisher <directory of the publisher's files> \\
        --output tests/models/ports/references

For each setting of ``sigma_cases.SETTINGS``, the script copies the
publisher's code files into a temporary directory next to a ``config.json``
of the setting's sizes (``sigma_cases.published_config``) and a
``model.safetensors`` of the setting's weights of ``sigma_cases.py`` under
the published names (``sigma_cases.published_checkpoint``: in the run's
dtype, except the three tensors the published checkpoints store in
float32), and reads the network from it as the publisher's model card reads
the published checkpoints (``AutoModel.from_pretrained(...,
trust_remote_code=True)``, then ``.to(dtype)``, which in a bf16 run also
rounds the rotary frequencies to bf16). It never reads the published
weights. On the CPU
with one intra-op thread, it makes the setting's calls of
``sigma_cases.calls`` in order with one cache of the publisher's, through
the methods its generation calls (``_encode_clean`` for a write,
``_denoise_block`` for a step, with the normalised embedding table of the
network's ``replaid_embedding_matrix``), twice: with float32 weights and
with bf16 weights. The publisher's files are not changed and nothing in its
calls is replaced: the values are observed with forward hooks on the
backbone (``encoder``: its first argument and its output) and on the output
layer (``diffusion_head``: its output), and from what the methods return and
leave in the cache.

The output is one small JSON file per setting
(``nemotron-labs-sigma-network.<setting>.json``, named after the network:
the weights are DLMKit's, so these are not outputs of a published
checkpoint): the provenance (repository, revision, SHA-256 of each
publisher file read), the environment, the SHA-256 of every input and
weight, and for every call of each run, in order, the SHA-256, shape and
dtype of the backbone's inputs and outputs and the output layer's outputs,
the layouts (shape, strides, contiguity, dtype) of the query, key, value,
mask and output of every ``scaled_dot_product_attention`` call (observed by
wrapping the torch function for the duration of the run)
(those of the call with the cache, then those of the call of the block
alone when there is guidance), of the logits, the guided estimate and the
mean estimate a step returns, and of the keys and values in the cache after
a write, with the argmax of the logits. It also records the publisher's
normalised embedding table and noise-level endpoints. No tensor is written
to it.
"""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import re
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any
from unittest import mock

import torch
from safetensors.torch import save_file
from transformers import AutoModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sigma_cases as cases

CODE_FILES = (
    "configuration_nemotron_labs_sigma.py",
    "modeling_nemotron_labs_sigma.py",
)
READ_FILES = (*CODE_FILES, "config.json")
PREFIX = "nemotron-labs-sigma-network"
DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}


def sha256(tensor: torch.Tensor) -> str:
    """SHA-256 of the tensor's bytes (contiguous, on the CPU, in its dtype)."""
    data = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
    return hashlib.sha256(data.numpy().tobytes()).hexdigest()


def describe(tensor: torch.Tensor) -> dict[str, Any]:
    return {
        "shape": list(tensor.shape),
        "dtype": str(tensor.dtype).removeprefix("torch."),
        "sha256": sha256(tensor),
    }


def layout(tensor: torch.Tensor | None) -> dict[str, Any] | None:
    if tensor is None:
        return None
    return {
        "shape": list(tensor.shape),
        "stride": list(tensor.stride()),
        "contiguous": tensor.is_contiguous(),
        "dtype": str(tensor.dtype).removeprefix("torch."),
    }


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(
    publisher: Path, setting: cases.Setting, dtype: torch.dtype, workdir: Path
) -> Any:
    """The publisher's network of ``setting``, read as its model card reads
    the published checkpoints (``AutoModel.from_pretrained`` with
    ``trust_remote_code=True``, then ``.to(dtype)``) from a checkpoint in the
    published layout (``sigma_cases.published_checkpoint``)."""
    folder = workdir / f"{setting.name}-{dtype}".replace("torch.", "")
    folder.mkdir()
    for name in CODE_FILES:
        shutil.copyfile(publisher / name, folder / name)
    config = cases.published_config(setting)
    config["torch_dtype"] = str(dtype).removeprefix("torch.")
    (folder / "config.json").write_text(json.dumps(config))
    state = cases.published_checkpoint(dtype, setting)
    save_file(state, folder / "model.safetensors", metadata={"format": "pt"})
    model, info = AutoModel.from_pretrained(
        folder, trust_remote_code=True, output_loading_info=True
    )
    if any(info[key] for key in ("missing_keys", "unexpected_keys", "mismatched_keys")):
        raise RuntimeError(f"the checkpoint was not read whole: {info}")
    model = model.to(dtype).eval()
    for name, tensor in cases.weights(dtype, setting).items():
        held = model.get_parameter(cases.published_name(name))
        if held.dtype != dtype or not torch.equal(held, tensor):
            raise RuntimeError(f"{name} was not loaded as drawn")
    return model


def run(model: Any, setting: cases.Setting) -> dict[str, Any]:
    """The calls of ``sigma_cases.calls`` with one cache, observed."""
    observed: list[tuple[str, torch.Tensor]] = []
    handles = [
        model.encoder.register_forward_pre_hook(
            lambda module, args: observed.append(("backbone_input", args[0].clone()))
        ),
        model.encoder.register_forward_hook(
            lambda module, args, output: observed.append(
                ("backbone_output", output.clone())
            )
        ),
        model.diffusion_head.register_forward_hook(
            lambda module, args, output: observed.append(
                ("head_output", output.clone())
            )
        ),
    ]
    attention: list[dict[str, Any]] = []
    original = torch.nn.functional.scaled_dot_product_attention

    def observed_attention(query, key, value, attn_mask=None, *args, **kwargs):
        out = original(query, key, value, attn_mask, *args, **kwargs)
        attention.append(
            {
                "query": layout(query),
                "key": layout(key),
                "value": layout(value),
                "mask": layout(attn_mask),
                "output": layout(out),
            }
        )
        return out

    module = sys.modules[type(model).__module__]
    cache = module.KVCache(setting.layers)
    table = model.replaid_embedding_matrix().float()
    results: dict[str, Any] = {}
    try:
        with (
            torch.no_grad(),
            mock.patch.object(
                torch.nn.functional, "scaled_dot_product_attention", observed_attention
            ),
        ):
            for call in cases.calls(setting):
                observed.clear()
                attention.clear()
                written = call.start + int(call.positions.shape[1])
                key_valid = torch.ones(1, written, dtype=torch.bool)
                entry: dict[str, Any] = {}
                if call.kind == "write":
                    assert call.ids is not None
                    model._encode_clean(
                        call.ids, call.start, call.positions, key_valid, cache
                    )
                    if cache.seq_length() != written:
                        raise RuntimeError("the write did not extend the cache")
                    entry["cache"] = [
                        {"keys": describe(keys), "values": describe(values)}
                        for keys, values in zip(cache.keys, cache.values, strict=True)
                    ]
                else:
                    assert call.z is not None and call.gamma is not None
                    logits, guided, mean, nfe = model._denoise_block(
                        call.z,
                        call.gamma,
                        cache,
                        key_valid[:, : call.start],
                        call.positions,
                        table,
                        call.self_condition,
                        call.guidance,
                    )
                    if cache.seq_length() != call.start:
                        raise RuntimeError("a step changed the cache")
                    entry["logits"] = describe(logits)
                    entry["argmax"] = logits.argmax(-1)[0].tolist()
                    entry["guided"] = describe(guided)
                    entry["mean"] = describe(mean)
                    entry["calls"] = nfe
                entry["observed"] = [
                    {"point": point, **describe(tensor)} for point, tensor in observed
                ]
                entry["attention"] = list(attention)
                results[call.name] = entry
    finally:
        for handle in handles:
            handle.remove()
    first, last = model.gamma_bounds()
    return {
        "calls": results,
        "normalized_embedding_matrix": describe(table),
        "gamma_endpoints": [describe(first), describe(last)],
    }


def inputs_record(dtype: torch.dtype, setting: cases.Setting) -> dict[str, Any]:
    record: dict[str, Any] = {
        "weights": {
            name: sha256(tensor)
            for name, tensor in cases.weights(dtype, setting).items()
        },
        "calls": {},
    }
    for call in cases.calls(setting):
        record["calls"][call.name] = {
            "kind": call.kind,
            "start": call.start,
            "positions": call.positions[0].tolist(),
            "ids": None if call.ids is None else describe(call.ids),
            "z": None if call.z is None else describe(call.z),
            "gamma": None if call.gamma is None else describe(call.gamma),
            "self_condition": None
            if call.self_condition is None
            else describe(call.self_condition),
            "guidance": call.guidance,
        }
    return record


def environment() -> dict[str, Any]:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": importlib.metadata.version("transformers"),
        "platform": platform.platform(terse=True),
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "default_dtype": str(torch.get_default_dtype()).removeprefix("torch."),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "generator_device": cases.GENERATOR_DEVICE,
        "sdpa_backends_enabled": {
            "flash": torch.backends.cuda.flash_sdp_enabled(),
            "mem_efficient": torch.backends.cuda.mem_efficient_sdp_enabled(),
            "math": torch.backends.cuda.math_sdp_enabled(),
            "cudnn": torch.backends.cuda.cudnn_sdp_enabled(),
        },
    }


def compact(text: str) -> str:
    """Put the innermost lists of numbers on one line."""
    return re.sub(
        r"\[\s*([-\d.e+, \n]*?)\s*\]",
        lambda match: "[" + ", ".join(match.group(1).split()).replace(",,", ",") + "]",
        text,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--publisher", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    arguments = parser.parse_args()
    torch.set_num_threads(1)
    publisher = arguments.publisher.resolve()
    files = {name: file_sha256(publisher / name) for name in READ_FILES}
    published = json.loads((publisher / "config.json").read_text())
    # The configuration of each setting is the published one with the
    # setting's sizes.
    expected = cases.published_config(cases.BASE)
    sized = {*cases.BASE.sizes(), "max_position_embeddings"}
    if set(published) != set(expected) or any(
        published[key] != expected[key] for key in expected if key not in sized
    ):
        raise RuntimeError("the published config.json is not the one in sigma_cases")
    with tempfile.TemporaryDirectory() as temporary:
        workdir = Path(temporary)
        for setting in cases.SETTINGS:
            runs = {}
            for name, dtype in DTYPES.items():
                model = build(publisher, setting, dtype, workdir)
                runs[name] = {
                    "inputs": inputs_record(dtype, setting),
                    **run(model, setting),
                }
                del model
            record = {
                "repository": cases.REPOSITORY,
                "revision": cases.REVISION,
                "publisher_files": files,
                "environment": environment(),
                "setting": setting.name,
                "sizes": setting.sizes(),
                "runs": runs,
            }
            path = arguments.output / f"{PREFIX}.{setting.name}.json"
            path.write_text(compact(json.dumps(record, indent=1)) + "\n")
            print(f"wrote {path}")


if __name__ == "__main__":
    main()
