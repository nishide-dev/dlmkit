"""Record what the publisher's Nemotron-Labs-Sigma code (its own
``modeling_nemotron_labs_sigma.py``) computes on the published weights of
``nvidia/Nemotron-Labs-Sigma-8B-instruct`` and
``nvidia/Nemotron-Labs-Sigma-distill-8B-nfe4``, for the comparison with
DLMKit's port (``compare_sigma_8b.py``). The cases, the registry, the
judgement and the guards are in ``sigma_validation.py``.

Not run by the test suite. It runs in a throwaway environment that has torch,
transformers, safetensors, tokenizers and jinja2 at the versions of this
repository's lock file and no DLMKit, from the repository root, on one GPU
(the two sides run one after the other, never on the device at once)::

    CUDA_VISIBLE_DEVICES=<one device> HF_HUB_OFFLINE=1 \\
        HF_MODULES_CACHE=<a new temporary directory> \\
        <environment>/bin/python -I \\
        tests/models/ports/generate_sigma_8b_references.py \\
        --instruct <the snapshot directory of the Instruct model's pinned revision> \\
        --distilled <the snapshot directory of the distilled model's pinned revision> \\
        --output outputs/nemotron-labs-sigma-8b/reference

This file holds none of the publisher's code. It loads the publisher's model
from each snapshot as the model cards do (``AutoModel.from_pretrained(...,
trust_remote_code=True)``, which copies the code files into
``HF_MODULES_CACHE``, then ``.cuda().to(torch.bfloat16).eval()``) and its
tokenizer (``AutoTokenizer.from_pretrained(..., trust_remote_code=True)``),
and calls the model's ``generate`` and the two methods its ``generate`` calls
for a write and a denoising step (``_encode_clean`` and ``_denoise_block``).
Nothing in the publisher's computation is replaced. The values are observed,
in the order the calls produce them, by forward hooks on its backbone
(``encoder``: its first argument and its output) and output layer
(``diffusion_head``: its output), and by wrapping those two methods on the
model instance (a step's state, noise level and self-conditioning estimate
before it, what it returns after it; the cache's keys and values after a
write). Values local to the publisher's methods (the unconditional logits,
the update's intermediate values, the random draws) are not observed.

It refuses to run without ``HF_HUB_OFFLINE=1`` or ``HF_MODULES_CACHE``, with
``HF_TOKEN`` or ``HUGGING_FACE_HUB_TOKEN`` set (the command reads local files
only; this is not an isolation from the network), with torch's default dtype
other than float32, with more than one visible GPU, with files other than the
pinned ones (every weight shard is hashed whole once, before loading), on a
working tree that differs from its commit under the code paths, or into an
output directory that is not new or empty, or that git tracks. When the
device runs out of memory, the material in which it did is recorded as such
(the comparison's items on it are then inconclusive) and the run goes on.

What it records (``reference.json`` in ``--output``), for each checkpoint in
turn (the first freed before the second is loaded):

- the SHA-256 and size of each weight shard and the SHA-256 of the other
  files read; the SHA-256 of every tensor of the loaded model by published
  name; the normalised embedding table and the ends of the noise level;
- the prompts' ids (the registered prompts, and for the Instruct model the
  network case's prompt and written block);
- the network case on the Instruct model: the prompt written, two guided
  steps on the next block, the block written, an unguided step on the block
  after it, with seeded states and estimates (synthetic, not those of a run
  of the routine); every call's observed values, the cache after each
  write, and the layouts of the attention's inputs and output with the
  kernel torch's dispatch chooses for them (an observation);
- every registered generation run: ``generate`` on the prompt with the
  set's arguments and a generator on the device seeded with the registered
  seed; the tokens, ``nfe``, every call and every step;
- the determinism probes: the network case and the first run of G1 and of G3
  made a second time in the same process, with the SHA-256 of the first
  recording and of the repeat;
- the defaults of ``generate``'s signature, the first draw of a seeded
  generator on the device, the library versions, the GPU's model, CUDA and
  cuDNN, torch's settings, and the largest memory allocated on the device
  per material and over the run.

``--tiny`` runs the same on the CPU on two tiny seeded checkpoints in the
publisher's layout (written into a temporary directory with the publisher's
code files from ``--instruct``) with a stand-in tokenizer and a budget of
``sigma_validation.TINY_MAX_NEW_TOKENS`` new tokens; it records the state of
the tree without refusing it. The record holds no host name, path, device
number or timing.
"""

import argparse
import contextlib
import functools
import inspect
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

from tests.models.ports import sigma_validation as v  # noqa: E402


class Recorder:
    """The observed values of the publisher's calls inside the context, in
    order: every backbone call (its kind from the method that makes it) and
    every denoising step."""

    def __init__(self, model: Any, attention: bool) -> None:
        self.model = model
        self.attention = attention
        self.calls: list[dict[str, Any]] = []
        self.steps: list[dict[str, Any]] = []
        self.pending: list[tuple[str, int, int, int | None, Any]] = []

    def _backbone_input(
        self, _module: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> None:
        kind, first, count, context, ids = self.pending.pop(0)
        call = v.new_call(kind, first, count, context, self.attention)
        call["position_ids"] = v.observed_ids(kwargs["position_ids"])
        call["ids"] = ids
        call["backbone_input"] = v.describe(args[0])
        self.calls.append(call)

    def _backbone_output(self, _module: Any, _args: Any, output: Any) -> None:
        self.calls[-1]["backbone_output"] = v.describe(output)

    def _head_output(self, _module: Any, _args: Any, output: Any) -> None:
        self.calls[-1]["head_output"] = v.describe(output)

    @contextlib.contextmanager
    def observing(self) -> Generator[None]:
        model = self.model
        encode_clean = model._encode_clean
        denoise_block = model._denoise_block
        write_signature = inspect.signature(encode_clean)
        step_signature = inspect.signature(denoise_block)

        def observed_write(*args: Any, **kwargs: Any) -> Any:
            given = write_signature.bind(*args, **kwargs).arguments
            cache = given["cache"]
            start = int(given["start"])
            token_ids = given["token_ids"]
            written = v.ids_summary(token_ids.reshape(-1).tolist())
            count = int(token_ids.shape[1])
            self.pending = [("write", start, count, start, written)]
            if cache.seq_length() != start:
                raise SystemExit("a write does not follow the cache")
            out = encode_clean(*args, **kwargs)
            self.calls[-1]["cache"] = v.describe_layers(
                zip(cache.keys, cache.values, strict=True)
            )
            return out

        def observed_step(*args: Any, **kwargs: Any) -> Any:
            given = step_signature.bind(*args, **kwargs).arguments
            z = given["z"]
            context = given["cache"].seq_length()
            self.pending = [
                ("conditional", context, int(z.shape[1]), context, None),
                ("unconditional", context, int(z.shape[1]), None, None),
            ]
            before = len(self.calls)
            out = denoise_block(*args, **kwargs)
            logits, guided, mean = out[0], out[1], out[2]
            self.steps.append(
                v.step_record(
                    z,
                    given["gamma_t"],
                    given["x_selfcond"],
                    (logits, guided, mean),
                    len(self.calls) - before,
                )
            )
            return out

        handles = [
            model.encoder.register_forward_pre_hook(
                self._backbone_input, with_kwargs=True
            ),
            model.encoder.register_forward_hook(self._backbone_output),
            model.diffusion_head.register_forward_hook(self._head_output),
        ]
        try:
            with (
                mock.patch.object(model, "_encode_clean", observed_write),
                mock.patch.object(model, "_denoise_block", observed_step),
            ):
                yield
        finally:
            for handle in handles:
                handle.remove()


def load(directory: Path, device: torch.device) -> Any:
    """The publisher's model, read as its model cards read it."""
    model = AutoModel.from_pretrained(directory, trust_remote_code=True)
    model = model.cuda() if device.type == "cuda" else model.to(device)
    model = model.to(torch.bfloat16).eval()
    v.check_placed(v.placement(model, device))
    return model


def network_case(
    model: Any, ids: list[int], answer: list[int], device: torch.device
) -> dict[str, Any]:
    """The network case (see ``sigma_validation.NETWORK_STEPS``), made with
    the methods the publisher's ``generate`` calls, as it calls them."""
    module = sys.modules[type(model).__module__]
    recorder = Recorder(model, attention=True)
    length = len(ids)
    with (
        torch.no_grad(),
        recorder.observing(),
        v.attention_layouts(recorder.calls),
    ):
        cache = module.KVCache(model.config.num_hidden_layers)
        prompt = torch.tensor([ids], dtype=torch.long, device=device)
        valid = torch.ones(1, length, dtype=torch.bool, device=device)
        positions = torch.arange(length, device=device)[None]
        model._encode_clean(prompt, 0, positions, valid, cache)
        table = model.replaid_embedding_matrix().float()

        def steps(first: int, chosen: tuple[v.NetworkStep, ...]) -> None:
            where = (first + torch.arange(v.BLOCK, device=device))[None]
            for step in chosen:
                estimate = v.network_estimate(step)
                model._denoise_block(
                    v.network_state(step).to(device),
                    v.network_gamma(step).to(device),
                    cache,
                    valid,
                    where,
                    table,
                    None if estimate is None else estimate.to(device),
                    step.guidance,
                )

        steps(length, v.NETWORK_STEPS_BEFORE_WRITE)
        valid = torch.cat(
            [valid, torch.ones(1, v.BLOCK, dtype=torch.bool, device=device)], dim=1
        )
        written = torch.tensor([answer], dtype=torch.long, device=device)
        block = (length + torch.arange(v.BLOCK, device=device))[None]
        model._encode_clean(written, length, block, valid, cache)
        steps(length + v.BLOCK, v.NETWORK_STEPS_AFTER_WRITE)
    return {"calls": recorder.calls, "steps": recorder.steps}


def generation_run(
    model: Any, run: v.Run, ids: list[int], device: torch.device, tiny: bool
) -> dict[str, Any]:
    """One run of the publisher's ``generate``, observed."""
    recorder = Recorder(model, attention=False)
    arguments = v.reference_arguments(run, tiny)
    prompt = torch.tensor([ids], dtype=torch.long, device=device)
    generator = torch.Generator(device=device).manual_seed(v.SEED)
    with torch.no_grad(), recorder.observing():
        out, nfe = model.generate(prompt, generator=generator, **arguments)
    if out.shape[0] != 1 or out[0, : len(ids)].tolist() != ids:
        raise SystemExit(f"{run.name}: the output does not start with the prompt")
    v.print_progress(run.name, len(recorder.calls), int(nfe))
    return {
        "prompt_ids": ids,
        "arguments": arguments,
        "calls": recorder.calls,
        "steps": recorder.steps,
        "tokens": out[0, len(ids) :].tolist(),
        "nfe": int(nfe),
    }


def generate_defaults(model: Any) -> dict[str, Any]:
    parameters = inspect.signature(model.generate).parameters
    return {name: parameters[name].default for name in v.SIGNATURE_DEFAULTS}


def record_checkpoint(
    side: v.Side,
    checkpoint: v.Checkpoint,
    directory: Path,
    weights: dict[str, Any],
    files: dict[str, str],
) -> None:
    """Load ``checkpoint`` from ``directory`` and record what the side
    records of it; the model is freed after."""
    device = side.device
    entry: dict[str, Any] = {"weights": weights, "files": files}
    side.record["checkpoints"][checkpoint.key] = entry
    model = side.measured(
        f"load/{checkpoint.key}", functools.partial(load, directory, device)
    )
    if side.tiny:
        words: v.Words = v.tiny_words(checkpoint)
    else:
        loaded = AutoTokenizer.from_pretrained(directory, trust_remote_code=True)
        words = v.HubWords(loaded)
    side.prompts(checkpoint, words)
    if v.is_out_of_memory(model):
        entry["tensors"] = model
    else:
        first, last = model.gamma_bounds()
        entry.update(
            {
                "placement": v.placement(model, device),
                "tensors": {
                    name: v.sha256(tensor)
                    for name, tensor in model.state_dict().items()
                },
                "table": v.describe(model.replaid_embedding_matrix()),
                "gamma_endpoints": [v.describe(first), v.describe(last)],
            }
        )
        side.record["generate_defaults"] = generate_defaults(model)
    side.material(checkpoint, model)
    del model
    v.release(device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--instruct", type=Path, required=True)
    parser.add_argument("--distilled", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tiny", action="store_true")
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
    code = v.check_clean(args.tiny)
    output = v.check_output(args.output)
    snapshots = {
        v.INSTRUCT.key: args.instruct.resolve(),
        v.DISTILLED.key: args.distilled.resolve(),
    }
    for directory in snapshots.values():
        v.check_code_files(directory)
    v.set_torch_settings()
    device = v.device_for(args.tiny)
    side = v.Side(args.tiny, device, network_case, generation_run)
    with tempfile.TemporaryDirectory() as temporary:
        for checkpoint in v.CHECKPOINTS:
            snapshot = snapshots[checkpoint.key]
            if args.tiny:
                directory = Path(temporary) / checkpoint.key
                weights = v.write_tiny_checkpoint(directory, checkpoint, snapshot)
                files = v.check_code_files(directory)
            else:
                directory = snapshot

                def resolve(name: str, directory: Path = directory) -> Path:
                    return directory / name

                files = v.check_files(resolve, checkpoint, checkpoint.files)
                weights = v.check_shards(resolve, checkpoint)
            record_checkpoint(side, checkpoint, directory, weights, files)
    record: dict[str, Any] = {
        "schema": v.SCHEMA,
        "kind": "reference",
        "name": v.NAME,
        "mode": "tiny" if args.tiny else "published",
        "code": code,
        "environment": v.environment(device),
        "torch_settings": v.torch_settings(),
        "generator": v.generator_draw(device),
        **side.result(),
    }
    v.write_json(output / "reference.json", record)
    v.print_progress("wrote", output / "reference.json")
    for probe, found in record["determinism"].items():
        v.print_progress("determinism", probe, found.get("equal"))


if __name__ == "__main__":
    main()
