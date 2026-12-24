"""Record what transformers' ``DiffusionGemmaForBlockDiffusion`` (the
publisher's model, in transformers itself) computes on the fixed inputs of
``diffusion_gemma_validation.py``, for the comparison with DLMKit's port
(``compare_diffusion_gemma.py``).

Not run by the test suite. It runs in this repository's environment (the
publisher's code is transformers' own), from the repository root, on the
visible GPUs (two 48 GiB devices for the published weights: one process
cannot hold both models, so this side runs first and saves what the port's
side needs)::

    CUDA_VISIBLE_DEVICES=<two devices> HF_HUB_OFFLINE=1 uv run --locked python \\
        tests/models/ports/generate_diffusion_gemma_references.py reference \\
        --output outputs/diffusion-gemma/reference

    CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 uv run --locked python \\
        tests/models/ports/generate_diffusion_gemma_references.py plan

``reference`` loads the model at the pinned revision from the local Hub cache
in bfloat16, placed over the visible devices by transformers' ``device_map``
(``diffusion_gemma_validation.device_map``: the embeddings, the output layer
and the vision tower with the first ``--first-device-layers`` layers of the
encoder and the decoder on the first device, the other layers and the final
norms on the others), with SDPA attention and transformers' default experts
implementation, also in the tiny run (``--experts`` loads with another,
through ``from_pretrained``'s ``experts_implementation``; the record holds the
value asked for, ``None`` for the default, and the implementations the text
layers run, read from their modules; the port is loaded asking for the same
value, nothing for the default, and must run the same). It refuses to run
without ``HF_HUB_OFFLINE=1``, with safetensors files other than the pinned
ones, on a working tree that differs from its commit under the code paths
(``--allow-dirty`` runs anyway and records it), or into an output directory
that is not new or empty, or that git tracks.

For each logits case it makes these calls, each on a new cache, as
transformers' generation makes them (``publisher_call``: the encoder writes
the clean positions into the ``DynamicCache`` built from the configuration,
whose sliding layers keep the last ``sliding_window - 1`` positions, with the
masks of ``create_masks_for_generate`` and int32 positions; the model's
forward then reads it for the canvas with the mask mapping of
``create_diffusion_decoder_attention_mask``):

- ``noise-1.0``, ``noise-0.5``: a canvas of the answer's tokens with that
  fraction replaced by uniform ids, without a self-conditioning estimate;
- ``estimate-all``: a batch of two rows on the same prefix, the
  ``noise-0.5`` and ``noise-1.0`` canvases, each with its own synthetic
  estimate (``diffusion_gemma_validation.estimate``, in the form generation
  feeds back) and no mask, the call generation makes;
- ``estimate-mixed``: the same rows, the first with its estimate and the
  second without one (zeros and a per-row mask, which generation never
  passes);
- ``second-first`` then ``second``: a canvas (``noise-0.1``) after the prefix,
  then that canvas written by the encoder after the cached prefix and a new
  canvas (``noise-1.0``) read after it.

Each output records ``prefix_writes``, the number of encoder calls that wrote
its clean prefix (2 for ``second``, 1 for the others).

Each call's outputs are the canvas logits (the model's own) and the clean
positions' logits (the encoder's last hidden state through the same output
layer and soft cap; transformers' model has no output there). Every output
is summarised in the record (``summarise``: SHA-256, argmax, non-finite
entries, values at fixed coordinates); the window-active canvas outputs
of every call, and the clean outputs of ``noise-1.0`` and ``second``, are
also saved, as the output layer's bfloat16 result before the soft cap, from which
the float32 logits are recomputed bit for bit (checked against the SHA-256)
on the port's side (``tensors/<case>.safetensors``). If the soft cap
does not reproduce the model's logits from it, the float32 logits are saved
instead.

For each generation case, ``generate`` with the checkpoint's generation
configuration (one canvas), or with the end-of-sequence rule disabled for
runs of several canvases, from ``torch.manual_seed(seed)``: the tokens
(padded to the full width), the number of decoder calls and the SHA-256 of
each decoder call's last hidden state; ``prefix_writes`` is the number of
canvases (the routine's encoder writes the prompt, then each canvas).

A determinism probe repeats the ``noise-1.0`` call of the first case inside
the window and the first beyond it, and compares the SHA-256.
Nothing makes the GPU kernels deterministic (no deterministic algorithms are
requested); the probe shows only repeatability within the process.

``--tiny`` runs the whole command on the CPU on a tiny random checkpoint in
the publisher's layout (written by transformers' own class into a temporary
directory under the output, with a generation configuration of 4 steps, and
removed at the end), with the prompt lengths scaled to its window of 8; it
does not check the tree. ``plan`` prints the device maps of both models and,
per device, the bytes counted for the weights and for the largest logits
call (``COUNTED``; ``NOT_COUNTED`` lists what is not), from the
configuration on the meta device; nothing is loaded.

Each call's outputs are copied to the CPU before the next call; the clean
positions' soft cap is computed a few positions at a time on the output
layer's device. The record holds the largest memory allocated on each device
(``torch.cuda.max_memory_allocated``) per case, per generation run and over
the run.

Everything goes to ``--output``: ``reference.json`` and ``tensors/``. The
record holds the library versions, the device kinds and the placement, with
the devices named by their order (``first``, ``second``), and no host name,
path, device number or timing.
"""

import argparse
import contextlib
import json
import shutil
import sys
import tempfile
from collections.abc import Callable, Generator, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import torch
from safetensors.torch import save_file
from torch import Tensor, nn
from transformers import DynamicCache
from transformers.models.diffusion_gemma import (
    DiffusionGemmaConfig as TransformersDiffusionGemmaConfig,
)
from transformers.models.diffusion_gemma import DiffusionGemmaForBlockDiffusion

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.models.ports import diffusion_gemma_validation as v  # noqa: E402

DTYPE = torch.bfloat16
FIRST_DEVICE_LAYERS = 15
TINY_STEPS = 4
TINY_SEED = 3


# --- the tiny checkpoint ------------------------------------------------------


def write_tiny(directory: Path) -> None:
    """The tiny random checkpoint of the port's tests in the publisher's
    layout (transformers' own class, with a vision tower), and a generation
    configuration of ``TINY_STEPS`` steps with the end-of-sequence ids
    within its vocabulary."""
    from transformers.models.diffusion_gemma.generation_diffusion_gemma import (
        DiffusionGemmaGenerationConfig,
        EntropyBoundSamplerConfig,
    )

    from tests.models.ports.test_diffusion_gemma import C
    from tests.models.ports.test_diffusion_gemma_published import write_published

    write_published(directory, seed=TINY_SEED)
    DiffusionGemmaGenerationConfig(
        max_denoising_steps=TINY_STEPS,
        max_new_tokens=C,
        t_min=0.4,
        t_max=0.8,
        sampler_config=EntropyBoundSamplerConfig(entropy_bound=0.1),
        stability_threshold=1,
        confidence_threshold=0.005,
        eos_token_id=[1, 50],
        pad_token_id=0,
    ).save_pretrained(directory)


@contextlib.contextmanager
def source(output: Path, tiny: bool) -> Generator[tuple[str, str | None], None, None]:
    """The checkpoint to read: the pinned repository, or a tiny checkpoint
    written into a temporary directory under ``output`` (removed after)."""
    if not tiny:
        yield v.REPOSITORY, v.REVISION
        return
    directory = Path(tempfile.mkdtemp(prefix="tiny-checkpoint-", dir=output))
    try:
        write_tiny(directory)
        yield str(directory), None
    finally:
        shutil.rmtree(directory)


def checkpoint_file(name: str, revision: str | None, filename: str) -> Path:
    """A file of the checkpoint: from the local Hub cache, or the directory."""
    if revision is None:
        return Path(name) / filename
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(name, filename, revision=revision, local_files_only=True)
    )


def devices(tiny: bool) -> list[Any]:
    """The visible GPUs in order, or the CPU for the tiny run (as two devices,
    so that the placement is exercised).

    Raises:
        SystemExit: Without a GPU for a run on the published weights.
    """
    if tiny:
        return ["cpu", "cpu"]
    if not torch.cuda.is_available():
        raise SystemExit("this command needs the GPUs (set CUDA_VISIBLE_DEVICES)")
    return list(range(torch.cuda.device_count()))


def canvas_length(model: DiffusionGemmaForBlockDiffusion) -> int:
    length = model.config.canvas_length
    if length is None:
        raise SystemExit("the checkpoint's configuration sets no canvas length")
    return int(length)


def load_publisher(
    name: str,
    revision: str | None,
    placed: Sequence[Any],
    first_layers: int,
    experts: str | None,
    loading: dict[str, Any] | None = None,
) -> tuple[DiffusionGemmaForBlockDiffusion, dict[str, str]]:
    """transformers' model in bfloat16 over ``placed``, and its placement by
    device label (checked tensor by tensor after loading). ``loading``
    receives transformers' loading report (missing keys and the like)."""
    # A local directory (the tiny run) has no revision; transformers ignores it.
    pinned = revision or "main"
    config = TransformersDiffusionGemmaConfig.from_pretrained(name, revision=pinned)
    with torch.device("meta"):
        skeleton = DiffusionGemmaForBlockDiffusion(config)
        skeleton.tie_weights()
    labels = v.device_labels(len(placed))
    placement = v.device_map(skeleton, labels, first_layers)
    missing = v.uncovered(v.tensor_names(skeleton), placement)
    if missing:
        raise SystemExit(f"the device map leaves out {missing[:5]}")
    planned = v.on_devices(placement, labels, placed)
    # With the loading report, from_pretrained returns a pair.
    model, report = cast(
        tuple[DiffusionGemmaForBlockDiffusion, dict[str, Any]],
        DiffusionGemmaForBlockDiffusion.from_pretrained(
            name,
            revision=pinned,
            dtype=DTYPE,
            device_map=planned,
            attn_implementation="sdpa",
            # None: transformers' default.
            experts_implementation=experts,
            output_loading_info=True,
        ),
    )
    if loading is not None:
        loading.update(report)
    v.check_placed(model, planned)
    return model.eval(), placement


# --- the calls ----------------------------------------------------------------


class Output:
    """An output of a call, on the CPU: the output layer's bfloat16 result
    before the soft cap, the float32 logits, and whether the soft cap
    (computed on the output layer's device, :func:`v.softcap_to_cpu`)
    recomputes the logits bit for bit from the bfloat16 result."""

    def __init__(self, raw: Tensor, logits: Tensor, reconstructs: bool) -> None:
        self.raw = raw
        self.logits = logits
        self.reconstructs = reconstructs


@contextlib.contextmanager
def captured(module: nn.Module) -> Generator[list[Tensor], None, None]:
    """The outputs of ``module`` while the context is open."""
    outputs: list[Tensor] = []
    handle = module.register_forward_hook(lambda _m, _i, out: outputs.append(out))
    try:
        yield outputs
    finally:
        handle.remove()


def publisher_call(
    model: DiffusionGemmaForBlockDiffusion,
    cache: DynamicCache,
    clean: Tensor,
    canvas: Tensor,
    estimate: Tensor | None = None,
    has_estimate: Tensor | None = None,
) -> tuple[Output, Output]:
    """transformers' call that writes ``clean`` after the cached positions
    and reads them for ``canvas``, as ``generate`` makes it: the encoder with
    the masks of ``create_masks_for_generate`` over an all-true padding mask
    of the whole prefix and int32 positions, then the model's forward on the
    canvas with the mask mapping of ``create_diffusion_decoder_attention_mask``
    (``has_estimate``, which ``generate`` never passes, only for a batch that
    mixes rows with and without an estimate). Returns the canvas's output and
    the clean positions' (the encoder's last hidden state through the output
    layer and the soft cap), both moved to the CPU before the next call. The
    soft cap of the clean positions is computed on the output layer's device
    a few positions at a time (:func:`v.softcap_to_cpu`), so that no
    full-size float32 temporaries are allocated there."""
    past = cache.get_seq_length()
    batch, written = clean.shape
    end = past + written
    # As generate: the encoder's ids cloned into a contiguous tensor.
    clean = clean.clone(memory_format=torch.contiguous_format)
    device = clean.device
    cap = float(model.final_logit_softcapping)
    padding = torch.ones(batch, end, dtype=torch.bool, device=device)
    positions = torch.arange(past, end, dtype=torch.int32, device=device)[None]
    options: dict[str, Any] = {}
    if estimate is not None:
        options["self_conditioning_logits"] = estimate
    if has_estimate is not None:
        options["self_conditioning_mask"] = has_estimate
    with torch.no_grad():
        masks = model.model.encoder.create_masks_for_generate(
            config=model.config,
            inputs_embeds=torch.empty(
                batch, written, 0, dtype=model.dtype, device=device
            ),
            attention_mask=padding,
            cache=cache,
            position_ids=positions,
        )
        hidden = model.model.encoder(
            input_ids=clean, attention_mask=masks, cache=cache, position_ids=positions
        ).last_hidden_state
        mapping = model.model.decoder.create_diffusion_decoder_attention_mask(
            config=model.config,
            inputs_embeds=canvas.unsqueeze(-1),
            cache=cache,
            decoder_attention_mask=torch.nn.functional.pad(
                padding, (0, canvas.shape[1]), value=True
            ),
        )
        with captured(model.lm_head) as raw:
            out = model(
                decoder_input_ids=canvas,
                decoder_attention_mask=mapping,
                cache=cache,
                decoder_position_ids=torch.arange(
                    end, end + canvas.shape[1], dtype=torch.int32, device=device
                )[None],
                **options,
            )
            (canvas_raw,) = raw
            raw.clear()
        clean_raw = model.lm_head(hidden)
        del hidden
    canvas_logits = out.logits.cpu()
    del out
    canvas_out = Output(
        canvas_raw.cpu(),
        canvas_logits,
        v.bit_equal(v.softcap_to_cpu(canvas_raw, cap), canvas_logits),
    )
    del canvas_raw
    clean_out = Output(clean_raw.cpu(), v.softcap_to_cpu(clean_raw, cap), True)
    del clean_raw
    return canvas_out, clean_out


def _ids(rows: Sequence[Sequence[int]], device: Any) -> Tensor:
    return torch.tensor(rows, dtype=torch.long, device=device)


def case_inputs(
    case: v.LogitsCase, tokenizer: v.Tokenizer, vocab: int, canvas: int, tiny: bool
) -> dict[str, Any]:
    """The ids of a logits case: the prefix, the canvases of the calls, and
    the estimate's seed."""
    prefix = v.prompt_ids(
        tokenizer, case.passages, v.case_length(case, tiny), question=case.question
    )
    generator = torch.Generator().manual_seed(case.seed)

    def noisy(noise: float) -> list[int]:
        return v.canvas_ids(tokenizer, case.answer, canvas, vocab, noise, generator)

    return {
        "prefix": prefix,
        "canvas": {
            "noise-1.0": noisy(v.NOISE_HIGH),
            "noise-0.5": noisy(v.NOISE_MID),
            "noise-0.1": noisy(v.NOISE_LOW),
            "second": noisy(v.NOISE_HIGH),
        },
        "estimate_seed": case.seed * 1000 + 7,
    }


class Saver:
    """The tensors of one case, written to one safetensors file."""

    def __init__(self, directory: Path, name: str) -> None:
        self.path = directory / f"{name}.safetensors"
        self.tensors: dict[str, Tensor] = {}

    def add(self, key: str, output: Output) -> dict[str, Any]:
        reconstructs = output.reconstructs
        stored = output.raw if reconstructs else output.logits
        name = f"{key}.raw" if reconstructs else f"{key}.logits"
        self.tensors[name] = stored.detach().cpu().contiguous()
        return {
            "file": self.path.name,
            "key": name,
            "softcap_reconstructs": reconstructs,
        }

    def write(self) -> dict[str, Any] | None:
        if not self.tensors:
            return None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        save_file(self.tensors, str(self.path))
        return {"sha256": v.file_sha256(self.path), "size": self.path.stat().st_size}


def run_case(
    model: DiffusionGemmaForBlockDiffusion,
    case: v.LogitsCase,
    inputs: dict[str, Any],
    window: int,
    tensors: Path,
    memory: v.PeakMemory,
) -> dict[str, Any]:
    """The calls of one logits case and the record of their outputs, with
    the largest memory allocated on each device during the case."""
    device = model.model.decoder.embed_tokens.weight.device
    text = model.config.get_text_config(decoder=True)
    prefix = _ids([inputs["prefix"]], device)
    clean = prefix.shape[1]
    canvas = inputs["canvas"]
    saver = Saver(tensors, case.name)
    outputs: dict[str, Any] = {}

    def record(
        call: str, kind: str, output: Output, length: int, save: bool, writes: int = 1
    ) -> None:
        active = v.window_active(length, window)
        entry = {
            "call": call,
            "kind": kind,
            "clean_length": length,
            "window_active": active,
            "prefix_writes": writes,
            "summary": v.summarise(output.logits),
            "saved": saver.add(f"{call}.{kind}", output) if save and active else None,
        }
        outputs[f"{call}.{kind}"] = entry

    def fresh() -> DynamicCache:
        return DynamicCache(config=text)

    noise_high = _ids([canvas["noise-1.0"]], device)
    noise_mid = _ids([canvas["noise-0.5"]], device)
    for call, ids in (("noise-1.0", noise_high), ("noise-0.5", noise_mid)):
        out, clean_out = publisher_call(model, fresh(), prefix, ids)
        record(call, "canvas", out, clean, True)
        record(call, "clean", clean_out, clean, call == "noise-1.0")

    vocab = text.vocab_size
    width = noise_high.shape[1]
    first, second = (
        v.estimate(seed, width, vocab).to(device)
        for seed in v.estimate_seeds(inputs["estimate_seed"])
    )
    hashes = [v.sha256(first), v.sha256(second)]
    out, clean_out = publisher_call(
        model,
        fresh(),
        prefix.expand(2, -1),
        torch.cat([noise_mid, noise_high]),
        torch.stack([first, second]),
    )
    record("estimate-all", "canvas", out, clean, True)
    record("estimate-all", "clean", clean_out, clean, False)
    out, clean_out = publisher_call(
        model,
        fresh(),
        prefix.expand(2, -1),
        torch.cat([noise_mid, noise_high]),
        torch.stack([first, torch.zeros_like(first)]),
        torch.tensor([True, False], device=device),
    )
    del first, second
    record("estimate-mixed", "canvas", out, clean, True)
    record("estimate-mixed", "clean", clean_out, clean, False)

    cache = fresh()
    written = _ids([canvas["noise-0.1"]], device)
    out, _ = publisher_call(model, cache, prefix, written)
    record("second-first", "canvas", out, clean, True)
    out, clean_out = publisher_call(
        model, cache, written, _ids([canvas["second"]], device)
    )
    record("second", "canvas", out, clean + width, True, writes=2)
    record("second", "clean", clean_out, clean + width, True, writes=2)

    return {
        "name": case.name,
        "clean_length": clean,
        "inputs": {**inputs, "estimate_sha256": hashes},
        "outputs": outputs,
        "tensors": saver.write(),
        "peak_allocated_bytes": memory.segment(),
    }


@contextlib.contextmanager
def decoder_calls(decoder: nn.Module) -> Generator[list[str], None, None]:
    """The SHA-256 of the last hidden state of each decoder call."""
    hashes: list[str] = []

    def hook(_module: nn.Module, _inputs: object, output: Any) -> None:
        hashes.append(v.sha256(output.last_hidden_state))

    handle = decoder.register_forward_hook(hook)
    try:
        yield hashes
    finally:
        handle.remove()


def generation_prompt(
    case: v.GenerationCase, tokenizer: v.Tokenizer, tiny: bool
) -> list[int]:
    return v.prompt_ids(
        tokenizer,
        case.passages,
        v.case_length(case, tiny),
        question=case.question,
        suffix=v.LONG_QUESTION if case.question is None else "",
    )


def run_generation(
    model: DiffusionGemmaForBlockDiffusion,
    case: v.GenerationCase,
    prompt: list[int],
    window: int,
    memory: v.PeakMemory,
) -> dict[str, Any]:
    """The publisher's ``generate`` on one generation case."""
    device = model.model.decoder.embed_tokens.weight.device
    canvas = canvas_length(model)
    pad = model.generation_config.pad_token_id
    options: dict[str, Any] = {}
    if case.canvases > 1:
        options = {
            "max_new_tokens": case.canvases * canvas,
            "eos_token_id": v.NO_EOS,
            "pad_token_id": None,
        }
    ids = _ids([prompt] * case.batch, device)
    torch.manual_seed(case.seed)
    with torch.no_grad(), decoder_calls(model.model.decoder) as hashes:
        out = model.generate(ids, **options)
    sequences = out.sequences
    width = len(prompt) + case.canvases * canvas
    padded = torch.full((case.batch, width), 0 if pad is None else int(pad))
    padded[:, : sequences.shape[1]] = sequences.cpu()
    return {
        "name": case.name,
        "seed": case.seed,
        "batch": case.batch,
        "canvases": case.canvases,
        "prompt": prompt,
        "options": options,
        "window_active": v.generation_window_active(
            len(prompt), case.canvases, canvas, window
        ),
        "prefix_writes": case.canvases,
        "tokens": padded.tolist(),
        "generated_width": int(sequences.shape[1]),
        "nfe": len(hashes),
        "decoder_calls": hashes,
        "tokens_per_forward": [float(x) for x in out.tokens_per_forward.tolist()],
        "peak_allocated_bytes": memory.segment(),
    }


def determinism(
    model: DiffusionGemmaForBlockDiffusion,
    cases: Sequence[dict[str, Any]],
    window: int,
) -> list[dict[str, Any]]:
    """The ``noise-1.0`` call of the first case inside the window and the
    first beyond it, made again and compared by the SHA-256."""
    device = model.model.decoder.embed_tokens.weight.device
    text = model.config.get_text_config(decoder=True)
    picked: list[dict[str, Any]] = []
    for active in (False, True):
        for case in cases:
            if v.window_active(case["clean_length"], window) == active:
                picked.append(case)
                break
    probes = []
    for case in picked:
        prefix = _ids([case["inputs"]["prefix"]], device)
        canvas = _ids([case["inputs"]["canvas"]["noise-1.0"]], device)
        out, clean_out = publisher_call(
            model, DynamicCache(config=text), prefix, canvas
        )
        recorded = case["outputs"]
        probes.append(
            {
                "case": case["name"],
                "canvas_repeats": v.sha256(out.logits)
                == recorded["noise-1.0.canvas"]["summary"]["sha256"],
                "clean_repeats": v.sha256(clean_out.logits)
                == recorded["noise-1.0.clean"]["summary"]["sha256"],
            }
        )
    return probes


def tokenizer_for(
    name: str, revision: str | None, tiny: bool, vocab: int
) -> v.Tokenizer:
    if tiny:
        return v.TinyTokenizer(vocab)
    from transformers import AutoTokenizer

    return v.HubTokenizer(AutoTokenizer.from_pretrained(name, revision=revision))


def reference(args: argparse.Namespace) -> Path:
    """The ``reference`` command; returns the record's path."""
    output = v.check_output(args.output)
    if args.tiny:
        code = {**v.code_state(), "allow_dirty": True}
        torch.set_num_threads(1)
    else:
        v.check_offline()
        code = v.check_clean(args.allow_dirty)
    v.set_torch_settings()
    placed = devices(args.tiny)
    experts = args.experts
    with source(output, args.tiny) as (name, revision):
        weights = (
            v.check_weights(lambda f: checkpoint_file(name, revision, f))
            if not args.tiny
            else {
                "model.safetensors": {
                    "sha256": v.file_sha256(Path(name) / "model.safetensors")
                }
            }
        )
        generation_config = json.loads(
            checkpoint_file(name, revision, "generation_config.json").read_text()
        )
        memory = v.PeakMemory(placed)
        v.print_progress("loading the publisher's model")
        model, placement = load_publisher(
            name, revision, placed, args.first_device_layers, experts
        )
        text = model.config.get_text_config(decoder=True)
        window = int(text.sliding_window)
        canvas = canvas_length(model)
        vocab = int(text.vocab_size)
        tokenizer = tokenizer_for(name, revision, args.tiny, vocab)
        head, tail = v.template_parts(tokenizer)
        input_device = model.model.decoder.embed_tokens.weight.device
        logits_device = model.lm_head.weight.device
        if input_device != logits_device:
            raise SystemExit(
                "the output layer is not on the input's device: the routine's "
                "draws would come from two generators"
            )
        if placement["lm_head"] != v.device_labels(len(placed))[0]:
            raise SystemExit("the output layer is not on the first device")
        v.check_names()
        labels = v.device_labels(len(placed))
        loading = memory.segment()
        cases = []
        for case in v.LOGITS_CASES:
            inputs = case_inputs(case, tokenizer, vocab, canvas, args.tiny)
            v.print_progress(f"logits {case.name} (P = {len(inputs['prefix'])})")
            cases.append(
                run_case(model, case, inputs, window, output / "tensors", memory)
            )
        runs = []
        for gen in v.GENERATION_CASES:
            prompt = generation_prompt(gen, tokenizer, args.tiny)
            v.print_progress(f"generation {gen.name} (P = {len(prompt)})")
            runs.append(run_generation(model, gen, prompt, window, memory))
            v.print_progress(f"  nfe {runs[-1]['nfe']}")
        probes = determinism(model, cases, window)
        memory.segment()
        v.print_progress(f"determinism {probes}")
        record = {
            "schema": v.SCHEMA,
            "kind": "reference",
            "mode": "tiny" if args.tiny else "published",
            "repository": v.REPOSITORY if not args.tiny else None,
            "revision": revision,
            "weights": weights,
            "code": code,
            "environment": v.environment(placed),
            "torch_settings": v.torch_settings(),
            "dtype": str(DTYPE).removeprefix("torch."),
            "publisher_class": type(model).__name__,
            "experts_requested": experts,
            "implementation": v.implementation_in_effect(model),
            "placement": {
                "first_device_layers": args.first_device_layers,
                "devices": labels,
                "device_map": placement,
                "draw_device": labels[0],
                "loading_peak_allocated_bytes": loading,
            },
            "memory": {
                "peak_allocated_bytes": memory.overall,
                "measured": "torch.cuda.max_memory_allocated per device from "
                "before the model is loaded to the end of the run (tensors "
                "only, not the allocator's cache or the CUDA context); the "
                "loading's in the placement record, each case's and generation "
                "run's in its record",
            },
            "window": window,
            "canvas_length": canvas,
            "vocab_size": vocab,
            "softcap": float(model.final_logit_softcapping),
            "generation_config": generation_config,
            "chat": {"head": head, "tail": tail},
            "logits": cases,
            "generation": runs,
            "determinism": probes,
            "not_deterministic": (
                "no deterministic algorithms are requested; the GPU kernels may "
                "differ between processes, and the probe shows repeatability "
                "within this process only"
            ),
        }
    path = output / "reference.json"
    v.write_json(path, record)
    v.print_progress("wrote", path)
    return path


# What ``plan`` counts beyond the weights, in bytes, for one logits call of
# ``batch`` rows on a clean prefix of ``clean`` positions and a canvas of
# ``canvas``: tensors these scripts and the two models' Python code allocate
# on a device and hold at the same time, from the shapes; an upper bound
# where the code is not followed exactly.
COUNTED = (
    "weights (bfloat16, tied tensors once); the cache's keys and values of the "
    "device's layers, the same on both sides (transformers' cache built from "
    "the configuration): every clean position in a full-attention layer, the "
    "last sliding_window - 1 in a sliding one (the decoder writes nothing); "
    "one layer's activations at a time (hidden states, "
    "the attention's projections and an attention score matrix in float32 as "
    "the unfused path would hold it, the routed experts' inputs, intermediate "
    "and outputs, the dense MLP; an upper bound); on the first device, the "
    "output path: the port's [B, L, V] self-conditioning input (bfloat16, the "
    "estimate call only), its canvas copy and mask, the output layer's "
    "bfloat16 result, its float32 soft cap with two temporaries, and the "
    "concatenation of the clean and canvas logits; the publisher's canvas "
    "logits with the soft cap's temporaries, the output layer's bfloat16 "
    "result for the clean positions and one chunk (SOFTCAP_CHUNK positions) of "
    "its soft cap"
)
NOT_COUNTED = (
    "the CUDA context, cuBLAS workspaces, the caching allocator's reserve and "
    "fragmentation, kernels' internal workspaces, and the generation runs "
    "(DiffusionGemmaSampler's and generate's buffers); the measured peaks "
    "(torch.cuda.max_memory_allocated) in the run records replace these counts"
)


def counted_cache_bytes(
    text: Mapping[str, Any], batch: int, clean: int, layers: Sequence[int]
) -> int:
    """The bytes of the cache's keys and values of ``layers`` after a clean
    prefix of ``clean`` positions, as transformers' cache built from the
    configuration keeps them (both sides use it): every position in a
    full-attention layer, the last ``sliding_window - 1`` in a sliding one."""
    total = 0
    for index in layers:
        full = text["layer_types"][index] == "full_attention"
        head_dim = int(text["global_head_dim"] if full else text["head_dim"])
        kv_heads = int(
            text["num_global_key_value_heads"] if full else text["num_key_value_heads"]
        )
        kept = clean if full else min(clean, int(text["sliding_window"]) - 1)
        total += 2 * batch * kept * kv_heads * head_dim * 2
    return total


def counted_call_bytes(
    text: Mapping[str, Any],
    side: str,
    batch: int,
    clean: int,
    canvas: int,
    layers: Sequence[int],
    first: bool,
) -> int:
    """The bytes :data:`COUNTED` beyond the weights on one device for one
    call: ``layers`` are the indices of the layers on the device (encoder
    and decoder share them), ``first`` whether it holds the output layer."""
    hidden = int(text["hidden_size"])
    vocab = int(text["vocab_size"])
    heads = int(text["num_attention_heads"])
    length = clean + canvas
    tokens = batch * length
    total = counted_cache_bytes(text, batch, clean, layers)
    widest = 0
    for index in layers:
        full = text["layer_types"][index] == "full_attention"
        head_dim = int(text["global_head_dim"] if full else text["head_dim"])
        kv_heads = int(
            text["num_global_key_value_heads"] if full else text["num_key_value_heads"]
        )
        attention = (
            tokens * (2 * heads + 2 * kv_heads) * head_dim * 2
            + batch * heads * length * length * 4
        )
        experts = (
            tokens
            * int(text["top_k_experts"])
            * (3 * int(text["moe_intermediate_size"]) + hidden)
            * 2
            + tokens * int(text["num_experts"]) * 4
        )
        dense = tokens * (3 * int(text["intermediate_size"]) + hidden) * 2
        widest = max(widest, 8 * tokens * hidden * 2 + attention + experts + dense)
    total += widest
    if first:
        entries_clean = batch * clean * vocab
        entries_canvas = batch * canvas * vocab
        if side == "port":
            estimate = batch > 1
            total += (
                2 * batch * length * vocab if estimate else 0
            ) + 3 * entries_canvas
            total += max(
                12 * entries_clean,
                4 * entries_clean + 12 * entries_canvas,
                8 * (entries_clean + entries_canvas),
            )
        else:
            total += (
                14 * entries_canvas + 2 * entries_clean + 12 * v.SOFTCAP_CHUNK * vocab
            )
    return total


def plan(args: argparse.Namespace) -> None:
    """The ``plan`` command: the device maps of both models and, per device,
    the bytes counted for the weights and for the largest logits call of the
    published run (:data:`COUNTED`; :data:`NOT_COUNTED` is not), from the
    configuration on the meta device."""
    from dlmkit.models import DiffusionLanguageModel, diffusion_gemma_config
    from dlmkit.models.diffusion_gemma.published import (
        diffusion_gemma_config_from_published,
    )

    v.check_offline()
    raw = json.loads(
        checkpoint_file(v.REPOSITORY, v.REVISION, "config.json").read_text()
    )
    labels = v.device_labels(args.devices)
    with torch.device("meta"):
        publisher = DiffusionGemmaForBlockDiffusion(
            TransformersDiffusionGemmaConfig.from_dict(raw)
        )
        publisher.tie_weights()
        port = DiffusionLanguageModel(
            diffusion_gemma_config(network=diffusion_gemma_config_from_published(raw))
        )
        port.tie_weights()
    # The published text configuration as written (the per-layer values
    # are read from its layer types).
    text = raw["text_config"]
    canvas = canvas_length(publisher)
    longest = max(case.length or 0 for case in v.LOGITS_CASES)
    # (call, batch, clean prefix): the estimate call (two rows) and the second
    # canvas (the longest clean prefix) of the longest case.
    calls = (("estimate", 2, longest), ("second", 1, longest + canvas))
    result: dict[str, Any] = {"counted": COUNTED, "not_counted": NOT_COUNTED}
    for side, model in (("publisher", publisher), ("port", port)):
        placement = v.device_map(model, labels, args.first_device_layers)
        weights = v.bytes_per_device(model, placement, 2)
        per_device: dict[str, Any] = {}
        for label in labels:
            layers = [
                index
                for index in range(int(text["num_hidden_layers"]))
                if v.layer_device(
                    index,
                    int(text["num_hidden_layers"]),
                    labels,
                    args.first_device_layers,
                )
                == label
            ]
            calls_bytes = {
                name: counted_call_bytes(
                    text, side, batch, clean, canvas, layers, label == labels[0]
                )
                for name, batch, clean in calls
            }
            largest = max(calls_bytes, key=lambda name: calls_bytes[name])
            per_device[label] = {
                "weights_gib": round(weights.get(label, 0) / 2**30, 3),
                "largest_call": largest,
                "call_gib": round(calls_bytes[largest] / 2**30, 3),
                "total_gib": round(
                    (weights.get(label, 0) + calls_bytes[largest]) / 2**30, 3
                ),
            }
        result[side] = {
            "uncovered": v.uncovered(v.tensor_names(model), placement),
            "per_device": per_device,
            "device_map": placement,
        }
    result["differences"] = v.placement_differences(
        result["port"]["device_map"], result["publisher"]["device_map"]
    )
    print(json.dumps(result, indent=1), flush=True)


def parser() -> argparse.ArgumentParser:
    main = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = main.add_subparsers(dest="command", required=True)
    ref = commands.add_parser("reference", help="record the publisher's outputs")
    ref.add_argument("--output", type=Path, required=True)
    ref.add_argument("--tiny", action="store_true")
    ref.add_argument("--allow-dirty", action="store_true")
    ref.add_argument("--first-device-layers", type=int, default=FIRST_DEVICE_LAYERS)
    ref.add_argument("--experts", default=None)
    ref.set_defaults(run=reference)
    layout = commands.add_parser("plan", help="print the device maps")
    layout.add_argument("--devices", type=int, default=2)
    layout.add_argument("--first-device-layers", type=int, default=FIRST_DEVICE_LAYERS)
    layout.set_defaults(run=plan)
    return main


def main(argv: Sequence[str] | None = None) -> None:
    args = parser().parse_args(argv)
    run: Callable[[argparse.Namespace], object] = args.run
    run(args)


if __name__ == "__main__":
    main()
