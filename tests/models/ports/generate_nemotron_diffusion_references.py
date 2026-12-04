"""Record the logits of the publishers' own Nemotron-Labs-Diffusion network on
fixed inputs, in its two attention modes and in the block call of its
decoding routine, for the exactness tests of DLMKit's port.

Like ``generate_references.py`` (whose summaries this script reuses), it is
not run by the test suite and does not run in this repository's environment:
it loads the publishers' modeling code shipped with their weights
(``trust_remote_code``), which DLMKit itself never does. Run it in a
throwaway environment with the transformers release of the published
``config.json`` (5.0.0) and the torch release of this repository's lock
file, after reading that code, offline, without credentials in the
environment::

    python -I tests/models/ports/generate_nemotron_diffusion_references.py \\
        --weights <directory of the published files> --mode gpu \\
        --output tests/models/ports/references

The publishers' network switches its attention per layer (an attribute of
each attention module, which their routines set). Three kinds of case are
recorded:

- ``bidirectional``: the diffusion mode's call on a whole sequence without a
  cache (every layer bidirectional);
- ``causal``: the autoregressive mode's call (every layer causal, with the
  causal mask their routines request);
- ``block``: the call of their block decoding: the prefix runs causally and
  fills a cache, then the block runs bidirectionally, attending to the
  cached prefix and to itself, without updating the cache. Only the block's
  logits are recorded; the port computes them from the whole sequence with a
  structured mask (causal prefix, block attending to every position).

``--mode gpu`` runs every case in bfloat16 on the first visible GPU;
``--mode cpu`` runs the cases in ``CPU_CASES`` in float32 on the CPU with one
intra-op thread. The output is one JSON file per mode, with the inputs and,
for each case, the summaries of ``generate_references.py``.
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_references import (
    CHAT_MESSAGES,
    environment,
    summarise,
)

MODEL = "nemotron-labs-diffusion-8b-instruct"
REPOSITORY = "nvidia/Nemotron-Labs-Diffusion-8B"
REVISION = "16c67f0560b912e93e0cabb6e0c4f5c3086d95fc"
MASK_TOKEN_ID = 100
# The first 1000 token ids of the tokenizer are special tokens.
ORDINARY_TOKENS = (1000, 131072)
SEED = 1234
BLOCK = 32
CPU_CASES = ("s16", "m16", "causal_s16", "block_short")


def make_cases(
    chat_ids: list[list[int]], seeds: list[int]
) -> dict[str, dict[str, Any]]:
    """The fixed inputs. ``seeds`` are the publishers' autoregressive
    predictions after each chat prompt (the first token of the first block
    in their routine)."""
    g = torch.Generator().manual_seed(SEED)

    def tokens(batch: int, length: int, mask_fraction: float) -> torch.Tensor:
        x = torch.randint(*ORDINARY_TOKENS, (batch, length), generator=g)
        masked = torch.rand((batch, length), generator=g) < mask_fraction
        x[masked] = MASK_TOKEN_ID
        return x

    def case(attention: str, ids: torch.Tensor, prefix: int = 0) -> dict[str, Any]:
        return {"attention": attention, "input_ids": ids.tolist(), "prefix": prefix}

    cases = {
        "s16": case("bidirectional", tokens(1, 16, 0.0)),
        "m16": case("bidirectional", tokens(1, 16, 0.4)),
        "m128": case("bidirectional", tokens(1, 128, 0.3)),
        "m512b2": case("bidirectional", tokens(2, 512, 0.5)),
        "causal_s16": case("causal", tokens(1, 16, 0.0)),
        "causal_s128": case("causal", tokens(1, 128, 0.0)),
        "causal_s512b2": case("causal", tokens(2, 512, 0.0)),
    }
    prompt = torch.tensor(chat_ids[0])[None]
    cases["chat"] = case(
        "bidirectional", torch.cat([prompt, torch.full((1, 64), MASK_TOKEN_ID)], 1)
    )
    cases["causal_chat"] = case("causal", prompt)
    # The first block after the prompt: their first denoising step (the
    # autoregressive seed, then masks).
    first = torch.full((1, BLOCK), MASK_TOKEN_ID)
    first[0, 0] = seeds[0]
    cases["block_first"] = case(
        "block", torch.cat([prompt, first], 1), prefix=prompt.shape[1]
    )
    # A later step of a second block: a first block already decoded (random
    # ordinary tokens here) and a block with half of its positions revealed.
    second_prompt = torch.tensor(chat_ids[1])[None]
    decoded = tokens(1, BLOCK, 0.0)
    block = tokens(1, BLOCK, 0.5)
    prefix = torch.cat([second_prompt, decoded], 1)
    cases["block_later"] = case(
        "block", torch.cat([prefix, block], 1), prefix=prefix.shape[1]
    )
    # A short one for the CPU.
    short = tokens(1, 12, 0.0)
    short_block = tokens(1, 8, 0.5)
    cases["block_short"] = case("block", torch.cat([short, short_block], 1), prefix=12)
    return cases


def set_bidirectional(model: Any, bidirectional: bool) -> None:
    """The publishers' switch of the attention direction (per layer)."""
    for layer in model.encoder.layers:
        layer.self_attn.diffusion_lm = bidirectional


def run(model: Any, case: dict[str, Any], device: str) -> torch.Tensor:
    ids = torch.tensor(case["input_ids"], device=device)
    if case["attention"] == "bidirectional":
        set_bidirectional(model, True)
        return model(ids).logits
    if case["attention"] == "causal":
        set_bidirectional(model, False)
        return model(ids, use_causal_mask=True).logits
    # Their block decoding: a causal pass over the prefix fills the cache;
    # the block attends bidirectionally to it and to itself.
    prefix = case["prefix"]
    set_bidirectional(model, False)
    cache = model(ids[:, :prefix], use_cache=True, use_causal_mask=True).past_key_values
    set_bidirectional(model, True)
    return model(ids[:, prefix:], past_key_values=cache, use_cache=False).logits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--mode", choices=("gpu", "cpu"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--inputs",
        type=Path,
        help="a reference file whose inputs to reuse (the CPU run reuses the "
        "GPU run's, whose seeds come from the bf16 network)",
    )
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.weights)
    assert tokenizer is not None
    chat_ids = []
    for messages in CHAT_MESSAGES:
        text = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        chat_ids.append(tokenizer(text, add_special_tokens=False)["input_ids"])

    if args.mode == "gpu":
        device, dtype = "cuda", torch.bfloat16
    else:
        torch.set_num_threads(1)
        device, dtype = "cpu", torch.float32
    model = AutoModel.from_pretrained(
        args.weights, trust_remote_code=True, dtype=dtype, use_safetensors=True
    )
    model = model.to(device).eval()

    with torch.no_grad():
        if args.inputs is not None:
            cases = json.loads(args.inputs.read_text())["inputs"]
        else:
            seeds = []
            for ids in chat_ids:
                logits = run(
                    model,
                    {"attention": "causal", "input_ids": [ids], "prefix": 0},
                    device,
                )
                seeds.append(int(logits[0, -1].argmax()))
            cases = make_cases(chat_ids, seeds)
        names = list(cases) if args.mode == "gpu" else list(CPU_CASES)
        results = {}
        for name in names:
            logits = run(model, cases[name], device)
            results[name] = summarise(logits, None)
            print(name, results[name]["shape"], results[name]["sha256"], flush=True)

    rotary = model.encoder.rotary_emb
    record = {
        "model": MODEL,
        "repository": REPOSITORY,
        "revision": REVISION,
        "publisher_class": type(model).__name__,
        "mode": args.mode,
        "dtype": str(dtype).removeprefix("torch."),
        "environment": environment(device),
        "rotary": {
            "inv_freq_sha256": hashlib.sha256(
                rotary.inv_freq.detach().float().cpu().numpy().tobytes()
            ).hexdigest(),
            "attention_scaling": float(rotary.attention_scaling),
        },
        "chat": {"messages": CHAT_MESSAGES, "input_ids": chat_ids},
        "inputs": {name: cases[name] for name in names},
        "logits": results,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"{MODEL}.{args.mode}.json"
    text = json.dumps(record, indent=1)
    # Innermost lists of numbers on one line each, to keep the file short.
    text = re.sub(r"\[[^\[\]{}\"]*\]", lambda m: re.sub(r"\s+", "", m.group()), text)
    path.write_text(text + "\n")
    print("wrote", path)


if __name__ == "__main__":
    main()
