"""Record the logits of the publishers' own networks (LLaDA, Dream) on fixed
inputs, for the exactness tests of DLMKit's ports.

This script is not run by the test suite, and it does not run in this
repository's environment: it loads the publishers' modeling code shipped with
their weights (``trust_remote_code``), which DLMKit itself never does. Run it
in a throwaway environment with the publisher's pinned transformers, after
reading that code, offline, without credentials in the environment:

- LLaDA (8B Base and Instruct, 1.5): transformers 4.38.2 (the version the
  publisher's README names);
- Dream (v0 Base and Instruct): transformers 4.46.2 (the version in the
  published ``config.json``);
- DiffuCoder: transformers at commit
  ``acdbe627e323dbc822f21499fead789b439cf45b`` (the version the publisher's
  GitHub repository ``apple/ml-diffucoder`` pins in its ``setup.py``);
- both: the torch release of this repository's lock file, so that the GPU
  kernels on both sides of the comparison are the same.

Usage, with that environment's interpreter in isolated mode::

    python -I tests/models/ports/generate_references.py llada-8b-instruct \\
        --weights <directory of the published files> --mode gpu \\
        --output tests/models/ports/references

``--mode gpu`` runs every case in bfloat16 on the first visible GPU (select one
with ``CUDA_VISIBLE_DEVICES``); ``--mode cpu`` runs the two short cases and the
padded one in float32 on the CPU with one intra-op thread. The output is a
small JSON file per model and mode: the inputs, and for each case the SHA-256
of the full logits tensor (and of its valid positions), the argmax token at
every position, logits at fixed coordinates, and the numerical settings of the
run.
The tensors themselves are not written.

The inputs are built here from a seeded generator and stored in the file, so
the tests read them from the file rather than rebuilding them.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModel, AutoTokenizer

MODELS: dict[str, dict[str, Any]] = {
    "llada-8b-base": {
        "repository": "GSAI-ML/LLaDA-8B-Base",
        "revision": "0f2787f2d87eac5eed8a087d5ecd24277e6255b2",
        "mask_token_id": 126336,
        "pad_token_id": 126081,
        "family": "llada",
    },
    "llada-8b-instruct": {
        "repository": "GSAI-ML/LLaDA-8B-Instruct",
        "revision": "08b83a6feb34df1a6011b80c3c00c7563e963b07",
        "mask_token_id": 126336,
        "pad_token_id": 126081,
        "family": "llada",
    },
    "llada-1.5": {
        "repository": "GSAI-ML/LLaDA-1.5",
        "revision": "84346fd91ba60252d260022201ad6fc5a3468fb2",
        "mask_token_id": 126336,
        "pad_token_id": 126081,
        "family": "llada",
    },
    "dream-v0-base-7b": {
        "repository": "Dream-org/Dream-v0-Base-7B",
        "revision": "6572adb5535263e4d1a337b56942ba48b6dee2a9",
        "mask_token_id": 151666,
        "pad_token_id": 151643,
        "family": "dream",
    },
    "dream-v0-instruct-7b": {
        "repository": "Dream-org/Dream-v0-Instruct-7B",
        "revision": "05334cb9faaf763692dcf9d8737c642be2b2a6ae",
        "mask_token_id": 151666,
        "pad_token_id": 151643,
        "family": "dream",
    },
    "diffucoder-7b-cpgrpo": {
        "repository": "apple/DiffuCoder-7B-cpGRPO",
        "revision": "98bc42bfd871eeec92fd0a8439ab34f75b405204",
        "mask_token_id": 151666,
        # The tokenizer's padding token, <|dlm_pad|>.
        "pad_token_id": 151667,
        "family": "dream",
    },
}

CHAT_MESSAGES = [
    [
        {
            "role": "user",
            "content": "What is the capital of France? Answer in one sentence.",
        }
    ],
    [
        {
            "role": "user",
            "content": "A train travels 60 km in 1.5 hours. What is its average "
            "speed in km/h? Explain briefly.",
        }
    ],
]
SEED = 1234
RANDOM_TOKENS_BELOW = 100_000
SAMPLES_PER_CASE = 32
CPU_CASES = ("s16", "m16", "pad")


def make_cases(
    mask_id: int, pad_id: int, chat_ids: list[list[int]]
) -> dict[str, dict[str, list[list[int]] | None]]:
    """The fixed inputs: random tokens with and without masks, left padding,
    and chat prompts followed by masks."""
    g = torch.Generator().manual_seed(SEED)

    def random_tokens(batch: int, length: int, mask_fraction: float) -> torch.Tensor:
        x = torch.randint(0, RANDOM_TOKENS_BELOW, (batch, length), generator=g)
        masked = torch.rand((batch, length), generator=g) < mask_fraction
        x[masked] = mask_id
        return x

    cases: dict[str, dict[str, Any]] = {}
    cases["s16"] = {"input_ids": random_tokens(1, 16, 0.0), "attention_mask": None}
    cases["m16"] = {"input_ids": random_tokens(1, 16, 0.4), "attention_mask": None}
    cases["m128"] = {"input_ids": random_tokens(1, 128, 0.3), "attention_mask": None}
    cases["m512b2"] = {
        "input_ids": random_tokens(2, 512, 0.5),
        "attention_mask": None,
    }
    x = random_tokens(2, 96, 0.3)
    valid = torch.ones(2, 96, dtype=torch.long)
    x[1, :40] = pad_id
    valid[1, :40] = 0
    cases["pad"] = {"input_ids": x, "attention_mask": valid}
    prompt = torch.tensor(chat_ids[0])[None]
    cases["chat"] = {
        "input_ids": torch.cat([prompt, torch.full((1, 64), mask_id)], 1),
        "attention_mask": None,
    }
    longest = max(len(ids) for ids in chat_ids)
    rows, masks = [], []
    for ids in chat_ids:
        padding = longest - len(ids)
        rows.append([pad_id] * padding + list(ids) + [mask_id] * 32)
        masks.append([0] * padding + [1] * (len(ids) + 32))
    cases["chatpad"] = {
        "input_ids": torch.tensor(rows),
        "attention_mask": torch.tensor(masks),
    }
    return {
        name: {
            key: (None if value is None else value.tolist())
            for key, value in case.items()
        }
        for name, case in cases.items()
    }


def sha256(tensor: torch.Tensor) -> str:
    """SHA-256 of the tensor's bytes (contiguous, on the CPU, in its dtype)."""
    data = tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(data).hexdigest()


def summarise(logits: torch.Tensor, valid: torch.Tensor | None) -> dict[str, Any]:
    batch, length, vocab = logits.shape
    g = torch.Generator().manual_seed(0)
    positions = (
        torch.ones(batch, length, dtype=torch.bool) if valid is None else valid.bool()
    )
    candidates = positions.nonzero()
    picks = torch.randint(0, len(candidates), (SAMPLES_PER_CASE,), generator=g)
    tokens = torch.randint(0, vocab, (SAMPLES_PER_CASE,), generator=g)
    values = logits.detach().float().cpu()
    samples = [
        [int(b), int(position), int(v), float(values[b, position, v])]
        for (b, position), v in zip(
            candidates[picks].tolist(), tokens.tolist(), strict=True
        )
    ]
    return {
        "shape": list(logits.shape),
        "dtype": str(logits.dtype).removeprefix("torch."),
        "sha256": sha256(logits),
        "sha256_valid": sha256(logits[positions.to(logits.device)]),
        "argmax": logits.argmax(-1).cpu().tolist(),
        "samples": samples,
    }


def environment(device: str) -> dict[str, Any]:
    versions = {
        name: importlib.metadata.version(name)
        for name in ("torch", "transformers", "safetensors", "tokenizers")
    }
    settings: dict[str, Any] = {
        "python": platform.python_version(),
        **versions,
        "threads": torch.get_num_threads(),
        "cpu_capability": torch.backends.cpu.get_cpu_capability(),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        # As set in the process's environment (None when unset): it decides
        # whether cuBLAS may choose its workspace, and so its kernels, freely.
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    }
    if device == "cuda":
        settings.update(
            gpu=torch.cuda.get_device_name(0),
            cuda=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),
            matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
            cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
            bf16_reduced_precision_reduction=(
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
            ),
        )
    # The publishers' networks may change these process-wide flags when they
    # are built, so they are read after loading.
    settings.update(
        flash_sdp=torch.backends.cuda.flash_sdp_enabled(),
        mem_efficient_sdp=torch.backends.cuda.mem_efficient_sdp_enabled(),
        math_sdp=torch.backends.cuda.math_sdp_enabled(),
        cudnn_sdp=torch.backends.cuda.cudnn_sdp_enabled(),
    )
    return settings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("model", choices=sorted(MODELS))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--mode", choices=("gpu", "cpu"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    spec = MODELS[args.model]

    tokenizer = AutoTokenizer.from_pretrained(args.weights, trust_remote_code=True)
    chat_ids = []
    for messages in CHAT_MESSAGES:
        text = tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        chat_ids.append(tokenizer(text, add_special_tokens=False)["input_ids"])
    cases = make_cases(spec["mask_token_id"], spec["pad_token_id"], chat_ids)

    if args.mode == "gpu":
        device, dtype, names = "cuda", torch.bfloat16, list(cases)
    else:
        torch.set_num_threads(1)
        device, dtype, names = "cpu", torch.float32, list(CPU_CASES)
    model = AutoModel.from_pretrained(
        args.weights, trust_remote_code=True, torch_dtype=dtype, use_safetensors=True
    )
    model = model.to(device).eval()

    results = {}
    with torch.no_grad():
        for name in names:
            case = cases[name]
            ids = torch.tensor(case["input_ids"], device=device)
            valid = case["attention_mask"]
            valid = None if valid is None else torch.tensor(valid, device=device)
            kwargs: dict[str, Any] = {}
            if valid is not None and spec["family"] == "llada":
                kwargs["attention_mask"] = valid
            elif valid is not None:
                # What the publisher's generation routine passes for a padded
                # batch: a [B, 1, L, L] mask of valid (query, key) pairs and
                # positions counted from the first valid token.
                positions = valid.long().cumsum(-1) - 1
                positions.masked_fill_(valid == 0, 1)
                pairs = valid.bool()
                kwargs["attention_mask"] = (
                    pairs[:, None, None, :] & pairs[:, None, :, None]
                )
                kwargs["position_ids"] = positions
            logits = model(ids, **kwargs).logits
            results[name] = summarise(logits, None if valid is None else valid.cpu())
            print(name, results[name]["shape"], results[name]["sha256"], flush=True)

    record = {
        "model": args.model,
        "repository": spec["repository"],
        "revision": spec["revision"],
        "publisher_class": type(model).__name__,
        "mode": args.mode,
        "dtype": str(dtype).removeprefix("torch."),
        "environment": environment(device),
        "chat": {"messages": CHAT_MESSAGES, "input_ids": chat_ids},
        "inputs": {name: cases[name] for name in names},
        "logits": results,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"{args.model}.{args.mode}.json"
    text = json.dumps(record, indent=1)
    # Innermost lists of numbers on one line each, to keep the file short.
    text = re.sub(r"\[[^\[\]{}\"]*\]", lambda m: re.sub(r"\s+", "", m.group()), text)
    path.write_text(text + "\n")
    print("wrote", path)


if __name__ == "__main__":
    main()
