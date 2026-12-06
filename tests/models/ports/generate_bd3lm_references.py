"""Record the logits of the publishers' own BD3-LM network on fixed inputs, in
its training call and its sampling call, for the comparison tests of
DLMKit's reading of the published BD3-LM checkpoints.

Like ``generate_references.py`` (whose summaries this script reuses), it is
not run by the test suite and does not run in this repository's environment:
it loads the publishers' modeling code shipped with their weights
(``trust_remote_code``), which DLMKit itself never does. Run it in a
throwaway environment with the transformers release of the published
``config.json`` (4.49.0), the torch release of this repository's lock file,
``einops``, ``safetensors`` and ``numpy``, after reading that code, offline,
without credentials in the environment::

    python -I tests/models/ports/generate_bd3lm_references.py \\
        bd3lm-owt-block-size4 --weights <directory of the published files> \\
        --output tests/models/ports/references [--full <directory>]

The publishers' network is read with ``attn_backend="sdpa"``: their sampling
call requires it, and their training call then builds the same two-stream
mask (``block_diff_mask``) as a dense boolean tensor instead of a flex
attention block mask. Two kinds of case run in float32 on the CPU with one
intra-op thread, at time 0 (the network does not read the time):

- ``train``: their training call on one sequence of the context length
  ``L`` (1024): the noised sequence followed by the clean one (``2L``
  tokens) for the models trained with blocks smaller than the context
  (``cross_attn``), and the noised sequence alone for the pretrained model
  of one block; the logits of the noised positions are recorded, and the
  clean sequence is stored with the inputs.
- ``sample_*``: their sampling call (``sample_mode=True``) without a cache
  on a clean prefix followed by a partly masked block, the call of their
  uncached sampler; the logits of every position are recorded.

The output is one JSON file per model, with the inputs and, for each case,
the summaries of ``generate_references.py`` plus the largest logit at every
position. With ``--full``, the logits tensors are also saved there (not in
the repository), for a comparison of every element.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForMaskedLM

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_references import environment, summarise

MODELS: dict[str, dict[str, Any]] = {
    "bd3lm-owt-block-size4": {
        "repository": "kuleshov-group/bd3lm-owt-block_size4",
        "revision": "6c644588fb54b81052e5bb9f059408a16d6d63ec",
    },
    "bd3lm-owt-block-size8": {
        "repository": "kuleshov-group/bd3lm-owt-block_size8",
        "revision": "a3a72f0c67993b60a53fd09e85374b777b409f98",
    },
    "bd3lm-owt-block-size16": {
        "repository": "kuleshov-group/bd3lm-owt-block_size16",
        "revision": "70129eacd09fe73158c81e46e9f4041d1c521ef6",
    },
    "bd3lm-owt-block-size1024-pretrain": {
        "repository": "kuleshov-group/bd3lm-owt-block_size1024-pretrain",
        "revision": "745abdce30b29e338dc50467422cf70a4e69cfd0",
    },
}
MASK_TOKEN_ID = 50257
ORDINARY_TOKENS = (0, 50257)
SEED = 1234


def make_cases(block_size: int, length: int, two_stream: bool) -> dict[str, Any]:
    """The fixed inputs: token ids, and for the sampling calls the length of
    the clean prefix."""
    g = torch.Generator().manual_seed(SEED)

    def tokens(count: int) -> torch.Tensor:
        return torch.randint(*ORDINARY_TOKENS, (1, count), generator=g)

    def masked(x: torch.Tensor, fraction: float) -> torch.Tensor:
        drop = torch.rand(x.shape, generator=g) < fraction
        return x.masked_fill(drop, MASK_TOKEN_ID)

    x0 = tokens(length)
    xt = masked(x0, 0.5)
    train = torch.cat([xt, x0], dim=1) if two_stream else xt
    cases: dict[str, Any] = {
        "train": {
            "kind": "train",
            "input_ids": train.tolist(),
            "clean_ids": x0.tolist(),
            "prefix": 0,
        }
    }
    if block_size < length:
        short, long = block_size, 256 - block_size
    else:
        # One block over the context: the sampler's calls are on all of it.
        short = long = 0
    for name, prefix in (("sample_short", short), ("sample_long", long)):
        block = masked(tokens(block_size), 0.5)
        ids = torch.cat([tokens(prefix), block], dim=1)
        cases[name] = {"kind": "sample", "input_ids": ids.tolist(), "prefix": prefix}
    return cases


def run(model: Any, case: dict[str, Any]) -> torch.Tensor:
    ids = torch.tensor(case["input_ids"])
    timesteps = torch.zeros(ids.shape[0])
    logits = model(
        input_ids=ids,
        timesteps=timesteps,
        sample_mode=case["kind"] == "sample",
        return_dict=False,
    )
    return logits if isinstance(logits, torch.Tensor) else logits[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("name", choices=list(MODELS))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--full", type=Path)
    args = parser.parse_args()

    torch.set_num_threads(1)
    model = AutoModelForMaskedLM.from_pretrained(
        args.weights,
        trust_remote_code=True,
        attn_backend="sdpa",
        torch_dtype=torch.float32,
        use_safetensors=True,
    ).eval()
    config = model.config
    cases = make_cases(config.block_size, config.model_length, config.cross_attn)
    results = {}
    full = {}
    with torch.no_grad():
        for name, case in cases.items():
            logits = run(model, case)
            summary = summarise(logits, None)
            summary["max_logit"] = logits.max(-1).values.tolist()
            results[name] = summary
            full[name] = logits.clone()
            print(name, summary["shape"], summary["sha256"], flush=True)
    record = {
        "model": args.name,
        **MODELS[args.name],
        "publisher_class": type(model).__name__,
        "attn_backend": "sdpa",
        "dtype": "float32",
        "device": "cpu",
        "environment": environment("cpu"),
        "inputs": cases,
        "logits": results,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"{args.name}.cpu.json"
    path.write_text(json.dumps(record) + "\n")
    if args.full is not None:
        args.full.mkdir(parents=True, exist_ok=True)
        torch.save(full, args.full / f"{args.name}.cpu.pt")
    print("wrote", path)


if __name__ == "__main__":
    main()
