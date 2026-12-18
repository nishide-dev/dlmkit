"""DLMKit's side of the scoring comparison, in DLMKit's environment (CPU,
float32): the registered experiment's scoring (UnconditionalGeneration with
the raw decode of the scorer's tokenizer.json) on the same token ids, and
score_texts on the texts the publishers' decode produced (read from
pub_score.py's output), so that the decode and the rest are separated.

Usage: dlmkit_score.py TOKENS.json[,...] PUB_RESULT.json OUT.json [REGISTERED.json,...]
"""

import json
import math
import pathlib
import sys

import torch

from dlmkit.evaluation import (
    GPT2_LARGE,
    UnconditionalGeneration,
    load_scorer,
    score_texts,
)


def load(spec: str) -> list:
    rows = []
    for path in spec.split(","):
        rows.extend(json.loads(pathlib.Path(path).read_text()))
    return rows


def corpus(nll_sum, count) -> dict:
    total, n = float(sum(nll_sum)), int(sum(count))
    return {"gen_ppl": math.exp(total / n), "nll_sum": total, "scored_tokens": n}


def main() -> None:
    tokens = torch.tensor(load(sys.argv[1]), dtype=torch.long)
    pub = json.loads(pathlib.Path(sys.argv[2]).read_text())
    out = sys.argv[3]
    scorer = load_scorer(GPT2_LARGE, local_files_only=True)
    eos = scorer.eos_id
    result: dict = {}
    if len(sys.argv) > 4:
        registered = {"nll_sum": [], "scored_tokens": [], "entropy": []}
        for path in sys.argv[4].split(","):
            values = json.loads(pathlib.Path(path).read_text())["values"]
            for key in registered:
                registered[key].extend(values[key])
        result["registered_gpu"] = corpus(
            registered["nll_sum"], registered["scored_tokens"]
        )
        result["registered_gpu"]["mean_entropy"] = sum(registered["entropy"]) / len(
            registered["entropy"]
        )
        result["registered_gpu"]["per_sample"] = registered
    count, length = tokens.shape
    task = UnconditionalGeneration(
        count,
        length,
        decode=lambda ids: scorer.tokenizer.decode(ids, skip_special_tokens=False),
        decoding="raw",
        scorer=scorer,
        eos_targets="first",
        reduction="tokens",
        max_length=1024,
        truncation="allow",
    )
    rows = task.score([{"index": i} for i in range(count)], tokens).per_example
    raw = {
        k: [float(r[k]) for r in rows] for k in ("nll_sum", "scored_tokens", "entropy")
    }
    result["dlmkit_raw_decode_cpu"] = corpus(raw["nll_sum"], raw["scored_tokens"])
    result["dlmkit_raw_decode_cpu"]["mean_entropy"] = sum(raw["entropy"]) / count
    result["dlmkit_raw_decode_cpu"]["per_sample"] = raw
    for name in ("remdm_texts", "remdm_raw_texts", "duo_texts"):
        if name not in pub:
            continue
        scored = score_texts(scorer, pub[name], max_length=1024, eos_targets="first")
        has_eos = [
            bool((row[: int(n)] == eos).any())
            for row, n in zip(scored.ids, scored.lengths, strict=True)
        ]
        result[f"dlmkit_on_{name}"] = {
            **corpus(scored.nll_sum.tolist(), scored.count.tolist()),
            "per_sample": {
                "nll_sum": scored.nll_sum.tolist(),
                "scored_tokens": scored.count.tolist(),
                "lengths": scored.lengths.tolist(),
                "encoded_lengths": scored.encoded_lengths.tolist(),
                "has_eos": has_eos,
            },
        }
    raw_texts = [
        scorer.tokenizer.decode(row.tolist(), skip_special_tokens=False)
        for row in tokens
    ]
    if "remdm_texts" in pub:
        result["texts_differ_from_raw_decode"] = sum(
            a != b for a, b in zip(raw_texts, pub["remdm_texts"], strict=True)
        )
    if "remdm_raw_texts" in pub:
        result["publisher_raw_texts_equal_dlmkit_raw"] = all(
            a == b for a, b in zip(raw_texts, pub["remdm_raw_texts"], strict=True)
        )
    pathlib.Path(out).write_text(json.dumps(result, indent=1))
    for key, value in result.items():
        print(
            key,
            {k: v for k, v in value.items() if k != "per_sample"}
            if isinstance(value, dict)
            else value,
        )


if __name__ == "__main__":
    main()
