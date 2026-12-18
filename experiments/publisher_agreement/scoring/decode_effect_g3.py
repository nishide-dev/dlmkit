"""The effect of the publishers' decode clean-up on the G3 samples: for each
sample whose publisher decode (transformers 4.38.2 batch_decode, clean-up of
spaces on) differs from the raw decode, score the publisher's text with
DLMKit's score_texts (CPU) and compare with the registered-pipeline values
(raw decode) already computed for it. Texts come from pub_decode_g3.json
(written in the publishers' environment).

Usage: decode_effect_g3.py G3_SAMPLES_DIR PUB_DECODE.json OUT.json
"""

import json
import math
import pathlib
import sys

from dlmkit.evaluation import GPT2_LARGE, load_scorer, score_texts


def main() -> None:
    root, texts_path, out = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
    texts = json.loads(pathlib.Path(texts_path).read_text())
    scorer = load_scorer(GPT2_LARGE, local_files_only=True)
    report = {}
    for variant, entries in texts.items():
        all_nll = all_count = 0.0
        scored_raw = {}
        for path in root.glob(f"{variant}/chunk-*.dlmkit.json"):
            chunk = int(path.name.split("-")[1].split(".")[0])
            values = json.loads(path.read_text())
            for i, (a, b) in enumerate(
                zip(values["nll_sum"], values["scored_tokens"], strict=True)
            ):
                scored_raw[(chunk, i)] = (a, b)
                all_nll += a
                all_count += b
        differing = [e for e in entries if e["differs"]]
        scored = score_texts(
            scorer,
            [e["publisher_text"] for e in differing],
            max_length=1024,
            eos_targets="first",
        )
        shift_nll = shift_count = 0.0
        per_sample = []
        for e, n, c in zip(
            differing, scored.nll_sum.tolist(), scored.count.tolist(), strict=True
        ):
            a, b = scored_raw[(e["chunk"], e["row"])]
            shift_nll += n - a
            shift_count += c - b
            per_sample.append(
                {
                    "chunk": e["chunk"],
                    "row": e["row"],
                    "nll_raw": a,
                    "tokens_raw": b,
                    "nll_publisher": n,
                    "tokens_publisher": c,
                }
            )
        raw_ppl = math.exp(all_nll / all_count)
        pub_ppl = math.exp((all_nll + shift_nll) / (all_count + shift_count))
        report[variant] = {
            "samples": len(entries),
            "differing": len(differing),
            "gen_ppl_raw_decode": raw_ppl,
            "gen_ppl_publisher_decode": pub_ppl,
            "relative_effect": pub_ppl / raw_ppl - 1,
            "per_sample": per_sample,
        }
        print(
            variant,
            {k: v for k, v in report[variant].items() if k != "per_sample"},
            flush=True,
        )
    pathlib.Path(out).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
