"""G3 scoring with DLMKit's registered pipeline: the samples of
g3_sample.py scored exactly as experiments/remdm scored its registered run
(``score_chunk`` of experiments/remdm/run.py with the ``scoring`` block of
its config.json: GPT-2 Large at the pinned revision, the scorer's
tokenizer.json decode with ``skip_special_tokens=False``, ``eos_targets
"first"``, token-weighted, ``max_length`` 1024, truncation allowed, entropy
per sample over the generated ids), on the GPU with the run's numerics
(TF32 off, deterministic cuBLAS).

Per variant: the corpus Gen PPL, its relative standard error (delta method
on the ratio of sums over samples), the mean entropy and its standard
error, and the number of samples. Each variant present is paired with
``fp64-nucleus`` on common chunks (same seeds): the ratio of Gen PPLs with a
paired standard error, and the entropy difference. Variants without samples
are left out. Also the published
targets and DLMKit's registered values for reference.

Environment: this repository's environment (as for experiments/remdm) with the
pinned GPT-2 Large in the Hugging Face cache (offline). GPU memory: about
5 GB. Writes its result in outputs/publisher_agreement/gpu/ (git-ignored),
and the per-sample values of each chunk in
<out>/<variant>/chunk-<k>.dlmkit.json (reused when present).

Usage: python g3_score.py [--row mdlm|remdm] [--out DIR] [--dlmkit-checkout DIR]
(``--dlmkit-checkout`` defaults to this repository, whose experiments/remdm
gives the scoring; writes g3_score.json for mdlm, g3_score-remdm.json for
remdm)
"""

import argparse
import importlib.util
import json
import os
import pathlib
import sys
from typing import TypedDict

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

import torch
from g3_summary import summarise

ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "publisher_agreement" / "gpu"
DEVICE = torch.device("cuda")
VARIANTS = (
    "published",
    "fp64-nucleus",
    "fp64-nucleus-inclusive",
    "fp64-nucleus-fp32-network",
)


# Per row: ReMDM Table 1 at T = 128 (MDLM-dagger; ReMDM-dagger max-capped,
# eta 0.04), DLMKit's registered values for the row, and the defaults of
# g3_sample.py's output directory and of this script's result file.
class Row(TypedDict):
    targets: dict[str, float]
    registered_dlmkit: dict[str, float]
    out: str
    result: str


ROWS: dict[str, Row] = {
    "mdlm": {
        "targets": {"gen_ppl": 61.5, "entropy": 5.52},
        "registered_dlmkit": {
            "gen_ppl": 43.51303621004926,
            "entropy": 5.384820006355741,
        },
        "out": "g3-samples",
        "result": "g3_score.json",
    },
    "remdm": {
        "targets": {"gen_ppl": 42.5, "entropy": 5.43},
        "registered_dlmkit": {
            "gen_ppl": 33.02548280455644,
            "entropy": 5.309593968506537,
        },
        "out": "g3-samples-remdm",
        "result": "g3_score-remdm.json",
    },
}


def load_run_module(checkout: pathlib.Path):
    spec = importlib.util.spec_from_file_location(
        "remdm_run", checkout / "experiments" / "remdm" / "run.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["remdm_run"] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dlmkit-checkout", default=str(ROOT))
    parser.add_argument("--row", choices=tuple(ROWS), default="mdlm")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    row = ROWS[args.row]
    out = args.out or row["out"]
    run = load_run_module(pathlib.Path(args.dlmkit_checkout).resolve())
    run._numerics()
    scoring = run.CONFIG["scoring"]
    scorer = None  # loaded at the first chunk without per-sample values
    per_variant: dict = {}
    for variant in VARIANTS:
        directory = OUT / out / variant
        chunks = sorted(
            directory.glob("chunk-*[0-9].json"), key=lambda p: int(p.stem.split("-")[1])
        )
        values: dict = {}
        for path in chunks:
            scored_path = path.with_name(path.stem + ".dlmkit.json")
            if scored_path.exists():
                scored = json.loads(scored_path.read_text())
            else:
                if scorer is None:
                    scorer = run._scorer(scoring, DEVICE)
                record = json.loads(path.read_text())
                tokens = torch.tensor(record["tokens"], dtype=torch.int64)
                scored = run.score_chunk(scorer, tokens, scoring)
                scored["publisher_entropy"] = record["publisher_entropy"]
                scored_path.write_text(json.dumps(scored))
                print(f"{variant}: scored {path.name}", flush=True)
            values[int(path.stem.split("-")[1])] = scored
        if values:
            per_variant[variant] = values
    summary: dict = {
        "row": args.row,
        "targets": row["targets"],
        "registered_dlmkit": row["registered_dlmkit"],
        "scoring": {
            k: scoring[k]
            for k in (
                "eos_targets",
                "reduction",
                "max_length",
                "truncation",
                "decoding",
            )
        },
        **summarise(per_variant),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / row["result"]).write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "scoring"}, indent=1))


if __name__ == "__main__":
    main()
