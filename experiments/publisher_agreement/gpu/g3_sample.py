"""G3 / G3b: samples of a row of ReMDM's Table 1 (T = 128, top-p 0.9) from
the publisher's code on the GPU, saved as token ids in resumable chunks.

Rows (``--row``):
- ``mdlm``: MDLM-dagger, scripts/mdlm.sh (``sampling.sampler=mdlm``).
- ``remdm``: ReMDM-dagger with the max-capped schedule, scripts/remdm-cap.sh
  (``sampling.sampler=remdm-cap``) with ``sampling.eta=0.04``, the value
  of the paper's T = 128 row (the file says 0.008, for T = 1024).

Variants (``--variant``):
- ``published``: the publisher's code as scripts/mdlm.sh runs it (see
  publisher_model.py for the construction and its stated differences).
- ``fp64-nucleus``: the same, with one change: the backbone's logits are
  cast to float64 at the start of ``_subs_parameterization``, so the
  normalisation, ``exp``, the nucleus filter and the step's distribution are
  computed in float64 from the same bfloat16 logits (the network itself is
  unchanged). The final argmax also reads these float64 values.

Precision in the remdm row's step (``_ddpm_caching_update``, branch
``remdm-cap``), read from the code: ``p_x0`` goes through the same bfloat16
nucleus filter as the mdlm row (the filter precedes the branch); then the
step's two distributions are ``p_x0 * (1 - sigma)`` and ``p_x0 * c`` with
Python-float scalars, which keep bfloat16, and the mask entries (``sigma``
and the remaining mass) are written into those bfloat16 tensors, so the
whole step distribution is bfloat16 until ``_sample_categorical`` casts it
(in the mdlm row ``p_x0 * (t - s)`` with a float32 tensor gives float32).
In ``fp64-nucleus`` all of it is float64.

Both variants draw with ``_sample_categorical``, which casts the step's
distribution to float64 before ``torch.rand_like``: with the same seed the
two variants use the same uniforms at every step (common random numbers),
so their difference is the filter's precision and what follows from it.

Seeding: the publisher seeds once (``seed=1``) and draws 5000 samples in one
stream; here each chunk of ``--chunk-size`` samples (batch 1 each, as the
script) starts from ``lightning.seed_everything(seed * 1_000_000 + chunk)``,
so chunks are independent of each other and can be resumed. A chunk is
written atomically to ``<out>/<variant>/chunk-<k>.json`` with its token ids
(the 1024 ids of each sample after the final argmax), the publisher's
per-sample entropy (``main.generate_samples``: ``entr`` of the unigram
frequencies, natural log) and its settings; an existing chunk with the same
settings is skipped.

Environment: the publishers' CUDA environment (README; torch 2.3.1+cu121,
flash-attn 2.7.4.post1, transformers 4.38.2). GPU memory: about 4 GB (published), about
6 GB (fp64-nucleus).

Usage: python g3_sample.py [--row mdlm|remdm] --variant VARIANT
           --num-samples 500 --seed 1
Options: --row mdlm (default), --chunk-size 8, --out (default g3-samples for
         mdlm, g3-samples-remdm for remdm; relative to
         outputs/publisher_agreement/gpu/),
         --weights hf | <path to mdlm.ckpt> (see publisher_model.py).
"""

import argparse
import json
import os
import pathlib

import lightning as L
import publisher_model
import torch

ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "publisher_agreement" / "gpu"
DEVICE = torch.device("cuda")
VARIANTS = ("published", "fp64-nucleus")
ROWS = {
    "mdlm": {"out": "g3-samples", "overrides": []},
    "remdm": {
        "out": "g3-samples-remdm",
        "overrides": ["sampling.sampler=remdm-cap", "sampling.eta=0.04"],
    },
}


def apply_variant(diffusion, variant: str) -> None:
    if variant == "fp64-nucleus":
        original = diffusion.Diffusion._subs_parameterization

        def subs_in_float64(self, logits, xt):
            return original(self, logits.to(torch.float64), xt)

        diffusion.Diffusion._subs_parameterization = subs_in_float64


def publisher_entropy(row: torch.Tensor) -> float:
    """main.generate_samples, the entropy lines."""
    # Third-party material: adapted from kuleshov-group/remdm at f830d65,
    # main.py (generate_samples, the entropy lines); Apache-2.0, (c) the
    # ReMDM authors; THIRD_PARTY_NOTICES.md.
    counts = torch.unique(row, return_counts=True, sorted=True)[1]
    return torch.special.entr(counts.float() / counts.sum()).sum().item()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--row", choices=tuple(ROWS), default="mdlm")
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--num-samples", type=int, required=True)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--chunk-size", type=int, default=8)
    parser.add_argument("--out", default=None)
    parser.add_argument("--weights", default="hf")
    args = parser.parse_args()

    row_spec = ROWS[args.row]
    out = (OUT / (args.out or row_spec["out"]) / args.variant).resolve()
    out.mkdir(parents=True, exist_ok=True)
    model, _, config, diffusion = publisher_model.build(
        DEVICE, weights=args.weights, extra_overrides=row_spec["overrides"]
    )
    apply_variant(diffusion, args.variant)
    settings = {
        "variant": args.variant,
        "seed": args.seed,
        "chunk_size": args.chunk_size,
        "weights": "hf mdlm-owt d0958fa" if args.weights == "hf" else "mdlm.ckpt",
        "steps": int(config.sampling.steps),
        "nucleus_p": float(config.sampling.nucleus_p),
        "sampler": str(config.sampling.sampler),
        "predictor": str(config.sampling.predictor),
        "noise_removal": bool(config.sampling.noise_removal),
        "batch_size": int(config.loader.eval_batch_size),
        "length": int(config.model.length),
    }
    if args.row != "mdlm":  # the mdlm row's settings stay as its chunks recorded them
        settings["row"] = args.row
        settings["eta"] = float(config.sampling.eta)
    environment = publisher_model.environment(DEVICE)
    chunks = -(-args.num_samples // args.chunk_size)
    for chunk in range(chunks):
        path = out / f"chunk-{chunk}.json"
        size = min(args.chunk_size, args.num_samples - chunk * args.chunk_size)
        if path.exists():
            record = json.loads(path.read_text())
            if record["settings"] == settings and len(record["tokens"]) == size:
                continue
            raise ValueError(
                f"chunk-{chunk}.json holds other settings; move it away first"
            )
        chunk_seed = args.seed * 1_000_000 + chunk
        L.seed_everything(chunk_seed, workers=False)
        tokens, entropies = [], []
        for _ in range(size):
            with torch.no_grad():
                sample = model.restore_model_and_sample(num_steps=config.sampling.steps)
            row = sample[0].cpu()
            if bool((row >= model.mask_index).any()):
                raise ValueError("a sample holds the mask token")
            tokens.append(row.tolist())
            entropies.append(publisher_entropy(row))
        record = {
            "settings": settings,
            "chunk": chunk,
            "chunk_seed": chunk_seed,
            "tokens": tokens,
            "publisher_entropy": entropies,
            "environment": environment,
        }
        partial = path.with_suffix(".json.partial")
        partial.write_text(json.dumps(record))
        os.replace(partial, path)
        print(
            f"{args.row} {args.variant}: chunk {chunk + 1} of {chunks} written",
            flush=True,
        )


if __name__ == "__main__":
    main()
