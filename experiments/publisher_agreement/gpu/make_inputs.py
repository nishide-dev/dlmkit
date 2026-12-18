"""Write the inputs of g1_cumsum.py and g2_step.py (CPU, publishers'
environment, run once; not a GPU script).

The states are those of ../nucleus/nucleus_bf16.py (the same generator
and order): the first two registered MDLM samples of chunk 0, each masked
independently at t = 1, 0.8, 0.5, 0.2, 0.02. For each state the publisher's
DiT (models/dit.py at f830d65, mdlm-owt weights, float32, no autocast) gives
logits, the publisher's ``_subs_parameterization`` (in float64) gives the
log-probabilities, and their ``exp`` in float32 is saved: one
``[1024, 50258]`` float32 tensor per state.

Usage: make_inputs.py REMDM_CODE WEIGHTS TOKENS.json [OUT_DIR]
Writes inputs/states.pt and inputs/probs-<k>.safetensors (about 2 GB) in
OUT_DIR, by default outputs/publisher_agreement/gpu/ (git-ignored), where
g1_cumsum.py and g2_step.py read them.
"""

import json
import pathlib
import sys

import safetensors.torch
import torch

HERE = pathlib.Path(__file__).resolve().parent
ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "publisher_agreement" / "gpu"
sys.path.insert(0, str(HERE.parent / "nucleus"))
import nucleus_bf16 as nb  # noqa: E402


def main() -> None:
    code, weights, tokens_path = sys.argv[1:4]
    out = pathlib.Path(sys.argv[4]) if len(sys.argv) > 4 else OUT
    (out / "inputs").mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, code)
    import types

    for stub in ("models", "dataloader"):
        sys.modules[stub] = types.ModuleType(stub)
    net = nb.load_network(code, weights)
    rows = json.loads(pathlib.Path(tokens_path).read_text())[:2]
    generator = torch.Generator().manual_seed(0)
    states = []
    for r, row in enumerate(rows):
        clean = torch.tensor(row)[None]
        for t in (1.0, 0.8, 0.5, 0.2, 0.02):
            masked = torch.rand(clean.shape, generator=generator) < t
            xt = torch.where(masked, nb.MASK, clean)
            with torch.no_grad(), nb.cuda_autocast_as_cpu(False):
                logits = net(xt, torch.zeros(1))
            log_p = nb.subs(logits.double().clone(), xt)[0]
            k = len(states)
            safetensors.torch.save_file(
                {"probs": log_p.exp().float().contiguous()},
                str(out / "inputs" / f"probs-{k}.safetensors"),
            )
            states.append(
                {
                    "index": k,
                    "sample": r,
                    "t": t,
                    "xt": xt[0].clone(),
                    "masked": masked[0].clone(),
                }
            )
            print(k, r, t, int(masked.sum()), flush=True)
    torch.save(states, out / "inputs" / "states.pt")


if __name__ == "__main__":
    main()
