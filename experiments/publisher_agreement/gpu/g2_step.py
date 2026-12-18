"""G2: one step of ReMDM's MDLM sampler as the publisher's code runs it on
the GPU, on the saved masked states, against the same step in float64.

The publisher's side is its own code path, observed and not changed
(publisher_model.py builds it as scripts/mdlm.sh does): for each state,
``Diffusion._ddpm_caching_update(x, t, dt)`` with ``sampling.sampler=mdlm``
and ``nucleus_p=0.9`` runs ``forward`` (the DiT under its own
``torch.cuda.amp.autocast``, then ``_subs_parameterization``), ``exp``, the
nucleus filter and the draw. Two wrappers only record what passes through:
``forward``'s output (the log-probabilities before the filter, in their own
dtype) and the argument of ``_sample_categorical`` (the step's
distribution ``q_xs`` after the filter, which the function casts to float64
and draws from).

The reference is computed from the float32 probabilities of the same state
(inputs/, from the float32 network on the CPU): the publisher's filter in
float64 (sort, cumsum, ``<= 0.9`` and the first, renormalise).

Per state, over the masked positions: from the recorded ``q_xs`` the
nucleus size (non-zero entries other than the mask token), the entropy of
the drawn token's distribution given that it is unmasked (``q_xs`` without
the mask entry, normalised), and the expected reference NLL of that token
(``-log p_ref`` under that distribution); from the recorded log-probabilities
their dtype and ``|sum exp - 1|``; the same three figures for the reference.
dt is that of 128 steps from 1 to 1e-5, t the state's t.

Environment: the publishers' CUDA environment (README; torch 2.3.1+cu121,
flash-attn 2.7.4.post1, transformers 4.38.2), with the mdlm-owt weights and the gpt2 and
gpt2-large tokenizers in the Hugging Face cache (offline). Writes
g2_step.json in outputs/publisher_agreement/gpu/ (git-ignored). GPU memory: about 4 GB.

Usage: python g2_step.py
"""

import json
import pathlib

import publisher_model
import safetensors.torch
import torch

ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "publisher_agreement" / "gpu"
DEVICE = torch.device("cuda")
TOP_P = 0.9
STEPS = 128
EPS = 1e-5


def reference_filter(p: torch.Tensor) -> torch.Tensor:
    """The publisher's nucleus rule on float64 ``p``, written here from its
    description: rank each row's entries by decreasing probability, keep
    those whose running total is at most ``TOP_P`` and always the largest,
    renormalise the kept ones, and return them at their positions."""
    order = p.argsort(dim=-1, descending=True)
    ranked = p.gather(-1, order)
    kept = ranked.cumsum(dim=-1) <= TOP_P
    kept[..., 0] = True
    ranked = torch.where(kept, ranked, torch.zeros_like(ranked))
    ranked = ranked / ranked.sum(dim=-1, keepdim=True)
    return torch.empty_like(p).scatter(-1, order, ranked)


def figures(q: torch.Tensor, log_p_ref: torch.Tensor) -> dict:
    """``q``: the token part of the step's distribution at the masked rows."""
    q = q.double()
    q = q / q.sum(-1, keepdim=True)
    size = (q > 0).sum(-1).double()
    entropy = torch.special.entr(q).sum(-1)
    nll = -(q * torch.where(q > 0, log_p_ref, torch.zeros_like(log_p_ref))).sum(-1)
    return {
        "nucleus_size_mean": size.mean().item(),
        "nucleus_size_median": size.median().item(),
        "nucleus_size_max": size.max().item(),
        "share_of_rows_with_whole_vocabulary": (size >= q.shape[-1] - 1)
        .double()
        .mean()
        .item(),
        "entropy_mean": entropy.mean().item(),
        "reference_nll_of_draw_mean": nll.mean().item(),
    }


def main() -> None:
    torch.manual_seed(0)
    model, _, _config, diffusion = publisher_model.build(DEVICE)
    model.eval()
    mask = model.mask_index
    recorded: dict = {}
    original_forward = model.forward
    original_draw = diffusion._sample_categorical

    def forward(x, sigma):
        out = original_forward(x, sigma)
        recorded["log_probs"] = out.detach().clone()
        return out

    def draw(categorical_probs):
        recorded["q"] = categorical_probs.detach().clone()
        return original_draw(categorical_probs)

    model.forward = forward
    diffusion._sample_categorical = draw
    dt = (1 - EPS) / STEPS
    results = []
    for state in torch.load(OUT / "inputs" / "states.pt"):
        x = state["xt"][None].to(DEVICE)
        masked = state["masked"]
        t = torch.full((1, 1), state["t"], device=DEVICE)
        with torch.no_grad():
            model._ddpm_caching_update(x, t, dt, p_x0=None)
        log_probs = recorded["log_probs"][0][masked.to(DEVICE)]
        q = recorded["q"][0][masked.to(DEVICE)].cpu()
        probs = safetensors.torch.load_file(
            str(OUT / "inputs" / f"probs-{state['index']}.safetensors")
        )["probs"][masked].double()
        log_p_ref = probs.log()
        tokens = torch.arange(probs.shape[-1]) != mask
        reference = reference_filter(probs)
        entry = {
            "index": state["index"],
            "sample": state["sample"],
            "t": state["t"],
            "masked_positions": int(masked.sum()),
            "publisher_log_probs_dtype": str(recorded["log_probs"].dtype),
            "publisher_draw_input_dtype": str(recorded["q"].dtype),
            "publisher_prob_sum_minus_one_max_abs": (
                log_probs.double().exp().sum(-1) - 1
            )
            .abs()
            .max()
            .item(),
            "publisher": figures(q[:, tokens], log_p_ref[:, tokens]),
            "reference_fp64": figures(reference[:, tokens], log_p_ref[:, tokens]),
        }
        results.append(entry)
        print(
            json.dumps(
                {
                    "t": entry["t"],
                    "sample": entry["sample"],
                    "publisher": entry["publisher"]["nucleus_size_mean"],
                    "reference": entry["reference_fp64"]["nucleus_size_mean"],
                }
            ),
            flush=True,
        )
    record = {
        "environment": publisher_model.environment(DEVICE),
        "overrides": publisher_model.MDLM_SH_OVERRIDES,
        "states": results,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "g2_step.json").write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
