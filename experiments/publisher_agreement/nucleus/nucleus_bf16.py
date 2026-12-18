"""How the precision of ReMDM's MDLM sampling step changes the nucleus, on
real mdlm-owt states, on the CPU. Runs in the publishers' environment.

The publisher's step (kuleshov-group/remdm at f830d65,
``Diffusion._ddpm_caching_update`` with ``sampler='mdlm'``, ``nucleus_p``
0.9): ``p_x0 = forward(x, sigma).exp()``, sort, cumsum, keep
``cumulative <= p`` (and the first), renormalise, scatter. ``forward`` runs
the DiT, whose blocks and output layer are under
``torch.cuda.amp.autocast(dtype=torch.bfloat16)``, so on the GPU its logits
are bfloat16 and ``_subs_parameterization``, ``exp``, the sort and the
cumsum then run on bfloat16 tensors.

Three versions of the step at the masked positions of the same states:
- ``fp64``: float32 network (no autocast), the step's arithmetic in float64
  (the precision DLMKit's registered run used, with the publisher's
  nucleus rule).
- ``bf16_cpu_cumsum``: the network under CPU bfloat16 autocast (standing in
  for CUDA's), the step's code run as written on the resulting bfloat16
  tensors, with the CPU's cumsum (which accumulates in float32 and rounds
  each output once).
- ``bf16_cuda_cumsum``: the same, with the cumsum replaced by an emulation
  of the CUDA kernel PyTorch 2.3.1-2.6.0 runs for a bfloat16 cumsum over
  the last dimension (aten/src/ATen/native/cuda/ScanUtils.cuh,
  ``tensor_kernel_scan_innermost_dim``): chunks of 2 * num_threads_x
  entries, a Sklansky scan inside each chunk and the carry between chunks,
  every addition rounded to bfloat16 (``std::plus<c10::BFloat16>``).

The network is the publisher's models/dit.py with the mdlm-owt weights;
flash-attn's two kernels are substituted (shim/kernels.py).

Usage: nucleus_bf16.py CODE_DIR WEIGHTS TOKENS.json OUT.json
"""

import contextlib
import importlib.util
import json
import math
import pathlib
import sys
import types

import flash_attn  # noqa: F401
import kernels  # noqa: F401
import omegaconf
import safetensors.torch
import torch

MASK = 50257
TOP_P = 0.9
NEG_INF = -1000000.0


def load_network(code: str, weights: str):
    spec = importlib.util.spec_from_file_location("remdm_dit", f"{code}/models/dit.py")
    dit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dit)
    config = omegaconf.OmegaConf.create(
        {
            "model": {
                "hidden_size": 768,
                "cond_dim": 128,
                "n_blocks": 12,
                "n_heads": 12,
                "dropout": 0.1,
                "scale_by_sigma": True,
            }
        }
    )
    state = {
        k.removeprefix("backbone."): v
        for k, v in safetensors.torch.load_file(weights).items()
    }
    net = dit.DIT(config, vocab_size=50258)
    missing, unexpected = net.load_state_dict(state, strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    return net.eval()


@contextlib.contextmanager
def cuda_autocast_as_cpu(enabled_bf16: bool):
    """Route the file's torch.cuda.amp.autocast to CPU autocast (bf16 run),
    or to no autocast (float32 run)."""
    original = torch.cuda.amp.autocast

    def replacement(enabled=True, dtype=torch.float16, cache_enabled=True):
        return torch.autocast("cpu", dtype=dtype, enabled=enabled and enabled_bf16)

    torch.cuda.amp.autocast = replacement
    try:
        yield
    finally:
        torch.cuda.amp.autocast = original


def subs(logits: torch.Tensor, xt: torch.Tensor) -> torch.Tensor:
    """remdm diffusion.Diffusion._subs_parameterization, called unbound."""
    import diffusion as remdm_diffusion

    self = types.SimpleNamespace(mask_index=MASK, neg_infinity=NEG_INF)
    return remdm_diffusion.Diffusion._subs_parameterization(self, logits, xt)


def nucleus(p: torch.Tensor, cumsum) -> torch.Tensor:
    """The publisher's nucleus lines, in p's dtype, with a given cumsum."""
    # Third-party material: adapted from kuleshov-group/remdm at f830d65,
    # diffusion.py (Diffusion._ddpm_caching_update, the nucleus lines, with
    # the cumsum passed in); Apache-2.0, (c) the ReMDM authors;
    # THIRD_PARTY_NOTICES.md.
    sorted_probs, sorted_indices = torch.sort(p, descending=True, dim=-1)
    cumulative = cumsum(sorted_probs)
    top_p_mask = cumulative <= TOP_P
    top_p_mask[..., 0] = True
    nucleus_probs = sorted_probs * top_p_mask
    nucleus_probs /= nucleus_probs.sum(dim=-1, keepdim=True)
    return torch.zeros_like(p).scatter_(-1, sorted_indices, nucleus_probs)


def summary(q: torch.Tensor, log_p_ref: torch.Tensor) -> dict:
    q = q.double()
    q = q / q.sum(-1, keepdim=True)
    keep = (q > 0).sum(-1).double()
    entropy = torch.special.entr(q).sum(-1)
    cross = -(q * torch.where(q > 0, log_p_ref, torch.zeros_like(log_p_ref))).sum(-1)
    return {
        "nucleus_size_mean": keep.mean().item(),
        "nucleus_size_median": keep.median().item(),
        "share_with_nucleus_over_1000": (keep > 1000).double().mean().item(),
        "entropy_mean": entropy.mean().item(),
        "reference_nll_of_draw_mean": cross.mean().item(),
    }


def main() -> None:
    code, weights, tokens_path, out = sys.argv[1:5]
    sys.path.insert(0, code)
    for stub in ("models", "dataloader"):
        sys.modules[stub] = types.ModuleType(stub)
    net = load_network(code, weights)
    rows = json.loads(pathlib.Path(tokens_path).read_text())[:2]
    results = []
    generator = torch.Generator().manual_seed(0)
    for r, row in enumerate(rows):
        clean = torch.tensor(row)[None]
        for t in (1.0, 0.8, 0.5, 0.2, 0.02):
            masked = torch.rand(clean.shape, generator=generator) < t
            xt = torch.where(masked, MASK, clean)
            sigma = torch.zeros(1)  # time_conditioning=false
            entry = {"sample": r, "t": t, "masked_positions": int(masked.sum())}
            with torch.no_grad():
                with cuda_autocast_as_cpu(False):
                    logits32 = net(xt, sigma)
                with cuda_autocast_as_cpu(True):
                    logits16 = net(xt, sigma)
            entry["logits_dtype_bf16_run"] = str(logits16.dtype)
            sel = masked[0]
            log_p_ref = subs(logits32.double().clone(), xt)[0][sel]
            p64 = log_p_ref.exp()
            entry["fp64"] = summary(
                nucleus(p64, lambda v: torch.cumsum(v, -1)), log_p_ref
            )
            p16 = subs(logits16.clone(), xt).exp()[0][sel]
            entry["bf16_p_sum_minus_one_max_abs"] = (
                (p16.double().sum(-1) - 1).abs().max().item()
            )
            entry["bf16_cpu_cumsum"] = summary(
                nucleus(p16, lambda v: torch.cumsum(v, -1)), log_p_ref
            )
            entry["bf16_cuda_cumsum"] = summary(
                nucleus(p16, cuda_cumsum_bf16_rows), log_p_ref
            )
            entry["no_nucleus_fp64"] = summary(p64, log_p_ref)
            results.append(entry)
            print(json.dumps(entry), flush=True)
    pathlib.Path(out).write_text(json.dumps(results, indent=1))


def cuda_cumsum_bf16_rows(v: torch.Tensor) -> torch.Tensor:
    # The kernel's thread layout depends on the number of rows of the
    # sampled tensor: batch 1 x 1024 positions in scripts/mdlm.sh.
    rows_in_launch = 1024
    log_x = math.ceil(math.log2(v.shape[-1]))
    log_y = math.ceil(math.log2(rows_in_launch))
    assert min(max(4, (9 + log_x - log_y) // 2), 9) == 7
    return _scan_with_threads(v, 7)


def _scan_with_threads(x: torch.Tensor, log_threads: int) -> torch.Tensor:
    rows, n = x.shape
    threads = 1 << log_threads
    chunk = 2 * threads
    out = torch.empty_like(x)
    total = torch.zeros(rows, dtype=torch.bfloat16)
    tid = torch.arange(threads)
    for start in range(0, n, chunk):
        buf = torch.zeros(rows, chunk, dtype=torch.bfloat16)
        width = min(chunk, n - start)
        buf[:, :width] = x[:, start : start + width]
        buf[:, 0] = (buf[:, 0].float() + total.float()).bfloat16()
        for m in range(log_threads + 1):
            s = 1 << m
            a = ((tid >> m) << (m + 1)) | s
            ti = a + (tid % s)
            si = a - 1
            buf[:, ti] = (buf[:, ti].float() + buf[:, si].float()).bfloat16()
        out[:, start : start + width] = buf[:, :width]
        total = buf[:, chunk - 1].clone()
    return out


if __name__ == "__main__":
    main()
