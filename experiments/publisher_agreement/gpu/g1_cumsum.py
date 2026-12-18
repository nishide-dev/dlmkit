"""G1: what torch.cumsum does on the GPU to a bfloat16 tensor of sorted
mdlm-owt probabilities, as in the nucleus filter of ReMDM's MDLM step.

Inputs (inputs/, written on the CPU by make_inputs.py): for each of 10
masked states, the float32 probabilities ``[1024, 50258]`` of mdlm-owt
(float32 network, no autocast). Each row is sorted in descending order (as
the filter does) and its cumulative sum is taken in five ways:

- ``gpu_bf16``: ``torch.cumsum`` on the GPU of the values cast to bfloat16
  (the filter's case on the GPU: its probabilities are bfloat16);
- ``gpu_fp32`` and ``gpu_fp64``: the same values in float32 and float64;
- ``cpu_bf16``: ``torch.cumsum`` on the CPU of the bfloat16 values;
- ``emulation``: the CPU emulation of PyTorch's CUDA kernel for this case
  (aten/src/ATen/native/cuda/ScanUtils.cuh, ``tensor_kernel_scan_innermost_dim``,
  unchanged from 2.2.2 to 2.6.0): chunks of ``2 * num_threads_x`` entries
  (256 for 1024 rows of 50258), a Sklansky scan inside each chunk and a
  carry between chunks, every addition rounded to bfloat16.

For each state and way: the final sum of each row (min, mean, max over the
rows), the nucleus size at top_p = 0.9 by the publisher's rule (the number
of sorted entries with ``cumulative <= 0.9``, at least 1) over the masked
rows (mean, median, max) and over all rows, and whether ``gpu_bf16`` equals
``emulation`` bit for bit (and the number of differing entries). The GPU
bfloat16 cumsum is run twice to show whether it repeats itself.

Environment: any CUDA build of torch; the publishers' CUDA environment
(README; torch 2.3.1) matches the publisher's. The GPU is the one
CUDA_VISIBLE_DEVICES exposes. Writes g1_cumsum.json in
outputs/publisher_agreement/gpu/ (git-ignored). GPU memory: under 2 GB.

Usage: python g1_cumsum.py
"""

import json
import math
import pathlib

import safetensors.torch
import torch

ROOT = pathlib.Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs" / "publisher_agreement" / "gpu"
TOP_P = 0.9
DEVICE = torch.device("cuda")


def emulate_cuda_cumsum_bf16(x: torch.Tensor) -> torch.Tensor:
    """The CUDA innermost-dim scan of a bfloat16 ``[rows, n]`` tensor, on
    the CPU. ``a + b`` of two bfloat16 values is computed in float32 (exact
    for two bfloat16 operands) and rounded to bfloat16 to nearest even, as
    ``c10::BFloat16``'s ``operator+`` does."""
    rows, n = x.shape
    log_x = math.ceil(math.log2(n))
    log_y = math.ceil(math.log2(rows))
    log_threads = min(max(4, (9 + log_x - log_y) // 2), 9)
    threads = 1 << log_threads
    chunk = 2 * threads
    out = torch.empty_like(x)
    total = torch.zeros(rows, dtype=torch.bfloat16)
    tid = torch.arange(threads)
    for start in range(0, n, chunk):
        buf = torch.zeros(
            rows, chunk, dtype=torch.bfloat16
        )  # init = 0 pads the last chunk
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


def nucleus_sizes(cumulative: torch.Tensor) -> torch.Tensor:
    """The publisher's rule: ``cumulative <= p``, the first entry always."""
    keep = cumulative <= TOP_P
    keep[..., 0] = True
    return keep.sum(-1)


def stats(values: torch.Tensor) -> dict:
    values = values.double().cpu()
    return {
        "min": values.min().item(),
        "mean": values.mean().item(),
        "median": values.median().item(),
        "max": values.max().item(),
    }


def main() -> None:
    states = torch.load(OUT / "inputs" / "states.pt")
    results = []
    for state in states:
        probs = safetensors.torch.load_file(
            str(OUT / "inputs" / f"probs-{state['index']}.safetensors")
        )["probs"]
        masked = state["masked"]
        sorted_fp32 = torch.sort(probs, descending=True, dim=-1).values
        sorted_bf16 = sorted_fp32.bfloat16()
        on_gpu = sorted_bf16.to(DEVICE)
        ways = {
            "gpu_bf16": torch.cumsum(on_gpu, dim=-1).cpu(),
            "gpu_fp32": torch.cumsum(sorted_fp32.to(DEVICE), dim=-1).cpu(),
            "gpu_fp64": torch.cumsum(sorted_fp32.double().to(DEVICE), dim=-1).cpu(),
            "cpu_bf16": torch.cumsum(sorted_bf16, dim=-1),
            "emulation": emulate_cuda_cumsum_bf16(sorted_bf16),
        }
        repeat = torch.cumsum(on_gpu, dim=-1).cpu()
        entry = {
            "index": state["index"],
            "sample": state["sample"],
            "t": state["t"],
            "masked_rows": int(masked.sum()),
            "gpu_bf16_repeats_itself": bool(torch.equal(repeat, ways["gpu_bf16"])),
            "gpu_bf16_equals_emulation": bool(
                torch.equal(ways["gpu_bf16"], ways["emulation"])
            ),
            "gpu_bf16_entries_differing_from_emulation": int(
                (ways["gpu_bf16"] != ways["emulation"]).sum()
            ),
            "gpu_bf16_equals_cpu_bf16": bool(
                torch.equal(ways["gpu_bf16"], ways["cpu_bf16"])
            ),
        }
        for name, cumulative in ways.items():
            sizes = nucleus_sizes(cumulative)
            entry[name] = {
                "row_final_sum": stats(cumulative[:, -1]),
                "nucleus_size_masked_rows": stats(sizes[masked]),
                "nucleus_size_all_rows": stats(sizes),
            }
        results.append(entry)
        print(
            json.dumps(
                {
                    k: entry[k]
                    for k in (
                        "index",
                        "t",
                        "gpu_bf16_equals_emulation",
                        "gpu_bf16_entries_differing_from_emulation",
                    )
                }
                | {
                    name: entry[name]["nucleus_size_masked_rows"]["mean"]
                    for name in ways
                }
            ),
            flush=True,
        )
    record = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(DEVICE),
        "top_p": TOP_P,
        "states": results,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "g1_cumsum.json").write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
