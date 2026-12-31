"""The publishers' networks of the registered comparison (registration.md):
``models/dit.py`` of s-sahoo/duo or of discrete-diffusion-guidance (UDLM),
with the published weights, on the CPU in float32 with one thread. The file is
loaded on its own, by its path, and is not edited.

Runs in the publishers' environment with shim/ first on ``PYTHONPATH`` and
``FLASH_ATTN_ROTARY`` set. Duo calls only flash-attn's own pure-PyTorch rotary
function; for UDLM shim/kernels.py also replaces two GPU kernels. The file's
``torch.cuda.amp.autocast(dtype=torch.bfloat16)`` has no effect on the CPU.

It refuses a clone at another commit or with changes, a file with another
SHA-256 than registration.json's, and weights that do not fit.

Usage: pub_networks.py TARGET CLONE WEIGHTS.safetensors INPUTS OUT
(INPUTS and OUT are safetensors files; OUT holds ``<case>.logits``)
"""

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import flash_attn  # noqa: F401  (the shim)
import omegaconf
import safetensors.torch
import torch

HERE = Path(__file__).resolve().parent


def check(path: str, expected: str) -> None:
    with open(path, "rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != expected:
            raise SystemExit(f"{Path(path).name} is not the registered file")


def git(clone: str, *arguments: str) -> str:
    return subprocess.run(
        ["git", "-C", clone, *arguments], check=True, capture_output=True, text=True
    ).stdout.strip()


def main() -> None:
    target, clone, weights, inputs, out = sys.argv[1:6]
    registration = json.loads((HERE / "registration.json").read_text())
    settings = registration["targets"][target]
    publisher = registration["publishers"][settings["publisher"]]
    if git(clone, "rev-parse", "HEAD") != publisher["commit"]:
        raise SystemExit("the clone is at another commit")
    if git(clone, "status", "--porcelain"):
        raise SystemExit("the clone has changes")
    check(f"{clone}/models/dit.py", publisher["dit_sha256"])
    check(os.environ["FLASH_ATTN_ROTARY"], registration["flash_attn_rotary_sha256"])
    check(weights, settings["weights"]["files"]["model.safetensors"])
    check(inputs, settings["inputs_sha256"])
    if settings["publisher"] == "udlm":
        import kernels  # noqa: F401  (installs the substitutions)

    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location(
        "publisher_dit", f"{clone}/models/dit.py"
    )
    dit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dit)
    config = omegaconf.OmegaConf.create(
        {
            "algo": {"causal_attention": False},
            "parameterization": "d3pm",
            "training": {"guidance": None},
            "model": {
                "hidden_size": 768,
                "cond_dim": 128,
                "n_blocks": 12,
                "n_heads": 12,
                "dropout": 0.1,
                "scale_by_sigma": True,
            },
        }
    )
    state = safetensors.torch.load_file(weights)
    state = {k.removeprefix("backbone."): v for k, v in state.items()}
    network = dit.DIT(config, vocab_size=settings["vocab_size"])
    network.load_state_dict(state, strict=True)
    network.eval()
    data = safetensors.torch.load_file(inputs)
    outputs = {}
    with torch.no_grad():
        for name in settings["cases"]:
            logits = network(data[f"{name}.ids"], data[f"{name}.sigma"])
            if logits.dtype != torch.float32:
                raise SystemExit(f"the logits are {logits.dtype}")
            outputs[f"{name}.logits"] = logits
    safetensors.torch.save_file(outputs, out)
    print(target, "torch", torch.__version__, "python", sys.version.split()[0])


if __name__ == "__main__":
    main()
