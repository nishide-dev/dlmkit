"""The publisher's UDLM network (discrete-diffusion-guidance at edb0f8c,
models/dit.py) with the published udlm-lm1b weights, on the CPU in
float32. Two flash-attn kernels are substituted (shim/kernels.py describes
how); the file is loaded on its own because models/__init__.py imports the
Mamba backbone, which needs CUDA packages.

Usage: pub_net_udlm.py CODE_DIR WEIGHTS.safetensors INPUTS.pt OUT.pt
"""

import importlib.util
import sys

import flash_attn  # noqa: F401  (the shim)
import kernels  # noqa: F401  (installs the substitutions)
import omegaconf
import safetensors.torch
import torch


def main() -> None:
    code, weights, inputs, out = sys.argv[1:5]
    spec = importlib.util.spec_from_file_location("udlm_dit", f"{code}/models/dit.py")
    dit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dit)
    config = omegaconf.OmegaConf.create(
        {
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
    net = dit.DIT(config, vocab_size=state["vocab_embed.embedding"].shape[0])
    missing, unexpected = net.load_state_dict(state, strict=False)
    net.eval()
    data = torch.load(inputs)
    with torch.no_grad():
        logits = net(data["ids"], data["sigma"])
    torch.save(
        {"logits": logits.float(), "log_probs": logits.log_softmax(-1).float()}, out
    )
    print("missing", missing, "unexpected", unexpected, "dtype", logits.dtype)


if __name__ == "__main__":
    main()
