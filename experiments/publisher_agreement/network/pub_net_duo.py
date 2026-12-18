"""The publisher's Duo network (s-sahoo/duo at 9604c0b, branch ch-1,
models/dit.py, non-causal DIT) with the published weights, on the CPU in
float32. Runs in the publisher's environment with the flash_attn shim on
the path (only flash-attn's own pure-PyTorch rotary function is called;
attention is the file's F.scaled_dot_product_attention). The block's
``torch.cuda.amp.autocast(dtype=torch.bfloat16)`` has no effect on the CPU.

Usage: pub_net_duo.py WEIGHTS.safetensors INPUTS.pt OUT.pt
"""

import sys

import models.dit
import omegaconf
import safetensors.torch
import torch

config = omegaconf.OmegaConf.create(
    {
        "algo": {"causal_attention": False},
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


def main() -> None:
    weights, inputs, out = sys.argv[1:4]
    state = safetensors.torch.load_file(weights)
    state = {k.removeprefix("backbone."): v for k, v in state.items()}
    vocab_size = state["vocab_embed.embedding"].shape[0]
    net = models.dit.DIT(config, vocab_size=vocab_size)
    missing, unexpected = net.load_state_dict(state, strict=False)
    net.eval()
    data = torch.load(inputs)
    with torch.no_grad():
        logits = net(data["ids"], data["sigma"])
    torch.save(
        {
            "logits": logits.float(),
            "log_probs": logits.log_softmax(-1).float(),
            "missing": missing,
            "unexpected": unexpected,
            "dtype": str(logits.dtype),
        },
        out,
    )
    print(
        "vocab",
        vocab_size,
        "missing",
        missing,
        "unexpected",
        unexpected,
        "dtype",
        logits.dtype,
    )


if __name__ == "__main__":
    main()
