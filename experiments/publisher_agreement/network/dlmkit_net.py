"""DLMKit's side of the Duo or UDLM network comparison: the network that
_convert_composed_checkpoint(NAME) reads, on the CPU in float32, called with the
same ids and time input (the total noise), against pub_net_duo.py's output.

Usage: dlmkit_net.py WEIGHTS.safetensors INPUTS.pt PUB_OUT.pt NAME (duo, udlm-lm1b)
"""

import json
import sys

import torch

from dlmkit.models.conversion import _convert_composed_checkpoint


def main() -> None:
    weights, inputs, pub_out = sys.argv[1:4]
    model = _convert_composed_checkpoint(sys.argv[4], weights).eval()
    data, pub = torch.load(inputs), torch.load(pub_out)
    with torch.no_grad():
        logits = model.network(
            input_ids=data["ids"], timestep=data["sigma"]
        ).logits.float()
    theirs = pub["logits"]
    ours_lp, theirs_lp = logits.log_softmax(-1), pub["log_probs"]
    report = {
        "shape": list(logits.shape),
        "max_abs_logit_difference": (logits - theirs).abs().max().item(),
        "logit_scale_max_abs": theirs.abs().max().item(),
        "max_abs_log_prob_difference": (ours_lp - theirs_lp).abs().max().item(),
        "max_prob_difference": (ours_lp.exp() - theirs_lp.exp()).abs().max().item(),
        "argmax_agreement": (logits.argmax(-1) == theirs.argmax(-1))
        .float()
        .mean()
        .item(),
    }
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
