"""DLMKit's side of the Duo or UDLM network comparison: the published
checkpoint read into DUO or UDLM, on the CPU in float32, called with the same
ids and time input (the total noise), against pub_net_duo.py's output.

Usage: dlmkit_net.py model.safetensors INPUTS.pt PUB_OUT.pt NAME (duo, udlm-lm1b)
(the weights file with the publisher's config.json beside it)
"""

import json
import sys
from pathlib import Path
from typing import Any

import torch

from dlmkit.models import DUO, UDLM

NETWORKS: dict[str, Any] = {"duo": DUO, "udlm-lm1b": UDLM}


def read(name: str, weights: Path) -> Any:
    """The published network, from its weights file and the config.json beside
    it.

    Raises:
        ValueError: If the file has another name, or its tensors are not
            exactly the network's.
    """
    if weights.name != "model.safetensors":
        raise ValueError(f"from_pretrained reads model.safetensors, not {weights.name}")
    network, found = NETWORKS[name].from_pretrained(
        weights.parent, dtype=torch.float32, output_loading_info=True
    )
    if any(found.values()):
        raise ValueError(f"the checkpoint does not fit the network: {found}")
    return network.eval()


def main() -> None:
    weights, inputs, pub_out = sys.argv[1:4]
    network = read(sys.argv[4], Path(weights))
    data, pub = torch.load(inputs), torch.load(pub_out)
    with torch.no_grad():
        logits = network(input_ids=data["ids"], timestep=data["sigma"]).logits.float()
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
