"""Write the inputs that the publishers' estimators and DLMKit's are given.

``python make_inputs.py --output inputs.json`` (torch only; run once, the
file is committed). Two prompts with three completions each: the rows of a
prompt are consecutive.
"""

import argparse
from pathlib import Path

import torch
from tiny_network import TinyNetwork, write

VOCAB, EOS, MASK, PAD = 12, 10, 11, 0
PROMPT, COMPLETION, WIDTH = 5, 8, 6
GENERATIONS, PROMPTS = 3, 2


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output

    generator = torch.Generator().manual_seed(20270101)
    network = TinyNetwork(VOCAB, PROMPT + COMPLETION, WIDTH)
    current = {
        name: 0.7 * torch.randn(p.shape, generator=generator)
        for name, p in network.named_parameters()
    }
    # Far enough apart that some ratios are clipped on either side.
    policies = {"current": current}
    for policy, scale in (("old", 0.05), ("reference", 0.08)):
        policies[policy] = {
            name: p + scale * torch.randn(p.shape, generator=generator)
            for name, p in current.items()
        }

    prompts = torch.randint(1, EOS, (PROMPTS, PROMPT), generator=generator)
    # Left padding. The publishers' estimators do not tell the network which
    # prompt tokens are padding.
    prompts[1, :2] = PAD
    completions = torch.randint(
        1, EOS, (PROMPTS * GENERATIONS, COMPLETION), generator=generator
    )
    # The first end-of-sequence token of each row; the last row has none.
    # Row 1 has tokens after it, among them a second one.
    for row, end in enumerate((4, 2, 7, 3, 0)):
        completions[row, end] = EOS
    completions[1, 6] = EOS
    ended = (completions == EOS).cumsum(1) - (completions == EOS).long()
    write(
        output,
        {
            "vocab_size": VOCAB,
            "length": PROMPT + COMPLETION,
            "width": WIDTH,
            "mask_token_id": MASK,
            "eos_token_id": EOS,
            "num_generations": GENERATIONS,
            "prompt_ids": prompts.repeat_interleave(GENERATIONS, dim=0).tolist(),
            "completion_ids": completions.tolist(),
            "completion_mask": (ended == 0).int().tolist(),
            "rewards": [1.0, 0.1, 0.0, 2.5, 0.5, 0.5],
            "mask_seeds": [1234, 80],
            "policies": {
                policy: {name: p.tolist() for name, p in weights.items()}
                for policy, weights in policies.items()
            },
        },
    )


if __name__ == "__main__":
    main()
