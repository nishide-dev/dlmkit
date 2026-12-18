"""Write the inputs of the network comparison: two rows of 128 token ids
drawn uniformly (torch's CPU generator seeded with 0) below the vocabulary
size, and the time inputs (total noise) 0.25 and 3.0.

Usage: make_inputs.py VOCAB_SIZE OUT.pt
(50257 for Duo, as run; 30522 for UDLM)
"""

import sys

import torch


def main() -> None:
    vocab_size, out = int(sys.argv[1]), sys.argv[2]
    generator = torch.Generator().manual_seed(0)
    ids = torch.randint(0, vocab_size, (2, 128), generator=generator)
    torch.save({"ids": ids, "sigma": torch.tensor([0.25, 3.0])}, out)


if __name__ == "__main__":
    main()
