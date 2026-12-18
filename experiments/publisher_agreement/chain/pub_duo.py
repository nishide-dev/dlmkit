"""The publisher's Duo sampling loop (s-sahoo/duo at 9604c0b, branch ch-1),
called on the stand-in network. Runs in the publisher's environment.

The loop is ``TrainerBase.generate_samples`` and the step is
``DUO_BASE._ancestral_update`` / ``_compute_posterior``, called as they are
on an instance built without the training set-up (``__init__`` would build
the DiT, the metrics and the data). The instance gets only the attributes
those methods read. ``trainer_base.sample_categorical`` is wrapped to record
the probabilities each draw is made from, then draws as before.

Usage: pub_duo.py trace OUT.pt | pub_duo.py dist OUT.pt
"""

import sys

import algo
import lightning as L
import omegaconf
import torch
import trainer_base
from stub_net import stub_logits


class RecordingNet:
    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = vocab_size
        self.calls: list[tuple[torch.Tensor, torch.Tensor]] = []

    def __call__(self, x: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        self.calls.append((x.clone(), sigma.clone()))
        return stub_logits(x, sigma, self.vocab_size)


def duo(vocab_size: int, length: int, noise_removal: str, use_float64: bool = True):
    model = algo.DUO_BASE.__new__(algo.DUO_BASE)
    L.LightningModule.__init__(model)
    model.config = omegaconf.OmegaConf.create(
        {"sampling": {"use_float64": use_float64, "noise_removal": noise_removal}}
    )
    model.vocab_size = vocab_size
    model.num_tokens = length
    model.sampler = "ancestral"
    model.noise = trainer_base.LogLinear()
    model.time_conditioning = True
    model.p_nucleus = 1.0
    model.ignore_bos = False
    model.backbone = RecordingNet(vocab_size)
    return model


def main() -> None:
    mode, out = sys.argv[1], sys.argv[2]
    drawn: list[torch.Tensor] = []
    original = trainer_base.sample_categorical

    def recording(probs: torch.Tensor) -> torch.Tensor:
        drawn.append(probs.clone())
        return original(probs)

    trainer_base.sample_categorical = recording
    torch.manual_seed(0)
    if mode == "trace":
        results = {}
        for removal in ("ancestral", "greedy"):
            drawn.clear()
            model = duo(11, 6, removal)
            tokens = model.generate_samples(num_samples=4, num_steps=8, eps=1e-5)
            results[removal] = {
                "calls": model.backbone.calls,
                "q": list(drawn),
                "tokens": tokens,
            }
        torch.save(results, out)
    elif mode == "dist":
        torch.manual_seed(1)
        model = duo(5, 3, "ancestral")
        counts = torch.zeros(5, 5, 5, dtype=torch.int64)
        for _ in range(20):
            drawn.clear()
            model.backbone.calls.clear()
            tokens = model.generate_samples(num_samples=10_000, num_steps=4, eps=1e-5)
            index = tokens[:, 0] * 25 + tokens[:, 1] * 5 + tokens[:, 2]
            counts += torch.bincount(index, minlength=125).view(5, 5, 5)
        torch.save({"counts": counts}, out)


if __name__ == "__main__":
    main()
