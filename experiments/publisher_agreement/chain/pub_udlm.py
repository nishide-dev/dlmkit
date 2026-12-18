"""The publisher's UDLM sampling loop (kuleshov-group/discrete-diffusion-guidance
at edb0f8c), called on the stand-in network. Runs in the publisher's
environment.

The loop is ``Diffusion._diffusion_sample`` with ``_ddpm_denoise`` and
``_compute_posterior``, called as they are on an instance built without the
training set-up, with the settings of ``scripts/eval_lm1b_gen_ppl.sh`` for
``udlm`` (uniform, d3pm parameterization, time conditioning, T=0, no cache,
float32 unless USE_FLOAT64). ``diffusion.py`` imports modules the loop does
not use (``mamba_ssm``, ``classifier``, ``dataloader``, ``models``, which
need CUDA packages or datasets); empty modules stand in for them at import
only. ``diffusion._sample_categorical`` is wrapped to record the
probabilities of each draw.

Usage: pub_udlm.py trace OUT.pt | pub_udlm.py dist OUT.pt
"""

import sys
import types

for name in (
    "mamba_ssm",
    "mamba_ssm.utils",
    "mamba_ssm.utils.generation",
    "classifier",
    "dataloader",
    "models",
):
    sys.modules[name] = types.ModuleType(name)
sys.modules["mamba_ssm.utils.generation"].InferenceParams = object
sys.modules["classifier"].Classifier = object  # annotation only

import diffusion  # noqa: E402
import lightning as L  # noqa: E402
import noise_schedule  # noqa: E402
import omegaconf  # noqa: E402
import torch  # noqa: E402
from stub_net import stub_logits  # noqa: E402


class RecordingNet:
    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = vocab_size
        self.calls: list[tuple[torch.Tensor, torch.Tensor]] = []

    def __call__(self, x, sigma, cond=None, x_emb=None, **kwargs):
        self.calls.append((x.clone(), sigma.clone()))
        return stub_logits(x, sigma, self.vocab_size)


def udlm(
    vocab_size: int, length: int, batch: int, steps: int, use_float64: bool = False
):
    model = diffusion.Diffusion.__new__(diffusion.Diffusion)
    L.LightningModule.__init__(model)
    model.config = omegaconf.OmegaConf.create(
        {
            "model": {"length": length},
            "sampling": {
                "batch_size": batch,
                "steps": steps,
                "use_cache": False,
                "use_float64": use_float64,
            },
        }
    )
    model.vocab_size = vocab_size
    model.diffusion = "uniform"
    model.parameterization = "d3pm"
    model.subs_masking = False
    model.time_conditioning = True
    model.T = 0
    model.noise = noise_schedule.LogLinearNoise()
    model.limiting_distribution = torch.ones((1, 1, vocab_size)) / vocab_size
    model.backbone = RecordingNet(vocab_size)
    return model


def main() -> None:
    mode, out = sys.argv[1], sys.argv[2]
    drawn: list[torch.Tensor] = []
    original = diffusion._sample_categorical

    def recording(probs):
        drawn.append(probs.clone())
        return original(probs)

    diffusion._sample_categorical = recording
    if mode == "trace":
        torch.manual_seed(0)
        model = udlm(11, 6, 4, 8)
        tokens = model._diffusion_sample()
        torch.save(
            {"calls": model.backbone.calls, "q": list(drawn), "tokens": tokens}, out
        )
    elif mode == "dist":
        torch.manual_seed(1)
        model = udlm(5, 3, 10_000, 4)
        counts = torch.zeros(125, dtype=torch.int64)
        for _ in range(20):
            drawn.clear()
            model.backbone.calls.clear()
            tokens = model._diffusion_sample()
            index = tokens[:, 0] * 25 + tokens[:, 1] * 5 + tokens[:, 2]
            counts += torch.bincount(index, minlength=125)
        torch.save({"counts": counts}, out)


if __name__ == "__main__":
    main()
