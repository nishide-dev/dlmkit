"""The inputs of the registered network comparison (registration.md): the
cases of registration.json for one target, as token ids, times and the total
noise that DLMKit's method gives the network at those times. Both sides read
the file this writes.

The clean tokens are the repository's LICENSE, its white space reduced to single
spaces, read by the checkpoint's tokenizer, or uniform random ids; each is
replaced by a uniform random id with probability ``1 - alpha(t)``.

Usage: registered_inputs.py TARGET TOKENIZER_JSON OUT.safetensors
"""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from torch import Tensor

from dlmkit.functional.interpolating import total_noise
from dlmkit.schedules import LogLinearInterpolatingSchedule

HERE = Path(__file__).resolve().parent
LICENSE = HERE.parents[2] / "LICENSE"


def make(settings: dict, text: list[int], seed: int) -> dict[str, Tensor]:
    """``<case>.ids`` ``[2, L]``, ``<case>.t`` and ``<case>.sigma`` ``[2]``."""
    vocab_size = settings["vocab_size"]
    # The schedule of ``udlm_method`` and ``duo_method``.
    schedule = LogLinearInterpolatingSchedule(eps=1e-3)
    generator = torch.Generator().manual_seed(seed)
    tensors = {}
    for name, case in settings["cases"].items():
        shape = (len(case["t"]), case["length"])
        if case["tokens"] == "text":
            start = case["start"]
            clean = torch.tensor(text[start : start + shape[0] * shape[1]])
            clean = clean.reshape(shape)
        else:
            clean = torch.randint(vocab_size, shape, generator=generator)
        t = torch.tensor(case["t"])
        # The method's own expression of the noise that the network receives.
        noise = schedule.one_minus_alpha(t.double())
        replaced = torch.rand(shape, generator=generator) < noise[:, None]
        random = torch.randint(vocab_size, shape, generator=generator)
        tensors[f"{name}.ids"] = torch.where(replaced, random, clean)
        tensors[f"{name}.t"] = t
        tensors[f"{name}.sigma"] = total_noise(noise).float()
    return tensors


def main() -> None:
    target, tokenizer, out = sys.argv[1:4]
    registration = json.loads((HERE / "registration.json").read_text())
    text = Tokenizer.from_file(tokenizer).encode(
        " ".join(LICENSE.read_text().split()), add_special_tokens=False
    )
    settings = registration["targets"][target]
    save_file(make(settings, text.ids, registration["seed"]), out)


if __name__ == "__main__":
    main()
