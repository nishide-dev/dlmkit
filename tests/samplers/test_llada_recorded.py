"""LLaDA's step and sampler without a confidence threshold give the outputs
recorded before the threshold existed: the tokens, the number of model calls
and the generator's state after the run, bit for bit.

The records were made by running the code just before the threshold was
added on the same inputs. The state is compared through its SHA-256, so any
extra, missing or reordered draw changes it.
"""

import hashlib
from typing import Any

import pytest
import torch

from dlmkit.functional.remasking import llada_step
from dlmkit.samplers import StepSampler
from tests.samplers.test_published_samplers import MODELS, PROMPT, SAMPLERS, VALID

# label: (nfe, generated tokens, SHA-256 of the generator state afterwards),
# with the generator seeded with 5. Both forms give the same record.
SAMPLES: dict[str, tuple[int, list[list[int]], str]] = {
    "llada_default": (
        8,
        [
            [1, 25, 1, 1, 25, 25, 32, 1],
            [25, 1, 1, 1, 32, 25, 25, 1],
            [53, 53, 53, 25, 25, 1, 32, 32],
        ],
        "f4ef6f460154679cfe881f5d260e16f8ed904898fabc025c755a71e2692eb75c",
    ),
    "llada_blocks_t07": (
        8,
        [
            [9, 0, 35, 39, 15, 53, 56, 63],
            [49, 25, 36, 4, 57, 49, 17, 7],
            [50, 35, 10, 20, 60, 52, 32, 53],
        ],
        "dc2da3cd6fbaf81c71704f2e43a5c7cac79e00451d83c23427cc8c10f72cbea7",
    ),
    "llada_random": (
        8,
        [
            [25, 1, 1, 1, 32, 25, 25, 1],
            [1, 25, 1, 1, 25, 1, 32, 25],
            [53, 25, 1, 53, 25, 32, 53, 32],
        ],
        "b3c2c9ec6ecbe19b1067f3ad421be45ff82f91144bcf96908309230491b79bd9",
    ),
    "llada_cfg": (
        4,
        [
            [9, 42, 50, 15, 52, 39, 46, 49],
            [49, 25, 32, 52, 28, 3, 36, 1],
            [47, 51, 46, 44, 7, 21, 37, 8],
        ],
        "cd3f56cb09ed148e0cc3e0b3594013ee4297b1ba5cf58f062912b409667b49a3",
    ),
}

# (dtype, temperature, remasking): (tokens, SHA-256 of the generator state).
STEPS: dict[tuple[torch.dtype, float, str], tuple[list[list[int]], str]] = {}
_LOW = [
    [12, 15, 12, 15, 15, 12, 6, 4, 15, 15],
    [7, 15, 15, 15, 15, 15, 5, 15, 15, 15],
    [5, 10, 13, 15, 5, 15, 4, 15, 14, 10],
]
for _dtype in (torch.float32, torch.bfloat16):
    STEPS[(_dtype, 0.0, "low_confidence")] = (
        _LOW,
        "76fe321e2dc1dfdec62a274bcedbeea2727be2e2972f97e728e07e0345c21ede",
    )
    STEPS[(_dtype, 0.0, "random")] = (
        [
            [12, 15, 12, 15, 6, 15, 6, 4, 15, 15],
            [7, 15, 15, 15, 15, 15, 5, 15, 15, 15],
            [5, 10, 13, 15, 15, 11, 4, 10, 14, 10],
        ],
        "38684c03316e09abcef210bed2b7d22eb6863c56c4777ddc1a98d0ca8e7b4f30",
    )
    STEPS[(_dtype, 0.8, "low_confidence")] = (
        _LOW,
        "5b6ab85df85bbd1ebe5e9dc4c304551ad5f60f6ab7d82374d3d804446bba800c",
    )
    STEPS[(_dtype, 0.8, "random")] = (
        [
            [12, 15, 12, 8, 15, 15, 6, 4, 15, 15],
            [7, 15, 15, 15, 15, 15, 5, 15, 15, 15],
            [15, 10, 13, 15, 5, 7, 4, 15, 14, 10],
        ],
        "9763a29af2dc5f7f5f4deebe68211a166b7b4c7869bf86e674297157d602bc34",
    )


def _sha256(state: torch.Tensor) -> str:
    return hashlib.sha256(state.contiguous().numpy().tobytes()).hexdigest()


@pytest.mark.parametrize("form", ["loop", "steps"])
@pytest.mark.parametrize("label", list(SAMPLES))
def test_llada_samples_are_the_recorded_ones(label: str, form: str) -> None:
    family, build = SAMPLERS[label]
    model, sampler = MODELS[family](), build()
    runner: Any = sampler if form == "loop" else StepSampler(sampler.scheduler(model))
    generator = torch.Generator().manual_seed(5)
    out = runner.sample(
        model,
        generator=generator,
        prompt_ids=PROMPT,
        attention_mask=VALID,
        seq_len=13,
    )
    nfe, tokens, state = SAMPLES[label]
    assert out.nfe == nfe
    assert out.tokens[:, 5:].tolist() == tokens
    assert torch.equal(out.tokens[:, :5], PROMPT)
    assert _sha256(generator.get_state()) == state


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize(
    ("dtype", "temperature", "remasking"),
    list(STEPS),
    ids=[f"{str(d).removeprefix('torch.')}-t{t}-{r}" for d, t, r in STEPS],
)
def test_llada_steps_are_the_recorded_ones(
    dtype: torch.dtype, temperature: float, remasking: Any, explicit: bool
) -> None:
    inputs = torch.Generator().manual_seed(11)
    logits = (torch.randn(3, 10, 16, generator=inputs) * 3).to(dtype)
    x = torch.randint(0, 15, (3, 10), generator=inputs)
    x[torch.rand(3, 10, generator=inputs) < 0.6] = 15
    beyond = torch.zeros(3, 10, dtype=torch.bool)
    beyond[:, 8:] = True
    generator = torch.Generator().manual_seed(3)
    options: dict[str, Any] = {"threshold": None} if explicit else {}
    out = llada_step(
        logits,
        x,
        torch.tensor([2, 0, 3]),
        beyond,
        15,
        temperature=temperature,
        remasking=remasking,
        generator=generator,
        **options,
    )
    tokens, state = STEPS[(dtype, temperature, remasking)]
    assert out.tolist() == tokens
    assert _sha256(generator.get_state()) == state
