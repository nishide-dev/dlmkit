"""LLaDA's step and sampler without a confidence threshold give the outputs
recorded before the threshold existed: the tokens, the number of model calls
and the generator's next draws after the run, exactly.

The records were made by running the code just before the threshold was
added on the same inputs, with float32 tiny models on the CPU; they pin the
behaviour in that setting. The generator's next draws after the run change
when the run consumes a different amount of random numbers; a change in the
order of the draws is detected only when it changes the outputs.
"""

from typing import Any

import pytest
import torch

from dlmkit.functional.remasking import llada_step
from dlmkit.samplers import StepSampler
from tests.samplers.test_published_samplers import MODELS, PROMPT, SAMPLERS, VALID

# label: (nfe, generated tokens, the generator's next draws afterwards),
# with the generator seeded with 5. Both forms give the same record.
SAMPLES: dict[str, tuple[int, list[list[int]], list[int]]] = {
    "llada_default": (
        8,
        [
            [1, 25, 1, 1, 25, 25, 32, 1],
            [25, 1, 1, 1, 32, 25, 25, 1],
            [53, 53, 53, 25, 25, 1, 32, 32],
        ],
        [236996814, 1423042237, 1562238070, 2059200585],
    ),
    "llada_blocks_t07": (
        8,
        [
            [9, 0, 35, 39, 15, 53, 56, 63],
            [49, 25, 36, 4, 57, 49, 17, 7],
            [50, 35, 10, 20, 60, 52, 32, 53],
        ],
        [24806989, 795245826, 308281181, 236641197],
    ),
    "llada_random": (
        8,
        [
            [25, 1, 1, 1, 32, 25, 25, 1],
            [1, 25, 1, 1, 25, 1, 32, 25],
            [53, 25, 1, 53, 25, 32, 53, 32],
        ],
        [1651476672, 1673695612, 326364709, 1414610334],
    ),
    "llada_cfg": (
        4,
        [
            [9, 42, 50, 15, 52, 39, 46, 49],
            [49, 25, 32, 52, 28, 3, 36, 1],
            [47, 51, 46, 44, 7, 21, 37, 8],
        ],
        [243933370, 918911111, 425251316, 361083409],
    ),
}

# (dtype, temperature, remasking): (tokens, the generator's next draws).
STEPS: dict[tuple[torch.dtype, float, str], tuple[list[list[int]], list[int]]] = {}
_LOW = [
    [12, 15, 12, 15, 15, 12, 6, 4, 15, 15],
    [7, 15, 15, 15, 15, 15, 5, 15, 15, 15],
    [5, 10, 13, 15, 5, 15, 4, 15, 14, 10],
]
for _dtype in (torch.float32, torch.bfloat16):
    STEPS[(_dtype, 0.0, "low_confidence")] = (
        _LOW,
        [303761048, 1460070019, 521102280, 297689877],
    )
    STEPS[(_dtype, 0.0, "random")] = (
        [
            [12, 15, 12, 15, 6, 15, 6, 4, 15, 15],
            [7, 15, 15, 15, 15, 15, 5, 15, 15, 15],
            [5, 10, 13, 15, 15, 11, 4, 10, 14, 10],
        ],
        [1775116223, 1141715585, 2034303834, 1728125800],
    )
    STEPS[(_dtype, 0.8, "low_confidence")] = (
        _LOW,
        [1008207884, 1642101266, 621984515, 440134363],
    )
    STEPS[(_dtype, 0.8, "random")] = (
        [
            [12, 15, 12, 8, 15, 15, 6, 4, 15, 15],
            [7, 15, 15, 15, 15, 15, 5, 15, 15, 15],
            [15, 10, 13, 15, 5, 7, 4, 15, 14, 10],
        ],
        [1092919526, 619340654, 1740989173, 1433168390],
    )


def _next_draws(generator: torch.Generator) -> list[int]:
    """Four integers drawn from the generator after the run."""
    return torch.randint(0, 2**31, (4,), generator=generator).tolist()


@pytest.mark.parametrize("form", ["loop", "steps"])
@pytest.mark.parametrize("label", list(SAMPLES))
def test_llada_samples_are_the_recorded_ones(label: str, form: str) -> None:
    family, build = SAMPLERS[label]
    model, sampler = MODELS[family](), build()
    runner: Any = (
        sampler if form == "loop" else StepSampler(sampler.scheduler_bound(model))
    )
    generator = torch.Generator().manual_seed(5)
    out = runner.sample_bound(
        model,
        generator=generator,
        prompt_ids=PROMPT,
        attention_mask=VALID,
        seq_len=13,
    )
    nfe, tokens, draws = SAMPLES[label]
    assert out.nfe == nfe
    assert out.tokens[:, 5:].tolist() == tokens
    assert torch.equal(out.tokens[:, :5], PROMPT)
    assert _next_draws(generator) == draws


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
    tokens, draws = STEPS[(dtype, temperature, remasking)]
    assert out.tolist() == tokens
    assert _next_draws(generator) == draws
