"""The samplers recorded in the tiny goldens, in the new API, and a recorder
of what a sampler does with a model (shared by the sampler tests)."""

import hashlib
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from dlmkit.samplers import (
    AnalyticScoreSampler,
    ConfidenceUnmaskingSampler,
    ELFSampler,
    GaussianAncestralSampler,
    GaussianODESampler,
    InterpolatingAncestralSampler,
    MaskedAncestralSampler,
    Sampler,
)
from dlmkit.schedules import LinearTimeGrid

# The goldens' sampling call: batch 2, length 16, generator seed 5 (the global
# generator was seeded with 0 before each sample).
BATCH, LENGTH, SEED, GLOBAL_SEED = 2, 16, 5, 0

# How the earlier implementation built each recorded sampler
# (generate_v0_5_0.py, sampler_candidates), in the new API; the keyword
# arguments of the call, when the sampler took an option that is now an
# argument of the call (fixed_first_token=3 is a one-token prefix prompt).
SAMPLERS: dict[str, Callable[[], Sampler]] = {
    "masked_reveal": lambda: MaskedAncestralSampler(LinearTimeGrid(8)),
    "mdlm_preset": lambda: MaskedAncestralSampler(
        LinearTimeGrid(8, t_end=1e-5), final_step="argmax"
    ),
    "masked_float64": lambda: MaskedAncestralSampler(
        LinearTimeGrid(8), sampling_dtype=torch.float64
    ),
    "confidence": lambda: ConfidenceUnmaskingSampler(5),
    "interpolating": lambda: InterpolatingAncestralSampler(
        LinearTimeGrid(8, t_end=0.0)
    ),
    "analytic_to_zero": lambda: AnalyticScoreSampler(LinearTimeGrid(8, t_end=0.0)),
    "sedd_preset": lambda: AnalyticScoreSampler(
        LinearTimeGrid(8, t_end=1e-5), final_step="denoise"
    ),
    "analytic_float64": lambda: AnalyticScoreSampler(
        LinearTimeGrid(8, t_end=1e-5), sampling_dtype="float64", final_step="denoise"
    ),
    "ancestral": lambda: GaussianAncestralSampler(LinearTimeGrid(8)),
    "ancestral_float64": lambda: GaussianAncestralSampler(
        LinearTimeGrid(8), float64_posterior=True
    ),
    "ode_euler": lambda: GaussianODESampler(LinearTimeGrid(8, t_end=0.0)),
    "ode_heun": lambda: GaussianODESampler(LinearTimeGrid(4, t_end=0.0), method="heun"),
    "elf_preset": lambda: ELFSampler(4, gamma=1.5, guidance_scale=3.0),
    "elf_deterministic": lambda: ELFSampler(3, gamma=0.0, guidance_scale=1.0),
}

# The published goldens' samplers: each preset's sampler at 4 steps.
PUBLISHED_SAMPLERS: dict[str, Callable[[], Sampler]] = {
    "mdlm-owt": lambda: MaskedAncestralSampler(
        LinearTimeGrid(4, t_end=1e-5), final_step="argmax"
    ),
    "sedd-small": lambda: AnalyticScoreSampler(
        LinearTimeGrid(4, t_end=1e-5), final_step="denoise"
    ),
    "sedd-noeos-owt": lambda: AnalyticScoreSampler(
        LinearTimeGrid(4, t_end=1e-5), final_step="denoise"
    ),
    "elf-b": lambda: ELFSampler(4, gamma=1.5, guidance_scale=3.0),
}


CALL_OPTIONS: dict[str, dict[str, Any]] = {
    "masked_float64": {"prompt_ids": torch.full((BATCH, 1), 3)},
}


@dataclass
class Run:
    """What one sampling call did: its output, the time of every model call,
    the generator's state afterwards and its next draws."""

    output: Any
    call_times: Tensor
    generator_state_sha256: str
    generator_next: Tensor
    calls: list[Any] = field(default_factory=list)


@contextmanager
def recording_predict(model: Any) -> Generator[list[Any]]:
    """Record the state of every ``model.predict`` call."""
    states: list[Any] = []
    original = model.predict

    def predict(state: Any) -> Any:
        states.append(state)
        return original(state)

    model.__dict__["predict"] = predict
    try:
        yield states
    finally:
        del model.__dict__["predict"]


def run(
    sample: Callable[..., Any],
    model: Any,
    *,
    seed: int = SEED,
    batch_size: int = BATCH,
    seq_len: int = LENGTH,
    **options: Any,
) -> Run:
    """Call ``sample(model, ...)`` as the goldens' generator did, recording."""
    generator = torch.Generator().manual_seed(seed)
    torch.manual_seed(GLOBAL_SEED)
    if "prompt_ids" not in options:
        options["batch_size"] = batch_size
    with recording_predict(model) as states:
        output = sample(model, seq_len=seq_len, generator=generator, **options)
    digest = hashlib.sha256(generator.get_state().numpy().tobytes()).hexdigest()
    following = torch.cat(
        [torch.rand(4, generator=generator), torch.randn(4, generator=generator)]
    )
    times = torch.stack([state.t.detach().clone() for state in states])
    return Run(output, times, digest, following, states)
