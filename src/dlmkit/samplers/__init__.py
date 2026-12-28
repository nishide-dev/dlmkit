"""Samplers that own their loop, the one-step protocol and a generic loop.

A sampler stays outside the model: it takes the model and binds it to a
method (the one given, or the default that the model's class declares), calls
only ``predict`` of the bound model and draws every random number from the
generator it is given. Every sampler has the same call
(``sampler.sample(model, method=method, batch_size=..., seq_len=...,
generator=...)``, or a prompt instead of the batch size) and returns a
:class:`SamplerOutput`. Each built-in sampler but
:class:`NemotronDiffusionSampler`, :class:`DiffusionGemmaSampler`,
:class:`FLUNGBlockSampler` and :class:`NemotronSigmaSampler` also has a step
form (``sampler.scheduler(model, method=method)``), an object of the one-step
protocol :class:`StepScheduler` that the generic loop :class:`StepSampler`
drives to the same result, bit for bit. A model that is already bound, or one
made by hand, goes to ``sample_bound`` and ``scheduler_bound``, the entries for
extensions.
"""

from dlmkit.samplers.base import (
    Canvas,
    Sampler,
    SamplerOutput,
    SamplingModel,
    sampling_mode,
)
from dlmkit.samplers.block_diffusion import (
    BlockDiffusionSampler,
    BlockDiffusionScheduler,
)
from dlmkit.samplers.diffusion_gemma import DiffusionGemmaSampler
from dlmkit.samplers.dream import DreamSampler, DreamScheduler
from dlmkit.samplers.elf import ELFSampler, ELFScheduler
from dlmkit.samplers.flung import FLUNGSampler, FLUNGScheduler
from dlmkit.samplers.flung_block import FLUNGBlockSampler
from dlmkit.samplers.gaussian import (
    GaussianAncestralSampler,
    GaussianAncestralScheduler,
    GaussianODESampler,
    GaussianODEScheduler,
)
from dlmkit.samplers.interpolating import (
    AnalyticScoreSampler,
    AnalyticScoreScheduler,
    InterpolatingAncestralSampler,
    InterpolatingAncestralScheduler,
)
from dlmkit.samplers.llada import LLaDASampler, LLaDAScheduler
from dlmkit.samplers.masked import (
    ConfidenceUnmaskingSampler,
    ConfidenceUnmaskingScheduler,
    MaskedAncestralSampler,
    MaskedAncestralScheduler,
)
from dlmkit.samplers.nemotron_diffusion import NemotronDiffusionSampler
from dlmkit.samplers.nemotron_sigma import NemotronSigmaSampler
from dlmkit.samplers.remdm import ReMDMSampler, ReMDMScheduler
from dlmkit.samplers.steps import StepOutput, StepSampler, StepScheduler

__all__ = [
    "AnalyticScoreSampler",
    "AnalyticScoreScheduler",
    "BlockDiffusionSampler",
    "BlockDiffusionScheduler",
    "Canvas",
    "ConfidenceUnmaskingSampler",
    "ConfidenceUnmaskingScheduler",
    "DiffusionGemmaSampler",
    "DreamSampler",
    "DreamScheduler",
    "ELFSampler",
    "ELFScheduler",
    "FLUNGBlockSampler",
    "FLUNGSampler",
    "FLUNGScheduler",
    "GaussianAncestralSampler",
    "GaussianAncestralScheduler",
    "GaussianODESampler",
    "GaussianODEScheduler",
    "InterpolatingAncestralSampler",
    "InterpolatingAncestralScheduler",
    "LLaDASampler",
    "LLaDAScheduler",
    "MaskedAncestralSampler",
    "MaskedAncestralScheduler",
    "NemotronDiffusionSampler",
    "NemotronSigmaSampler",
    "ReMDMSampler",
    "ReMDMScheduler",
    "Sampler",
    "SamplerOutput",
    "SamplingModel",
    "StepOutput",
    "StepSampler",
    "StepScheduler",
    "sampling_mode",
]
