"""Functions of diffusion time: noise schedules, and the distributions of time.

- Noise schedules: how corruption strength depends on time (``alpha(t)`` of
  the discrete family; ``alpha(t)`` and ``sigma(t)`` of Gaussian diffusion).
- Time samplers: the distribution of ``t`` an objective trains on.
- Time grids: the decreasing times a sampler steps through at inference.

Time runs over ``[0, 1]``: ``t = 0`` is data and ``t = 1`` is noise.
"""

from dlmkit.schedules.gaussian import (
    CosineGaussianSchedule,
    DifferentiableGaussianSchedule,
    GaussianSchedule,
    LinearGaussianSchedule,
)
from dlmkit.schedules.interpolating import (
    InterpolatingSchedule,
    LogLinearInterpolatingSchedule,
)
from dlmkit.schedules.time_grids import LinearTimeGrid, TimeGrid
from dlmkit.schedules.time_samplers import (
    ClippedUniformTimeSampler,
    DiscreteTimeSampler,
    LogitNormalMixtureTimeSampler,
    LogitNormalTimeSampler,
    TimeSampler,
    UniformTimeSampler,
)

__all__ = [
    "ClippedUniformTimeSampler",
    "CosineGaussianSchedule",
    "DifferentiableGaussianSchedule",
    "DiscreteTimeSampler",
    "GaussianSchedule",
    "InterpolatingSchedule",
    "LinearGaussianSchedule",
    "LinearTimeGrid",
    "LogLinearInterpolatingSchedule",
    "LogitNormalMixtureTimeSampler",
    "LogitNormalTimeSampler",
    "TimeGrid",
    "TimeSampler",
    "UniformTimeSampler",
]
