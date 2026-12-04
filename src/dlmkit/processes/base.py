"""The base class of generative processes."""

from abc import ABC, abstractmethod

import torch
from torch import Tensor, nn

from dlmkit.registry import Component
from dlmkit.types import CorruptionOutput


class GenerativeProcess(Component, nn.Module, ABC):
    """A forward (noising) process and the prior it converges to at ``t = 1``.

    The process fixes the space its states live in: tokens ``[B, L]`` for masked
    diffusion, continuous states ``[B, L, D]`` for Gaussian diffusion. What an
    objective or a sampler needs beyond these two methods (a schedule, a mask
    token) it declares as capability protocols (see :mod:`dlmkit.protocols`).

    Two attribute names carry a promise, and the model compares them with
    its network when it is assembled and when a component is replaced:

    - ``vocab_size``: the number of token ids, the size of the last dimension
      of a per-token output; ids are in ``[0, vocab_size)``, the mask token
      included. Must equal the network's ``vocab_size``.
    - ``mask_token_id``: the id of the mask token (``HasMaskingSchedule``).
      Must be in ``[0, vocab_size)`` of the network.

    A process that does not expose one of them is not compared on it. A
    process that uses one of these names for something else must rename it.
    The parameterization reads the process on every call, so it needs no copy
    of these settings.
    """

    @abstractmethod
    def corrupt(
        self,
        x0: Tensor,
        t: Tensor,
        *,
        attention_mask: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> CorruptionOutput:
        """Sample ``x_t ~ q(x_t | x_0)``.

        Args:
            x0: Clean states.
            t: Time, ``[B]``.
            attention_mask: ``[B, L]`` bool, True at valid positions. Invalid
                positions are left unchanged.
            generator: Random number generator.

        Returns:
            The corrupted state, carrying ``t`` and ``attention_mask``.
        """

    @abstractmethod
    def sample_prior(
        self,
        shape: tuple[int, ...],
        *,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Draw states of the given shape from the prior, the law of ``x_1``."""
