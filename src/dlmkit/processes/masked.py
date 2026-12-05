"""Masked (absorbing-state) diffusion, the forward process of MDLM."""

import operator

import torch
from torch import Tensor

from dlmkit._validation import check_attention_mask, check_time, check_vocab_size
from dlmkit.functional.masked import mask_tokens
from dlmkit.processes.base import GenerativeProcess
from dlmkit.registry import register
from dlmkit.schedules.interpolating import InterpolatingSchedule
from dlmkit.types import CorruptionOutput, DiffusionState


@register("masked")
class MaskedDiffusion(GenerativeProcess):
    """Replace each token by the mask token with probability ``1 - alpha(t)``.

    Satisfies ``HasMaskingSchedule``, and with a ``LogLinearInterpolatingSchedule``
    also ``HasInterpolatingMarginal``: its prior ``pi`` is the point mass on the
    mask token (:meth:`prior_log_probs`).

    Declares the capability ``"positionwise_time"``: ``corrupt`` also takes a
    time per position, ``[B, L]``, and corrupts each position at its own time.

    Args:
        schedule: Gives ``alpha(t)``, the probability that a token is unmasked.
        mask_token_id: Id of the mask token; the prior puts all mass on it.
            Any integer-like value (such as a NumPy integer) is stored as an
            ``int``.
    """

    capabilities = ("positionwise_time",)

    def __init__(self, schedule: InterpolatingSchedule, mask_token_id: int) -> None:
        super().__init__()
        self.schedule = schedule
        self.mask_token_id = operator.index(mask_token_id)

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
            x0: Clean tokens, ``[B, L]``; must not contain the mask token.
            t: Time, ``[B]``, or ``[B, L]``: one time per position, each
                position corrupted at its own time.
            attention_mask: ``[B, L]`` bool, True at valid positions. Invalid
                positions are left unchanged.
            generator: Random number generator.

        Returns:
            The corrupted state, carrying ``t`` and ``attention_mask``.

        Raises:
            TypeError: If ``attention_mask`` is not ``torch.bool``.
            ValueError: If ``t`` is neither ``[B]`` nor ``[B, L]``.
        """
        check_attention_mask(attention_mask)
        check_time(t, x0)
        xt = mask_tokens(
            x0, self.schedule.alpha(t), self.mask_token_id, generator=generator
        )
        if attention_mask is not None:
            xt = torch.where(attention_mask, xt, x0)
        return CorruptionOutput(
            state=DiffusionState(x=xt, t=t, attention_mask=attention_mask)
        )

    def sample_prior(
        self,
        shape: tuple[int, ...],
        *,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """All-mask tokens of the given ``[B, L]`` shape; the prior is a point mass.

        ``generator`` is accepted for a uniform interface and is not used.
        """
        return torch.full(shape, self.mask_token_id, dtype=torch.long, device=device)

    def prior_log_probs(
        self, vocab_size: int, *, dtype: torch.dtype, device: torch.device
    ) -> Tensor:
        """``log pi`` of the prior, the point mass on the mask token.

        Computed on each call (it is neither a buffer nor a parameter, so the
        state dict is unchanged) and not used by ``corrupt`` or
        ``sample_prior``.

        Args:
            vocab_size: Number of states ``V``, the size of the denoiser's
                output, mask token included. Read with ``operator.index``.
            dtype: ``torch.float32`` or ``torch.float64``.
            device: Device of the result.

        Returns:
            ``[V]``: exactly ``0`` at ``mask_token_id`` and ``-inf`` elsewhere.

        Raises:
            TypeError: If ``vocab_size`` is a ``bool`` or not an integer.
            ValueError: If ``vocab_size`` is below 2, ``mask_token_id`` is not
                in ``[0, vocab_size)``, or ``dtype`` is neither float32 nor
                float64.
        """
        size = check_vocab_size(vocab_size)
        if dtype not in (torch.float32, torch.float64):
            raise ValueError(
                f"dtype must be torch.float32 or torch.float64, got {dtype}"
            )
        if not 0 <= self.mask_token_id < size:
            raise ValueError(
                f"mask_token_id {self.mask_token_id} is outside [0, {size}) "
                f"given by vocab_size"
            )
        log_pi = torch.full((size,), -torch.inf, dtype=dtype, device=device)
        log_pi[self.mask_token_id] = 0.0
        return log_pi
