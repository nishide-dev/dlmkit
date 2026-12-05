"""Uniform-state diffusion: tokens are redrawn uniformly from the vocabulary."""

import math

import torch
from torch import Tensor

from dlmkit._validation import check_attention_mask, check_time, check_vocab_size
from dlmkit.functional.uniform import resample_tokens
from dlmkit.processes.base import GenerativeProcess
from dlmkit.registry import register
from dlmkit.schedules.interpolating import InterpolatingSchedule
from dlmkit.types import CorruptionOutput, DiffusionState


@register("uniform")
class UniformDiffusion(GenerativeProcess):
    """Redraw each token uniformly with probability ``1 - alpha(t)``.

    The marginal is ``q(x_t = j | x_0 = v) = alpha_t delta(j, v) + (1 -
    alpha_t) / V``: with probability ``alpha_t = schedule.alpha(t)`` the token
    is kept, otherwise it is drawn anew from all ``V`` tokens, its own
    included. A token can therefore come back unchanged after a redraw, and
    every position, changed or not, may be corrupted.

    There is no mask token: the process has no ``mask_token_id``, so it does
    not satisfy ``HasMaskingSchedule``, and the MDLM objective, the two masked
    samplers and ``SUBSParameterization`` reject it. With a
    ``LogLinearInterpolatingSchedule`` it satisfies ``HasInterpolatingMarginal``, the
    capability of the discrete diffusion family; its prior ``pi`` is
    uniform (:meth:`prior_log_probs`). Any other ``InterpolatingSchedule`` is
    accepted, since the process is correct with it, but the family's
    components then reject the process.

    ``sample_prior`` draws from ``pi``, which is the law of ``x_1`` only when
    ``alpha(1) = 0`` (``LogLinearInterpolatingSchedule(eps=0)``); with ``eps > 0``
    the two differ by at most ``eps`` in total variation per position.

    Declares the capability ``"positionwise_time"``: ``corrupt`` also takes a
    time per position, ``[B, L]``, and corrupts each position at its own time.

    Args:
        schedule: Gives ``alpha(t)``, the probability of keeping ``x_0``.
        vocab_size: Number of tokens ``V``, at least 2. The process holds it
            because ``sample_prior`` needs it before any prediction; the
            model checks that it equals the network's ``vocab_size``.
            Without a mask token it is the size of the data's vocabulary (27
            for text8). Any integer-like value is stored as an ``int``.

    Raises:
        TypeError: If ``schedule`` is not an ``InterpolatingSchedule``, or
            ``vocab_size`` is a ``bool`` or not an integer.
        ValueError: If ``vocab_size`` is below 2.
    """

    capabilities = ("positionwise_time",)

    def __init__(self, schedule: InterpolatingSchedule, vocab_size: int) -> None:
        super().__init__()
        if not isinstance(schedule, InterpolatingSchedule):
            raise TypeError(
                "schedule must be an InterpolatingSchedule, got "
                f"{type(schedule).__name__}"
            )
        self.vocab_size = check_vocab_size(vocab_size)
        self.schedule = schedule

    def corrupt(
        self,
        x0: Tensor,
        t: Tensor,
        *,
        attention_mask: Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> CorruptionOutput:
        """Sample ``x_t ~ q(x_t | x_0)``.

        Draws with :func:`dlmkit.functional.uniform.resample_tokens`.

        Args:
            x0: Clean tokens, ``[B, L]``, in ``[0, vocab_size)``.
            t: Time, ``[B]``, or ``[B, L]``: one time per position, each
                position corrupted at its own time.
            attention_mask: ``[B, L]`` bool, True at valid positions. Invalid
                positions are left unchanged; they consume the same random
                numbers as valid ones, so valid positions get the same draws as
                without a mask.
            generator: Random number generator.

        Returns:
            The corrupted state, carrying ``t`` and ``attention_mask``.

        Raises:
            TypeError: If ``attention_mask`` is not ``torch.bool``.
            ValueError: If ``t`` is neither ``[B]`` nor ``[B, L]``.
        """
        check_attention_mask(attention_mask)
        check_time(t, x0)
        xt = resample_tokens(
            x0, self.schedule.alpha(t), self.vocab_size, generator=generator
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
        """Tokens of the given ``[B, L]`` shape drawn uniformly from ``[0, V)``.

        Long, on ``device``, drawn with ``generator``: with a fixed seed and
        device the draw is reproducible.
        """
        return torch.randint(
            0, self.vocab_size, shape, generator=generator, device=device
        )

    def prior_log_probs(
        self, vocab_size: int, *, dtype: torch.dtype, device: torch.device
    ) -> Tensor:
        """``log pi`` of the prior, uniform over the ``V`` tokens.

        Computed on each call (it is neither a buffer nor a parameter, so the
        state dict is unchanged) and not used by ``corrupt`` or
        ``sample_prior``.

        Args:
            vocab_size: Number of states ``V``, the size of the denoiser's
                output; must equal the process's ``vocab_size``. Read with
                ``operator.index``.
            dtype: ``torch.float32`` or ``torch.float64``.
            device: Device of the result.

        Returns:
            ``[V]``, every entry ``-log V`` (``math.log(V)`` computed as a
            Python float and rounded to ``dtype``).

        Raises:
            TypeError: If ``vocab_size`` is a ``bool`` or not an integer.
            ValueError: If ``vocab_size`` is below 2 or differs from the
                process's, or ``dtype`` is neither float32 nor float64.
        """
        size = check_vocab_size(vocab_size)
        if dtype not in (torch.float32, torch.float64):
            raise ValueError(
                f"dtype must be torch.float32 or torch.float64, got {dtype}"
            )
        if size != self.vocab_size:
            raise ValueError(
                f"vocab_size {size} differs from the vocab_size {self.vocab_size} "
                f"of {type(self).__name__}"
            )
        return torch.full((size,), -math.log(size), dtype=dtype, device=device)
