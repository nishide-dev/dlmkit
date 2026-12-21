"""The entropy-bounded acceptance of a denoising step, and the other steps of
DiffusionGemma's generation routine that come with it: the linear
temperature schedule, the entropy of the processed logits and the stability
and confidence stopping rule.

The acceptance is the public :func:`entropy_bound_accept`; the other
functions are used by :class:`dlmkit.samplers.DiffusionGemmaSampler`. Their
order of operations and dtypes follow transformers' implementation of the
routine, so that the sampler's tokens are that routine's for the same
logits and random draws.

References: Ben-Hamu et al. (2025), "Accelerated Sampling from Masked
Diffusion Models via Entropy Bounded Unmasking" (arXiv:2505.24857), the
acceptance rule; the DiffusionGemma paper (arXiv:2608.00146), Algorithm 1.
"""

import math

import torch
from torch import Tensor


def entropy_bound_accept(entropy: Tensor, bound: float) -> Tensor:
    """The positions a denoising step accepts under the entropy bound.

    For each row, order the positions by increasing entropy, ``e_(1) <=
    e_(2) <= ...``, and accept the first ``k`` of them for the largest ``k``
    with

    ``sum_{i <= k} e_(i) - max_{i <= k} e_(i) = sum_{i < k} e_(i) <= bound``.

    The left side bounds the joint mutual information of the accepted
    tokens, so they are approximately independent given the rest. The first
    position in the order is always accepted. Ties are ordered by
    ``torch.sort`` without a stable order, as the publisher's routine orders
    them (the paper orders them by position); which of several tied
    positions are accepted is therefore that sort's, on the entropies'
    device. The sum is a cumulative sum in the entropies' dtype.

    Args:
        entropy: ``[B, L]`` floating-point entropies (in nats), one per
            position.
        bound: The bound, finite and positive.

    Returns:
        ``[B, L]`` bool, True at the accepted positions.

    Raises:
        TypeError: If ``entropy`` is not a floating-point tensor or ``bound``
            is not a real number.
        ValueError: If ``entropy`` is not ``[B, L]`` or ``bound`` is not
            finite and positive.
    """
    if not isinstance(entropy, Tensor) or not entropy.is_floating_point():
        raise TypeError("entropy must be a floating-point tensor")
    if entropy.dim() != 2:
        raise ValueError(f"entropy must be [B, L], got shape {tuple(entropy.shape)}")
    if isinstance(bound, bool) or not isinstance(bound, int | float):
        raise TypeError(f"bound must be a real number, got {bound!r}")
    if not (math.isfinite(bound) and bound > 0):
        raise ValueError(f"bound must be finite and positive, got {bound!r}")
    # Not stable on purpose: the publisher's order of tied entropies.
    ordered, order = torch.sort(entropy, dim=-1, descending=False)
    # The ordered values are their own running maximum.
    accepted = torch.cumsum(ordered, dim=-1) - ordered <= bound
    return torch.scatter(torch.zeros_like(accepted), -1, order, accepted)


def linear_temperature(
    step: int, num_steps: int, t_min: float, t_max: float, device: torch.device
) -> Tensor:
    """The temperature of the step that has ``step`` steps left (``num_steps``
    down to 1): ``t_min + (t_max - t_min) * step / num_steps``, a float32
    0-dimensional tensor on ``device``.

    It is computed as the publisher's routine computes it, from an int32
    step (``step / num_steps`` in float32, then the scale and the offset in
    float32), so that the logits divided by it are that routine's bit for
    bit.
    """
    remaining = torch.tensor(step, dtype=torch.int32, device=device)
    return t_min + (t_max - t_min) * (remaining / num_steps)


def token_entropy(logits: Tensor) -> Tensor:
    """``[B, L]``: the entropy (in nats) of the softmax of ``logits`` ``[B, L,
    V]`` at each position, as ``torch.distributions.Categorical`` computes it
    (the publisher's routine does), in the logits' dtype."""
    return torch.distributions.Categorical(logits=logits).entropy()


def stable_and_confident(
    argmax: Tensor,
    entropy: Tensor,
    history: Tensor | None,
    stability_threshold: int,
    confidence_threshold: float,
) -> tuple[Tensor, Tensor | None]:
    """Whether each row's denoising stops: it is stable and confident.

    - Stable: the argmax canvas ``argmax`` ``[B, L]`` equals the argmax
      canvas of each of the previous ``stability_threshold`` steps, which
      ``history`` ``[S, B, L]`` holds (``None`` before the first step of a
      canvas, when nothing is stable; it starts as ``-1``, which no token
      equals). With ``stability_threshold`` 0 every row is stable.
    - Confident: the mean over the positions of ``entropy`` ``[B, L]`` (the
      entropy of the processed logits) is below ``confidence_threshold``
      (strictly, as the publisher's routine compares; the paper's Algorithm
      1 has ``<=``).

    Returns:
        ``([B] bool, history)``: the rows that stop and the history to pass
        to the next step (the oldest step dropped and ``argmax`` appended;
        ``None`` for ``stability_threshold`` 0).
    """
    if stability_threshold == 0:
        stable = torch.ones(argmax.shape[0], dtype=torch.bool, device=argmax.device)
    else:
        if history is None:
            history = torch.full(
                (stability_threshold, *argmax.shape),
                -1,
                dtype=argmax.dtype,
                device=argmax.device,
            )
        stable = (history == argmax[None]).all(dim=-1).all(dim=0)
        history = torch.roll(history, shifts=-1, dims=0)
        history[-1] = argmax
    confident = entropy.mean(dim=-1) < confidence_threshold
    return stable & confident, history
