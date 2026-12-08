"""Math that only uniform-state diffusion uses.

The math shared with masked diffusion (the marginal, the posterior, the reverse
step) is in :mod:`dlmkit.functional.interpolating`. Import the
functions from the module that defines them.
"""

import torch
from torch import Tensor

from dlmkit._time_shapes import against, layout_of, read_times
from dlmkit._validation import check_vocab_size

__all__ = [
    "resample_tokens",
]


def resample_tokens(
    x0: Tensor,
    keep_prob: Tensor,
    vocab_size: int,
    *,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Keep each token with probability ``keep_prob``, else redraw it uniformly.

    A redrawn token is drawn from all ``vocab_size`` tokens, its own included,
    so it stays the same with probability ``1 / V``. Each position therefore
    follows the marginal ``q(x_t = j | x_0 = v) = keep_prob delta(j, v) + (1 -
    keep_prob) / V`` of uniform diffusion, independently of the others.

    Two draws are made, in this order, for every position whatever
    ``keep_prob`` is: one uniform number in ``[0, 1)`` (the token is kept when
    it is below ``keep_prob``, so ``keep_prob = 1`` keeps every token), then one
    token in ``[0, V)``. With a fixed seed and device the result is
    reproducible.

    Args:
        x0: Clean tokens, ``[B, L]`` long, in ``[0, V)`` (not checked).
        keep_prob: Probability of keeping a token, a tensor: a single value
            (one element, such as ``torch.tensor(0.5)``), one per row
            (``[B]``) or one per position (``[B, L]``), read by the
            time-shape rule (``docs/concepts/attention-structure.md``, "The
            shape of a time"); the draws are the same whatever the kind.
        vocab_size: Number of tokens ``V``, at least 2. Read with
            ``operator.index``.
        generator: Random number generator.

    Returns:
        Corrupted tokens ``x_t``, ``[B, L]`` long, on the device of ``x0``.

    Raises:
        TypeError: If ``vocab_size`` is a ``bool`` or not an integer, or
            ``keep_prob`` is not a tensor (a Python number included).
        ValueError: If ``vocab_size`` is below 2, or ``keep_prob`` has
            another shape.
    """
    size = check_vocab_size(vocab_size)
    _, read = read_times({"keep_prob": keep_prob}, *layout_of(x0))
    keep_prob = against(read["keep_prob"], x0)
    u = torch.rand(x0.shape, generator=generator, device=x0.device)
    noise = torch.randint(0, size, x0.shape, generator=generator, device=x0.device)
    keep = u < keep_prob
    return torch.where(keep, x0, noise)
