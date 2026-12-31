"""Log-probability estimates of masked diffusion for reward-based training.

A masked-diffusion model has no tractable log-probability of a response. The
published methods estimate one from a few corrupted copies of it, the
*views*, and evaluate the current, the old and the reference policy on the
same views:

- :class:`MaskedView`: one corrupted copy, with the weight of each position.
- :func:`full_mask_views` (d1, wd1) and :func:`coupled_views` (coupled-GRPO):
  draw the views.
- :func:`response_log_probs`: the estimate per token under a bound model,
  differentiable in the model's parameters.

The advantages and the losses are in :mod:`dlmkit.functional.policy`. There
is no trainer here.
"""

from dlmkit.rl._views import (
    MaskedView,
    coupled_views,
    full_mask_views,
    response_log_probs,
)

__all__ = [
    "MaskedView",
    "coupled_views",
    "full_mask_views",
    "response_log_probs",
]
