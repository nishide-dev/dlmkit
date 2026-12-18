"""The plug-in parameterization: UDLM's and Duo's reading of the network's output."""

from typing import cast

import torch
from torch import Tensor

from dlmkit._family import check_prior_log_probs
from dlmkit._time_shapes import PER_ROW_KINDS, layout_of, read_times
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.uniform import plug_in_log_probs, plug_in_log_score
from dlmkit.parameterizations.base import Parameterization
from dlmkit.processes.base import GenerativeProcess
from dlmkit.protocols import HasInterpolatingMarginal, HasMaskingSchedule, satisfies
from dlmkit.registry import register
from dlmkit.types import DiffusionState, Prediction


def _absorbing_refusal(consumer: str, process: object) -> IncompatibleComponentsError:
    """The error for :class:`PlugInParameterization` with an absorbing
    process, raised by ``consumer`` (private to the library)."""
    return IncompatibleComponentsError(
        f"{consumer}: PlugInParameterization reads the network's output under "
        "the marginal of uniform diffusion, but "
        f"{type(process).__name__} is an absorbing process (it satisfies "
        "HasMaskingSchedule, so its prior is the point mass on the mask token); "
        "use it with a uniform process"
    )


@register("plug_in")
class PlugInParameterization(Parameterization):
    """Read the output as the ``x_theta`` of UDLM and Duo, and predict the
    reweighted distribution ``p^B`` and the plug-in score.

    The output ``l`` (``[B, L, V]``) is read as ``x_theta = softmax(l)`` over
    the whole vocabulary, the prediction that UDLM (Schiff et al.,
    arXiv:2412.10193v3) and Duo (Sahoo et al., arXiv:2506.10892v3) substitute
    for the clean data in the posterior of uniform diffusion (UDLM eq. 15,
    Duo eq. 5). It provides:

    - ``log_probs``: ``log p^B``, the prediction reweighted by the marginal
      at ``x_t``, ``p^B(v) ∝ x_theta(v) q(x_t | v)``
      (:func:`dlmkit.functional.uniform.plug_in_log_probs`). This is not the
      network's softmax. The posterior mixture of ``p^B`` is the plug-in step
      of the two papers, so the components that read ``log_probs``
      (``InterpolatingAncestralSampler``, ``D3PMObjective``,
      ``DiscreteTimeLikelihoodBound``) follow it (``docs/discrete-diffusion.md``,
      3.7). When ``x_theta`` is the posterior of the token given the other
      positions, ``q(x_0^i | x_t^{-i})``, ``p^B`` is its posterior given every
      position, ``q(x_0^i | x_t)``.
    - ``log_score``: ``log xbar_y - log xbar_{x_t}`` with ``xbar = V alpha_t
      x_theta + 1 - alpha_t``
      (:func:`dlmkit.functional.uniform.plug_in_log_score`). With it,
      ``ScoreEntropyObjective(score_from="log_score")`` computes UDLM's
      continuous-time integrand (eq. 18) and ``ScoreEntropyLikelihoodBound``
      that integral plus the prior term (``docs/discrete-diffusion.md``, 6.12).
    - ``logits``: the output as given, in its dtype.

    ``log_probs`` and ``log_score`` are float32, also for half-precision
    outputs and under autocast: the output is cast to float32 before its
    log-softmax, as :class:`SoftmaxParameterization` and
    :class:`LogScoreParameterization` do. ``alpha_t`` and ``1 - alpha_t`` are
    computed in float64 from ``schedule.alpha`` and
    ``schedule.one_minus_alpha`` at the state's time, and their logarithms
    taken in float64 before they meet the float32 prediction. The time is a
    single value or one per row (a time per position raises ``ValueError``);
    a time where the computed ``1 - alpha_t`` is 0 (``t = 0``) raises
    ``ValueError``. Ignored positions get ``0`` at ``x_t`` and ``-inf``
    elsewhere in both fields, the filler of
    :func:`~dlmkit.functional.interpolating.log_score_from_x0`, with no
    gradient to the output, whatever the output holds there (NaN and
    infinite values included; ``logits`` is the output as given).

    Uniform diffusion only. An absorbing process (one that satisfies
    ``HasMaskingSchedule``) is refused with ``IncompatibleComponentsError``
    when a model is assembled with it or a component is replaced (every
    objective's check), when a sampler starts (every sampler's check), and
    when a prediction is made. The first three apply to subclasses too (the
    rule tests ``isinstance``); the last is in ``forward``, which a subclass
    that overrides it replaces. Each prediction also checks that the process's
    prior over the output's ``V`` tokens is uniform (``ValueError``
    otherwise, such as for an output of another vocabulary size).

    Declares ``provides = ("log_probs", "log_score", "logits")``, ``requires =
    (HasInterpolatingMarginal,)`` and ``guarantees = ("positionwise",)`` (each
    position from its own output, token and time). It has no parameters, so
    the state dict is empty.
    """

    provides = ("log_probs", "log_score", "logits")
    requires = (HasInterpolatingMarginal,)
    guarantees = ("positionwise",)

    def forward(
        self, raw: Tensor, state: DiffusionState, *, process: GenerativeProcess
    ) -> Prediction:
        """Map the output ``[B, L, V]`` for tokens ``state.x`` to ``log p^B``,
        the plug-in log-score and the output itself.

        Raises:
            IncompatibleComponentsError: For an absorbing process.
            ValueError: For a time per position, a time where ``1 - alpha_t``
                is 0, a prior that is not uniform over ``V`` tokens, or an
                output that breaks the rules of the pure functions.
        """
        if satisfies(process, HasMaskingSchedule):
            raise _absorbing_refusal(type(self).__name__, process)
        # `requires` guarantees the protocol; the cast is for the type checker.
        marginal = cast(HasInterpolatingMarginal, process)
        xt = state.x
        size = raw.shape[-1]
        log_pi = marginal.prior_log_probs(size, dtype=torch.float64, device=raw.device)
        check_prior_log_probs(
            self, process=process, log_pi=log_pi, vocab_size=size, dtype=torch.float64
        )
        _, read = read_times(
            {"t": state.t},
            *layout_of(xt),
            accept=PER_ROW_KINDS,
            function=type(self).__name__,
        )
        t64 = read["t"].double()
        alpha = marginal.schedule.alpha(t64)
        one_minus_alpha = marginal.schedule.one_minus_alpha(t64)
        with torch.autocast(device_type=raw.device.type, enabled=False):
            mask = state.attention_mask
            output = raw.float()
            if mask is not None:
                # A finite stand-in at ignored positions before the
                # log-softmax: their fields are the filler, and an output
                # there that is NaN, infinite or all -inf must not reach the
                # gradient.
                output = torch.where(mask[..., None], output, 0.0)
            log_p = output.log_softmax(dim=-1)
            return Prediction(
                log_probs=plug_in_log_probs(log_p, xt, alpha, one_minus_alpha, mask),
                log_score=plug_in_log_score(log_p, xt, alpha, one_minus_alpha, mask),
                logits=raw,
            )
