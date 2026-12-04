"""A Monte Carlo upper bound on the negative log-likelihood of masked diffusion."""

import math
from dataclasses import dataclass
from typing import Protocol, cast

import torch
from torch import Tensor

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.masked import masked_nll
from dlmkit.processes.base import GenerativeProcess
from dlmkit.protocols import HasMaskingSchedule, satisfies, unsatisfied
from dlmkit.types import DiffusionState, Prediction


class _BoundModel(Protocol):
    @property
    def process(self) -> object: ...

    @property
    def parameterization(self) -> object: ...

    @property
    def representation(self) -> object | None: ...

    def predict(self, state: DiffusionState) -> Prediction: ...


@dataclass(frozen=True)
class LikelihoodBound:
    """What :func:`masked_diffusion_nelbo` returns.

    Attributes:
        nelbo: The estimate of the negative evidence lower bound, in nats per
            valid token: an upper bound on the model's negative
            log-likelihood per token, in expectation.
        standard_error: The standard error of ``nelbo`` over the Monte Carlo
            samples (the sample standard deviation of ``samples`` over the
            square root of their number; ``nan`` for one sample).
        samples: ``[K]`` float64, the estimate of each of the ``K`` Monte
            Carlo samples (one time per sequence each), in nats per token.
        per_sequence: ``[B]`` float64, each sequence's estimate over the
            ``K`` samples, in nats per valid token of the sequence.
        num_tokens: The number of valid tokens of the batch.
    """

    nelbo: float
    standard_error: float
    samples: Tensor
    per_sequence: Tensor
    num_tokens: int

    @property
    def bits_per_token(self) -> float:
        """``nelbo / ln 2``."""
        return self.nelbo / math.log(2)

    @property
    def perplexity_bound(self) -> float:
        """``exp(nelbo)``: an upper bound on the perplexity, in expectation."""
        return math.exp(self.nelbo)

    def to_dict(self) -> dict[str, float | int]:
        """The scalars, for an evaluation record."""
        return {
            "nelbo": self.nelbo,
            "nelbo_standard_error": self.standard_error,
            "bits_per_token": self.bits_per_token,
            "perplexity_bound": self.perplexity_bound,
            "num_samples": int(self.samples.numel()),
            "num_tokens": self.num_tokens,
        }


def check_masked_bound(model: object) -> HasMaskingSchedule:
    """Check that :func:`masked_diffusion_nelbo` applies to ``model``.

    It applies to a model whose process is absorbing (masked) diffusion
    (``HasMaskingSchedule``) with ``alpha(1) = 0``, without a representation,
    and whose parameterization provides ``log_probs``: the MDLM presets once
    their schedule reaches ``alpha(1) = 0``, and the LLaDA and Dream presets.
    It does not apply to uniform or Gaussian diffusion, to ELF, nor to a
    parameterization that gives only a log-score (SEDD): their bounds have
    other terms, which are not implemented.

    Returns:
        The process.

    Raises:
        IncompatibleComponentsError: With the reason, when it does not apply.
    """
    process = getattr(model, "process", None)
    if not satisfies(process, HasMaskingSchedule):
        missing = "; ".join(unsatisfied(process, HasMaskingSchedule))
        raise IncompatibleComponentsError(
            "the masked-diffusion likelihood bound needs an absorbing (masked) "
            f"process: {type(process).__name__} lacks HasMaskingSchedule ({missing})"
        )
    if getattr(model, "representation", None) is not None:
        raise IncompatibleComponentsError(
            "the masked-diffusion likelihood bound is for models of tokens, "
            "without a representation"
        )
    parameterization = getattr(model, "parameterization", None)
    if "log_probs" not in tuple(getattr(parameterization, "provides", ())):
        raise IncompatibleComponentsError(
            f"the parameterization {type(parameterization).__name__} does not "
            "provide log_probs, which the masked-diffusion likelihood bound reads"
        )
    end = process.schedule.alpha(torch.ones(1, dtype=torch.float64))
    if float(end.item()) != 0.0:
        raise IncompatibleComponentsError(
            f"the schedule has alpha(1) = {float(end.item())!r}, not 0: with the "
            "all-mask prior, the prior term of the bound is then infinite. A "
            "network that does not read the time can be evaluated under a "
            "schedule with alpha(1) = 0, such as LogLinearInterpolatingSchedule"
            "(eps=0.0), by swapping the process"
        )
    return process


def masked_diffusion_nelbo(
    model: object,
    input_ids: Tensor,
    attention_mask: Tensor | None = None,
    *,
    num_samples: int,
    generator: torch.Generator,
) -> LikelihoodBound:
    """Estimate the negative evidence lower bound of masked diffusion.

    For absorbing diffusion with ``alpha(0) = 1`` and ``alpha(1) = 0``, the
    continuous-time bound on ``-log p(x_0)`` (MDLM, Sahoo et al., 2024; MD4,
    Shi et al., 2024; ``docs/discrete-diffusion.md``, 6.5 and 6.7) is

        NELBO(x_0) = int_0^1 -alpha'(t) / (1 - alpha(t))
                     E_{x_t ~ q(x_t | x_0)} [ sum_{masked i} -log p(x_0^i | x_t) ] dt,

    with no prior term (every token is masked at ``t = 1``). It is estimated
    by Monte Carlo: in each of ``num_samples`` samples, one time per
    sequence, ``t = 1 - u`` with ``u ~ U[0, 1)`` (so ``t`` in ``(0, 1]``),
    the sequence is masked with the model's process and the integrand is
    evaluated with ``model.predict`` (the same weighting as
    ``MDLMObjective``). Each sample's estimate is the sum over the batch
    divided by the number of valid tokens; ``nelbo`` is their mean, and its
    standard error is their standard deviation over ``sqrt(num_samples)``.
    The estimate is unbiased for the bound averaged over the batch's tokens;
    its variance is large when a token is masked at a small ``t`` (the weight
    is ``1 / t`` for ``alpha(t) = 1 - t``), which ``standard_error`` reports.

    The bound holds for any prediction of ``log_probs``: one that puts
    probability on the mask token gives a larger (looser) value. All random
    numbers come from ``generator``, in this order for each sample: the times,
    then the masking. The model is put in eval mode (and back afterwards),
    without gradients.

    Args:
        model: A model that :func:`check_masked_bound` accepts.
        input_ids: Clean tokens ``[B, L]``.
        attention_mask: ``[B, L]``, True (or 1) at valid positions.
        num_samples: The number of Monte Carlo samples, at least 1.
        generator: The generator of every random number, on the device of
            ``input_ids``.

    Raises:
        IncompatibleComponentsError: If the bound does not apply to the model.
        ValueError: For a ``num_samples`` below 1, a batch without a valid
            token, a valid position holding the mask token, or a generator on
            another device.
    """
    process = check_masked_bound(model)
    if isinstance(num_samples, bool) or not isinstance(num_samples, int):
        raise TypeError(f"num_samples must be an integer, got {num_samples!r}")
    if num_samples < 1:
        raise ValueError(f"num_samples must be at least 1, got {num_samples}")
    if input_ids.dim() != 2:
        raise ValueError(f"input_ids must be [B, L], got {tuple(input_ids.shape)}")
    if generator.device.type != input_ids.device.type:
        raise ValueError(
            f"the generator is on {generator.device}, the tokens on {input_ids.device}"
        )
    mask = (
        torch.ones_like(input_ids, dtype=torch.bool)
        if attention_mask is None
        else attention_mask.to(torch.bool)
    )
    if mask.shape != input_ids.shape:
        raise ValueError("attention_mask must have the shape of input_ids")
    tokens_per_sequence = mask.sum(dim=1)
    num_tokens = int(tokens_per_sequence.sum())
    if num_tokens == 0:
        raise ValueError("the batch has no valid token")
    if bool((mask & (input_ids == process.mask_token_id)).any()):
        raise ValueError("input_ids holds the mask token at a valid position")
    bound_model = cast(_BoundModel, model)
    schedule = process.schedule
    corrupt = cast(GenerativeProcess, process).corrupt
    batch = input_ids.shape[0]
    values = torch.empty(num_samples, batch, dtype=torch.float64)
    modules = [] if not isinstance(model, torch.nn.Module) else list(model.modules())
    modes = [(module, module.training) for module in modules]
    try:
        for module, _ in modes:
            module.train(False)
        with torch.no_grad():
            for k in range(num_samples):
                u = torch.rand(batch, device=input_ids.device, generator=generator)
                t = 1 - u
                corrupted = corrupt(
                    input_ids, t, attention_mask=mask, generator=generator
                ).state
                log_probs = bound_model.predict(corrupted).log_probs
                if log_probs is None:
                    raise IncompatibleComponentsError("the prediction has no log_probs")
                one_minus = getattr(schedule, "one_minus_alpha", None)
                denominator = (
                    one_minus(t) if callable(one_minus) else 1 - schedule.alpha(t)
                )
                weight = -schedule.alpha_prime(t) / denominator
                nll = masked_nll(
                    log_probs, input_ids, corrupted.x, process.mask_token_id, mask
                )
                values[k] = (weight * nll).to(device="cpu", dtype=torch.float64)
    finally:
        for module, training in modes:
            module.train(training)
    samples = values.sum(dim=1) / num_tokens
    per_sequence = values.mean(dim=0) / tokens_per_sequence.to(
        device="cpu", dtype=torch.float64
    )
    error = (
        float(samples.std().item()) / math.sqrt(num_samples)
        if num_samples > 1
        else math.nan
    )
    return LikelihoodBound(
        nelbo=float(samples.mean().item()),
        standard_error=error,
        samples=samples,
        per_sequence=per_sequence,
        num_tokens=num_tokens,
    )
