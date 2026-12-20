"""The cross-entropy objective of a flow over embeddings (FLUNG: Abdessaied et
al., 2026, "Towards Training Your Language Flow Model from Scratch")."""

import math
from typing import SupportsFloat, cast

import torch
from torch import Tensor

from dlmkit.functional.gaussian import expected_embedding
from dlmkit.objectives.base import DenoisingModel, Objective, reject_target_mask
from dlmkit.protocols import HasGaussianSchedule, HasTokenEncoding
from dlmkit.registry import register
from dlmkit.schedules.time_samplers import TimeSampler, UniformTimeSampler
from dlmkit.types import DiffusionState, LossOutput


@register("gaussian_cross_entropy")
class GaussianCrossEntropyObjective(Objective):
    """The cross-entropy of the clean tokens at every time on the Gaussian path.

    For each sequence, draws ``t`` from ``time_sampler``, embeds the tokens
    with ``model.representation`` (``x_0 = encode(input_ids)``), corrupts them
    with the model's process and reads the log-probabilities of the clean
    tokens from ``model.predict``. The loss is FLUNG's equation (6),

    ``loss = (1/N) sum_{valid b,l} -log p(w_{b,l} | x_t, t)``,

    averaged over the ``N`` valid tokens, with no weight on the time. ``x_t``
    is built from the embeddings without detaching them, so the loss reaches
    the embedding table through the network's input.

    Self-conditioning: each row is chosen with probability
    ``self_condition_probability`` (0.5, FLUNG's setting). For the chosen
    rows a first pass without gradient and without a self-conditioning input
    gives the clean-state estimate ``x0_hat = sum_v p(v | x_t) e(v)`` (FLUNG
    eq. 7, :func:`~dlmkit.functional.gaussian.expected_embedding` on the
    representation's embeddings, read with ``encode`` on every token id); the
    training pass reads it as ``self_condition``, detached. With one batch the
    input is one tensor: the rows not chosen carry zeros, which the network
    reads as a missing input only because it reads zeros for one (as DDiT and
    Transformer with ``self_condition=True`` do). The estimate uses the
    probabilities as predicted, without a temperature or a truncation (the
    publisher's code is for inference only, so this is DLMKit's choice). With
    a probability of 0 there is no first pass and the network gets no
    ``self_condition``; any network that returns logits will do.

    The draws, in this order, from ``generator``: the times, the noise, then
    (with a positive probability) the rows to self-condition. The metrics are
    ``cross_entropy`` (the loss, detached) and ``self_conditioned_rows`` (the
    share of the rows chosen).

    The objective does not read the schedule: FLUNG's path is
    ``LinearGaussianSchedule()``, but the cross-entropy is defined on any
    Gaussian path, so any process with a Gaussian schedule is accepted.

    Args:
        self_condition_probability: Probability that a row is
            self-conditioned, in ``[0, 1]``. A positive value requires a
            network that declares ``"self_condition"``.
        time_sampler: Distribution of ``t``; defaults to
            ``UniformTimeSampler()``. FLUNG's is
            :class:`~dlmkit.schedules.LogitNormalMixtureTimeSampler`.

    Raises:
        TypeError: If ``self_condition_probability`` is not a real number.
        ValueError: If it is outside ``[0, 1]``.
    """

    # Requiring a Gaussian schedule is how the objective requires a process
    # over continuous states, which `corrupt` must accept as `x0`.
    requires = (HasGaussianSchedule,)
    requires_representation = (HasTokenEncoding,)
    requires_prediction = ("log_probs",)

    def __init__(
        self,
        self_condition_probability: float = 0.5,
        time_sampler: TimeSampler | None = None,
    ) -> None:
        super().__init__()
        self.self_condition_probability = _probability(
            "self_condition_probability", self_condition_probability
        )
        self.requires_network = (
            ("self_condition",) if self.self_condition_probability > 0 else ()
        )
        self.time_sampler: TimeSampler = (
            UniformTimeSampler() if time_sampler is None else time_sampler
        )

    def forward(
        self,
        model: DenoisingModel,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        *,
        generator: torch.Generator | None = None,
        target_mask: Tensor | None = None,
    ) -> LossOutput:
        """Return the loss with its metrics (see the class).

        Args:
            model: The model whose representation embeds, whose process
                corrupts and whose ``predict`` predicts.
            input_ids: Clean tokens ``[B, L]``; must have at least one valid
                token.
            attention_mask: ``[B, L]`` bool, True at valid positions.
            generator: Random number generator for the times, the noise and
                the rows to self-condition; dropout in the network draws from
                the global random state.
            target_mask: Not supported: a target mask raises ``ValueError``.

        Raises:
            ValueError: If the batch has no valid token.
        """
        reject_target_mask(
            self,
            target_mask,
            "keeping a context clean in the embedding space is not implemented",
        )
        valid = (
            torch.ones_like(input_ids, dtype=torch.bool)
            if attention_mask is None
            else attention_mask
        )
        num_tokens = int(valid.sum())
        if num_tokens == 0:
            raise ValueError("the batch has no valid token")
        # The model checked the representation against
        # `requires_representation` when it was assembled.
        representation = cast(HasTokenEncoding, model.representation)
        x0 = representation.encode(input_ids)
        batch = input_ids.shape[0]
        t = self.time_sampler.sample(
            batch, device=input_ids.device, generator=generator
        )
        state = model.process.corrupt(
            x0, t, attention_mask=attention_mask, generator=generator
        ).state
        rows = torch.zeros(batch, dtype=torch.bool, device=input_ids.device)
        if self.self_condition_probability > 0:
            rows = (
                torch.rand(batch, generator=generator, device=input_ids.device)
                < self.self_condition_probability
            )
            condition = torch.zeros_like(state.x)
            if bool(rows.any()):
                condition[rows] = self._estimate(model, representation, state, rows).to(
                    condition.dtype
                )
            state = DiffusionState(
                x=state.x,
                t=state.t,
                attention_mask=state.attention_mask,
                self_condition=condition,
            )
        log_probs = model.predict(state).log_probs
        assert log_probs is not None  # `requires_prediction`; predict checks it
        token = log_probs.gather(-1, input_ids[..., None])[..., 0]
        loss = -torch.where(valid, token, 0.0).sum() / num_tokens
        return LossOutput(
            loss=loss,
            metrics={
                "cross_entropy": loss.detach(),
                "self_conditioned_rows": rows.float().mean(),
            },
        )

    def _estimate(
        self,
        model: DenoisingModel,
        representation: HasTokenEncoding,
        state: DiffusionState,
        rows: Tensor,
    ) -> Tensor:
        """``sum_v p(v | x_t) e(v)`` for the chosen rows, without gradient."""
        mask = state.attention_mask
        with torch.no_grad():
            first = DiffusionState(
                x=state.x[rows],
                t=state.t[rows],
                attention_mask=None if mask is None else mask[rows],
            )
            log_probs = model.predict(first).log_probs
            assert log_probs is not None
            ids = torch.arange(log_probs.shape[-1], device=log_probs.device)
            table = representation.encode(ids[None])[0]
            return expected_embedding(log_probs.exp(), table.to(log_probs.dtype))


def _probability(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, SupportsFloat):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    number = float(value)
    if not (math.isfinite(number) and 0 <= number <= 1):
        raise ValueError(f"{name} must be in [0, 1], got {number}")
    return number
