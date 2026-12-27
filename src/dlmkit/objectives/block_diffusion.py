"""The block-diffusion objective (BD3-LM; Arriola et al., 2025)."""

import math
import operator
from collections.abc import Iterable, Sequence
from typing import Literal, cast

import torch
from torch import Tensor

from dlmkit._time_shapes import read_times
from dlmkit.functional.block import (
    block_diffusion_structure,
    block_ids,
    block_masked_nll,
    two_stream_position_ids,
    two_stream_structure,
)
from dlmkit.functional.masked import mdlm_weight
from dlmkit.objectives.base import (
    DenoisingModel,
    Objective,
    check_target_mask,
    keep_context,
    scored_positions,
)
from dlmkit.protocols import HasMaskingSchedule
from dlmkit.registry import register
from dlmkit.schedules.time_samplers import (
    ClippedUniformTimeSampler,
    TimeSampler,
    UniformTimeSampler,
)
from dlmkit.types import DiffusionState, LossOutput

_CLEAN_STREAMS = ("block_causal", "causal")
_TIMES_PER = ("block", "row")

_MAX_RESAMPLE_ROUNDS = 1000
"""Rounds of rejection resampling before giving up (each round redraws the
blocks whose masked fraction is outside the clipped range)."""


@register("block_diffusion")
class BlockDiffusionObjective(Objective):
    """The loss of block diffusion: masked diffusion within blocks, the blocks
    autoregressive.

    Arriola et al. (2025), "Block Diffusion: Interpolating Between
    Autoregressive and Diffusion Language Models" (arXiv:2503.09573). The
    sequence of ``L`` tokens is split into blocks of ``block_size`` tokens;
    ``-log p(x) = -sum_b log p(x^b | x^{<b})`` (eq. 4) is bounded by the sum
    of the blocks' masked-diffusion bounds (eq. 6), which for masked diffusion
    is the NELBO of eq. 8, ``sum_b E_{t ~ U[0, 1]} E_q [alpha'_t / (1 -
    alpha_t)] log p(x^b | x_t^b, x^{<b})``, estimated with one time
    ``t(k, b)`` per sequence ``k`` and block ``b`` (eq. 9).

    One call:

    1. Draws ``B x num_blocks`` times from ``time_sampler``, then, when
       there is more than one block per row, a permutation ``order`` of the
       ``B x num_blocks`` cells with ``torch.randperm`` from the same
       generator; cell ``j`` (row-major: the blocks of the first sequence,
       then of the next) takes time number ``order[j]``. A stratified
       sampler returns its times in stratum order, so without the
       permutation a block's time would depend on its position (with
       ``independent_strata``, the first block of the first row would
       always be in the lowest stratum); with it, each cell's time follows
       the pooled distribution of the sampler's draws whatever its position
       (uniform over the range for ``UniformTimeSampler`` and
       ``ClippedUniformTimeSampler``; another sampler's own distribution
       otherwise), and the set of times keeps its strata. With one block per
       row no permutation is drawn, so the times, and every later draw, are
       those of ``MDLMObjective`` with the same sampler and generator; then,
       as for ``MDLMObjective``, a sampler with ``independent_strata`` (and
       without ``permute_strata``) gives row ``i`` the ``i``-th
       stratum: the estimate is unbiased over batches whose rows are
       exchangeable (shuffled data), and for a batch whose row order is
       related to its rows' content it can be biased (when the rows' losses
       depend differently on the time). A sampler with
       ``permute_strata=True`` assigns its strata by a permutation it
       draws, which with one block per row gives each row a time uniform
       over the range; with more blocks per row it is redundant with the
       permutation above (the same distribution, one more permutation
       drawn). The times are
       read as one per block by the time-shape rule
       (``docs/concepts/attention-structure.md``, "The shape of a time"), and
       each position takes its block's time. (The paper's low-discrepancy
       sampler, Suppl. C.4, and the publisher's code assign the strata to the
       cells in row-major order, without a permutation.)
    2. Corrupts with the model's process at that time per position (the
       process must declare ``"positionwise_time"``), restores the context
       positions (``target_mask`` False) and leaves padding unchanged; with
       ``resample``, redraws blocks as described below.
    3. Predicts every block in one forward pass over the two-stream input
       ``x_t (+) x`` with the attention structure of Suppl. B.6
       (:func:`dlmkit.functional.block.block_diffusion_structure`), both
       halves at the positions ``0 .. L - 1``, the clean half at time 0; the
       network must declare ``"attention_structure"``, ``"position_ids"``
       and ``"positionwise_time"``. The predictions of the noisy half are
       kept.
    4. Weights each block once: ``-alpha'(t_b) / (1 - alpha(t_b))`` times the
       block's summed NLL over its masked, scored positions (the per-block
       form of eq. 9; with one block it is ``MDLMObjective``'s arithmetic),
       and divides the batch's sum by the number of scored tokens.

    What the loss estimates. Three cases differ:

    - The full range (``UniformTimeSampler(eps)``, the default with
      ``eps = 1e-3``): an estimate of the NELBO of eq. 8, per scored token
      (unbiased under the conditions of step 1), except that the times lie
      in ``[eps, 1]``: the estimate is ``1 / (1 -
      eps)`` times the integral over ``[eps, 1]``, and leaves out the part
      of the integral over ``[0, eps)`` (about ``eps`` times the integrand
      near 0, each token's negative log-likelihood given the others in its
      block and the earlier blocks). With context positions in a later block
      than the row's first scored block, the earlier blocks do not see that
      context (each attends to its own and the earlier blocks only): the loss then
      leaves it out of the conditioning, and does not estimate a bound of
      ``-log p(targets | context)`` with all the context.
    - A clipped range (``ClippedUniformTimeSampler(beta, omega)``): the
      times are drawn only in ``[beta, omega]``, with the weight of the
      schedule at the drawn time. Times are mask rates only for the linear
      schedule ``alpha_t = 1 - t`` (``LogLinearInterpolatingSchedule(eps=0)``,
      the schedule of ``bd3lm_method``), for which the weight is ``1 / t``;
      what follows is for that schedule. For ``beta < omega`` the loss
      estimates ``1 / (omega - beta)`` times the part of the eq. 8 integral
      over mask rates in ``[beta, omega]``: the interior, renormalised by
      the length of the range. For ``beta = omega`` it is the integrand at
      the single mask rate ``beta`` (with ``beta = omega = 1`` every
      eligible token is masked). Either way it is a training objective
      intended to reduce the variance of the loss (Sec. 5.2-5.3; whether it
      does depends on the range and the model), not in general a bound on
      the negative log-likelihood.
    - Training with ``resample``: the corruption is further conditioned on
      each block's masked fraction lying in the range; not a bound either.

    The paper (Sec. 5.2) states the clipped schedule through its time
    derivative, ``alpha'_t ~ 1 / (beta - omega)`` inside the range, the mask
    probability being about 0 before it and about 1 after it; Suppl. C.4
    describes drawing ``t`` uniformly and setting ``1 - alpha_t = beta +
    (omega - beta) t``. This objective, as the publisher's code with which
    the released weights were trained, draws ``t`` uniformly in ``[beta,
    omega]`` under the linear schedule, so the mask rate is ``t``, and
    weights by ``1 / t``. Written in the mask rate
    ``m = 1 - alpha_t`` (``dm = -alpha'_t dt``), eq. 8 is the integral over
    ``m`` in ``[0, 1]`` of the expected NLL over ``m``, whatever the
    schedule, so the descriptions agree on the interior up to the
    normalisation, and differ in the contributions of the mask rates
    outside ``[beta, omega]`` (the steep transitions of Sec. 5.2's
    schedule), which the clipped objective leaves out. The publisher's code
    also replaces the weight by 1 when the lower bound of the range is above
    0.5 (for block size 1 under the linear schedule with ``t = 1``, ``1 / t``
    is 1 as well); here the weight is the schedule's in every case.

    Block size ``L`` is MDLM (one block, no clean context): the losses are
    equal bit for bit on the CPU when the forward pass is deterministic
    (eval mode, or a dropout of 0); in training mode with dropout the two
    objectives call the network on inputs of different lengths (``2L`` and
    ``L``), draw different dropout masks and give different losses. Block
    size 1 at ``t = 1`` (``ClippedUniformTimeSampler(1, 1)``) under the
    preset's linear schedule ``alpha_t = 1 - t``
    (``LogLinearInterpolatingSchedule(eps=0)``, for which ``alpha_1 = 0``,
    so every eligible token is masked, and the weight at ``t = 1`` is 1)
    gives the autoregressive negative log-likelihood of eq. 21 (Suppl.
    B.4) per scored token: the mean over the scored positions of ``-log
    p(x^i | m, x^{<i})``. Another schedule need not mask every token at
    ``t = 1`` or weight it by 1. With times drawn below 1 the loss equals
    that only in expectation over the masks, and only under assumptions:
    the linear schedule (a position is masked with probability ``t`` and
    weighted by ``1 / t``), the SUBS parameterization (an unmasked position
    contributes nothing), and a prediction at a masked position that does
    not depend on the time (true for a network without time conditioning,
    such as the preset's DDiT).

    The loss is normalised per scored token, as in ``MDLMObjective``. The
    publisher keeps the first position of each training row clean and
    divides by all positions; here a clean first position is a context
    position (``labels`` of -100), so it is not counted.

    ``resample`` is the publisher's rejection step for clipped ranges, off
    by default. A block's masked fraction is its number of masked eligible
    positions (valid and not context) over its number of eligible
    positions; blocks without an eligible position are skipped. After
    corrupting and restoring the context, every block whose fraction is
    outside ``[low, high]`` of the ``ClippedUniformTimeSampler`` is
    corrupted again from the generator, at the same time and with its
    context restored, until none is, so the input the network sees
    satisfies the condition. A batch with a block whose number of eligible
    positions ``n`` admits no fraction ``k / n`` in the range is refused
    with ``ValueError`` before anything is drawn. The publisher skips a
    bound that sits at the end of the range (``1e-3`` or ``1``) and counts
    over the whole block (its training rows have no padding); here both
    bounds always apply.

    Options for a clean stream that is causal token by token, and the
    autoregressive loss on it (all keyword-only; the defaults are the
    objective above, unchanged):

    - ``clean_stream``: the structure of the clean half. ``"block_causal"``
      is Suppl. B.6's (a clean position sees the clean positions of its own
      and the earlier blocks). ``"causal"`` makes it causal token by token
      (:func:`dlmkit.functional.block.two_stream_structure` with the
      positions as clean ranks): each clean position sees the clean
      positions up to itself, as in a causal call on the clean sequence, and
      the noisy half still sees the clean positions of the earlier blocks
      only. The noisy block is then predicted given a prefix computed
      causally, as by ``NemotronDiffusionSampler`` (its prompt and commit
      calls are causal); ``BlockDiffusionSampler`` computes its prefix
      block-causally, which matches ``"block_causal"``. No sampler checks
      which form a model was trained with.
    - ``time_per``: ``"block"`` draws one time per block as in step 1.
      ``"row"`` draws ``B`` times from ``time_sampler`` (no permutation is
      drawn) and gives each row's time to all of its blocks; the generator
      then draws the ``B`` times and the corruption, nothing else (with
      ``resample``, also the redraws). With one block per row the two are
      the same. As the times are not permuted, which time a row gets depends
      on the sampler as for ``MDLMObjective`` (step 1): with
      ``independent_strata`` and without ``permute_strata`` (the default
      ``time_sampler``, and ``ClippedUniformTimeSampler``'s default) row
      ``i`` always takes the ``i``-th stratum, so the estimate is unbiased
      over batches whose rows are exchangeable (shuffled data) and can be
      biased for a batch whose row order is related to its content. When
      each row's time follows the sampler's range uniformly whatever its
      position (``low_discrepancy=False``, the shared offset of
      ``low_discrepancy`` without ``independent_strata``, or
      ``permute_strata=True``), the loss has, for any fixed batch, the
      expectation it has with ``"block"``: what step 1's cases say it
      estimates (the expectation is linear in the blocks' terms; a shared
      time only correlates them). With ``resample`` the corruption is
      conditioned as described below, for either value.
    - ``ar_weight`` and ``diffusion_weight``: the loss is ``diffusion_weight *
      diffusion_loss + ar_weight * ar_loss``. ``diffusion_loss`` is the loss
      above (per scored token). ``ar_loss``, computed only when ``ar_weight >
      0``, is the next-token cross-entropy of the clean half's ``logits`` (in
      float32): the output at clean position ``j - 1`` predicts the token at
      ``j``, counted at the positions ``j >= 1`` that are scored (valid and not
      context) and whose previous position ``j - 1`` is valid (context may be
      conditioned on, padding is not); its mean is over the counted positions.
      It needs ``clean_stream="causal"`` (under the block-causal clean stream a
      clean position sees the later positions of its block) and a
      parameterization that provides ``logits`` (``requires_prediction`` is then
      ``("log_probs", "logits")``, so ``SUBSParameterization`` is refused when
      the method is bound). The two terms share the one forward pass.

    Nemotron-Labs-Diffusion's training recipe (its technical report's ``L =
    L_AR + 0.3 L_diff``) is the combination ``BlockDiffusionObjective(
    block_size, UniformTimeSampler(eps=1e-3, low_discrepancy=False),
    clean_stream="causal", time_per="row", ar_weight=1.0,
    diffusion_weight=0.3)``, with the differences listed in
    ``docs/concepts/block-diffusion.md``. The block likelihood bound
    (``masked_diffusion_nelbo`` with ``block_size``) predicts under the
    block-causal clean stream, so it refuses a model whose objective has
    ``clean_stream="causal"``.

    Args:
        block_size: Positions per block; the training length must be a whole
            number of blocks.
        time_sampler: Distribution of the times, one per block; defaults to
            ``UniformTimeSampler(eps=1e-3, independent_strata=True)`` (the
            unclipped range and the publisher's stratification).
        resample: Redraw the blocks whose masked fraction is outside the
            clipped range (see above). Needs a ``ClippedUniformTimeSampler``;
            whether a batch can be accepted is decided per batch, from its
            eligible positions.
        clean_stream: ``"block_causal"`` or ``"causal"`` (see above).
        time_per: ``"block"`` or ``"row"`` (see above).
        ar_weight: The weight of the autoregressive term, at least 0; 0
            leaves it out.
        diffusion_weight: The weight of the diffusion term, at least 0.

    Raises:
        ValueError: If ``block_size`` is below 1, ``resample`` is set with
            another time sampler, ``clean_stream`` or ``time_per`` is not one
            of its values, a weight is negative or not finite, or
            ``ar_weight > 0`` with the block-causal clean stream.
        TypeError: If a weight is not an ``int`` or a ``float`` (``bool``
            included).
    """

    requires = (HasMaskingSchedule,)
    requires_prediction = ("log_probs",)
    requires_network = ("attention_structure", "position_ids", "positionwise_time")
    requires_process = ("positionwise_time",)
    # Added after configurations were saved; their defaults are the objective
    # without them, so they are left out while they have them.
    _config_omitted_defaults = (
        "clean_stream",
        "time_per",
        "ar_weight",
        "diffusion_weight",
    )

    def __init__(
        self,
        block_size: int,
        time_sampler: TimeSampler | None = None,
        resample: bool = False,
        *,
        clean_stream: Literal["block_causal", "causal"] = "block_causal",
        time_per: Literal["block", "row"] = "block",
        ar_weight: float = 0,
        diffusion_weight: float = 1,
    ) -> None:
        super().__init__()
        self.block_size = operator.index(block_size)
        if self.block_size < 1:
            raise ValueError(f"block_size must be at least 1, got {block_size}")
        self.time_sampler: TimeSampler = (
            UniformTimeSampler(eps=1e-3, independent_strata=True)
            if time_sampler is None
            else time_sampler
        )
        self.resample = bool(resample)
        if self.resample and not isinstance(
            self.time_sampler, ClippedUniformTimeSampler
        ):
            raise ValueError(
                "resample redraws blocks outside a clipped range, so it needs "
                f"a ClippedUniformTimeSampler, got {type(self.time_sampler).__name__}"
            )
        if clean_stream not in _CLEAN_STREAMS:
            raise ValueError(
                f"clean_stream must be one of {_CLEAN_STREAMS}, got {clean_stream!r}"
            )
        if time_per not in _TIMES_PER:
            raise ValueError(f"time_per must be one of {_TIMES_PER}, got {time_per!r}")
        self.clean_stream = clean_stream
        self.time_per = time_per
        self.ar_weight = _weight("ar_weight", ar_weight)
        self.diffusion_weight = _weight("diffusion_weight", diffusion_weight)
        if self.ar_weight > 0:
            if clean_stream != "causal":
                raise ValueError(
                    "ar_weight > 0 needs clean_stream='causal': under the "
                    "block-causal clean stream a clean position sees the later "
                    "positions of its block, so its output is not a next-token "
                    "prediction"
                )
            self.requires_prediction = ("log_probs", "logits")

    def forward(
        self,
        model: DenoisingModel,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        *,
        generator: torch.Generator | None = None,
        target_mask: Tensor | None = None,
    ) -> LossOutput:
        """Return the loss with metrics ``diffusion_loss`` and
        ``diffusion_loss_bits`` (nats per scored token, and that over
        ``log 2``), and with ``ar_weight > 0`` also ``ar_loss`` and
        ``ar_loss_bits`` (nats per counted position, and that over ``log
        2``); each is its term before its weight.

        Raises:
            ValueError: If the length is not a whole number of blocks, the
                batch has no scored token, a valid position holds the mask
                token, the time sampler drew a ``t <= 0``, with
                ``resample`` a block can never be accepted, or with
                ``ar_weight > 0`` the batch has no position the
                autoregressive term counts.
            RuntimeError: If resampling does not finish within its rounds.
        """
        weight, block_nll, num_tokens, clean_logits = self._blocks(
            model, input_ids, attention_mask, generator, target_mask
        )
        diffusion = (weight * block_nll).sum() / num_tokens
        diffusion_loss = diffusion.detach()
        metrics = {
            "diffusion_loss": diffusion_loss,
            "diffusion_loss_bits": diffusion_loss / math.log(2),
        }
        if self.diffusion_weight == 1:
            loss = diffusion
        else:
            loss = self.diffusion_weight * diffusion
        if self.ar_weight > 0:
            assert clean_logits is not None
            ar = _next_token_loss(clean_logits, input_ids, attention_mask, target_mask)
            ar_loss = ar.detach()
            metrics["ar_loss"] = ar_loss
            metrics["ar_loss_bits"] = ar_loss / math.log(2)
            loss = loss + self.ar_weight * ar
        return LossOutput(loss=loss, metrics=metrics)

    def _blocks(
        self,
        model: DenoisingModel,
        x0: Tensor,
        attention_mask: Tensor | None,
        generator: torch.Generator | None,
        target_mask: Tensor | None,
    ) -> tuple[Tensor, Tensor, int, Tensor | None]:
        """The weight and the masked NLL of each block, ``[B, num_blocks]``,
        the number of scored tokens, and with ``ar_weight > 0`` the logits
        of the clean half (``None`` otherwise)."""
        check_target_mask(target_mask, x0)
        masking = cast(HasMaskingSchedule, model.process)
        mask_id = masking.mask_token_id
        batch, length = x0.shape
        num_blocks = block_ids(length, self.block_size).shape[0] // self.block_size
        is_mask = x0 == mask_id
        if attention_mask is not None:
            is_mask = is_mask & attention_mask
        scored = scored_positions(attention_mask, target_mask)
        num_tokens = x0.numel() if scored is None else int(scored.sum())
        if num_tokens == 0:
            what = "valid token" if target_mask is None else "valid target token"
            raise ValueError(f"the batch has no {what}")
        if is_mask.any():
            raise ValueError("input_ids holds the mask token at a valid position")
        eligible = torch.ones_like(x0, dtype=torch.bool) if scored is None else scored
        if self.resample:
            self._check_resample(eligible)
        per_row = self.time_per == "row"
        drawn = self.time_sampler.sample(
            batch if per_row else batch * num_blocks,
            device=x0.device,
            generator=generator,
        )
        if (drawn <= 0).any():
            raise ValueError(
                f"{type(self.time_sampler).__name__} drew t = {drawn.min().item()}; "
                "BlockDiffusionObjective needs t > 0, where the weight is finite"
            )
        if per_row:
            # One time per row, given to each of its blocks; no permutation.
            drawn = drawn.view(batch, 1).expand(batch, num_blocks)
        elif num_blocks > 1:
            # Stratified samplers return their times in stratum order; a
            # permutation of the cells, drawn from the same generator, makes
            # each cell's time uniform over the range whatever its position,
            # while the set of times keeps its strata. With one block per row
            # nothing is drawn, so the times are those of MDLMObjective.
            order = torch.randperm(
                batch * num_blocks, generator=generator, device=x0.device
            )
            drawn = drawn[order]
        # One time per block, read by the time-shape rule against B and the
        # number of blocks, then given to each position of its block.
        _, read = read_times(
            {"t": drawn.reshape(batch, num_blocks)},
            batch,
            num_blocks,
            function="BlockDiffusionObjective",
        )
        t_blocks = read["t"].reshape(batch, num_blocks)
        t = t_blocks.repeat_interleave(self.block_size, dim=1)
        xt = model.process.corrupt(
            x0, t, attention_mask=attention_mask, generator=generator
        ).state.x
        xt = keep_context(DiffusionState(x=xt, t=t), x0, target_mask).x
        if self.resample:
            xt = self._resample(
                model, x0, t, xt, attention_mask, target_mask, eligible, generator
            )
        if self.clean_stream == "causal":
            structure = two_stream_structure(
                block_ids(length, self.block_size, device=x0.device)[None],
                torch.arange(length, device=x0.device)[None],
            )
        else:
            structure = block_diffusion_structure(
                length, self.block_size, device=x0.device
            )
        two_stream = two_stream_state(xt, x0, t, attention_mask, structure)
        prediction = model.predict(two_stream)
        log_probs = prediction.log_probs
        assert log_probs is not None  # `requires_prediction`; predict checks it
        clean_logits = None
        if self.ar_weight > 0:
            assert prediction.logits is not None  # required with the term
            clean_logits = prediction.logits[:, length:]
        block_nll = block_masked_nll(
            log_probs[:, :length], x0, xt, mask_id, self.block_size, scored
        )
        schedule = masking.schedule
        weight = mdlm_weight(schedule.alpha(t_blocks), schedule.alpha_prime(t_blocks))
        return weight.reshape(batch, num_blocks), block_nll, num_tokens, clean_logits

    def _check_resample(self, eligible: Tensor) -> None:
        """Refuse a batch with a block whose number of eligible positions
        admits no masked fraction in the clipped range (it could never be
        accepted), before anything is drawn."""
        sampler = cast(ClippedUniformTimeSampler, self.time_sampler)
        batch = eligible.shape[0]
        counts = eligible.view(batch, -1, self.block_size).sum(-1).tolist()
        for row, blocks in enumerate(counts):
            for block, n in enumerate(blocks):
                if n and not any(
                    sampler.low <= k / n <= sampler.high for k in range(n + 1)
                ):
                    raise ValueError(
                        f"resample: block {block} of row {row} has {n} eligible "
                        f"position(s) (valid, not context), and no masked "
                        f"fraction k / {n} lies in [{sampler.low}, {sampler.high}], "
                        "so the block could never be accepted; widen the range, "
                        "change the padding or context, or turn resample off"
                    )

    def _resample(
        self,
        model: DenoisingModel,
        x0: Tensor,
        t: Tensor,
        xt: Tensor,
        attention_mask: Tensor | None,
        target_mask: Tensor | None,
        eligible: Tensor,
        generator: torch.Generator | None,
    ) -> Tensor:
        """Redraw the blocks whose masked fraction over their eligible
        positions is outside the clipped range; blocks without an eligible
        position are skipped. Every draw has its context restored before it
        is checked, so the returned input satisfies the condition."""
        sampler = cast(ClippedUniformTimeSampler, self.time_sampler)
        mask_id = cast(HasMaskingSchedule, model.process).mask_token_id
        batch = x0.shape[0]
        counts = eligible.view(batch, -1, self.block_size).sum(-1).double()
        active = counts > 0
        for _ in range(_MAX_RESAMPLE_ROUNDS):
            masked = (xt == mask_id) & eligible
            # float64, as the feasibility check's Python arithmetic.
            fraction = masked.view(batch, -1, self.block_size).sum(
                -1
            ).double() / counts.clamp(min=1)
            outside = active & ((fraction < sampler.low) | (fraction > sampler.high))
            if not bool(outside.any()):
                return xt
            fresh = model.process.corrupt(
                x0, t, attention_mask=attention_mask, generator=generator
            ).state.x
            fresh = keep_context(DiffusionState(x=fresh, t=t), x0, target_mask).x
            redraw = outside.repeat_interleave(self.block_size, dim=1)
            xt = torch.where(redraw, fresh, xt)
        raise RuntimeError(
            f"{_MAX_RESAMPLE_ROUNDS} rounds of resampling left blocks outside "
            f"[{sampler.low}, {sampler.high}]"
        )


def _weight(name: str, value: object) -> int | float:
    """A loss weight: an ``int`` or a ``float``, finite and at least 0, kept
    as given (so that a default ``int`` is recognised as the default)."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise TypeError(f"{name} must be an int or a float, got {value!r}")
    if not (math.isfinite(value) and value >= 0):
        raise ValueError(f"{name} must be finite and at least 0, got {value!r}")
    return value


def _next_token_loss(
    logits: Tensor,
    x0: Tensor,
    attention_mask: Tensor | None,
    target_mask: Tensor | None,
) -> Tensor:
    """The mean next-token cross-entropy of a causal clean stream: the
    output at position ``j - 1`` predicts the token at ``j``, counted at the
    scored positions ``j >= 1`` whose previous position is valid."""
    scored = scored_positions(attention_mask, target_mask)
    counted = torch.ones_like(x0[:, 1:], dtype=torch.bool)
    if scored is not None:
        counted = counted & scored[:, 1:]
    if attention_mask is not None:
        counted = counted & attention_mask[:, :-1].bool()
    if not bool(counted.any()):
        raise ValueError(
            "the batch has no position the autoregressive term counts (a scored "
            "position after the first whose previous position is valid)"
        )
    # In float32, as the parameterizations' log-softmax.
    nll = torch.nn.functional.cross_entropy(
        logits[:, :-1].float().transpose(1, 2), x0[:, 1:], reduction="none"
    )
    return nll[counted].mean()


def two_stream_state(
    xt: Tensor,
    x0: Tensor,
    t: Tensor,
    attention_mask: Tensor | None,
    structure: Tensor,
) -> DiffusionState:
    """The two-stream state ``x_t (+) x``: the noisy copy ``xt`` followed by
    the clean copy ``x0`` of the same ``L`` positions, in one input that
    predicts every group given the clean earlier ones in one forward pass.

    Its fields: the tokens ``[B, 2L]``; the time ``t`` (one per position,
    ``[B, L]``) on the noisy half and 0 on the clean half; the padding mask
    repeated for both halves (``None`` stays ``None``); ``structure``, a
    two-stream structure ``[B or 1, 1, 2L, 2L]`` such as
    :func:`dlmkit.functional.block.two_stream_structure` or
    :func:`~dlmkit.functional.block.block_diffusion_structure` builds, as
    given; and both halves at the positions ``0 .. L - 1``
    (:func:`~dlmkit.functional.block.two_stream_position_ids`). The
    predictions of the noisy half are the first ``L`` positions of the
    output. The block likelihood bound, and ``BlockDiffusionObjective``
    with its default ``clean_stream="block_causal"``, predict on this state
    with ``block_diffusion_structure``; with ``clean_stream="causal"`` the
    objective passes ``two_stream_structure(block_ids(L, L')[None],
    torch.arange(L)[None])``.

    Args:
        xt: The noisy tokens, ``[B, L]``.
        x0: The clean tokens, ``[B, L]``.
        t: The time of each noisy position, ``[B, L]``.
        attention_mask: ``[B, L]`` bool, True at valid positions, or ``None``.
        structure: The structure of the two-stream input.

    Raises:
        ValueError: If ``xt``, ``x0``, ``t`` and ``attention_mask`` (when
            given) do not all have the same shape ``[B, L]``.
        TypeError, ValueError: From ``DiffusionState``'s own checks, for a
            structure that is not ``torch.bool`` or not ``[B or 1, 1, 2L, 2L]``.

    The structure is not changed for padding here. When the model combines it
    with ``attention_mask`` (:meth:`BoundMethod.predict
    <dlmkit.methods.BoundMethod.predict>`), no valid query attends to a padded
    key, while a padded query still attends to its own key, so that no attention
    row is empty.
    """
    if xt.dim() != 2 or xt.shape != x0.shape:
        raise ValueError(
            f"xt {tuple(xt.shape)} and x0 {tuple(x0.shape)} must have the same "
            "shape [B, L]"
        )
    if t.shape != x0.shape:
        raise ValueError(
            f"t has shape {tuple(t.shape)}; it must be one time per position, "
            f"{tuple(x0.shape)}"
        )
    if attention_mask is not None and attention_mask.shape != x0.shape:
        raise ValueError(
            f"attention_mask has shape {tuple(attention_mask.shape)}; it must be "
            f"{tuple(x0.shape)}, the shape of x0"
        )
    return DiffusionState(
        x=torch.cat([xt, x0], dim=1),
        t=torch.cat([t, torch.zeros_like(t)], dim=1),
        attention_mask=(
            None
            if attention_mask is None
            else torch.cat([attention_mask, attention_mask], dim=1)
        ),
        attention_structure=structure,
        position_ids=two_stream_position_ids(x0.shape[1], device=x0.device),
    )


def clipped_range_variance(
    model: DenoisingModel,
    batches: Iterable[Tensor],
    candidates: Sequence[tuple[float, float]],
    *,
    block_size: int,
    generator: torch.Generator,
) -> dict[tuple[float, float], float]:
    """The variance of the batch loss under each candidate clipped range: the
    criterion by which block diffusion chooses ``[beta, omega]``.

    Arriola et al. (2025), Sec. 5.3, choose the range by a grid search that
    minimises ``Var_{X, t}[L(X; theta, beta, omega)]``, the variance over
    random batches ``X`` and their times ``t`` of the batch estimator of
    eq. 9, as a proxy for the variance of its gradient; for the gradient
    variance they give an explicit sample-variance formula over ``M``
    batches (eq. 10). This function computes the analogous sample variance
    of the loss over the given batches: for each candidate ``(low, high)``,
    in order, the loss of ``BlockDiffusionObjective(block_size,
    ClippedUniformTimeSampler(low, high))`` is computed on each batch, in
    order, with its own draws from ``generator`` (in the objective's order),
    and the result is ``sum_m (l_m - mean)^2 / (M - 1)`` over the ``M``
    batches. The random variable is the training loss of one batch; its
    randomness is the batch and the times and masks drawn for it. The
    result is a sample variance over the given batches, so the candidate
    with the smallest value estimates the range that minimises the
    population variance; with few batches the ranking can differ from it.
    The loss is the objective's, per scored token. When every row of every
    batch has the same number ``L`` of scored tokens, it is eq. 9's
    per-sequence estimate divided by ``L`` for every batch, so the variance
    is divided by ``L^2`` and the minimising candidate is the same; with
    different numbers of scored tokens across batches the scale differs
    from batch to batch, and the ranking can differ from that of eq. 9's
    per-sequence estimate.

    The publisher's code computes another statistic: the sample variance
    over the blocks of one batch of each block's loss, summed over the
    batches.

    The model runs as the samplers run it
    (:func:`dlmkit.samplers.sampling_mode`: eval mode without gradients, and
    each module's own mode restored afterwards, also when an exception is
    raised); it is not changed.

    Args:
        model: The model (its process and ``predict``).
        batches: Clean token batches ``[B, L]``, at least two (reused for
            every candidate, so pass a sequence).
        candidates: The ranges to compare.
        block_size: Positions per block.
        generator: Random number generator.

    Returns:
        The variance of the batch loss for each candidate.

    Raises:
        ValueError: If there are fewer than two batches, or a batch is not
            ``[B, L]`` with ``L`` a whole number of blocks; checked before
            anything is drawn.
    """
    from dlmkit.samplers.base import sampling_mode

    batches = list(batches)
    if len(batches) < 2:
        raise ValueError(
            "clipped_range_variance needs at least two batches for a sample "
            f"variance over batches, got {len(batches)}"
        )
    for index, ids in enumerate(batches):
        if ids.dim() != 2:
            raise ValueError(f"batch {index} must be [B, L], got {tuple(ids.shape)}")
        block_ids(ids.shape[1], block_size)
    result: dict[tuple[float, float], float] = {}
    with sampling_mode(model):
        for low, high in candidates:
            objective = BlockDiffusionObjective(
                block_size, ClippedUniformTimeSampler(low, high)
            )
            losses = torch.stack(
                [
                    objective(model, ids, generator=generator).loss.double()
                    for ids in batches
                ]
            )
            result[(low, high)] = float(losses.var())
    return result
