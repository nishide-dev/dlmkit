"""Distributions of diffusion time used during training."""

import math
from abc import ABC, abstractmethod

import torch
from torch import Tensor

from dlmkit._validation import positive_int
from dlmkit.registry import Component, register


class TimeSampler(Component, ABC):
    """The distribution of diffusion time ``t`` during training."""

    @abstractmethod
    def sample(
        self,
        batch_size: int,
        *,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Return one time per sequence, ``[batch_size]`` float32 in ``[0, 1]``.

        An objective may need a narrower range: ``MDLMObjective`` needs every
        ``t > 0`` and raises ``ValueError`` otherwise, so a sampler for it
        keeps ``t`` away from ``0`` (as ``UniformTimeSampler`` does with its
        ``eps``). ``GaussianX0Objective`` accepts the whole of ``[0, 1]``.
        """


@register("uniform")
class UniformTimeSampler(TimeSampler):
    """Draw ``t`` uniformly from ``[eps, 1]``.

    Each ``u`` in ``[0, 1)`` is mapped to ``t = eps + (1 - eps) u``, in
    ``[eps, 1)`` in exact arithmetic. The returned float32 times lie in
    ``[eps32, 1]``, where ``eps32`` is ``eps`` rounded to float32 (which may
    be slightly below ``eps``), and a time can round up to ``1``.

    Without ``low_discrepancy`` the ``B`` values ``u_i`` of a batch are
    independent and uniform (``B`` random draws), computed in the default
    dtype as before: under a float64 default dtype this mode returns float64.

    With ``low_discrepancy`` (the default) the batch is stratified by one
    offset it shares, as in the low-discrepancy sampler of VDM (Kingma et al.,
    2021): a single uniform draw ``u_0`` and ``u_i = (u_0 + i / B) mod 1`` for
    ``i = 0, ..., B - 1``. What holds, in exact arithmetic:

    - Each sequence's position ``u_i`` is uniform on ``[0, 1)`` whatever its
      place in the batch, since ``(u_0 + c) mod 1`` is uniform for any
      constant ``c``. An objective that applies no weight to the time is
      therefore unbiased for any fixed batch, in any order, as with
      independent times (up to the float32 rounding of the times, below).
    - The batch covers the range evenly: of the ``B`` equal strata of ``[0,
      1)``, each holds exactly one ``u_i``. Which sequence gets which stratum
      is a rotation of the positions, the same for every batch up to the
      shift ``floor(B u_0)``.

    How it is computed. With ``B u_0 = k_0 + f`` (``k_0`` an integer, ``f``
    in ``[0, 1)``), sequence ``i`` gets the stratum ``(k_0 + i) mod B``,
    computed in integers, and the shared fraction ``f``, computed exactly in
    float64: ``u_0`` is drawn as float32 whatever the default dtype (24
    significant bits), and ``B`` is below ``2^29`` (larger batches raise
    ``ValueError``), so ``B u_0`` is exact. So every batch has exactly one
    position in each stratum for every offset, and the positions are exactly
    ``(u_0 + i / B) mod 1`` of the ``u_0`` drawn. The time ``eps + (1 - eps)
    u_i`` is then computed in float64 and rounded once to float32 (on MPS,
    which has no float64, on the CPU), whatever the default dtype. The
    returned times are therefore uniform only up to that discretisation: a
    time near a stratum boundary may round across it. The smallest position,
    ``0``, gives exactly ``eps`` in float64 and so ``eps32`` after the one
    rounding, and every time is at least ``eps32`` and at most ``1``.

    What does not hold: the times of a batch are not independent (all are
    determined by ``u_0``), and even coverage need not lower the variance of
    the loss of a given batch, since the sequences differ. Only one random
    number is drawn per batch, so a seeded generator is left in another state
    than after the ``B`` draws of the independent mode.

    With ``independent_strata`` (and ``low_discrepancy``) each stratum gets
    its own draw instead of a shared offset, as the MDLM reference
    implementation draws its training times: ``B`` independent uniform draws
    ``u_i`` (float32, from ``generator``) and, for sequence ``i``, ``t_i = eps
    + (1 - eps) (i + u_i) / B``, computed in float64 and rounded once to
    float32. In exact real arithmetic the batch has one time in each stratum;
    the computed values may land on or across a stratum boundary after
    rounding.

    Which sequence takes which stratum is set by ``permute_strata``:

    - Without it (the default): sequence ``i`` always gets stratum ``i``, so
      its own time is uniform on that stratum only. The pooled times of a
      batch are uniform on ``[eps, 1]``, but for a fixed batch each
      sequence's loss is integrated over its own stratum only: the expected
      estimate depends on which sequence sits at which position, and
      reordering a fixed batch changes it. The estimate is unbiased when
      sequences are assigned to positions exchangeably and independently of
      the strata, as with shuffled data loading; it can be biased when the
      rows' order is related to their content (sorted or length-grouped
      rows, an unshuffled or streamed dataset, a fixed batch), also for rows
      of equal length. Reductions that weight sequences by unequal token
      counts add to the dependence on position.
    - With it: after the ``B`` draws, a permutation ``k`` of ``0, ...,
      B - 1`` is drawn from ``generator`` (``torch.randperm``) at each call,
      and sequence ``i`` gets stratum ``k_i``: ``t_i = eps + (1 - eps) (k_i +
      u_i) / B``. Each call still has one time in each stratum (in exact
      arithmetic), and each sequence's time is uniform on ``[eps, 1]``
      whatever its position, so the expected estimate of a fixed batch does
      not depend on its order. The times by position differ (without it,
      position 0 always has the lowest stratum; with it, any position can),
      but for rows that are already exchangeable the pairing of examples
      with times, disregarding the order of the rows, has the same
      distribution as without it, and so does any batch loss that does not
      change when the rows are permuted. The draws differ from the same
      seed, since the permutation is one more draw from the generator per
      call.

    With ``B = 1`` the time is uniform on ``[eps, 1]``, and no permutation is
    drawn: both settings give the same time and leave the generator in the
    same state. Position 0 (stratum 0) with a draw of 0 gives exactly ``eps``
    in float64 (``eps32`` after rounding); with ``B >= 2`` a time can round
    up to exactly ``1``.

    Args:
        eps: Smallest time, in ``(0, 1)``, whose float32 rounding must also be
            strictly between ``0`` and ``1``; keeps ``t`` away from ``0``,
            where the MDLM weight is undefined.
        low_discrepancy: Stratify the batch as described above.
        independent_strata: Draw within each stratum independently (needs
            ``low_discrepancy``).
        permute_strata: Assign the strata of ``independent_strata`` to the
            sequences by a permutation drawn at each call, instead of in
            batch order (see above; needs ``independent_strata``). Left out
            of the configuration when it is ``False``, so a configuration
            without it reads as ``False``.

    Raises:
        ValueError: If ``eps`` or its float32 rounding is not strictly
            between ``0`` and ``1``, if ``independent_strata`` is set
            without ``low_discrepancy``, or ``permute_strata`` without
            ``independent_strata``.
        TypeError: If ``permute_strata`` is not a ``bool``.
    """

    # Added after configurations were saved; False is the earlier behaviour.
    _config_omitted_defaults = ("permute_strata",)

    def __init__(
        self,
        eps: float = 1e-3,
        low_discrepancy: bool = True,
        independent_strata: bool = False,
        permute_strata: bool = False,
    ) -> None:
        if not 0 < eps < 1:
            raise ValueError(f"eps must be in (0, 1), got {eps}")
        eps32 = float(torch.tensor(eps, dtype=torch.float32, device="cpu"))
        if not 0 < eps32 < 1:
            raise ValueError(
                f"eps must round to a float32 strictly between 0 and 1 (the "
                f"times are float32), got {eps}, which rounds to {eps32}"
            )
        if independent_strata and not low_discrepancy:
            raise ValueError(
                "independent_strata needs low_discrepancy (it is a way of "
                "stratifying the batch)"
            )
        self.eps = eps
        self.low_discrepancy = low_discrepancy
        self.independent_strata = independent_strata
        self.permute_strata = _checked_permute_strata(
            permute_strata, independent_strata
        )

    def sample(
        self,
        batch_size: int,
        *,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Return times ``[batch_size]`` float32 in ``[eps32, 1]`` (see the class).

        Raises:
            ValueError: With ``low_discrepancy``, if ``batch_size`` is at least
                ``2^29``.
        """
        if not self.low_discrepancy:
            u = torch.rand(batch_size, generator=generator, device=device)
            return self.eps + (1 - self.eps) * u
        if batch_size >= _MAX_STRATIFIED_BATCH:
            raise ValueError(
                f"batch_size must be below 2^29 for the stratified times (B u_0 "
                f"exact in float64), got {batch_size}"
            )
        if self.independent_strata:
            draws = torch.rand(
                batch_size, generator=generator, device=device, dtype=torch.float32
            )
            strata = _strata(
                batch_size, self.permute_strata, device=device, generator=generator
            )
            # MPS has no float64: compute there on the CPU and move the result.
            work = torch.device("cpu") if draws.device.type == "mps" else draws.device
            t = _independent_strata_times(
                draws.to(work), self.eps, None if strata is None else strata.to(work)
            )
            return t.to(dtype=torch.float32, device=draws.device)
        offset = torch.rand(1, generator=generator, device=device, dtype=torch.float32)
        # MPS has no float64: compute there on the CPU and move the result.
        work = torch.device("cpu") if offset.device.type == "mps" else offset.device
        strata, fraction = _stratified_positions(offset.to(work), batch_size)
        u = (strata + fraction) / batch_size
        t = self.eps + (1 - self.eps) * u
        return t.to(dtype=torch.float32, device=offset.device)


def _independent_strata_times(
    draws: Tensor, eps: float, strata: Tensor | None = None
) -> Tensor:
    """``eps + (1 - eps) (k_i + draws_i) / B`` in float64, before rounding,
    with ``k_i = strata[i]``, or ``i`` without ``strata``."""
    index = _stratum_index(draws, strata)
    return eps + (1 - eps) * (index + draws.double()) / draws.shape[0]


def _stratum_index(draws: Tensor, strata: Tensor | None) -> Tensor:
    """Each sequence's stratum, float64 on ``draws``' device: ``strata``, or
    ``0, ..., B - 1`` in batch order."""
    if strata is None:
        return torch.arange(draws.shape[0], device=draws.device, dtype=torch.float64)
    return strata.to(device=draws.device, dtype=torch.float64)


def _checked_permute_strata(permute_strata: object, independent_strata: bool) -> bool:
    if not isinstance(permute_strata, bool):
        raise TypeError(
            f"permute_strata must be a bool, got {type(permute_strata).__name__}"
        )
    if permute_strata and not independent_strata:
        raise ValueError(
            "permute_strata needs independent_strata (and so low_discrepancy): "
            "it assigns the independent strata to the rows, and with a shared "
            "offset each row's time is already uniform over the range"
        )
    return permute_strata


def _strata(
    batch_size: int,
    permute_strata: bool,
    *,
    device: torch.device,
    generator: torch.Generator | None,
) -> Tensor | None:
    """The permutation that assigns the strata to the rows with
    ``permute_strata``, drawn from ``generator``; ``None`` (batch order)
    otherwise. A batch of one draws nothing, whatever ``torch.randperm(1)``
    would do to the generator, so that a batch of one gives the same time and
    generator state with and without ``permute_strata``."""
    if not permute_strata or batch_size == 1:
        return None
    return torch.randperm(batch_size, generator=generator, device=device)


@register("clipped_uniform")
class ClippedUniformTimeSampler(TimeSampler):
    """Draw ``t`` uniformly from ``[low, high]``: the clipped schedules of block
    diffusion.

    Arriola et al. (2025), "Block Diffusion: Interpolating Between
    Autoregressive and Diffusion Language Models" (arXiv:2503.09573), Sec.
    5.2, draw the mask rate ``1 - alpha_t`` uniformly from ``[beta, omega]``,
    intending to reduce the variance of the training loss (whether it does
    depends on the range and the model); with the linear schedule
    ``alpha_t = 1 - t`` (``LogLinearInterpolatingSchedule(eps=0)``) the mask
    rate is ``t``, so this sampler with ``low = beta``, ``high = omega`` is
    that distribution. The objective keeps its own weight (MDLM's
    ``-alpha' / (1 - alpha)``, which is ``1 / t``). A clipped range gives a
    training objective, not in general a likelihood bound; see
    ``BlockDiffusionObjective`` for what the loss then estimates and how it
    relates to the paper's description.

    The positions ``u`` in ``[0, 1)`` are drawn as ``UniformTimeSampler``
    draws them (``low_discrepancy`` and ``independent_strata`` mean the same,
    and the stratification is over all the times drawn in one call; block
    diffusion draws ``B x num_blocks`` times, one per sequence and block,
    and assigns them to the blocks in a random order), and mapped to
    ``t = low + (high - low) u``, computed in float64 and rounded once to
    float32. With ``high = 1`` this is
    ``UniformTimeSampler(eps=low)``'s formula, so the two give the same times
    and leave the generator in the same state, bit for bit (tested).
    ``low = high`` gives that time; the random numbers are still drawn.
    ``(1, 1)`` gives ``t = 1``: under the linear schedule ``alpha_t = 1 - t``
    (``LogLinearInterpolatingSchedule(eps=0)``, the schedule of
    ``bd3lm_method``) every token is masked and the weight is 1, the full
    masking under which the block-size-1 loss is the autoregressive one per
    scored token (Sec. 4.2); another schedule need not mask every token at
    ``t = 1``.

    Args:
        low: Smallest time, in ``(0, 1]``; its float32 rounding must also be
            positive (the MDLM weight is undefined at ``t = 0``).
        high: Largest time, in ``[low, 1]``.
        low_discrepancy: Stratify the times of one call (see
            ``UniformTimeSampler``).
        independent_strata: Draw within each stratum independently (the
            default here: the publisher's way of drawing the block times;
            needs ``low_discrepancy``).
        permute_strata: Assign the strata to the times by a permutation drawn
            at each call instead of stratum ``i`` to time ``i``, as in
            ``UniformTimeSampler`` (needs ``independent_strata``). Left out of
            the configuration when it is ``False``. ``BlockDiffusionObjective``
            permutes its cells itself when a row has more than one block;
            there this leaves the distribution of the cells' times as it is
            and draws one more permutation. With one block per row it gives
            each row a time uniform over the range whatever its position, as
            for ``MDLMObjective``.

    Raises:
        ValueError: If the range is not ``0 < low <= high <= 1`` (or ``low``
            rounds to 0 in float32), ``independent_strata`` is set without
            ``low_discrepancy``, or ``permute_strata`` without
            ``independent_strata``.
        TypeError: If ``permute_strata`` is not a ``bool``.
    """

    # Added after configurations were saved; False is the earlier behaviour.
    _config_omitted_defaults = ("permute_strata",)

    def __init__(
        self,
        low: float,
        high: float,
        low_discrepancy: bool = True,
        independent_strata: bool = True,
        permute_strata: bool = False,
    ) -> None:
        low32 = float(torch.tensor(low, dtype=torch.float32, device="cpu"))
        if not (0 < low <= high <= 1 and low32 > 0):
            raise ValueError(
                f"the range must satisfy 0 < low <= high <= 1 with low positive in "
                f"float32, got low {low} and high {high}"
            )
        if independent_strata and not low_discrepancy:
            raise ValueError(
                "independent_strata needs low_discrepancy (it is a way of "
                "stratifying the times)"
            )
        self.low = low
        self.high = high
        self.low_discrepancy = low_discrepancy
        self.independent_strata = independent_strata
        self.permute_strata = _checked_permute_strata(
            permute_strata, independent_strata
        )

    def sample(
        self,
        batch_size: int,
        *,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Return times ``[batch_size]`` float32 in ``[low, high]``.

        Raises:
            ValueError: With ``low_discrepancy``, if ``batch_size`` is at least
                ``2^29``.
        """
        width = self.high - self.low
        if not self.low_discrepancy:
            u = torch.rand(batch_size, generator=generator, device=device)
            return self.low + width * u
        if batch_size >= _MAX_STRATIFIED_BATCH:
            raise ValueError(
                f"batch_size must be below 2^29 for the stratified times (B u_0 "
                f"exact in float64), got {batch_size}"
            )
        if self.independent_strata:
            draws = torch.rand(
                batch_size, generator=generator, device=device, dtype=torch.float32
            )
            strata = _strata(
                batch_size, self.permute_strata, device=device, generator=generator
            )
            # MPS has no float64: compute there on the CPU and move the result.
            work = torch.device("cpu") if draws.device.type == "mps" else draws.device
            moved = draws.to(work)
            index = _stratum_index(moved, strata)
            t = self.low + width * (index + moved.double()) / batch_size
            return t.to(dtype=torch.float32, device=draws.device)
        offset = torch.rand(1, generator=generator, device=device, dtype=torch.float32)
        work = torch.device("cpu") if offset.device.type == "mps" else offset.device
        strata, fraction = _stratified_positions(offset.to(work), batch_size)
        u = (strata + fraction) / batch_size
        t = self.low + width * u
        return t.to(dtype=torch.float32, device=offset.device)


@register("logit_normal")
class LogitNormalTimeSampler(TimeSampler):
    """Draw ``t = eps + (1 - eps) sigmoid(mean + std n)`` with ``n`` standard normal.

    The logit-normal distribution of times of Esser et al. (2024), "Scaling
    Rectified Flow Transformers for High-Resolution Image Synthesis" (eq. 19:
    ``u ~ N(m, s)`` mapped through the logistic function), whose time runs
    like this library's (``t = 0`` is data); ``mean = 0``, ``std = 1``, the
    default, ranked best there. A positive ``mean`` puts more times near ``t =
    1`` (noise): ELF's setting ``(-1.5, 0.8)``, written for a time where ``t =
    1`` is data, is ``mean = 1.5``, ``std = 0.8`` here. The affine map onto
    ``[eps, 1]`` keeps ``t`` away from 0, like ``UniformTimeSampler``'s
    ``eps``; the distribution is therefore not exactly the untruncated one.

    ``n = Phi^-1(u)`` with ``u`` drawn as ``UniformTimeSampler`` draws it:
    stratified by one offset shared by the batch (``low_discrepancy``, the
    default) or independently. The time is computed in float64 and rounded
    once to float32, so the returned times lie in ``[eps32, 1]`` (``u = 0``
    gives ``eps``; a time can round up to 1). As for the uniform sampler, the
    stratified times of a batch are not independent.

    Args:
        mean: Location of the normal before the logistic map, finite.
        std: Its standard deviation, finite and positive.
        eps: Smallest time, in ``(0, 1)``, whose float32 rounding must also be
            strictly between 0 and 1.
        low_discrepancy: Stratify the batch.

    Raises:
        ValueError: If ``mean`` or ``std`` is not finite, ``std`` is not
            positive, or ``eps`` or its float32 rounding is not strictly
            between 0 and 1.
    """

    def __init__(
        self,
        mean: float = 0.0,
        std: float = 1.0,
        eps: float = 1e-3,
        low_discrepancy: bool = True,
    ) -> None:
        if not math.isfinite(mean):
            raise ValueError(f"mean must be finite, got {mean}")
        if not (math.isfinite(std) and std > 0):
            raise ValueError(f"std must be finite and positive, got {std}")
        self._uniform = UniformTimeSampler(eps=eps, low_discrepancy=low_discrepancy)
        self.mean = mean
        self.std = std
        self.eps = eps
        self.low_discrepancy = low_discrepancy

    def sample(
        self,
        batch_size: int,
        *,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Return times ``[batch_size]`` float32 in ``[eps32, 1]`` (see the class).

        Raises:
            ValueError: With ``low_discrepancy``, if ``batch_size`` is at least
                ``2^29``.
        """
        u = _positions(self.low_discrepancy, batch_size, device, generator)
        n = torch.special.ndtri(u)
        t = self.eps + (1 - self.eps) * torch.sigmoid(self.mean + self.std * n)
        return t.to(dtype=torch.float32, device=device)


@register("logit_normal_mixture")
class LogitNormalMixtureTimeSampler(TimeSampler):
    """A logit-normal body with a uniform tail at each end, on ``[eps, 1]``.

    The time distribution of FLUNG (Abdessaied et al., 2026, "Towards Training
    Your Language Flow Model from Scratch", equation (11)), whose time runs
    like this library's (``t = 0`` is data, ``t = 1`` is noise)::

        t' ~ w_b sigmoid(N(mean, std^2)) + w_hi U[start, 1] + w_lo U[0, end]

    with ``w_hi = noisy_tail_weight``, ``start = noisy_tail_start``, ``w_lo =
    clean_tail_weight``, ``end = clean_tail_end`` and ``w_b = 1 - w_hi -
    w_lo``. The defaults are the paper's (its Appendix A: ``s = 0.40``,
    ``alpha_hi = alpha_lo = 0.05``, ``t_hi = 0.55``, ``t_lo = 0.2``). The
    paper centres the body at the band at and above its decodability boundary
    ``t*`` and gives only how the mean moves with the embedding scale
    (``mu(c) = mu_ref + ln(c / sqrt(D))``), not the reference mean
    ``mu_ref``, so ``mean`` has no default; ``mean = logit(t*)``, with ``t*`` from
    :func:`dlmkit.functional.gaussian.decodability_boundary`, is one choice.
    As for ``LogitNormalTimeSampler``, ``t = eps + (1 - eps) t'`` keeps ``t``
    away from 0, so the distribution is not exactly the paper's.

    One position ``u`` in ``[0, 1)`` gives one time. ``[0, 1)`` is cut into
    the clean tail's ``[0, w_lo)``, the body's ``[w_lo, 1 - w_hi)`` and the
    noisy tail's ``[1 - w_hi, 1)``, and ``u`` is mapped linearly within its
    part onto that part's distribution (through ``Phi^-1`` and the logistic
    function for the body). A uniform ``u`` therefore gives a draw of the
    mixture. ``u`` is drawn as ``LogitNormalTimeSampler`` draws it: stratified
    by one offset shared by the batch (``low_discrepancy``, the default) or
    independently. Stratified, a batch of ``B`` has ``floor`` or ``ceil`` of
    ``B`` times each weight in each part, one position in each of the ``B``
    strata of ``[0, 1)``, and its times are not independent. The time is
    computed in float64 and rounded once to float32, so the returned times
    lie in ``[eps32, 1]``. Without tails it draws as ``LogitNormalTimeSampler``
    with the same arguments.

    Args:
        mean: Location of the body's normal before the logistic map, finite.
        std: Its standard deviation, finite and positive.
        noisy_tail_weight: Weight of the uniform tail at the noisy end, in
            ``[0, 1)``.
        noisy_tail_start: Start of that tail, in ``[0, 1)``.
        clean_tail_weight: Weight of the uniform tail at the clean end, in
            ``[0, 1)``; the two weights sum to less than 1.
        clean_tail_end: End of that tail, in ``(0, 1]``.
        eps: Smallest time, in ``(0, 1)``, whose float32 rounding must also be
            strictly between 0 and 1.
        low_discrepancy: Stratify the batch.

    Raises:
        ValueError: If an argument is out of its range, or the weights of the
            tails sum to 1 or more.
    """

    def __init__(
        self,
        mean: float,
        std: float = 0.4,
        noisy_tail_weight: float = 0.05,
        noisy_tail_start: float = 0.55,
        clean_tail_weight: float = 0.05,
        clean_tail_end: float = 0.2,
        eps: float = 1e-3,
        low_discrepancy: bool = True,
    ) -> None:
        # The body's arguments and eps are checked as for the plain sampler.
        LogitNormalTimeSampler(mean, std, eps, low_discrepancy)
        for name, weight in (
            ("noisy_tail_weight", noisy_tail_weight),
            ("clean_tail_weight", clean_tail_weight),
        ):
            if not 0 <= weight < 1:
                raise ValueError(f"{name} must be in [0, 1), got {weight}")
        if not noisy_tail_weight + clean_tail_weight < 1:
            raise ValueError(
                f"the tails' weights must sum to less than 1, got "
                f"{noisy_tail_weight} + {clean_tail_weight}"
            )
        if not 0 <= noisy_tail_start < 1:
            raise ValueError(
                f"noisy_tail_start must be in [0, 1), got {noisy_tail_start}"
            )
        if not 0 < clean_tail_end <= 1:
            raise ValueError(f"clean_tail_end must be in (0, 1], got {clean_tail_end}")
        self.mean = mean
        self.std = std
        self.noisy_tail_weight = noisy_tail_weight
        self.noisy_tail_start = noisy_tail_start
        self.clean_tail_weight = clean_tail_weight
        self.clean_tail_end = clean_tail_end
        self.eps = eps
        self.low_discrepancy = low_discrepancy

    def sample(
        self,
        batch_size: int,
        *,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Return times ``[batch_size]`` float32 in ``[eps32, 1]`` (see the class).

        Raises:
            ValueError: With ``low_discrepancy``, if ``batch_size`` is at least
                ``2^29``.
        """
        u = _positions(self.low_discrepancy, batch_size, device, generator)
        low = self.clean_tail_weight
        high = 1 - self.noisy_tail_weight
        body = ((u - low) / (high - low)).clamp(0, 1)
        t = torch.sigmoid(self.mean + self.std * torch.special.ndtri(body))
        if self.clean_tail_weight > 0:
            clean = self.clean_tail_end * u / self.clean_tail_weight
            t = torch.where(u < low, clean, t)
        if self.noisy_tail_weight > 0:
            start = self.noisy_tail_start
            noisy = start + (1 - start) * (u - high) / self.noisy_tail_weight
            t = torch.where(u >= high, noisy, t)
        t = self.eps + (1 - self.eps) * t
        return t.to(dtype=torch.float32, device=device)


def _positions(
    low_discrepancy: bool,
    batch_size: int,
    device: torch.device,
    generator: torch.Generator | None,
) -> Tensor:
    """``u`` in ``[0, 1)``, float64, on the device of the computation."""
    if not low_discrepancy:
        u = torch.rand(batch_size, generator=generator, device=device)
        return u.double() if u.device.type != "mps" else u.cpu().double()
    if batch_size >= _MAX_STRATIFIED_BATCH:
        raise ValueError(
            f"batch_size must be below 2^29 for the stratified times (B u_0 "
            f"exact in float64), got {batch_size}"
        )
    offset = torch.rand(1, generator=generator, device=device, dtype=torch.float32)
    work = torch.device("cpu") if offset.device.type == "mps" else offset.device
    strata, fraction = _stratified_positions(offset.to(work), batch_size)
    return (strata + fraction) / batch_size


# A float32 offset has 24 significant bits, so B u_0 is exact in float64
# (53 bits) for B below 2^29.
_MAX_STRATIFIED_BATCH = 2**29


def _stratified_positions(offset: Tensor, batch_size: int) -> tuple[Tensor, Tensor]:
    """The strata and the shared fraction of ``u_i = (u_0 + i / B) mod 1``.

    With ``B u_0 = k_0 + f``, ``k_0`` an integer and ``f`` in ``[0, 1)``,
    ``u_i = (k_i + f) / B`` with ``k_i = (k_0 + i) mod B``. Returns the strata
    ``k_i`` (long, ``[B]``) and ``f`` (float64, ``[1]``), on ``offset``'s
    device. The strata are a rotation of ``0, ..., B - 1`` by construction,
    whatever the rounding. ``f`` is exact, so that ``(k_i + f) / B`` equals
    ``(u_0 + i / B) mod 1`` in exact arithmetic, when ``B u_0`` is exact in
    float64: for a float32 ``u_0`` (24 significant bits) and ``B < 2^29``.

    Args:
        offset: ``u_0``, float32, shape ``[1]``, in ``[0, 1)``.
        batch_size: ``B``, below ``2^29``.

    Raises:
        TypeError: If ``offset`` is not float32, for which ``B u_0`` need not
            be exact.
    """
    if offset.dtype != torch.float32:
        raise TypeError(f"offset must be float32, got {offset.dtype}")
    scaled = offset.double() * batch_size
    first = torch.floor(scaled)
    # Exact: scaled and its floor are within a factor of 2 of each other
    # (or the floor is 0).
    fraction = scaled - first
    position = torch.arange(batch_size, device=offset.device)
    strata = (first.long() + position) % batch_size
    return strata, fraction


# Fewer steps than 2^23, as for LinearTimeGrid(t_end=0): the float32 grid
# points i / T are then distinct, and round(t * T) recovers i exactly.
_MAX_STEPS = 2**23


@register("discrete")
class DiscreteTimeSampler(TimeSampler):
    """Draw D3PM's discrete times ``t = i / T``, ``i`` uniform on ``{1, ..., T}``.

    The times of the discrete-time bound of ``D3PMObjective``
    (``docs/discrete-diffusion.md``, 5.2): step ``i`` goes from ``t_i = i /
    T`` to ``t_{i-1} = (i - 1) / T``. Each time is computed as ``i / T`` in
    float64 and rounded once to float32, so ``round(t * T)`` gives ``i`` back
    exactly; ``i = T`` gives exactly ``1``.

    What is uniform. Without ``low_discrepancy`` the indices are independent
    and uniform. With it, the batch is stratified and each sequence's index is
    still uniform on ``{1, ..., T}`` whatever its position in the batch: a
    random permutation ``k`` of the batch and an independent uniform ``r_b``
    in ``{0, ..., T - 1}`` give the cell ``c_b = k(b) T + r_b``, uniform on
    ``{0, ..., B T - 1}``, and ``i_b = floor(c_b / B) + 1``, uniform on
    ``{1, ..., T}`` since each index has ``B`` cells. The cells of a batch fall
    in ``B`` different blocks of ``T`` consecutive cells, so the indices of a
    batch cover ``{1, ..., T}`` evenly (with ``B`` dividing ``T``, one index in
    each block of ``T / B`` consecutive indices). The indices of a batch are
    then not independent. Even coverage need not lower the variance of the
    loss of a given batch: the sequences differ, and the permutation decides
    which sequence gets which part of the grid. Assigning stratum ``b`` to
    sequence ``b`` instead would cover the grid as evenly, but each sequence's
    index would then be uniform only within its stratum, not on the grid.

    So in both modes each sequence's time is uniform on the grid, and
    ``D3PMObjective``'s estimate ``L_prior + T l_i`` of each sequence's bound
    is unbiased; its batch sum is unbiased for any fixed batch, in any order.

    ``D3PMObjective`` accepts this class only, not a subclass. It does not
    detect a replacement set on an instance (such as an instance attribute
    ``sample``) or a change to ``num_steps`` or ``low_discrepancy`` after the
    objective is built.

    Args:
        num_steps: ``T``, an integer of at least one and below ``2^23``.
        low_discrepancy: Stratify the batch as described above.

    Raises:
        TypeError: If ``num_steps`` is not an integer or ``low_discrepancy``
            is not a ``bool``.
        ValueError: If ``num_steps`` is below one or at least ``2^23``.
    """

    def __init__(self, num_steps: int, low_discrepancy: bool = True) -> None:
        num_steps = positive_int("num_steps", num_steps)
        if num_steps >= _MAX_STEPS:
            raise ValueError(f"num_steps must be below 2^23, got {num_steps}")
        if not isinstance(low_discrepancy, bool):
            raise TypeError(
                f"low_discrepancy must be a bool, got {type(low_discrepancy).__name__}"
            )
        self.num_steps = num_steps
        self.low_discrepancy = low_discrepancy

    def sample(
        self,
        batch_size: int,
        *,
        device: torch.device,
        generator: torch.Generator | None = None,
    ) -> Tensor:
        """Return times ``[batch_size]`` float32, each ``float32(i / T)``."""
        i = _discrete_indices(
            self.num_steps,
            self.low_discrepancy,
            batch_size,
            device=device,
            generator=generator,
        )
        return (i.double() / self.num_steps).float()


def _discrete_indices(
    num_steps: int,
    low_discrepancy: bool,
    batch_size: int,
    *,
    device: torch.device,
    generator: torch.Generator | None,
) -> Tensor:
    """The indices ``i`` of ``DiscreteTimeSampler``, long, in ``[1, T]``.

    With ``low_discrepancy`` the permutation is drawn first, then the
    offsets; without it, the indices directly.
    """
    if not low_discrepancy:
        return torch.randint(
            1, num_steps + 1, (batch_size,), generator=generator, device=device
        )
    order = torch.randperm(batch_size, generator=generator, device=device)
    offset = torch.randint(
        0, num_steps, (batch_size,), generator=generator, device=device
    )
    return (order * num_steps + offset) // batch_size + 1
