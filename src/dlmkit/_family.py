"""Checks shared by the components of the discrete diffusion family (private).

The components that depend on ``HasInterpolatingMarginal`` (the generic
ancestral sampler and the D3PM and score entropy objectives) call
:func:`check_interpolating_components` from their ``check``, after
``super().check(...)`` has checked their declarations, and
:func:`check_prior_log_probs` on the ``log pi`` they get from the process at
run time. The components that read ``log_score`` instead (the score entropy
objective with ``score_from="log_score"`` and the analytic sampler) call
:func:`check_log_score_components`.
"""

import math
from typing import cast

import torch
from torch import Tensor

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.functional.interpolating import _log_pi
from dlmkit.protocols import (
    HasInterpolatingMarginal,
    HasMaskingSchedule,
    declared_guarantees,
    satisfies,
)
from dlmkit.schedules.interpolating import LogLinearInterpolatingSchedule

_SCHEDULE_METHODS = ("alpha", "alpha_prime", "one_minus_alpha")
"""The methods of ``LogLinearInterpolatingSchedule`` the family relies on."""


def check_interpolating_components(
    consumer: object, *, process: object, parameterization: object
) -> None:
    """Reject the combinations that the family's declarations cannot express.

    In this order:

    (c) the process's schedule is a subclass of ``LogLinearInterpolatingSchedule``
        whose class overrides ``alpha``, ``alpha_prime`` or
        ``one_minus_alpha``: the family's guarantees hold for the log-linear
        schedule only. An override set on the instance, and any change made
        after the check, are not detected: like the other checks between
        components, it runs when the model is built, a component is
        assigned or ``sample`` starts, and trusts the components after that.
    (a) the process satisfies ``HasMaskingSchedule`` (it is absorbing), and
        the parameterization does not list ``"zero_mask_probability"`` in its
        ``guarantees``.

    Call it after the consumer's declarations are checked, so that the
    process is known to satisfy ``HasInterpolatingMarginal``.

    Raises:
        IncompatibleComponentsError: Naming the consumer, the component and
            what it lacks.
        TypeError: If the parameterization's ``guarantees`` is malformed.
        ValueError: If it names an unknown guarantee.
    """
    name = type(consumer).__name__
    process_name = type(process).__name__
    _check_schedule_class(consumer, process=process)
    if satisfies(process, HasMaskingSchedule) and (
        "zero_mask_probability" not in declared_guarantees(parameterization)
    ):
        raise IncompatibleComponentsError(
            f"{name} with the absorbing process {process_name} requires a "
            "parameterization that guarantees zero_mask_probability, but "
            f"{type(parameterization).__name__} does not declare it in "
            "`guarantees`"
        )


def _check_schedule_class(consumer: object, *, process: object) -> None:
    """(c): the schedule's class does not override a log-linear method."""
    name = type(consumer).__name__
    # The caller has checked the protocol; the cast is for the type checker.
    schedule_class = type(cast(HasInterpolatingMarginal, process).schedule)
    for method in _SCHEDULE_METHODS:
        if getattr(schedule_class, method) is not getattr(
            LogLinearInterpolatingSchedule, method
        ):
            raise IncompatibleComponentsError(
                f"{name} handles the log-linear schedule "
                "LogLinearInterpolatingSchedule only, but the schedule of "
                f"{type(process).__name__}, "
                f"{schedule_class.__name__}, overrides {method}"
            )


def check_log_score_components(
    consumer: object, *, process: object, objective: bool
) -> None:
    """The family's checks for a component that reads ``log_score``.

    (c) as in :func:`check_interpolating_components`, but not (a): a score
    has no mask probability to guarantee (the mask column at a masked
    position is the diagonal, which is not read). For an objective
    (``objective=True``) also the end of the schedule, computed in float64
    at ``t = 1``: ``alpha(1)`` positive with a finite log, and
    ``one_minus_alpha(1)`` below 1. This rejects ``eps = 0`` and an ``eps``
    so small that rounding makes ``alpha(1)`` 0; a conservative rule (the
    score entropy has a finite limit at ``alpha_1 = 0`` for some scores), not
    a claim that ``eps = 0`` is impossible.

    Call it after the consumer's declarations are checked, so that the
    process is known to satisfy ``HasInterpolatingMarginal``.

    Raises:
        IncompatibleComponentsError: Naming the consumer, the component and
            what it lacks.
    """
    _check_schedule_class(consumer, process=process)
    if not objective:
        return
    name = type(consumer).__name__
    schedule = cast(HasInterpolatingMarginal, process).schedule
    one = torch.ones(1, dtype=torch.float64)
    alpha_1 = float(schedule.alpha(one)[0])
    rest_1 = float(schedule.one_minus_alpha(one)[0])
    where = f"the schedule of {type(process).__name__}"
    if not (alpha_1 > 0 and math.isfinite(math.log(alpha_1))):
        raise IncompatibleComponentsError(
            f"{name} reads a log-score and needs alpha(1) > 0 with a finite log, "
            f"computed in float64, but {where} gives alpha(1) = {alpha_1} "
            "(eps = 0, or an eps that rounds away); use an eps above 0 that "
            "float64 resolves, such as the default 1e-3"
        )
    if not rest_1 < 1:
        raise IncompatibleComponentsError(
            f"{name} reads a log-score and needs one_minus_alpha(1) < 1, "
            f"computed in float64, but {where} gives one_minus_alpha(1) = {rest_1}"
        )


def check_prior_log_probs(
    consumer: object,
    *,
    process: object,
    log_pi: object,
    vocab_size: int,
    dtype: torch.dtype,
) -> None:
    """Check what ``process.prior_log_probs`` returned against promise 4.

    ``HasInterpolatingMarginal`` promises that ``pi`` is the point mass on
    ``mask_token_id`` when the process also satisfies ``HasMaskingSchedule``,
    and uniform over the ``vocab_size`` states otherwise (its promise 4).
    The components rely on it, so a return value that breaks it is rejected;
    so is one of another shape or dtype than asked for. (The
    family's functions check that it is on the device of the tokens.) Only
    the return value is checked: the distribution ``corrupt`` draws from is
    not.

    Raises:
        ValueError: Naming the consumer, the process and what differs.
    """
    where = f"{type(consumer).__name__}: {type(process).__name__}.prior_log_probs"
    if not isinstance(log_pi, Tensor):
        raise ValueError(f"{where} must return a tensor, got {type(log_pi).__name__}")
    if log_pi.shape != (vocab_size,) or log_pi.dtype != dtype:
        raise ValueError(
            f"{where} must return [{vocab_size}] {dtype}, got "
            f"{list(log_pi.shape)} {log_pi.dtype}"
        )
    try:
        _, point = _log_pi(log_pi, log_pi.device)
    except ValueError as error:
        raise ValueError(f"{where} returned an invalid prior: {error}") from None
    if satisfies(process, HasMaskingSchedule):
        mask_token_id = process.mask_token_id
        if point != mask_token_id:
            got = "a uniform prior" if point is None else f"a point mass on {point}"
            raise ValueError(
                f"{where} must return the point mass on mask_token_id "
                f"{mask_token_id}, since the process satisfies HasMaskingSchedule, "
                f"got {got}"
            )
    elif point is not None:
        raise ValueError(
            f"{where} must return the uniform prior, since the process does not "
            f"satisfy HasMaskingSchedule, got a point mass on {point}"
        )
