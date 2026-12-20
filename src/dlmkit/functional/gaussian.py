"""Math of Gaussian diffusion over continuous states.

Conventions: states ``[B, L, D]`` (any shape with the batch first works);
per-sequence quantities (``alpha``, ``sigma``) are ``[B]`` and broadcast over
the remaining dimensions. The formulas, their sources and their numerical
checks are in ``docs/continuous-diffusion.md``.
"""

import math
from typing import SupportsFloat

import torch
from torch import Tensor

from dlmkit import _devices
from dlmkit._dtypes import to_module_input
from dlmkit._time_shapes import (
    PER_ROW_KINDS,
    against,
    infer_layout,
    layout_of,
    read_times,
)
from dlmkit._validation import check_vocab_size, nonnegative_finite, positive_int

__all__ = [
    "decodability_boundary",
    "elf_flow_step",
    "elf_guidance_scale",
    "elf_guided_velocity",
    "elf_renoise",
    "elf_renoise_time",
    "elf_time_grid",
    "elf_velocity",
    "expected_embedding",
    "flung_backtrack",
    "gaussian_corrupt",
    "gaussian_posterior",
    "sample_elf_guidance_scale",
    "sample_logit_normal",
    "velocity_from_x0",
    "velocity_loss_weight",
    "x0_from_velocity",
]

_FLOATS = (torch.float32, torch.float64)


def _per_sequence(value: Tensor, like: Tensor) -> Tensor:
    """Reshape ``[B]`` to ``[B, 1, ..., 1]`` so it broadcasts against ``like``."""
    return value.reshape(-1, *([1] * (like.dim() - 1)))


def gaussian_corrupt(
    x0: Tensor,
    alpha: Tensor,
    sigma: Tensor,
    *,
    generator: torch.Generator | None = None,
) -> tuple[Tensor, Tensor]:
    """Sample ``x_t = alpha x0 + sigma noise`` with standard normal ``noise``.

    Args:
        x0: Clean states, ``[B, ...]``.
        alpha: Scale of the data, a tensor: a single value (one element,
            such as ``torch.tensor(0.5)``), one per row (``[B]``) or one per
            position (``[B, L]``), read by the time-shape rule
            (``docs/concepts/attention-structure.md``, "The shape of a
            time").
        sigma: Standard deviation of the noise, a tensor of the same kinds.
            ``alpha`` and ``sigma`` may mix a single value with one per row
            or one per position; those that are not single must be of one
            kind.
        generator: Random number generator.

    Returns:
        ``(x_t, noise)``, both shaped like ``x0``. The noise is drawn in the
        dtype of ``x0``. ``x_t`` is computed with the usual type promotion of
        ``alpha``, ``sigma`` and ``x0``. When ``x0`` is bf16 or fp16 (whose
        products with float32 coefficients promote to float32), ``x_t`` is
        then rounded once to the dtype of ``x0``, so that a low-precision
        state stays in its precision on its way to the network. A float32 or
        float64 ``x0`` keeps the promoted dtype (float64 coefficients give a
        float64 ``x_t``).

    Raises:
        TypeError: If ``alpha`` or ``sigma`` is not a tensor (a Python
            number included).
        ValueError: If ``alpha`` or ``sigma`` has another shape, or the two
            are of different kinds and neither is single.
    """
    # The shapes are checked before the noise is drawn, so a refused call
    # leaves the generator as it was.
    _, read = read_times({"alpha": alpha, "sigma": sigma}, *layout_of(x0))
    alpha_, sigma_ = against(read["alpha"], x0), against(read["sigma"], x0)
    noise = torch.randn(x0.shape, generator=generator, device=x0.device, dtype=x0.dtype)
    xt = alpha_ * x0 + sigma_ * noise
    return to_module_input(xt, x0.dtype), noise


def gaussian_posterior(
    x0_pred: Tensor,
    xt: Tensor,
    alpha_s: Tensor,
    sigma_s: Tensor,
    alpha_t: Tensor,
    sigma_t: Tensor,
) -> tuple[Tensor, Tensor]:
    """Mean and standard deviation of ``q(x_s | x_t, x_0)`` for ``s < t``.

    With ``alpha_ts = alpha_t / alpha_s`` and
    ``sigma_ts^2 = sigma_t^2 - alpha_ts^2 sigma_s^2`` (the transition
    ``x_t = alpha_ts x_s + sigma_ts noise``), the posterior is Gaussian with

    - mean ``(alpha_ts sigma_s^2 x_t + alpha_s sigma_ts^2 x_0) / sigma_t^2``,
    - variance ``sigma_ts^2 sigma_s^2 / sigma_t^2``.

    Supported range: ``0 <= s < t <= 1`` with ``alpha_s > 0`` and
    ``sigma_t > 0``. This covers every step of an ancestral sampler from
    ``t = 1`` down to ``s = 0``: at ``sigma_s = 0`` (``s = 0``) the mean is
    ``x_0`` and the standard deviation is exactly zero. ``alpha_t`` may be zero
    (``t = 1``). Rounding can make ``sigma_ts^2`` slightly negative when ``s`` is
    close to ``t``; it is clamped to zero.

    Precision: ``sigma_ts^2`` is a difference of nearly equal terms when ``s``
    is close to ``t``. Its relative error is about the inputs' rounding error
    divided by the step: with float32 schedule values, the standard deviation
    of a 100,000-step cosine grid is off by up to 6e-3, and no rearrangement
    of the formula helps, because the float32 values themselves no longer
    determine the difference. Pass float64 schedule values when the variance
    matters at many steps (error about 1e-11 at 100,000 steps);
    ``GaussianAncestralSampler(..., float64_posterior=True)`` does.

    Gradients: ``std`` is the square root of the variance, and where the
    variance is zero its derivative is infinite while the variance's is zero,
    which makes the gradient of ``std`` ``nan``. That happens at
    ``sigma_s = 0``, for every schedule input, and where ``sigma_ts^2``
    rounds to zero or below and is clamped (``s`` at or very close to ``t``),
    for some of them. The gradients of ``std`` are finite where
    ``sigma_s > 0`` and ``sigma_ts^2 > 0``; those of ``mean`` are finite
    throughout the supported range. The samplers call this without gradients;
    a caller that differentiates through ``std`` must stay where both are
    positive.

    Args:
        x0_pred: Predicted clean state, ``[B, ...]``.
        xt: State at time ``t``, ``[B, ...]``.
        alpha_s: ``alpha(s)``, ``[B]``.
        sigma_s: ``sigma(s)``, ``[B]``.
        alpha_t: ``alpha(t)``, ``[B]``.
        sigma_t: ``sigma(t)``, ``[B]``.

    Returns:
        ``(mean, std)``: ``mean`` shaped like ``xt``, ``std`` ``[B, 1, ..., 1]``.

    Raises:
        TypeError: If a schedule value is not a tensor (a Python number
            included).
        ValueError: If a schedule value is not one per row (``[B]`` or a
            single value, one element); a time per position is not taken.
    """
    _, read = read_times(
        {
            "alpha_s": alpha_s,
            "sigma_s": sigma_s,
            "alpha_t": alpha_t,
            "sigma_t": sigma_t,
        },
        *layout_of(xt),
        accept=PER_ROW_KINDS,
        function="gaussian_posterior",
    )
    alpha_s, sigma_s, alpha_t, sigma_t = (
        read[name] for name in ("alpha_s", "sigma_s", "alpha_t", "sigma_t")
    )
    alpha_s, sigma_s = _per_sequence(alpha_s, xt), _per_sequence(sigma_s, xt)
    alpha_t, sigma_t = _per_sequence(alpha_t, xt), _per_sequence(sigma_t, xt)
    alpha_ts = alpha_t / alpha_s
    var_ts = (sigma_t**2 - alpha_ts**2 * sigma_s**2).clamp_min(0)
    mean = (alpha_ts * sigma_s**2 * xt + alpha_s * var_ts * x0_pred) / sigma_t**2
    std = (var_ts * sigma_s**2 / sigma_t**2).sqrt()
    return mean, std


def _states(x0: object, xt: object, first: str = "x0") -> tuple[Tensor, Tensor]:
    for name, value in ((first, x0), ("xt", xt)):
        if not isinstance(value, Tensor):
            raise TypeError(f"{name} must be a tensor, got {type(value).__name__}")
        if not value.is_floating_point():
            raise TypeError(f"{name} must be floating point, got {value.dtype}")
        if value.dtype not in _FLOATS:
            raise ValueError(
                f"{name} must be torch.float32 or torch.float64, got {value.dtype}"
            )
    assert isinstance(x0, Tensor) and isinstance(xt, Tensor)
    if x0.dtype != xt.dtype:
        raise ValueError(
            f"{first} and xt must have the same dtype, got {x0.dtype} and {xt.dtype}"
        )
    if x0.shape != xt.shape or xt.dim() < 1:
        raise ValueError(
            f"{first} and xt must have the same shape [B, ...], got "
            f"{tuple(x0.shape)} and {tuple(xt.shape)}"
        )
    if x0.device != xt.device:
        raise ValueError(f"{first} is on {x0.device}, but xt is on {xt.device}")
    return x0, xt


def _row_values(name: str, value: Tensor, states: Tensor) -> Tensor:
    """``value`` as ``[B]``: a single value or one per row, read by the
    time-shape rule (``docs/concepts/attention-structure.md``); one per
    position is refused."""
    _, read = read_times({name: value}, *layout_of(states), accept=PER_ROW_KINDS)
    return read[name].expand(states.shape[0])


def _quantity(name: str, value: object, xt: Tensor) -> Tensor:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a tensor, got {type(value).__name__}")
    if not value.is_floating_point():
        raise TypeError(f"{name} must be floating point, got {value.dtype}")
    value = _row_values(name, value, xt)
    if value.device != xt.device:
        raise ValueError(f"{name} is on {value.device}, but xt is on {xt.device}")
    quantity = value.to(xt.dtype)
    bad = ~torch.isfinite(quantity)
    if bool(bad.any()):
        i = int(bad.nonzero()[0, 0])
        raise ValueError(
            f"{name} must be finite, got {name}[{i}] = {quantity[i].item()}"
        )
    return quantity


def _positive(name: str, quantity: Tensor) -> None:
    bad = ~(torch.isfinite(quantity) & (quantity > 0))
    if bool(bad.any()):
        i = int(bad.nonzero()[0, 0])
        raise ValueError(
            f"{name} must be positive and finite, got {name}[{i}] = "
            f"{quantity[i].item()}"
        )


def velocity_from_x0(
    x0: Tensor,
    xt: Tensor,
    alpha: Tensor,
    sigma: Tensor,
    alpha_prime: Tensor,
    sigma_prime: Tensor,
) -> Tensor:
    """The velocity ``dx_t / dt`` implied by a prediction of ``x_0``.

    For ``x_t = alpha x_0 + sigma noise``, the velocity of the path is ``u =
    alpha' x_0 + sigma' noise``. With ``noise = (x_t - alpha x_0) / sigma``
    this is

    ``u = (sigma' x_t - D x_0) / sigma``, ``D = alpha sigma' - alpha' sigma``.

    With ``x0`` the posterior mean ``E[x_0 | x_t]``, ``u`` is the velocity of
    the probability-flow ODE of the forward process (Song et al., 2021,
    "Score-Based Generative Modeling through Stochastic Differential
    Equations", eq. 13, with the score from Tweedie's formula), and the
    marginal velocity of conditional flow matching on the Gaussian path
    (Lipman et al., 2023, "Flow Matching for Generative Modeling", eq. 15,
    whose time runs the other way: their velocity is ``-u``). The formula
    does not divide by ``alpha``, so it holds at ``alpha = 0`` (``t = 1`` of
    the cosine schedule), where the SDE form ``f x - g^2 s / 2`` is singular;
    it divides by ``sigma``, so it is not defined at ``t = 0``.

    Checks at the entrance: a non-tensor argument is ``TypeError``; ``x0`` and
    ``xt`` are floating point (else ``TypeError``), float32 or float64 with
    the same dtype, shape ``[B, ...]`` and device (else ``ValueError``); the
    four schedule quantities are floating point (else ``TypeError``) of shape
    ``[B]`` on the same device (else ``ValueError``) and are converted to the
    dtype of ``xt``. Every converted quantity must be finite, and ``sigma``
    and ``D`` (computed after the conversion) positive, else ``ValueError``
    naming the first offending entry. The values of ``x0`` and ``xt`` are not
    checked.

    Computes with autocast disabled in the dtype of ``xt`` and returns that
    dtype, shaped like ``xt``.

    Args:
        x0: Predicted clean state, ``[B, ...]``.
        xt: State at time ``t``, ``[B, ...]``.
        alpha: ``alpha(t)``, ``[B]``.
        sigma: ``sigma(t)``, ``[B]``.
        alpha_prime: ``alpha'(t)``, ``[B]``.
        sigma_prime: ``sigma'(t)``, ``[B]``.
    """
    x0, xt = _states(x0, xt)
    a = _quantity("alpha", alpha, xt)
    s = _quantity("sigma", sigma, xt)
    a_prime = _quantity("alpha_prime", alpha_prime, xt)
    s_prime = _quantity("sigma_prime", sigma_prime, xt)
    _positive("sigma", s)
    d = a * s_prime - a_prime * s
    _positive("D = alpha * sigma_prime - alpha_prime * sigma", d)
    with torch.autocast(device_type=xt.device.type, enabled=False):
        s_prime_, d_, s_ = (
            _per_sequence(s_prime, xt),
            _per_sequence(d, xt),
            _per_sequence(s, xt),
        )
        return (s_prime_ * xt - d_ * x0) / s_


def x0_from_velocity(
    velocity: Tensor,
    xt: Tensor,
    alpha: Tensor,
    sigma: Tensor,
    alpha_prime: Tensor,
    sigma_prime: Tensor,
) -> Tensor:
    """The prediction of ``x_0`` implied by a velocity ``u = dx_t / dt``.

    Solving ``x_t = alpha x_0 + sigma noise`` and ``u = alpha' x_0 + sigma'
    noise`` for ``x_0`` gives

    ``x_0 = (sigma' x_t - sigma u) / D``, ``D = alpha sigma' - alpha' sigma``.

    It divides by ``D`` only, not by ``sigma`` or ``alpha``: it is defined at
    both ends of the cosine and linear schedules (at ``t = 0`` it returns
    ``x_t``). The inverse of :func:`velocity_from_x0` where both are defined.

    The checks are those of :func:`velocity_from_x0` (``velocity`` in the
    place of ``x0``), except that ``sigma`` may be 0: every converted
    schedule quantity must be finite and ``D`` positive, else ``ValueError``.
    Computes with autocast disabled in the dtype of ``xt`` and returns that
    dtype, shaped like ``xt``.

    Args:
        velocity: The velocity at time ``t``, ``[B, ...]``.
        xt: State at time ``t``, ``[B, ...]``.
        alpha: ``alpha(t)``, ``[B]``.
        sigma: ``sigma(t)``, ``[B]``.
        alpha_prime: ``alpha'(t)``, ``[B]``.
        sigma_prime: ``sigma'(t)``, ``[B]``.
    """
    velocity, xt = _states(velocity, xt, first="velocity")
    a = _quantity("alpha", alpha, xt)
    s = _quantity("sigma", sigma, xt)
    a_prime = _quantity("alpha_prime", alpha_prime, xt)
    s_prime = _quantity("sigma_prime", sigma_prime, xt)
    d = a * s_prime - a_prime * s
    _positive("D = alpha * sigma_prime - alpha_prime * sigma", d)
    with torch.autocast(device_type=xt.device.type, enabled=False):
        return (
            _per_sequence(s_prime, xt) * xt - _per_sequence(s, xt) * velocity
        ) / _per_sequence(d, xt)


def velocity_loss_weight(
    alpha: Tensor, sigma: Tensor, alpha_prime: Tensor, sigma_prime: Tensor
) -> Tensor:
    """``(D / sigma)^2`` per sequence, the weight that turns the squared error
    of ``x_0`` into the squared error of the velocity.

    For the same ``x_t``, a prediction ``x0_hat`` implies the velocity
    ``u_hat`` with ``u_hat - u = -(D / sigma)(x0_hat - x_0)``, so
    ``(D / sigma)^2 |x0_hat - x_0|^2`` is the squared error of the velocity:
    the term of conditional flow matching (Lipman et al., 2023, "Flow
    Matching for Generative Modeling", eqs. 9 and 15, in this library's time).
    For the linear schedule ``alpha = 1 - t``, ``sigma = t`` it is ``1 /
    t^2``.

    Checks: each argument is a floating-point tensor (else ``TypeError``) of
    the same shape ``[B]`` and device (else ``ValueError``); every value must
    be finite and ``sigma`` and ``D`` positive, else ``ValueError``. Computes
    in the promoted dtype of the four and returns it.
    """
    values = {
        "alpha": alpha,
        "sigma": sigma,
        "alpha_prime": alpha_prime,
        "sigma_prime": sigma_prime,
    }
    for name, value in values.items():
        if not isinstance(value, Tensor):
            raise TypeError(f"{name} must be a tensor, got {type(value).__name__}")
        if not value.is_floating_point():
            raise TypeError(f"{name} must be floating point, got {value.dtype}")
        if value.device != alpha.device:
            raise ValueError(
                f"{name} is on {value.device}, but alpha is on {alpha.device}"
            )
    # Each a single value or one per row, by the time-shape rule
    # (docs/concepts/attention-structure.md); all as [B].
    batch, length = infer_layout(values)
    _, read = read_times(
        values, batch, length, accept=PER_ROW_KINDS, function="velocity_loss_weight"
    )
    values = {name: value.expand(batch) for name, value in read.items()}
    alpha, sigma, alpha_prime, sigma_prime = values.values()
    dtype = torch.promote_types(
        torch.promote_types(alpha.dtype, sigma.dtype),
        torch.promote_types(alpha_prime.dtype, sigma_prime.dtype),
    )
    a, s, a_prime, s_prime = (value.to(dtype) for value in values.values())
    for name, quantity in zip(values, (a, s, a_prime, s_prime), strict=True):
        bad = ~torch.isfinite(quantity)
        if bool(bad.any()):
            i = int(bad.nonzero()[0, 0])
            raise ValueError(
                f"{name} must be finite, got {name}[{i}] = {quantity[i].item()}"
            )
    _positive("sigma", s)
    d = a * s_prime - a_prime * s
    _positive("D = alpha * sigma_prime - alpha_prime * sigma", d)
    return (d / s) ** 2


# --- ELF (Embedded Language Flows; Hu et al., 2026) ----------------------------
#
# ELF runs a straight flow z_t = (1 - t) x + c t eps (``LinearGaussianSchedule``
# with ``noise_scale = c``) and writes its own time tau = 1 - t, from noise
# (tau = 0) to data (tau = 1). The functions below take this library's time t.


def _real(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, SupportsFloat):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    return float(value)


def _positive_real(name: str, value: object) -> float:
    number = _real(name, value)
    if not (math.isfinite(number) and number > 0):
        raise ValueError(f"{name} must be positive and finite, got {number}")
    return number


def _finite_real(name: str, value: object) -> float:
    number = _real(name, value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be finite, got {number}")
    return number


def _per_row(name: str, value: object, states: Tensor) -> Tensor:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a tensor, got {type(value).__name__}")
    if not value.is_floating_point():
        raise TypeError(f"{name} must be floating point, got {value.dtype}")
    value = _row_values(name, value, states)
    if value.device != states.device:
        raise ValueError(
            f"{name} is on {value.device}, but the states are on {states.device}"
        )
    return value


def elf_velocity(
    x0: Tensor, xt: Tensor, t: Tensor, *, min_time: float = 0.05
) -> Tensor:
    """ELF's velocity toward the data, ``(x0 - xt) / max(t, min_time)``.

    On the straight path ``z_t = (1 - t) x + c t noise`` the velocity in
    ELF's time ``tau = 1 - t`` is ``dz / dtau = x - c noise = (x - z_t) / t``;
    with a prediction ``x0`` of ``x`` this is ELF's velocity (Hu et al., 2026,
    eq. 1). The denominator is clipped below at ``min_time`` (ELF's 0.05), as
    in the publishers' code (the paper's equation has no clip), which keeps
    the velocity finite near the data.

    Checks at the entrance, as in :func:`velocity_from_x0`: ``x0`` and ``xt``
    are floating-point tensors (else ``TypeError``), float32 or float64 with
    the same dtype, shape ``[B, ...]`` and device (else ``ValueError``); ``t``
    is a floating-point tensor (else ``TypeError``) of shape ``[B]`` on the
    same device, finite after conversion to the dtype of ``xt`` (else
    ``ValueError``). ``min_time`` is a real number (else ``TypeError``),
    positive and finite (else ``ValueError``).

    Computes with autocast disabled in the dtype of ``xt`` and returns that
    dtype, shaped like ``xt``.

    Args:
        x0: Predicted clean state, ``[B, ...]``.
        xt: State at time ``t``, ``[B, ...]``.
        t: Time of the state, ``[B]``.
        min_time: The lower clip of the denominator.
    """
    x0, xt = _states(x0, xt)
    time = _quantity("t", t, xt)
    floor = _positive_real("min_time", min_time)
    with torch.autocast(device_type=xt.device.type, enabled=False):
        return (x0 - xt) / _per_sequence(time.clamp_min(floor), xt)


def elf_guided_velocity(
    velocity: Tensor,
    cond_velocity: Tensor,
    uncond_velocity: Tensor,
    guidance_scale: Tensor,
) -> Tensor:
    """``v + (1 - 1/omega)(v_c - v_u)``: ELF's self-conditioning guidance target.

    ELF learns the guidance in training (the paper's eq. 5): the network
    takes the scale ``omega`` as an input, and its target is the velocity
    ``v`` of the data plus ``1 - 1/omega`` times the difference between the
    network's own velocity conditioned on its previous prediction (``v_c``)
    and unconditioned (``v_u``), both computed without gradient. ``omega =
    1`` gives ``v``; ``omega < 1`` moves the target away from the
    conditioned velocity.

    The three velocities must be floating point (else ``TypeError``),
    float32 or float64 with the same dtype, shape ``[B, ...]`` and device
    (else ``ValueError``); ``guidance_scale`` a floating-point ``[B]`` on the
    same device, every value positive and finite (else ``ValueError``).
    Computes with autocast disabled in the dtype of ``velocity``.

    Args:
        velocity: The velocity of the data, ``[B, ...]``.
        cond_velocity: The self-conditioned velocity, ``[B, ...]``.
        uncond_velocity: The unconditioned velocity, ``[B, ...]``.
        guidance_scale: ``omega``, ``[B]``.
    """
    velocity, cond_velocity = _states(velocity, cond_velocity, first="velocity")
    velocity, uncond_velocity = _states(velocity, uncond_velocity, first="velocity")
    omega = _per_row("guidance_scale", guidance_scale, velocity).to(velocity.dtype)
    _positive("guidance_scale", omega)
    with torch.autocast(device_type=velocity.device.type, enabled=False):
        weight = _per_sequence(1 - 1 / omega, velocity)
        return velocity + weight * (cond_velocity - uncond_velocity)


def _guidance_bounds(low: object, high: object) -> tuple[float, float]:
    low_ = _finite_real("low", low)
    high_ = _finite_real("high", high)
    if not (low_ > -1 and high_ >= low_):
        raise ValueError(
            f"the guidance scale bounds must satisfy -1 < low <= high, got low "
            f"{low_} and high {high_}"
        )
    return low_, high_


def elf_guidance_scale(u: Tensor, *, low: float = 0.5, high: float = 5.0) -> Tensor:
    """``omega = (1 + low)((1 + high) / (1 + low))^u - 1``: ELF's guidance scale.

    Maps ``u`` in ``[0, 1]`` onto ``[low, high]`` so that ``1 + omega`` is
    log-uniform on ``[1 + low, 1 + high]`` for a uniform ``u``. With the
    defaults (the publishers' settings) ``omega = 1.5 * 4^u - 1``: ``1 +
    omega`` is log-uniform on ``[1.5, 6]``, the support of ``omega`` is
    ``[0.5, 5]``, its density ``1 / ((1 + omega) ln 4)`` and its distribution
    function ``ln((1 + omega) / 1.5) / ln 4``.

    Computed in float64 (on the CPU for a device without it) as
    ``expm1(log1p(low) + u (log1p(high) - log1p(low)))``, which does not
    form the ratio ``(1 + high) / (1 + low)`` (it overflows for some finite
    bounds, such as ``low`` just above -1 with ``high = 1e308``); ``u <= 0``
    gives ``low`` and ``u >= 1`` gives ``high`` exactly, the rest is
    clamped to ``[low, high]`` against rounding, and the result is rounded
    once to the dtype of ``u``. Inside, the float64 value is within a few
    units in the last place of the exact map (for the defaults it agrees
    with ``1.5 * 4^u - 1`` to float64 rounding). ``u`` in ``[0, 1]`` lands in
    ``[low, high]`` (in ``u``'s dtype, a bound may round, for example ``low``
    just above -1 rounds to -1 in float32).

    Args:
        u: Floating-point positions in ``[0, 1]``; their values are not
            checked.
        low: The smallest scale, above -1.
        high: The largest scale, at least ``low`` (equal bounds give that
            scale for every ``u``).

    Raises:
        TypeError: If ``u`` is not a floating-point tensor or a bound not a
            real number.
        ValueError: If the bounds are not finite with ``-1 < low <= high``.
    """
    low_, high_ = _guidance_bounds(low, high)
    if not isinstance(u, Tensor) or not u.is_floating_point():
        raise TypeError(f"u must be a floating-point tensor, got {u!r}")
    work = u.to(_devices.float64_device(u.device)).double()
    # In logarithms of 1 + omega, without the ratio (1 + high) / (1 + low),
    # which overflows for some finite bounds.
    log_low, log_high = math.log1p(low_), math.log1p(high_)
    with torch.autocast(device_type=work.device.type, enabled=False):
        omega = torch.expm1(log_low + work * (log_high - log_low))
        omega = omega.clamp(low_, high_)
        omega = torch.where(work <= 0, low_, torch.where(work >= 1, high_, omega))
    return omega.to(device=u.device, dtype=u.dtype)


def sample_elf_guidance_scale(
    batch_size: int,
    *,
    low: float = 0.5,
    high: float = 5.0,
    device: torch.device | str | None = None,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Draw ``[batch_size]`` float32 guidance scales of :func:`elf_guidance_scale`.

    ``u`` is ``torch.rand(batch_size, generator=generator, device=device)``,
    one uniform draw per row, mapped by :func:`elf_guidance_scale`.

    Raises:
        TypeError: If a bound is not a real number.
        ValueError: If the bounds are not finite with ``-1 < low <= high``.
    """
    _guidance_bounds(low, high)
    u = torch.rand(batch_size, generator=generator, device=device)
    return elf_guidance_scale(u, low=low, high=high)


def sample_logit_normal(
    shape: tuple[int, ...],
    *,
    mean: float,
    std: float,
    device: torch.device | str | None = None,
    generator: torch.Generator | None = None,
) -> Tensor:
    """Draw ``sigmoid(mean + std n)`` with ``n`` standard normal, in float32.

    ``n`` is ``torch.randn(shape, generator=generator, device=device)``.
    Unlike :class:`~dlmkit.schedules.LogitNormalTimeSampler`, the draws are
    not mapped onto ``[eps, 1]``: this is the logit-normal distribution
    itself, which ELF uses for its times and for the share of the data in
    the input of its decoding branch. ELF's training time ``sigmoid(N(-1.5,
    0.8^2))``, which runs from noise to data, is ``mean = 1.5``, ``std = 0.8``
    in this library's time. The values lie in ``[0, 1]``; float32 rounds the
    logistic of a large ``|mean + std n|`` to 0 or 1.

    Raises:
        TypeError: If ``mean`` or ``std`` is not a real number.
        ValueError: If ``mean`` or ``std`` is not finite, or ``std`` is not
            positive.
    """
    mean_ = _finite_real("mean", mean)
    std_ = _finite_real("std", std)
    if std_ <= 0:
        raise ValueError(f"std must be positive, got {std_}")
    n = torch.randn(shape, generator=generator, device=device)
    return torch.sigmoid(mean_ + std_ * n)


def elf_renoise_time(t: Tensor, t_next: Tensor, gamma: float) -> tuple[Tensor, Tensor]:
    """The share of the state kept and the time stepped back to, before ELF's
    stochastic step from ``t`` to ``t_next``.

    With the step ``h = t - t_next`` (ELF's ``tau_next - tau``), ELF keeps
    the share ``alpha = clip(1 - gamma h, 0, 1)`` of the state and scales its
    own time by it: ``tau_back = alpha tau``, that is ``t_back = 1 - alpha (1
    - t)``, computed as ``t + (1 - alpha)(1 - t)`` so that ``gamma = 0``
    (``alpha = 1``) returns ``t`` itself, bit for bit: the step is then the
    deterministic one. ``gamma h >= 1`` gives ``alpha = 0`` and ``t_back =
    1``, pure noise.

    Checks: ``t`` and ``t_next`` are floating-point tensors (else
    ``TypeError``) of the same shape and device, with finite values (else
    ``ValueError``); ``gamma`` is a real number (else ``TypeError``), finite
    and at least 0 (else ``ValueError``). Computes in the promoted dtype of
    ``t`` and ``t_next`` and returns ``(alpha, t_back)`` of that dtype and
    shape.
    """
    for name, value in (("t", t), ("t_next", t_next)):
        if not isinstance(value, Tensor):
            raise TypeError(f"{name} must be a tensor, got {type(value).__name__}")
        if not value.is_floating_point():
            raise TypeError(f"{name} must be floating point, got {value.dtype}")
        if not bool(torch.isfinite(value).all()):
            raise ValueError(f"{name} must be finite")
    if t.shape != t_next.shape:
        raise ValueError(
            "t and t_next must have the same shape, got "
            f"{tuple(t.shape)} and {tuple(t_next.shape)}"
        )
    if t.device != t_next.device:
        raise ValueError(f"t is on {t.device}, but t_next is on {t_next.device}")
    rate = nonnegative_finite("gamma", _real("gamma", gamma))
    dtype = torch.promote_types(t.dtype, t_next.dtype)
    now, after = t.to(dtype), t_next.to(dtype)
    alpha = (1 - rate * (now - after)).clamp(0, 1)
    return alpha, now + (1 - alpha) * (1 - now)


def elf_renoise(xt: Tensor, noise: Tensor, alpha: Tensor, noise_scale: float) -> Tensor:
    """ELF's re-noised state ``alpha xt + (1 - alpha) c noise``.

    ``noise`` is standard normal and ``c`` is the noise scale of the path
    (ELF's 2). With ``alpha`` from :func:`elf_renoise_time`, the data's
    coefficient of a state ``(1 - t) x + ...`` becomes ``alpha (1 - t) = 1 -
    t_back``. The noise is mixed linearly, as in ELF: the result's noise is
    not the path's ``c t_back`` noise in law. ``alpha = 1`` returns ``xt``
    and ``alpha = 0`` returns ``c noise``, exactly, for finite inputs.

    Checks: ``noise`` and ``xt`` as ``x0`` and ``xt`` of
    :func:`velocity_from_x0`; ``alpha`` a floating-point tensor ``[B]`` on the
    same device, converted to the dtype of ``xt``, finite and in ``[0, 1]``
    (else ``ValueError``); ``noise_scale`` a real number (else
    ``TypeError``), positive and finite (else ``ValueError``). Computes with
    autocast disabled in the dtype of ``xt`` and returns it.

    Args:
        xt: State at time ``t``, ``[B, ...]``.
        noise: Standard normal noise, shaped like ``xt``.
        alpha: The share of the state kept, ``[B]``.
        noise_scale: ``c``.
    """
    noise, xt = _states(noise, xt, first="noise")
    share = _quantity("alpha", alpha, xt)
    if not bool(((share >= 0) & (share <= 1)).all()):
        raise ValueError(f"alpha must be in [0, 1], got {share.tolist()}")
    scale = _positive_real("noise_scale", noise_scale)
    with torch.autocast(device_type=xt.device.type, enabled=False):
        kept = _per_sequence(share, xt)
        return kept * xt + (1 - kept) * scale * noise


def elf_flow_step(xt: Tensor, velocity: Tensor, t: Tensor, t_next: Tensor) -> Tensor:
    """ELF's Euler step from ``t`` to ``t_next``, ``xt + (t - t_next) velocity``.

    ``velocity`` is ELF's velocity toward the data (:func:`elf_velocity`), so
    the step ``tau_next - tau = t - t_next`` of ELF's time multiplies it.

    Checks: ``velocity`` and ``xt`` as ``x0`` and ``xt`` of
    :func:`velocity_from_x0`; ``t`` and ``t_next`` floating-point tensors
    ``[B]`` on the same device, finite after conversion to the dtype of
    ``xt``. Computes with autocast disabled in the dtype of ``xt`` and returns
    it.
    """
    velocity, xt = _states(velocity, xt, first="velocity")
    now = _quantity("t", t, xt)
    after = _quantity("t_next", t_next, xt)
    with torch.autocast(device_type=xt.device.type, enabled=False):
        return xt + _per_sequence(now - after, xt) * velocity


def elf_time_grid(
    num_steps: int,
    *,
    location: float,
    scale: float,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> Tensor:
    """ELF's random time grid: ``1``, ``num_steps - 1`` sorted logit-normal
    times, ``0``.

    The interior times are ``sigmoid(location + scale n)`` for ``num_steps -
    1`` independent standard normal ``n``, sorted from noise to data. In ELF's
    time ``tau = 1 - t`` they are ``sigmoid(-location - scale n)``, logit-normal
    with location ``-location``: ELF's grid, with location -1.5 and scale 0.8
    in its time, is ``location = 1.5``, ``scale = 0.8`` here. Equal draws give
    equal times, so the grid is non-increasing; the endpoints are exactly 1
    and 0.

    The draws are ``torch.randn(num_steps - 1, generator=generator,
    device=device)`` (the default dtype); the rest is computed in float64 on
    the device where float64 is computed for ``device`` (the CPU for MPS),
    where the grid is returned, ``[num_steps + 1]`` float64. One step draws
    nothing and returns ``[1, 0]``.

    Raises:
        TypeError: If ``num_steps`` is not an integer, or ``location`` or
            ``scale`` is not a real number.
        ValueError: If ``num_steps`` is below 1, ``location`` is not finite
            or ``scale`` is not positive and finite.
    """
    steps = positive_int("num_steps", num_steps)
    center = _real("location", location)
    if not math.isfinite(center):
        raise ValueError(f"location must be finite, got {center}")
    spread = _positive_real("scale", scale)
    work = _devices.float64_device(torch.device(device))
    ends = torch.tensor([1.0], dtype=torch.float64, device=work)
    if steps == 1:
        return torch.cat([ends, ends - 1])
    draws = torch.randn(steps - 1, generator=generator, device=device)
    interior = torch.sigmoid(center + spread * draws.to(work).double())
    interior = interior.sort(descending=True).values
    return torch.cat([ends, interior, ends - 1])


#
# A learned embedding of fixed row norm c under the straight path
# x_t = (1 - t) x_0 + t noise (``LinearGaussianSchedule()``), with a network
# that reads x_t and gives a categorical prediction of the token: Abdessaied
# et al. (2026), "Towards Training Your Language Flow Model from Scratch"
# (FLUNG).


def expected_embedding(probs: Tensor, table: Tensor) -> Tensor:
    """The expected embedding ``sum_v probs[..., v] table[v]`` under a
    categorical prediction.

    With a network that predicts a distribution over the clean token, the
    clean-state estimate is the mean of the embedding under it, ``x0_hat =
    E_p[e(w) | x_t]`` (FLUNG eq. 7). The probabilities are used as given:
    they are not checked to sum to 1, so a caller may pass a distribution it
    has truncated and renormalised itself.

    Checks: ``probs`` and ``table`` are floating-point tensors (else
    ``TypeError``); ``probs`` is float32 or float64, ``table`` is ``[V, D]``
    with ``V`` the last dimension of ``probs``, on the same device (else
    ``ValueError``).

    Computes with autocast disabled in the dtype of ``probs`` (the table is
    cast to it) and returns that dtype, shaped ``[..., D]``. Gradients reach
    both inputs.

    Args:
        probs: Probabilities over the vocabulary, ``[..., V]``.
        table: The embeddings in use, one row per token, ``[V, D]``.
    """
    for name, value in (("probs", probs), ("table", table)):
        if not isinstance(value, Tensor):
            raise TypeError(f"{name} must be a tensor, got {type(value).__name__}")
        if not value.is_floating_point():
            raise TypeError(f"{name} must be floating point, got {value.dtype}")
    if probs.dtype not in _FLOATS:
        raise ValueError(
            f"probs must be torch.float32 or torch.float64, got {probs.dtype}"
        )
    if table.dim() != 2 or probs.dim() < 1 or table.shape[0] != probs.shape[-1]:
        raise ValueError(
            f"table must be [V, D] with V the last dimension of probs, got "
            f"probs {tuple(probs.shape)} and table {tuple(table.shape)}"
        )
    if table.device != probs.device:
        raise ValueError(f"table is on {table.device}, but probs is on {probs.device}")
    with torch.autocast(device_type=probs.device.type, enabled=False):
        return probs @ table.to(probs.dtype)


def decodability_boundary(scale: float, vocab_size: int, embedding_dim: int) -> float:
    """The noise level ``t*`` above which the noisy state alone no longer
    identifies the token (FLUNG Proposition 1, eq. 10; Appendix B, eq. 20).

    For a clean state ``x_0 = c u`` (``u`` a unit row of the table) on the path
    ``x_t = (1 - t) x_0 + t noise`` and decoding by the nearest vertex (the
    row with the largest inner product), the proposition treats the rows as
    independent random directions and the ``V - 1`` competing scores as
    independent, and neglects the true token's own noise. To leading order in
    ``V``, decoding recovers the token for ``t < t*`` and fails for ``t > t*``:

    ``t* = 1 / (1 + r* / c)``, ``r* = sqrt(2 ln V) (1 - 2 ln V / d)^(-1/2)``.

    Equivalently, the boundary is the log-SNR ``2 ln((1 - t) c / t) = 2 ln
    r*``, which does not depend on ``c``. With ``V = 151936`` and ``d = 768``
    it gives ``t* = 0.1947`` for ``c = 1.2`` and ``0.8481`` for ``c =
    sqrt(768)`` (the paper's "about 0.19" and "about 0.85"). On a path with
    noise scale ``k`` (``LinearGaussianSchedule(noise_scale=k)``) the boundary
    is that of ``c / k``.

    Args:
        scale: The row norm ``c``, positive and finite.
        vocab_size: The number of tokens ``V``, at least 2.
        embedding_dim: The width ``d``, with ``2 ln V < d`` (the
            proposition's assumption).

    Raises:
        TypeError: If ``scale`` is not a real number or a size not an integer.
        ValueError: If ``scale`` is not positive and finite, ``vocab_size`` is
            below 2, ``embedding_dim`` below 1, or ``2 ln V >= d``.
    """
    c = _positive_real("scale", scale)
    size = check_vocab_size(vocab_size)
    width = positive_int("embedding_dim", embedding_dim)
    two_log_v = 2 * math.log(size)
    if two_log_v >= width:
        raise ValueError(
            f"the boundary needs 2 ln(vocab_size) < embedding_dim, got "
            f"2 ln({size}) = {two_log_v:.4g} and embedding_dim {width}"
        )
    ratio = math.sqrt(two_log_v) / math.sqrt(1 - two_log_v / width)
    return 1 / (1 + ratio / c)


def flung_backtrack(
    xt: Tensor, noise: Tensor, alpha: Tensor, t: Tensor, noise_scale: float
) -> Tensor:
    """FLUNG's backtracked state ``alpha xt + c sqrt(t_s^2 - alpha^2 t^2)
    noise`` (FLUNG Appendix D, eq. 21), at ``t_s = 1 - alpha (1 - t)``.

    ``noise`` is standard normal and ``c`` is the noise scale of the path
    ``x_t = (1 - t) x_0 + c t noise`` (the paper's path is ``c = 1``). If
    ``xt`` given ``x_0`` is ``N((1 - t) x_0, c^2 t^2 I)``, the result given
    ``x_0`` is ``N((1 - t_s) x_0, c^2 t_s^2 I)``: the path's marginal at
    ``t_s``. The share ``alpha`` and ``t_s`` are those of
    :func:`elf_renoise_time` (ELF's backtracked time is the same); only the
    noise differs from :func:`elf_renoise`, which mixes it linearly. The
    variance is computed as ``(1 - alpha)(1 - alpha + 2 alpha t)``, equal to
    ``t_s^2 - alpha^2 t^2`` and never negative after rounding. ``alpha = 1``
    returns ``xt`` and ``alpha = 0`` returns ``c noise``, exactly, for finite
    inputs.

    Checks: ``noise`` and ``xt`` as ``x0`` and ``xt`` of
    :func:`velocity_from_x0`; ``alpha`` and ``t`` floating-point tensors
    ``[B]`` (or one value) on the same device, converted to the dtype of
    ``xt``, finite and in ``[0, 1]`` (else ``ValueError``); ``noise_scale``
    a real number (else ``TypeError``), positive and finite (else
    ``ValueError``). Computes with autocast disabled in the dtype of ``xt``
    and returns it.

    Args:
        xt: State at time ``t``, ``[B, ...]``.
        noise: Standard normal noise, shaped like ``xt``.
        alpha: The share of the state kept, ``[B]``.
        t: The state's time, ``[B]``.
        noise_scale: ``c``.
    """
    noise, xt = _states(noise, xt, first="noise")
    share = _quantity("alpha", alpha, xt)
    now = _quantity("t", t, xt)
    for name, value in (("alpha", share), ("t", now)):
        if not bool(((value >= 0) & (value <= 1)).all()):
            raise ValueError(f"{name} must be in [0, 1], got {value.tolist()}")
    scale = _positive_real("noise_scale", noise_scale)
    with torch.autocast(device_type=xt.device.type, enabled=False):
        variance = (1 - share) * (1 - share + 2 * share * now)
        kept = _per_sequence(share, xt)
        spread = _per_sequence(scale * variance.sqrt(), xt)
        return kept * xt + spread * noise
