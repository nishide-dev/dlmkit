"""Math of the discrete diffusion family: masked and uniform diffusion.

Each position is noised independently with the marginal

    q(x_t = j | x_0 = v) = alpha_t delta(j, v) + (1 - alpha_t) pi_j          (M)

where ``pi`` is the point mass on the mask token (masked, absorbing diffusion)
or the uniform distribution over the ``V`` states (uniform diffusion). The
formulas and their guarantees follow ``docs/discrete-diffusion.md`` (cited as
"the note" below) and hold for the log-linear schedule ``alpha_t = 1 - (1 -
eps) t`` with ``0 <= eps < 1`` only.

Conventions: tokens ``x0`` and ``xt`` are ``[B, L]`` ``torch.long``;
log-probabilities of a prediction ``log_probs`` are ``[B, L, V]``; quantities of
the time are ``[B]`` floating point and broadcast over the sequence; ``log_pi``
is ``[V]``; ``attention_mask`` is ``[B, L]`` bool, True at valid positions
(``None``: all valid).

The functions that take two times, ``s < t``, take five ``[B]`` tensors of the
schedule (written ``*sched`` below): ``alpha_s``, ``one_minus_alpha_s``,
``alpha_t``, ``one_minus_alpha_t`` and ``alpha_drop = alpha_s - alpha_t``.
Callers compute them in float64 from float64 times, ``1 - alpha`` with
``schedule.one_minus_alpha`` and ``alpha_drop`` as ``one_minus_alpha(t) -
one_minus_alpha(s)``, and round them to the dtype of the computation; the
functions assume ``alpha + one_minus_alpha = 1`` and ``alpha_drop = alpha_s -
alpha_t`` and do not check them.

Checks at the entrance (``ValueError``, or ``TypeError`` for a wrong type):
shapes, a common device, the dtypes (``log_probs`` and ``log_pi`` float32 or
float64 and equal), tokens (``xt`` in ``[0, V)`` everywhere, ``x0`` at valid
positions), the times (finite, in ``[0, 1]``, ``alpha_s >= alpha_t``, and
``alpha_s > 0``, since the transition between two times needs it; the reverse
step also needs ``one_minus_alpha_t > 0``, ``t > 0``), the prior (a point mass
or uniform, see below) and the support rules of the prediction (the note,
3.6). Ignored positions are not checked beyond the range of
``xt`` and get the point mass on ``x_t``.

``log_pi`` must be one of two forms, decided before any branch on it: a point
mass (exactly one entry exactly ``0`` and every other exactly ``-inf``) or
uniform (every entry finite, all equal, and within ``2 eps_d log V`` of ``-log
V``, ``eps_d`` the machine epsilon of its dtype).

Each function computes with autocast disabled, in the dtype of ``log_probs``
when it reads a prediction and of ``log_pi`` otherwise, and returns that dtype.
"""

import math

import torch
from torch import Tensor

from dlmkit._time_shapes import PER_ROW_KINDS, read_times
from dlmkit._validation import check_attention_mask

__all__ = [
    "analytic_score_log_probs",
    "log_score_from_x0",
    "marginal_log_probs",
    "posterior_kl",
    "posterior_log_probs",
    "prior_kl",
    "reverse_log_probs",
    "score_entropy",
    "score_entropy_from_log_score",
    "total_noise",
]

_FLOATS = (torch.float32, torch.float64)


# --- Checks ---------------------------------------------------------------------------


def _tensor(name: str, value: object) -> Tensor:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a tensor, got {type(value).__name__}")
    return value


def _where(mask: Tensor) -> tuple[int, ...]:
    """The index of the first True entry of ``mask``."""
    return tuple(int(i) for i in mask.nonzero()[0])


def _same_device(name: str, value: Tensor, device: torch.device) -> None:
    if value.device != device:
        raise ValueError(f"{name} is on {value.device}, but xt is on {device}")


def _tokens(name: str, value: object) -> Tensor:
    tokens = _tensor(name, value)
    if tokens.dtype != torch.long:
        raise TypeError(f"{name} must be torch.long, got {tokens.dtype}")
    if tokens.dim() != 2:
        raise ValueError(f"{name} must be [B, L], got shape {tuple(tokens.shape)}")
    return tokens


def _log_pi(value: object, device: torch.device) -> tuple[Tensor, int | None]:
    """``log_pi`` after the check of its form; the index of a point mass, or None.

    The two forms of the family's prior: the point mass (absorbing) and the
    uniform distribution. Anything else is rejected, so that no branch is
    chosen by a property weaker than the form (such as all entries finite).
    """
    log_pi = _tensor("log_pi", value)
    if log_pi.dtype not in _FLOATS:
        raise ValueError(
            f"log_pi must be torch.float32 or torch.float64, got {log_pi.dtype}"
        )
    if log_pi.dim() != 1:
        raise ValueError(f"log_pi must be [V], got shape {tuple(log_pi.shape)}")
    _same_device("log_pi", log_pi, device)
    size = log_pi.shape[0]
    if size < 2:
        raise ValueError(f"log_pi must have at least 2 states, got {size}")
    if bool(torch.isnan(log_pi).any()) or bool(torch.isposinf(log_pi).any()):
        raise ValueError(f"log_pi must not contain NaN or +inf, got {log_pi.tolist()}")
    zeros = log_pi == 0
    if int(zeros.sum()) == 1 and bool((zeros | torch.isneginf(log_pi)).all()):
        return log_pi, int(zeros.nonzero()[0])
    if bool(torch.isfinite(log_pi).all()) and bool((log_pi == log_pi[0]).all()):
        log_size = math.log(size)
        error = abs(float(log_pi[0]) + log_size)
        if error <= 2 * torch.finfo(log_pi.dtype).eps * log_size:
            return log_pi, None
    raise ValueError(
        "log_pi must be a point mass (one entry 0, the others -inf) or uniform "
        f"(every entry -log V = {-math.log(size):.6g}), got {log_pi.tolist()}"
    )


def _per_row(name: str, quantity: Tensor, batch: int, length: int) -> Tensor:
    """``quantity`` as ``[B]``: a single value or one per row, read by the
    time-shape rule (``docs/concepts/attention-structure.md``); one per
    position is refused."""
    _, read = read_times({name: quantity}, batch, length, accept=PER_ROW_KINDS)
    return read[name].expand(batch)


def _time(
    name: str, value: object, batch: int, device: torch.device, length: int = 1
) -> Tensor:
    quantity = _tensor(name, value)
    if not quantity.is_floating_point():
        raise TypeError(f"{name} must be floating point, got {quantity.dtype}")
    quantity = _per_row(name, quantity, batch, length)
    _same_device(name, quantity, device)
    outside = ~((quantity >= 0) & (quantity <= 1))  # also NaN
    if bool(outside.any()):
        (i,) = _where(outside)
        raise ValueError(
            f"{name} must be finite and in [0, 1], got {name}[{i}] = "
            f"{quantity[i].item()}"
        )
    return quantity


def _schedule(
    sched: tuple[object, ...], batch: int, device: torch.device, length: int = 1
) -> tuple[Tensor, ...]:
    """The five quantities of two times, checked, in their order."""
    names = ("alpha_s", "one_minus_alpha_s", "alpha_t", "one_minus_alpha_t")
    alpha_s, one_minus_alpha_s, alpha_t, one_minus_alpha_t, alpha_drop = (
        _time(name, value, batch, device, length)
        for name, value in zip((*names, "alpha_drop"), sched, strict=True)
    )
    below = alpha_s.double() < alpha_t.double()
    if bool(below.any()):
        (i,) = _where(below)
        raise ValueError(
            f"alpha_s must be at least alpha_t (s < t), got alpha_s[{i}] = "
            f"{alpha_s[i].item()} and alpha_t[{i}] = {alpha_t[i].item()}"
        )
    zero = alpha_s == 0
    if bool(zero.any()):
        # Then alpha_t = 0 too, and the transition between the two times is
        # not determined by the marginals (the note, 3.2 and 11).
        (i,) = _where(zero)
        raise ValueError(f"alpha_s must be positive, got alpha_s[{i}] = 0")
    return alpha_s, one_minus_alpha_s, alpha_t, one_minus_alpha_t, alpha_drop


def _valid(attention_mask: object, xt: Tensor) -> Tensor:
    if attention_mask is None:
        return torch.ones_like(xt, dtype=torch.bool)
    mask = _tensor("attention_mask", attention_mask)
    check_attention_mask(mask)
    if mask.shape != xt.shape:
        raise ValueError(
            f"attention_mask must have the shape of xt {tuple(xt.shape)}, got "
            f"{tuple(mask.shape)}"
        )
    _same_device("attention_mask", mask, xt.device)
    return mask


def _in_range(name: str, tokens: Tensor, size: int, where: Tensor | None) -> None:
    outside = (tokens < 0) | (tokens >= size)
    if where is not None:
        outside = outside & where
    if bool(outside.any()):
        b, i = _where(outside)
        raise ValueError(
            f"{name} must be in [0, {size}), got {name}[{b}, {i}] = "
            f"{tokens[b, i].item()}"
        )


def _check_prediction_dtype(name: str, log_probs: Tensor) -> None:
    """The dtype contract of a prediction: float32 or float64."""
    if log_probs.dtype not in _FLOATS:
        raise ValueError(
            f"{name} must be torch.float32 or torch.float64 log-probabilities, "
            f"got {log_probs.dtype}"
        )


def _prediction(name: str, value: object, xt: Tensor, log_pi: Tensor) -> Tensor:
    log_probs = _tensor(name, value)
    _check_prediction_dtype(name, log_probs)
    if log_probs.dtype != log_pi.dtype:
        raise ValueError(
            f"{name} and log_pi must have the same dtype, got {log_probs.dtype} "
            f"and {log_pi.dtype}"
        )
    expected = (*xt.shape, log_pi.shape[0])
    if log_probs.shape != expected:
        raise ValueError(
            f"{name} must be [B, L, V] = {list(expected)}, got {list(log_probs.shape)}"
        )
    _same_device(name, log_probs, xt.device)
    return log_probs


def _support(
    log_probs: Tensor, used: Tensor, mask_index: int | None, xt: Tensor
) -> None:
    """The run-time check of the support rules where the prediction is used.

    (a) Absorbing: ``log_probs[..., m]`` is exactly ``-inf`` (the mask token
    is never clean data). (b) No NaN, and normalized: ``|logsumexp| <= (V + 8)
    eps_d``, which also requires a finite entry. A prediction that breaks a
    rule is rejected, not renormalized (the note, 3.6).
    """
    with torch.no_grad():
        values = log_probs.detach()
        size = values.shape[-1]
        nan = torch.isnan(values).any(-1) & used
        if bool(nan.any()):
            b, i = _where(nan)
            raise ValueError(
                f"log_probs contains NaN at position [{b}, {i}], where the "
                "prediction is used"
            )
        if mask_index is not None:
            on_mask = ~torch.isneginf(values[..., mask_index]) & used
            if bool(on_mask.any()):
                b, i = _where(on_mask)
                raise ValueError(
                    f"log_probs must be exactly -inf at the mask token "
                    f"{mask_index} at masked positions, got "
                    f"{values[b, i, mask_index].item()} at position [{b}, {i}] "
                    "(declare and use a parameterization with "
                    "zero_mask_probability, such as SUBSParameterization)"
                )
        tolerance = (size + 8) * torch.finfo(values.dtype).eps
        total = values.logsumexp(-1)
        unnormalized = ~(total.abs() <= tolerance) & used
        if bool(unnormalized.any()):
            b, i = _where(unnormalized)
            raise ValueError(
                f"log_probs must be normalized where the prediction is used: "
                f"|logsumexp| <= {tolerance:.3g}, got logsumexp "
                f"{total[b, i].item()} at position [{b}, {i}] (x_t = "
                f"{xt[b, i].item()})"
            )


def _no_autocast(device: torch.device) -> torch.autocast:
    """Disable autocast, so that no operation runs in a lower precision."""
    return torch.autocast(device_type=device.type, enabled=False)


# --- Shared pieces of the computation -------------------------------------------------


def _log(value: Tensor, dtype: torch.dtype) -> Tensor:
    """``log`` of a ``[B]`` quantity of the time in ``dtype``, as ``[B, 1, 1]``."""
    return value.to(dtype).log()[:, None, None]


def _point_mass(xt: Tensor, size: int, dtype: torch.dtype) -> Tensor:
    """``log`` of the point mass on ``xt``: ``0`` at ``x_t``, ``-inf`` elsewhere."""
    states = torch.arange(size, device=xt.device)
    hit = xt[..., None] == states
    return torch.where(hit, 0.0, -torch.inf).to(dtype)


def _log_mix(log_alpha: Tensor, log_rest: Tensor, same: Tensor) -> Tensor:
    """``log(alpha [same] + rest)`` from ``log alpha`` and ``log rest``."""
    return torch.where(same, torch.logaddexp(log_alpha, log_rest), log_rest)


def _log_mixture(
    log_alpha: Tensor, log_rest: Tensor, log_pi: Tensor, log_c: Tensor
) -> Tensor:
    """``log(alpha c_k + rest pi_k sum_v c_v)`` for each state ``k``.

    The common form of the posterior mixture (A) and the derived score (S):
    ``sum_v c_v (alpha delta(k, v) + rest pi_k)``. Where both terms are
    exactly zero the result is ``-inf``, formed without a ``logaddexp`` of
    two ``-inf`` (whose gradient is ``nan``).
    """
    own = log_alpha + log_c
    rest = log_rest + log_pi + log_c.logsumexp(-1, keepdim=True)
    both = torch.isneginf(own) & torch.isneginf(rest)
    mixed = torch.logaddexp(torch.where(both, 0.0, own), torch.where(both, 0.0, rest))
    return torch.where(both, -torch.inf, mixed)


def _positive(name: str, quantity: Tensor) -> None:
    """``ValueError`` unless ``quantity`` (a checked ``1 - alpha``) is positive."""
    zero = quantity == 0
    if bool(zero.any()):
        (i,) = _where(zero)
        raise ValueError(f"{name} must be positive (t > 0), got {name}[{i}] = 0")


# --- The functions ----------------------------------------------------------------


def marginal_log_probs(
    x0: Tensor, alpha: Tensor, one_minus_alpha: Tensor, log_pi: Tensor
) -> Tensor:
    """``log q(x_t = . | x_0)`` of (M), per position (the note, 3.1).

    The transition between two times (T) of the note, 3.2, is the same
    function with ``alpha = alpha_t / alpha_s`` and ``one_minus_alpha =
    alpha_drop / alpha_s``, and ``x0`` the earlier state ``x_s``.

    Args:
        x0: Clean tokens, ``[B, L]`` long, every entry in ``[0, V)``.
        alpha: ``alpha_t``, ``[B]``, finite in ``[0, 1]``.
        one_minus_alpha: ``1 - alpha_t`` from the schedule, ``[B]``.
        log_pi: Log-prior ``[V]``, a point mass or uniform.

    Returns:
        ``[B, L, V]`` in the dtype of ``log_pi``: entry ``j`` is ``log(alpha
        delta(j, x0) + (1 - alpha) pi_j)``; ``-inf`` where it is zero.

    Raises:
        TypeError: For an argument of the wrong type.
        ValueError: For a shape, device, dtype, value or prior outside the
            contract.
    """
    x0 = _tokens("x0", x0)
    log_pi, _ = _log_pi(log_pi, x0.device)
    size = log_pi.shape[0]
    alpha = _time("alpha", alpha, x0.shape[0], x0.device, x0.shape[1])
    one_minus_alpha = _time(
        "one_minus_alpha", one_minus_alpha, x0.shape[0], x0.device, x0.shape[1]
    )
    _in_range("x0", x0, size, None)
    dtype = log_pi.dtype
    with _no_autocast(x0.device):
        states = torch.arange(size, device=x0.device)
        off = _log(one_minus_alpha, dtype) + log_pi  # [B, 1, V]
        same = x0[..., None] == states  # [B, L, V]
        return _log_mix(_log(alpha, dtype), off, same)


def posterior_log_probs(
    x0: Tensor,
    xt: Tensor,
    alpha_s: Tensor,
    one_minus_alpha_s: Tensor,
    alpha_t: Tensor,
    one_minus_alpha_t: Tensor,
    alpha_drop: Tensor,
    log_pi: Tensor,
    attention_mask: Tensor | None = None,
) -> Tensor:
    """``log q(x_s = . | x_t, x_0)`` of (P), per position (the note, 3.3).

    ``q(x_s = k | x_t = j, x_0 = v) = q(j | k) q(k | v) / q(j | v)`` with the
    transition (T) and the marginal (M), computed in the log domain as
    ``log(alpha_t delta(j, k) + alpha_drop pi_j) + log(alpha_s delta(k, v) +
    (1 - alpha_s) pi_k) - log alpha_s - log q(j | v)``. With ``pi`` the point
    mass on the mask ``m`` and ``x_t = m``, ``x_s = x_0`` has probability
    ``alpha_drop / (1 - alpha_t)`` and ``x_s = m`` the rest (MDLM eq. 8).

    The posterior is defined only where ``q(x_t | x_0) > 0``. A valid position
    where it is zero (absorbing: ``x_t`` neither the mask nor ``x_0``, or
    ``x_t`` not the mask at ``alpha_t = 0``) is an impossible pair and raises
    ``ValueError``.

    Args:
        x0: Clean tokens, ``[B, L]`` long, in ``[0, V)`` at valid positions.
        xt: Tokens at time ``t``, ``[B, L]`` long, in ``[0, V)`` everywhere.
        alpha_s, one_minus_alpha_s, alpha_t, one_minus_alpha_t, alpha_drop:
            The schedule at ``s < t``, each ``[B]``, finite in ``[0, 1]``,
            with ``alpha_s >= alpha_t`` and ``alpha_s > 0``.
        log_pi: Log-prior ``[V]``, a point mass or uniform.
        attention_mask: ``[B, L]`` bool, or ``None`` (all valid).

    Returns:
        ``[B, L, V]`` in the dtype of ``log_pi``. Ignored positions get the
        point mass on ``x_t``.

    Raises:
        TypeError: For an argument of the wrong type.
        ValueError: For a shape, device, dtype, value or prior outside the
            contract, or an impossible pair at a valid position.
    """
    xt = _tokens("xt", xt)
    x0 = _tokens("x0", x0)
    if x0.shape != xt.shape:
        raise ValueError(
            f"x0 and xt must have the same shape, got {tuple(x0.shape)} and "
            f"{tuple(xt.shape)}"
        )
    _same_device("x0", x0, xt.device)
    log_pi, _ = _log_pi(log_pi, xt.device)
    size = log_pi.shape[0]
    sched = _schedule(
        (alpha_s, one_minus_alpha_s, alpha_t, one_minus_alpha_t, alpha_drop),
        xt.shape[0],
        xt.device,
        xt.shape[1] if xt.dim() >= 2 else 1,
    )
    valid = _valid(attention_mask, xt)
    _in_range("xt", xt, size, None)
    _in_range("x0", x0, size, valid)
    dtype = log_pi.dtype
    with _no_autocast(xt.device):
        log_a_s, log_b_s, log_a_t, log_b_t, log_drop = (_log(q, dtype) for q in sched)
        states = torch.arange(size, device=xt.device)
        log_pi_j = log_pi[xt][..., None]  # [B, L, 1]: log pi at x_t
        same = (x0 == xt)[..., None]
        log_q_t = _log_mix(log_a_t, log_b_t + log_pi_j, same)  # log q(x_t | x_0)
        impossible = torch.isneginf(log_q_t[..., 0]) & valid
        if bool(impossible.any()):
            b, i = _where(impossible)
            raise ValueError(
                f"q(x_t | x_0) = 0 at position [{b}, {i}] (x0 = {x0[b, i].item()}, "
                f"xt = {xt[b, i].item()}, alpha_t = {sched[2][b].item()}): the "
                "posterior is not defined for this pair"
            )
        step = _log_mix(log_a_t, log_drop + log_pi_j, xt[..., None] == states)
        prior = _log_mix(log_a_s, log_b_s + log_pi, x0[..., None] == states)
        # Ignored positions may hold any x0; their denominator is replaced
        # before the subtraction so that no -inf - (-inf) is formed.
        denominator = torch.where(valid[..., None], log_a_s + log_q_t, 0.0)
        posterior = step + prior - denominator
        return torch.where(valid[..., None], posterior, _point_mass(xt, size, dtype))


def reverse_log_probs(
    log_probs: Tensor,
    xt: Tensor,
    alpha_s: Tensor,
    one_minus_alpha_s: Tensor,
    alpha_t: Tensor,
    one_minus_alpha_t: Tensor,
    alpha_drop: Tensor,
    log_pi: Tensor,
    attention_mask: Tensor | None = None,
) -> Tensor:
    """``log p(x_s = . | x_t)``, the posterior mixture (A) of the note, 3.4.

    ``p(x_s = k | x_t = j) = sum_v p(v) q(x_s = k | x_t = j, x_0 = v)`` over the
    clean tokens ``v`` compatible with ``x_t`` (``q(j | v) > 0``), with ``p =
    exp(log_probs)`` the predicted distribution of ``x_0``. It is computed in
    the log domain, so a finite log-probability whose ``exp`` underflows is
    not treated as zero.

    The prediction is used at the valid positions where ``pi_{x_t} > 0``: the
    masked positions of absorbing diffusion, every valid position of uniform
    diffusion. The other positions take no prediction and are carried over
    (the point mass on ``x_t``): the unmasked positions of absorbing diffusion,
    at any ``alpha_t``, and ignored positions. At ``alpha_t = 0`` an unmasked
    input has probability zero under the forward process, and carrying it over
    is an extension this implementation chooses, not a posterior (the note,
    3.6).

    Where it is used, the prediction must follow the support rules (the note,
    3.6), checked here as a guard: for absorbing diffusion
    ``log_probs[..., m]`` exactly ``-inf``; no NaN; normalized within ``(V +
    8) eps_d`` in ``|logsumexp|`` (``eps_d = 2^-23`` for float32, ``2^-52``
    for float64). A prediction that breaks them raises ``ValueError``; it is
    not renormalized. Unused positions are not checked.

    Gradients flow to ``log_probs`` only. Each output is ``log`` of a mixture
    whose weights on ``p(v)`` are posterior probabilities in ``[0, 1]``, so
    where the output is finite and the finite entries of the prediction are
    representable, the gradient is finite. Entries that are ``-inf`` because a
    term is exactly zero are formed without ``nan`` in the backward pass.

    Args:
        log_probs: Predicted log-probabilities of ``x_0``, ``[B, L, V]``,
            float32 or float64 (the dtype of ``log_pi``).
        xt: Tokens at time ``t``, ``[B, L]`` long, in ``[0, V)`` everywhere.
        alpha_s, one_minus_alpha_s, alpha_t, one_minus_alpha_t, alpha_drop:
            The schedule at ``s < t``, each ``[B]``, finite in ``[0, 1]``,
            with ``alpha_s >= alpha_t``, ``alpha_s > 0`` and
            ``one_minus_alpha_t > 0`` (``t > 0``). ``s = 0`` is allowed
            (``alpha_s = 1``, ``one_minus_alpha_s = 0``).
        log_pi: Log-prior ``[V]``, a point mass or uniform.
        attention_mask: ``[B, L]`` bool, or ``None`` (all valid).

    Returns:
        ``[B, L, V]`` in the dtype of ``log_probs``.

    Raises:
        TypeError: For an argument of the wrong type.
        ValueError: For a shape, device, dtype, value or prior outside the
            contract, or a prediction that breaks the support rules where it
            is used.
    """
    xt = _tokens("xt", xt)
    log_pi, mask_index = _log_pi(log_pi, xt.device)
    size = log_pi.shape[0]
    log_probs = _prediction("log_probs", log_probs, xt, log_pi)
    sched = _schedule(
        (alpha_s, one_minus_alpha_s, alpha_t, one_minus_alpha_t, alpha_drop),
        xt.shape[0],
        xt.device,
        xt.shape[1] if xt.dim() >= 2 else 1,
    )
    at_data = sched[3] == 0
    if bool(at_data.any()):
        # At t = 0 no clean token but x_t is compatible with x_t (the note, 2.3).
        (i,) = _where(at_data)
        raise ValueError(
            f"one_minus_alpha_t must be positive (t > 0), got "
            f"one_minus_alpha_t[{i}] = 0"
        )
    valid = _valid(attention_mask, xt)
    _in_range("xt", xt, size, None)
    used = valid & ~torch.isneginf(log_pi[xt])
    _support(log_probs, used, mask_index, xt)
    dtype = log_probs.dtype
    with _no_autocast(xt.device):
        log_a_s, log_b_s, log_a_t, log_b_t, log_drop = (_log(q, dtype) for q in sched)
        states = torch.arange(size, device=xt.device)
        at_xt = xt[..., None] == states  # [B, L, V]
        # Safe finite inputs where the prediction is not used; their results
        # are replaced at the end (a where() alone would let nan into the
        # gradient).
        used3 = used[..., None]
        log_p = torch.where(used3, log_probs, 0.0)
        log_pi_j = torch.where(used3, log_pi[xt][..., None], 0.0)
        # log D(v) = log(alpha_s q(x_t | v)); finite where the prediction is used.
        log_d = log_a_s + _log_mix(log_a_t, log_b_t + log_pi_j, at_xt)
        log_c = log_p - log_d  # log(p(v) / D(v))
        # p(x_s = k) = step(k) (alpha_s c_k + (1 - alpha_s) pi_k sum_v c_v).
        mixed = _log_mixture(log_a_s, log_b_s, log_pi, log_c)
        step = _log_mix(log_a_t, log_drop + log_pi_j, at_xt)
        reverse = step + mixed
        return torch.where(used3, reverse, _point_mass(xt, size, dtype))


def posterior_kl(
    log_probs: Tensor,
    x0: Tensor,
    xt: Tensor,
    alpha_s: Tensor,
    one_minus_alpha_s: Tensor,
    alpha_t: Tensor,
    one_minus_alpha_t: Tensor,
    alpha_drop: Tensor,
    log_pi: Tensor,
    attention_mask: Tensor | None = None,
) -> Tensor:
    """Per-sequence sum of ``KL(q(x_s | x_t, x_0) || p(x_s | x_t))`` (the note, 5.1).

    ``q`` is the posterior (P) of the note, 3.3, and ``p`` the posterior
    mixture (A) of the note, 3.4, of the prediction ``p = exp(log_probs)``:
    the distribution :func:`reverse_log_probs` returns and the generic
    sampler draws from. It is the term ``l_i`` of D3PM's bound for ``s =
    t_{i-1}`` and ``t = t_i``. At ``s = 0`` (``alpha_s = 1``) ``q`` is the
    point mass on ``x_0``, so the KL is ``-log p(x_0)``: the reconstruction
    term ``l_1``.

    Each position's KL is ``sum_k q_k log(q_k / p_k)`` over the states with
    ``q_k > 0`` (``0 log 0 = 0``). The common factor ``q(x_t | x_s = k)`` of
    ``q_k`` and ``p_k`` is cancelled before the ``log``, so the ratio is
    ``q_k / p_k = M(k) / (alpha_s p(k) r(k) + (1 - alpha_s) pi_k W)``, with
    ``M(k) = q(x_s = k | x_0)``, ``r(v) = q(x_t | x_0) / q(x_t | v)`` and ``W =
    sum_v p(v) r(v)``; where ``pi_k > 0`` and ``s > 0`` it is computed as
    ``log(M(k) / ((1 - alpha_s) pi_k)) - log(alpha_s p(k) r(k) / ((1 -
    alpha_s) pi_k) + W)``. Under absorbing diffusion with zero mask
    probability this gives the closed form of the note, 5.1, ``(alpha_s -
    alpha_t) / (1 - alpha_t) (-log p(x_0))`` at a masked position, without
    the cancellation of two nearly equal logs that a step between adjacent
    times of a fine grid would otherwise suffer. A prediction normalized only
    within the tolerance below changes a position's KL by up to that
    residual: the value is the KL to the given ``p``, not to a renormalized
    one.

    Positions that do not use the prediction contribute 0 and their
    prediction is not read: the unmasked positions of absorbing diffusion
    (``x_s = x_t`` under both ``q`` and ``p``) and ignored positions. The
    support rules of the prediction are checked where it is used, as in
    :func:`reverse_log_probs`. An impossible pair (``q(x_t | x_0) = 0``) at a
    valid position raises ``ValueError``, as in :func:`posterior_log_probs`.

    For a KL representable in the dtype, the value is ``+inf`` only where
    the KL is mathematically infinite: where some ``q_k > 0`` has ``p_k``
    exactly 0, under absorbing diffusion when ``p(x_0)`` is exactly 0 at a
    masked position, under uniform diffusion when ``p(x_0)`` is exactly 0 and
    ``s = 0``. A finite KL above the dtype's largest finite value overflows
    to ``+inf``. Gradients flow to ``log_probs`` only; the gradient of a position's
    KL in each ``log_probs[..., v]`` is ``-sum_k q_k w_k(v)`` with ``w_k(v)``
    the weight of ``p(v)`` in the mixture ``p_k``, in ``[0, 1]``, so its
    absolute value is at most 1 wherever the KL is finite and the finite
    entries of the prediction are representable. Nothing is promised about
    the gradient of a ``+inf`` KL.

    Args:
        log_probs: Predicted log-probabilities of ``x_0``, ``[B, L, V]``,
            float32 or float64 (the dtype of ``log_pi``).
        x0: Clean tokens, ``[B, L]`` long, in ``[0, V)`` at valid positions.
        xt: Tokens at time ``t``, ``[B, L]`` long, in ``[0, V)`` everywhere.
        alpha_s, one_minus_alpha_s, alpha_t, one_minus_alpha_t, alpha_drop:
            The schedule at ``s < t``, each ``[B]``, finite in ``[0, 1]``,
            with ``alpha_s >= alpha_t``, ``alpha_s > 0`` and
            ``one_minus_alpha_t > 0``. ``s = 0`` and ``alpha_t = 0`` are
            allowed.
        log_pi: Log-prior ``[V]``, a point mass or uniform.
        attention_mask: ``[B, L]`` bool, or ``None`` (all valid).

    Returns:
        ``[B]`` in the dtype of ``log_probs``; 0 for a sequence without a
        position that uses the prediction.

    Raises:
        TypeError: For an argument of the wrong type.
        ValueError: For a shape, device, dtype, value or prior outside the
            contract, an impossible pair at a valid position, or a prediction
            that breaks the support rules where it is used.
    """
    xt = _tokens("xt", xt)
    x0 = _tokens("x0", x0)
    if x0.shape != xt.shape:
        raise ValueError(
            f"x0 and xt must have the same shape, got {tuple(x0.shape)} and "
            f"{tuple(xt.shape)}"
        )
    _same_device("x0", x0, xt.device)
    log_pi, mask_index = _log_pi(log_pi, xt.device)
    size = log_pi.shape[0]
    log_probs = _prediction("log_probs", log_probs, xt, log_pi)
    sched = _schedule(
        (alpha_s, one_minus_alpha_s, alpha_t, one_minus_alpha_t, alpha_drop),
        xt.shape[0],
        xt.device,
        xt.shape[1] if xt.dim() >= 2 else 1,
    )
    at_data = sched[3] == 0
    if bool(at_data.any()):
        (i,) = _where(at_data)
        raise ValueError(
            f"one_minus_alpha_t must be positive (t > 0), got "
            f"one_minus_alpha_t[{i}] = 0"
        )
    valid = _valid(attention_mask, xt)
    _in_range("xt", xt, size, None)
    _in_range("x0", x0, size, valid)
    used = valid & ~torch.isneginf(log_pi[xt])
    _support(log_probs, used, mask_index, xt)
    # q, with the check of impossible pairs at valid positions.
    log_q = posterior_log_probs(x0, xt, *sched, log_pi, attention_mask)
    dtype = log_probs.dtype
    with _no_autocast(xt.device):
        log_a_s, log_b_s, log_a_t, log_b_t, _ = (_log(q, dtype) for q in sched)
        states = torch.arange(size, device=xt.device)
        used3 = used[..., None]
        # Safe finite inputs where the prediction is not used; their results
        # are dropped at the end (a where() alone would let nan into the
        # gradient).
        log_p = torch.where(used3, log_probs, 0.0)
        log_pi_j = torch.where(used3, log_pi[xt][..., None], 0.0)
        x0_safe = torch.where(used, x0, 0)[..., None]  # [B, L, 1]
        # log q(x_t | v) for every v, and log r(v) = log q(x_t | x_0) - that.
        log_d = _log_mix(log_a_t, log_b_t + log_pi_j, xt[..., None] == states)
        log_r = log_d.gather(-1, x0_safe) - log_d
        log_w = log_p + log_r  # log(p(v) r(v)); r is finite where used
        log_total = log_w.logsumexp(-1, keepdim=True)  # log W
        is_x0 = x0_safe == states
        # Where (1 - alpha_s) pi_k > 0: the ratio relative to that factor.
        log_rest = log_b_s + log_pi
        scaled = torch.isfinite(log_rest).expand_as(log_w)
        log_rest = torch.where(scaled, log_rest, 0.0)
        zero = torch.zeros_like(log_a_s)
        own = torch.where(is_x0, torch.logaddexp(log_a_s - log_rest, zero), 0.0)
        log_ratio = own - torch.logaddexp(log_a_s + log_w - log_rest, log_total)
        # Elsewhere M(k) = alpha_s [k = x_0] and the ratio is 1 / (p(k) r(k)).
        log_ratio = torch.where(scaled, log_ratio, -log_w)
        support = ~torch.isneginf(log_q) & used3
        log_q = torch.where(support, log_q.to(dtype), 0.0)
        log_ratio = torch.where(support, log_ratio, 0.0)
        terms = torch.where(support, log_q.exp() * log_ratio, 0.0)
        return terms.sum((-1, -2))


def prior_kl(
    x0: Tensor,
    alpha: Tensor,
    one_minus_alpha: Tensor,
    log_pi: Tensor,
    attention_mask: Tensor | None = None,
) -> Tensor:
    """Per-sequence sum of ``KL(q(x_1 | x_0) || pi)``: D3PM's prior term (note, 5.1).

    ``q(x_1 = k | x_0) = alpha delta(k, x_0) + (1 - alpha) pi_k`` is the
    marginal (M) at the last time, with ``alpha = alpha_1``; ``pi`` is the
    process's prior, the distribution ``sample_prior`` draws from. Each
    position's KL is ``sum_k q_k log(q_k / pi_k)`` over the states with
    ``q_k > 0``, with ``log(q_k / pi_k)`` formed directly (``log(1 - alpha)``
    off ``x_0`` for uniform ``pi``). Uniform: the closed form ``(alpha + (1 -
    alpha) / V) log(V alpha + 1 - alpha) + (V - 1)(1 - alpha) / V log(1 -
    alpha)``, 0 at ``alpha = 0``. Point mass on ``m``: 0 at ``alpha = 0`` or
    where ``x_0 = m``, and ``+inf`` where ``alpha > 0`` and ``x_0 != m``,
    since ``x_0`` survives with probability ``alpha`` and ``pi`` puts no mass
    on it; this is the only case of a mathematically infinite value (a
    finite value above the dtype's largest finite value would overflow to
    ``+inf``, as any IEEE result does). Each position's value is
    clamped at 0, so that rounding cannot make it negative.

    Nothing here is differentiated: the term depends on the data and the
    schedule only.

    Args:
        x0: Clean tokens, ``[B, L]`` long, in ``[0, V)`` at valid positions.
        alpha: ``alpha_1``, ``[B]``, finite in ``[0, 1]``.
        one_minus_alpha: ``1 - alpha_1`` from the schedule, ``[B]``, finite in
            ``[0, 1]``.
        log_pi: Log-prior ``[V]``, a point mass or uniform.
        attention_mask: ``[B, L]`` bool, or ``None`` (all valid). Ignored
            positions are not checked and not counted.

    Returns:
        ``[B]`` in the dtype of ``log_pi``; 0 for a sequence without a valid
        position.

    Raises:
        TypeError: For an argument of the wrong type.
        ValueError: For a shape, device, dtype, value or prior outside the
            contract.
    """
    x0 = _tokens("x0", x0)
    log_pi, _ = _log_pi(log_pi, x0.device)
    size = log_pi.shape[0]
    alpha = _time("alpha", alpha, x0.shape[0], x0.device, x0.shape[1])
    one_minus_alpha = _time(
        "one_minus_alpha", one_minus_alpha, x0.shape[0], x0.device, x0.shape[1]
    )
    valid = _valid(attention_mask, x0)
    _in_range("x0", x0, size, valid)
    dtype = log_pi.dtype
    with _no_autocast(x0.device):
        log_a, log_b = _log(alpha, dtype), _log(one_minus_alpha, dtype)
        states = torch.arange(size, device=x0.device)
        is_x0 = torch.where(valid, x0, 0)[..., None] == states  # [B, L, V]
        log_q = _log_mix(log_a, log_b + log_pi, is_x0)
        finite = torch.isfinite(log_pi)
        log_pi_safe = torch.where(finite, log_pi, 0.0)
        # log(q_k / pi_k) where pi_k > 0; q_k > 0 with pi_k = 0 gives +inf.
        log_ratio = _log_mix(log_a - log_pi_safe, log_b, is_x0)
        log_ratio = torch.where(finite, log_ratio, torch.inf)
        support = ~torch.isneginf(log_q) & valid[..., None]
        terms = torch.where(support, log_q.exp() * log_ratio, 0.0)
        # Each position's KL is at least 0; rounding must not make it negative
        # (as at x_0 = m, where q = pi up to the rounding of alpha + 1 - alpha).
        return terms.sum(-1).clamp_min(0).sum(-1)


# --- The score entropy (the note, 6) -------------------------------------------------


def _alpha_prime(
    value: object, batch: int, device: torch.device, length: int = 1
) -> Tensor:
    quantity = _tensor("alpha_prime", value)
    if not quantity.is_floating_point():
        raise TypeError(f"alpha_prime must be floating point, got {quantity.dtype}")
    quantity = _per_row("alpha_prime", quantity, batch, length)
    _same_device("alpha_prime", quantity, device)
    outside = ~((quantity <= 0) & (quantity > -torch.inf))  # also NaN
    if bool(outside.any()):
        (i,) = _where(outside)
        raise ValueError(
            f"alpha_prime must be finite and at most 0, got alpha_prime[{i}] = "
            f"{quantity[i].item()}"
        )
    return quantity


def log_score_from_x0(
    log_probs: Tensor,
    xt: Tensor,
    alpha: Tensor,
    one_minus_alpha: Tensor,
    log_pi: Tensor,
    attention_mask: Tensor | None = None,
) -> Tensor:
    """``log s_y``, the score derived from the prediction, per position (note, 6.4).

    ``s_y = sum_v p(v) q(y | v) / q(x_t | v)`` over the clean tokens ``v``
    compatible with ``x_t`` (``q(x_t | v) > 0``), with ``q`` the marginal (M)
    at ``t`` and ``p = exp(log_probs)``: the identity (S) of the note, 6.4,
    with the prediction in place of the posterior of ``x_0``. For ``y !=
    x_t`` it estimates the ratio ``p_t(y) / p_t(x_t)`` of the sequences that
    differ at this position only; at ``y = x_t`` it is ``sum_v p(v)``, ``1``
    within the rounding of a normalized prediction. It is computed in the log
    domain as ``log(alpha c_y + (1 - alpha) pi_y sum_v c_v)``, ``c_v = p(v) /
    q(x_t | v)``, so a finite log-probability whose ``exp`` underflows is not
    treated as zero; ``s_y`` is ``0`` (``-inf``) only where the terms are
    exactly zero. Masked diffusion at a masked position: ``s_v = alpha_t / (1
    - alpha_t) p(v)`` for ``v != m``. Uniform diffusion: ``s_y = 1 + V a p(y)
    - V alpha / (V alpha + 1 - alpha) p(x_t)`` with ``a = alpha / (1 -
    alpha)`` and a normalized ``p``.

    (S) holds only where the support condition of the note, 6.4, holds: at
    the positions with ``pi_{x_t} > 0`` (every valid position of uniform
    diffusion, the masked positions of masked diffusion). The other positions
    take no prediction and get a filler, the point mass on ``x_t`` (``0`` at
    ``x_t``, ``-inf`` elsewhere), which is not a score: the unmasked
    positions of masked diffusion at any ``alpha_t``, including ``alpha_t =
    0``, where an unmasked ``x_t`` has probability zero under the forward
    process and is carried over as an extension this implementation chooses
    (the note, 3.6), and ignored positions. The forward rate into such an
    ``x_t`` is zero, so the score entropy does not use them.

    The prediction is checked where it is used, as in
    :func:`reverse_log_probs` (the support rules of the note, 3.6).
    Gradients flow to ``log_probs`` only.

    Args:
        log_probs: Predicted log-probabilities of ``x_0``, ``[B, L, V]``,
            float32 or float64 (the dtype of ``log_pi``).
        xt: Tokens at time ``t``, ``[B, L]`` long, in ``[0, V)`` everywhere.
        alpha: ``alpha_t``, ``[B]``, finite in ``[0, 1]``.
        one_minus_alpha: ``1 - alpha_t`` from the schedule, ``[B]``, finite in
            ``(0, 1]`` (``t > 0``: at ``alpha_t = 1`` (S) does not hold).
        log_pi: Log-prior ``[V]``, a point mass or uniform.
        attention_mask: ``[B, L]`` bool, or ``None`` (all valid).

    Returns:
        ``[B, L, V]`` in the dtype of ``log_probs``.

    Raises:
        TypeError: For an argument of the wrong type.
        ValueError: For a shape, device, dtype, value or prior outside the
            contract, or a prediction that breaks the support rules where it
            is used.
    """
    xt = _tokens("xt", xt)
    log_pi, mask_index = _log_pi(log_pi, xt.device)
    size = log_pi.shape[0]
    log_probs = _prediction("log_probs", log_probs, xt, log_pi)
    batch = xt.shape[0]
    alpha = _time("alpha", alpha, batch, xt.device, xt.shape[1])
    one_minus_alpha = _time(
        "one_minus_alpha", one_minus_alpha, batch, xt.device, xt.shape[1]
    )
    _positive("one_minus_alpha", one_minus_alpha)
    valid = _valid(attention_mask, xt)
    _in_range("xt", xt, size, None)
    used = valid & ~torch.isneginf(log_pi[xt])
    _support(log_probs, used, mask_index, xt)
    dtype = log_probs.dtype
    with _no_autocast(xt.device):
        log_a, log_b = _log(alpha, dtype), _log(one_minus_alpha, dtype)
        states = torch.arange(size, device=xt.device)
        used3 = used[..., None]
        # Safe finite inputs where the prediction is not used; their results
        # are replaced at the end.
        log_p = torch.where(used3, log_probs, 0.0)
        log_pi_j = torch.where(used3, log_pi[xt][..., None], 0.0)
        # log q(x_t | v), finite where the prediction is used (1 - alpha > 0).
        log_d = _log_mix(log_a, log_b + log_pi_j, xt[..., None] == states)
        score = _log_mixture(log_a, log_b, log_pi, log_p - log_d)
        return torch.where(used3, score, _point_mass(xt, size, dtype))


# phi(1 + d) / d = d - log(1 + d) over d = sum_{k >= 2} (-1)^k d^(k-1) / k is
# summed as a series for |d| < _SERIES_BELOW, with the terms up to
# d^(_SERIES_DEGREE - 1): the first term left out is below 2^-60 of the sum
# there. Above it, 1 - log1p(d) / d loses at most about 2 / _SERIES_BELOW units
# of relative precision.
_SERIES_BELOW = 0.05
_SERIES_DEGREE = 15


def _phi_over_delta(delta: Tensor, log_u: Tensor) -> Tensor:
    """``phi(u) / (u - 1)``, ``phi(u) = u - 1 - log u``, from ``delta = u - 1``.

    Dividing by ``delta`` keeps the result of the order of ``delta`` near
    ``u = 1`` and at most 1 for large ``u``, so that the caller multiplies it
    by bounded factors only (no square of ``delta`` is formed, which would
    underflow near ``alpha = 0``). ``delta`` is formed by the caller without
    cancelling ``u`` against 1; ``log u`` is used only where ``u <= 1/2``,
    where ``log1p(delta)`` would lose the precision ``log u`` has. A
    ``delta`` that overflowed to ``+inf`` gives the limit 1. Each branch gets
    safe inputs where it is not taken, so that its gradient is finite there.
    """
    small = delta.abs() < _SERIES_BELOW
    finite = torch.isfinite(delta)
    d = torch.where(small, delta, 0.0)
    series = torch.zeros_like(d)
    for k in range(_SERIES_DEGREE, 1, -1):
        series = series * d + (-1) ** k / k
    series = d * series
    safe = torch.where(small | ~finite, 1.0, delta)
    above_half = safe > -0.5
    # Above 1 / eps, log1p(d) = log(d) within rounding; some torch versions
    # (2.5 on the CPU) return inf from log1p near the largest finite value.
    huge = safe > 1 / torch.finfo(safe.dtype).eps
    log1p = torch.where(
        huge,
        torch.where(huge, safe, 1.0).log(),
        torch.log1p(torch.where(above_half & ~huge, safe, 0.0)),
    )
    log_u = torch.where(above_half, log1p, log_u)
    large = (safe - log_u) / safe
    return torch.where(small, series, torch.where(finite, large, 1.0))


def score_entropy(
    log_probs: Tensor,
    x0: Tensor,
    xt: Tensor,
    alpha: Tensor,
    one_minus_alpha: Tensor,
    alpha_prime: Tensor,
    log_pi: Tensor,
    attention_mask: Tensor | None = None,
) -> Tensor:
    """Per-sequence sum of the score entropy ``l_SE`` (the note, 6.2, 6.3, 6.5, 8).

    At a position, with ``q`` the marginal (M) at ``t``:

        l_SE = sigma(t) pi_{x_t} sum_{y != x_t} [s_y - r_y log s_y + K(r_y)]

    with ``sigma = -alpha' / alpha``, ``r_y = q(y | x_0) / q(x_t | x_0)``,
    ``K(r) = r log r - r`` and ``s`` the score of :func:`log_score_from_x0`.
    The weight ``sigma pi_{x_t}`` is the forward rate from ``y`` into ``x_t``
    (SEDD's eq. 10, the note, 6.2), not the reverse one. Each bracket equals
    ``r_y phi(s_y / r_y)``, ``phi(u) = u - 1 - log u >= 0``, so each term is
    at least 0 and is 0 where the score is the true ratio. The integral of
    ``l_SE`` over ``t`` alone is not a bound on the negative log-likelihood:
    it is one only with the prior term ``KL(q(x_1 | x_0) || pi)`` added (the
    note, 6.1 and 6.3).

    The two processes, after the form of ``log_pi`` is checked:

    - Point mass ``pi = e_m`` (masked diffusion): the simplified form of the
      note, 6.5, ``w_t (-log p(x_0))`` at a masked position with ``w_t =
      -alpha' / (1 - alpha)``, and 0 at an unmasked one (the rate into it is
      0). It is the score entropy of an exactly normalized prediction, as the
      support rules require (the note, 3.6 and 8): the term ``sigma a_t (sum_v
      p(v) - 1)`` of the literal formula, a rounding residual, is not
      computed. At ``alpha_t = 0`` (``t = 1`` with ``eps = 0``) the weight is
      computed as it stands, finite (``1`` for the log-linear schedule).
      Summed over positions this is MDLM's ``mdlm_weight * masked_nll`` (with
      ``1 - alpha`` from the schedule), pointwise for each ``t``, ``x_t`` and
      prediction.
    - Uniform ``pi`` (uniform diffusion): the closed forms of the note, 6.4,
      with ``A = V alpha / (1 - alpha)`` and ``rho = (1 - alpha) / (V alpha +
      1 - alpha)``. If ``x_t = x_0``, ``r_y = rho`` and ``s_y / r_y - 1 = A
      (p(y) / rho + S)``; otherwise ``r_y = 1`` and ``s_y - 1 = A (p(y) - rho
      p(x_t))`` for ``y != x_0``, and ``r_{x_0} = 1 / rho`` with ``s_{x_0} /
      r_{x_0} - 1 = -A rho (S_0 + rho p(x_t))``, where ``S`` and ``S_0`` are the
      sums of ``p`` over the states other than ``x_t`` and ``x_0``. These are
      ``u - 1`` for an exactly normalized prediction, formed without
      cancelling ``u`` against 1, and ``phi(u)`` takes a series where ``|u -
      1|`` is small (the note, 8). At ``alpha_t = 0`` the contribution is
      defined as its limit, 0 (the bracket is ``O(alpha^2)`` and ``sigma =
      O(1 / alpha)``, the note, 8), with no gradient.

    A position whose forward rate is zero contributes 0 (no ``0 * inf`` is
    formed), whether it is masked or not. At the unmasked positions of masked
    diffusion (``pi_{x_t} = 0``) the prediction is not read at all. Where
    ``alpha' = 0`` (not the case for the log-linear schedule) a position with
    ``pi_{x_t} > 0`` still uses the prediction (it is a valid position), so
    its prediction is checked against the support rules (a NaN there raises
    ``ValueError``) but does not contribute, even where it is exactly zero on
    ``x_0``. For a value representable in the dtype, ``+inf`` is returned
    only where the value is mathematically infinite: where the rate is
    positive and the prediction of ``x_0`` is exactly zero (``log_probs`` is
    ``-inf``) under masked diffusion, as MDLM's ``-log p(x_0)``; under uniform
    diffusion ``s_y >= rho > 0`` and the value is always finite. A finite
    value larger than the dtype's largest finite value overflows to ``+inf``
    under IEEE arithmetic: in float32 (largest about ``3.4e38``), for
    example, ``w = 1e38`` (``alpha' = -1``, ``1 - alpha = 1e-38``) with
    ``-log p(x_0) = 100`` is ``1e40``. This includes the fallback where the
    weight is not representable (see the range of the inputs below). A
    finite log-probability whose ``exp`` underflows is not treated as zero.

    Gradients flow to ``log_probs`` only; nothing is promised for a ``+inf``
    value. For ``t`` in ``[1e-3, 1]`` (the support of ``UniformTimeSampler()``)
    with the finite entries of the prediction representable: under masked
    diffusion the gradient is ``-w_t`` (at most ``10^3`` in absolute value)
    on ``log_probs[x_0]`` at each masked position, and 0 elsewhere; under
    uniform diffusion it is finite where the value, ``sigma``, ``r_y`` and
    ``s_y`` are representable in the dtype, and 0 at ``alpha_t = 0``. Below
    ``1e-3`` the weight ``1 / t`` is unbounded; the function's own operations
    still make no NaN where the value and the weight are representable.

    Range of the inputs. The guarantee below is for schedule quantities of a
    log-linear schedule: ``0 <= alpha <= 1`` and ``1 -
    alpha`` as ``LogLinearInterpolatingSchedule``'s ``alpha`` and
    ``one_minus_alpha`` return them (each rounded from the same time, so their
    sum is 1 within rounding), and ``-1 <= alpha' <= 0``, down to the smallest
    subnormal values, computed with in the dtype of ``log_probs``. There,
    wherever the weight ``w = -alpha' / (1 - alpha)`` is a finite normal
    number and the per-position value is representable, the value is computed
    without an intermediate that overflows or underflows on its own: ``u - 1``
    is never formed from ``A = V alpha / (1 - alpha)`` alone, and ``w`` is
    applied last, once. Its error is then a few roundings of the terms
    involved, plus, where a bounded intermediate such as ``(1 - alpha) / (V
    alpha + 1 - alpha)`` is subnormal, a multiple of the smallest subnormal
    times ``w``; an exactly zero value is exactly 0 with a finite gradient.
    Where ``w`` is not a finite normal number (it overflows, as for ``alpha' =
    -1`` and ``1 - alpha`` below ``1 / max``, or is subnormal), nothing is
    promised; the function returns ``(-alpha' x) / (1 - alpha)`` for
    the per-position sum ``x`` (0 for a zero loss, ``+inf`` where it
    overflows) and the gradient there is not specified (it can be ``inf`` or
    NaN). Inputs outside that range that pass the checks (such as ``alpha' <
    -1``, which no accepted schedule gives) are computed the same way, with no
    guarantee of accuracy.

    The checks are those of :func:`posterior_kl`: the support rules of the
    prediction where it is used (the positions with ``pi_{x_t} > 0``), and
    ``ValueError`` for an impossible pair at a valid position, ``q(x_t | x_0)
    = 0``: under masked diffusion ``x_t`` neither the mask nor ``x_0``, or
    ``x_t`` not the mask at ``alpha_t = 0``. Ignored positions are not read
    beyond the range of ``xt`` and not counted.

    Args:
        log_probs: Predicted log-probabilities of ``x_0``, ``[B, L, V]``,
            float32 or float64 (the dtype of ``log_pi``).
        x0: Clean tokens, ``[B, L]`` long, in ``[0, V)`` at valid positions.
        xt: Tokens at time ``t``, ``[B, L]`` long, in ``[0, V)`` everywhere.
        alpha: ``alpha_t``, ``[B]``, finite in ``[0, 1]``.
        one_minus_alpha: ``1 - alpha_t`` from the schedule, ``[B]``, finite in
            ``(0, 1]`` (``t > 0``).
        alpha_prime: ``alpha'_t``, ``[B]``, finite and at most 0 (``-(1 -
            eps)`` for the log-linear schedule).
        log_pi: Log-prior ``[V]``, a point mass or uniform.
        attention_mask: ``[B, L]`` bool, or ``None`` (all valid).

    Returns:
        ``[B]`` in the dtype of ``log_probs``; 0 for a sequence without a
        position that contributes.

    Raises:
        TypeError: For an argument of the wrong type.
        ValueError: For a shape, device, dtype, value or prior outside the
            contract, an impossible pair at a valid position, or a prediction
            that breaks the support rules where it is used.
    """
    xt = _tokens("xt", xt)
    x0 = _tokens("x0", x0)
    if x0.shape != xt.shape:
        raise ValueError(
            f"x0 and xt must have the same shape, got {tuple(x0.shape)} and "
            f"{tuple(xt.shape)}"
        )
    _same_device("x0", x0, xt.device)
    log_pi, mask_index = _log_pi(log_pi, xt.device)
    size = log_pi.shape[0]
    log_probs = _prediction("log_probs", log_probs, xt, log_pi)
    batch = xt.shape[0]
    alpha = _time("alpha", alpha, batch, xt.device, xt.shape[1])
    one_minus_alpha = _time(
        "one_minus_alpha", one_minus_alpha, batch, xt.device, xt.shape[1]
    )
    alpha_prime = _alpha_prime(alpha_prime, batch, xt.device, xt.shape[1])
    _positive("one_minus_alpha", one_minus_alpha)
    valid = _valid(attention_mask, xt)
    _in_range("xt", xt, size, None)
    _in_range("x0", x0, size, valid)
    dtype = log_probs.dtype
    with _no_autocast(xt.device):
        log_a, log_b = _log(alpha, dtype), _log(one_minus_alpha, dtype)
        x0_safe = torch.where(valid, x0, xt)
        same = (x0_safe == xt)[..., None]
        log_q_t = _log_mix(log_a, log_b + log_pi[xt][..., None], same)
        impossible = torch.isneginf(log_q_t[..., 0]) & valid
        if bool(impossible.any()):
            b, i = _where(impossible)
            raise ValueError(
                f"q(x_t | x_0) = 0 at position [{b}, {i}] (x0 = {x0[b, i].item()}, "
                f"xt = {xt[b, i].item()}, alpha = {alpha[b].item()}): the pair "
                "cannot occur"
            )
    used = valid & ~torch.isneginf(log_pi[xt])
    _support(log_probs, used, mask_index, xt)
    with _no_autocast(xt.device):
        # A position contributes where the forward rate into x_t is positive.
        moving = (alpha_prime < 0)[:, None]
        if mask_index is not None:
            live = used & moving
            # Safe entries where the position does not contribute.
            log_p = torch.where(live[..., None], log_probs, 0.0)
            nll = -log_p.gather(-1, x0_safe[..., None])[..., 0]
            value = _weighted(
                alpha_prime.to(dtype)[:, None], one_minus_alpha.to(dtype)[:, None], nll
            )
            return torch.where(live, value, 0.0).sum(-1)
        live = used & moving & (alpha > 0)[:, None]
        return _uniform_score_entropy(
            log_probs, x0_safe, xt, alpha, one_minus_alpha, alpha_prime, live, size
        )


def _weighted(alpha_prime: Tensor, one_minus_alpha: Tensor, value: Tensor) -> Tensor:
    """``w * value`` with ``w = -alpha' / (1 - alpha)``, robust to the order.

    Where ``w`` is a finite normal number it is formed first and applied
    once: two roundings, so the product is correct wherever it is
    representable (whether ``value`` is tiny or large). Elsewhere (``w``
    overflowed, or is subnormal) it is ``(-alpha' value) / (1 - alpha)``,
    which is ``0`` for a zero ``value`` and ``+inf`` where it overflows; the
    gradient there is not specified (the weight itself is not representable,
    so nothing is promised there). Each branch gets safe
    inputs where it is not taken.
    """
    weight = -alpha_prime / one_minus_alpha
    direct = torch.isfinite(weight) & (weight >= torch.finfo(weight.dtype).tiny)
    simple = torch.where(direct, weight, 0.0) * value
    rate = torch.where(direct, 1.0, -alpha_prime)
    scaled = (
        rate
        * torch.where(direct, 0.0, value)
        / torch.where(direct, 1.0, one_minus_alpha)
    )
    return torch.where(direct, simple, scaled)


def _uniform_score_entropy(
    log_probs: Tensor,
    x0: Tensor,
    xt: Tensor,
    alpha: Tensor,
    one_minus_alpha: Tensor,
    alpha_prime: Tensor,
    live: Tensor,
    size: int,
) -> Tensor:
    """The uniform branch of :func:`score_entropy`, at the ``live`` positions.

    Each term ``sigma pi_{x_t} r_y phi(u_y)`` is computed as ``w h_y
    phi(u_y) / (u_y - 1)`` with ``w = -alpha' / (1 - alpha)`` and ``h_y = r_y
    (u_y - 1) / A``, ``A = V alpha / (1 - alpha)``: the factor ``1 / alpha``
    of ``sigma`` cancels against ``A``, so nothing diverges or vanishes like a
    power of ``alpha`` near ``alpha = 0``. ``A`` itself is never formed: ``u -
    1`` is a bounded numerator divided by ``1 - alpha`` last, so it overflows
    only where it is itself too large (then ``phi(u) / (u - 1)`` takes its
    limit 1, exact to well below the rounding), and ``log u`` (needed where
    ``u <= 1/2``) is a sum in the log domain. ``h`` and ``phi(u) / (u - 1)``
    are bounded, and the weight is applied last by :func:`_weighted`.
    """
    dtype = log_probs.dtype
    # Safe inputs where a position or a sequence does not contribute: a
    # uniform prediction, and alpha = 1/2 for alpha = 0.
    live3 = live[..., None]
    log_p = torch.where(live3, log_probs, -math.log(size))
    positive = alpha > 0
    a = torch.where(positive, alpha, 0.5).to(dtype)[:, None, None]
    b = torch.where(positive, one_minus_alpha, 0.5).to(dtype)[:, None, None]
    va = size * a  # V alpha
    total = va + b  # V alpha + 1 - alpha, in [min(1, V), V]
    rho = b / total
    c = va / total  # A rho, in [0, 1]
    states = torch.arange(size, device=xt.device)
    at_xt = xt[..., None] == states
    is_x0 = x0[..., None] == states
    same = (x0 == xt)[..., None]
    p = log_p.exp()
    p_xt = p.gather(-1, xt[..., None])
    others = torch.where(at_xt, 0.0, p).sum(-1, keepdim=True)  # S
    others_x0 = torch.where(is_x0, 0.0, p).sum(-1, keepdim=True)  # S_0
    # u - 1 by cases (see score_entropy), each a bounded numerator divided
    # by 1 - alpha last: A (p / rho + S) = V alpha (p (V alpha + 1 - alpha) +
    # S (1 - alpha)) / (1 - alpha)^2, A p - c p(x_t), -c (S_0 + rho p(x_t)).
    delta = torch.where(
        same,
        va * (p * total + others * b) / b / b,
        torch.where(is_x0, -c * (others_x0 + rho * p_xt), va * p / b - c * p_xt),
    )
    h = torch.where(
        same,
        p + rho * others,
        torch.where(is_x0, -(others_x0 + rho * p_xt), p - rho * p_xt),
    )
    # log u where u <= 1/2 (only for x_t != x_0), in the log domain: u = s =
    # A p(y) + S + rho p(x_t) for y != x_0, u = rho s = c p(x_0) + rho S +
    # rho^2 p(x_t) for y = x_0. Not every summand is -inf (sum p = 1).
    log_b, log_total, log_va = b.log(), total.log(), va.log()
    log_rho, log_c = log_b - log_total, log_va - log_total
    positive_others = others > 0
    log_others = torch.where(
        positive_others, torch.where(positive_others, others, 1.0).log(), -torch.inf
    )
    log_p_xt = log_p.gather(-1, xt[..., None])
    parts = torch.stack(
        torch.broadcast_tensors(
            torch.where(is_x0, log_c, log_va - log_b) + log_p,
            torch.where(is_x0, log_rho, 0.0) + log_others,
            torch.where(is_x0, 2 * log_rho, log_rho) + log_p_xt,
        ),
        -1,
    )
    low = delta <= -0.5
    log_u = torch.where(low, parts.logsumexp(-1), 0.0)
    terms = h * _phi_over_delta(delta, log_u)
    bracket = torch.where(at_xt, 0.0, terms).sum(-1, keepdim=True)
    value = _weighted(alpha_prime.to(dtype)[:, None, None], b, bracket)
    return torch.where(live3, value, 0.0)[..., 0].sum(-1)


# --- A score given directly (the note, 6.8 and 7.1) ---------------------------------


def _log_score_input(value: object, xt: Tensor, log_pi: Tensor) -> Tensor:
    """``log_score`` after the checks of its type, dtype, shape and device."""
    log_score = _tensor("log_score", value)
    if log_score.dtype not in _FLOATS:
        raise ValueError(
            f"log_score must be torch.float32 or torch.float64, got {log_score.dtype}"
        )
    if log_score.dtype != log_pi.dtype:
        raise ValueError(
            f"log_score and log_pi must have the same dtype, got {log_score.dtype} "
            f"and {log_pi.dtype}"
        )
    expected = (*xt.shape, log_pi.shape[0])
    if log_score.shape != expected:
        raise ValueError(
            f"log_score must be [B, L, V] = {list(expected)}, got "
            f"{list(log_score.shape)}"
        )
    _same_device("log_score", log_score, xt.device)
    return log_score


def _read_entries(log_score: Tensor, read: Tensor) -> None:
    """``ValueError`` for a NaN or ``+inf`` among the entries that are read.

    ``-inf`` is a score of exactly 0 and is allowed.
    """
    with torch.no_grad():
        values = log_score.detach()
        bad = (torch.isnan(values) | torch.isposinf(values)) & read
        if bool(bad.any()):
            b, i, y = _where(bad)
            raise ValueError(
                f"log_score is {values[b, i, y].item()} at [{b}, {i}, {y}], where "
                "it is read; it must not be NaN or +inf (-inf is a score of 0)"
            )


def _inside(name: str, quantity: Tensor) -> None:
    """``ValueError`` unless every entry of a checked quantity is in ``(0, 1)``."""
    outside = (quantity == 0) | (quantity == 1)
    if bool(outside.any()):
        (i,) = _where(outside)
        raise ValueError(
            f"{name} must be in (0, 1), got {name}[{i}] = {quantity[i].item()}"
        )


def _prior_probs(log_pi: Tensor, mask_index: int | None) -> Tensor:
    """``pi`` in float64 from the checked form of ``log_pi``, exactly."""
    size = log_pi.shape[0]
    if mask_index is not None:
        pi = torch.zeros(size, dtype=torch.float64, device=log_pi.device)
        pi[mask_index] = 1.0
        return pi
    return torch.full((size,), 1 / size, dtype=torch.float64, device=log_pi.device)


def score_entropy_from_log_score(
    log_score: Tensor,
    x0: Tensor,
    xt: Tensor,
    alpha: Tensor,
    one_minus_alpha: Tensor,
    alpha_prime: Tensor,
    log_pi: Tensor,
    attention_mask: Tensor | None = None,
) -> Tensor:
    """Per-sequence sum of the score entropy ``l_SE`` of a given score (note, 6.8).

    At a position, with ``q`` the marginal (M) at ``t``:

        l_SE = sigma(t) pi_{x_t} sum_{y != x_t} [s_y - r_y log s_y + K(r_y)]

    with ``sigma = -alpha' / alpha``, ``r_y = q(y | x_0) / q(x_t | x_0)``,
    ``K(r) = r log r - r`` and ``s = exp(log_score)`` the score as given, not
    derived from a prediction: the weight is the forward rate from ``y``
    into ``x_t`` (the note, 6.2). The score is not normalized, so the
    integrand is computed literally (the simplified forms of the note, 6.5,
    and :func:`score_entropy`'s closed forms do not apply). Each bracket is
    ``r_y phi(u)`` for ``r_y > 0``, ``phi(u) = u - 1 - log u``, with ``log u
    = log s_y - log r_y`` formed in the log domain and ``u - 1 =
    expm1(log u)``; near ``u = 1``, where ``u - 1 - log u`` cancels, ``phi``
    is a series in ``u - 1`` (below ``|u - 1| = 0.05``, the threshold of
    :func:`score_entropy`). For ``r_y = 0`` (under absorbing diffusion, the
    states other than ``x_0`` at a masked position) the bracket is ``s_y =
    exp(log_score)``.

    Which entries are read. The score is used at the valid positions whose
    forward rate ``sigma pi_{x_t}`` is positive: every valid position of
    uniform diffusion, the masked positions of absorbing diffusion (where
    ``alpha' < 0``). There it reads the entries ``y != x_t``, which must not
    be NaN or ``+inf`` (``-inf`` is a score of exactly 0). The entry ``y =
    x_t``, the other positions (unmasked positions of absorbing diffusion,
    ignored positions) and the positions with ``alpha' = 0`` are not read:
    they contribute 0 with a zero gradient.

    Values. A finite, very negative ``log_score`` is not a true 0: where
    ``r_y > 0``, ``log u`` is finite and so is ``r_y phi(u)``; where ``r_y =
    0`` the ``exp`` underflows only because the value is too small for the
    dtype. ``+inf`` is returned only where the value is mathematically
    infinite (a positive rate, ``r_y > 0`` and ``log_score`` exactly
    ``-inf``) and where a finite value overflows the dtype (``expm1(log u)``
    or ``exp(log_score)`` of a large finite ``log_score``, as for
    :func:`score_entropy`). The function's own operations make no NaN from
    representable quantities.

    Gradients flow to ``log_score`` only. They are finite where the loss,
    ``sigma``, ``r_y`` and ``expm1(log u)`` are representable in the dtype;
    nothing is promised for a ``+inf`` value. Positions that are not read
    have a zero gradient.

    The checks are those of :func:`score_entropy`, except that the support
    rules of a prediction (normalization, a zero mask probability) do not
    apply to a score; instead the entries read must not be NaN or ``+inf``.
    The time quantities must be in ``(0, 1)`` as computed: ``0 < alpha < 1``
    and ``0 < one_minus_alpha < 1``. An impossible pair at a valid position
    (``q(x_t | x_0) = 0``) raises ``ValueError``.

    Computed with autocast disabled in the dtype of ``log_score``.

    Args:
        log_score: ``log s_y``, ``[B, L, V]``, float32 or float64 (the dtype
            of ``log_pi``).
        x0: Clean tokens, ``[B, L]`` long, in ``[0, V)`` at valid positions.
        xt: Tokens at time ``t``, ``[B, L]`` long, in ``[0, V)`` everywhere.
        alpha: ``alpha_t``, ``[B]``, in ``(0, 1)``.
        one_minus_alpha: ``1 - alpha_t`` from the schedule, ``[B]``, in
            ``(0, 1)``.
        alpha_prime: ``alpha'_t``, ``[B]``, finite and at most 0.
        log_pi: Log-prior ``[V]``, a point mass or uniform.
        attention_mask: ``[B, L]`` bool, or ``None`` (all valid).

    Returns:
        ``[B]`` in the dtype of ``log_score``; 0 for a sequence without a
        position that contributes.

    Raises:
        TypeError: For an argument of the wrong type.
        ValueError: For a shape, device, dtype, value or prior outside the
            contract, an impossible pair at a valid position, or a NaN or
            ``+inf`` among the entries read.
    """
    xt = _tokens("xt", xt)
    x0 = _tokens("x0", x0)
    if x0.shape != xt.shape:
        raise ValueError(
            f"x0 and xt must have the same shape, got {tuple(x0.shape)} and "
            f"{tuple(xt.shape)}"
        )
    _same_device("x0", x0, xt.device)
    log_pi, _ = _log_pi(log_pi, xt.device)
    size = log_pi.shape[0]
    log_score = _log_score_input(log_score, xt, log_pi)
    batch = xt.shape[0]
    alpha = _time("alpha", alpha, batch, xt.device, xt.shape[1])
    one_minus_alpha = _time(
        "one_minus_alpha", one_minus_alpha, batch, xt.device, xt.shape[1]
    )
    alpha_prime = _alpha_prime(alpha_prime, batch, xt.device, xt.shape[1])
    _inside("alpha", alpha)
    _inside("one_minus_alpha", one_minus_alpha)
    valid = _valid(attention_mask, xt)
    _in_range("xt", xt, size, None)
    _in_range("x0", x0, size, valid)
    dtype = log_score.dtype
    with _no_autocast(xt.device):
        log_a, log_b = _log(alpha, dtype), _log(one_minus_alpha, dtype)
        log_pi = log_pi.to(dtype)
        states = torch.arange(size, device=xt.device)
        x0_safe = torch.where(valid, x0, xt)
        log_pi_j = log_pi[xt][..., None]  # [B, L, 1]
        log_q_t = _log_mix(log_a, log_b + log_pi_j, (x0_safe == xt)[..., None])
        impossible = torch.isneginf(log_q_t[..., 0]) & valid
        if bool(impossible.any()):
            b, i = _where(impossible)
            raise ValueError(
                f"q(x_t | x_0) = 0 at position [{b}, {i}] (x0 = {x0[b, i].item()}, "
                f"xt = {xt[b, i].item()}, alpha = {alpha[b].item()}): the pair "
                "cannot occur"
            )
        # A position contributes where the forward rate into x_t is positive.
        live = valid & ~torch.isneginf(log_pi[xt]) & (alpha_prime < 0)[:, None]
        at_xt = xt[..., None] == states
        read = live[..., None] & ~at_xt
        _read_entries(log_score, read)
        # log r_y = log q(y | x_0) - log q(x_t | x_0); finite q(x_t | x_0)
        # stands in where the position does not contribute.
        log_q = _log_mix(log_a, log_b + log_pi, x0_safe[..., None] == states)
        log_r = log_q - torch.where(live[..., None], log_q_t, 0.0)
        with_ratio = read & ~torch.isneginf(log_r)
        # Safe entries where they are not read, so that no branch makes NaN.
        log_s = torch.where(read, log_score, 0.0)
        log_u = torch.where(
            with_ratio, log_s - torch.where(with_ratio, log_r, 0.0), 0.0
        )
        delta = torch.expm1(log_u)  # u - 1
        r = torch.where(with_ratio, log_r, 0.0).exp()
        bracket_ratio = r * delta * _phi_over_delta(delta, log_u)
        bracket_zero = torch.where(read & ~with_ratio, log_s, 0.0).exp()
        terms = torch.where(
            with_ratio, bracket_ratio, torch.where(read, bracket_zero, 0.0)
        )
        rate = (-alpha_prime.to(dtype) / alpha.to(dtype))[:, None] * log_pi[xt].exp()
        value = torch.where(live, rate * terms.sum(-1), 0.0)
        return value.sum(-1)


def analytic_score_log_probs(
    log_score: Tensor,
    xt: Tensor,
    alpha_s: Tensor,
    one_minus_alpha_s: Tensor,
    alpha_t: Tensor,
    one_minus_alpha_t: Tensor,
    alpha_drop: Tensor,
    log_pi: Tensor,
    attention_mask: Tensor | None = None,
    *,
    dtype: torch.dtype | None = None,
) -> Tensor:
    """``log p(x_s = . | x_t)`` of the analytic (Tweedie) step of a score (note, 7.1).

    SEDD's eq. 19 (Algorithm 2) written in the closed form of the family. At
    a position with ``j = x_t`` and ``s_j = 1`` (the diagonal, not read):

        rho = alpha_t / alpha_s,   S = sum_z s_z = 1 + sum_{z != j} s_z
        hat_s_y = s_y / rho - ((alpha_s - alpha_t) / alpha_t) pi_y S
        p(x_s = y | x_t = j) ∝ max(0, hat_s_y) (rho delta(j, y) + (1 - rho) pi_j)

    The second factor is ``q(x_t = j | x_s = y)``. With the score derived
    from a prediction of ``x_0`` (:func:`log_score_from_x0`) this is the
    posterior mixture of :func:`reverse_log_probs` (the note, 7). For any
    other score it is an approximation: ``hat_s`` may be negative, and the
    clipping at 0 is the reference's rule; it is not claimed to be the
    kernel of a consistent reverse process. Before the clipping, ``sum_y
    hat_s_y = S >= 1`` for any nonnegative score; a positive weight remains at
    each position that uses the score (the note, 7.1).

    The rule at ``s = 0`` (``one_minus_alpha_s`` exactly 0) under absorbing
    diffusion: the mask state is left out and the rest normalized again,
    since clean data holds no mask; a rule added for any score. If nothing is
    left, that is every clean-state weight computed in float64 is 0, it
    raises ``ValueError``. Possible causes include scores of 0 (``log s_v =
    -inf``), finite ``log s_v`` so negative that ``s_v`` or its weight
    ``s_v (alpha_s / alpha_t) alpha_drop`` underflows to 0 (for example
    ``log s_v = -800``, or ``-744`` with ``alpha_drop = 0.01``), and a zero
    transition factor from the schedule quantities passed in (``alpha_drop =
    0``). Where ``alpha_drop``
    is 0 (``rho = 1``) only the diagonal remains: the position is carried
    over.

    Which entries are read. The score is used at the valid positions with
    ``pi_{x_t} > 0`` (every valid position of uniform diffusion, the masked
    positions of absorbing diffusion), where the entries ``y != x_t`` are
    read: float32 or float64, NaN and ``+inf`` raise ``ValueError``, ``-inf``
    is ``s = 0``. The other positions (unmasked positions of absorbing
    diffusion, ignored positions) are carried over: the point mass on
    ``x_t``.

    Numerics. The computation is in float64 with autocast disabled (or in
    ``dtype`` if one is given), and the result is returned in the dtype of
    ``log_score``. With a ``dtype`` the inputs are converted to it first: the
    log-score, the schedule quantities as passed (callers compute them, the
    samplers in float64) and ``pi`` (formed exactly, a point mass or ``1 /
    V``, in float64); then the arithmetic on the score (its ``exp``, ``S``,
    ``hat_s``, the clipping, the product with the transition factor, the
    normalization and the log) runs in that dtype. With ``torch.float32`` a
    log-score whose ``exp`` underflows in float32 (below about ``-103``) is
    then a score of 0, and the statements about float64 below hold with
    float32 in its place. The schedule
    quantities are used as given (callers form ``alpha_drop`` as
    ``one_minus_alpha(t) - one_minus_alpha(s)``): ``rho = alpha_t /
    alpha_s``, ``1 - rho = alpha_drop / alpha_s``, ``1 / rho = alpha_s /
    alpha_t`` and ``(alpha_s - alpha_t) / alpha_t = alpha_drop / alpha_t``,
    none of them by a subtraction of ``alpha``. ``S`` is formed with
    ``logsumexp``; a finite ``log_score`` whose ``exp`` underflows is a score
    of 0 (the error of each entry is below float64's smallest normal number).
    Where ``s_y / rho``, ``((alpha_s - alpha_t) / alpha_t) pi_y S`` or the
    normalizing sum is not finite in float64, or the sum is not positive,
    ``ValueError`` names the position. Extreme finite inputs (overflow,
    cancellation) are not promised to be handled exactly: near the clipping
    the absolute error of ``hat_s_y`` is of the order of float64's machine
    epsilon times the sum of the magnitudes of its two terms, and below that
    neither its sign nor its value is promised.

    No gradient is promised: it is a sampling step.

    Args:
        log_score: ``log s_y``, ``[B, L, V]``, float32 or float64 (the dtype
            of ``log_pi``).
        xt: Tokens at time ``t``, ``[B, L]`` long, in ``[0, V)`` everywhere.
        alpha_s, one_minus_alpha_s, alpha_t, one_minus_alpha_t, alpha_drop:
            The schedule at ``s < t``, each ``[B]``, finite in ``[0, 1]``,
            with ``alpha_s >= alpha_t`` and ``0 < alpha_t < 1`` and ``0 <
            one_minus_alpha_t < 1`` as computed. ``s = 0`` is allowed
            (``alpha_s = 1``, ``one_minus_alpha_s = 0``).
        log_pi: Log-prior ``[V]``, a point mass or uniform.
        attention_mask: ``[B, L]`` bool, or ``None`` (all valid).
        dtype: The dtype of the computation: ``None`` (float64),
            ``torch.float32`` or ``torch.float64``.

    Returns:
        ``[B, L, V]`` in the dtype of ``log_score``.

    Raises:
        TypeError: For an argument of the wrong type.
        ValueError: For a shape, device, dtype, value or prior outside the
            contract, a NaN or ``+inf`` among the entries read, an
            intermediate value that is not finite, or a position left without
            a positive weight.
    """
    if dtype is not None and dtype not in _FLOATS:
        raise ValueError(
            f"dtype must be None, torch.float32 or torch.float64, got {dtype}"
        )
    xt = _tokens("xt", xt)
    log_pi, mask_index = _log_pi(log_pi, xt.device)
    size = log_pi.shape[0]
    log_score = _log_score_input(log_score, xt, log_pi)
    sched = _schedule(
        (alpha_s, one_minus_alpha_s, alpha_t, one_minus_alpha_t, alpha_drop),
        xt.shape[0],
        xt.device,
        xt.shape[1] if xt.dim() >= 2 else 1,
    )
    _inside("alpha_t", sched[2])
    _inside("one_minus_alpha_t", sched[3])
    valid = _valid(attention_mask, xt)
    _in_range("xt", xt, size, None)
    used = valid & ~torch.isneginf(log_pi[xt])
    states = torch.arange(size, device=xt.device)
    at_xt = xt[..., None] == states
    read = used[..., None] & ~at_xt
    _read_entries(log_score, read)
    work = torch.float64 if dtype is None else dtype
    name = str(work).removeprefix("torch.")
    with _no_autocast(xt.device), torch.no_grad():
        a_s, b_s, a_t, _, drop = (q.to(work)[:, None, None] for q in sched)
        pi = _prior_probs(log_pi, mask_index).to(work)  # [V]
        pi_j = pi[xt][..., None]  # [B, L, 1]
        # log s with the diagonal s_j = 1; entries that are not read are 0.
        log_s = torch.where(read, log_score.to(work), -torch.inf)
        log_s = torch.where(at_xt, 0.0, log_s)
        total = log_s.logsumexp(-1, keepdim=True).exp()  # S
        first = log_s.exp() * (a_s / a_t)  # s_y / rho
        second = (drop / a_t) * pi * total  # ((a_s - a_t) / a_t) pi_y S
        _finite("s_y / rho", first, used, name)
        _finite("((alpha_s - alpha_t) / alpha_t) pi_y S", second, used, name)
        step = torch.where(at_xt, a_t / a_s, 0.0) + (drop / a_s) * pi_j
        weight = (first - second).clamp_min(0.0) * step
        final = None
        if mask_index is not None:
            # At s = 0 the mask state is left out (clean data has no mask).
            final = (b_s == 0) & (states == mask_index)
            weight = torch.where(final, 0.0, weight)
        norm = weight.sum(-1, keepdim=True)
        _finite("the normalizing sum", norm, used, name)
        empty = ~(norm[..., 0] > 0) & used
        if bool(empty.any()):
            b, i = _where(empty)
            at_end = mask_index is not None and bool(sched[1][b] == 0)
            reason = (
                "at the last step (s = 0) every clean-state weight computed in "
                f"{name} is 0; possible causes include clean-state scores of 0 "
                "(log s_v = -inf), finite log s_v so negative that s_v or its "
                "weight underflows to 0, and a zero transition factor from the "
                "schedule quantities passed in (alpha_drop = 0)"
                if at_end
                else "no state has a positive weight"
            )
            raise ValueError(
                f"the analytic step has no positive weight at position [{b}, {i}] "
                f"(x_t = {xt[b, i].item()}): {reason}"
            )
        safe = torch.where(used[..., None], norm, 1.0)
        out = (weight / safe).log()
        out = torch.where(used[..., None], out, _point_mass(xt, size, work))
        return out.to(log_score.dtype)


def _finite(name: str, value: Tensor, where: Tensor, dtype_name: str) -> None:
    """``ValueError`` naming the first position where ``value`` is not finite."""
    bad = (~torch.isfinite(value)).any(-1) & where
    if bool(bad.any()):
        b, i = _where(bad)
        raise ValueError(
            f"{name} is not finite in {dtype_name} at position [{b}, {i}] of the "
            "analytic step; the score is too large for the step"
        )


# --- The total noise level -----------------------------------------------------------


def total_noise(one_minus_alpha: Tensor) -> Tensor:
    """The total noise level ``sigma_bar = -log alpha_t``, from ``1 - alpha_t``.

    Computed as ``-log1p(-(1 - alpha_t))``, so it is accurate where
    ``alpha_t`` is close to one (small ``t``) and is never formed by
    subtraction. For the log-linear schedule it is the reference's
    ``-log1p(-(1 - eps) t)``. It is 0 at ``1 - alpha_t = 0`` (``t = 0``),
    increases with ``1 - alpha_t``, and is ``+inf`` at ``1 - alpha_t = 1``
    (``alpha_t = 0``); for an input outside ``[0, 1]`` the result is not
    specified. Nothing else is checked.

    This is the quantity that a network conditioned on the total noise
    receives (``DiffusionState.total_noise``): this function applied to
    ``schedule.one_minus_alpha`` of the float64 time, with autocast disabled,
    and rounded to float32.

    Args:
        one_minus_alpha: ``1 - alpha_t``, floating point, any shape; pass
            ``schedule.one_minus_alpha(t)``.

    Returns:
        ``sigma_bar``, with the shape, dtype and device of ``one_minus_alpha``,
        computed in that dtype with autocast disabled.

    Raises:
        TypeError: If ``one_minus_alpha`` is not a floating-point tensor.
    """
    quantity = _tensor("one_minus_alpha", one_minus_alpha)
    if not quantity.is_floating_point():
        raise TypeError(f"one_minus_alpha must be floating point, got {quantity.dtype}")
    with _no_autocast(quantity.device):
        return -torch.log1p(-quantity)
