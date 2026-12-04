"""Muon for matrices with a Nesterov Adam for the other parameters."""

import math
from collections.abc import Callable, Iterable
from typing import Any

import torch
from torch import Tensor, nn

from dlmkit.functional import newton_schulz

__all__ = ["Muon", "muon_param_groups"]

_RULES = ("muon", "adam")
_ORIENTATIONS = ("out_in", "in_out")
# float16 is left out: the default eps of 1e-8 rounds to zero in it, so a
# zero gradient would give 0 / 0 in either rule.
_DTYPES = (torch.float32, torch.float64, torch.bfloat16)


def _shape_factor(shape: torch.Size, orientation: str) -> float:
    """``sqrt(max(1, fan_out / fan_in))`` of a matrix stored as ``(out, in)``
    (``"out_in"``, a Linear weight) or ``(in, out)`` (``"in_out"``)."""
    rows, cols = shape
    fan_out, fan_in = (rows, cols) if orientation == "out_in" else (cols, rows)
    return math.sqrt(max(1.0, fan_out / fan_in))


def muon_param_groups(module: nn.Module) -> list[dict[str, Any]]:
    """Split the trainable parameters of ``module`` into :class:`Muon`'s
    groups.

    A trainable matrix goes to the Muon group, declared ``(out, in)``, only
    when every place it is registered in ``module`` is the ``weight`` of an
    ``nn.Linear`` (subclasses included). Every trainable parameter that is
    not two-dimensional (biases, normalization weights, three-dimensional
    tokens) goes to the Adam group. Any other trainable matrix is rejected,
    since its orientation, which sets Muon's shape factor, is not known: an
    embedding table, a raw matrix, a Linear weight that is also registered
    elsewhere (tied to an embedding, or under another name, also on the
    Linear itself), and the weight
    of a parametrized Linear (the parameter then lives under
    ``parametrizations.weight.original``). Only registrations are seen: a
    Linear weight that a forward pass also uses another way (transposed, in
    ``x @ W``) is not detected. Parameters with ``requires_grad=False`` are
    left out, a parameter appears once, and empty groups are left out. To
    train a rejected matrix with Muon, build the groups yourself and declare
    its ``"orientation"``.

    Returns:
        ``[{"params": [...], "rule": "muon", "orientation": "out_in"},
        {"params": [...], "rule": "adam"}]``, in the order of
        ``module.named_parameters()``.

    Raises:
        ValueError: If a trainable matrix is not only an ``nn.Linear``
            weight.
    """
    registrations: dict[int, list[tuple[str, bool]]] = {}
    for prefix, owner in module.named_modules(remove_duplicate=False):
        # _parameters, not named_parameters: the latter drops a second
        # registration of the same parameter on one module.
        for name, param in owner._parameters.items():
            if param is None:
                continue
            full = f"{prefix}.{name}" if prefix else name
            linear_weight = isinstance(owner, nn.Linear) and name == "weight"
            entries = registrations.setdefault(id(param), [])
            if (full, linear_weight) not in entries:
                entries.append((full, linear_weight))
    muon: list[nn.Parameter] = []
    adam: list[nn.Parameter] = []
    for name, param in module.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim != 2:
            adam.append(param)
            continue
        entries = registrations[id(param)]
        others = [full for full, linear_weight in entries if not linear_weight]
        if not others:
            muon.append(param)
        elif len(entries) > len(others):
            linear = [full for full, linear_weight in entries if linear_weight]
            raise ValueError(
                f"the nn.Linear weight {', '.join(repr(n) for n in linear)} is "
                f"also registered as {', '.join(repr(n) for n in others)}; its "
                "orientation there, which sets Muon's shape factor, is not "
                "known. Build the groups yourself with an explicit 'orientation'"
            )
        else:
            raise ValueError(
                f"parameter {name!r} is a trainable matrix of shape "
                f"{tuple(param.shape)} that is not an nn.Linear weight; its "
                "orientation, which sets Muon's shape factor, is not known. "
                "Store it as an nn.Linear, freeze it, or build the groups "
                "yourself with an explicit 'orientation'"
            )
    groups: list[dict[str, Any]] = []
    if muon:
        groups.append({"params": muon, "rule": "muon", "orientation": "out_in"})
    if adam:
        groups.append({"params": adam, "rule": "adam"})
    return groups


def _check_number(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {value!r}")
    try:
        return float(value)
    except OverflowError:
        raise ValueError(f"{name} is too large for a float, got {value}") from None


def _check_unit_interval(name: str, value: object) -> None:
    value = _check_number(name, value)
    if not 0.0 <= value < 1.0:
        raise ValueError(f"{name} must be in [0, 1), got {value}")


def _check_positive(name: str, value: object) -> None:
    value = _check_number(name, value)
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be finite and positive, got {value}")


class Muon(torch.optim.Optimizer):
    """Muon for matrices and a Nesterov Adam for every other parameter, with
    optional clipping of the global gradient norm over both.

    Every parameter group names its update rule in the key ``"rule"``:
    ``"muon"`` for two-dimensional parameters and ``"adam"`` for all others
    (a matrix in an Adam group is rejected). A Muon group also declares the
    orientation of its matrices in ``"orientation"``: ``"out_in"`` for a
    matrix stored as ``(out, in)`` (the weight of ``nn.Linear``) and
    ``"in_out"`` for one stored as ``(in, out)`` (a raw matrix ``K`` used as
    ``x @ K``). The orientation sets only Muon's shape factor.
    :func:`muon_param_groups` builds the groups from a module. Parameters
    must be float32, float64 or bfloat16 (float16 is rejected: ``1e-8``
    rounds to zero in it).

    One step, with gradient ``g`` and step count ``k = 1, 2, ...``:

    - **Clipping** (when ``max_grad_norm`` is set), before either rule: every
      gradient is multiplied by ``min(1, max_grad_norm / ||g||)``, with
      ``||g||`` the Euclidean norm over all parameters of all groups. The
      gradients themselves (``param.grad``) are not changed.
    - **Muon** (``momentum = b``): ``mu = b mu + (1 - b) g``, the Nesterov
      momentum with bias correction ``m = b mu / (1 - b^(k+1)) + (1 - b) g /
      (1 - b^k)``, ``X = newton_schulz(m, eps=normalization_eps)`` (from
      :mod:`dlmkit.functional`: five quintic iterations after dividing
      by the Frobenius norm plus ``normalization_eps``, in the parameter's
      dtype with the coefficients cast to it), and ``param -= lr *
      sqrt(max(1, fan_out / fan_in)) * X``.
    - **Adam** (``betas = (b1, b2)``): ``mu = b1 mu + (1 - b1) g``, ``nu = b2
      nu + (1 - b2) g^2``, ``m = b1 mu / (1 - b1^(k+1)) + (1 - b1) g / (1 -
      b1^k)``, ``v = nu / (1 - b2^k)`` and ``param -= lr * m / (sqrt(v) +
      eps)``.

    There is no weight decay. A parameter whose gradient is ``None`` takes
    its step with a zero gradient (its momentum still moves it), so every
    parameter steps every time; leave a parameter out of the optimizer to
    keep it fixed. The learning rate is each group's ``"lr"``, which a
    learning-rate scheduler scales for both rules alike.

    Every setting, ``max_grad_norm`` included, is a group key with the
    constructor's value as its default, so ``state_dict`` carries them and
    ``load_state_dict`` restores them (a restored checkpoint clips, or does
    not, as the saved optimizer did). ``max_grad_norm`` must be the same in
    every group, since one norm covers all of them. The eps of each group's
    rule (``eps`` for Adam, ``normalization_eps`` for Muon) must not round to
    zero in its parameters' dtype.

    What is checked, and when:

    - ``add_param_group`` checks the new group with the others (settings,
      rule, orientation, dimensions, a non-empty Muon matrix, dtype,
      epsilon) and, if it or torch's own addition fails, leaves the groups as
      they were.
    - ``load_state_dict`` checks the saved groups' settings on the current
      parameters before handing the load to torch; a failure inside torch's
      own load is not rolled back.
    - ``step`` runs the closure, then checks the same group properties and
      that no gradient is sparse, before changing any parameter or state.
      Gradient values are not checked: a non-finite gradient propagates as
      in other torch optimizers, and with clipping it also makes the global
      scale non-finite.

    Args:
        params: Parameter groups, each with ``"rule"`` and, for Muon,
            ``"orientation"``.
        lr: Learning rate of both rules; finite and non-negative.
        momentum: Muon's momentum coefficient, in ``[0, 1)``.
        normalization_eps: Added to the Frobenius norm before the
            Newton-Schulz iteration; finite and positive.
        betas: Adam's coefficients of the running averages of the gradient
            and of its square, each in ``[0, 1)``.
        eps: Adam's term added to the denominator; finite and positive.
        max_grad_norm: Threshold of the global gradient norm, finite and
            positive; ``None`` does not clip.

    Raises:
        ValueError: For an invalid setting, a group without a known
            ``"rule"``, a Muon group without a known ``"orientation"``, a
            parameter of the wrong dimension for its rule or of an
            unsupported dtype, an empty Muon matrix, a number too large for a
            float, an Adam group with an ``"orientation"``, an
            eps that rounds to zero in its parameters' dtype, or groups with
            different ``max_grad_norm``.
        TypeError: For a setting of the wrong type (a non-number, betas
            that are not a pair).
    """

    def __init__(
        self,
        params: Iterable[dict[str, Any]],
        *,
        lr: float,
        momentum: float = 0.95,
        normalization_eps: float = 1e-8,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        max_grad_norm: float | None = None,
    ) -> None:
        defaults = {
            "lr": lr,
            "momentum": momentum,
            "normalization_eps": normalization_eps,
            "betas": betas,
            "eps": eps,
            "max_grad_norm": max_grad_norm,
        }
        super().__init__(list(params), defaults)

    def add_param_group(self, param_group: dict[str, Any]) -> None:
        count = len(self.param_groups)
        try:
            super().add_param_group(param_group)
            _check_groups(self.param_groups)
        except BaseException:
            del self.param_groups[count:]
            raise

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        saved = state_dict["param_groups"]
        if len(saved) == len(self.param_groups):
            # Check the saved settings on the current parameters before
            # anything is replaced; torch itself rejects other mismatches.
            _check_groups(
                [
                    {**group, "params": current["params"]}
                    for group, current in zip(saved, self.param_groups, strict=True)
                ]
            )
        super().load_state_dict(state_dict)

    @torch.no_grad()
    def step(self, closure: Callable[[], Any] | None = None) -> Any:
        """Take one step; ``closure``, if given, re-evaluates the loss with
        gradients enabled and its value is returned."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        # After the closure, which may edit the groups, and before anything
        # changes.
        _check_groups(self.param_groups)
        entries = [
            (group, param, _gradient(param))
            for group in self.param_groups
            for param in group["params"]
        ]
        if not entries:
            return loss
        max_grad_norm = self.param_groups[0]["max_grad_norm"]
        scale = None
        if max_grad_norm is not None:
            scale = _clip_scale([grad for _, _, grad in entries], max_grad_norm)
        for group, param, grad in entries:
            if scale is not None:
                # One clipped copy at a time; param.grad stays as it is.
                grad = grad * scale.to(grad.device, grad.dtype)
            if group["rule"] == "muon":
                self._muon_step(group, param, grad)
            elif group["rule"] == "adam":
                self._adam_step(group, param, grad)
            else:  # unreachable after _check_groups
                raise ValueError(f"unknown rule {group['rule']!r}")
        return loss

    def _muon_step(self, group: dict[str, Any], param: Tensor, grad: Tensor) -> None:
        state = self.state[param]
        if not state:
            state["step"] = 0
            state["momentum"] = torch.zeros_like(param)
        state["step"] += 1
        k = state["step"]
        b = group["momentum"]
        mu = state["momentum"]
        mu.mul_(b).add_(grad, alpha=1 - b)
        nesterov = mu * (b / (1 - b ** (k + 1))) + grad * ((1 - b) / (1 - b**k))
        direction = newton_schulz(nesterov, eps=group["normalization_eps"])
        factor = _shape_factor(param.shape, group["orientation"])
        param.add_(direction, alpha=-group["lr"] * factor)

    def _adam_step(self, group: dict[str, Any], param: Tensor, grad: Tensor) -> None:
        state = self.state[param]
        if not state:
            state["step"] = 0
            state["momentum"] = torch.zeros_like(param)
            state["second_moment"] = torch.zeros_like(param)
        state["step"] += 1
        k = state["step"]
        b1, b2 = group["betas"]
        mu = state["momentum"]
        nu = state["second_moment"]
        mu.mul_(b1).add_(grad, alpha=1 - b1)
        nu.mul_(b2).addcmul_(grad, grad, value=1 - b2)
        nesterov = mu * (b1 / (1 - b1 ** (k + 1))) + grad * ((1 - b1) / (1 - b1**k))
        denominator = (nu / (1 - b2**k)).sqrt_().add_(group["eps"])
        param.addcdiv_(nesterov, denominator, value=-group["lr"])


def _gradient(param: Tensor) -> Tensor:
    grad = param.grad
    if grad is None:
        return torch.zeros_like(param)
    if grad.is_sparse:
        raise ValueError("Muon does not support sparse gradients")
    return grad


def _clip_scale(grads: list[Tensor], max_grad_norm: float) -> Tensor:
    """``min(1, max_grad_norm / ||g||)`` over all gradients, computed in the
    widest of their dtypes and at least float32."""
    dtype = torch.float32
    for grad in grads:
        dtype = torch.promote_types(dtype, grad.dtype)
    device = grads[0].device
    norms = torch.stack(
        [torch.linalg.vector_norm(g, dtype=dtype).to(device) for g in grads]
    )
    total = torch.linalg.vector_norm(norms)
    return (max_grad_norm / total).clamp(max=1.0)


def _check_groups(groups: list[dict[str, Any]]) -> None:
    for group in groups:
        _check_group(group)
    norms = {group["max_grad_norm"] for group in groups}
    if len(norms) > 1:
        values = sorted(norms, key=str)
        raise ValueError(f"max_grad_norm must be the same in every group, got {values}")


def _check_group(group: dict[str, Any]) -> None:
    rule = group.get("rule")
    if rule not in _RULES:
        raise ValueError(f"each group needs 'rule' in {_RULES}, got {rule!r}")
    if rule == "muon":
        orientation = group.get("orientation")
        if orientation not in _ORIENTATIONS:
            raise ValueError(
                f"a Muon group needs 'orientation' in {_ORIENTATIONS}, "
                f"got {orientation!r}"
            )
    elif "orientation" in group:
        raise ValueError("an Adam group takes no 'orientation'")
    for param in group["params"]:
        if (param.ndim == 2) != (rule == "muon"):
            kind = "only" if rule == "muon" else "no"
            raise ValueError(
                f"a {rule} group holds {kind} 2-dimensional parameters, got "
                f"shape {tuple(param.shape)}"
            )
        if rule == "muon" and param.numel() == 0:
            raise ValueError(
                f"a Muon matrix must not be empty, got shape {tuple(param.shape)}"
            )
        if param.dtype not in _DTYPES:
            raise ValueError(
                f"parameters must be float32, float64 or bfloat16, got "
                f"{param.dtype} (float16 is not supported: eps rounds to zero)"
            )
    lr = _check_number("lr", group["lr"])
    if not (math.isfinite(lr) and lr >= 0):
        raise ValueError(f"lr must be finite and non-negative, got {lr}")
    _check_unit_interval("momentum", group["momentum"])
    _check_positive("normalization_eps", group["normalization_eps"])
    betas = group["betas"]
    if not isinstance(betas, (tuple, list)):
        raise TypeError(f"betas must be a pair of numbers, got {betas!r}")
    if len(betas) != 2:
        raise ValueError(f"betas must be two values in [0, 1), got {betas}")
    for beta in betas:
        _check_unit_interval("betas", beta)
    _check_positive("eps", group["eps"])
    if group["max_grad_norm"] is not None:
        _check_positive("max_grad_norm", group["max_grad_norm"])
    # The eps of the group's rule is added in the parameter's dtype: it must
    # not round to zero there, or a zero gradient gives 0 / 0.
    name = "normalization_eps" if rule == "muon" else "eps"
    for dtype in {param.dtype for param in group["params"]}:
        if torch.tensor(float(group[name]), dtype=dtype) == 0:
            raise ValueError(f"{name} {group[name]} rounds to zero in {dtype}")
