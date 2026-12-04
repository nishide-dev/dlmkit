"""Tests for the Muon optimizer with its Adam partition.

The expected values are computed here from the update equations written out
in scalar form (the Newton-Schulz iteration acts on each singular value
through one odd polynomial), not from the implementation.
"""

import io
import math

import pytest
import torch
from torch import Tensor, nn

from dlmkit.training import Muon, muon_param_groups

# The Newton-Schulz coefficients and iteration count of the method.
A, B, C = 3.4445, -4.7750, 2.0315
STEPS = 5
MOMENTUM = 0.95
BETAS = (0.9, 0.999)
EPS = 1e-8
EPS64 = torch.finfo(torch.float64).eps
# Rounding of the iteration in float64. Normalized singular values lie in
# [0, 1]; f(s) = a s + b s^3 + c s^5 maps [0, 1.2025] into itself and
# |f'| <= 4 there (checked in the Newton-Schulz tests of dlmkit.functional). An error of
# one step is carried to the next scaled by at most 4, and each step rounds
# products of at most 8 terms per entry, so five steps stay below
# 4**5 * 100 * eps.
NS_TOL = 4**STEPS * 100 * EPS64


def _poly(s: float, steps: int = STEPS) -> float:
    for _ in range(steps):
        s = A * s + B * s**3 + C * s**5
    return s


def _muon_direction(diagonal: list[float]) -> list[float]:
    """Newton-Schulz of a matrix whose only nonzero entries are ``diagonal``
    on its main diagonal: each entry maps through the polynomial after the
    division by the Frobenius norm plus eps."""
    norm = math.sqrt(sum(d * d for d in diagonal))
    return [_poly(d / (norm + EPS)) for d in diagonal]


def _diagonal(shape: tuple[int, int], values: list[float]) -> Tensor:
    matrix = torch.zeros(shape, dtype=torch.float64)
    for i, value in enumerate(values):
        matrix[i, i] = value
    return matrix


def _matrix_param(shape: tuple[int, int]) -> nn.Parameter:
    generator = torch.Generator().manual_seed(1)
    return nn.Parameter(torch.randn(shape, generator=generator, dtype=torch.float64))


def _vector_param() -> nn.Parameter:
    return nn.Parameter(torch.tensor([0.3, -0.2, 0.1], dtype=torch.float64))


def _muon(param: nn.Parameter, orientation: str, lr: float = 0.1) -> Muon:
    group = {"params": [param], "rule": "muon", "orientation": orientation}
    return Muon([group], lr=lr)


def _adam(param: nn.Parameter, lr: float = 0.1) -> Muon:
    return Muon([{"params": [param], "rule": "adam"}], lr=lr)


def _step(optimizer: Muon, grads: dict[Tensor, Tensor]) -> None:
    for param, grad in grads.items():
        param.grad = grad.clone()
    optimizer.step()


# --- Muon: one step, the shape factor and both orientations ---------------


@pytest.mark.parametrize(
    ("shape", "orientation", "factor"),
    [
        # nn.Linear(3, 2).weight: (out, in) = (2, 3), wide; fan_out < fan_in.
        ((2, 3), "out_in", 1.0),
        # nn.Linear(2, 3).weight: (out, in) = (3, 2), tall; sqrt(3 / 2).
        ((3, 2), "out_in", math.sqrt(3 / 2)),
        # A raw (in, out) matrix used as x @ K: (2, 3) maps 2 to 3 features.
        ((2, 3), "in_out", math.sqrt(3 / 2)),
        ((3, 2), "in_out", 1.0),
        ((2, 2), "out_in", 1.0),
        ((2, 2), "in_out", 1.0),
    ],
)
def test_muon_first_step_by_hand(
    shape: tuple[int, int], orientation: str, factor: float
) -> None:
    param = _matrix_param(shape)
    start = param.detach().clone()
    optimizer = _muon(param, orientation, lr=0.1)

    _step(optimizer, {param: _diagonal(shape, [3.0, -4.0])})

    # Step 1: mu = (1 - b) g and the corrected momentum is
    # b mu / (1 - b^2) + (1 - b) g / (1 - b) = g (1 + 2b) / (1 + b).
    scale = (1 + 2 * MOMENTUM) / (1 + MOMENTUM)
    direction = _muon_direction([3.0 * scale, -4.0 * scale])
    expected = start - 0.1 * factor * _diagonal(shape, direction)
    torch.testing.assert_close(param.detach(), expected, rtol=0, atol=NS_TOL)


def test_the_documented_factors_of_rectangular_linear_weights() -> None:
    # A Linear layer's weight is (out, in): the factor is
    # sqrt(max(1, fan_out / fan_in)) whichever way the rectangle points.
    widening = nn.Linear(2, 8)  # weight (8, 2)
    narrowing = nn.Linear(8, 2)  # weight (2, 8)
    net = nn.Sequential(widening, narrowing).double()
    optimizer = Muon(muon_param_groups(net), lr=1.0)
    grads = {
        widening.weight: _diagonal((8, 2), [3.0, -4.0]),
        narrowing.weight: _diagonal((2, 8), [3.0, -4.0]),
    }
    before = {param: param.detach().clone() for param in grads}
    for param in (widening.bias, narrowing.bias):
        param.grad = torch.zeros_like(param)

    _step(optimizer, grads)

    # The same gradient pattern gives the same Newton-Schulz output entries;
    # only the factor differs: 2 for the (8, 2) weight, 1 for the (2, 8) one.
    wide_change = (before[widening.weight] - widening.weight.detach())[:2, :2]
    narrow_change = (before[narrowing.weight] - narrowing.weight.detach())[:2, :2]
    torch.testing.assert_close(wide_change, 2.0 * narrow_change, rtol=0, atol=NS_TOL)


def test_orientation_only_changes_the_factor() -> None:
    # A matrix stored as (out, in) and the same matrix stored transposed and
    # declared (in, out) get transposed, identical updates.
    generator = torch.Generator().manual_seed(2)
    weight = torch.randn(3, 5, generator=generator, dtype=torch.float64)
    grads = [
        torch.randn(3, 5, generator=generator, dtype=torch.float64) for _ in range(3)
    ]
    stored = nn.Parameter(weight.clone())
    transposed = nn.Parameter(weight.T.clone())
    out_in = _muon(stored, "out_in")
    in_out = _muon(transposed, "in_out")

    for grad in grads:
        _step(out_in, {stored: grad})
        _step(in_out, {transposed: grad.T})

    assert torch.equal(stored.detach(), transposed.detach().T)


# --- Adam partition ----------------------------------------------------------


def _nesterov_adam(grads: list[float], lr: float) -> list[float]:
    """The parameter's change after each step, from the scalar recurrences."""
    b1, b2 = BETAS
    mu = nu = 0.0
    total = 0.0
    changes = []
    for k, g in enumerate(grads, start=1):
        mu = b1 * mu + (1 - b1) * g
        nu = b2 * nu + (1 - b2) * g * g
        m_hat = b1 * mu / (1 - b1 ** (k + 1)) + (1 - b1) * g / (1 - b1**k)
        v_hat = nu / (1 - b2**k)
        total -= lr * m_hat / (math.sqrt(v_hat) + EPS)
        changes.append(total)
    return changes


def test_adam_first_step_by_hand() -> None:
    param = nn.Parameter(torch.tensor([1.0], dtype=torch.float64))
    optimizer = _adam(param, lr=0.1)

    _step(optimizer, {param: torch.tensor([0.5], dtype=torch.float64)})

    # m_hat = 0.5 (1 + 2 * 0.9) / (1 + 0.9) = 14 / 19, v_hat = 0.25.
    expected = 1.0 - 0.1 * (14 / 19) / (0.5 + 1e-8)
    assert param.item() == pytest.approx(expected, rel=1e-15)


def test_adam_bias_correction_over_three_steps() -> None:
    values = [0.5, -2.0, 0.25]
    param = _vector_param()
    start = param.detach().clone()
    optimizer = _adam(param, lr=0.1)
    grads = [torch.tensor([g, 2 * g, -g], dtype=torch.float64) for g in values]

    for k, grad in enumerate(grads):
        _step(optimizer, {param: grad})
        expected = [
            _nesterov_adam([float(g[i]) for g in grads[: k + 1]], 0.1)[-1]
            for i in range(3)
        ]
        torch.testing.assert_close(
            param.detach() - start,
            torch.tensor(expected, dtype=torch.float64),
            rtol=1e-14,
            atol=0,
        )
    # The first entry's change after each step, worked out separately with
    # the gradients 0.5, -2.0, 0.25.
    literal = [-0.14736841810526322, -0.03986995559690508, -0.02257120954621985]
    assert _nesterov_adam(values, 0.1) == pytest.approx(literal, rel=1e-14)


def test_adam_partition_is_not_torch_adam() -> None:
    # The Nesterov form with its bias correction differs from torch's Adam.
    grads = [torch.tensor([0.5, -2.0, 0.25], dtype=torch.float64) for _ in range(2)]
    ours = _vector_param()
    theirs = _vector_param()
    optimizer = _adam(ours, lr=0.1)
    reference = torch.optim.Adam([theirs], lr=0.1, betas=BETAS, eps=EPS)
    for grad in grads:
        _step(optimizer, {ours: grad})
        theirs.grad = grad.clone()
        reference.step()
    assert (ours.detach() - theirs.detach()).abs().min() > 1e-3


def test_muon_bias_correction_on_the_second_step() -> None:
    shape = (2, 3)
    param = _matrix_param(shape)
    start = param.detach().clone()
    optimizer = _muon(param, "out_in", lr=0.1)
    g1, g2 = [3.0, -4.0], [1.0, 2.0]

    _step(optimizer, {param: _diagonal(shape, g1)})
    _step(optimizer, {param: _diagonal(shape, g2)})

    b = MOMENTUM
    first = [g * (1 + 2 * b) / (1 + b) for g in g1]
    mu2 = [b * (1 - b) * x + (1 - b) * y for x, y in zip(g1, g2, strict=True)]
    second = [
        b * m / (1 - b**3) + (1 - b) * y / (1 - b**2)
        for m, y in zip(mu2, g2, strict=True)
    ]
    change = [
        x + y
        for x, y in zip(_muon_direction(first), _muon_direction(second), strict=True)
    ]
    expected = start - 0.1 * _diagonal(shape, change)
    torch.testing.assert_close(param.detach(), expected, rtol=0, atol=2 * NS_TOL)
    # The diagonal of the total change, worked out separately.
    literal = torch.tensor(
        [-0.14563513759733146, 0.037089353182440825], dtype=torch.float64
    )
    diagonal = (param.detach() - start).diagonal()
    torch.testing.assert_close(diagonal, literal, rtol=0, atol=1e-12)


# --- Partitioning ------------------------------------------------------------


class _Net(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.tokens = nn.Parameter(torch.zeros(1, 4, 6))
        self.proj = nn.Linear(6, 8)
        self.norm = nn.LayerNorm(8)
        self.head = nn.Linear(8, 3, bias=False)
        self.frozen = nn.Linear(3, 3)
        self.frozen.requires_grad_(False)


def test_partition_puts_linear_weights_in_muon_and_the_rest_in_adam() -> None:
    net = _Net()

    groups = muon_param_groups(net)

    muon, adam = groups
    assert muon["rule"] == "muon"
    assert muon["orientation"] == "out_in"
    assert [id(p) for p in muon["params"]] == [id(net.proj.weight), id(net.head.weight)]
    assert adam["rule"] == "adam"
    assert "orientation" not in adam
    expected = [net.tokens, net.proj.bias, net.norm.weight, net.norm.bias]
    assert [id(p) for p in adam["params"]] == [id(p) for p in expected]


def test_partition_counts_a_shared_linear_weight_once() -> None:
    net = _Net()
    tied = nn.Linear(8, 3, bias=False)
    tied.weight = net.head.weight
    net.add_module("tied", tied)

    (muon, _) = muon_param_groups(net)

    assert [id(p) for p in muon["params"]] == [id(net.proj.weight), id(net.head.weight)]


@pytest.mark.parametrize(
    ("name", "module"),
    [
        ("embed.weight", nn.Embedding(5, 4)),
        ("raw", nn.Parameter(torch.zeros(4, 5))),
    ],
)
def test_partition_rejects_a_matrix_of_unknown_orientation(
    name: str, module: nn.Module | nn.Parameter
) -> None:
    net = _Net()
    attribute = name.split(".")[0]
    if isinstance(module, nn.Parameter):
        net.register_parameter(attribute, module)
    else:
        net.add_module(attribute, module)

    with pytest.raises(ValueError, match=rf"'{name}'.*orientation"):
        muon_param_groups(net)


def test_partition_ignores_a_frozen_matrix_of_unknown_orientation() -> None:
    net = _Net()
    embed = nn.Embedding(5, 4)
    embed.requires_grad_(False)
    net.embed = embed
    muon, adam = muon_param_groups(net)
    every = {id(p) for p in muon["params"]} | {id(p) for p in adam["params"]}
    assert id(embed.weight) not in every


def test_partition_leaves_out_an_empty_group() -> None:
    assert [g["rule"] for g in muon_param_groups(nn.LayerNorm(4))] == ["adam"]
    linear = nn.Linear(2, 2, bias=False)
    assert [g["rule"] for g in muon_param_groups(linear)] == ["muon"]


@pytest.mark.parametrize(
    ("group", "match"),
    [
        ({"rule": "muon"}, "orientation"),
        ({"rule": "muon", "orientation": "in"}, "orientation"),
        ({"rule": "adam", "orientation": "out_in"}, "orientation"),
        ({"rule": "sgd"}, "rule"),
        ({}, "rule"),
    ],
)
def test_rejects_an_invalid_group(group: dict[str, str], match: str) -> None:
    param = nn.Parameter(torch.zeros(2, 3))
    with pytest.raises(ValueError, match=match):
        Muon([{"params": [param], **group}], lr=0.1)


@pytest.mark.parametrize("shape", [(3,), (1, 2, 3)])
def test_rejects_a_muon_parameter_that_is_not_a_matrix(shape: tuple[int, ...]) -> None:
    param = nn.Parameter(torch.zeros(shape))
    with pytest.raises(ValueError, match="2-dimensional"):
        _muon(param, "out_in")


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("lr", -1.0),
        ("lr", float("nan")),
        ("momentum", 1.0),
        ("momentum", -0.1),
        ("normalization_eps", 0.0),
        ("eps", 0.0),
        ("eps", float("inf")),
        ("max_grad_norm", 0.0),
        ("max_grad_norm", float("nan")),
    ],
)
def test_rejects_invalid_settings(option: str, value: float) -> None:
    param = nn.Parameter(torch.zeros(2, 3))
    group = {"params": [param], "rule": "muon", "orientation": "out_in"}
    settings = {"lr": 0.1, option: value}
    with pytest.raises(ValueError, match=option):
        Muon(
            [group],
            lr=settings["lr"],
            momentum=settings.get("momentum", MOMENTUM),
            normalization_eps=settings.get("normalization_eps", EPS),
            eps=settings.get("eps", EPS),
            max_grad_norm=settings.get("max_grad_norm"),
        )


@pytest.mark.parametrize("betas", [(1.0, 0.999), (0.9, 1.0), (-0.1, 0.9)])
def test_rejects_invalid_betas(betas: tuple[float, float]) -> None:
    param = nn.Parameter(torch.zeros(3))
    with pytest.raises(ValueError, match="betas"):
        Muon([{"params": [param], "rule": "adam"}], lr=0.1, betas=betas)


def test_rejects_groups_with_different_clipping_thresholds() -> None:
    # One global norm covers every group, so there is one threshold.
    groups = [
        {"params": [nn.Parameter(torch.zeros(3))], "rule": "adam"},
        {
            "params": [nn.Parameter(torch.zeros(3))],
            "rule": "adam",
            "max_grad_norm": 2.0,
        },
    ]
    with pytest.raises(ValueError, match="same in every group"):
        Muon(groups, lr=0.1, max_grad_norm=1.0)


# --- Clipping ---------------------------------------------------------------


def _two_partitions() -> tuple[nn.Parameter, nn.Parameter, Muon]:
    matrix = nn.Parameter(torch.zeros(2, 2, dtype=torch.float64))
    vector = nn.Parameter(torch.zeros(3, dtype=torch.float64))
    optimizer = Muon(
        [
            {"params": [matrix], "rule": "muon", "orientation": "out_in"},
            {"params": [vector], "rule": "adam"},
        ],
        lr=0.1,
        max_grad_norm=1.0,
    )
    return matrix, vector, optimizer


def test_clipping_uses_the_global_norm_over_both_partitions() -> None:
    matrix, vector, optimizer = _two_partitions()
    # Each partition's norm is 0.8; together they are 0.8 sqrt(2) > 1.
    g_matrix = torch.tensor([[0.0, 0.0], [0.0, 0.8]], dtype=torch.float64)
    g_vector = torch.tensor([0.0, -0.8, 0.0], dtype=torch.float64)
    norm = 0.8 * math.sqrt(2)

    _step(optimizer, {matrix: g_matrix, vector: g_vector})

    # The momenta hold (1 - beta) times the clipped gradient.
    scale = 1.0 / norm
    torch.testing.assert_close(
        optimizer.state[matrix]["momentum"], (1 - MOMENTUM) * scale * g_matrix
    )
    torch.testing.assert_close(
        optimizer.state[vector]["momentum"], (1 - BETAS[0]) * scale * g_vector
    )


def test_clipping_comes_before_the_momentum_and_leaves_the_gradient() -> None:
    matrix, vector, optimizer = _two_partitions()
    g1 = torch.tensor([[3.0, 0.0], [0.0, 4.0]], dtype=torch.float64)
    g2 = torch.tensor([[0.1, 0.0], [0.0, 0.2]], dtype=torch.float64)
    zero = torch.zeros(3, dtype=torch.float64)

    _step(optimizer, {matrix: g1, vector: zero})
    assert matrix.grad is not None
    assert torch.equal(matrix.grad, g1)
    _step(optimizer, {matrix: g2, vector: zero})

    # Step 1 is clipped from norm 5 to 1, step 2 (norm below 1) is not.
    expected = MOMENTUM * (1 - MOMENTUM) * g1 / 5 + (1 - MOMENTUM) * g2
    torch.testing.assert_close(optimizer.state[matrix]["momentum"], expected)


def test_no_clipping_without_a_threshold() -> None:
    param = nn.Parameter(torch.zeros(3, dtype=torch.float64))
    optimizer = _adam(param)
    grad = torch.tensor([30.0, 40.0, 0.0], dtype=torch.float64)
    _step(optimizer, {param: grad})
    torch.testing.assert_close(
        optimizer.state[param]["momentum"], (1 - BETAS[0]) * grad
    )


# --- Missing gradients, determinism, state ------------------------------------


def test_a_missing_gradient_counts_as_zero() -> None:
    # Every parameter takes a step every time: a parameter without a gradient
    # moves on its momentum, as with a zero gradient.
    with_none = _vector_param()
    with_zero = _vector_param()
    a = _adam(with_none)
    b = _adam(with_zero)
    grad = torch.tensor([0.5, -2.0, 0.25], dtype=torch.float64)

    _step(a, {with_none: grad})
    _step(b, {with_zero: grad})
    with_none.grad = None
    a.step()
    _step(b, {with_zero: torch.zeros(3, dtype=torch.float64)})

    assert torch.equal(with_none.detach(), with_zero.detach())
    assert a.state[with_none]["step"] == 2


def _three_steps(seed: int) -> tuple[nn.Module, Muon]:
    torch.manual_seed(seed)
    net = _Net()
    optimizer = Muon(muon_param_groups(net), lr=0.01, max_grad_norm=1.0)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(3):
        optimizer.zero_grad()
        x = torch.randn(5, 4, 6, generator=generator)
        net.head(net.norm(net.proj(x + net.tokens))).square().mean().backward()
        optimizer.step()
    return net, optimizer


def test_steps_are_deterministic() -> None:
    first, _ = _three_steps(0)
    second, _ = _three_steps(0)
    for a, b in zip(first.parameters(), second.parameters(), strict=True):
        assert torch.equal(a, b)


def test_closure_is_evaluated_with_gradients() -> None:
    param = nn.Parameter(torch.ones(2, 2))
    optimizer = _muon(param, "out_in")

    def closure() -> Tensor:
        optimizer.zero_grad()
        loss = (param * param).sum()
        loss.backward()
        return loss

    assert optimizer.step(closure).item() == 4.0
    assert optimizer.state[param]["step"] == 1


def test_state_dict_round_trip() -> None:
    net, optimizer = _three_steps(0)
    buffer = io.BytesIO()
    torch.save(optimizer.state_dict(), buffer)
    buffer.seek(0)
    saved = torch.load(buffer, weights_only=True)

    copy = _Net()
    copy.load_state_dict(net.state_dict())
    restored = Muon(muon_param_groups(copy), lr=0.5)
    restored.load_state_dict(saved)

    assert [g["rule"] for g in restored.param_groups] == ["muon", "adam"]
    assert restored.param_groups[0]["orientation"] == "out_in"
    assert restored.param_groups[0]["lr"] == 0.01
    generator = torch.Generator().manual_seed(9)
    grads = [torch.randn(p.shape, generator=generator) for p in net.parameters()]
    for model, opt in ((net, optimizer), (copy, restored)):
        for param, grad in zip(model.parameters(), grads, strict=True):
            param.grad = grad.clone() if param.requires_grad else None
        opt.step()
    for a, b in zip(net.parameters(), copy.parameters(), strict=True):
        assert torch.equal(a, b)


# --- Dimensions and dtypes ----------------------------------------------------


@pytest.mark.parametrize("shape", [(2, 3), (1, 1)])
def test_an_adam_group_rejects_a_matrix(shape: tuple[int, int]) -> None:
    # Matrices are Muon's: an Adam group with one would silently change the
    # method's partition.
    param = nn.Parameter(torch.zeros(shape))
    with pytest.raises(ValueError, match="2-dimensional"):
        _adam(param)


@pytest.mark.parametrize("rule", ["muon", "adam"])
def test_rejects_float16(rule: str) -> None:
    # eps = 1e-8 rounds to zero in float16, so a zero gradient would give 0/0.
    shape = (2, 3) if rule == "muon" else (3,)
    param = nn.Parameter(torch.zeros(shape, dtype=torch.float16))
    group = {"params": [param], "rule": rule}
    if rule == "muon":
        group["orientation"] = "out_in"
    with pytest.raises(ValueError, match="float16"):
        Muon([group], lr=0.1)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
@pytest.mark.parametrize("missing", [False, True])
def test_zero_and_missing_gradients_leave_fresh_parameters(
    dtype: torch.dtype, missing: bool
) -> None:
    matrix = nn.Parameter(torch.ones(2, 3, dtype=dtype))
    vector = nn.Parameter(torch.ones(3, dtype=dtype))
    optimizer = Muon(
        [
            {"params": [matrix], "rule": "muon", "orientation": "out_in"},
            {"params": [vector], "rule": "adam"},
        ],
        lr=0.1,
        max_grad_norm=1.0,
    )
    for param in (matrix, vector):
        param.grad = None if missing else torch.zeros_like(param)

    optimizer.step()

    assert torch.equal(matrix.detach(), torch.ones(2, 3, dtype=dtype))
    assert torch.equal(vector.detach(), torch.ones(3, dtype=dtype))
    for param in (matrix, vector):
        for value in optimizer.state[param].values():
            if isinstance(value, Tensor):
                assert torch.isfinite(value).all()


# --- Shared parameters --------------------------------------------------------


def test_partition_rejects_a_linear_weight_tied_to_an_embedding() -> None:
    net = _Net()
    embed = nn.Embedding(3, 8)
    embed.weight = net.head.weight
    net.embed = embed
    with pytest.raises(ValueError, match=r"'head.weight'.*embed.weight"):
        muon_param_groups(net)


def test_partition_rejects_a_linear_weight_registered_as_a_raw_matrix() -> None:
    net = _Net()
    weight = net.proj.weight
    assert isinstance(weight, nn.Parameter)
    net.register_parameter("raw", weight)
    with pytest.raises(ValueError, match=r"'proj.weight'.*raw"):
        muon_param_groups(net)


def test_partition_rejects_a_parametrized_linear_weight() -> None:
    # A parametrization moves the parameter off the Linear (to
    # parametrizations.weight.original), so its orientation is not known.
    from torch.nn.utils import parametrize

    class _Identity(nn.Module):
        def forward(self, x: Tensor) -> Tensor:
            return x

    net = _Net()
    parametrize.register_parametrization(net.proj, "weight", _Identity())
    with pytest.raises(ValueError, match=r"parametrizations\.weight\.original"):
        muon_param_groups(net)


# --- Rejected changes leave the optimizer as it was -----------------------------


def _usable(optimizer: Muon, params: list[nn.Parameter]) -> None:
    for param in params:
        param.grad = torch.ones_like(param)
    optimizer.step()


@pytest.mark.parametrize(
    "group",
    [
        {"rule": "sgd"},
        {"rule": "muon"},
        {"rule": "adam", "max_grad_norm": 2.0},
        {"rule": "adam", "lr": -1.0},
    ],
)
def test_a_rejected_group_is_not_added(group: dict[str, object]) -> None:
    param = _vector_param()
    optimizer = Muon([{"params": [param], "rule": "adam"}], lr=0.1, max_grad_norm=1.0)
    before = [dict(g) for g in optimizer.param_groups]
    extra = nn.Parameter(torch.zeros(3, dtype=torch.float64))

    with pytest.raises(ValueError):
        optimizer.add_param_group({"params": [extra], **group})

    assert optimizer.param_groups == before
    _usable(optimizer, [param])
    assert extra not in optimizer.state


def test_step_rejects_groups_changed_in_place() -> None:
    param = _vector_param()
    start = param.detach().clone()
    optimizer = _adam(param)
    optimizer.param_groups[0]["rule"] = "sgd"
    param.grad = torch.ones_like(param)

    with pytest.raises(ValueError, match="rule"):
        optimizer.step()

    assert torch.equal(param.detach(), start)
    assert not optimizer.state


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({1: {"max_grad_norm": 2.0}}, "same in every group"),
        ({0: {"rule": "adam"}}, "2-dimensional|orientation"),
        ({0: {"orientation": "rows"}}, "orientation"),
        ({1: {"rule": "sgd"}}, "rule"),
    ],
)
def test_load_state_dict_rejects_invalid_groups(
    change: dict[int, dict[str, object]], match: str
) -> None:
    _, optimizer = _three_steps(0)
    saved = optimizer.state_dict()
    for index, values in change.items():
        saved["param_groups"][index].update(values)
    target_net = _Net()
    target = Muon(muon_param_groups(target_net), lr=0.5)
    before = target.state_dict()

    with pytest.raises(ValueError, match=match):
        target.load_state_dict(saved)

    assert target.state_dict() == before
    _usable(target, [p for p in target_net.parameters() if p.requires_grad])


def test_restored_settings_include_the_clipping_threshold() -> None:
    _, optimizer = _three_steps(0)
    target = Muon(muon_param_groups(_Net()), lr=0.5)
    target.load_state_dict(optimizer.state_dict())
    assert {g["max_grad_norm"] for g in target.param_groups} == {1.0}


# --- Malformed settings, self-aliases, unrepresentable eps ----------------------


@pytest.mark.parametrize(
    ("setting", "value"),
    [("betas", None), ("betas", (0.9,)), ("lr", "0.1"), ("max_grad_norm", "1")],
)
def test_a_malformed_group_is_not_added(setting: str, value: object) -> None:
    param = _vector_param()
    optimizer = _adam(param)
    before = [dict(g) for g in optimizer.param_groups]
    extra = nn.Parameter(torch.zeros(3, dtype=torch.float64))

    with pytest.raises((TypeError, ValueError), match=setting):
        optimizer.add_param_group({"params": [extra], "rule": "adam", setting: value})

    assert optimizer.param_groups == before
    _usable(optimizer, [param])


def test_partition_rejects_a_linear_weight_registered_twice_on_the_linear() -> None:
    net = _Net()
    weight = net.proj.weight
    assert isinstance(weight, nn.Parameter)
    net.proj.register_parameter("raw", weight)
    with pytest.raises(ValueError, match=r"'proj.weight'.*'proj.raw'"):
        muon_param_groups(net)


def _one_of_each(dtype: torch.dtype) -> tuple[nn.Parameter, nn.Parameter, Muon]:
    matrix = nn.Parameter(torch.ones(2, 3, dtype=dtype))
    vector = nn.Parameter(torch.ones(3, dtype=dtype))
    optimizer = Muon(
        [
            {"params": [matrix], "rule": "muon", "orientation": "out_in"},
            {"params": [vector], "rule": "adam"},
        ],
        lr=0.1,
    )
    return matrix, vector, optimizer


# Positive values that round to zero in each dtype (float32's smallest
# subnormal is about 1.4e-45, bfloat16's 9.2e-41). Every positive Python
# float is a float64, so float64 has no such value.
_TINY = {torch.float32: 1e-46, torch.bfloat16: 1e-42}


@pytest.mark.parametrize("dtype", list(_TINY))
@pytest.mark.parametrize("setting", ["eps", "normalization_eps"])
def test_rejects_an_eps_that_rounds_to_zero(dtype: torch.dtype, setting: str) -> None:
    rule = "adam" if setting == "eps" else "muon"
    shape = (3,) if rule == "adam" else (2, 3)
    group = {"params": [nn.Parameter(torch.ones(shape, dtype=dtype))], "rule": rule}
    if rule == "muon":
        group["orientation"] = "out_in"
    group[setting] = _TINY[dtype]
    with pytest.raises(ValueError, match=rf"{setting}.*rounds to zero"):
        Muon([group], lr=0.1)


@pytest.mark.parametrize("setting", ["eps", "normalization_eps"])
def test_step_rejects_an_eps_edited_to_zero_before_changing_anything(
    setting: str,
) -> None:
    matrix, vector, optimizer = _one_of_each(torch.float32)
    _usable(optimizer, [matrix, vector])
    params = [p.detach().clone() for p in (matrix, vector)]
    state = {
        id(p): {k: v.clone() if isinstance(v, Tensor) else v for k, v in s.items()}
        for p, s in optimizer.state.items()
    }
    index = 1 if setting == "eps" else 0
    optimizer.param_groups[index][setting] = _TINY[torch.float32]
    for p in (matrix, vector):
        p.grad = torch.zeros_like(p)

    with pytest.raises(ValueError, match="rounds to zero"):
        optimizer.step()

    for p, before in zip((matrix, vector), params, strict=True):
        assert torch.equal(p.detach(), before)
        for key, value in optimizer.state[p].items():
            expected = state[id(p)][key]
            if isinstance(value, Tensor):
                assert torch.equal(value, expected)
            else:
                assert value == expected


def test_load_state_dict_rejects_an_eps_that_rounds_to_zero() -> None:
    _, _, source = _one_of_each(torch.float32)
    saved = source.state_dict()
    saved["param_groups"][1]["eps"] = _TINY[torch.float32]
    _, _, target = _one_of_each(torch.float32)
    before = target.state_dict()
    with pytest.raises(ValueError, match="rounds to zero"):
        target.load_state_dict(saved)
    assert target.state_dict() == before


# --- What each check covers ------------------------------------------------------


def test_rejects_an_integer_too_large_for_a_float() -> None:
    param = _vector_param()
    with pytest.raises(ValueError, match="lr"):
        Muon([{"params": [param], "rule": "adam"}], lr=10**1000)


@pytest.mark.parametrize("shape", [(0, 3), (3, 0)])
def test_rejects_an_empty_muon_matrix(shape: tuple[int, int]) -> None:
    # Its shape factor would divide by zero.
    with pytest.raises(ValueError, match="empty"):
        _muon(nn.Parameter(torch.zeros(shape)), "out_in")


def test_add_param_group_rejects_a_tiny_eps() -> None:
    param = nn.Parameter(torch.ones(3))
    optimizer = _adam(param)
    before = [dict(g) for g in optimizer.param_groups]
    extra = nn.Parameter(torch.ones(3))

    with pytest.raises(ValueError, match="rounds to zero"):
        optimizer.add_param_group(
            {"params": [extra], "rule": "adam", "eps": _TINY[torch.float32]}
        )

    assert optimizer.param_groups == before


def test_a_group_torch_rejects_is_not_added() -> None:
    # torch rejects a parameter that is already in a group.
    param = _vector_param()
    optimizer = _adam(param)
    before = [dict(g) for g in optimizer.param_groups]
    with pytest.raises(ValueError, match="more than one"):
        optimizer.add_param_group({"params": [param], "rule": "adam"})
    assert optimizer.param_groups == before
    _usable(optimizer, [param])


def test_step_checks_the_groups_after_the_closure() -> None:
    matrix, vector, optimizer = _one_of_each(torch.float32)
    _usable(optimizer, [matrix, vector])
    params = [p.detach().clone() for p in (matrix, vector)]
    steps = [optimizer.state[p]["step"] for p in (matrix, vector)]

    def closure() -> Tensor:
        optimizer.param_groups[1]["eps"] = _TINY[torch.float32]
        for p in (matrix, vector):
            p.grad = torch.zeros_like(p)
        return torch.zeros(())

    with pytest.raises(ValueError, match="rounds to zero"):
        optimizer.step(closure)

    for p, before, step in zip((matrix, vector), params, steps, strict=True):
        assert torch.equal(p.detach(), before)
        assert optimizer.state[p]["step"] == step
