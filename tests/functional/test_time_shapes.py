"""The one rule for the shape of a time-like argument, and every function that
reads one.

The rule (``docs/concepts/attention-structure.md``, "The shape of a time"): for
data with batch ``B`` and length ``L``, a time-like argument is single (one
element, any rank), per row (``[B]`` followed only by singleton dimensions) or
per position (exactly ``[B, L]`` with ``L > 1``); anything else is refused.
Each test runs over the same matrix of shapes and sizes and compares each
accepted call with an explicit reference computation, and checks that each
refused call raises before any random number is drawn.
"""

import math
from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch import Tensor

from dlmkit._time_shapes import classify_time
from dlmkit.functional import (
    gaussian,
    interpolating,
    masked,
    remasking,
    sample_categorical,
    uniform,
)
from dlmkit.parameterizations import LogScoreParameterization, VelocityParameterization
from dlmkit.processes import GaussianDiffusion, MaskedDiffusion, UniformDiffusion
from dlmkit.schedules import CosineGaussianSchedule, LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState

V, MASK = 6, 5
SIZES = [(1, 4), (4, 4), (3, 5), (3, 1), (1, 1)]
CASES = [
    "scalar",
    "[1]",
    "[1,1]",
    "[B]",
    "[B,1]",
    "[B,1,1]",
    "[1,L]",
    "[B,L]",
    "wrong_batch",
    "[L]",
    "[B,L,1]",
]
SINGLE, PER_ROW, PER_POSITION, REFUSED = "single", "per_row", "per_position", None


def _shape(case: str, batch: int, length: int) -> tuple[int, ...] | None:
    """The shape of a case, or None where the case does not exist at this size."""
    shapes: dict[str, tuple[int, ...] | None] = {
        "scalar": (),
        "[1]": (1,),
        "[1,1]": (1, 1),
        "[B]": (batch,),
        "[B,1]": (batch, 1),
        "[B,1,1]": (batch, 1, 1),
        "[1,L]": (1, length),
        "[B,L]": (batch, length),
        # A first dimension that is neither B nor a single element.
        "wrong_batch": (batch + 1, 1),
        "[L]": (length,) if length != batch else None,
        "[B,L,1]": (batch, length, 1),
    }
    return shapes[case]


def _expected_kind(shape: tuple[int, ...], batch: int, length: int) -> str | None:
    """The rule, written out."""
    if math.prod(shape) == 1:
        return SINGLE
    if len(shape) >= 1 and shape[0] == batch and set(shape[1:]) <= {1}:
        return PER_ROW
    if shape == (batch, length) and length > 1:
        return PER_POSITION
    return REFUSED


MATRIX = [
    (case, batch, length)
    for batch, length in SIZES
    for case in CASES
    if _shape(case, batch, length) is not None
]
IDS = [f"{case}-B{b}-L{n}" for case, b, n in MATRIX]


def _value(case: str, batch: int, length: int, seed: int = 0) -> Tensor:
    shape = _shape(case, batch, length)
    assert shape is not None
    g = torch.Generator().manual_seed(seed)
    return torch.rand(shape, generator=g) * 0.8 + 0.1


def _dense(value: Tensor, batch: int, length: int) -> Tensor:
    """The value of each entry ``[B, L]`` under the rule, for an accepted value."""
    kind = _expected_kind(tuple(value.shape), batch, length)
    if kind == SINGLE:
        return value.reshape(()).expand(batch, length)
    if kind == PER_ROW:
        return value.reshape(batch)[:, None].expand(batch, length)
    return value


def _dense_result(out: Tensor, batch: int, length: int) -> Tensor:
    if out.numel() == 1:
        return out.reshape(()).expand(batch, length)
    if out.shape == (batch,):
        return out[:, None].expand(batch, length)
    return out


def _per_row_reference(value: Tensor, batch: int) -> Tensor:
    """The ``[B]`` tensor an accepted single or per-row value stands for."""
    return value.reshape(-1).expand(batch).clone()


def _tokens(batch: int, length: int) -> Tensor:
    g = torch.Generator().manual_seed(1)
    return torch.randint(0, MASK, (batch, length), generator=g)


def _masked(batch: int, length: int, share: float = 0.5) -> Tensor:
    g = torch.Generator().manual_seed(2)
    return _tokens(batch, length).masked_fill(
        torch.rand(batch, length, generator=g) < share, MASK
    )


def _refused_before_drawing(call: Callable[[torch.Generator], Any]) -> None:
    g = torch.Generator().manual_seed(9)
    before = g.get_state()
    with pytest.raises(ValueError, match="must be"):
        call(g)
    assert torch.equal(g.get_state(), before)


# --- the classifier --------------------------------------------------------------


@pytest.mark.parametrize(("case", "batch", "length"), MATRIX, ids=IDS)
def test_the_classifier_follows_the_rule(case: str, batch: int, length: int) -> None:
    value = _value(case, batch, length)
    kind = _expected_kind(tuple(value.shape), batch, length)
    if kind is REFUSED:
        with pytest.raises(ValueError) as caught:
            classify_time("t", value, batch, length)
        message = str(caught.value)
        assert "t must be" in message and str(tuple(value.shape)) in message
        assert f"B = {batch}" in message and f"L = {length}" in message
        return
    got, normal = classify_time("t", value, batch, length)
    assert got == kind
    expected_shape = {
        SINGLE: () if value.dim() == 0 else (1,),
        PER_ROW: (batch,),
        PER_POSITION: (batch, length),
    }[kind]
    assert tuple(normal.shape) == expected_shape
    assert torch.equal(normal.reshape(-1), value.reshape(-1))


# --- functions that take every kind ----------------------------------------------


@pytest.mark.parametrize(("case", "batch", "length"), MATRIX, ids=IDS)
def test_mask_tokens_and_resample_tokens(case: str, batch: int, length: int) -> None:
    keep = _value(case, batch, length)
    x0 = _tokens(batch, length)
    kind = _expected_kind(tuple(keep.shape), batch, length)
    calls: dict[str, Callable[[torch.Generator], Tensor]] = {
        "mask": lambda g: masked.mask_tokens(x0, keep, MASK, generator=g),
        "resample": lambda g: uniform.resample_tokens(x0, keep, V, generator=g),
    }
    for name, call in calls.items():
        if kind is REFUSED:
            _refused_before_drawing(call)
            continue
        out = call(torch.Generator().manual_seed(3))
        g = torch.Generator().manual_seed(3)
        u = torch.rand(x0.shape, generator=g)
        if name == "mask":
            other = torch.full_like(x0, MASK)
        else:
            other = torch.randint(0, V, x0.shape, generator=g)
        expected = torch.where(u < _dense(keep, batch, length), x0, other)
        assert out.shape == (batch, length)
        assert torch.equal(out, expected)


@pytest.mark.parametrize(("case", "batch", "length"), MATRIX, ids=IDS)
def test_the_processes_corrupt_by_the_rule(case: str, batch: int, length: int) -> None:
    t = _value(case, batch, length)
    kind = _expected_kind(tuple(t.shape), batch, length)
    schedule = LogLinearInterpolatingSchedule(eps=0.0)
    latents = torch.randn(batch, length, 2, generator=torch.Generator().manual_seed(4))
    processes = [
        (MaskedDiffusion(schedule, MASK), _tokens(batch, length)),
        (UniformDiffusion(schedule, V), _tokens(batch, length)),
        (GaussianDiffusion(CosineGaussianSchedule()), latents),
    ]
    for process, x0 in processes:
        if kind is REFUSED:
            _refused_before_drawing(
                lambda g, p=process, x=x0: p.corrupt(x, t, generator=g)
            )
            continue
        out = process.corrupt(x0, t, generator=torch.Generator().manual_seed(5))
        dense = process.corrupt(
            x0,
            _dense(t, batch, length).contiguous(),
            generator=torch.Generator().manual_seed(5),
        )
        assert out.state.x.shape == x0.shape
        assert torch.equal(out.state.x, dense.state.x)


# --- several time-like arguments: every ordered pair of kinds ----------------------

PAIR_CASES = ["scalar", "[1,1]", "[B]", "[B,1]", "[B,L]", "wrong_batch"]
PAIRS = [
    (first, second, batch, length)
    for batch, length in SIZES
    for first in PAIR_CASES
    for second in PAIR_CASES
]


def _layout_without_data(values: list[Tensor]) -> tuple[int, int]:
    """``(B, L)`` of a function whose time-like arguments come without data:
    the first dimension of the first argument that is not single, and a
    second dimension above 1 where one has it."""
    others = [v for v in values if v.numel() != 1]
    if not others:
        return 1, 1
    lengths = [v.shape[1] for v in others if v.dim() >= 2 and v.shape[1] > 1]
    return others[0].shape[0], (lengths[0] if lengths else 1)


def _pair_kind(first: Tensor, second: Tensor, batch: int, length: int) -> str | None:
    """The kind of the result (``None`` for a refused pair)."""
    kinds = [_expected_kind(tuple(v.shape), batch, length) for v in (first, second)]
    if REFUSED in kinds:
        return None
    others = {k for k in kinds if k != SINGLE}
    if len(others) > 1:
        return None
    return others.pop() if others else SINGLE


@pytest.mark.parametrize(
    ("first_case", "second_case", "batch", "length"),
    PAIRS,
    ids=[f"{a}-{b}-B{n}-L{m}" for a, b, n, m in PAIRS],
)
def test_paired_time_arguments(
    first_case: str, second_case: str, batch: int, length: int
) -> None:
    first = _value(first_case, batch, length, 0)
    second = _value(second_case, batch, length, 1) * 0.5
    kind = _pair_kind(first, second, batch, length)
    elementwise: dict[str, tuple[Callable[[], Tensor], Callable[..., Tensor]]] = {
        "mdlm_weight": (
            lambda: masked.mdlm_weight(first, -second),
            lambda a, b: b / (1 - a),
        ),
        "unmask_probability": (
            lambda: masked.unmask_probability(first, second),
            lambda a, b: (a - b) / (1 - b),
        ),
    }
    # These two take no data, so B and L come from the arguments themselves:
    # a lone [N, 1] is one value per row of a batch of N.
    fb, fl = _layout_without_data([first, second])
    free_kind = _pair_kind(first, second, fb, fl)
    for name, (call, formula) in elementwise.items():
        if free_kind is None:
            with pytest.raises(ValueError, match=r"must be|same kind"):
                call()
            continue
        out = call()
        if free_kind == SINGLE:
            assert out.numel() == 1 and out.dim() <= 1, name
        else:
            expected_shape = (fb,) if free_kind == PER_ROW else (fb, fl)
            assert tuple(out.shape) == expected_shape, name
        dense = formula(_dense(first, fb, fl), _dense(second, fb, fl))
        assert torch.equal(_dense_result(out, fb, fl), dense), name

    latents = torch.randn(batch, length, 2, generator=torch.Generator().manual_seed(6))

    def corrupt(g: torch.Generator) -> Any:
        return gaussian.gaussian_corrupt(latents, first, second, generator=g)

    if kind is None:
        g = torch.Generator().manual_seed(9)
        before = g.get_state()
        with pytest.raises(ValueError, match=r"must be|same kind"):
            corrupt(g)
        assert torch.equal(g.get_state(), before)
        return
    xt, noise = corrupt(torch.Generator().manual_seed(7))
    reference = torch.randn(latents.shape, generator=torch.Generator().manual_seed(7))
    a, s = _dense(first, batch, length), _dense(second, batch, length)
    assert torch.equal(noise, reference)
    assert torch.equal(xt, a[..., None] * latents + s[..., None] * reference)


# --- functions that take one value per row ----------------------------------------


@pytest.mark.parametrize(("case", "batch", "length"), MATRIX, ids=IDS)
def test_ancestral_step(case: str, batch: int, length: int) -> None:
    prob = _value(case, batch, length)
    kind = _expected_kind(tuple(prob.shape), batch, length)
    xt = _masked(batch, length)
    log_probs = torch.log_softmax(
        torch.randn(batch, length, V, generator=torch.Generator().manual_seed(3)), -1
    )
    for dtype in (None, torch.float64):

        def call(g: torch.Generator, d: Any = dtype) -> Tensor:
            return masked.ancestral_step(
                log_probs, xt, prob, MASK, generator=g, dtype=d
            )

        if kind in (REFUSED, PER_POSITION):
            _refused_before_drawing(call)
            continue
        out = call(torch.Generator().manual_seed(4))
        expected = masked.ancestral_step(
            log_probs,
            xt,
            _per_row_reference(prob, batch),
            MASK,
            generator=torch.Generator().manual_seed(4),
            dtype=dtype,
        )
        assert out.shape == (batch, length)
        assert torch.equal(out, expected)
    if kind == PER_ROW and prob.dim() == 1:
        # The reference itself, by hand.
        g = torch.Generator().manual_seed(4)
        tokens = sample_categorical(log_probs, generator=g)
        u = torch.rand(xt.shape, generator=g)
        expected = torch.where((xt == MASK) & (u < prob[:, None]), tokens, xt)
        out = masked.ancestral_step(
            log_probs, xt, prob, MASK, generator=torch.Generator().manual_seed(4)
        )
        assert torch.equal(out, expected)


@pytest.mark.parametrize(("case", "batch", "length"), MATRIX, ids=IDS)
def test_the_gaussian_per_row_functions(case: str, batch: int, length: int) -> None:
    value = _value(case, batch, length)
    kind = _expected_kind(tuple(value.shape), batch, length)
    x = torch.randn(batch, length, 2, generator=torch.Generator().manual_seed(5))
    calls: dict[str, Callable[[Tensor], Any]] = {
        "gaussian_posterior": lambda v: gaussian.gaussian_posterior(
            x, x, v, v * 0.9 + 0.05, v * 0.5, v * 0.95 + 0.04
        ),
        "velocity_from_x0": lambda v: gaussian.velocity_from_x0(
            x, x * 0.5, v, v * 0.9 + 0.05, -v, v
        ),
        "x0_from_velocity": lambda v: gaussian.x0_from_velocity(
            x, x * 0.5, v, v * 0.9 + 0.05, -v, v
        ),
        "elf_velocity": lambda v: gaussian.elf_velocity(x, x * 0.5, v),
        "elf_guided_velocity": lambda v: gaussian.elf_guided_velocity(
            x, x, x * 2, v + 1
        ),
        "elf_renoise": lambda v: gaussian.elf_renoise(x, x * 2, v, 1.0),
        "elf_flow_step": lambda v: gaussian.elf_flow_step(x, x * 2, v, v * 0.5),
        "velocity_loss_weight": lambda v: gaussian.velocity_loss_weight(
            v, v * 0.9 + 0.05, -v, v
        ),
    }
    for name, call in calls.items():
        lone = name == "velocity_loss_weight" and set(value.shape[1:]) <= {1}
        if lone and kind is REFUSED:
            # Without data, a lone [N] or [N, 1] argument is one value per row
            # of a batch of N; only shapes that no batch explains are refused.
            continue
        if kind in (REFUSED, PER_POSITION):
            with pytest.raises(ValueError, match="must be"):
                call(value)
            continue
        out, expected = call(value), call(_per_row_reference(value, batch))
        outs = out if isinstance(out, tuple) else (out,)
        expecteds = expected if isinstance(expected, tuple) else (expected,)
        for got, want in zip(outs, expecteds, strict=True):
            # A single value gives a result that broadcasts to the per-row one
            # (gaussian_posterior's std is then [1, 1, 1], as before).
            assert got.dim() == want.dim(), name
            assert torch.equal(got.expand(want.shape), want), name


@pytest.mark.parametrize(("case", "batch", "length"), MATRIX, ids=IDS)
def test_the_interpolating_functions(case: str, batch: int, length: int) -> None:
    value = _value(case, batch, length) * 0.5 + 0.25
    kind = _expected_kind(tuple(value.shape), batch, length)
    x0 = _tokens(batch, length)
    xt = _masked(batch, length)
    xt = torch.where(xt == MASK, xt, x0)
    logits = torch.randn(batch, length, V, generator=torch.Generator().manual_seed(3))
    logits[..., MASK] = -torch.inf
    log_probs = logits.log_softmax(-1)
    log_pi = torch.full((V,), -torch.inf)
    log_pi[MASK] = 0.0

    def reverse(v: Tensor) -> Tensor:
        alpha_s, alpha_t = v * 0.5 + 0.5, v * 0.5
        return interpolating.reverse_log_probs(
            log_probs,
            xt,
            alpha_s,
            1 - alpha_s,
            alpha_t,
            1 - alpha_t,
            alpha_t / alpha_s,
            log_pi,
        )

    calls: dict[str, Callable[[Tensor], Tensor]] = {
        "marginal_log_probs": lambda v: interpolating.marginal_log_probs(
            x0, v, 1 - v, log_pi
        ),
        "reverse_log_probs": reverse,
        "score_entropy": lambda v: interpolating.score_entropy(
            log_probs, x0, xt, v, 1 - v, -torch.ones_like(v), log_pi
        ),
        "plug_in_log_probs": lambda v: uniform.plug_in_log_probs(
            log_probs, xt, v, 1 - v
        ),
        "plug_in_log_score": lambda v: uniform.plug_in_log_score(
            log_probs, xt, v, 1 - v
        ),
    }
    for name, call in calls.items():
        if kind in (REFUSED, PER_POSITION):
            with pytest.raises(ValueError, match="must be"):
                call(value)
            continue
        out, expected = call(value), call(_per_row_reference(value, batch))
        assert out.shape == expected.shape, name
        assert torch.equal(out, expected), name


def test_the_dream_helpers_are_outside_the_rule_and_unchanged() -> None:
    # They take the transfer probability as the publisher's routine does (a
    # single value in practice); a [B] probability is broadcast against the
    # flattened writable positions, as before 0.2.0.
    x = torch.tensor([[4, 4], [0, 0]])
    result = remasking.dream_origin_step(
        torch.zeros(2, 2, 5),
        x,
        torch.tensor([0.0, 1.0]),
        4,
        temperature=0,
        top_p=None,
        top_k=None,
        generator=torch.Generator().manual_seed(1),
    )
    assert torch.equal(result, torch.tensor([[4, 0], [0, 0]]))


# --- Python numbers -------------------------------------------------------------


def test_python_numbers_are_single_values_kept_as_they_are() -> None:
    # The annotations say Tensor; Python numbers have always worked too.
    weight = masked.mdlm_weight(0.5, -0.2)  # ty: ignore[invalid-argument-type] - numbers, as before 0.2.0
    assert type(weight) is float and weight == 0.2 / (1 - 0.5)
    probability = masked.unmask_probability(0.8, 0.4)
    assert type(probability) is float and probability == (0.8 - 0.4) / (1 - 0.4)
    # Mixed with tensors: the arithmetic (and its dtype promotion) is plain
    # torch arithmetic, as before.
    row = torch.tensor([0.2, 0.4], dtype=torch.float64)
    mixed = masked.mdlm_weight(row, -1.0)
    assert mixed.dtype == torch.float64 and torch.equal(mixed, 1.0 / (1 - row))
    other = masked.unmask_probability(0.9, row.float())
    assert other.dtype == torch.float32
    assert torch.equal(other, (0.9 - row.float()) / (1 - row.float()))
    assert masked.mdlm_weight(torch.tensor(0.5), -0.2).shape == ()


def _tensor_only_calls() -> dict[str, tuple[str, Callable[[torch.Generator], Any]]]:
    """Each function that takes its time-like arguments as tensors only, called
    with one of them as a Python number: ``(argument, call)``."""
    x0 = _tokens(3, 5)
    xt = _masked(3, 5)
    row = torch.full((3,), 0.5)
    states = torch.randn(3, 5, 2, generator=torch.Generator().manual_seed(4))
    log_probs = torch.randn(3, 5, V, generator=torch.Generator().manual_seed(6))
    interpolating_schedule = LogLinearInterpolatingSchedule(eps=0.0)
    processes = {
        "MaskedDiffusion.corrupt": (MaskedDiffusion(interpolating_schedule, MASK), x0),
        "UniformDiffusion.corrupt": (UniformDiffusion(interpolating_schedule, V), x0),
        "GaussianDiffusion.corrupt": (
            GaussianDiffusion(CosineGaussianSchedule()),
            states,
        ),
    }
    process_calls = {
        name: ("t", lambda g, p=process, d=data: p.corrupt(d, 0.5, generator=g))  # ty: ignore[invalid-argument-type] - a Python number, refused
        for name, (process, data) in processes.items()
    }
    calls: dict[str, tuple[str, Callable[[torch.Generator], Any]]] = dict(process_calls)
    calls["mask_tokens"] = (
        "keep_prob",
        lambda g: masked.mask_tokens(x0, 0.5, MASK, generator=g),  # ty: ignore[invalid-argument-type] - a Python number, refused
    )
    calls["resample_tokens"] = (
        "keep_prob",
        lambda g: uniform.resample_tokens(x0, 0.5, V, generator=g),  # ty: ignore[invalid-argument-type] - a Python number, refused
    )
    calls["gaussian_corrupt"] = (
        "sigma",
        lambda g: gaussian.gaussian_corrupt(states, row, 0.5, generator=g),  # ty: ignore[invalid-argument-type] - a Python number, refused
    )
    calls["gaussian_posterior"] = (
        "alpha_t",
        lambda g: gaussian.gaussian_posterior(states, states, row, row, 0.5, row),  # ty: ignore[invalid-argument-type] - a Python number, refused
    )
    calls["ancestral_step"] = (
        "unmask_prob",
        lambda g: masked.ancestral_step(log_probs, xt, 0.5, MASK, generator=g),  # ty: ignore[invalid-argument-type] - a Python number, refused
    )
    # The state refuses a Python-number time when it is built; one assigned
    # afterwards reaches a parameterization called directly, which refuses it
    # too.
    raw = torch.randn(3, 5, V, generator=torch.Generator().manual_seed(7))
    masked_state = DiffusionState(x=xt, t=row)
    masked_state.t = 0.5  # ty: ignore[invalid-assignment] - a Python number, refused
    gaussian_state = DiffusionState(x=states, t=row)
    gaussian_state.t = 0.5  # ty: ignore[invalid-assignment] - a Python number, refused
    score = LogScoreParameterization(scale_by_noise=True)
    velocity = VelocityParameterization()
    masked_process = processes["MaskedDiffusion.corrupt"][0]
    gaussian_process = processes["GaussianDiffusion.corrupt"][0]
    calls["LogScoreParameterization"] = (
        "t",
        lambda g: score(raw, masked_state, process=masked_process),
    )
    calls["VelocityParameterization"] = (
        "t",
        lambda g: velocity(states, gaussian_state, process=gaussian_process),
    )
    return calls


@pytest.mark.parametrize("function", list(_tensor_only_calls()))
def test_python_numbers_are_refused_where_only_tensors_are_taken(
    function: str,
) -> None:
    # A single value is a one-element tensor; a Python number is refused with
    # a TypeError naming the argument, before any random number is drawn.
    name, call = _tensor_only_calls()[function]
    g = torch.Generator().manual_seed(9)
    before = g.get_state()
    with pytest.raises(TypeError, match=rf"^{name} must be a tensor.*got float$"):
        call(g)
    assert torch.equal(g.get_state(), before)


# --- parameterizations, the state, predict -----------------------------------------


class _Unchecked(DiffusionState):
    """A state built without the check, to reach the parameterizations with
    every shape (the composed model checks the state before they see it)."""

    def __post_init__(self) -> None:
        pass


@pytest.mark.parametrize(("case", "batch", "length"), MATRIX, ids=IDS)
def test_the_parameterizations_that_read_the_time(
    case: str, batch: int, length: int
) -> None:
    t = _value(case, batch, length)
    kind = _expected_kind(tuple(t.shape), batch, length)
    xt = _masked(batch, length)
    raw = torch.randn(batch, length, V, generator=torch.Generator().manual_seed(3))
    latents = torch.randn(batch, length, 2, generator=torch.Generator().manual_seed(4))
    raw_latents = torch.randn(
        batch, length, 2, generator=torch.Generator().manual_seed(5)
    )
    score = LogScoreParameterization(scale_by_noise=True)
    velocity = VelocityParameterization()
    masked_process = MaskedDiffusion(LogLinearInterpolatingSchedule(), MASK)
    gaussian_process = GaussianDiffusion(CosineGaussianSchedule())

    def run_score(time: Tensor) -> Tensor:
        out = score(raw, _Unchecked(x=xt, t=time), process=masked_process).log_score
        assert out is not None
        return out

    def run_velocity(time: Tensor) -> Tensor:
        state = _Unchecked(x=latents, t=time)
        out = velocity(raw_latents, state, process=gaussian_process).x0
        assert out is not None
        return out

    for run in (run_score, run_velocity):
        if kind is REFUSED:
            with pytest.raises(ValueError, match="must be"):
                run(t)
            continue
        out, expected = run(t), run(_dense(t, batch, length).contiguous())
        assert out.shape == expected.shape
        assert torch.equal(out, expected)


@pytest.mark.parametrize(("case", "batch", "length"), MATRIX, ids=IDS)
def test_the_state_accepts_the_kinds_and_refuses_the_rest(
    case: str, batch: int, length: int
) -> None:
    t = _value(case, batch, length)
    x = _tokens(batch, length)
    if _expected_kind(tuple(t.shape), batch, length) is REFUSED:
        with pytest.raises(ValueError, match="t must be"):
            DiffusionState(x=x, t=t)
    else:
        assert DiffusionState(x=x, t=t).t is t


def test_position_ids_take_the_ordinary_integer_dtypes_only() -> None:
    from dlmkit._time_shapes import POSITION_DTYPES
    from dlmkit.models._layers import checked_position_ids

    # A positive list: quantised dtypes (whose tensors torch is deprecating,
    # so none is built here) are not in it.
    assert {torch.qint8, torch.quint8, torch.qint32}.isdisjoint(POSITION_DTYPES)

    x = _tokens(2, 3)
    for dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8):
        positions = torch.arange(3, dtype=dtype)[None]
        DiffusionState(x=x, t=torch.zeros(2), position_ids=positions)
        checked_position_ids(positions, (2, 3))
    refused = [
        torch.zeros(1, 3, dtype=torch.uint16),
        torch.arange(3)[None].bool(),
        torch.arange(3)[None].float(),
        torch.arange(3)[None].to(torch.complex64),
    ]
    for positions in refused:
        with pytest.raises(TypeError, match="integer"):
            DiffusionState(x=x, t=torch.zeros(2), position_ids=positions)
        with pytest.raises(ValueError, match="integer"):
            checked_position_ids(positions, (2, 3))
