"""The ``dtype`` of ``analytic_score_log_probs``: the dtype of its arithmetic.

With ``dtype=None`` the step is computed in float64 whatever the input dtype
(the earlier behaviour); with ``torch.float32`` or ``torch.float64`` it is
computed in that dtype. The input below tells the two apart: at a masked
position at ``s = 0`` the step draws from ``s_y / sum_{v != m} s_v``, and a
log-score of ``-110`` has ``exp`` ``1.69e-48`` in float64 but underflows to 0
in float32 (whose smallest positive value is about ``1.4e-45``).
"""

import math

import pytest
import torch

from dlmkit.functional.interpolating import analytic_score_log_probs

F32 = torch.float32
F64 = torch.float64
MASK = 3


def _step(log_score: torch.Tensor, dtype: torch.dtype | None) -> torch.Tensor:
    xt = torch.tensor([[MASK, 1]])
    log_pi = torch.full((MASK + 1,), -torch.inf, dtype=log_score.dtype)
    log_pi[MASK] = 0.0
    one = torch.ones(1, dtype=F64)
    alpha_t = torch.full((1,), 0.25, dtype=F64)
    return analytic_score_log_probs(
        log_score,
        xt,
        one,
        torch.zeros(1, dtype=F64),
        alpha_t,
        1 - alpha_t,
        1 - alpha_t,
        log_pi,
        dtype=dtype,
    )


def _log_score(dtype: torch.dtype) -> torch.Tensor:
    row = torch.tensor([-110.0, 0.0, math.log(3.0), 0.0], dtype=dtype)
    return row.expand(1, 2, MASK + 1).clone()


def test_float32_arithmetic_underflows_where_float64_does_not() -> None:
    log_score = _log_score(F32)  # float32 input in both cases
    in64 = _step(log_score, F64)
    in32 = _step(log_score, F32)
    # float64 arithmetic: p = (e^-110, 1, 3) / (4 + e^-110), returned as float32.
    expected = torch.tensor([math.exp(-110.0), 1.0, 3.0], dtype=F64)
    expected = (expected / expected.sum()).log()
    torch.testing.assert_close(in64[0, 0, :3], expected.float(), rtol=1e-6, atol=0)
    assert math.isfinite(float(in64[0, 0, 0]))
    # float32 arithmetic: exp(-110) is 0, so that state has probability 0.
    assert float(in32[0, 0, 0]) == -math.inf
    torch.testing.assert_close(
        in32[0, 0, 1:3], torch.tensor([0.25, 0.75]).log(), rtol=1e-6, atol=0
    )
    for out in (in64, in32):
        assert out.dtype == F32
        assert float(out[0, 0, MASK]) == -math.inf  # the mask is left out
        assert out[0, 1].exp().tolist() == [0.0, 1.0, 0.0, 0.0]  # carried over


def test_none_is_float64_arithmetic() -> None:
    for input_dtype in (F32, F64):
        log_score = _log_score(input_dtype)
        assert torch.equal(_step(log_score, None), _step(log_score, F64))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.int64])
def test_other_dtypes_are_rejected(dtype: torch.dtype) -> None:
    with pytest.raises(ValueError, match="dtype"):
        _step(_log_score(F32), dtype)
