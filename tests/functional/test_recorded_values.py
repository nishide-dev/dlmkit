"""The main formulas give recorded values, bit for bit.

The inputs are small tensors written out below (and, for the functions that
draw, a seeded generator). The expected outputs were recorded on the CPU
(torch 2.15) from the implementation this package was moved from, and this
implementation gave the same bits. A change in any formula, in the order of
its floating-point operations or in the order of its random draws changes
them; such a change must be deliberate, and the values recorded again.

Each value is written as ``float.hex`` so that it is exact.

Recorded in: torch 2.15.0 (the +cu132 build, computing on the CPU), Python
3.11, x86-64 Linux, default threading. The comparisons are exact; another
torch build or CPU may round transcendental functions differently in the last
bits.
"""

import math
from collections.abc import Callable

import pytest
import torch
from torch import Tensor

from dlmkit.functional import gaussian, interpolating, masked, uniform

V = 4
MASK = V - 1

# Two sequences of three tokens; the second sequence's last position is padding.
X0 = torch.tensor([[0, 1, 2], [2, 0, 1]])
XT_MASKED = torch.tensor([[0, MASK, MASK], [MASK, 0, MASK]])
XT_UNIFORM = torch.tensor([[0, 2, 2], [1, 0, 3]])
ATTENTION_MASK = torch.tensor([[True, True, True], [True, True, False]])
LOGITS = torch.tensor(
    [
        [[0.5, -1.0, 2.0, 0.25], [1.5, 0.0, -0.5, 3.0], [-2.0, 1.0, 0.5, 0.0]],
        [[0.0, 0.75, -1.25, 1.0], [2.5, -0.5, 0.0, 0.5], [1.0, 1.0, -3.0, 2.0]],
    ]
)
T = torch.tensor([0.3, 0.8], dtype=torch.float64)
S = torch.tensor([0.1, 0.55], dtype=torch.float64)
EPS = 1e-3
CONTINUOUS = torch.tensor(
    [
        [[0.5, -1.0], [1.5, 0.25], [-0.75, 2.0]],
        [[0.0, 1.0], [-1.5, 0.5], [2.25, -0.25]],
    ]
)
OTHER = torch.tensor(
    [
        [[1.0, 0.5], [-0.5, -1.25], [0.25, 0.75]],
        [[-2.0, 0.125], [1.0, 1.5], [-0.5, 0.0]],
    ]
)


def _alpha(t: Tensor, eps: float = EPS) -> Tensor:
    """``alpha_t = 1 - (1 - eps) t`` of the log-linear schedule."""
    return 1 - (1 - eps) * t


def _one_minus_alpha(t: Tensor, eps: float = EPS) -> Tensor:
    return (1 - eps) * t


def _schedule(dtype: torch.dtype, eps: float = EPS) -> list[Tensor]:
    """``alpha_s, 1 - alpha_s, alpha_t, 1 - alpha_t, alpha_s - alpha_t``."""
    values = (
        _alpha(S, eps),
        _one_minus_alpha(S, eps),
        _alpha(T, eps),
        _one_minus_alpha(T, eps),
        _one_minus_alpha(T, eps) - _one_minus_alpha(S, eps),
    )
    return [value.to(dtype) for value in values]


def _log_pi_masked(dtype: torch.dtype) -> Tensor:
    log_pi = torch.full((V,), -torch.inf, dtype=dtype)
    log_pi[MASK] = 0.0
    return log_pi


def _log_pi_uniform(dtype: torch.dtype) -> Tensor:
    return torch.full((V,), -math.log(V), dtype=dtype)


def _subs() -> Tensor:
    return masked.subs_log_probs(LOGITS, XT_MASKED, MASK)


def _softmax() -> Tensor:
    return LOGITS.log_softmax(-1)


def _generator() -> torch.Generator:
    return torch.Generator().manual_seed(1234)


def _log_score(xt: Tensor) -> Tensor:
    # A log-score with entry 0 at x_t, read from the logits.
    at_xt = xt[..., None] == torch.arange(V)
    return torch.where(at_xt, 0.0, LOGITS)


CASES: dict[str, Callable[[], Tensor | tuple[Tensor, ...]]] = {
    "masked.mask_tokens": lambda: masked.mask_tokens(
        X0, _alpha(T).float(), MASK, generator=_generator()
    ),
    "masked.subs_log_probs": _subs,
    "masked.masked_nll": lambda: masked.masked_nll(
        _subs(), X0, XT_MASKED, MASK, ATTENTION_MASK
    ),
    "masked.mdlm_weight": lambda: masked.mdlm_weight(
        _alpha(T).float(), torch.full((2,), -(1 - EPS))
    ),
    "masked.unmask_probability": lambda: masked.unmask_probability(
        _alpha(S).float(), _alpha(T).float()
    ),
    "masked.ancestral_step": lambda: masked.ancestral_step(
        _subs(), XT_MASKED, torch.tensor([0.4, 0.7]), MASK, generator=_generator()
    ),
    "uniform.resample_tokens": lambda: uniform.resample_tokens(
        X0, _alpha(T).float(), V, generator=_generator()
    ),
    "interpolating.total_noise": lambda: interpolating.total_noise(_one_minus_alpha(T)),
    "interpolating.marginal_log_probs.uniform": lambda: (
        interpolating.marginal_log_probs(
            X0,
            _alpha(T).float(),
            _one_minus_alpha(T).float(),
            _log_pi_uniform(torch.float32),
        )
    ),
    "interpolating.posterior_log_probs.masked": lambda: (
        interpolating.posterior_log_probs(
            X0,
            XT_MASKED,
            *_schedule(torch.float32),
            _log_pi_masked(torch.float32),
            ATTENTION_MASK,
        )
    ),
    "interpolating.reverse_log_probs.masked": lambda: interpolating.reverse_log_probs(
        _subs(),
        XT_MASKED,
        *_schedule(torch.float32),
        _log_pi_masked(torch.float32),
        ATTENTION_MASK,
    ),
    "interpolating.reverse_log_probs.uniform": lambda: interpolating.reverse_log_probs(
        _softmax(),
        XT_UNIFORM,
        *_schedule(torch.float32),
        _log_pi_uniform(torch.float32),
        ATTENTION_MASK,
    ),
    "interpolating.posterior_kl.masked": lambda: interpolating.posterior_kl(
        _subs(),
        X0,
        XT_MASKED,
        *_schedule(torch.float32, eps=0.0),
        _log_pi_masked(torch.float32),
        ATTENTION_MASK,
    ),
    "interpolating.posterior_kl.uniform.float64": lambda: interpolating.posterior_kl(
        LOGITS.double().log_softmax(-1),
        X0,
        XT_UNIFORM,
        *_schedule(torch.float64),
        _log_pi_uniform(torch.float64),
        ATTENTION_MASK,
    ),
    "interpolating.prior_kl.uniform": lambda: interpolating.prior_kl(
        X0,
        _alpha(torch.ones(2, dtype=torch.float64)).float(),
        _one_minus_alpha(torch.ones(2, dtype=torch.float64)).float(),
        _log_pi_uniform(torch.float32),
        ATTENTION_MASK,
    ),
    "interpolating.score_entropy.masked": lambda: interpolating.score_entropy(
        _subs(),
        X0,
        XT_MASKED,
        _alpha(T).float(),
        _one_minus_alpha(T).float(),
        torch.full((2,), -(1 - EPS)),
        _log_pi_masked(torch.float32),
        ATTENTION_MASK,
    ),
    "interpolating.score_entropy.uniform": lambda: interpolating.score_entropy(
        _softmax(),
        X0,
        XT_UNIFORM,
        _alpha(T).float(),
        _one_minus_alpha(T).float(),
        torch.full((2,), -(1 - EPS)),
        _log_pi_uniform(torch.float32),
        ATTENTION_MASK,
    ),
    "interpolating.score_entropy_from_log_score.uniform": lambda: (
        interpolating.score_entropy_from_log_score(
            _log_score(XT_UNIFORM),
            X0,
            XT_UNIFORM,
            _alpha(T).float(),
            _one_minus_alpha(T).float(),
            torch.full((2,), -(1 - EPS)),
            _log_pi_uniform(torch.float32),
            ATTENTION_MASK,
        )
    ),
    "interpolating.log_score_from_x0.uniform": lambda: interpolating.log_score_from_x0(
        _softmax(),
        XT_UNIFORM,
        _alpha(T).float(),
        _one_minus_alpha(T).float(),
        _log_pi_uniform(torch.float32),
        ATTENTION_MASK,
    ),
    "interpolating.analytic_score_log_probs.uniform": lambda: (
        interpolating.analytic_score_log_probs(
            _log_score(XT_UNIFORM),
            XT_UNIFORM,
            *_schedule(torch.float32),
            _log_pi_uniform(torch.float32),
            ATTENTION_MASK,
        )
    ),
    "gaussian.gaussian_corrupt": lambda: gaussian.gaussian_corrupt(
        CONTINUOUS,
        torch.tensor([0.9, 0.4]),
        torch.tensor([0.43588989, 0.91651514]),
        generator=_generator(),
    ),
    "gaussian.gaussian_posterior": lambda: gaussian.gaussian_posterior(
        CONTINUOUS,
        OTHER,
        torch.tensor([0.95, 0.6]),
        torch.tensor([0.31224990, 0.8]),
        torch.tensor([0.9, 0.4]),
        torch.tensor([0.43588989, 0.91651514]),
    ),
    "gaussian.velocity_from_x0": lambda: gaussian.velocity_from_x0(
        CONTINUOUS.double(),
        OTHER.double(),
        1 - T,
        2 * T,
        -torch.ones(2, dtype=torch.float64),
        torch.full((2,), 2.0, dtype=torch.float64),
    ),
    "gaussian.x0_from_velocity": lambda: gaussian.x0_from_velocity(
        CONTINUOUS.double(),
        OTHER.double(),
        torch.cos(0.5 * math.pi * T),
        torch.sin(0.5 * math.pi * T),
        -0.5 * math.pi * torch.sin(0.5 * math.pi * T),
        0.5 * math.pi * torch.cos(0.5 * math.pi * T),
    ),
    "gaussian.velocity_loss_weight": lambda: gaussian.velocity_loss_weight(
        1 - T,
        T,
        -torch.ones(2, dtype=torch.float64),
        torch.ones(2, dtype=torch.float64),
    ),
    "gaussian.elf_velocity": lambda: gaussian.elf_velocity(
        CONTINUOUS, OTHER, torch.tensor([0.02, 0.6]), min_time=0.05
    ),
    "gaussian.elf_guided_velocity": lambda: gaussian.elf_guided_velocity(
        CONTINUOUS, OTHER, -OTHER, torch.tensor([0.5, 3.0])
    ),
    "gaussian.sample_logit_normal": lambda: gaussian.sample_logit_normal(
        (2, 3), mean=-0.4, std=1.0, generator=_generator()
    ),
}

EXPECTED: dict[str, list[list[str]]] = {
    "gaussian.elf_guided_velocity": [
        [
            "-0x1.8000000000000p+0",
            "-0x1.0000000000000p+1",
            "0x1.4000000000000p+1",
            "0x1.6000000000000p+1",
            "-0x1.4000000000000p+0",
            "0x1.0000000000000p-1",
            "-0x1.5555540000000p+1",
            "0x1.2aaaaa0000000p+0",
            "-0x1.5555600000000p-3",
            "0x1.4000000000000p+1",
            "0x1.9555560000000p+0",
            "-0x1.0000000000000p-2",
            "torch.float32",
            "(2, 3, 2)",
        ]
    ],
    "gaussian.elf_velocity": [
        [
            "-0x1.4000000000000p+3",
            "-0x1.e000000000000p+4",
            "0x1.4000000000000p+5",
            "0x1.e000000000000p+4",
            "-0x1.4000000000000p+4",
            "0x1.9000000000000p+4",
            "0x1.aaaaaa0000000p+1",
            "0x1.7555540000000p+0",
            "-0x1.0aaaaa0000000p+2",
            "-0x1.aaaaaa0000000p+0",
            "0x1.2555540000000p+2",
            "-0x1.aaaaaa0000000p-2",
            "torch.float32",
            "(2, 3, 2)",
        ]
    ],
    "gaussian.gaussian_corrupt": [
        [
            "0x1.e163f00000000p-2",
            "-0x1.72fe540000000p-1",
            "0x1.d173880000000p-1",
            "0x1.4724320000000p-2",
            "-0x1.e23e920000000p-1",
            "0x1.027f980000000p+1",
            "0x1.b187ae0000000p-3",
            "0x1.0903e80000000p+0",
            "-0x1.b06d060000000p-1",
            "0x1.192a160000000p+1",
            "0x1.fcba800000000p-1",
            "-0x1.597bcc0000000p-2",
            "torch.float32",
            "(2, 3, 2)",
        ],
        [
            "0x1.79e6980000000p-5",
            "0x1.9c0f7c0000000p-2",
            "-0x1.02f3920000000p+0",
            "0x1.bbe1420000000p-3",
            "-0x1.397bdc0000000p-1",
            "0x1.01d9440000000p-1",
            "0x1.d905200000000p-3",
            "0x1.62db080000000p-1",
            "-0x1.1143e60000000p-2",
            "0x1.16d7f80000000p+1",
            "0x1.a25ab80000000p-4",
            "-0x1.0939d60000000p-2",
            "torch.float32",
            "(2, 3, 2)",
        ],
    ],
    "gaussian.gaussian_posterior": [
        [
            "0x1.7c19880000000p-1",
            "-0x1.13db220000000p-2",
            "0x1.0d1e800000000p-1",
            "-0x1.eb14900000000p-2",
            "-0x1.0d1e800000000p-2",
            "0x1.63b9180000000p+0",
            "-0x1.0410420000000p+0",
            "0x1.d75d7a0000000p-2",
            "-0x1.65966a0000000p-4",
            "0x1.ebaebc0000000p-1",
            "0x1.471c760000000p-1",
            "-0x1.96596a0000000p-4",
            "torch.float32",
            "(2, 3, 2)",
        ],
        ["0x1.d5ae440000000p-3", "0x1.4d1b740000000p-1", "torch.float32", "(2, 1, 1)"],
    ],
    "gaussian.sample_logit_normal": [
        [
            "0x1.a657d20000000p-2",
            "0x1.004ebc0000000p-1",
            "0x1.9164c60000000p-3",
            "0x1.d137400000000p-2",
            "0x1.10ee9c0000000p-2",
            "0x1.0d40160000000p-1",
            "torch.float32",
            "(2, 3)",
        ]
    ],
    "gaussian.velocity_from_x0": [
        [
            "0x1.aaaaaaaaaaaabp+0",
            "0x1.4000000000000p+2",
            "-0x1.aaaaaaaaaaaabp+2",
            "-0x1.4000000000000p+2",
            "0x1.aaaaaaaaaaaabp+1",
            "-0x1.0aaaaaaaaaaabp+2",
            "-0x1.4000000000000p+1",
            "-0x1.1800000000000p+0",
            "0x1.9000000000000p+1",
            "0x1.4000000000000p+0",
            "-0x1.b800000000000p+1",
            "0x1.4000000000000p-2",
            "torch.float64",
            "(2, 3, 2)",
        ]
    ],
    "gaussian.velocity_loss_weight": [
        ["0x1.638e38e38e38fp+3", "0x1.9000000000000p+0", "torch.float64", "(2,)"]
    ],
    "gaussian.x0_from_velocity": [
        [
            "0x1.7e34d61f91b4ep-1",
            "0x1.781358526b876p-1",
            "-0x1.c2108406ac996p-1",
            "-0x1.2f9e8c117400cp+0",
            "0x1.c2108406ac996p-2",
            "0x1.7186946ece69dp-4",
            "-0x1.3c6ef372fe950p-1",
            "-0x1.2238199603682p-1",
            "0x1.379b0376a6225p+0",
            "0x1.494ec8be951c2p-3",
            "-0x1.844cc855398e3p+0",
            "0x1.35ff08cd33517p-3",
            "torch.float64",
            "(2, 3, 2)",
        ]
    ],
    "interpolating.analytic_score_log_probs.uniform": [
        [
            "-0x1.84b3240000000p-1",
            "-inf",
            "-0x1.76f0c20000000p-1",
            "-0x1.7c8ac60000000p+1",
            "-0x1.f8f4ea0000000p+0",
            "-inf",
            "-inf",
            "-0x1.32c49a0000000p-3",
            "-inf",
            "-0x1.c11cce0000000p+0",
            "-0x1.04896c0000000p-2",
            "-0x1.7b5e460000000p+1",
            "-0x1.3c2b860000000p+1",
            "-0x1.07fbea0000000p+0",
            "-inf",
            "-0x1.29ee1a0000000p-1",
            "-0x1.3d7ed80000000p-1",
            "-0x1.5027c80000000p+2",
            "-0x1.078d480000000p+1",
            "-0x1.1c5cfc0000000p+0",
            "-inf",
            "-inf",
            "-inf",
            "0x0.0p+0",
            "torch.float32",
            "(2, 3, 4)",
        ]
    ],
    "interpolating.log_score_from_x0.uniform": [
        [
            "-0x1.0000000000000p-23",
            "0x1.5704900000000p-3",
            "0x1.fda52c0000000p+0",
            "0x1.5e9e4c0000000p-1",
            "0x1.e52a620000000p-1",
            "0x1.28c2d20000000p-2",
            "0x1.7800000000000p-23",
            "0x1.0c926e0000000p+1",
            "-0x1.5527700000000p-5",
            "0x1.ad2eec0000000p+0",
            "-0x1.0000000000000p-25",
            "0x1.c62d700000000p-1",
            "-0x1.2ddf200000000p-7",
            "0x0.0p+0",
            "-0x1.1486960000000p-3",
            "0x1.ee34e00000000p-3",
            "0x0.0p+0",
            "-0x1.c2b9d80000000p-2",
            "-0x1.9ac80c0000000p-2",
            "-0x1.5c25b00000000p-2",
            "-inf",
            "-inf",
            "-inf",
            "0x0.0p+0",
            "torch.float32",
            "(2, 3, 4)",
        ]
    ],
    "interpolating.marginal_log_probs.uniform": [
        [
            "-0x1.04b6640000000p-2",
            "-0x1.4baea80000000p+1",
            "-0x1.4baea80000000p+1",
            "-0x1.4baea80000000p+1",
            "-0x1.4baea80000000p+1",
            "-0x1.04b6640000000p-2",
            "-0x1.4baea80000000p+1",
            "-0x1.4baea80000000p+1",
            "-0x1.4baea80000000p+1",
            "-0x1.4baea80000000p+1",
            "-0x1.04b6640000000p-2",
            "-0x1.4baea80000000p+1",
            "-0x1.9c45b20000000p+0",
            "-0x1.9c45b20000000p+0",
            "-0x1.d45f9a0000000p-1",
            "-0x1.9c45b20000000p+0",
            "-0x1.d45f9a0000000p-1",
            "-0x1.9c45b20000000p+0",
            "-0x1.9c45b20000000p+0",
            "-0x1.9c45b20000000p+0",
            "-0x1.9c45b20000000p+0",
            "-0x1.d45f9a0000000p-1",
            "-0x1.9c45b20000000p+0",
            "-0x1.9c45b20000000p+0",
            "torch.float32",
            "(2, 3, 4)",
        ]
    ],
    "interpolating.posterior_kl.masked": [
        ["0x1.dfbc640000000p+0", "0x1.8bf80c0000000p-1", "torch.float32", "(2,)"]
    ],
    "interpolating.posterior_kl.uniform.float64": [
        ["0x1.ae65c41b4ad3bp+1", "0x1.8ea0851dc3f2dp-2", "torch.float64", "(2,)"]
    ],
    "interpolating.posterior_log_probs.masked": [
        [
            "0x0.0p+0",
            "-inf",
            "-inf",
            "-inf",
            "-inf",
            "-0x1.9f32400000000p-2",
            "-inf",
            "-0x1.193ea60000000p+0",
            "-inf",
            "-inf",
            "-0x1.9f32400000000p-2",
            "-0x1.193ea60000000p+0",
            "-inf",
            "-inf",
            "-0x1.29c4420000000p+0",
            "-0x1.7fafa00000000p-2",
            "0x0.0p+0",
            "-inf",
            "-inf",
            "-inf",
            "-inf",
            "-inf",
            "-inf",
            "0x0.0p+0",
            "torch.float32",
            "(2, 3, 4)",
        ]
    ],
    "interpolating.prior_kl.uniform": [
        ["0x1.305f800000000p-18", "0x1.95d5000000000p-19", "torch.float32", "(2,)"]
    ],
    "interpolating.reverse_log_probs.masked": [
        [
            "0x0.0p+0",
            "-inf",
            "-inf",
            "-inf",
            "-0x1.6c73cc0000000p-1",
            "-0x1.1b1cf40000000p+1",
            "-0x1.5b1cf20000000p+1",
            "-0x1.193ea80000000p+0",
            "-0x1.f47ce80000000p+1",
            "-0x1.d1f3a60000000p-1",
            "-0x1.68f9d40000000p+0",
            "-0x1.193ea80000000p+0",
            "-0x1.31a8900000000p+1",
            "-0x1.a351200000000p+0",
            "-0x1.d1a8900000000p+1",
            "-0x1.7fafa00000000p-2",
            "0x0.0p+0",
            "-inf",
            "-inf",
            "-inf",
            "-inf",
            "-inf",
            "-inf",
            "0x0.0p+0",
            "torch.float32",
            "(2, 3, 4)",
        ]
    ],
    "interpolating.reverse_log_probs.uniform": [
        [
            "-0x1.e437380000000p-1",
            "-0x1.9fb4880000000p+1",
            "-0x1.7b47680000000p-1",
            "-0x1.2bf4f40000000p+1",
            "-0x1.02f0760000000p+1",
            "-0x1.910a240000000p+1",
            "-0x1.38ff540000000p+0",
            "-0x1.4557980000000p-1",
            "-0x1.c151340000000p+1",
            "-0x1.120bce0000000p+0",
            "-0x1.6a81100000000p-1",
            "-0x1.00a5f80000000p+1",
            "-0x1.0556b80000000p+1",
            "-0x1.2984980000000p-1",
            "-0x1.2f7dd00000000p+1",
            "-0x1.8684c80000000p+0",
            "-0x1.1737e80000000p-2",
            "-0x1.54a1760000000p+1",
            "-0x1.46cfde0000000p+1",
            "-0x1.32daf60000000p+1",
            "-inf",
            "-inf",
            "-inf",
            "0x0.0p+0",
            "torch.float32",
            "(2, 3, 4)",
        ]
    ],
    "interpolating.score_entropy.masked": [
        ["0x1.2bd5c00000000p+3", "0x1.8bf80c0000000p+1", "torch.float32", "(2,)"]
    ],
    "interpolating.score_entropy.uniform": [
        ["0x1.8b198e0000000p+3", "0x1.9990ec0000000p-1", "torch.float32", "(2,)"]
    ],
    "interpolating.score_entropy_from_log_score.uniform": [
        ["0x1.f43b0c0000000p+3", "0x1.2012de0000000p+2", "torch.float32", "(2,)"]
    ],
    "interpolating.total_noise": [
        ["0x1.6ccbdf864aa2ep-2", "0x1.9afe807e0ca3cp+0", "torch.float64", "(2,)"]
    ],
    "masked.ancestral_step": [["0", "3", "3", "3", "0", "3", "torch.int64", "(2, 3)"]],
    "masked.mask_tokens": [["0", "1", "2", "3", "0", "3", "torch.int64", "(2, 3)"]],
    "masked.masked_nll": [
        ["0x1.67cd4c0000000p+1", "0x1.3cc6700000000p+1", "torch.float32", "(2,)"]
    ],
    "masked.mdlm_weight": [
        ["0x1.aaaaa80000000p+1", "0x1.4000000000000p+0", "torch.float32", "(2,)"]
    ],
    "masked.subs_log_probs": [
        [
            "0x0.0p+0",
            "-inf",
            "-inf",
            "-inf",
            "-0x1.39b5560000000p-2",
            "-0x1.ce6d560000000p+0",
            "-0x1.2736aa0000000p+1",
            "-inf",
            "-0x1.c096a20000000p+1",
            "-0x1.025a860000000p-1",
            "-0x1.012d440000000p+0",
            "-inf",
            "-0x1.398ce00000000p+0",
            "-0x1.e6337c0000000p-2",
            "-0x1.3cc6700000000p+1",
            "-inf",
            "0x0.0p+0",
            "-inf",
            "-inf",
            "-inf",
            "-0x1.678f0e0000000p-1",
            "-0x1.678f0e0000000p-1",
            "-0x1.2cf1e20000000p+2",
            "-inf",
            "torch.float32",
            "(2, 3, 4)",
        ]
    ],
    "masked.unmask_probability": [
        ["0x1.5555560000000p-1", "0x1.4000000000000p-2", "torch.float32", "(2,)"]
    ],
    "uniform.resample_tokens": [
        ["0", "1", "2", "1", "0", "1", "torch.int64", "(2, 3)"]
    ],
}


def _hex(value: Tensor | tuple[Tensor, ...]) -> list[list[str]]:
    tensors = value if isinstance(value, tuple) else (value,)
    return [
        [
            (float(x).hex() if t.is_floating_point() else str(int(x)))
            for x in t.reshape(-1).tolist()
        ]
        + [str(t.dtype), str(tuple(t.shape))]
        for t in tensors
    ]


# On a CPU without AVX-512 the last bits of these came out differently.
ON_THE_RECORDED_CPU = {
    "interpolating.log_score_from_x0.uniform",
    "interpolating.score_entropy.uniform",
}


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(
            name,
            marks=[pytest.mark.recorded_cpu] if name in ON_THE_RECORDED_CPU else [],
        )
        for name in sorted(CASES)
    ],
)
def test_the_formula_gives_the_recorded_values(name: str) -> None:
    assert _hex(CASES[name]()) == EXPECTED[name]


def test_every_case_has_recorded_values() -> None:
    assert sorted(EXPECTED) == sorted(CASES)
