# The mathematics of continuous diffusion

This document writes down the formulas that DLMKit's continuous-diffusion components follow: the Gaussian process and its two schedules, the `x_0` prediction and the velocity, the loss of Gaussian embedding diffusion and its weighting, the ancestral sampler, the probability-flow ODE sampler, embedding and rounding, and the flow of ELF (Embedded Language Flows) with its objective and sampler. Each formula is the one the code computes; it is derived from the papers and then checked against the code, and where the library differs from a paper, the difference is stated. The formulas are in pure functions of `dlmkit.functional.gaussian`. The discrete components are described in [The mathematics of discrete diffusion](discrete-diffusion.md).

**Scope of this document**: the formulas are stated for the two schedules the library implements, `CosineGaussianSchedule` (`α(t) = cos(πt/2)`, `σ(t) = sin(πt/2)`) and `LinearGaussianSchedule(noise_scale=c)` (`α(t) = 1 − t`, `σ(t) = c t`, `c > 0`). Statements that hold for any schedule say so. Other schedules, and methods the library does not implement, are listed in section 9, "Not implemented".

- Each formula carries its source (the paper, the version read, and the number of the equation, section or appendix) or a derivation in this document. Derived results are marked "derived", and those checked numerically with the script of Appendix A say so.
- What could not be confirmed is marked "not verified", with the reason.
- The papers' notation is rewritten in the notation of section 2.

## Appendix A: Numerical checks

The following script is run by `tests/test_docs.py` (which runs the Python blocks of this document in order, in one namespace). The numbers cited in the sections above are the output of this script. Statistical checks fix the generators and take five standard errors of the sample as the tolerance (`σ/√N` for a mean, `σ² √(2/(N − 1))` for a variance of Gaussian draws).

```python
import math

import torch
from torch import nn

from dlmkit.functional.gaussian import (
    elf_flow_step,
    elf_renoise,
    elf_renoise_time,
    elf_velocity,
    gaussian_posterior,
    velocity_from_x0,
    velocity_loss_weight,
    x0_from_velocity,
)
from dlmkit.models import EmbeddingRepresentation, EmbeddingRepresentationConfig
from dlmkit.objectives import GaussianX0Objective
from dlmkit.parameterizations import X0Parameterization
from dlmkit.processes import GaussianDiffusion
from dlmkit.samplers import GaussianAncestralSampler, GaussianODESampler
from dlmkit.schedules import (
    CosineGaussianSchedule,
    LinearGaussianSchedule,
    LinearTimeGrid,
)
from dlmkit.types import Prediction

f64 = torch.float64
SCHEDULES = {
    "cosine": CosineGaussianSchedule(),
    "linear c=1": LinearGaussianSchedule(),
    "linear c=2": LinearGaussianSchedule(noise_scale=2.0),
}
gen = torch.Generator().manual_seed(0)


def values(schedule, t):
    """alpha, sigma, alpha', sigma' at float64 times."""
    t = torch.as_tensor(t, dtype=f64)
    return (
        schedule.alpha(t),
        schedule.sigma(t),
        schedule.alpha_prime(t),
        schedule.sigma_prime(t),
    )


# 1. The ends: t = 0 is data (alpha = 1, sigma = 0), t = 1 is noise.
for (name, schedule), sigma_1 in zip(SCHEDULES.items(), (1.0, 1.0, 2.0)):
    a0, s0, _, _ = values(schedule, [0.0])
    a1, s1, _, _ = values(schedule, [1.0])
    assert a0.item() == 1 and s0.item() == 0
    assert abs(a1.item()) < 1e-16 and s1.item() == sigma_1

# 2. Marginal moments of GaussianDiffusion.corrupt: mean alpha x0, variance sigma^2.
N = 100_000
x0 = torch.full((N, 1, 1), 0.7, dtype=f64)
worst = 0.0
for name, schedule in SCHEDULES.items():
    process = GaussianDiffusion(schedule)
    for t_value in (0.1, 0.5, 0.9):
        t = torch.full((N,), t_value, dtype=f64)
        xt = process.corrupt(x0, t, generator=gen).state.x
        alpha, sigma = schedule.alpha(t[0]), schedule.sigma(t[0])
        z_mean = (xt.mean() - alpha * 0.7) / (sigma / math.sqrt(N))
        z_var = (xt.var() - sigma**2) / (sigma**2 * math.sqrt(2 / (N - 1)))
        worst = max(worst, abs(z_mean.item()), abs(z_var.item()))
print(f"marginal moments: largest deviation {worst:.2f} standard errors")
assert worst < 5

# 3. gaussian_posterior against the conditioning of the joint Gaussian of
# (x_s, x_t) given x_0: Cov(x_s, x_t) = alpha_t|s sigma_s^2, Var(x_t) = sigma_t^2.
worst_mean = worst_std = 0.0
for name, schedule in SCHEDULES.items():
    for s_value, t_value in ((0.2, 0.7), (0.6, 0.61), (0.0, 0.3), (0.5, 1.0)):
        a_s, s_s, _, _ = values(schedule, [s_value])
        a_t, s_t, _, _ = values(schedule, [t_value])
        x0 = torch.randn(1, 3, 2, generator=gen, dtype=f64)
        xt = torch.randn(1, 3, 2, generator=gen, dtype=f64)
        mean, std = gaussian_posterior(x0, xt, a_s, s_s, a_t, s_t)
        cov = (a_t / a_s) * s_s**2
        cond_mean = a_s * x0 + cov / s_t**2 * (xt - a_t * x0)
        cond_var = s_s**2 - cov**2 / s_t**2
        worst_mean = max(worst_mean, (mean - cond_mean).abs().max().item())
        worst_std = max(worst_std, (std.flatten() - cond_var.sqrt()).abs().max().item())
print(f"posterior vs joint conditioning: mean {worst_mean:.1e}, std {worst_std:.1e}")
assert worst_mean < 1e-12 and worst_std < 1e-12

# 4. velocity_from_x0 is the time derivative of alpha x0 + sigma noise
# (central differences, h = 1e-6); x0_from_velocity inverts it.
worst_fd = worst_inv = 0.0
h = 1e-6
for name, schedule in SCHEDULES.items():
    t = torch.tensor([0.05, 0.3, 0.8], dtype=f64)
    x0 = torch.randn(3, 4, 2, generator=gen, dtype=f64)
    noise = torch.randn(3, 4, 2, generator=gen, dtype=f64)

    def path(time):
        a, s, _, _ = values(schedule, time)
        return a[:, None, None] * x0 + s[:, None, None] * noise

    xt = path(t)
    u = velocity_from_x0(x0, xt, *values(schedule, t))
    fd = (path(t + h) - path(t - h)) / (2 * h)
    worst_fd = max(worst_fd, (u - fd).abs().max().item())
    back = x0_from_velocity(u, xt, *values(schedule, t))
    worst_inv = max(worst_inv, (back - x0).abs().max().item())
print(f"velocity vs finite differences: {worst_fd:.1e}; round trip: {worst_inv:.1e}")
assert worst_fd < 1e-6 and worst_inv < 1e-12

# 5. (D / sigma)^2 |x0_hat - x0|^2 = |u_hat - u|^2, and the closed forms of the
# weight: (pi/2)^2 / sin^2(pi t / 2) (cosine), 1 / t^2 (linear, any c).
worst_w = worst_form = 0.0
t = torch.tensor([1e-3, 0.1, 0.5, 0.9, 1.0], dtype=f64)
for name, schedule in SCHEDULES.items():
    v = values(schedule, t)
    weight = velocity_loss_weight(*v)
    x0 = torch.randn(5, 3, 2, generator=gen, dtype=f64)
    x0_hat = torch.randn(5, 3, 2, generator=gen, dtype=f64)
    xt = torch.randn(5, 3, 2, generator=gen, dtype=f64)
    err_u = (velocity_from_x0(x0_hat, xt, *v) - velocity_from_x0(x0, xt, *v)) ** 2
    err_x = weight[:, None, None] * (x0_hat - x0) ** 2
    worst_w = max(worst_w, ((err_u - err_x).abs() / err_u).max().item())
    if name == "cosine":
        closed = (math.pi / 2) ** 2 / torch.sin(math.pi * t / 2) ** 2
    else:
        closed = 1 / t**2
    worst_form = max(worst_form, ((weight - closed).abs() / closed).max().item())
print(
    f"weighted x0 error vs velocity error: {worst_w:.1e}; closed forms: {worst_form:.1e}"
)
assert worst_w < 1e-12 and worst_form < 1e-12


# 6. GaussianX0Objective: the mean over the width of the squared error (times
# (D / sigma)^2 per row with weighting="velocity") over the valid tokens, plus
# the rounding cross-entropy under -|x - e_v|^2 / 2, on a stand-in model.
class AffineStandIn(nn.Module):
    """The embedding representation, a Gaussian process, and a fixed affine map
    in place of the network; it records the states it is called on."""

    def __init__(self, schedule):
        super().__init__()
        torch.manual_seed(0)
        self.representation = EmbeddingRepresentation(
            EmbeddingRepresentationConfig(vocab_size=5, embedding_dim=3)
        )
        self.process = GaussianDiffusion(schedule)
        self.parameterization = X0Parameterization()
        self.states = []

    def predict(self, state):
        self.states.append(state)
        return Prediction(x0=0.5 * state.x + 0.1)


schedule = SCHEDULES["linear c=1"]
for weighting in ("x0", "velocity"):
    model = AffineStandIn(schedule)
    objective = GaussianX0Objective(rounding_weight=0.3, weighting=weighting)
    ids = torch.randint(0, 5, (4, 6), generator=gen)
    mask = torch.ones(4, 6, dtype=torch.bool)
    mask[0, 4:] = False
    out = objective(model, ids, mask, generator=torch.Generator().manual_seed(1))
    state = model.states[0]
    x0_hat = 0.5 * state.x + 0.1
    per_token = ((x0_hat - model.representation.encode(ids)) ** 2).mean(-1)
    if weighting == "velocity":
        w = velocity_loss_weight(*values(schedule, state.t.double())).float()
    else:
        w = torch.ones(4)
    logits = model.representation.decode_logits(x0_hat)
    ce = nn.functional.cross_entropy(logits.transpose(1, 2), ids, reduction="none")
    n = mask.sum()
    by_hand = (w[:, None] * per_token)[mask].sum() / n + 0.3 * ce[mask].sum() / n
    gap = ((out.loss - by_hand).abs() / by_hand).item()
    print(f"GaussianX0Objective ({weighting}) vs the formula: relative {gap:.1e}")
    assert gap < 1e-5

# 7. The probability-flow ODE on one-dimensional data N(MU, S^2), with the exact
# E[x_0 | x_t] as the prediction. The exact flow is x_t = alpha MU + r(t) z with
# r^2 = alpha^2 S^2 + sigma^2 and z = x_1, so each draw's output is known: the
# sampler returns E[x_0 | x_t] at its last time used, MU + alpha S^2 z / r there.
MU, S = 0.5, 0.3


class GaussianData(nn.Module):
    """A stand-in model whose prediction is E[x_0 | x_t] for N(MU, S^2) data."""

    def __init__(self, schedule):
        super().__init__()
        self.process = GaussianDiffusion(schedule)
        self.representation = EmbeddingRepresentation(
            EmbeddingRepresentationConfig(vocab_size=2, embedding_dim=1)
        )
        self.parameterization = X0Parameterization()

    def predict(self, state):
        a, s, _, _ = values(self.process.schedule, state.t.double())
        a, s = a[:, None, None], s[:, None, None]
        gain = a * S**2 / (a**2 * S**2 + s**2)
        x0 = MU + gain * (state.x.double() - a * MU)
        return Prediction(x0=x0.to(state.x.dtype))


B = 512
for name in ("cosine", "linear c=1"):
    schedule = SCHEDULES[name]
    model = GaussianData(schedule)
    errors = {}
    for method in ("euler", "heun"):
        for steps in (8, 32, 128):
            sampler = GaussianODESampler(LinearTimeGrid(steps, t_end=0.0), method=method)
            out = sampler.sample(
                model, batch_size=B, seq_len=1, generator=torch.Generator().manual_seed(2)
            )
            # The prior is the sampler's only draw.
            z = torch.randn(B, 1, 1, generator=torch.Generator().manual_seed(2)).double()
            a, s, _, _ = values(schedule, [1.0 / steps])
            exact = MU + a * S**2 * z / (a**2 * S**2 + s**2).sqrt()
            errors[method, steps] = (out.final_state.double() - exact).abs().max().item()
    print(
        f"ODE, {name}: "
        + ", ".join(f"{m} {k}: {e:.1e}" for (m, k), e in errors.items())
    )
    for method in ("euler", "heun"):
        assert errors[method, 8] > errors[method, 32] > errors[method, 128]
    assert all(errors["heun", k] < errors["euler", k] for k in (8, 32, 128))

# The ODE sampler refuses sigma(1) != 1, ELF's straight path with c = 2 included.
try:
    GaussianODESampler(LinearTimeGrid(4)).sample(
        GaussianData(SCHEDULES["linear c=2"]), batch_size=1, seq_len=1
    )
except ValueError as error:
    print(f"ODE sampler, linear c=2: ValueError ({str(error)[:60]}...)")
else:
    raise AssertionError("expected a ValueError")

# 8. The ancestral sampler with the exact E[x_0 | x_t] is not exact: the output
# variance from the affine recursion of its steps, against a sample of the
# sampler, and against the variance of E[x_0 | x_t] at its last time used.
schedule = SCHEDULES["cosine"]
steps = 16
times = LinearTimeGrid(steps, t_end=0.0).times(device=torch.device("cpu")).double()
mean, var = 0.0, 1.0  # x_1 ~ N(0, 1)
for i in range(steps - 1):
    a_t, s_t, _, _ = values(schedule, times[i : i + 1])
    a_s, s_s, _, _ = values(schedule, times[i + 1 : i + 2])
    gain = a_t * S**2 / (a_t**2 * S**2 + s_t**2)  # x0_hat = MU + gain (x - a_t MU)
    var_ts = s_t**2 - (a_t / a_s) ** 2 * s_s**2
    m1, m2 = (a_t / a_s) * s_s**2 / s_t**2, a_s * var_ts / s_t**2
    mean = m1 * mean + m2 * (MU + gain * (mean - a_t * MU))
    var = (m1 + m2 * gain) ** 2 * var + var_ts * s_s**2 / s_t**2
a_t, s_t, _, _ = values(schedule, times[steps - 1 : steps])
gain = a_t * S**2 / (a_t**2 * S**2 + s_t**2)
final_var = (gain**2 * var).item()
end_var = (gain**2 * (a_t**2 * S**2 + s_t**2)).item()  # the exact x_t at t_last
B = 100_000
out = GaussianAncestralSampler(LinearTimeGrid(steps, t_end=0.0)).sample(
    GaussianData(schedule),
    batch_size=B,
    seq_len=1,
    generator=torch.Generator().manual_seed(4),
)
sample_var = out.final_state.double().var().item()
print(
    f"ancestral, {steps} steps: variance {final_var:.4f} (recursion), "
    f"{sample_var:.4f} (sample); E[x0 | x_t] at t_last {end_var:.4f}; data {S**2:.4f}"
)
assert abs(sample_var - final_var) < 5 * final_var * math.sqrt(2 / (B - 1))
assert final_var < end_var < S**2

# 9. ELF: the ends of the straight path; ELF's velocity is -u at t >= 0.05;
# the deterministic step is the ODE's Euler step; re-noising leaves less noise
# than the path has at t_back.
schedule = SCHEDULES["linear c=2"]
x = torch.randn(2, 3, 4, generator=gen, dtype=f64)
noise = torch.randn(2, 3, 4, generator=gen, dtype=f64)
for t_value, expected in ((0.0, x), (1.0, 2 * noise)):
    t = torch.full((2,), t_value, dtype=f64)
    end = schedule.alpha(t)[:, None, None] * x + schedule.sigma(t)[:, None, None] * noise
    assert torch.equal(end, expected)
t = torch.tensor([0.05, 0.6], dtype=f64)
zt = (1 - t)[:, None, None] * x + 2 * t[:, None, None] * noise
gap_v = (elf_velocity(x, zt, t) + velocity_from_x0(x, zt, *values(schedule, t)))
print(f"ELF velocity + u: {gap_v.abs().max().item():.1e}")
assert gap_v.abs().max().item() < 1e-12
t, t_next = torch.tensor([0.9, 0.3], dtype=f64), torch.tensor([0.7, 0.1], dtype=f64)
x0_hat = torch.randn(2, 3, 4, generator=gen, dtype=f64)
zt = torch.randn(2, 3, 4, generator=gen, dtype=f64)
elf_step = elf_flow_step(zt, elf_velocity(x0_hat, zt, t), t, t_next)
u = velocity_from_x0(x0_hat, zt, *values(schedule, t))
gap_step = (elf_step - (zt + (t_next - t)[:, None, None] * u)).abs().max().item()
print(f"ELF deterministic step vs ODE Euler step (c=2): {gap_step:.1e}")
assert gap_step < 1e-12
t_now = torch.tensor([0.4], dtype=f64)
keep, t_back = elf_renoise_time(t_now, torch.tensor([0.3], dtype=f64), gamma=1.5)
z = 2 * t_now * torch.randn(N, 1, 1, generator=gen, dtype=f64)  # x_0 = 0
fresh = torch.randn(N, 1, 1, generator=gen, dtype=f64)
z_back = elf_renoise(z, fresh, keep.expand(N), 2.0)
std_closed = (2 * (keep**2 * t_now**2 + (1 - keep) ** 2).sqrt()).item()
print(
    f"ELF renoise: a {keep.item():.3f}, t_back {t_back.item():.3f}; noise std "
    f"{z_back.std().item():.4f} (closed form {std_closed:.4f}), "
    f"path {2 * t_back.item():.4f}"
)
assert abs(z_back.std().item() - std_closed) < 5 * std_closed / math.sqrt(2 * (N - 1))
assert std_closed < 2 * t_back.item()

# 10. Rounding: decode_logits is log N(x; e_v, I) up to (D/2) log 2 pi.
rep = EmbeddingRepresentation(EmbeddingRepresentationConfig(vocab_size=6, embedding_dim=4))
x = torch.randn(2, 3, 4, generator=gen)
table = rep.encode(torch.arange(6))
log_n = torch.distributions.Normal(table, 1.0).log_prob(x[..., None, :]).sum(-1)
shift = rep.decode_logits(x) - log_n
print(
    f"decode_logits - log N(x; e_v, I): spread {(shift.max() - shift.min()).item():.1e}, "
    f"mean {shift.mean().item():.4f} ((D/2) log 2 pi = {2 * math.log(2 * math.pi):.4f})"
)
assert (shift - 2 * math.log(2 * math.pi)).abs().max().item() < 1e-5
```

Output (CPU, torch 2.15.0, this repository's code):

```text
marginal moments: largest deviation 2.44 standard errors
posterior vs joint conditioning: mean 4.4e-16, std 1.1e-16
velocity vs finite differences: 4.6e-10; round trip: 2.2e-16
weighted x0 error vs velocity error: 1.8e-14; closed forms: 1.8e-16
GaussianX0Objective (x0) vs the formula: relative 0.0e+00
GaussianX0Objective (velocity) vs the formula: relative 1.4e-07
ODE, cosine: euler 8: 4.9e-02, euler 32: 2.5e-02, euler 128: 8.8e-03, heun 8: 1.9e-02, heun 32: 2.8e-03, heun 128: 1.9e-04
ODE, linear c=1: euler 8: 1.2e-01, euler 32: 5.3e-02, euler 128: 1.5e-02, heun 8: 2.1e-02, heun 32: 1.4e-03, heun 128: 8.6e-05
ODE sampler, linear c=2: ValueError (LinearGaussianSchedule: the sampler supports only schedules ...)
ancestral, 16 steps: variance 0.0559 (recursion), 0.0560 (sample); E[x0 | x_t] at t_last 0.0812; data 0.0900
ELF velocity + u: 0.0e+00
ELF deterministic step vs ODE Euler step (c=2): 0.0e+00
ELF renoise: a 0.850, t_back 0.490; noise std 0.7421 (closed form 0.7432), path 0.9800
decode_logits - log N(x; e_v, I): spread 1.7e-06, mean 3.6758 ((D/2) log 2 pi = 3.6758)
```
