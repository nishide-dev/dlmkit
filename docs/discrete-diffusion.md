# The mathematics of discrete diffusion

This document writes down the formulas that DLMKit's discrete-diffusion components follow (the absorbing and uniform processes, the MDLM loss, D3PM's discrete-time bound, the score entropy loss, reverse processes from x0 predictions and from scores, the plug-in reading of UDLM and Duo under uniform diffusion, and the remasking posterior of ReMDM), checked against the papers. The continuous components are described in [The mathematics of continuous diffusion](continuous-diffusion.md). The formulas are in pure functions of `dlmkit.functional.masked`, `dlmkit.functional.interpolating` and `dlmkit.functional.uniform`, whose docstrings cite the sections of this document.

**Scope of this document**: the formulas and guarantees are stated only for the log-linear schedule `α_t = 1 − (1 − ε)t` (`0 ≤ ε < 1`, `LogLinearInterpolatingSchedule(eps=ε)`), which DLMKit uses for both absorbing and uniform diffusion. This schedule has these properties: `α_0 = 1`; it is continuous and strictly decreasing on `[0, 1]` (`α'_t = −(1 − ε) < 0`); `α_t > 0` for `t < 1`; `α_1 = ε` (with `ε = 0`, `α_t = 0` only at `t = 1`); and the weight `−α'_t/(1 − α_t) = 1/t` approaches 1 as `t → 1`. These describe properties of this schedule; they do not mean that the guarantees extend to other schedules with the same properties. Schedules other than log-linear (including other strictly decreasing, differentiable schedules) are listed in section 11, "Out of scope", and no formula or test of this document makes any claim about them.

- Each formula carries its source (the paper, the version read, and the number of the equation, section, appendix or table) or a derivation in this document. Derived results are marked "derived", and those checked numerically with the script of Appendix A say so.
- What could not be confirmed in the papers is marked "not verified", with the reason.
- The papers' notation is rewritten in the notation of this document. The rules for this are in section 2.

## 1. Sources

For each arXiv paper, the latest version was confirmed on its abstract page, and the HTML (`https://arxiv.org/html/<id>v<n>`) and PDF of that version were fetched and read. Equation numbers are those of the HTML, checked against the PDF. Every formula was read from the papers. Some reference-implementation code was read later, for cross-checking (it was not copied; the policy is in [licensing.md](licensing.md), and the record of what was read is kept by the maintainers). Statements about the behaviour of the reference implementations are based on that reading.

| Abbreviation | Paper | Version read | Main parts used |
|---|---|---|---|
| D3PM | Austin et al. (2021), "Structured Denoising Diffusion Models in Discrete State-Spaces", arXiv:2107.03006 | v3 (2023-02-22) | Equations (1)–(5), sections 3.1–3.4, Appendices A.2–A.7, B.2, Table 1, Table 5, Table 6 |
| SEDD | Lou, Meng, Ermon, "Discrete Diffusion Modeling by Estimating the Ratios of the Data Distribution", arXiv:2310.16834 | v3 (2024-06-06) | Equations (1)–(20), Theorems 3.4, 3.6, 4.1, 4.2, Appendices A, B (Algorithms 1, 2), C.1–C.6, Table 2 |
| MDLM | Sahoo et al. (2024), "Simple and Effective Masked Diffusion Language Models", arXiv:2406.07524 | v2 (2024-11-10). v1 also checked, only for whether text8 appears | Equations (6)–(12), Appendix E.1 (equation (92)) |
| Campbell | Campbell et al. (2022), "A Continuous Time Framework for Discrete Denoising Models", arXiv:2205.14987 | v2 (2022-10-14) | Equations (7)–(16), Propositions 1–3, Appendix B.2, Table 1 |
| Ou | Ou et al., "Your Absorbing Discrete Diffusion Secretly Models the Conditional Distributions of Clean Data", arXiv:2406.03736 | v4 (2026-03-23). v3 also consulted to check the numbering | Equations (2.1)–(3.8), Theorems 1, 2, Appendices C.1–C.2, D.2–D.4 |
| MD4 | Shi et al. (2024), "Simplified and Generalized Masked Diffusion for Discrete Data", arXiv:2406.04329 | v4 (2025-01-16) | Sections 2–3 (equations (1)–(4)), Appendices D, E, J.1, Table 2 |
| ReMDM | Wang, Schiff, Sahoo, Kuleshov, "Remasking Discrete Diffusion Models with Inference-Time Scaling", arXiv:2503.00307 | v4 (2026-02-07), read from the PDF only | Sections 3–4 (equations (2), (4), (6), (7), (10)), Theorem 3.1, Appendices A.1–A.3, C (Algorithms 1–3), D.1 |
| UDLM | Schiff et al., "Simple Guidance Mechanisms for Discrete Diffusion Models", arXiv:2412.10193 | v3 (2025-05-27), read from the PDF only | Equations (1), (13)–(18), Appendix A, Appendix C.1 (equations (51)–(56)) |
| Duo | Sahoo et al., "The Diffusion Duality", arXiv:2506.10892 | v3 (2025-12-19), read from the PDF only | Equations (1), (3)–(6), (17), (49), section 3.3, Appendix A.6 |

DLMKit's own uniform continuous-time loss is "the score entropy loss with the score derived from x0 predictions" of section 6. UDLM and Duo read the network's output differently (they substitute it into the posterior); that reading, and how DLMKit's functions compute it, are in sections 3.7 and 6.12.

## 2. Notation and conventions

Quantities are written per position. For sequences, the forward process acts independently per position (SEDD equation (13), Campbell Proposition 3, MDLM section 3.5, MD4 section 3).

| Symbol | Meaning | Correspondence in the code |
|---|---|---|
| `t ∈ [0, 1]` | Time. `t = 0` is the data side, `t = 1` the noise side. `s < t` means that `s` is closer to the data | DLMKit's convention |
| `x_0` | **Clean data** (`x_0` of D3PM and SEDD, `x` of MDLM). The latent at time `t` is `x_t`. The latent at time 0 equals the clean data only when `α_0 = 1`. The schedule within the scope of this document satisfies `α_0 = 1` (section 2.3, section 11) | `input_ids` |
| `V` | The vocabulary size of the process | For absorbing diffusion it includes the mask (`V = 28` for text8). Uniform diffusion has no mask (`V = 27` for text8: the 27 characters, ids 0–26; adding the mask id 27 as a 28th state would give `π` mass on a token that never appears in the data, and both the prior and the likelihood would then belong to a different process) |
| `m` | The mask token (absorbing only). The last id, `V − 1`. Clean data contains no mask | `mask_token_id` (27 for text8). D3PM Appendix A.2.2 also puts `m` at the last index `K − 1` |
| `α_t` | The coefficient of the marginal (M) of section 3.1. It is the probability of keeping `x_0` in the latent construction "keep `x_0` with probability `α_t`, and otherwise redraw from `π`". For uniform diffusion a redraw can return the same token, so "not replaced" is not an observable event | `schedule.alpha(t)` |
| `α'_t` | `dα_t / dt` | `schedule.alpha_prime(t)` |
| `π` | The noise distribution. `π = e_m` for absorbing, `π_j = 1/V` for uniform | `exp` of the process's `prior_log_probs` |
| `σ̄(t)` | The total noise `−log α_t` | `sigma(t)` in the docstring of `LogLinearInterpolatingSchedule` |
| `σ(t)` | The noise rate `dσ̄/dt = −α'_t / α_t` | A derived quantity. Not in the code |
| `a_t` | `α_t / (1 − α_t)` | A derived quantity |
| `p(v)` | The per-position probability of `x_0 = v` obtained from the network's prediction (the prediction of the clean data; D3PM's `p̃_θ(x̃_0 \| x_t)`, MDLM's `x_θ`) | `exp(prediction.log_probs)[..., v]` |
| `p^B(v)` | The prediction reweighted by the likelihood, `p(v) q(x_t \| x_0 = v) / Σ_u p(u) q(x_t \| x_0 = u)` (used only in (B) of section 3.4) | A derived quantity |
| `δ(i, j)` | 1 if `i = j`, 0 otherwise | |

Do not make `1 − α_t` from `α_t` by subtraction; obtain it directly from the schedule (section 8).

### 2.1 Mapping each paper's notation

| Paper | The paper's convention | Mapping to this document |
|---|---|---|
| D3PM | Discrete times `t = 1, …, T`. `[Q_t]_ij = q(x_t = j \| x_{t−1} = i)` (rows are the source state, equation (2)). Absorbing and uniform are `Q_t = (1 − β_t) I + β_t 1 e_mᵀ` and `(1 − β_t) I + β_t 11ᵀ/K` (Appendices A.2.1, A.2.2) | The discrete time `i` becomes `t_i = i / T`, and `α_{t_i} = ∏_{j ≤ i} (1 − β_j)` (`α̃_t` of Appendix A.4.1; the appendix writes the product's index from 0). The one-step `1 − β_i` corresponds to `α_{t|s}` of section 3 |
| SEDD | `dp_t/dt = Q_t p_t`, where the columns of `Q_t` sum to 0. `Q_t(y, x)` is the rate of `x → y` (equations (1), (2)). `Q_t = σ(t) Q`, and `p_{t\|0}` is a column of `exp(σ̄(t) Q)` (equation (14)) | `Q^absorb` (equation (16)) is exactly this document's `π1ᵀ − I` (`π = e_m`), with `α_t = e^{−σ̄(t)}` (Algorithm 1). `Q^uniform` (equation (15)) is `V(π1ᵀ − I)`, so as it stands it gives `α_t = e^{−V σ̄(t)}`. Appendix C.1 says "it is usual to scale the uniform matrix down by `1/N`", and Algorithm 1's uniform marginal `(e^{σ̄} − 1)/(n e^{σ̄}) 1 + e^{−σ̄} e_{x_0}` corresponds to `α_t = e^{−σ̄}` of the scaled matrix. On which scale text8's SEDD Uniform was trained is not verified (the paper does not say) |
| Campbell | `R_t(x̃, x)` is the rate of `x̃ → x` (rows are the source state, equation (10)). `R_t = β(t) R_b` (section 4.1) | The uniform `R_b = 11ᵀ − S·Id` (section 4.1) is `S(π1ᵀ − I)` with rows and columns swapped, so `α_t = exp(−S ∫_0^t β)`. With Campbell's `β(t) = a b^t log b`, `∫_0^t β = a (b^t − 1)` (derived) |
| Ou | `Q_t(x, x̂)` is the rate of `x → x̂` (rows are the source state, equations (2.1), (2.2)). `Q^absorb` is the transpose of SEDD's (section 2.1) | As with SEDD, `α_t = e^{−σ̄(t)}`. Ou's `λ(t) = 1 − e^{−σ̄(t)}` is `1 − α_t` |
| MDLM | `q(z_t \| x) = Cat(z_t; α_t x + (1 − α_t) π)`, `t = 0` is data (equation (6)) | The notation is also the same as this document's |
| MD4 | The same direction as MDLM (section 2, equation (1)) | The same |

### 2.2 The rate matrix

The rate matrix of this document's family is written, with the same column convention as SEDD (`Q(x, y)` is the rate of `y → x`), as

```text
Q_t = σ(t) (π 1ᵀ − I)        i.e.  for y ≠ x,  the rate of y → x = σ(t) π_x
```

Since `(π1ᵀ)² = π(1ᵀπ)1ᵀ = π1ᵀ`, `exp(c (π1ᵀ − I)) = e^{−c} I + (1 − e^{−c}) π1ᵀ`, and with `c = σ̄(t)` this gives the marginal of section 3.1 (derived; D3PM Appendix A.6 has the same formula for each of absorbing and uniform). Reading this as a CTMC that starts from clean data at time 0 requires `σ̄(0) = 0`, that is, `α_0 = 1` (the log-linear schedule satisfies it; `α_0 < 1` is in section 11). The rate of `y → x` is `σ(t) π_x`, independent of `y`. For absorbing diffusion, only the rate into the mask is `σ(t)`; the rate out of the mask and the rates between non-mask tokens are 0.

### 2.3 Assumptions on the schedule

As stated in the scope at the beginning, this document states guarantees only for `α_t = 1 − (1 − ε)t` (`0 ≤ ε < 1`). For this schedule the following hold (derived).

- `α_0 = 1`, so the latent at time 0 equals the clean data, and the last reverse step (to `s = 0`) is the prediction itself. The only reconstruction term is D3PM's `ℓ_1` (section 5.1).
- `α_t = 1` only at `t = 0`. The functions that draw times return `t > 0` (`UniformTimeSampler` gives `t ≥ eps`), and reverse steps do not start from `t = 0`.
- `α_t > 0` for `t < 1`, so the transition between two times (T) is always defined for `s < t`. `α_t = 0` only at `t = 1` with `ε = 0`, and the transition to it (`α_{t|s} = 0`) is also defined.
- `α'_t = −(1 − ε)` is constant and nonzero on `[0, 1]`. So `σ(t) = (1 − ε)/α_t` is finite and positive on `[0, 1)`, the rate-matrix representation of section 2.2 holds on `[0, 1)`, and there is no time at which the forward rate is 0.
- The weight of the continuous-time loss is `w_t = −α'_t/(1 − α_t) = (1 − ε)/((1 − ε)t) = 1/t`, independent of `ε`, and approaches 1 as `t → 1` (even at `t = 1` with `ε = 0`, where `σ` diverges, the limit of the product `σ a_t = w_t` is 1). As `t → 0` it diverges like `1/t`.
- D3PM's discrete-time bound (section 5) uses only (M) and (T), not differentiability.

## 3. The forward process and posteriors

### 3.1 Marginal

```text
q(x_t = j | x_0 = v) = α_t δ(j, v) + (1 − α_t) π_j                                 (M)
```

The figure under ["Components"](concepts/index.md#components) shows states of both processes at five times.

Source: MDLM equation (6). For absorbing diffusion, it is the same as `Q̄ = α̃_t I + (1 − α̃_t) 1 e_mᵀ` of D3PM Appendix A.4.1 and the marginal of SEDD Algorithm 1.

Correspondence in the code: `dlmkit.functional.masked.mask_tokens` keeps `x_0` with probability `keep_prob = alpha(t)` and makes the rest masks. This corresponds to one draw from (M) with `π = e_m`.

### 3.2 Transition between two times

```text
q(x_t = j | x_s = k) = α_{t|s} δ(j, k) + (1 − α_{t|s}) π_j,    α_{t|s} = α_t / α_s,  s < t,  α_s > 0      (T)
```

Source: MDLM section 3.1, `Q̄(s, t)` of MD4 section 2. Derivation: multiplying (T) by the distribution at `s` given by (M) and summing over `k` gives `α_{t|s} α_s δ(j, v) + π_j (α_{t|s}(1 − α_s) + 1 − α_{t|s}) = α_t δ(j, v) + (1 − α_t) π_j`, which is (M) at `t` again (also checked numerically in check 2 of Appendix A). The solution of the rate matrix of section 2.2, `exp((σ̄(t) − σ̄(s))(π1ᵀ − I))`, is also the same as (T).

### 3.3 Posterior

```text
q(x_s = k | x_t = j, x_0 = v) = q(x_t = j | x_s = k) q(x_s = k | x_0 = v) / q(x_t = j | x_0 = v)      (P)
```

It is defined only where `q(x_t = j | x_0 = v) > 0`. In vector form, it is MDLM equation (7):

```text
q(x_s | x_t = j, x_0 = v) = [α_{t|s} e_j + (1 − α_{t|s}) π_j 1] ⊙ [α_s e_v + (1 − α_s) π] / (α_t δ(j, v) + (1 − α_t) π_j)
```

D3PM equation (3) writes the same formula with matrices. That the numerator sums to the denominator follows from (T) and (M), so it is normalised over `k` (derived; check 2 of Appendix A).

For absorbing diffusion (`π = e_m`), it simplifies as follows (MDLM equation (8), `R̄^{x_0}(t, s)` of MD4 section 2).

```text
x_t = m:   x_s = v(= x_0) with probability (α_s − α_t)/(1 − α_t),   x_s = m with probability (1 − α_s)/(1 − α_t)
x_t ≠ m:   x_s = x_t (with probability 1)
```

### 3.4 Reverse process from x0 predictions

The papers have two ways to build a one-step reverse process from the prediction `p(v)`.

```text
(A) posterior mixture:   p(x_s = k | x_t = j) = Σ_v p(v) q(x_s = k | x_t = j, x_0 = v)
(B) plug-in form:        p(x_s = k | x_t = j) ∝ Σ_v p(v) q(x_s = k, x_t = j | x_0 = v)
```

(P) is defined only for `v` with `q(x_t = j | x_0 = v) > 0`, so the sum in (A) is also taken over those `v` (the clean tokens compatible with `x_t = j`). So (A) is a probability distribution (sums to 1) only when the prediction puts all its probability on compatible tokens. For example, at a non-mask `j` under absorbing diffusion, only `v = j` is compatible, and if the prediction has `p(j) = 0.4`, the sum of (A) is 0.4. The implementation rule is in section 3.6. (B) is the form of D3PM equation (4), and it also agrees with the form obtained by substituting the probability vector `x_θ` for `x` in MDLM equation (7) (which MDLM section 3.3 calls "close to the form D3PM uses"), because the numerator and the denominator of equation (7) are both linear in `x` (derived).

Relation (derived): since `q(x_s, x_t | x_0) = q(x_s | x_t, x_0) q(x_t | x_0)`, (B) is (A) with the prediction replaced by `p^B(v) ∝ p(v) q(x_t = j | x_0 = v)` (section 2).

- Under absorbing diffusion with a prediction whose mask probability is 0 (SUBS's zero masking), when `x_t = m`, `q(m | v) = 1 − α_t` is the same for every `v ≠ m`, so `p^B = p`, and (A) and (B) agree. When `x_t ≠ m`, both give `x_s = x_t` for a compatible prediction.
- Under uniform diffusion, `q(x_t = j | x_0 = v)` differs depending on whether `v = j`, so (A) and (B) are in general different distributions (they can agree, for example when the prediction puts probability only on `v = j` or only on `v ≠ j`).

Exactness (derived): the **one-step marginal** of the true reverse process at position `i` is `q(x_s^i | x_t) = Σ_v q(x_0^i = v | x_t) q(x_s^i | x_t^i, x_0^i = v)`, because `x_s^i` depends on `(x_t, x_0)` only through `(x_t^i, x_0^i)`. So (A) gives the exact one-step marginal at each position **when the network's output equals the true per-position posterior `q(x_0^i | x_t)`**. (B) does not, in general, with the same output (it agrees with (A) for absorbing diffusion and for the other special cases above). (B) is always exact when the output is not the true posterior but another target that cancels the likelihood weight, `∝ q(x_0^i = v | x_t)/q(x_t^i | v)`. In check 4 of Appendix A, with the true posterior used as the output, the difference between (A) and the true reverse process was `1.1e-16`, and the difference between (B) and the true reverse process was at most `0.166`. This `0.166` is the largest absolute difference in the following single example, not a general magnitude: uniform, `V = 4`, one position, the data distribution `(0.5, 0.3, 0.15, 0.05)`, `α_s = 0.7`, `α_t = 0.3`, the maximum over all pairs of values of `x_t` and `x_s` (the code of check 4 of Appendix A).

**Exact per-position marginals do not make the generation of sequences exact.** A sampler that draws each position independently drops the dependence between positions that change at the same step. A counterexample: with two positions and the data `½·00 + ½·11`, generating from all masks in one step, the marginal of each position is Bernoulli(½), exactly, but independent draws give `00`, `01`, `10` and `11` with ¼ each. So a test that "the sampler reproduces the data distribution with a network that returns the true posterior" is correct only under one of the following conditions. In every case, exact recovery of the clean data requires the last step to give the clean data at time 0. With the log-linear schedule `α_0 = 1`, so the reverse step (A) to time 0 gives it. `MaskedAncestralSampler` reveals at the last step every position that is still masked (it does not use the last time of the time sequence in its computation). Within the scope, this is the same distribution as (A) to time 0 (section 3.5). For a schedule with `α_0 < 1` (out of scope), the proper reverse step to time 0 keeps the mask with probability `(1 − α_0)/(1 − α_t)`, so a reconstruction distribution or a forced reveal must be defined separately (section 11).

1. **The data distribution factorises over positions.** Then the true reverse process, independent per position, is exact, so the result is exact whatever the number of steps (in addition, the starting distribution must equal the true marginal at time `t_start`. For absorbing diffusion, starting from all masks suffices (section 3.5, the docstring of `MaskedAncestralSampler`). For uniform diffusion, starting from `π` is exact when `α_{t_start} = 0`, and with `α_{t_start} = ε > 0` starting from `π` leaves an error of at most `L ε` in total variation distance (each position's difference is at most `ε`; derived)).
2. **At most one position changes per step** (revealing one position per step under absorbing diffusion). Then each position is drawn from the true conditional distribution, and the result is exact for any data distribution.
3. **In the limit of fine steps**, with the error stated explicitly. For absorbing diffusion, "the probability that two or more positions are revealed at the same time at some step" is an upper bound on the total variation distance, and it can be computed exactly. The steps include the last one, which reveals every position still masked (a step to time 0): the bound vanishes when the largest reveal interval of the grid, that last step included, tends to zero (a grid that ends at 0, or whose last time tends to 0), not by adding steps to a grid that ends at a fixed positive time. For uniform diffusion every position can change at every step, so this document derives no such computable bound.

The sampler tests (those that reproduce the distribution with a network that returns the true posterior) are restricted to these forms: `MaskedAncestralSampler` with factorising data (4 steps, error 0) and with correlated data at 300 steps (the bound on the error is the probability of simultaneous reveals, about 0.01), and `ConfidenceUnmaskingSampler` with one position per step (error 0). A negative control that uses few steps on correlated data checks that leaving the conditions makes the test fail. All of this is for the samplers without nucleus filtering (`top_p` unset or 1): with `top_p < 1` the tokens are drawn from a truncated, renormalised prediction, and no exactness is claimed.

DLMKit uses (A), for three reasons.

1. The test with "a network that returns the true posterior" under the conditions above holds with (A), and in general does not hold with (B) for the same output (in general it differs for uniform diffusion; it agrees for absorbing diffusion and for the special cases).
2. As shown in section 7, SEDD's Tweedie τ-leaping with the score derived from x0 agrees with (A).
3. D3PM section 3.4 says "the auxiliary loss coincides with `L_0` at `t = 1`". With `α_0 = 1`, in (A) `p(x_0 | x_{t_1})` is the prediction `p(x_0)` itself, which fits this statement. In (B) it becomes `p^B(x_0) ∝ q(x_{t_1} | x_0) p(x_0)`, which does not.

However, if one wants to reproduce D3PM equation (4) literally, a model that uses (A) for uniform diffusion is not the same parameterization as D3PM uniform. UDLM and Duo use (B) under uniform diffusion; section 3.7 gives the reweighting under which DLMKit's (A) computes their step.

### 3.5 Checking against the code for absorbing diffusion

Writing (A) with `π = e_m` for a prediction whose mask probability is 0: a position with `x_t = m` is unmasked with probability `(α_s − α_t)/(1 − α_t)`, and when it is unmasked `x_s` is drawn from `p`; otherwise it stays masked. Non-mask positions are not changed.

This agrees with the computation in DLMKit's code.

- `unmask_probability(alpha_s, alpha_t)` returns `(alpha_s - alpha_t) / (1 - alpha_t)`.
- `ancestral_step` draws tokens at every position with `sample_categorical(log_probs)`, and replaces only the positions where `(xt == mask_token_id) & (u < unmask_prob)`.
- `MaskedAncestralSampler` uses `unmask_probability(alphas[i + 1], alphas[i])` at step `i`, and probability 1 at the last step. `LogLinearInterpolatingSchedule` has `α(0) = 1`, so this is the same as the probability of (A) for `s = 0`, `(1 − α_t)/(1 − α_t) = 1`.

When the prediction puts a probability `p(m) > 0` on the mask (a Parameterization other than SUBS), the distribution of `ancestral_step` is the same as (A) with its sum extended to `x_0 = m` (clean data contains no mask, so this is not (A) itself but its extension), because a position that draws the mask stays masked, which is the same as the term `x_0 = m` of the extended sum giving `x_s = m` (derived). However, when the last step unmasks with probability 1, the mask token can remain in the output. `MaskedAncestralSampler` declares only `requires_prediction = ("log_probs",)` and does not require SUBS. The family's generic functions and samplers reject such predictions by the rules of section 3.6. The docstring of `MaskedAncestralSampler` states the same assumption (no probability on the mask token at masked positions, as with `SUBSParameterization`) and says that the sampler does not check it: a prediction that puts probability on the mask is drawn as given.

### 3.6 Implementation rules for the support of the prediction

(A), (S) (section 6.4) and D3PM's KL drop from their sums the clean tokens that are incompatible with `x_t = j` (the `v` with `q(x_t = j | x_0 = v) = 0`). If the prediction puts probability on such tokens, (A) does not sum to 1, and the score's diagonal `s_{x_t} = Σ_v p(v)` is not 1 either (the Tweedie derivation of section 7 uses a diagonal of 1). In this family, incompatible tokens arise only **at non-mask positions under absorbing diffusion** (only `v = x_t` is compatible) and **for the mask token itself under absorbing diffusion** (clean data contains no mask). Under uniform diffusion with `α_t < 1`, every token is compatible. DLMKit's implementation follows these rules.

1. **Non-mask positions under absorbing diffusion are a deterministic branch that does not use the prediction.** The reverse step is `x_s = x_t`, the score and the DWDSE weight are not computed at that position (the weight is 0; section 6.2), and D3PM's KL is 0. For `α_t > 0` this is the same as the true posterior, as SUBS's carry-over, as `ancestral_step` (which does not change non-mask positions) and as `masked_nll` (which does not count non-mask positions), and it puts no constraint on the Parameterization. Under absorbing diffusion with `α_t = 0` (within the scope, only `t = 1` with `ε = 0`), a non-mask observation has probability 0 under the forward marginal, and the posterior is not defined. The carry-over for such an input is not a posterior but an extension this implementation chose. Note that `ancestral_step` draws tokens at every position and then discards the results at non-mask positions, so its use of random numbers is not the same as that of a branch that draws nothing at non-mask positions.
2. **Under absorbing diffusion, the prediction at mask positions is required to put probability 0 on the mask** (SUBS's zero masking satisfies this). It is not silently renormalised. Renormalising would turn the loss's value into a value for a different prediction, and the assumption of the identity of section 6.5 (`Σ_{v≠m} p(v) = 1`) would also be created inside the function rather than by the input. A prediction that does not satisfy it is rejected either by a declaration (a property the Parameterization provides) or by a check at the function's entry. The check has two parts: (a) at mask positions, `log_probs[..., m]` is exactly `−inf`; (b) each position's distribution contains no `NaN`, is normalised (`logsumexp` is 0 within rounding), and has at least one finite non-mask token. (a) alone misses inputs in which every non-mask token is `−inf`, so (b) is needed. For a normalised distribution the last condition of (b) holds automatically, but `NaN` and normalisation are checked separately. `subs_log_probs` fills the mask logit with `−inf` before `log_softmax`, so it returns exactly `−inf` as the log-probability of the mask at mask positions (`dlmkit.functional.masked.subs_log_probs`), and the library's own output passes this check. A finite log-probability whose `exp` merely underflows to 0 is not treated as probability 0 (section 8).
3. **Under uniform diffusion, the prediction only needs to be a distribution over the `V` tokens** (the plain `log_softmax` of `SoftmaxParameterization`). With the log-linear schedule `α_t < 1` for `t > 0`, so every token is compatible (including when `α_t = 0`).
4. What a generic `log_probs` Parameterization must satisfy: at each position, a normalised distribution over the `V` states (within floating-point rounding). If it is used for absorbing diffusion, rule 2 above in addition. Under these rules, that (A) sums to 1 and that the score's diagonal is `Σ_v p(v)` are guaranteed within rounding. The treatment of rounding is in section 8.

### 3.7 The plug-in reading of UDLM and Duo

UDLM (UDLM equation (15)) and Duo (Duo equation (5), the same formula) build the reverse step of uniform diffusion by substituting the network's output `x_θ`, a distribution over the `V` tokens, for the clean data in the posterior: `p_θ(x_s | x_t) = q(x_s | x_t, x_0 = x_θ)`. UDLM writes it as

```text
p_θ(x_s | x_t = j) = [V α_t e_j ⊙ x_θ + (α_{t|s} − α_t) e_j + (α_s − α_t) x_θ + (α_s − α_t)(1 − α_s)/(V α_s) 1] / (V α_t x_θ(j) + 1 − α_t)
```

with `α_{t|s} = α_t/α_s` (UDLM equation (15); equation (14) is the same with the one-hot `x_0` in place of `x_θ`). This is (B) of section 3.4 with `p = x_θ`.

**The reweighted prediction** (derived; tested in `tests/functional/test_uniform_plug_in.py`). By the relation of section 3.4, (B) with `x_θ` is (A) with

```text
p^B(v) = x_θ(v) q(x_t = j | x_0 = v) / Σ_u x_θ(u) q(x_t = j | x_0 = u),        q(j | v) = α_t δ(j, v) + (1 − α_t)/V
```

`dlmkit.functional.uniform.plug_in_log_probs` computes `log p^B` (in the log domain, so a finite log-probability whose `exp` underflows keeps a finite result), and `reverse_log_probs` of it is UDLM's equation (15). The test compares the two with equation (15) evaluated at 60 digits, on random predictions with entries far below the smallest float64, with `x_t` at the prediction's argmax and away from it, and at `α_t = 0`, `α_t` near 0 and near 1 and `α_s = 1`. Without the reweighting, (A) of the raw `x_θ` is a different step (the test's negative control).

- At `α_t = 0` the reweighting is constant and `p^B = x_θ`. The tokens other than `x_t` keep at most `(1 − α_t)/(V α_t x_θ(x_t))` (derived), so `p^B` concentrates on `x_t` as `α_t → 1` when `(1 − α_t)/(α_t x_θ(x_t)) → 0`. This holds for a fixed prediction with `x_θ(x_t) > 0`, but positivity at each time is not enough for a prediction that changes with time: with `V = 2`, `α_t = 1 − t`, `x_t = 0` and `x_θ(0) = t²`, `p^B(0) = t(2 − t)/(t(2 − t) + 1 − t²) ≈ 2t → 0`, and the bound `(1 − α_t)/(V α_t x_θ(x_t)) = 1/(2t(1 − t))` does not tend to zero (derived). When `x_θ(x_t) = 0` nothing concentrates: every token with mass gets the same weight `(1 − α_t)/V`, so `p^B = x_θ` for every `α_t < 1` (derived; tested with `V = 2`, `x_t = 0`, `x_θ = (0, 1)`).
- **What `x_θ` estimates** (derived; tested by enumeration on two positions and three tokens with correlated data). Section 3.4 says that (B) is exact when the output is `∝ q(x_0^i = v | x_t)/q(x_t^i | v)`. That is the posterior of position `i` given the other positions, `q(x_0^i | x_t^{−i})`: by the forward process's independence over positions, `q(x_0^i = v | x_t) ∝ q(x_0^i = v | x_t^{−i}) q(x_t^i | v)`. So the plug-in reading asks the network for `q(x_0^i | x_t^{−i})`, and `p^B` of it is `q(x_0^i | x_t)`, the target of (A). The map from `x_θ` to `p^B` is one to one for `α_t > 0` (derived: `x_θ ∝ p^B / q(x_t | ·)`), so the two readings describe the same family of reverse steps; they differ in what the network's output means.
- A model trained with the plug-in reading and sampled with (A) of its raw output, or the reverse, is sampled from a different step than the one it was trained for.

**As a component.** `PlugInParameterization` reads the network's output as `x_θ` (its softmax over the `V` tokens) and provides `log_probs = log p^B` (from `plug_in_log_probs`; not the network's softmax), `log_score` (from `plug_in_log_score`, section 6.12) and `logits` (the output as given). The components that read `log_probs` then follow (B): each step of `InterpolatingAncestralSampler` draws from UDLM equation (15) of the network's softmax (tested in float32 on a tiny model against equation (15) written in float64, every step of a four-step grid), and the discrete-time bound of section 5.5 is that of the chain of (B): its prior term, the KL of UDLM equation (14) to equation (15) at each step but the last and `−log` of equation (15) at `x_0` for the last step (tested in float32 on a tiny model against these written in float64, at the states the estimator drew; the chain of (A) of the raw softmax is the negative control). It is for uniform diffusion only: with an absorbing process, whose `q(x_t | v)` is not the uniform marginal above, the model is refused when it is assembled, when a sampler starts and when a prediction is made; the first two refusals apply to its subclasses too.

**The publishers' code** (read, not run by DLMKit's tests; not copied): `kuleshov-group/discrete-diffusion-guidance` at commit `edb0f8c28b7caeb4ea7a06a2fee8d74ab6da1661` and `s-sahoo/duo` at commit `9604c0bbf4be87d2700f5165df973f4f987e7aca` (branch `ch-1`) compute the reverse step in the form of UDLM equation (15) from the softmax of the network's output over all the `V` tokens. Read in the code at the same revisions, and not stated in this form in the papers: the schedule is log-linear with `ε = 10⁻³`; the network is conditioned on `−log α_t`; the sampling grid runs from `t = 1` to `t = 10⁻⁵`; UDLM's sampler stops at `t = 10⁻⁵` without a further step; Duo's sampler makes one more call at `t = 10⁻⁵` and either draws from `p^B` there or takes the argmax of `x_θ` (its "Greedy-Tail", Duo section 3.3).

**The end of the chain** (since 0.3.0). `InterpolatingAncestralSampler`'s option `final_step` chooses how the chain of (A) ends, with `T` grid steps and the grid's last time `t_end`. `"to_zero"` (the default, as before) makes the last grid step go to `s = 0`, so `t_end` is not used; `T` calls. `"stop"` (UDLM's form) ends at `t_end > 0` and returns that state, which is the sampler's chain state at `t_end`, not at 0. It is not claimed to follow the forward process's marginal at `t_end`: the chain starts from `process.sample_prior`, which need not be that marginal at `t = 1` when `α(1) > 0`, and draws the positions of a step independently. A small `t_end` alone does not say how close the output is to the data for a given model; `T` calls. `"denoise"` (Duo's ancestral form) calls the model once more at `t_end > 0`, on the state there, and draws one step of (A) from `t_end` to `s = 0`. As `α_0 = 1`, `q(x_0 = k | x_t, x_0 = v) = δ(k, v)` wherever `v` is compatible with `x_t`, so the step draws `k` with probability `p(k)` over the compatible tokens: under uniform diffusion every token is compatible and the step is a draw from the prediction at every position (`p^B` with this parameterization); under absorbing diffusion a masked position is drawn from the prediction, and at an unmasked position only its own token is compatible, so it is carried over; `T + 1` calls. `"greedy"` (Duo's Greedy-Tail) calls the model once more at `t_end` and returns, at every position, the token with the largest `logits` (the lowest id among ties), that is the argmax of `x_θ`; `T + 1` calls. Under absorbing diffusion `"stop"` (which may leave masks) and `"greedy"` (which may choose the mask) are refused when sampling starts. Tested on tiny models (`tests/samplers/test_interpolating_options.py`): the calls and their times for each value; each step under uniform diffusion against equation (15) written in float64 (`"to_zero"`, `"stop"` and `"denoise"`); the step of `"denoise"` under absorbing diffusion against the posterior at `s = 0`; `"greedy"` against the argmax of the last call's logits. Only `"to_zero"` is the chain of section 5.5. The option `sampling_dtype` (`"float32"` or `"float64"`) computes each step and its draw in that dtype ([Samplers](concepts/samplers.md#built-in-samplers)). How close `"denoise"` and `"to_zero"` are for a small `t_end` is not measured.

## 4. Schedule correspondence

| Schedule | The paper's formula | `α_t` in this document | `α_0` | `α_1` | Code |
|---|---|---|---|---|---|
| log-linear | SEDD Appendix C.1, MDLM Appendix E.1 equation (92) `σ(t) = −log(1 − t)`, Ou Appendix D.4 | `α_t = 1 − (1 − ε) t`, `0 ≤ ε < 1` | 1 | `ε` | `LogLinearInterpolatingSchedule(eps=ε)` |
| D3PM absorbing | `β_t = 1/(T − t + 1)` (D3PM Appendices A.3, A.6, A.7) | `α_{t_i} = 1 − i/T` | 1 | 0 | `LogLinearInterpolatingSchedule(eps=0)` used at `t_i = i/T` |
| geometric | SEDD section 5.1, Appendix C.1 `σ̄(t) = σ_min^{1−t} σ_max^t`, `σ_min = 10⁻⁵`, `σ_max = 20` | `α_t = exp(−σ_min^{1−t} σ_max^t)` | `e^{−10⁻⁵} < 1` | `e^{−20}` | None |
| D3PM uniform cosine | D3PM Appendix B.2 equation (18) | Not verified (note below) | Not verified | Not verified | None |
| MD4's text8 | MD4 Appendix J.1 `α_t = (1 − 2ε)(1 − t) + ε`, `ε = 10⁻⁴` | The same | `1 − ε` | `ε` | None |

Within the scope are only log-linear and the D3PM absorbing row, which restricts its `ε = 0` case to a grid. The rows with `α_0 < 1` (geometric as printed, MD4) are out of scope (section 11), and are kept as a record of the sources. Rewriting geometric so that it starts from `σ̄(0) = 0` (for example as `σ̄(t) − σ_min`) gives a schedule different from the formula cited.

Notes:

- **log-linear**: SEDD Appendix C.1 prints the formula as `σ̄(t) = −log(1 − (1 − ϵt))` (the same in the HTML and the PDF). Literally this is `−log(ϵt)`, which decreases in `t`, so it is a typo. From section 5.1's "the number of tokens changed at total noise `σ̄(t)` is about `td`" and MDLM equation (92) (the form with `ε = 0`), it is read as `σ̄(t) = −log(1 − (1 − ε)t)`, that is, `α_t = 1 − (1 − ε)t`. In Ou Appendix D.4's `σ̄(t) = 1 − log(1 − (1 − ϵ)t)`, the leading `1 −` is also considered a typo (it would make `α_0 = e^{−1}`). SEDD says `ε` is "usually `10⁻³` or `10⁻⁴`".
- **D3PM absorbing**: D3PM Appendix A.7 shows that for absorbing diffusion the mutual-information schedule coincides with `(T − t + 1)⁻¹`, and that the masking probability becomes `m_t = t/T`. `α_{t_i} = ∏_{j ≤ i} (1 − 1/(T − j + 1)) = ∏_{j ≤ i} (T − j)/(T − j + 1) = (T − i)/T` (derived; in check 6 of Appendix A, the difference for `T = 1000` is `6.1e-16`). D3PM's absorbing model on text8 was trained with the mutual-information schedule (section 5.1), so it is this schedule. `α_T = 0`, so the prior term (D3PM's `L_T`, this document's `L_prior`) is 0 (D3PM Appendix A.3). Appendix A.3 also has the formula `1 − ∏_{i=0}^{t}(1 − β_i) = (t − 1)/T`, but `q(x_{t−1} = x_0 | x_t = m, x_0) = 1/t` in the same paragraph is the value that holds when `m_t = t/T`, and `(t − 1)/T` is taken to be a miswriting of `m_{t−1}`.
- **geometric**: SEDD tried two schedules, and says log-linear helped the perplexity of SEDD Absorb (section 5.1). Which one each reported model (including SEDD Uniform on text8) used is not stated. "Geometric was used for uniform" is not verified.
- **D3PM uniform cosine**: equation (18) is printed as `f(t) = cos((t/T + s)/(1 + s) + π/2)`, `β(t) = 1 − f(t+1)/f(t)`. `cos(x + π/2) = −sin x`, and this form does not match the cosine form of Hoogeboom et al. (not verified; that paper was not opened), and the value of `s` is not given. The exact form is left as not verified. DLMKit does not aim to reproduce D3PM uniform.

### 4.1 Conditioning on the total noise

The network can also be conditioned on the total noise `σ̄(t) = −log α_t` instead of the time `t` (`DiffusionState.total_noise`). SEDD passes `σ̄` to the network in its reference implementation (in the reference, `LogLinearNoise.total_noise` of `noise_lib.py` is `−log1p(−(1 − ε)t)`, and `losses.py` passes that value to the model; only read).

- **Computation** (derived): `σ̄ = −log α_t = −log(1 − (1 − α_t)) = −log1p(−(1 − α_t))`. The pure function `total_noise(one_minus_alpha)` computes it in this form, and does not make `α_t` by subtraction. `log1p` keeps the relative precision of `x` for small `x`, so as `t → 0` the relative precision of `σ̄ ≈ 1 − α_t` remains (making `α_t` first and then taking `−log` gives 0 when `1 − α_t` is smaller than `2⁻⁵⁴`, and loses relative precision even when it is larger). For log-linear `1 − α_t = (1 − ε)t`, so this is the same value as the reference's `−log1p(−(1 − ε)t)`.
- **Properties** (derived): `σ̄` is strictly increasing in `1 − α_t`, 0 at `t = 0` and `+∞` at `α_t = 0` (`t = 1` with `ε = 0`). For log-linear it lies in `[0, −log ε]`; with `ε = 10⁻³` it is about 6.908 at `t = 1`. Its scale differs from the range `[0, 1]` of `t`.
- **Rounding** (derived): a relative error `u` in the input `1 − α_t` moves `σ̄` by at most `u (1 − α_t)/α_t` (`d σ̄ / d(1 − α) = 1/α`). The error grows where `t` is close to 1 and `α_t` is small. `tests/functional/test_total_noise.py` compares with `−log α_t` computed with `decimal` (50 digits), within this estimate plus a rounding term.
- **Passing it on**: to a network conditioned on the total noise, the state's time is made float64, the value is computed from `one_minus_alpha` in float64 with autocast disabled, and the value rounded to float32 is put in `DiffusionState.total_noise` (`[B]`) and passed. The parameterization receives the original state.
- **The ends of the schedule**: a model conditioned on the total noise requires at construction that the value computed at `t = 1` be finite in float64, and that its rounding to float32 be finite too. This rejects `ε = 0`, and small `ε` (such as `10⁻²⁰`) for which `1 − α_1` rounds to 1. For float64 inputs in `[0, 1)`, `σ̄` is smaller than about 37, and for any finite input `|σ̄|` is smaller than about 745, so a value finite in float64 is also finite in float32. The float32 condition is there to check the value actually passed, as it is.
- **Not verified**: this document makes no claim about whether conditioning on `t` or on `σ̄` is better.

## 5. D3PM's discrete-time bound

### 5.1 Terms

D3PM equation (1) is written in the notation `t_i = i/T`. With the log-linear schedule `α_{t_0} = α_0 = 1`, which matches `Q̄_0 = I` of D3PM's chain (the state at time 0 is the clean data). `α_0 < 1` is out of scope (section 11).

```text
L_vb = E_{q(x_0)} [ KL(q(x_{t_T} | x_0) ‖ p(x_{t_T}))                                   ← L_prior (prior)
                  + Σ_{i=2}^{T} E_{q(x_{t_i} | x_0)} KL(q(x_{t_{i−1}} | x_{t_i}, x_0) ‖ p(x_{t_{i−1}} | x_{t_i}))   ← ℓ_i
                  − E_{q(x_{t_1} | x_0)} log p(x_0 | x_{t_1}) ]                             ← ℓ_1 (reconstruction)
L_diff = Σ_{i=1}^{T} ℓ_i,      L_vb = L_prior + L_diff
```

The D3PM paper writes the prior term as `L_T` and each step's term as `L_{t−1}`. This document writes `L_prior` and `ℓ_i`, to avoid confusion with `T`. `x_{t_T} = x_1`. For sequences, `q` and `p` factorise over positions, so the KL and `log p` are sums over positions (D3PM section 3).

- **The KL terms**: `q(x_s | x_t, x_0)` is (P), and `p(x_s | x_t)` is (A) of section 3.4 (following the rules of section 3.6). Compute `Σ_k q_k (log q_k − log p_k)` on `[B, L, V]`, taking terms with `q_k = 0` as 0. D3PM's last step (`α_{t_T} = 0`, `α_{t_{T−1}} > 0`) can also be computed as it is with (T) and (P) (`α_{t|s} = 0`).
  - Under absorbing diffusion with a prediction whose mask probability is 0, the KL at a position with `x_t = m` becomes `(α_s − α_t)/(1 − α_t) · (−log p(x_0))`, and the KL at a position with `x_t ≠ m` becomes 0. Sources: D3PM Appendix A.3 (general `β_t`, up to constants), MDLM equation (10), MD4 Appendix D, equation (19) and after (equal without constants). MD4 and MDLM use SUBS for `p` (the mean parameterization of MD4 equation (3)).
- **The reconstruction term `ℓ_1`**: with (A) and `α_0 = 1`, `q(x_0 | x_{t_1}, x_0 = v) = δ_v`, so `p(x_0 | x_{t_1})` is the prediction `p(x_0)` itself, and `ℓ_1` is the prediction's cross-entropy (derived).
- **The prior term `L_prior`**: per position, `KL(α_1 e_{x_0} + (1 − α_1) π ‖ π)`.
  - Under absorbing diffusion with `α_1 = 0` (D3PM's schedule, `LogLinearInterpolatingSchedule(eps=0)`), it is 0. With `α_1 = ε > 0` and the prior `e_m`, the paths on which `x_0` remains have probability 0 under the prior, so it is infinite (MD4 Appendix E). MD4 Appendix E and SEDD Appendix C.1 make it finite by leaking the prior slightly to non-mask tokens. With MD4 Appendix E's `p(x_1) = (α_1/K) Σ_{j≠m} δ_j + (1 − α_1) δ_m` (`K` is the number of non-mask tokens, which MD4 writes `m`; here `m` stays the mask token), `KL = α_1 log K` (derived). This is a statement about the variational distribution `q`; with the forward process conditioned on the all-mask end as the variational distribution, the prior term of the all-mask prior is 0 (section 6.9).
  - Under uniform diffusion it is finite: `(α_1 + (1 − α_1)/V) log(V α_1 + 1 − α_1) + (V − 1)(1 − α_1)/V · log(1 − α_1)` (derived; 0 at `α_1 = 0`).

### 5.2 Monte Carlo estimation and the auxiliary term

The estimator that draws one `t` (derived): draw `i` uniformly from `{1, …, T}`; then

```text
L̂ = L_prior + T · ℓ_i(x_{t_i}),    x_{t_i} drawn once from (M)
```

is an unbiased estimator of `L_vb`. `L_prior` can be computed analytically, so it is not drawn. The estimator is unbiased, so its expectation is an upper bound, but **an individual value `L̂` is not necessarily at least the negative log-likelihood** (the same holds for batch means). D3PM section 2 only says "draw times at random and optimise each `L_{t−1}` separately", and does not mention the factor `T`.

The auxiliary term (D3PM equation (5)):

```text
L_λ = L_vb + λ E_{q(x_0)} E_{q(x_t | x_0)} [ −log p(x_0 | x_t) ]      (p is the prediction, D3PM's p̃_θ)
```

- `−log p(x_0 | x_t)` is a sum over positions. With SUBS the terms at non-mask positions are 0; under uniform diffusion every position counts.
- The distribution of `t` in equation (5) is not given (not verified). `L_vb` is a sum over all the steps, while the auxiliary term is written as an expectation, so the literal reading of equation (5) is to add `λ · (−log p(x_0 | x_{t_i}))`, without the factor `T`, to `L̂` above, with the same `i`. Write the distribution of `t` and the convention for `λ` in the docstring of `D3PMObjective`.
- `λ`: on text8, `λ = 0.01` worked well for D3PM absorbing, and `L_vb` (`λ = 0`) for D3PM uniform (D3PM section 5.1, Table 1, Table 5; in Table 5, uniform's `L_{λ=0.01}` is `≤ 1.91` and its `L_vb` is `≤ 1.61`).

The metric `nll_bound` is the estimate of `L_vb` (without the auxiliary term).

### 5.3 Discrete times and continuous schedules

- Training: `t_i = i/T`, `α_{t_i} = schedule.alpha(i/T)`. To get the same process as D3PM, use `LogLinearInterpolatingSchedule(eps=0)` (`α_0 = 1`, `α_1 = 0`). With the default schedule, `eps = 1e-3`, `α_1 = 10⁻³`, and the treatment of the prior term in section 5.1 is needed.
- Inference: the time sequence `1, (T−1)/T, …, 1/T, 0` (`LinearTimeGrid(T, t_end=0)`).
- The limit `T → ∞`: under absorbing diffusion with SUBS predictions, `L_diff` converges to MDLM's continuous-time bound `∫_0^1 −α'_t/(1 − α_t) · E[Σ_{masked} −log p(x_0)] dt` (MDLM equation (12) and Appendix B.2, MD4 equation (4)). For a general family with the reverse process (A), one step of (A) becomes `Δt · σ(t) π_x · s_y + o(Δt)` for `y ≠ x` (derived; `s_y` is the derived score of section 6.4), which is exactly the reverse-process rate of Campbell equation (13). Proof 2 of Campbell Proposition 2 shows that the limit of `L_DT` as `Δt → 0` is `L_CT`.
- This limit is not shown in this document as a general theorem (first-order agreement of the transition probabilities alone does not justify exchanging the sum of the KLs with the limit).
  - **Absorbing**: if the end terms are aligned (both with `α_0 = 1`, and the same prior term `L_prior` either included in both or excluded from both), the prediction is a fixed function of time, `p(· | x_t, t)`, and the prediction's mask probability is 0, then `L_diff` is a right-endpoint Riemann–Stieltjes sum of `g` of section 5.4. For log-linear, `d(−α_t) = (1 − ε) dt` and the grid is evenly spaced, so this is the ordinary right-endpoint Riemann sum `((1 − ε)/T) Σ_i g(i/T)` of `(1 − ε) ∫_0^1 g(t) dt`. Convergence is a claim conditional on `g`. A sufficient condition is that `g` is Riemann integrable on `[0, 1]` (bounded, and continuous almost everywhere), as when, for example, the prediction is continuous in time and the probability it puts on the true token is bounded below by a positive constant. That the integrand is integrable is not enough (for an integrable `g` with a narrow spike of height `n²` at `t = 1/n`, the right-endpoint sum with `T = n` contains a term of size `n`).
  - **Uniform**: that the sum of the KLs converges to the DWDSE integral of section 6 does not follow from the conditions above. Separate estimates at the ends (the ratio diverges as `α → 1`, and `σ` as `α → 0`) and a bound by a dominating function to exchange the sum and the limit are needed, and this document does not show them. Convergence for uniform diffusion is a claim conditional on such additional estimates holding.
  - If a test of the convergence is written, use a concrete, smooth example (for example a small vocabulary and length, with the true posterior or a fixed prediction that is smooth in time), compute separately the continuous-time objective to compare with (with the same end terms), and look at the difference as `T` grows. For neither absorbing nor uniform diffusion assume the conditions above as a general theorem.
- **Do not write a test that compares D3PM's value on a finite grid with `diffusion_loss` of `MDLMObjective`.** `diffusion_loss` is the mean of the integrand drawn over `t ∈ [10⁻³, 1]`, and does not include the prior term (sections 8, 10). D3PM's `L_vb` includes the end terms and does not truncate time. Even as `T → ∞`, the two do not converge to the same quantity. To check the limit, compare with a continuous-time value with the assumptions above aligned (the integral over the whole of `[0, 1]`, obtained by numerical integration or similar, plus the same end terms).

### 5.4 Is the discrete-time bound larger than the continuous-time bound?

For an arbitrary prediction, this cannot be said in general.

- Campbell does not make this claim. In Campbell Table 1 (CIFAR-10), the discrete-time ELBO of D3PM Gauss (`−3.44` bits/dim) is higher (better) than that of continuous-time τLDR (`−3.59`), but this compares separately trained models.
- MD4 section 3 says, for absorbing diffusion, that "`L_T` (in MD4's notation, the sum of the diffusion terms; this document's `L_diff`) is a Riemann sum and is lower-bounded by the continuous integral" and that "as `T → ∞` one obtains an ELBO tighter than for any finite `T`". Appendix D only computes the limit; there is no proof of the inequality.
- Derivation: under absorbing diffusion, with the end terms aligned, the same prediction function (section 5.3) and the prediction's mask probability 0, using `g(t) = E[Σ_{masked} −log p(x_0)] / (1 − α_t)` (dividing by `1 − α_t`, the probability that each position is masked, makes it the sum over positions of each position's "conditional expected NLL given that it is masked"), `L_diff` can be written `Σ_i (α_{t_{i−1}} − α_{t_i}) g(t_i)` and the continuous bound `∫ g(t) d(−α_t)`. This is a Riemann–Stieltjes sum with right-endpoint values, so if `g` is non-decreasing in `t` the discrete one is larger, and if `g` decreases somewhere it can be smaller. Example: for a model that does not look at the context and predicts closer to the data frequencies the larger `t` is (`g` decreases), the discrete sum falls below the integral.
- `g` can be said to be non-decreasing **when the prediction equals the true posterior**. Then `g(t)` is the sum over positions of each position's "conditional entropy of the clean token given `x_t`, when that position is masked" (the division by `1 − α_t` is already done in the definition above; it is not divided again here). With independent masking per position, a state at larger `t` is a further masking of a state at smaller `t` (a Markov chain), so by the data processing inequality it is non-decreasing in `t` (derived). Being close to the true posterior does not guarantee that a trained model's `g` is monotone.
- Also, the two bounds are **not bounds on the same quantity**. The discrete-time bound is an upper bound on `−log p` of the generative model defined by `T`-step ancestral sampling, and the continuous-time bound is an upper bound on `−log p` of the generative model defined by the reverse CTMC with rates `σ(t) π_x s_y` (Campbell equation (7) and Proposition 2, SEDD Theorem 3.6). Even when they are built from the same network, the generative models are different.
- An example in the tests (`tests/evaluation/test_discrete_time_likelihood.py`; two positions, three clean tokens, a prediction that reads the time and the other position, absorbing diffusion): for `x_0 = (0, 1)` the discrete bounds at `T = 16, 32, 64` are `2.0211`, `2.0274`, `2.0306`, below the continuous bound `2.0339`; for `x_0 = (2, 2)` they are `2.2538`, `2.2111`, `2.1898`, above the continuous bound `2.1687`. In both cases the difference halves with each doubling of `T`.

### 5.5 The bound of a sampler's chain

(Derived. Checked by exact enumeration in `tests/evaluation/test_discrete_time_likelihood.py`.) This is the quantity that `discrete_time_nelbo` and the task `DiscreteTimeLikelihoodBound` estimate ([Likelihood bound](concepts/evaluation/likelihood-bound.md#the-discrete-time-bound-of-a-samplers-chain)).

**The chain.** `InterpolatingAncestralSampler` with `final_step="to_zero"` (the default; the other values of section 3.7 draw other chains, for which this bound is not derived) and a grid `1 = g_0 > g_1 > … > g_T` (the last may be 0) defines the chain on the times `t_T = 1 > t_{T−1} > … > t_1 > t_0 = 0`, with `t_j = g_{T−j}` for `j ≥ 1`: the grid's last time is replaced by 0. The chain draws `x_{t_T}` from the prior `π^L` (all masks, or uniform tokens), and at each step from `t = t_j` to `s = t_{j−1}` draws every position independently from the posterior mixture (A) of section 3.4, `p(x_s = k | x_t) = Σ_v p(v | x_t, t) q(x_s = k | x_t, x_0 = v)`, with the prediction read at the state and the grid time `t`. The last step goes to `s = 0`, where (A) is the prediction itself. With a context (a prompt; absorbing diffusion only), the context positions are fixed in every state and the chain gives `p(targets | context)`.

**The bound.** For a variational process `q̂` with the same independent, Markov structure (Jensen's inequality on the path, as in section 5.1),

```text
−log p(x_0) ≤ KL(q̂(x_{t_T} | x_0) ‖ π^L)                                                        ← prior
            + Σ_{j=2}^{T} E_{q̂(x_{t_j} | x_0)} KL(q̂(x_{t_{j−1}} | x_{t_j}, x_0) ‖ p(x_{t_{j−1}} | x_{t_j}))  ← diffusion
            − E_{q̂(x_{t_1} | x_0)} log p(x_0 | x_{t_1})                                                ← reconstruction
```

each KL and `log p` a sum over the target positions, since `q̂` and `p` factorise over positions given the current state. This is `L_vb` of section 5.1 on the chain's grid.

- **Uniform diffusion**: `q̂ = q`, the forward process. The prior term is the closed form of section 5.1, `(α_1 + (1 − α_1)/V) log(V α_1 + 1 − α_1) + (V − 1)(1 − α_1)/V · log(1 − α_1)` per position: 0 with `ε = 0` and positive with `ε > 0` (the chain starts from `π^L`, while `q(x_1 | x_0)` keeps `x_0` with probability `α_1`). It is part of the bound and is not dropped.
- **Absorbing diffusion**: `q̂ = q̃`, the forward process conditioned on every target position masked at `t = 1` (section 6.9), whose marginal at `t = 1` is the chain's all-mask start: the prior term is 0 for every `ε` in `[0, 1)`. The posterior of `q̃` unmasks with `(α̃_s − α̃_t)/(1 − α̃_t) = (α_s − α_t)/(1 − α_t)`, the posterior of `q`, so the step KLs are those of `q` with `x_t` drawn from `q̃`. With `ε = 0`, `q̃ = q`.
- **One step** (`T = 1`): there is no diffusion term. Under absorbing diffusion `x_{t_1} = m^L` under `q̃`, so the bound is `−log p(x_0 | m^L, t = 1)`, the chain's negative log-likelihood itself. Under uniform diffusion it is above the likelihood in general.
- **What it bounds**: the chain with the exact transition probabilities (A), with the prediction normalised exactly. The implementation of the sampler draws its categoricals from float32 probabilities, which differ from these by rounding; the bound is not claimed for the distribution of that finite-precision implementation. It is not a bound for another sampler (`MaskedAncestralSampler` with an `argmax` final step or with `top_p < 1`, `ConfidenceUnmaskingSampler`), for another grid, or for the continuous-time limit (section 5.4).
- **Dependence on `T`** (uniform diffusion): for a prediction that does not concentrate on `x_t` as `t → 0`, the diffusion term grows with `T` while the chain's likelihood barely moves. In the tests' example (two positions, three tokens, `ε = 0`, `x_0 = (0, 1)`), the diffusion term is `1.030`, `2.481` and `4.004` at `T = 4, 16, 64`, while the chain's negative log-likelihood is `1.910`, `1.982` and `2.041`. Values of the bound at different `T` or grids are bounds on different models; compare them only at the same grid. Section 6.10 gives the continuous-time counterpart.
- **D3PM's `nll_bound`** (section 5.2) is a one-step-per-sequence estimate of this bound on the grid `i/T`, for the same model: with `LinearTimeGrid(T, t_end=0)` the two agree in expectation (tested for `T` a power of two, where the two grids are the same numbers). The loss with `λ > 0` adds the auxiliary term and is not this bound.

## 6. The score entropy loss

### 6.1 Definitions

- **concrete score**: `p_t(y)/p_t(x)` arranged over `y ≠ x` (SEDD section 2.1, the paragraph below equation (3); Meng et al. 2022). For sequences, only the ratios for `y` that differ in one position (Hamming distance 1) are used (SEDD equations (11), (12)).
- **`K`**: `K(a) = a(log a − 1) = a log a − a`. `K(0) = 0` (SEDD Definition 3.1, below Ou equation (2.10)).
- **score entropy** (SEDD Definition 3.1, equation (5)): `E_{x∼p} Σ_{y≠x} w_{xy} (s(x)_y − (p(y)/p(x)) log s(x)_y + K(p(y)/p(x)))`. Writing the ratio as `r = p(y)/p(x)`, each term with `r > 0` is `s − r log s + K(r) = r (s/r − 1 − log(s/r)) = r · D_{−log}(s, r)`, `r` times the Bregman divergence of `−log` (a note in SEDD section 3 says it is based on a Bregman divergence). So it is non-negative, and 0 at `s = r` (SEDD Proposition 3.2).
- **denoising score entropy** (SEDD Theorem 3.4, equation (7)): the ratio `p(y)/p(x)` replaced by `p(y | x_0)/p(x | x_0)`. Equal to (5) up to a constant independent of `θ`.
- **diffusion weighted denoising score entropy, DWDSE** (SEDD Theorem 3.6, equations (9), (10)):

```text
−log p_0^θ(x_0) ≤ L_DWDSE(x_0) + KL(p_{T|0}(· | x_0) ‖ p_base)
L_DWDSE(x_0) = ∫_0^T E_{x_t ∼ p_{t|0}(· | x_0)} Σ_{y ≠ x_t} Q_t(x_t, y) ( s_θ(x_t, t)_y − r_y log s_θ(x_t, t)_y + K(r_y) ) dt,
r_y = p_{t|0}(y | x_0) / p_{t|0}(x_t | x_0)
```

In this document `T = 1`. The second term on the right-hand side is the prior term, the same as `L_prior` of section 5.1.

### 6.2 The direction of the weight

SEDD's `Q_t(y, x)` is the rate of `x → y` (equation (2): `p(x_{t+Δt} = y | x_t = x) = δ_{xy} + Q_t(y, x) Δt`). So the weight `Q_t(x_t, y)` of equation (10) is **the forward rate from `y` to `x_t`**. Ou equation (2.10) writes the same quantity in the row convention as `Q_t(x̂_t, x_t)` (the rate of `x̂_t → x_t`). The reverse-process rate is `Q̄_t(y, x) = (p_t(y)/p_t(x)) Q_t(x, y)`, that is, "the reverse rate of `x → y` = the forward rate of `y → x` × the score" (SEDD equation (3), Definition 3.5, Ou equation (2.9)).

In the family of section 2.2, this weight is `σ(t) π_{x_t}`, independent of `y`.

- Absorbing: `σ(t)` at positions with `x_t = m`, 0 at positions with `x_t ≠ m`.
- Uniform: `σ(t)/V`. With SEDD's unscaled `Q^uniform`, the weight is `σ_S(t)` and `α_t = e^{−V σ̄_S}`, so `σ = V σ_S`, and the value is the same (derived). The loss is the same on either scale.

Note: Algorithm 1 in SEDD Appendix B writes the loss as `σ(t) Σ_i Σ_y (1 − δ_{x_t^i}(y))(s_{i,y} − r log s_{i,y})`, omitting the coefficient `Q^tok(x_t^i, y)` and `K`. `K` is a constant and does not affect optimisation, but omitting `Q^tok` under absorbing diffusion would also count non-mask positions, whose weight should be 0. This document follows equation (10) of Theorem 3.6.

### 6.3 The per-position loss in the family

```text
ℓ_SE(t, x_t, x_0, s) = σ(t) π_{x_t} Σ_{y ≠ x_t} [ s_y − r_y log s_y + K(r_y) ],    r_y = q(y | x_0) / q(x_t | x_0)
```

`q` is (M) at time `t`. The bracket equals `r_y φ(s_y / r_y)` with `φ(u) = u − 1 − log u ≥ 0` when `r_y > 0`, and `s_y` when `r_y = 0` (derived). The loss of a sequence is the sum over positions, and the integral is estimated by a one-point estimate at `t ∼ U(0, 1)` (SEDD Algorithm 1). This integral alone is not an upper bound on the negative log-likelihood. It becomes one when the prior term `KL(p_{1|0} ‖ p_base)` of section 6.1 is added and the ends are handled with the log-linear schedule (`α_0 = 1`); then the expectation of the estimator is an upper bound. An individual estimate is not necessarily at least the negative log-likelihood. The identity that the full bound satisfies when the prediction is the true posterior, and its test, are in section 6.7.

### 6.4 The score derived from x0 predictions

An identity (derived; Campbell equations (12), (13) and Proposition 3 show the same form for the reverse-process rate):

```text
p_t(y) / p_t(x) = Σ_v q(x_0^i = v | x) · q(y^i | v) / q(x^i | v)          (S)
```

Here `x` and `y` are sequences that differ only at position `i`, and `q(x_0^i = v | x)` is the true posterior of position `i` given the sequence `x`.

Derivation: divide `p_t(y) = Σ_{x_0} p_0(x_0) q(y^i | x_0^i) Π_{j≠i} q(x^j | x_0^j)` by `p_t(x) = Σ_{x_0} p_0(x_0) Π_j q(x^j | x_0^j)`. A term with `q(x^i | x_0^i) > 0` becomes the product of `p_0(x_0) Π_j q(x^j | x_0^j) / p_t(x) = q(x_0 | x)` and `q(y^i | x_0^i)/q(x^i | x_0^i)`. A term with `q(x^i | x_0^i) = 0` is 0 in the denominator, but not necessarily 0 in the numerator.

Assumptions for it to hold:

1. The forward process is independent per position given `x_0` (SEDD equation (13), Campbell Proposition 3).
2. **The support condition**: for every `v` with `q(y^i | v) > 0`, `q(x^i | v) > 0`. If this fails, (S) drops terms of the numerator and is wrong.
   - Under uniform diffusion with `α_t < 1`, `q` is positive everywhere, so it always holds.
   - Under absorbing diffusion it holds for every `y` if `x^i = m` (`q(m | v) = 1 − α_t > 0`). It does not hold for `x^i ≠ m`. For example, with `y^i = m` the true ratio is `(1 − α_t)/(α_t q(x_0^i = x^i | other positions))`, but (S) gives `(1 − α_t)/α_t`. This ratio does not enter the loss, because its DWDSE weight is 0 (section 6.2). Ou section 3.1 (equation (3.1)) also says that the score at non-mask positions need not be modelled. Check 3 of Appendix A checked by enumeration only the pairs that satisfy the support condition (length 3, `K = 4`, `α_t = 0.3`; errors: uniform `4.4e-16`, absorbing `5.6e-17`).
3. The prediction `p` is used in place of `q(x_0^i | x)`. (S) is the true score only when `p` equals the true posterior. If the prediction puts probability on a `v` with `q(x^i | v) = 0`, the score with that term dropped has a diagonal `s_{x^i} = Σ_v p(v)` that is not 1. With the rules of section 3.6 (no score at non-mask positions under absorbing diffusion; absorbing predictions put probability 0 on the mask), DLMKit makes every `v` compatible at the positions where it computes the score. The derived score is non-negative, but not necessarily positive (the absorbing formula below).
4. `0 < α_t < 1` (`t > 0`). At `α_t = 1`, `q(x^i | v) = δ(x^i, v)`, so the support condition fails for every ratio with `y^i ≠ x^i`, and (S) cannot be used. The true ratio `p_t(y)/p_t(x)` itself is defined if `p_t(x) > 0` (it is a ratio of the data distribution), but it cannot be obtained from (S). The loss at `t = 0` is not computed (times are drawn from `t > 0`).

**Absorbing** (`x_t = m`, `y = v ≠ m`): `q(v | u) = α_t δ(v, u)`, `q(m | u) = 1 − α_t` (`u ≠ m`), and `q(v | m) = 0`, so

```text
s_v = a_t p(v),    a_t = α_t/(1 − α_t) = 1/(e^{σ̄(t)} − 1)
```

This is the same form as Ou Theorem 1 (the true score is `e^{−σ̄}/(1 − e^{−σ̄}) · p_0(x̂^i | x^UM)`). Even with `p(m) > 0`, the term `x_0 = m` vanishes because `q(v | m) = 0`, so this formula does not change (but the rules of section 3.6 reject `p(m) > 0`). `s_v` is 0 when the prediction's probability is truly 0 (`log_probs[..., v] == −inf`). If that happens at `v = x_0` and the forward rate (the weight) at that position is positive, then `r_v > 0` and the loss is `+∞`, the same as MDLM's `−log p(x_0) = +∞`. This is distinguished from the case where the `exp` of a finite `log_probs[..., v]` underflows to 0 in floating point. In the latter, the mathematical score is positive, and `−log p(x_0)` is finite. The implementation builds `log s_v = log a_t + log_probs[..., v]` in the `log` domain, and returns `+∞` only in the case of a true 0. **A position whose forward rate is 0 is defined to contribute 0 to the loss, whether it is masked or not** (`0 · ∞` is not computed). `+∞` arises only at positions with a positive rate, in the case of a truly zero probability. For a general schedule, the rate at a masked position can also be 0, at a time where `α'_t = 0` (section 11). For log-linear `α'_t = −(1 − ε) ≠ 0`, so the rate at a masked position with `t < 1` is always positive, and the rate is 0 only at non-mask positions under absorbing diffusion (the branch of section 3.6).

SEDD Appendix C.2's "for absorbing, it helps to scale by `e^{σ̄} − 1`" does not state the direction (whether to divide or multiply). Ou section 3.1 (equation (3.2)) says "the scaling trick divides the network's output", and sets `s_θ = s̃_θ/(e^{σ̄} − 1)`. The formula above agrees with the dividing direction. The treatment of this correction in a parameterization that has the network output the score is in section 6.8.

**Uniform** (`y ≠ x_t`; derived, and checked numerically in the second half of check 3 of Appendix A):

```text
s_y = 1 + (V α_t/(1 − α_t)) p(y) − (V α_t/(V α_t + 1 − α_t)) p(x_t)
r_y = (1 − α_t)/(V α_t + 1 − α_t)               (when x_t = x_0, for every y ≠ x_t)
r_{x_0} = (V α_t + 1 − α_t)/(1 − α_t),  r_y = 1 for the other y     (when x_t ≠ x_0)
```

If the prediction is a normalised distribution over the `V` tokens, `s_y ≥ (1 − α_t)/(V α_t + 1 − α_t) > 0` (from `p(x_t) ≤ 1` and `p(y) ≥ 0`), so `log s_y` is finite for `0 ≤ α_t < 1`.

### 6.5 The identity with the MDLM loss under absorbing diffusion

**Proposition** (derived): under absorbing diffusion (`π = e_m`), with `0 < α_t < 1` and a prediction `p` that puts probability 0 on the mask (`Σ_{v≠m} p(v) = 1`), at every position

```text
ℓ_SE(t, x_t, x_0, s(p)) = −α'_t/(1 − α_t) · (−log p(x_0))   (x_t = m)
ℓ_SE(t, x_t, x_0, s(p)) = 0                                  (x_t ≠ m)
```

holds. `s(p)` is the derived score of section 6.4, and the weight has the direction of section 6.2 (the forward rate `y → x_t`).

Proof: for `x_t ≠ m`, the weight `σ(t) π_{x_t}` is 0. For `x_t = m`, `y` ranges over the non-mask tokens `v`, with `r_v = a_t δ(v, x_0)` and `s_v = a_t p(v)`. So

```text
σ Σ_v [ s_v − r_v log s_v + K(r_v) ]
 = σ [ a_t Σ_v p(v) − a_t log(a_t p(x_0)) + a_t log a_t − a_t ]
 = σ a_t (−log p(x_0)) + σ a_t (Σ_v p(v) − 1)
```

and if `Σ_v p(v) = 1` the second term vanishes. `σ a_t = (−α'_t/α_t) · α_t/(1 − α_t) = −α'_t/(1 − α_t)` is `mdlm_weight`. ∎

What this proposition says:

- **It is a pointwise identity.** With `t`, the mask positions (`x_t`) and the prediction `p` fixed, the integrands are equal up to floating-point error (if `p(x_0) = 0` at a masked position, both sides are `+∞`, since the rate is positive for log-linear). It is not an identity only in expectation, nor only at the optimum, nor up to a constant. The `K` term cancels `a_t log a_t`, so no constant remains either.
- Summed over a sequence, it equals `mdlm_weight(alpha, alpha_prime) * masked_nll(log_probs, x0, xt, mask_token_id)`, which `MDLMObjective` computes for one sequence. With the same random numbers (the same `t` and the same `CorruptionOutput`), the Monte Carlo estimates and the gradients of the two objectives also agree.
- The algebra of the proof uses only the correspondence `α_t = e^{−σ̄(t)}`, `σ = −α'/α` and `0 < α_t < 1`. But this document's guarantee is for log-linear (the scope at the beginning), and no claim is made for other schedules, since conventions such as the one for times at which the rate is 0 (section 6.4) have not been checked for them.
- Only SUBS's zero masking (mask probability 0) is needed; carry-over unmasking is not (non-mask positions have weight 0).
- It does not include the prior term `KL(p_{1|0} ‖ p_base)` of SEDD equation (9). `MDLMObjective` does not include this term either, so the comparison is correct.
- With a prediction that puts probability on the mask (plain softmax), `ℓ_SE = −α'/(1 − α) · (−log p(x_0) − p(m))`, which is smaller than the value of `MDLMObjective` on the same prediction by `Σ_{masked} mdlm_weight · p(m)` (checked in check 1 of Appendix A).

**Relation to Ou et al.**: Ou Theorem 1 shows the score form above for the true score. Ou Appendix C.1 shows that with `s_θ = a_t c_θ` (`Σ_{j≠M} c_θ = 1`) the DSE loss equals

```text
t-DCE:  ∫ E[ Σ_{masked} −σ a_t log(a_t c_θ(x_0)) ] dt
```

from the fact that the term `∫ E[Σ_{masked} σ a_t log a_t] dt`, which is independent of `θ`, integrates to 0 under `σ̄(T) → ∞` (equations (C.3)–(C.6)). Appendix C.2 shows that t-DCE equals `λ`-DCE (equation (3.6); the loss of the same form as MDLM, with the variable changed to `λ = 1 − α_t`), from the fact that another term independent of `θ`, `−∫ (1/λ) E[Σ_{masked} log((1 − λ)/λ)] dλ`, integrates to 0.

These two terms, added as functions of `t`, cancel pointwise (`(1 − λ)/λ = a_t` and `dλ/λ = σ a_t dt`, so the second term is `−σ a_t log a_t dt`). So the loss of the form DSE = MDLM is substantively the same as the content of Ou's Appendices C.1 and C.2 taken together. The differences are the following three.

1. Ou states the identity of each stage as an identity after integration over time.
2. Ou's Theorem 2 assumes `σ̄(T) → ∞` (every token is masked at the end).
3. Ou takes the network to be the time-independent `c_θ` (RADD).

The proposition above holds pointwise, with a finite `σ̄(1)` (`α_1 = ε > 0`, the default of `LogLinearInterpolatingSchedule`), and with time-dependent predictions too. The pointwise form is not explicit in Ou; it is this document's derivation. The numerical check is check 1 of Appendix A.

### 6.6 Numerical check

Check 1 of Appendix A. The setting: float64, vocabulary `V = 6` (the mask is id 5), length `L = 8`, 512 sequences, `LogLinearInterpolatingSchedule(eps=1e-3)`, `t` at `1e-3`, `1.001e-3`, `0.5`, `1 − 1e-6` and `1` and uniform random values in `[1e-3, 1]`, and random logits with standard deviation 3. `MaskedDiffusion.corrupt`, `subs_log_probs`, `mdlm_weight` and `masked_nll` were used.

| What was compared | Maximum of the per-sequence relative error |
|---|---|
| SUBS's `log_probs` used as they are (`subs_log_probs` normalises in float32) | `5.64e-05` |
| The same `log_probs` renormalised in float64 | `9.52e-14` |
| Plain softmax, `MDLM − DWDSE − Σ_{masked} mdlm_weight · p(m)` | `5.92e-15` |

The difference in the first row is not an error in the identity. `Σ_v p(v)` of the output of `subs_log_probs` deviates from 1 by float32 rounding, and that deviation `Σ p − 1` (of the order of `10⁻⁷`) is multiplied by the coefficient `σ a_t` of the second term of the proof in section 6.5 (section 8). `5.64e-05` is the value observed in this one setting; it is neither an upper nor a lower bound on the error.

### 6.7 The full bound with the exact posterior

The complete form of the bound of section 6.1, with the diffusion term and the prior term together, `B(x_0) = L_DWDSE(x_0) + KL(q(x_1 | x_0) ‖ π^L)` (`π^L` is the product of `π` over positions), is described for the case where the prediction equals the true per-position posterior `q(x_0^i | x_t)` (derived). Let `p_0` be the data distribution, `p_1` the marginal at time 1, and `H` the entropy.

```text
E_{p_0}[ B(x_0) ] = H(p_0) + KL(p_1 ‖ π^L)                                       (F)
E_{p_0}[ L_DWDSE(x_0) ] = H(x_0 | x_1),    E_{p_0}[ KL(q(x_1 | x_0) ‖ π^L) ] = I(x_0; x_1) + KL(p_1 ‖ π^L)
```

Derivation:

1. `B(x_0)` is a KL between path measures. In reverse time, the rate of `x → y` of the forward process given `x_0` is `(the forward rate of y → x) · r_y`, and the model's rate is `(the forward rate of y → x) · s_y` (section 6.2). The KL between the paths of two CTMCs with the same jump structure is the integral over time of `Σ_y [R^Q − R^P + R^P log(R^P/R^Q)]` plus the KL of the starting points, and `Σ_y w (s_y − r_y + r_y log(r_y/s_y)) = Σ_y w (s_y − r_y log s_y + K(r_y))` is exactly the sum over positions of `ℓ_SE` of section 6.3. The KL of the starting points (at time 1) is `KL(q(x_1 | x_0) ‖ π^L)`. So `B(x_0) = KL(P(· | x_0) ‖ Q)`, where `P` is the path measure of the forward process (`x_0 ∼ p_0`) and `Q` the path measure of the model started from `π^L`; since `α_0 = 1`, the value of a path at time 0 is `x_0` (the same quantity as in SEDD Theorem 3.6 and Appendix A).
2. `P(path | x_0) = P(path)/p_0(x_0)`, so `E_{p_0}[B] = KL(P ‖ Q) + E_{p_0}[−log p_0(x_0)] = KL(P ‖ Q) + H(p_0)`.
3. If the prediction is the true posterior, by (S) the derived score is the true ratio `p_t(y)/p_t(x)` (under the support condition of section 6.4: for uniform diffusion always when `α_t < 1`; for absorbing diffusion at mask positions, with non-mask positions having weight 0), and the model's reverse-process rates equal the rates of the exact time reversal of the forward process. `P` and `Q` have the same conditional distribution of paths given the value at time 1, and differ only in the distribution of the starting point (`p_1` and `π^L`), so `KL(P ‖ Q) = KL(p_1 ‖ π^L)`. This gives (F).
4. The mean of the prior term is `E_{p_0}[Σ q log(q/p_1)] + KL(p_1 ‖ π^L) = I(x_0; x_1) + KL(p_1 ‖ π^L)`, so the mean of the diffusion term is `H(p_0) − I(x_0; x_1) = H(x_0 | x_1)`. Applying the same argument to `[t, 1]` (the forward process is Markov, so `P(x_0 | path) = q(x_0 | x_t)`) gives `∫_t^1 f = H(x_0 | x_1) − H(x_0 | x_t)`. `f(t)` is the expectation of the integrand at time `t` over `p_0` and `q(x_t | x_0)`, and `f(t) = d/dt H(x_0 | x_t) ≥ 0`.

What this relation says:

- It does not contradict the inequality (upper bound) of sections 6.1 and 6.3. The model's mean negative log-likelihood is at least `H(p_0)`, and the bound lies further above it. (F) says, as an identity, that under the true posterior the mean of the bound exceeds `H(p_0)` by `KL(p_1 ‖ π^L)`.
- With `α_1 = 0` (`ε = 0`), `p_1 = π^L`, and the mean of the bound equals `H(p_0)`. Under uniform diffusion with `ε > 0`, the gap `KL(p_1 ‖ π^L)` is positive unless `p_0` is uniform. Under absorbing diffusion with `ε > 0`, the prior term with an all-mask prior is infinite (section 5.1), and (F) merely has `+∞` on both sides; with the conditioned variational process of section 6.9 the bound is finite.
- The mean of the diffusion term alone is `H(x_0 | x_1)`, which in general is smaller than `H(p_0)` by `I(x_0; x_1)`. They are equal when `I(x_0; x_1) = 0`: besides the case `ε = 0`, there are degenerate cases, such as `p_0` concentrated on one sequence (both are then 0). The mean with time truncated to `[10⁻³, 1]` and without the prior term (`diffusion_loss` of section 8) in general differs from both (except in such degenerate cases, where all are 0).

**Behaviour at the ends** (derived): for `0 < t < 1`, the probability of a pair of `x_0` and `x_t` has the form `p_0(x_0) γ^{L−d} β^d` (`d` is the Hamming distance; for uniform diffusion `β = (1 − α_t)/V` and `γ = α_t + β`), which is a polynomial in `t`.

- Absorbing: `f(t)` is the sum, over the sets `M` of mask positions, of `(1 − α_t)^{|M|} α_t^{L−|M|}` times the conditional entropy of the clean tokens at the masked positions, multiplied by the weight `1/t` (section 6.5). Since `|M| ≥ 1`, the factor `1 − α_t = (1 − ε)t` cancels `1/t`, and `f` is a polynomial of degree `L − 1`.
- Uniform: the log of the posterior contains `log t`, and `H(x_0 | x_t)` has the form `h_0(t) + h_1(t) log t` (`h_0` and `h_1` are analytic in a neighbourhood of `[0, 1]`, and `h_1(0) = 0`). So `f(t) = a(t) + b(t) log t`, and if two sequences at Hamming distance 1 are both in the support of `p_0`, `b(0) ≠ 0`, that is, `f` diverges like `log(1/t)` as `t → 0` (the integral is finite). It is not singular at `t = 1`.

**Test**: `tests/functional/test_interpolating_full_bound.py` checks (F) by enumerating every `x_0` and `x_t`, with length `L = 3`, 3 kinds of clean token, and a data distribution with dependence between positions. The prediction is the true posterior obtained by enumeration, the integrand is the library's `score_entropy` (passing the schedule's `alpha`, `one_minus_alpha` and `alpha_prime`), the prior term is `prior_kl`, and `π` is the process's `prior_log_probs`. `H(p_0)`, `KL(p_1 ‖ π^L)` and `H(x_0 | x_t)` are obtained independently by enumeration inside the test. The cases are absorbing with `ε = 0`, and uniform with `ε = 0` and with `ε = 0.25` (where the prior term and the gap are positive). The time integral uses no random numbers: it is computed with 64-point Gauss–Legendre in `u` after the substitution `t = u⁴`. For absorbing diffusion this rule is exact (the integrand in `u` is a polynomial of degree `4L − 1`). For uniform diffusion the singularity of the `log` takes the form `u³ log u`, and the error decreases like `n⁻⁸` in the number of points `n` (with `ε = 0.25`, the errors at `n = 8, 16, 32, 64` are `1.8e-6`, `3.5e-9`, `1.5e-11` and `6.2e-14`). Without the substitution, an error of `2.7e-4` remains even with 64 points. The tolerance is the sum of the quadrature error of the same rule on the true integrand `d/dt H(x_0 | x_t)` (the automatic derivative of the enumerated entropy) and a rounding estimate (the number of terms in the sums, and the first-order effect of the rounding of the prediction), about `2e-11`–`6e-11`. The observed differences were at most `8.4e-14`.

### 6.8 The score entropy of a score output by the network

`LogScoreParameterization` reads the network's output as the score itself (its log). Time is as in section 2: `t = 0` is data, `t = 1` is noise. The score `s` is not derived from a prediction; `log s_y` of `Prediction.log_score` is used. Only the elements `y ≠ x_t` at the positions where the prediction is used (valid and with `π_{x_t} > 0`: every valid position for uniform diffusion, the masked positions for absorbing diffusion) are read; the element `y = x_t` and the other positions are not read (the forward rate into them is 0; sections 6.2, 6.4).

**The integrand.** The formula of section 6.3 is used as it is.

```text
ℓ_SE = σ(t) π_{x_t} Σ_{y ≠ x_t} b_y,   b_y = r_y φ(s_y / r_y)  (r_y > 0),   b_y = s_y  (r_y = 0)
```

The score is not normalised (under absorbing diffusion, `Σ_{v≠m} s_v = a_t` does not necessarily hold), so the simplified form of section 6.5 cannot be used, because the quantity corresponding to the second term of the proof, `σ a_t (Σ_v p(v) − 1)`, remains. The uniform closed form (section 6.4) cannot be used either, since it uses the fact that `s` has the form of the derived score. `score_entropy_from_log_score` builds `δ = log u = log s_y − log r_y` in the `log` domain, with `u − 1 = expm1(δ)` and `φ(u) = (u − 1) · g(u − 1)`. `g = φ/(u − 1)` is the same private helper as in `score_entropy`, and for `|u − 1| < 0.05` it is computed with a series in `u − 1` (the cancellation of section 8). For a finite but very negative `log s_y`, `δ` is finite, so a term with `r_y > 0` is a finite value close to `r_y(−1 − δ)`, distinguished from a true 0 (`log s_y = −inf`, which gives `+∞` with `r_y > 0`).

**Agreement with the derived score** (derived): for a score made from a normalised prediction with `log_score_from_x0`, this integrand is the same formula, including the second term of section 6.5, so it equals `score_entropy` within rounding (mathematical test 1).

**Absorbing output scaled by the noise level** (derived): `LogScoreParameterization(scale_by_noise=True)` sets `log s_v = raw_v + c_t` at masked positions, with `c_t = log a_t − log(V − 1)`. Since `a_t = α_t/(1 − α_t) = e^{−σ̄}/(1 − e^{−σ̄}) = 1/(e^{σ̄} − 1)`, `c_t = −log(e^{σ̄} − 1) − log(V − 1)`, the same quantity as in the post-processing of SEDD's reference absorbing model (`V` is the vocabulary size including the mask, and `V − 1` the number of clean tokens). `c_t` is built from `alpha` and `one_minus_alpha` in float64, so there is no cancellation in `1 − α_t` even at small `t`. Writing `ẽ_v = e^{raw_v}/(V − 1)`, `s_v = a_t ẽ_v`, and putting this into the proof of section 6.5, the integrand at a masked position is

```text
σ Σ_{v≠m} [ a_t ẽ_v − r_v log(a_t ẽ_v) + K(r_v) ]   (r_v = a_t δ(v, x_0))
 = σ a_t [ Σ_{v≠m} ẽ_v − log ẽ_{x_0} − 1 ]
 = w_t [ Σ_{v≠m} ẽ_v − log ẽ_{x_0} − 1 ],   w_t = −α'_t/(1 − α_t)
```

(mathematical test 2). If `ẽ` is normalised over the clean tokens, the bracket becomes `−log ẽ_{x_0}`, which is pointwise equal to `mdlm_weight · masked_nll`.

**The bound and the gradient at the true ratio** (derived): putting the true ratio `log p_t(y)/p_t(x_t)` into `log s_y`, the argument of section 6.7 holds as it is. For uniform `ε > 0`, the mean of the full bound is `H(p_0) + KL(p_1 ‖ π^L)`; for absorbing `ε > 0`, the mean of the diffusion term is `H(x_0 | x_1)` (the prior term is infinite). Differentiating the expectation over `x_0` and `x_t` with respect to `log s_y` of the state `x_t` gives `Σ_{x_0} p_0(x_0) q(x_t | x_0) σ π_{x_t} (s_y − r_y) = σ π_{x_t} p_t(x_t)(s_y − E[r_y | x_t])`, and by (S) `E[r_y | x_t] = Σ_{x_0} q(x_0 | x_t) q(y | x_0)/q(x_t | x_0) = p_t(y)/p_t(x_t)`, so it is 0 at the true ratio. Both are checked by `tests/functional/test_interpolating_log_score.py` with the same enumeration (`L = 3`) and quadrature (`t = u⁴`, 64-point Gauss–Legendre) as section 6.7 (mathematical test 3). This is a test within the range of the function (`0 < α_t < 1`), not of the composed objective's mean over `[10⁻³, 1]`.

**The ends of the schedule**: the objective with a direct score rejects at construction a schedule for which any of the following fails: `α_1` computed in float64 is positive, `log α_1` is finite, and the computed `1 − α_1` is smaller than 1 (this rejects `ε = 0`, and small `ε` for which `α_1` rounds to 0). It is a conservative rule, not a claim that `ε = 0` is mathematically impossible (for scaled absorbing diffusion, the limit at `t = 1` is finite; in the formula above `w_1 = 1`). The pure functions require the computed `0 < α_t < 1`.

### 6.9 The bound conditioned on the all-mask end

(Derived. Checked by exact enumeration in `tests/evaluation/test_conditioned_likelihood.py`.) The derivation uses only the marginal (M) with `π = e_m`, the independence of the positions, the absorption of the mask, and `α_0 = 1`. This document's guarantees remain those of its scope (log-linear). The estimator `masked_diffusion_nelbo` accepts other schedules under the assumptions written in its documentation.

Under absorbing diffusion with `α_0 = 1` and `α_1 = ε ∈ [0, 1)`, the model of the masked samplers starts from the all-mask state `m^L` at `t = 1`. With `ε > 0` the standard bound, which takes the forward process `q(· | x_0)` as the variational distribution, has an infinite prior term (section 5.1). That is a property of this choice of variational distribution, not of the model: the model may give `x_0` positive probability (it does whenever every prediction it meets gives the target tokens positive probability) while this bound is infinite. Any distribution over paths that ends at `x_0` at time 0 gives a bound. Take the forward process conditioned on the all-mask end:

```text
q̃(· | x_0) = q(· | x_0, x_1 = m^L)
```

The conditioning event is a product of per-position events, so the positions stay independent. A mask is never undone, so `{x_t^i = m} ⊂ {x_1^i = m}`, and

```text
q̃(x_t^i = m | x_0) = (1 − α_t)/(1 − α_1) = 1 − α̃_t,        α̃_t = (α_t − α_1)/(1 − α_1)        (C)
```

`q̃` is the absorbing process of the schedule `α̃`, with `α̃_0 = 1` and `α̃_1 = 0`. It is still Markov and absorbing. Its marginal at `t = 1` is `m^L`, so its prior term is `KL(δ_{m^L} ‖ δ_{m^L}) = 0`.

The model's reverse step unmasks a masked position with the same probability under `α` and under `α̃`:

```text
(α_s − α_t)/(1 − α_t) = (α̃_s − α̃_t)/(1 − α̃_t)        (α_s − α_t = (1 − α_1)(α̃_s − α̃_t),   1 − α_t = (1 − α_1)(1 − α̃_t))
```

So the chain from `m^L` with `α` and the chain from `m^L` with `α̃` are one model, as long as the network is given the same time `t`. The continuous-time bound of section 6.5 (MDLM equation (12)) for `α̃` keeps the weight, since `−α̃'_t/(1 − α̃_t) = −α'_t/(1 − α_t)`:

```text
NELBO(x_0) = ∫_0^1 −α'_t/(1 − α_t) E_{x_t ~ q̃(x_t | x_0)} [ Σ_{masked i} −log p(x_0^i | x_t, t) ] dt        (CB)
```

- With `ε = 0`, `q̃ = q`, and (CB) is the bound of sections 6.5 and 6.7.
- For the log-linear schedule, `α̃_t = 1 − t` whatever `ε`, and the reverse step unmasks with probability `(t − s)/t`. So for a network whose prediction depends on the tokens and on the time `t` (or on neither time nor noise level), the model that starts from all masks, and its bound, are those of `ε = 0`: the swap to `ε = 0` changes the forward process, not this model. It does not hold for a network that reads the total noise `−log α_t`, which depends on `ε` (with `ε = 0` such a model is refused at assembly, since the total noise at `t = 1` is infinite). In floating point, the estimates of a time-conditioned network with `ε ∈ {10⁻³, 0.3}` and after the swap were equal bit for bit on the draws tested; that is an observation, not a guarantee.
- What (CB) bounds: the negative log-likelihood of the continuous-time model that starts from all masks at `t = 1`, the limit of `MaskedAncestralSampler` (without an `argmax` final step) on a grid from 1 to 0 as the steps shrink. For a finite grid `1 = s_T > … > s_0 = 0`, D3PM's discrete-time bound (section 5.1) with `q̃` in place of `q` bounds that chain's negative log-likelihood, with a prior term of 0. (CB) is the limit of these discrete bounds; it is not a bound for a given finite grid, for `ConfidenceUnmaskingSampler`, or for a grid that does not start at 1.
- Dropping the infinite prior term of the standard bound, and keeping `q`, does not give a bound. In the enumeration test (`L = 2`, two clean tokens, a prediction that reads the time, the log-linear schedule with `ε = 0.3`, 64 uniform steps, `x_0 = (0, 1)`), that sum is `1.131` nats while the chain's exact negative log-likelihood is `1.458` and the conditioned discrete bound `1.490`.
- MD4 Appendix E's leaky prior (section 5.1) makes the prior term finite, but it bounds a model whose starting state is not all masks, which the library's samplers do not produce.
- Under absorbing diffusion the exact posterior `q(x_0 | x_t)` depends only on which positions are masked, not on `t` or the schedule, so it is also the exact posterior under `q̃`. (F) of section 6.7 for `α̃` then gives a mean of (CB) equal to `H(p_0)` whatever `ε`, since `p̃_1 = π^L` (derived, not tested).
- The heavy tail of the Monte Carlo estimate near `t = 0` is unchanged: conditioning divides the mask probability by `1 − ε` and leaves the weight as it is.
- Numerically, compute (C) as the quotient of the schedule's `1 − α_t` and `1 − α_1` (`all_mask_conditioned_mask_probability`), not as `1 − α̃_t` from `α̃_t` (section 8).

### 6.10 The derived score of uniform diffusion near t = 0

(Derived; the divergence is checked numerically in `tests/evaluation/test_discrete_time_likelihood.py`.) Under uniform diffusion, take the score derived from a prediction `p` of `x_0` (section 6.4) and a position with `x_t = x_0`. As `t → 0`, `r_y = ρ = (1 − α_t)/(V α_t + 1 − α_t) ≈ (1 − ε)t/V`, and for `p(y)` not of order `t`, `s_y ≈ V p(y)/((1 − ε)t)`, which dominates the bracket `s_y − r_y log s_y + K(r_y)`. The weight `σ(t)/V` tends to `(1 − ε)/V`, so

```text
ℓ_SE(t, x_t = x_0) ≈ Σ_{y ≠ x_t} p(y | x_t, t)/t = (1 − p(x_t | x_t, t))/t,
E[Σ_i ℓ_SE(t) | x_0] ~ Σ_i (1 − p(x_0^i | x_0, t))/t        (t → 0; q(x_t = x_0 | x_0) → 1)
```

If `Σ_i (1 − p(x_0^i | x_0, t))` tends to a positive constant `C`, the diffusion integral of section 6.1 over `[t_min, 1]` grows like `C log(1/t_min)`, and the integral over `[0, 1]` is infinite. In the test (two positions, three tokens, `ε = 0.25`, `x_0 = (0, 1)`, a prediction that reads the time and the tokens), the integral grows by `5.005` per factor of 100 in `t_min` from `10⁻⁴` to `10⁻⁸`, which is `C log 100` with `C = 1.0868` read from the prediction at `t = 0`. Mixing the same prediction with the point mass on `x_t` with weight `1 − t` (probability off `x_t` of order `t`, as the true posterior's, for which `p(y | x_t) = O(t)` and (F) of section 6.7 is finite) gives an integral that converges (`2.02165` at `t_min = 10⁻⁶` and `10⁻⁸`).

What this says, and what it does not:

- It is a property of the ideal variational bound of the continuous-time model induced by this parameterization (a score derived from `log_probs`) and this prediction; it is not Monte Carlo noise, and no estimator of that integral is finite in expectation for such a prediction.
- It is not a statement about the likelihood of a finite chain from the same predictions: each chain of section 5.5 has a finite likelihood (and a finite bound) when the predictions are positive.
- It is not a statement about models that output the score directly (SEDD's score networks) or about published SEDD (uniform) results, which have their own conditions; a direct score can also give an infinite bound, and a bounded score alone does not make the bound finite.
- "The probability off `x_t` is not `O(t)`" is not a necessary and sufficient condition: what decides is whether the residual `Σ_i (1 − p(x_0^i | x_0, t))/t` is integrable at 0.

DLMKit therefore provides no continuous-time bound for uniform diffusion with a `log_probs` model; the discrete-time bound of section 5.5 (`DiscreteTimeLikelihoodBound`) is the route for those models.

### 6.11 The bound of a score's chain

(Derived. Checked against exact references in `tests/evaluation/test_score_entropy_likelihood.py`.) This is the quantity that `score_entropy_nelbo` and the task `ScoreEntropyLikelihoodBound` estimate ([Likelihood bound](concepts/evaluation/likelihood-bound.md#the-continuous-time-bound-of-a-scores-chain)).

**The chain.** For a model that outputs a log-score `s(x, t)` (section 6.8), the generative model is the continuous-time Markov chain that draws `x_1` from `π^L` at `t = 1` (all masks or uniform tokens at the target positions; context positions fixed) and runs down to `t = 0`, position `i` jumping from its token `j` to `y ≠ j` at the rate

```text
R_t(j → y) = σ(t) π_j s(x_t, t)^i_y,        σ(t) = −α'_t/α_t
```

with the score read at the current state and the model's own time `t`: the reverse-rate form of section 6.2 with the model's score in place of the ratio. One position jumps at a time; under absorbing diffusion only masked positions jump (`π_j = 0` for a clean `j`). The likelihood is `P(X_0 = x_0)`, the probability that the chain is at `x_0` at `t = 0`.

**Relation to `AnalyticScoreSampler`.** In the step of section 7.1 from `t` to `s = t − h`, for `y ≠ j`, `ŝ_y = s_y/ρ − ((α_s − α_t)/α_t) π_y S = s_y + O(h)` and the factor `(1 − ρ) π_j = ((α_s − α_t)/α_s) π_j = σ(t) π_j h + O(h²)`, while the normalising sum is `1 + O(h)` (at a masked position under absorbing diffusion it is exactly 1, `(S − 1)(α_s − α_t)/α_t + ŝ_m = 1`, as long as `ŝ_m` is not clamped). So `p(x_s = y | x_t = j) = σ(t) π_j s_y h + O(h²)`, and since the positions move independently in a step, two moves in one step have probability `O(h²)`: the analytic sampler with `final_step="to_zero"` is a first-order discretisation of this chain. That the law of the sampler's chain converges to the chain's as the grid is refined is assumed here, not proven (it needs conditions on the score near `t = 0`); the tests observe it on a tiny state space (below). A finite grid, `final_step="denoise"`, and the sampler's float32 draws are other models, which this bound is not claimed for. Under absorbing diffusion the sampler's last step to `s = 0` leaves the mask out and draws every position still masked from the normalised score; in the chain, a position still masked at `t = 0` is not `x_0`. The bound is on `−log P(X_0 = x_0)`; a final draw of the remaining masks can only add probability to `x_0`, so it also bounds the chain followed by such a draw.

**The bound.** For a variational process `q̂(· | x_0)` whose time reversal given `x_0` is a Markov chain with the rates `R^q(j → y) = (forward rate of y → j) · q̂(y | x_0)/q̂(j | x_0)`, the KL between the path measures (step 1 of section 6.7) bounds the KL between the marginals at `t = 0`, and `q̂` puts all its mass on `x_0` there, so

```text
−log P(X_0 = x_0) ≤ KL(q̂(x_1 | x_0) ‖ π^L) + ∫_0^1 E_{x_t ∼ q̂(x_t | x_0)} Σ_i Σ_{y ≠ x_t^i} [ R^θ − R^q + R^q log(R^q/R^θ) ] dt
```

with `R^θ` the chain's rate above (SEDD Theorem 3.6 is this inequality with `q̂ = q`).

- **Uniform diffusion**: `q̂ = q`, the forward process. `R^q = σ π_j r_y`, and the integrand is `ℓ_SE(t, x_t, x_0, s)` of section 6.3 summed over the target positions. The prior term is the closed form of section 5.1 (`prior_kl`), positive with `ε > 0`, and is part of the bound.
- **Absorbing diffusion with `ε > 0`**: `q̂ = q̃` of section 6.9, the forward process conditioned on the all-mask end, whose prior term is 0. `q̃` is the absorbing process of `α̃ = (α − ε)/(1 − ε)`, with the forward rate `σ̃ = −α̃'/α̃` into the mask and `r̃_y = q̃(y | x_0)/q̃(m | x_0) = α̃ δ(y, x_0)/(1 − α̃)`. With `s̃ = s σ/σ̃ = s (α_t − ε)/α_t`, `R^θ = σ s = σ̃ s̃`, so the integrand is `ℓ_SE` of the schedule `α̃` and the score `s̃`. At a masked position, with `w = −α'/(1 − α) = −α̃'/(1 − α̃)` (section 6.9),

```text
σ̃ Σ_v s̃_v = σ Σ_v s_v
σ̃ r̃_{x_0} = w = σ r_{x_0}
−σ̃ r̃ log s̃_{x_0} + σ̃ K(r̃) = w (−log s̃_{x_0} + log r̃ − 1)
                              = w (−log s_{x_0} − log((α − ε)/α) + log((α − ε)/(1 − α)) − 1)
                              = w (−log s_{x_0} + log(α/(1 − α)) − 1) = −σ r log s_{x_0} + σ K(r)
```

so `ℓ_SE(α̃, s̃) = ℓ_SE(α, s)` pointwise (unmasked positions give 0 under both), and

```text
NELBO(x_0) = ∫_0^1 E_{x_t ∼ q̃(x_t | x_0)} [ Σ_{masked target positions i} ℓ_SE(t, x_t, x_0, s) ] dt        (SB)
```

with the model's own schedule and score; only the masks are drawn from `q̃`. The form with `α` is the one computed: at `t = 1`, `α̃ = 0` while `α = ε > 0`, so `ℓ_SE(α, s)` is defined there. `ε = 0` is refused, conservatively, as by `ScoreEntropyObjective(score_from="log_score")` (section 6.8, "The ends of the schedule").

- **A score derived from a prediction** `p` (`s = a_t p`, as `log_score_from_x0` makes it): the integrand at a masked position is MDLM's (section 6.5), so (SB) is (CB) of section 6.9 and the two bounds coincide.
- **The training loss**: `ScoreEntropyObjective(score_from="log_score")` with the default time sampler estimates `(1 − e)^{−1} ∫_e^1 E_q[Σ ℓ_SE] dt` per token (`e = 10⁻³`) with `q` the forward process and no prior term (section 8). Under uniform diffusion it has the bound's integrand and process, but the bound adds the prior term and `∫_0^e`, and is an integral, not an average. Under absorbing diffusion with `ε > 0`, `q` leaves a position clean at `t = 1` with probability `ε`, so even on `[e, 1]` its expectation is not the bound's integral.
- **Finite or infinite**: a score of exactly 0 (`log s = −∞`) where `R^q > 0` gives `+∞`. Whether the integral is finite depends on the integrability near `t = 0` of the full expected path-KL integrand, as for the derived score in section 6.10: a bounded score alone does not make it finite. Sufficient conditions for the log-linear schedule (derived; not necessary): under uniform diffusion, `|log s|` bounded near `t = 0` at the entries read (the expected integrand is then at most of order `log(1/t)`, which is integrable); under absorbing diffusion, `|log(s/a_t)|` bounded at the masked positions (the expected integrand is then bounded). A score with `log s → −∞` can still give a finite integral (for example a contribution `s(t) = t`, whose `log` term is integrable). DLMKit does not check this; it reports what is drawn.
- **Heavy tail**: under absorbing diffusion with the log-linear schedule a target is masked with probability about `t` under `q̃` and its integrand is about `c/t` (the tail of section 6.9). Under uniform diffusion a position with `x_t ≠ x_0` (probability about `t`) has `r_{x_0} ≈ V/((1 − ε)t)` and, if `log s` is bounded there, contributes about `log(1/t)/t`. In both cases the mean can be finite while a single draw's second moment is infinite.
- **An example in the tests** (two positions, three clean tokens, a score that reads the time and the tokens, `x_0 = (0, 1)`): under absorbing diffusion (`ε = 10⁻³` or `0.3`; this score's rates `σ s` do not depend on `ε`) the bound is `2.155065`, the chain's negative log-likelihood (its forward equation integrated in `log t`) `2.033238`, and that of the analytic sampler's chain on `T = 16, 64, 256` uniform steps `2.022793`, `2.030534`, `2.032556`; under uniform diffusion (`ε = 0.25`) the bound is `2.962863` (prior term `0.117783`), the chain's negative log-likelihood `2.278308`, and the sampler's chains `2.327651`, `2.288790`, `2.280812`. The distance from the sampler's chain to the limiting chain falls by about four with each fourfold `T`.

### 6.12 UDLM's continuous-time bound as a score entropy

UDLM's continuous-time bound is the integral over `t` of (UDLM equation (18), sign as printed; `i` the current token `x_t`, `x̄ = V α_t e_{x_0} + (1 − α_t) 1`, `x̄_θ = V α_t x_θ + (1 − α_t) 1`)

```text
(α'_t/(V α_t)) [ V/x̄_i − V/x̄_θ,i − Σ_{y ≠ i} (x̄_y/x̄_i) log( x̄_θ,i x̄_y / (x̄_θ,y x̄_i) ) ]
```

summed over the positions (UDLM equation (19)). UDLM obtains it as the limit `T → ∞` of `T` times the KL between the posterior (equation (14)) and the plug-in step (equation (15)) at `s = t − 1/T` (UDLM equations (16), (17) and Appendix A), and shows in Appendix C.1 (equations (51)–(56)) that it equals SEDD's bound with the score `x̄_θ,y/x̄_θ,i`.

**In DLMKit's terms** (derived; tested in `tests/functional/test_uniform_plug_in.py`). The score derived from `p^B` of section 3.7 by the identity (S) of section 6.4 is `s_y = Σ_v x_θ(v) q(y | v) / Σ_v x_θ(v) q(i | v) = x̄_θ,y / x̄_θ,i` (multiply the numerator and the denominator by `V`). `dlmkit.functional.uniform.plug_in_log_score` computes `log s_y = log x̄_θ,y − log x̄_θ,i`, finite whenever `α_t < 1`.

With `r_y = x̄_y/x̄_i` (the ratio of section 6.3 under uniform diffusion) and the weight `σ(t)/V = −α'_t/(V α_t)`, the score entropy `ℓ_SE` of section 6.3 with this score is the expression above. Each bracket of section 6.3 is `s_y − r_y + r_y log(r_y/s_y)`. Since `Σ_y x̄_θ,y = Σ_y x̄_y = V`, `Σ_{y ≠ i} s_y = V/x̄_θ,i − 1` and `Σ_{y ≠ i} r_y = V/x̄_i − 1`, so

```text
ℓ_SE = (−α'_t/(V α_t)) [ V/x̄_θ,i − V/x̄_i + Σ_{y ≠ i} (x̄_y/x̄_i) log( x̄_y x̄_θ,i / (x̄_i x̄_θ,y) ) ]
```

which is the expression above.

- `score_entropy_from_log_score` of `plug_in_log_score`, and `score_entropy` of `plug_in_log_probs`, compute UDLM's integrand. The test compares both with equation (18) evaluated at 60 digits, and checks at 60 digits that equation (18) is the limit of the scaled KL from equations (14) and (15). The score entropy of the raw `x_θ` (the score `log_score_from_x0` derives from `x_θ` itself) is a different value (the test's negative control).
- So the bound of section 6.11 (`score_entropy_nelbo`, `ScoreEntropyLikelihoodBound`) with this score is UDLM's continuous-time bound plus the prior term `KL(q(x_1 | x_0) ‖ π)` of section 5.1, which is positive when `α_1 = ε > 0`. UDLM's equation (18) has no prior term (UDLM section 3.2, "Prior Loss", sets it to zero for schedules with `α = 0` at the last time).
- With `PlugInParameterization` (section 3.7), whose `log_score` is this score, `ScoreEntropyObjective(score_from="log_score")` computes UDLM's integrand averaged over the tokens, and `ScoreEntropyLikelihoodBound` the prior term plus the integral of UDLM's integrand (both tested in float32 on a tiny model against equation (18) written in float64, at the states the objective and the estimator drew).
- Finiteness near `t = 0` (derived; not tested). A sufficient condition is the one of section 6.11: the plug-in log-score `log(x̄_θ,y/x̄_θ,i)` is uniformly bounded near `t = 0` at the entries read; then the integral is finite. It holds, for example, for a prediction that does not depend on `t` and puts positive mass on every token, since the score then tends to `x_θ(y)/x_θ(i)`. Positivity at each `t` is not enough: with `V = 2`, `α_t = 1 − t`, `x_0 = x_t = 0` and `x_θ(0) = t²`, the off-diagonal score is about `2/t`, the integrand about `1/t`, and the integral diverges, as in section 6.10. So the plug-in reading does not by itself remove the divergence of section 6.10; it removes it for predictions whose log-score stays bounded.

**The sign of Duo's equation (17).** Duo rewrites the same integrand without forming `x̄` (Duo equation (17), derived in its Appendix A.6; Duo writes `K` for `V`; `κ_t = (1 − α_t)/(V α_t + 1 − α_t)` and `m` the index of `x_0`):

```text
−(α'_t/(V α_t)) [ V/x̄_i − V/x̄_θ,i − (κ_t 1[i = x_0] + 1[i ≠ x_0]) Σ_y log(x̄_θ,i/x̄_θ,y)
                  − (V α_t/(1 − α_t)) log(x̄_θ,i/x̄_θ,m) 1[i ≠ x_0] − ((V − 1) κ_t 1[i = x_0] − 1[i ≠ x_0]/κ_t) log κ_t ]
```

As printed in v3, it carries a leading minus sign that UDLM equation (18) does not, and so does Duo's restatement of UDLM's integrand (Duo equation (49)). Duo defines `α'_t` as the time derivative of `α_t` (below its equation (3)), which is negative for a decreasing schedule. With that definition the expression as printed is the negative of UDLM's integrand, and so is never positive, while the limit of the scaled KL is non-negative (tested at 60 digits on random inputs: the printed expression plus equation (18) is below `10⁻⁵⁰`; the limit of the KL agrees with equation (18)). Read with the opposite leading sign, Duo's equation (17) equals UDLM's integrand for every input, not only in expectation. Read in the code (`s-sahoo/duo` at commit `9604c0bbf4be87d2700f5165df973f4f987e7aca`, the loss of its uniform model): the loss the code computes is the non-negative form. Whether the sign is a typesetting error or a different convention for `α'_t` stated elsewhere is not verified.

## 7. Relation to the samplers

- **Absorbing**: putting the score of Ou Theorem 1 into SEDD's Tweedie τ-leaping (SEDD equation (19), Algorithm 2), a mask position is unmasked with probability `(α_s − α_t)/(1 − α_t)`, and when it is unmasked it is drawn from `p_0(· | x^UM)`. Non-mask positions are not changed (Ou Appendix D.2, equation (D.8)). This is the same as one step of `MaskedAncestralSampler` (section 3.5). The Euler method (Ou equation (D.13)) differs in general, but is the same for log-linear (Ou Appendix D.4; for log-linear as read in section 4, both probabilities become `(1 − ε)(t − s)/((1 − ε)t) = (t − s)/t`; derived).
- **The whole family (including uniform)** (derived): let the current token at position `i` be `j`, and put the derived score of section 6.4, `s_z = Σ_v p(v) q_t(z | v)/q_t(j | v)`, into SEDD equation (19). Since `exp(−Δσ̄ Q) q_t(· | v) = q_s(· | v)`, `(exp(−Δσ̄ Q) s)_y = Σ_v p(v) q_s(y | v)/q_t(j | v)`. Multiplying this by `exp(Δσ̄ Q)(j, y) = q(x_t = j | x_s = y)` gives `Σ_v p(v) q(x_s = y | x_t = j, x_0 = v)`. That is, Tweedie τ-leaping with the score derived from the x0 prediction is the same as ancestral sampling with (A) of section 3.4. This derivation uses that the prediction puts all its probability on compatible tokens and that the score's diagonal is 1 (the rules of section 3.6). The operation of SEDD Algorithm 2 that "sets negative values to 0 and renormalises" does nothing in this case (the values are non-negative and sum to 1). Check 5 of Appendix A checked the agreement for arbitrary predictions, for uniform and for absorbing diffusion (tolerance `1e-14`). It does not agree with ancestral sampling with (B).

### 7.1 The analytic step with a score

One step `t → s` (`s < t`) of `AnalyticScoreSampler` is SEDD equation (19) (Algorithm 2) written in the closed form of the family (derived; the same computation as "The whole family" above). With `Q = π1ᵀ − I` of section 2.2, `c = σ̄(t) − σ̄(s) = log(α_s/α_t)` and `ρ = α_t/α_s = e^{−c}`, `exp(−cQ) = e^{c} I + (1 − e^{c}) π1ᵀ`, so, with the position's current token `j` and the diagonal `s_j = 1`,

```text
S = Σ_z s_z = 1 + Σ_{z≠j} s_z
ŝ_y = (exp(−cQ) s)_y = s_y/ρ − ((α_s − α_t)/α_t) π_y S
p(x_s = y | x_t = j) ∝ max(0, ŝ_y) · (ρ δ(j, y) + (1 − ρ) π_j)
```

The second factor is `exp(cQ)(j, y) = q(x_t = j | x_s = y)`.

- **The sum** (derived): before clamping, `Σ_y ŝ_y = S/ρ − ((α_s − α_t)/α_t) S Σ_y π_y = S(α_s/α_t − (α_s − α_t)/α_t) = S ≥ 1`. This holds for any non-negative score. It is not the sum of the transition weights, so that a positive weight remains is shown for each kind of position. Under uniform diffusion with `ρ < 1`, every transition factor `ρ δ + (1 − ρ)/V` is positive, so if some `ŝ_y` is positive, a positive weight remains. At a masked position under absorbing diffusion, `π_y = 0` for `y ≠ m`, so `ŝ_y = s_y/ρ ≥ 0`, with the factor `1 − ρ > 0`. If they are all 0, `ŝ_m = S ≥ 1`, with the factor 1. At `ρ = 1` (the computed `α_s − α_t` is 0), only the diagonal remains, and the position is carried over.
- **The derived score**: with the derived score of section 6.4, as in "The whole family" above, the step agrees with the posterior mixture (A), and clamping does nothing. `analytic_score_log_probs` agrees with `reverse_log_probs` to `1e-14` (mathematical test 5). For an arbitrary direct score it is an approximation; the clamping is the same rule as the reference's, and no claim is made that it is a consistent reverse kernel.
- **The last step under absorbing diffusion** (`s = 0`): with the true score, `ŝ_m = 1/α_t − ((1 − α_t)/α_t) S` with `S = 1 + a_t = 1/(1 − α_t)`, so `ŝ_m = 0`. With an arbitrary score it can be positive, so the mask state is excluded and the rest is renormalised (clean data contains no mask; a rule added for arbitrary scores). If the sum after the exclusion is 0, `ValueError` is raised. With consistent schedule quantities (`α_s − α_t = 1 − α_t > 0`), mathematically this happens only when every `s_v` is 0. In computation, a finite `log s_v` whose `exp` underflows in float64 (for example `−800`) is also treated as 0 (the same convention as when building `S` before clamping), and even when the `exp` is representable, the weight `s_v (α_s/α_t)(α_s − α_t)` can underflow (for example with `−744` and `α_s − α_t = 0.01`). The function receives the schedule quantities separately, so if the `alpha_drop` passed is 0, the transition factor is 0. The message states that the weights of the clean states computed in float64 are all 0, and lists these as possible causes (without claiming that the list is complete). The final denoising step of SEDD's reference also excludes the mask column before drawing.
- **The final stage from `t_end` to 0** (`final_step="denoise"`; the denoising step of SEDD's reference implementation): after the time sequence has been run down to `t_end > 0`, the formula above is applied with the prediction at `t_end` and `s = 0` (`α_s = 1`, `α_s − α_t = 1 − α_t`), and drawn from. At a masked position `j = m` under absorbing diffusion, `π_y = 0` for `y ≠ m`, so `ŝ_y = s_y/α_t`, the transition factor is `(1 − ρ) π_m = 1 − α_t`, and after excluding the mask and renormalising, `p(x_0 = y | x_t = m) = s_y / Σ_{v≠m} s_v` (the score normalised into a distribution). Non-mask positions are carried over. For uniform diffusion the formula above is used as it is; for example, with `V = 2`, `x_t = 0`, `α_t = 1/2` and `s_1 = 3/2`, `S = 5/2`, `ŝ = (3/4, 7/4)`, the factors are `(3/4, 1/4)`, and `p = (9/16, 7/16)`. The sampler tests compare both with hand computations. The final stage of MDLM's reference implementation (`final_step="argmax"`) takes the argmax at the masked positions of the prediction at the same time, and does not draw from a distribution.
- **Numerics**: computed in float64 with autocast disabled. `ρ`, `1 − ρ`, `1/ρ` and `(α_s − α_t)/α_t` are built from `α_s − α_t = one_minus_alpha(t) − one_minus_alpha(s)`, not by subtracting `α`s. `S` is built with `logsumexp`, and finite values whose `exp` underflows are taken as 0. Positions whose intermediate values are not finite, and positions whose normalising sum is not positive, raise `ValueError`. The absolute error of `ŝ_y` near the clamp is about the sum of the magnitudes of the two terms of the subtraction times the machine epsilon of float64, and the sign and value of an `ŝ_y` smaller than that are not promised (test 5 (a) compares with exact values in `fractions.Fraction`).
- **The start**: the time sequence follows the same rule as `InterpolatingAncestralSampler` (from `t = 1`, with the last step to `s = 0`). Under absorbing diffusion with `ε > 0`, the all-mask state is not the distribution of `x_1` (its probability is `(1 − ε)^L`), but the observation "all masked" tells nothing about the clean tokens, so the distribution of `x_0` conditioned on all masks is `p_0`. The process conditioned on all masks is an absorbing process in which a position is still masked at `t` with probability `(1 − α_t)/(1 − α_1)` (`α̃_t = (α_t − α_1)/(1 − α_1)`), and its true score, for data that factorise per position, is `ã_t p_0^i(v)`, with `ã_t = (α_t − α_1)/(1 − α_t)` (derived). Given this score, the sampler's output follows `p_0` (mathematical test 6 (b); for data that factorise per position, because the last step draws the positions that remain masked from `p_0^i`). Under uniform diffusion with `ε > 0`, the starting distribution deviates from the distribution of `x_1` by at most `L ε` in total variation distance.
- **Tests**: `tests/functional/test_interpolating_analytic.py` (tests 5 and 6 (a); 6 (a) repeats the step of the pure function with the true score from starting states drawn from the enumerated true `p_1`, and compares the frequencies with the data distribution using per-cell binomial standard errors and a Bonferroni correction; a negative control that swaps `ρ` and `1/ρ` fails with the same tolerance) and the sampler tests (test 6 (b)).

### 7.2 Score Euler steps and tau-leaping (no sampler)

DLMKit has no sampler with score Euler steps or tau-leaping. The only sampler for models that output a score directly is the analytic step of section 7.1 (`AnalyticScoreSampler`). This section only writes down the relation (the mathematics) between those methods and this family.

The notation follows sections 2 and 7.1 (`t = 0` is data, `t = 1` is noise, the step is `t → s` with `s < t`, and `h = t − s`). Let the position's current token be `j`, the score `s_y` (with diagonal `s_j = 1`), `S = Σ_z s_z`, and `ρ = α_t/α_s`. The `c = σ̄(t) − σ̄(s)` of section 7.1 is written `Δσ̄` here. For the size of the Euler step, a new symbol `κ` is used, to distinguish it from `c` of section 7.1:

```text
κ = (α_s − α_t)/α_t = e^{Δσ̄} − 1,    1/ρ = 1 + κ,    1 − ρ = κ ρ
```

(derived). `α_s − α_t` can be built from `one_minus_alpha(t) − one_minus_alpha(s)` rather than by subtracting `α`s.

**The reverse rate** (derived from SEDD equation (3) and section 2.2): SEDD equation (3) writes the reverse rate as `Q̄_t(y, x) = (p_t(y)/p_t(x)) Q_t(x, y)`. In the family of section 2.2, the forward rate of `y → j` is `σ(t) π_j`, so the reverse rate of `j → y` (`y ≠ j`) is `σ(t) π_j s_y`. Under absorbing diffusion it is positive only at masked positions (`π_m = 1`), and under uniform diffusion it is `σ(t) s_y / V`.

**The Euler transition** (derived): taking a first-order (Euler) step per position with this reverse rate, with step size `κ`,

```text
M = κ π_j Σ_{y≠j} s_y = κ π_j (S − 1)
E(y | j) = κ π_j s_y  (y ≠ j),    E(j | j) = 1 − M
```

It always sums to 1, and its off-diagonal entries are non-negative.

**The step size** (derived): the proper Euler step with time frozen at `t` uses `h σ(t) = h(−α'_t)/α_t` (SEDD equation (17) has the form `δ + Δt Q_t^tok(·)`). If `α` is affine on the interval of the step, `α_s − α_t = h(−α'_t)`, so `κ = h σ(t)` holds exactly. The log-linear schedule (with `α'_t = −(1 − ε)` constant) is such a case. For a general schedule, `κ − h σ(t) = (α_s − α_t − h(−α'_t))/α_t`, which is `o(h)` (as `h → 0`) if `α` is differentiable at `t`, and at most `K h²/(2α_t)` in absolute value, that is, `O(h²)`, if `α'` is Lipschitz continuous (with constant `K`) on the interval of the step. In either case `κ` is not the frozen Euler step itself, but another quantity that agrees with it to first order. The other candidate, `Δσ̄ = log(1 + κ)`, also agrees to first order, but the agreement under absorbing diffusion below holds only with `κ` (with `Δσ̄`, the unmasking probability under the true score is `Δσ̄ a_t`, which differs from `h/t`). Within the scope of this document (log-linear), `κ` equals the proper Euler step size.

**Relation to the analytic step** (derived, checked numerically): putting `1/ρ = 1 + κ` and `1 − ρ = κρ` into the unclamped weight of section 7.1, `A(y | j) = ŝ_y (ρ δ(j, y) + (1 − ρ) π_j)`, gives

```text
A(y | j) − E(y | j) = κ² ρ π_j S (δ(j, y) − π_y)
```

(the sum of the right-hand side over `y` is 0). For `y ≠ j`, `A = (s_y(1 + κ) − κ π_y S) κ ρ π_j = κ π_j s_y − κ² ρ π_j π_y S`; for `y = j`, expand `A = (1 + κ π_j)(1 − κ ρ π_j S)` and subtract `E(j | j) = 1 + κ π_j − κ π_j S`.

- **Absorbing**: `π = e_m`, so `π_j (δ(j, y) − π_y)` is 0 for every `j` and `y` (`π_j = 0` if `j ≠ m`, and `δ(m, y) = π_y` if `j = m`). So **`A = E` for any non-negative score**. Only the diagonal `ŝ_m = (1 + κ) − κ S = 1 − M = E(m | m)` can be negative (the diagonal's factor is `ρ + (1 − ρ) = 1`, and the off-diagonal factor is `1 − ρ > 0`), and the clamp `max(0, ·)` acts in the same way. The rule at the last step (`s = 0`) that excludes the mask and renormalises also gives, for both, a distribution proportional to `s_v`. For inputs whose normalising sum is positive (inputs that do not raise `ValueError`), the absorbing Euler step is the same distribution as one step of `AnalyticScoreSampler` (the floating-point values are not necessarily the same).
- **Uniform**: `π_y = 1/V`, and the difference is `κ² ρ S (δ(j, y) − 1/V)/V`, second order in `κ`. `A` is the exact reverse kernel under the true score (section 7), so without clamping, `E` is its first-order approximation.
- **Clamping breaks the simple relation under uniform diffusion**: the identity is about the weights before clamping. Example: uniform, `V = 3`, `j = 0`, `κ = 0.5` (`ρ = 2/3`) and the score `(1, 0.01, 0.01)`: `S = 1.02`, and `E = (0.99667, 0.00167, 0.00167)` is not clamped, but `A = (1.03444, −0.01722, −0.01722)` is, and the analytic step stays at `j` with probability 1.

**When the diagonal is negative** (derived): the off-diagonal entries of `E` are non-negative, so only the diagonal can be negative. If `κ π_j = 0` (a non-mask position under absorbing diffusion, or `α_s = α_t`), the position is carried over. For `κ π_j > 0`,

```text
E(j | j) < 0   ⇔   M = κ π_j Σ_{y≠j} s_y > 1
```

holds.

- Absorbing, true score: `Σ_{v≠m} s_v = a_t` (section 6.4), so `M = κ a_t = (α_s − α_t)/(1 − α_t)`, which for log-linear is `h/t ≤ 1` (exactly 1 at the last step). With a learned score, the diagonal is negative when `Σ_v s_v / a_t > t/h` (the last step excludes the mask, so this does not matter there).
- Uniform, an example with the default time sequence: with `ε = 10⁻³`, `V = 27` and 256 evenly spaced steps (`LinearTimeGrid(256, t_end=0)`; `sedd_sampler()` uses `LinearTimeGrid(1024, t_end=1e-5)`), if the data are uniformly distributed, the true score is `s_y = 1` everywhere, and `M = κ (V − 1)/V`. At the first step (`t = 1`, `α_1 = ε`), `κ = (1 − ε)/(256 ε) = 3.90234375`, `M = 3.7578125`, and the diagonal is `−2.7578125`. With the same settings, with 64 and with 256 steps only the first step is negative (with 64 steps the diagonal is `−14.03125`), and with 1,024 steps it is negative nowhere. Clamping and renormalising, as the reference's Algorithm 2 does, moves that position with probability 1, discarding the diagonal probability that the exact kernel keeps. This is not a rounding correction but a large change of the distribution. How often this happens with learned scores is not verified.

**Relation to Campbell's tau-leaping** (derived; the paper was checked in the HTML of the version of section 1): the tau-leaping of Campbell section 4.3 treats the reverse rates and the state `x_t` as constant on `[t − τ, t]`, draws the count of each transition from a Poisson distribution whose mean is `τ` times the reverse rate, and applies all the transitions that occurred at once, at `t − τ`. For unordered data, if the counts in one dimension (position) sum to more than 1, the changes in that dimension are discarded (the original: "we reject changes to x_t^d for any d for which …"). In this family, the per-position Poisson mean is `h σ(t) λ_y` (`λ_y = π_j s_y`, `y ≠ j`), which equals `κ λ_y` for log-linear. The counts are independent Poissons whose sum has mean `M`, so the per-position transition is

```text
T(y | j) = κ λ_y e^{−M}  (y ≠ j),    T(j | j) = 1 − M e^{−M}
```

(the probability of exactly one jump, to `y`; two or more jumps are discarded and the position stays). It is always a probability distribution for `M ≥ 0`. The difference from the unclamped Euler step is `E(y | j) − T(y | j) = κ λ_y (1 − e^{−M}) ≤ κ λ_y M`, that is, `O(κ²)`. `E` replaces `e^{−M}` with its zeroth-order term `1`, so **the per-position Euler step is not the same as Campbell's tau-leaping; they are first-order approximations that differ at second order in one step** (clamping Euler for `M > 1` gives yet another method). The structure across positions, moving all positions independently and simultaneously at the rates at `x_t`, is the same. Under absorbing diffusion, `E` (= the analytic step) unmasks with probability `h/t` under the true score and is exact per position, but `T` unmasks with probability `(h/t) e^{−h/t}`. At the last step, even under the true score, it unmasks only with probability `e^{−1}`, so tau-leaping needs a separate rule for the last step.

**SEDD's "τ-leaping"**: SEDD section 4.1 attributes τ-leaping to Gillespie (2001), and calls the per-position Euler step (equation (17)) τ-leaping, as "performing an Euler step at each position simultaneously". It also calls the Tweedie step of equation (19) "a Tweedie denoiser analogue of τ-leaping", and Theorem 4.2 is named "Tweedie τ-leaping". SEDD's "τ-leaping" refers to moving all positions independently and simultaneously, not to Campbell's construction with Poisson counts and rejection. SEDD cites Campbell et al. for the point that the Euler method can change only one position per step and is inefficient.

**Checks**: the identities above were checked with exact rational arithmetic and in float64 on 2,000 random positions (uniform and absorbing, `V = 2`–`6`) (largest residual `1.4e-14`). Under absorbing diffusion, `E` with clamping and with the last step that excludes the mask, normalised, agreed with the probabilities of `analytic_score_log_probs` on 500 random inputs, with a largest difference of `3.3e-16`. The `V = 3` example and the negative-diagonal example were computed in rational arithmetic, and the formula for tau-leaping's `T` was checked by Monte Carlo (2 million draws). These are scratch checks not included in Appendix A, not library tests. A comparison of the constants of the bound of Campbell Theorem 3 and of the order of tau-leaping's error in this family is not verified. No check against the PDFs was made (only the arXiv HTML of SEDD and Campbell was read).

### 7.3 The remasking posterior (ReMDM)

This section follows ReMDM (Wang, Schiff, Sahoo, Kuleshov, "Remasking Discrete Diffusion Models with Inference-Time Scaling", arXiv:2503.00307, v4 of 2026-02-07, read from the PDF; the HTML was not compared): sections 3–4, equations (2), (4), (6), (7) and (10), Theorem 3.1 with its proof (Appendix A.1, equations (12), (13)), Appendix A.3 (equations (19), (20)) and Algorithms 1–3. Its notation is MDLM's (`z_t` the latent, `x` the clean token, `m` the mask, `α_t` decreasing, `t = 0` the data, `s` the time before `t`), so the time direction and `α_t` are this document's. Its experiments use `α_t = 1 − t` (its Appendix D.1); DLMKit takes `α` from the model's schedule, so with `LogLinearInterpolatingSchedule(eps=ε)` the all-mask end has `α_1 = ε`, not 0. `ReMDMSampler` ([Samplers](concepts/samplers.md#remasking-remdm)) uses these functions.

**The posterior** (equation (6)), per position, under absorbing diffusion with the clean token `x_0 = v ≠ m`:

```text
x_t ≠ m (so x_t = v):  q_σ(x_s | x_t, x_0) = (1 − σ_t) δ(x_s, v) + σ_t δ(x_s, m)
x_t = m:               q_σ(x_s | x_t, x_0) = [α_s − (1 − σ_t) α_t]/(1 − α_t) δ(x_s, v)
                                           + [1 − α_s − σ_t α_t]/(1 − α_t) δ(x_s, m)
```

A decoded token is kept with probability `1 − σ_t` and remasked with probability `σ_t`; it is never replaced by another token (equation (4)). A masked position is revealed with probability `u = (α_s − (1 − σ_t) α_t)/(1 − α_t)`. With `σ_t = 0` this is the posterior (P) of section 3.3 with `π = e_m`, revealed with `(α_s − α_t)/(1 − α_t)` (section 3.5). The process is not Markovian (Appendix A.2). Algorithm 1 replaces `x_0` by the prediction, as section 3.4 does with (A): a revealed position draws its token from `p`; the decoded branch does not depend on the prediction (SUBS's carry-over makes it the current token anyway; on what the draws read, see "The draws" below).

**The marginal is kept** (Theorem 3.1, by induction with equations (12) and (13)). If position `i` is masked at `t` with probability `1 − α_t`, then after the step

```text
P(x_s = m) = (1 − α_t)(1 − u) + α_t σ_t = (1 − α_t) − (α_s − α_t + σ_t α_t) + α_t σ_t = 1 − α_s.
```

The identity involves only `u` and `σ_t`, not the token drawn (derived). So in a sampler that draws the tokens from a prediction with `p(m) = 0` at masked positions, each position's masked indicator follows this two-state chain, and its probability of being masked after the step is `1 − α_s` whatever the prediction is, provided `σ_t` does not depend on the state (as with the two schedules below; the step is tested for this). The identity is checked in exact rational arithmetic in check 8 of Appendix A.

**The bound** (equation (7), derived in Appendix A.3). Both branches must be distributions: for `x_t ≠ m`, `0 ≤ σ_t ≤ 1` (equation (19)); for `x_t = m`, `(α_t − α_s)/α_t ≤ σ_t ≤ (1 − α_s)/α_t` (equation (20)), whose lower end is at most 0 since `α_s ≥ α_t`. So

```text
0 ≤ σ_t ≤ σ_t^max = min{1, (1 − α_s)/α_t}.
```

- At `α_t = 0` (`t = 1` with `ε = 0`, the first step of the paper's experiments) equation (7) is undefined. The masked branch's coefficients are then `α_s` and `1 − α_s` for every `σ_t`, and no position is decoded under the process, so every `σ_t ∈ [0, 1]` gives a valid step. DLMKit takes `σ^max = 1` there (a convention; it changes nothing under the process, derived).
- At `σ_t = σ_t^max = (1 − α_s)/α_t ≤ 1`, `u = (α_s − α_t + 1 − α_s)/(1 − α_t) = 1`: every masked position is revealed, and decoded ones are remasked with probability `(1 − α_s)/α_t` (derived).
- At `s = 0`, `α_0 = 1` (section 2.3) gives `σ^max = 0`: the step to `s = 0` remasks nothing and reveals every masked position, as the last ancestral step of section 3.5 (derived).
- The paper states the range as a condition, not as a rule to clamp to: `remasking_unmask_probability` refuses a `σ` outside `[0, σ^max]` (`ValueError`). It clamps its result to `[0, 1]` only against rounding at `σ = σ^max`.

**Schedules** (section 4.1), for `η ∈ [0, 1]`, both in `[0, σ^max]` (derived):

| Schedule | `σ_t` | Function |
|---|---|---|
| Max-capped ("ReMDM-cap") | `min{η_cap, (1 − α_s)/α_t}`, which is `min{η_cap, σ_t^max}` since `η_cap ≤ 1` | `remask_probability(..., "max_capped")` |
| Rescaled ("ReMDM-rescale") | `η_rescale · σ_t^max` (`η = 1` is the bound) | `remask_probability(..., "rescaled")` |

The paper's confidence-based schedule ("ReMDM-conf") multiplies `σ_t` per position by a softmax over the positions of the negative probability the prediction gave each decoded token when it was decoded; it needs that probability kept per position from the step that decoded it. It is not implemented. Its `σ` depends on the state, so the argument for the marginal above does not apply to it (derived).

**Turning remasking on and off** (section 4.2, equation (10)). Remasking is applied only for `t` in an interval, `σ̃_t = σ_t` there and 0 elsewhere. The "switch" strategy (on for `t ≤ t_switch`) is not implemented. The **loop** strategy has three phases: steps without remasking until `α` reaches a level `α_on`, steps with remasking at `α_s = α_t = α_on` held constant, and steps without remasking from `α_on` to 1. The paper gives it in two forms:

- Algorithm 3 rescales the schedule's time into `[t_on, 1]` over the first `n_phase1` steps, holds `α_t = α_s = α(t_on)` for `n_phase2` steps, and rescales it into `[0, t_on]` afterwards; here `t_on` is a time of the schedule.
- Section 5.1.1 gives the OpenWebText setting as "`t_on = 0.55`, `t_off = 0.05`, `α(t_on) = 0.9`": here `t_on` and `t_off` are positions on the grid of steps and 0.9 is the level held (under `α_t = 1 − t`, `α(0.55)` would be 0.45).

`loop_alpha` takes the second form: for a grid time `τ`, the piecewise-linear function through `(1, α_1)`, `(t_on, α_on)`, `(t_off, α_on)` and `(0, 1)`, with `α_1` the schedule's `α(1)` (`ε`). Under the log-linear schedule, `α` is linear in its time, so this is Algorithm 3 with `n_phase1/T = 1 − t_on`, `n_phase2/T = t_on − t_off` and its schedule time `t_on` the one at which `α = α_on` (derived; check 8 of Appendix A compares `loop_alpha` with the rescaled-time formula as transcribed here from Algorithm 3, so it checks the transcription's consequence, not the paper itself). `ReMDMSampler` evaluates it at both ends of each step (`α_t` at `τ_i`, `α_s` at `τ_{i+1}`), so the steps that cross a phase boundary use the continuous function, and remasks only in the steps whose two ends lie in `[t_off, t_on]`, where `α_s = α_t = α_on`; the other steps use `σ = 0`. It refuses a grid that does not start after `t_on`, does not end before `t_off`, or has no step inside the loop. In the loop, with `α_s = α_t = α`, a masked position is revealed with `u = σ α/(1 − α)` and a decoded one remasked with `σ ≤ min{1, (1 − α)/α}`; the masked fraction `1 − α` is a fixed point, `(1 − α)(1 − u) + α σ = 1 − α`, the case `α_s = α_t` of Theorem 3.1 (derived).

**What is not claimed.** Positions that change in the same step are drawn independently, as in section 3.4, and with remasking the number of changes per step does not vanish as the grid is refined: for a fixed `η`, `σ^max = (1 − α_s)/α_t` does not go to 0 with `t − s`, so a step remasks about `σ α_t L` of `L` positions however small it is (derived). No bound like condition 3 of section 3.4 is derived, and no exactness is claimed for correlated data. If the data factorise over positions, the prediction is the exact per-position marginal and the last step reveals every masked position (`final_step="reveal"` of `ReMDMSampler`; an argmax of the remaining masks is not a draw), the output follows the data exactly: each position's final token is its last draw from that marginal (derived).

**The draws.** `remasking_step(log_probs, xt, unmask_prob, remask_prob, mask_token_id, *, remaskable, generator, dtype)` makes the draws of `ancestral_step`, in the same order and amount: the candidate tokens, then one uniform `U` per position. Every masked position is revealed when `U < u`; a decoded position that `remaskable` marks (a sampler marks the positions it generates, not a prompt's) is remasked when `U < σ`, and any other decoded position keeps its token. With `σ = 0` it is `ancestral_step` bit for bit, generator state included (tested for each `dtype`). As in `ancestral_step`, with the default draws (`dtype` None) a token is drawn at every position and discarded at decoded ones, so a decoded position's prediction is read by the draw (an invalid row, all `−inf`, makes it fail) without changing the result; with a `dtype`, only masked positions' predictions are read.

**Differences from the publishers' released code**, as the maintainers read it for cross-checking (it was not copied):

- It uses `α_t = 1 − t` whatever the schedule's `ε`.
- It decides a step's phase of the loop by the step's grid time `t`, and computes `α_s` with the formula of that phase. So the last step before the loop ends at an `α_s` slightly above `α_on`, and the last step of the loop ends at `α_on` although its `s` is past `t_off`. DLMKit evaluates `loop_alpha` at `s`.
- In the loop it remasks with `η` itself, without the minimum with `σ^max`. This makes no difference for its setting, since `(1 − 0.9)/0.9 > 0.02`.
- It draws one categorical per position over the `V` entries with the mask's probability set, instead of a token and one uniform. The distribution is the same (derived); the draws differ.
- It remasks in every step whose start `t` lies in `(t_off, t_on]`; `ReMDMSampler` remasks in the steps that lie wholly in `[t_off, t_on]`, so on a given grid the two can differ by the step at each boundary.
- It reuses the previous prediction when a step leaves the state unchanged (its network does not read the time). This changes the number of calls, not the distribution; `ReMDMSampler` calls the model at every step.

**Functions** (`dlmkit.functional.masked`): `remask_probability(alpha_s, alpha_t, eta, schedule)`, `remasking_unmask_probability(alpha_s, alpha_t, sigma)`, `remasking_step(...)` and `loop_alpha(times, *, t_on, t_off, alpha_on, alpha_one)`.

## 8. Numerical caveats

The following are the points to handle in the implementation.

- **Cancellation in `1 − α_t` (`α_t → 1`, `t → 0`)**: making `1 − α_t` from `α_t` by subtraction loses relative precision at small `t`. `mdlm_weight`, `unmask_probability`, `a_t` and uniform's `V α_t/(1 − α_t)` all contain `1/(1 − α_t)`. With `LogLinearInterpolatingSchedule`, `1 − α_t = (1 − ε) t` can be computed directly. The family's functions should take `1 − α_t` (or `log α_t` and `log(1 − α_t)`) from the schedule.
- **End points**: the continuous-time loss (section 6, MDLM) is defined at points with `0 < α_t < 1`. For log-linear, the ends are only `t = 0`, and `t = 1` with `ε = 0`.
  - `t = 0` (`α_t = 1`): the ratio `r` and the weight `1/(1 − α_t)` are undefined. Times never draw this point (`UniformTimeSampler` gives `t ≥ eps`).
  - `t = 1` with `ε = 0` (`α_t = 0`): `σ = −α'/α` and some of the uniform ratios diverge, `a_t = 0`, and the absorbing score is 0. For log-linear, the limit of the product `σ a_t = −α'/(1 − α) = 1/t` as `t → 1` is 1 (section 2.3). To use this point in a loss, do not compute it factor by factor; define and use the limit of the product as a formula (for absorbing diffusion, `1 · (−log p(x_0))` with weight 1; for uniform diffusion, 0, as in the next item). Otherwise, exclude this point from the range of times.
  - D3PM's last step in discrete time (section 5) (`α_t = 0` at `t = 1`, `α_s > 0`) can be computed without singularities with (T), (P) and (A). If a non-mask observation is input there under absorbing diffusion, it is handled by the extension of section 3.6 (carry-over).
- **Large ratios as `α_t → 1`**: under uniform diffusion with `x_t ≠ x_0`, `r_{x_0} = (V α_t + 1 − α_t)/(1 − α_t) → ∞`, and `s_y` grows through the term `V a_t p(y)`. `r log s` and `K(r)` become differences of large numbers. Compute in the form `r φ(s/r)` of section 6.3, or in the `log` domain.
- **The uniform bracket as `α_t → 0`**: when the prediction is a normalised distribution over the `V` tokens and the score has the normalised form of section 6.4, `s − r = O(α_t)`, so the bracket `r φ(s/r)` is `O(α_t²)`, and its product with `σ = O(1/α_t)` (for log-linear with `ε = 0`) approaches 0. This is a mathematical limit, not a floating-point guarantee. `φ(u) = u − 1 − log u` suffers cancellation near `u ≈ 1`, so obtain `u − 1` directly (as a closed-form difference), and when `|u − 1|` is small, use the expansion `φ ≈ (u − 1)²/2 − (u − 1)³/3` (in float32 this becomes necessary from about `|u − 1| < 10⁻³`; an estimate).
- **Cancellation of large numbers (absorbing)**: in the proof of section 6.5, `−a_t log a_t` and `+a_t log a_t` cancel. At `t = 10⁻³`, `a_t ≈ 1000` and `a_t log a_t ≈ 6900`. In check 1 of Appendix A, computed term by term in float64, the relative error was `9.5e-14`.
- **What to compute and what to compare (tests of the absorbing identity)**: computing the absorbing objective in the simplified form of section 6.5, `−α'/(1 − α) · (−log p(x_0))`, gives the score entropy **for an exactly normalised distribution**, not the value of the literal formula (with the second term `σ a_t (Σ p − 1)`) applied to the floating-point-normalised `exp(log_probs)`. DLMKit's implementation uses this simplified form (by the rules of section 3.6, `Σ_{v≠m} p(v) = 1` can be assumed), and the identity test is to compare "the score entropy objective in the simplified form" with `MDLMObjective`. If a generic implementation of the literal formula (code shared with uniform diffusion) is also used for absorbing diffusion in the comparison, the two differ by the second term.
- **How the tolerances are decided**: a fixed relative `1e-5` has no basis. The `5.64e-05` observed in Appendix A is a value in one setting, neither an upper nor a lower bound. No closed-form constant is given; use the following procedure instead.
  1. **The float64 identity test**: compare the implementation of the simplified form with `MDLMObjective` on float64 inputs (`log_probs` renormalised in float64). They are mathematically equal, so make the tolerance a small value that allows only for rounding. The basis is observation: the largest per-sequence relative error, `9.52e-14`, in check 1 of Appendix A (512 sequences, `V = 6`), and the largest absolute error, `5.68e-14`, in an independent check (520 masked positions). From these, use for example `atol = 1e-12` and `rtol = 1e-12` in the form `|a − b| ≤ atol + rtol·|b|`. This is a choice based on observation, not a derived bound. If `V` or `L` is made larger, observe again with the same comparison and decide.
  2. **The float32 test**: compare the objective computed in float32 with a reference value computed in float64 **from the same float32 inputs**. Take as the tolerance the sum of (i) the normalisation residual `|Σ_v p(v) − 1|`, measured on that input's float32 probabilities, multiplied by the weight `w_t = −α'/(1 − α)` and summed over positions (when the literal formula is compared; this term is 0 for the simplified form), and (ii) a rounding estimate `k · V · u_32 · Σ_{masked} w_t (|log p(x_0)| + 1)` (`u_32 = 2⁻²⁴`; the accumulated error of a sum of `V` terms is taken to be proportional to `V`, and `k` is a small integer; decide it by measurement to fit the order of computation of the implementation, and write it in the docstring). This procedure is a rule for implementers to follow, not a proven bound.
  3. Include in both tests cases with a small loss (few masks, `p(x_0) ≈ 1`), and cases with `t` at the `eps` end and at the 1 end. When the loss is small, the relative error is not meaningful, so the absolute part `atol` takes effect.
- **Underflow of `exp(log_probs)`**: the softmax of finite logits is mathematically positive, but `exp(log_probs)` can be 0 in floating point. Take `−log p(x_0)` directly from `log_probs`, and build `log s_y` in the `log` domain, as `log a_t + log_probs`. Convert to probabilities only where a sum is needed. Return `+∞` only when `log_probs` is truly `−inf` and the forward rate is positive, and take the contribution of positions with rate 0 as 0 (section 6.4).
- **`torch.where` does not stop the computation of the inactive branch**: `torch.where(cond, f(x), 0)` computes `f(x)` also for the elements where `cond` is false, and if `0/0` or `0·∞` arises there, the value can be dropped, but `nan` enters the gradient in the backward pass. **Before** a division, a `log` or a product, replace the inputs of invalid elements with safe values (compute after `x_safe = torch.where(cond, x, 1)`, and drop the result with `where` at the end). `torch.xlogy(r, s)` gives 0 for `r = 0`, but check the gradient at `s = 0` too. Test that not only the values but also the gradients are finite (include end times and elements outside the support in the tests of "finite gradients").
- **`0/0` ratios**: in (S), drop the terms of the `v` with `q(x_t^i | v) = 0` (non-mask positions under absorbing diffusion) before the division, by the method above. Do not compute (P) either for pairs with `q(x_t | x_0) = 0`. Under the rules of section 3.6, such pairs do not occur at positions where the score is computed.
- **Starting from all masks**: with `α_1 = ε > 0`, the all-mask state is not the whole marginal at `t = 1` (the docstring of `MaskedAncestralSampler`). Use the same convention when handling absorbing diffusion in a generic sampler. Under uniform diffusion the marginal at `t = 1` is `ε e_{x_0} + (1 − ε) π`, and starting from `π` leaves a difference of at most `L ε` in total variation distance (section 3.4).
- **The quantity that the metric `diffusion_loss` of `MDLMObjective` represents**: `t` is drawn from `[10⁻³, 1]` with `UniformTimeSampler(eps=1e-3)`, so `diffusion_loss` is an estimate of **the mean of the integrand over that range**, `(1/(1 − 10⁻³)) ∫_{10⁻³}^1 (…) dt`, and does not include the prior term. With `e = 10⁻³`, the integrand `f` and `A = (1 − e)⁻¹ ∫_e^1 f dt`, `A(1 − e) = ∫_e^1 f`, so `A − ∫_0^1 f dt = e·A − ∫_0^e f dt` (derived; checked in check 7 of Appendix A for `f(t) = 1/(t + 10⁻⁴)`, which is concentrated near `t = 0`; in this example the difference is about −26% of `∫_0^1 f`). The difference is decided by how much of the model's loss is concentrated near `t = 0`; its size depends on the model and has not been checked. The prior term is infinite with `LogLinearInterpolatingSchedule(eps=1e-3)` and an all-mask prior (section 5.1), and `ε log K` with the leaked prior of MD4 Appendix E (`10⁻³ × log 27 ≈ 0.0033` nats/character with text8's `K = 27`; derived, not a run result). So this value is not an estimate of an upper bound on the negative log-likelihood of a generative model with an all-mask prior (which is why the metric is named `diffusion_loss`, and `diffusion_loss_bits` in bits). MD4 Appendix J.1 and SEDD Appendix C.1 also leave the end terms out of their reported values, as small. When it is set beside D3PM's bound (which includes the prior term), write in the results document which value includes which terms.

## 9. Published text8 numbers

All numbers were copied from the tables of the versions of section 1. The unit is bits per character (BPC), and `≤` indicates an upper bound.

| Method | Value | Source | Split | Model | Training | Sequence length | Notes |
|---|---|---|---|---|---|---|---|
| D3PM uniform (`L_vb`, cosine, `T = 1000`) | `≤ 1.61 ± 0.02` | D3PM Table 1 | Test (whole) | 12-layer Transformer, 70 million parameters (Appendix B.2) | 1 million steps, batch 512 (Appendix B.2) | 256 | Two seeds. Also `≤ 1.61` in Table 5. `L_{λ=0.01}` is `≤ 1.91` (Table 5) |
| D3PM absorbing (`L_{λ=0.01}`, mutual information = `1/(T − t + 1)`, `T = 1000`) | `≤ 1.45 ± 0.02` | D3PM Table 1 (labelled "D3PM mask") | Test (whole) | As above | As above | 256 | Two seeds. Table 5 has `≤ 1.44` (`L_{λ=0.01}`) and `≤ 1.47` (`L_vb`). Evaluated with 256 steps, `≤ 1.47 ± 0.03` (Table 1) |
| SEDD Uniform | `≤ 1.47` | SEDD Table 2 | Test (Appendix C.6) | Matched to Austin et al.'s hyperparameters. 5–10% more parameters, for the time conditioning (section 5.1). The number of parameters is not verified | The number of steps is not verified. Batch 512 (Appendix C.3, "all models") | Not verified (it only says that contiguous subsequences are sampled, following Austin et al.; section 5.1) | The likelihood is a Monte Carlo estimate with 1000 times (Appendix C.6). The schedule and the uniform scale are not verified |
| SEDD Absorb | `≤ 1.39` | SEDD Table 2 | Test (Appendix C.6) | As above | As above | Not verified | As above |
| MDLM | None | MDLM v2, v1 | — | — | — | — | The word "text8" does not appear in the text or the appendices of the v1 and v2 PDFs |
| MD4 | `≤ 1.37` | MD4 Table 2 (the text refers to it as "Tab. 3") | Test | 12 layers, 12 heads, hidden dimension 784 (as written in Appendix J.1). The number of parameters is not verified | 1 million steps, batch 512 (Appendix J.1) | 256 | Continuous-time ELBO. The reconstruction and prior terms are left out as small (Appendix J.1). `α_t = (1 − 2ε)(1 − t) + ε`, `ε = 10⁻⁴` |
| GenMD4 | `≤ 1.34` | MD4 Table 2 | Test | As above | As above | 256 | A state-dependent schedule (outside the scope of this document) |

- The D3PM rows of SEDD Table 2 and MD4 Table 2 (`≤ 1.61`, `≤ 1.45`) cite the values of D3PM Table 1.
- Ou and Campbell report no text8 values (checked by searching the text and the appendices).
- D3PM Appendix B.2 writes the text8 split as "90000000/5000000/500000 train-test-validation" (as written).
- All are test-set values. D3PM's are discrete-time bounds and SEDD's and MD4's continuous-time bounds, and as section 5.4 says, they are not bounds on the same quantity.

## 10. Results of checking against the code

| Code | Paper | Result |
|---|---|---|
| `mask_tokens`, `MaskedDiffusion.corrupt` | MDLM equation (6) (`π = e_m`) | Agrees |
| `mdlm_weight` = `−α'/(1 − α)` | MDLM equation (12), MD4 equation (4), the weight `σ e^{−σ̄}/(1 − e^{−σ̄})` of Ou equation (3.5) | Agrees |
| `masked_nll` and `MDLMObjective` | The one-point estimate of MDLM equation (12), divided by the number of tokens | The computation agrees with the integrand of MDLM equation (12). The metric `diffusion_loss` is an estimate of the mean of the integrand over `t ∈ [10⁻³, 1]`, and does not include the prior term (infinite with an all-mask prior and `α_1 > 0`), so it is not an upper bound on the negative log-likelihood (section 8) |
| `unmask_probability`, `ancestral_step`, `MaskedAncestralSampler` | MDLM equations (8), (9), Ou equation (D.8) | Agrees (section 3.5). With predictions that put probability on the mask, the mask token can remain at the last step |
| `subs_log_probs` | MDLM section 3.2.3 (zero masking, carry-over unmasking) | Agrees. It normalises in float32, so when the identity of section 6.5 is checked numerically, mind the error described in section 8 |
| `LogLinearInterpolatingSchedule` | SEDD Appendix C.1 (with the typo read as corrected), MDLM equation (92) | Agrees |
| `remask_probability`, `remasking_unmask_probability`, `remasking_step`, `loop_alpha`, `ReMDMSampler` | ReMDM equations (6), (7), section 4.1, section 4.2 and Algorithms 1, 3 | Agrees (section 7.3), with DLMKit's convention `σ^max = 1` at `α_t = 0` and `loop_alpha` in the second form of the paper's loop. One registered comparison with the paper's published numbers has been run, at `T = 128` with `eta = 0.04` (max-capped) and `top_p = 0.9` on the converted `mdlm-owt` checkpoint: all four (row, metric) pairs of Gen PPL and entropy, for this sampler and `MaskedAncestralSampler`, are not reproduced ([Result of the registered run with 128 steps](concepts/evaluation/benchmarks.md#result-of-the-registered-run-with-128-steps)); in an exploratory follow-up made afterwards, the publisher's code as published, run here, gave values close to both published rows; computing its nucleus filter in float64 instead of bfloat16 changed its Gen PPL by the paired ratios 1.420 and 1.372, to values 2.8% and 5.2% below DLMKit's registered runs, and with DLMKit's nucleus rule in place of the publisher's as well, slightly above them (0.6% and 1.8%); how the paper's numbers were produced is not known ([Follow-up](concepts/evaluation/benchmarks.md#follow-up-the-publishers-code-at-the-pinned-revision-exploratory-not-pre-registered)). It concerns these settings only and does not show that the sampler equals or differs from the publisher's code |
| `plug_in_log_probs`, `plug_in_log_score` | UDLM equations (15), (18), Appendix C.1; Duo equations (5), (17) | Agrees (sections 3.7 and 6.12), within the bounds of the tests, with the opposite sign for Duo equation (17) as printed |
| `PlugInParameterization` with `InterpolatingAncestralSampler`, `DiscreteTimeLikelihoodBound`, `ScoreEntropyObjective(score_from="log_score")` and `ScoreEntropyLikelihoodBound` | UDLM equations (14), (15), (18) | Agrees (sections 3.7 and 6.12), within the float32 bounds of the tests on a tiny model. No published number is compared |
| `InterpolatingAncestralSampler`'s `final_step` (`"stop"`, `"denoise"`, `"greedy"`) | UDLM equation (15); Duo equation (5) and section 3.3 (Greedy-Tail); the publishers' final steps as read in their code (section 3.7) | Agrees with equation (15) at every step, and with the argmax of the last call's logits, within the float32 bounds of the tests on a tiny model (section 3.7). No published number is compared |

No code was found whose mathematical computation disagrees with the papers.

## 11. Out of scope

The guarantees of this document are only for log-linear `α_t = 1 − (1 − ε)t` (`0 ≤ ε < 1`). For other schedules, no formula or test of this document makes any claim. To use them, at least the following must be added.

| Schedule | Example | What must be added |
|---|---|---|
| A flat segment with `α = 1` at positive times | `α_t = 1` for `t ≤ t₀` | On the flat segment neither the forward nor the reverse process does anything (the transition with `α_t = α_s = 1` is the identity). (A) and (S) violate the support condition, since `q(x_t | v) = δ`, so define the reverse step on that segment separately as carry-over, and exclude from the range of times the segment on which the weight `1/(1 − α_t)` of the continuous-time loss is undefined |
| Reaches `α = 0` at `t < 1` | `α_t = max(0, 1 − 2t)` | The transitions after `α_s = 0` are not determined by the marginals (`0/0`), so a convention for the forward and reverse processes on that segment (for example, staying at `π` afterwards), and an end convention that handles the divergence of `σ` (the cumulative rate becomes infinite at a finite time) |
| `α_0 < 1` | SEDD's geometric as printed (`α_0 = e^{−10⁻⁵}`), MD4's text8 (`α_0 = 1 − ε`) | Separate the latent at time 0 from the clean data, and provide a distribution that recovers the clean data and a reconstruction term of the bound. The proper reverse step to time 0 under absorbing diffusion keeps the mask with probability `(1 − α_0)/(1 − α_t)`, so define a forced reveal or a reconstruction distribution. MD4 Appendix J.1 leaves this term out of its reported values, as small |
| A strictly decreasing schedule, differentiable on `(0, 1)`, other than log-linear | `α_t = √(1 − t)`, `α(t) = 1 − (4/3)((t − 1/2)³ + 1/8)` | (1) An end convention: the limit of the weight `−α'_t/(1 − α_t)` as `t → 1` is not necessarily finite (it diverges for `α_t = √(1 − t)`), so state the behaviour at the end as an assumption, or exclude the end from the range of times. (2) Conditions for convergence: show the convergence of the discrete sums of section 5.3 for that schedule's `d(−α_t)`, with a dominating function or regularity conditions. (3) A convention for times with rate 0: at a time with `α'_t = 0` (`t = 1/2` in the second example), the forward rate at masked positions is also 0, so apply "the contribution of positions with rate 0 is 0" of section 6.4 to masked positions too, and restrict `+∞` to positions with a positive rate |
| `α` has points where it is not differentiable | Piecewise-linear schedules | Define the rate `σ` by the derivative almost everywhere (absolute continuity) and local integrability, and interpret the continuous-time loss in that sense. D3PM's discrete-time bound does not use derivatives, so it can be used as it is |

## Appendix A: Numerical checks

The following script is run by `tests/test_docs.py` (which runs the Python blocks of this document in order, in one namespace). The numbers cited in the sections above are the output of this script.

The script starts with an `exp` of one element, whose result is not used. Where PyTorch computes `exp` and `log` of float64 CPU tensors with Intel MKL, the first such call of a process can return less accurate values for the elements of some threads when several threads make it at once ([pytorch/pytorch#209450](https://github.com/pytorch/pytorch/issues/209450) attributes this to a race in MKL's detection of the CPU). Measured with torch 2.15.0 on a CPU with AVX-512 and 28 threads, the first call had relative errors up to 3.3e-9 (`exp`) and 3.2e-11 (`log`) in some processes, often with the CPU build and, for `exp`, rarely with the CUDA build (`log` was not measured there); the calls after it were accurate to 2.2e-16. Without the extra call, the first one is in the float64 normalisation of check 1. With the CPU build, `max |DWDSE - MDLM| / MDLM` of its float64 case then exceeded 1e-12 in 40 of 60 fresh processes (30 with 6 threads, 30 with 28), and its largest value was 1.7e-9; with the extra call it exceeded 1e-12 in none of 60. A tensor of one element is computed by one thread, so MKL is initialised before several threads use it.

The tolerance of check 1, 1e-12, is not a bound derived from the arithmetic; it leaves a margin above the observed round-off. When MKL is initialised first, the largest relative difference is 9.52e-14, about a tenth of the tolerance. It occurs in a sequence with one masked position, where `-log p(x_0)` is 2.8e-3 and `|sum_v p(v) - 1|` is 2.2e-16. In exact arithmetic, a normalisation residual changes the relative difference of such a sequence by `|sum_v p(v) - 1| / (-log p(x_0))`, here 8.0e-14, which is close to the observed difference. This estimate leaves out the rounding in the computation of the two losses themselves.

```python
import itertools
import math

import torch

from dlmkit.processes import MaskedDiffusion
from dlmkit.schedules import LogLinearInterpolatingSchedule
from dlmkit.functional.masked import (
    masked_nll,
    mdlm_weight,
    subs_log_probs,
    unmask_probability,
)

f64 = torch.float64
torch.ones(1, dtype=f64).exp()  # initialise MKL's vector math on one thread, see above


def marginal(alpha, pi):
    """q(x_t = y | x_0 = v) as a [..., V(v), V(y)] matrix: alpha I + (1 - alpha) pi."""
    eye = torch.eye(pi.shape[-1], dtype=f64)
    a = alpha[..., None, None]
    return a * eye + (1 - a) * pi


def posterior(alpha_s, alpha_t, pi):
    """q(x_s = k | x_t = j, x_0 = v) as a [V(v), V(j), V(k)] tensor (nan where q(j|v) = 0)."""
    step = marginal(alpha_t / alpha_s, pi)  # [k, j]: q(x_t = j | x_s = k)
    q_s = marginal(alpha_s, pi)  # [v, k]
    q_t = marginal(alpha_t, pi)  # [v, j]
    joint = q_s[:, None, :] * step.T[None, :, :]  # [v, j, k]
    return joint / q_t[:, :, None]


def derived_score(probs, xt, alpha, pi):
    """s_y = sum_v p(v) q_t(y|v) / q_t(x_t|v) per position, [B, L, V].

    Terms with q_t(x_t|v) = 0 are dropped: such v cannot be the clean token.
    """
    q = marginal(alpha, pi)  # [B, V(v), V(y)]
    q_xt = torch.gather(q, 2, xt[:, None, :].expand(-1, q.shape[1], -1))  # [B, v, L]
    q_xt = q_xt.transpose(1, 2)  # [B, L, v]
    w = torch.where(q_xt > 0, probs / q_xt.clamp_min(1e-300), 0.0)  # [B, L, v]
    return torch.einsum("blv,bvy->bly", w, q)


def dwdse(probs, x0, xt, alpha, alpha_prime, pi):
    """Diffusion-weighted denoising score entropy per sequence (SEDD eq. 10 integrand)."""
    sigma = -alpha_prime / alpha  # d sigma_bar / dt
    q = marginal(alpha, pi)
    rows = q[torch.arange(len(x0))[:, None], x0]  # [B, L, y]: q_t(y | x0)
    r = rows / rows.gather(-1, xt[..., None])  # q_t(y|x0) / q_t(x_t|x0)
    s = derived_score(probs, xt, alpha, pi)
    k = torch.xlogy(r, r) - r  # K(a) = a log a - a, K(0) = 0
    terms = s - torch.xlogy(r, s) + k
    not_xt = torch.ones_like(terms, dtype=torch.bool).scatter(-1, xt[..., None], False)
    rate = sigma[:, None] * pi[xt]  # forward rate from any y != x_t into x_t
    per_pos = torch.where(not_xt, terms, 0.0).sum(-1)
    return torch.where(rate > 0, rate * per_pos, 0.0).sum(-1)


# 1. The identity on absorbing diffusion, with the library's MDLM pieces.
V, MASK, B, L = 6, 5, 512, 8
gen = torch.Generator().manual_seed(0)
schedule = LogLinearInterpolatingSchedule(eps=1e-3)
process = MaskedDiffusion(schedule, MASK)
pi_abs = torch.zeros(V, dtype=f64)
pi_abs[MASK] = 1.0
x0 = torch.randint(0, MASK, (B, L), generator=gen)
ends = torch.tensor([1e-3, 1.001e-3, 0.5, 1.0 - 1e-6, 1.0], dtype=f64)
t = torch.cat(
    [ends, 1e-3 + (1 - 1e-3) * torch.rand(B - len(ends), generator=gen, dtype=f64)]
)
xt = process.corrupt(x0, t, generator=gen).state.x
logits = 3 * torch.randn(B, L, V, generator=gen, dtype=f64)
alpha, alpha_prime = schedule.alpha(t), schedule.alpha_prime(t)
log_p32 = subs_log_probs(logits, xt, MASK).to(f64)  # SUBS computes in float32
for name, log_p in (
    ("SUBS (float32 normalisation)", log_p32),
    ("SUBS (renormalised in float64)", log_p32 - log_p32.logsumexp(-1, keepdim=True)),
):
    mdlm = mdlm_weight(alpha, alpha_prime) * masked_nll(log_p, x0, xt, MASK)
    se = dwdse(log_p.exp(), x0, xt, alpha, alpha_prime, pi_abs)
    rel = ((se - mdlm).abs() / mdlm.abs().clamp_min(1e-300)).max().item()
    print(f"{name}: max |DWDSE - MDLM| / MDLM = {rel:.2e} over {B} sequences")
assert rel < 1e-12  # the float64-normalised case

# Without the zero mask probability the two differ by sigma * a * p(mask) per
# masked position (a = alpha / (1 - alpha)).
log_p_plain = logits.log_softmax(-1)
mdlm_plain = mdlm_weight(alpha, alpha_prime) * masked_nll(log_p_plain, x0, xt, MASK)
se_plain = dwdse(log_p_plain.exp(), x0, xt, alpha, alpha_prime, pi_abs)
p_mask = log_p_plain.exp()[..., MASK]
gap = (mdlm_weight(alpha, alpha_prime)[:, None] * p_mask * (xt == MASK)).sum(-1)
rel_plain = (
    ((mdlm_plain - se_plain - gap).abs() / mdlm_plain.clamp_min(1e-300)).max().item()
)
print(f"plain softmax: max |MDLM - DWDSE - sum w p(mask)| / MDLM = {rel_plain:.2e}")
assert rel_plain < 1e-12 and (mdlm_plain - se_plain).min() >= 0

# 2. Marginal, one-step transition and posterior of the family, for both priors.
K = 4
pi_uni = torch.full((K,), 1 / K, dtype=f64)
pi_msk = torch.zeros(K + 1, dtype=f64)
pi_msk[K] = 1.0
a_s, a_t = torch.tensor(0.7, dtype=f64), torch.tensor(0.3, dtype=f64)
for pi in (pi_uni, pi_msk):
    chained = marginal(a_s, pi) @ marginal(a_t / a_s, pi)  # sum_k q(k|v) q(j|k)
    assert torch.allclose(chained, marginal(a_t, pi), atol=1e-15)
    post = posterior(a_s, a_t, pi)
    ok = marginal(a_t, pi) > 0  # (v, j) pairs that can occur
    assert torch.allclose(post.sum(-1)[ok], torch.ones(int(ok.sum()), dtype=f64))
post = posterior(a_s, a_t, pi_msk)
assert torch.isclose(post[0, K, 0], unmask_probability(a_s, a_t))  # MDLM eq. 8
assert torch.isclose(post[0, K, K], (1 - a_s) / (1 - a_t))


# 3. Concrete score from the x0 posterior, against enumeration (L = 3).
def enumerate_check(pi, data_tokens, alpha_t):
    n = pi.shape[0]
    gen3 = torch.Generator().manual_seed(1)
    seqs = list(itertools.product(range(data_tokens), repeat=3))
    p0 = torch.rand(len(seqs), generator=gen3, dtype=f64)
    p0 /= p0.sum()
    q = marginal(alpha_t, pi)
    states = list(itertools.product(range(n), repeat=3))
    lik = torch.tensor(
        [[q[a, x] * q[b, y] * q[c, z] for (a, b, c) in seqs] for (x, y, z) in states],
        dtype=f64,
    )  # [state, seq]
    pt = lik @ p0
    worst = 0.0
    for si, state in enumerate(states):
        if pt[si] == 0:
            continue
        post_seq = lik[si] * p0 / pt[si]
        for i in range(3):
            post_i = torch.zeros(n, dtype=f64)  # p(x0^i | x_t)
            for qi, seq in enumerate(seqs):
                post_i[seq[i]] += post_seq[qi]
            for y in range(n):
                # The identity needs q(y | v) > 0 only where q(x_t^i | v) > 0.
                covered = bool(
                    ((q[:data_tokens, y] == 0) | (q[:data_tokens, state[i]] > 0)).all()
                )
                if y == state[i] or not covered:
                    continue
                other = list(state)
                other[i] = y
                true = pt[states.index(tuple(other))] / pt[si]
                num = (post_i * q[:, y] / q[:, state[i]]).nan_to_num(0.0)
                worst = max(worst, abs(true.item() - num.sum().item()))
    return worst


err_uni = enumerate_check(pi_uni, K, a_t)
err_abs = enumerate_check(pi_msk, K, a_t)
print(
    f"score from the x0 posterior vs enumeration: uniform {err_uni:.1e}, absorbing {err_abs:.1e}"
)
assert err_uni < 1e-12 and err_abs < 1e-12

# Closed form of the derived score for uniform diffusion (y != x_t):
# s_y = 1 + V a p(y) - V alpha / (V alpha + 1 - alpha) p(x_t), a = alpha / (1 - alpha).
a_u = torch.tensor([0.9, 0.3, 1e-3], dtype=f64)
p_u = torch.rand(3, 2, K, generator=gen, dtype=f64)
p_u /= p_u.sum(-1, keepdim=True)
xt_u = torch.randint(0, K, (3, 2), generator=gen)
s_u = derived_score(p_u, xt_u, a_u, pi_uni)
p_xt = p_u.gather(-1, xt_u[..., None])
closed = (
    1
    + K * (a_u / (1 - a_u))[:, None, None] * p_u
    - (K * a_u / (K * a_u + 1 - a_u))[:, None, None] * p_xt
)
off = torch.ones_like(s_u, dtype=torch.bool).scatter(-1, xt_u[..., None], False)
assert torch.allclose(s_u[off], closed[off], rtol=1e-13)

# 4. Reverse step: the posterior mixture is exact with the exact posterior;
# the plug-in form q(x_s | x_t, x0 = p) of D3PM eq. 4 / MDLM eq. 7 is not (uniform).
p0 = torch.tensor([0.5, 0.3, 0.15, 0.05], dtype=f64)
q_s, q_t = marginal(a_s, pi_uni), marginal(a_t, pi_uni)
step = marginal(a_t / a_s, pi_uni)  # [k, j]
true_rev = (p0 @ q_s)[:, None] * step / (p0 @ q_t)[None, :]  # [k, j]: q(x_s=k | x_t=j)
x0_post = p0[:, None] * q_t / (p0 @ q_t)[None, :]  # [v, j]: q(x0=v | x_t=j)
post = posterior(a_s, a_t, pi_uni)  # [v, j, k]
mixture = torch.einsum("vj,vjk->kj", x0_post, post)
plug_w = x0_post * q_t  # plug-in weights p(v) q(x_t|v), renormalized
plug = torch.einsum("vj,vjk->kj", plug_w / plug_w.sum(0), post)
err_mix = (mixture - true_rev).abs().max().item()
err_plug = (plug - true_rev).abs().max().item()
print(
    f"one reverse step, uniform, exact x0 posterior: mixture {err_mix:.1e}, plug-in {err_plug:.3f}"
)
assert err_mix < 1e-15 and err_plug > 1e-2

# 5. Tweedie tau-leaping (SEDD eq. 19) with the derived score = posterior mixture.
for pi, support in ((pi_uni, K), (pi_msk, K)):
    n = pi.shape[0]
    d_sigma = torch.log(a_s / a_t)  # sigma_bar(t) - sigma_bar(s)
    fwd = marginal(a_t / a_s, pi).T  # column convention: fwd[a, b] = q(x_t=a | x_s=b)
    rank_one = pi[:, None] * torch.ones(n, dtype=f64)  # pi 1^T
    back = (
        torch.exp(d_sigma) * torch.eye(n, dtype=f64)
        + (1 - torch.exp(d_sigma)) * rank_one
    )
    probs = torch.zeros(n, dtype=f64)
    probs[:support] = torch.rand(support, generator=gen, dtype=f64)
    probs /= probs.sum()
    for j in range(n):
        q_tj = marginal(a_t, pi)[:, j]
        if (probs * (q_tj > 0)).sum() == 0:
            continue
        p_j = torch.where(q_tj > 0, probs, 0.0)
        p_j /= p_j.sum()
        s = (p_j[:, None] * marginal(a_t, pi) / q_tj.clamp_min(1e-300)[:, None]).sum(0)
        tweedie = (back @ s) * fwd[j]
        mix = torch.einsum(
            "v,vk->k", p_j, posterior(a_s, a_t, pi)[:, j].nan_to_num(0.0)
        )
        assert torch.allclose(tweedie, mix, atol=1e-14)
print("Tweedie step with the derived score equals the posterior mixture: ok")

# 6. D3PM's absorbing schedule beta_i = 1 / (T - i + 1) gives alpha_i = 1 - i / T.
T = 1000
i = torch.arange(1, T + 1, dtype=f64)
alpha_d3pm = torch.cumprod(1 - 1 / (T - i + 1), 0)
err_sched = (alpha_d3pm - (1 - i / T)).abs().max().item()
print(f"D3PM absorbing schedule vs 1 - i/T: max abs diff {err_sched:.1e}")
assert err_sched < 1e-12

# 7. The average over [e, 1] differs from the integral over [0, 1] by
# e * A - int_0^e f, here for an integrand concentrated near t = 0.
e, c = 1e-3, 1e-4


def integral(lo, hi):
    """Integral of f(t) = 1 / (t + c) over [lo, hi]."""
    return math.log((hi + c) / (lo + c))


A = integral(e, 1) / (1 - e)
full = integral(0, 1)
assert abs((A - full) - (e * A - integral(0, e))) < 1e-12
print(
    f"truncated average minus full integral: {A - full:.4f} ({(A - full) / full:.1%})"
)

# 8. The remasking posterior (section 7.3): exact rational checks of the
# bound and of the kept marginal, the functions against them in float64,
# and loop_alpha against the rescaled time of Algorithm 3 as transcribed
# below (not against the paper itself) under the log-linear schedule.
from fractions import Fraction

from dlmkit.functional.masked import (
    loop_alpha,
    remask_probability,
    remasking_unmask_probability,
)

worst = 0.0
grid = [Fraction(k, 20) for k in range(21)]
for alpha_t in grid[:-1]:
    for alpha_s in (a for a in grid if a >= alpha_t):
        bound = (
            Fraction(1) if alpha_t == 0 else min(Fraction(1), (1 - alpha_s) / alpha_t)
        )
        a_s = torch.tensor(float(alpha_s), dtype=f64)
        a_t = torch.tensor(float(alpha_t), dtype=f64)
        got_bound = remask_probability(a_s, a_t, 1.0, "rescaled").item()
        worst = max(worst, abs(got_bound - float(bound)))
        for k in range(5):
            sigma = bound * Fraction(k, 4)
            reveal = (alpha_s - (1 - sigma) * alpha_t) / (1 - alpha_t)
            assert 0 <= reveal <= 1 and 0 <= sigma <= 1
            assert (1 - alpha_t) * (1 - reveal) + alpha_t * sigma == 1 - alpha_s
            # sigma as the functions compute it (a float of the exact bound
            # may exceed the computed one by rounding, and is then refused).
            got = remasking_unmask_probability(
                a_s, a_t, torch.tensor(got_bound * k / 4, dtype=f64)
            ).item()
            worst = max(worst, abs(got - float(reveal)))
print(
    f"remasking posterior: exact identities hold; float64 functions within {worst:.1e}"
)

eps, t_on, t_off, alpha_on = 1e-3, 0.55, 0.05, 0.9
tau = torch.linspace(1, 0, 2001, dtype=f64)
u_on = (1 - alpha_on) / (1 - eps)  # the schedule time at which alpha = alpha_on
u = torch.where(
    tau > t_on,
    1 - (1 - tau) * (1 - u_on) / (1 - t_on),
    torch.where(tau < t_off, tau * u_on / t_off, torch.full_like(tau, u_on)),
)
algorithm_3 = LogLinearInterpolatingSchedule(eps=eps).alpha(u)
ours = loop_alpha(tau, t_on=t_on, t_off=t_off, alpha_on=alpha_on, alpha_one=eps)
print(
    f"loop_alpha vs Algorithm 3's rescaled time: max abs diff {(ours - algorithm_3).abs().max():.1e}"
)
```

Output (CPU, torch 2.15.0, this repository's code; re-run on 6 December 2026 with the same output; the last two lines, of check 8, added on 14 December 2026, when the earlier lines were again the same):

```text
SUBS (float32 normalisation): max |DWDSE - MDLM| / MDLM = 5.64e-05 over 512 sequences
SUBS (renormalised in float64): max |DWDSE - MDLM| / MDLM = 9.52e-14 over 512 sequences
plain softmax: max |MDLM - DWDSE - sum w p(mask)| / MDLM = 5.92e-15
score from the x0 posterior vs enumeration: uniform 4.4e-16, absorbing 5.6e-17
one reverse step, uniform, exact x0 posterior: mixture 1.1e-16, plug-in 0.166
Tweedie step with the derived score equals the posterior mixture: ok
D3PM absorbing schedule vs 1 - i/T: max abs diff 6.1e-16
truncated average minus full integral: -2.3911 (-26.0%)
remasking posterior: exact identities hold; float64 functions within 1.1e-15
loop_alpha vs Algorithm 3's rescaled time: max abs diff 2.2e-16
```
