# The mathematics of continuous diffusion

This document writes down the formulas that DLMKit's continuous-diffusion components follow: the Gaussian process and its two schedules, the `x_0` prediction and the velocity, the loss of Gaussian embedding diffusion and its weighting, the ancestral sampler, the probability-flow ODE sampler, embedding and rounding, and the flow of ELF (Embedded Language Flows) with its objective and sampler. Each formula is the one the code computes; it is derived from the papers and then checked against the code, and where the library differs from a paper, the difference is stated. The formulas are in pure functions of `dlmkit.functional.gaussian`. The discrete components are described in [The mathematics of discrete diffusion](discrete-diffusion.md).

**Scope of this document**: the formulas are stated for the two schedules the library implements, `CosineGaussianSchedule` (`α(t) = cos(πt/2)`, `σ(t) = sin(πt/2)`) and `LinearGaussianSchedule(noise_scale=c)` (`α(t) = 1 − t`, `σ(t) = c t`, `c > 0`). Statements that hold for any schedule say so. Other schedules, and methods the library does not implement, are listed in section 9, "Not implemented".

- Each formula carries its source (the paper, the version read, and the number of the equation, section or appendix) or a derivation in this document. Derived results are marked "derived", and those checked numerically with the script of Appendix A say so.
- What could not be confirmed is marked "not verified", with the reason.
- The papers' notation is rewritten in the notation of section 2.

## 1. Sources

For each arXiv paper but Nichol and Salimans, the latest version was confirmed on its abstract page. Every formula was read from the papers. Some of the publishers' code of ELF was read later, for cross-checking (it was not copied; the policy is in [licensing.md](licensing.md)). Statements about that code's behaviour are based on that reading.

| Abbreviation | Paper | Version read | Main parts used |
|---|---|---|---|
| DDPM | Ho, Jain, Abbeel (2020), "Denoising Diffusion Probabilistic Models", arXiv:2006.11239 | v2 (2020-12-16), PDF | Equations (1)–(7), section 3.2, Algorithm 2 |
| VDM | Kingma, Salimans, Poole, Ho (2021), "Variational Diffusion Models", arXiv:2107.00630 | v6 (2023-04-14), PDF | Equations (1), (2), (9), (11), (15), Appendix A (equations (20)–(27)) |
| Song | Song et al. (2021), "Score-Based Generative Modeling through Stochastic Differential Equations", arXiv:2011.13456 | v2 (2021-02-10); equation numbers from the ar5iv rendering, which does not print its version (also for FM and EDM below) | Equations (5), (11), (13), (29) |
| FM | Lipman et al. (2023), "Flow Matching for Generative Modeling", arXiv:2210.02747 | v2 (2023-02-08); equation numbers from the ar5iv rendering | Equations (9), (10), (15), (20), (23) |
| EDM | Karras et al. (2022), "Elucidating the Design Space of Diffusion-Based Generative Models", arXiv:2206.00364 | v2 (2022-10-11); the ar5iv rendering | Algorithm 1, equation (1) |
| Nichol | Nichol & Dhariwal (2021), "Improved Denoising Diffusion Probabilistic Models", arXiv:2102.09672 | The ar5iv rendering; the latest version was not checked | Equation (17) |
| Salimans | Salimans & Ho (2022), "Progressive Distillation for Fast Sampling of Diffusion Models", arXiv:2202.00512 | The ar5iv rendering; the latest version was not checked | Section 4 (the definition of `v`), Appendix D |
| Diffusion-LM | Li et al. (2022), "Diffusion-LM Improves Controllable Text Generation", arXiv:2205.14217 | v1 (2022-05-27, the only version), PDF | Equations (1), (2), sections 4.1, 4.2, Appendix E |
| ELF | Hu et al. (2026), "ELF: Embedded Language Flows", arXiv:2605.10938 | v3 (2026-11-05) | Section 3.1 (equations (1), (2)), Appendix C (equation (5), Algorithms 4–6) |
| FLUNG | Abdessaied et al. (2026), "Towards Training Your Language Flow Model from Scratch", arXiv:2612.06003 | v1 (2026-12-03; the only version in the arXiv listing of 2026-12-20), text extracted from the PDF | Equations (2), (6), (7), (9), (10), (11), Appendix B (equations (17)–(20)), Appendix D (equations (21), (22), the sampler settings and Table 6) |

Liu et al. (2023), "Flow Straight and Fast" (rectified flow), is named in the docstrings for the straight path; it was not opened for this document, and the straight path is taken from FM equation (20).

## 2. Notation and conventions

Quantities are written per coordinate of a state. States are `[B, L, D]` (a batch of `B` sequences of `L` positions, each a vector of width `D`); the forward process acts independently on every coordinate.

| Symbol | Meaning | Correspondence in the code |
|---|---|---|
| `t ∈ [0, 1]` | Time. `t = 0` is the data side, `t = 1` the noise side. `s < t` means that `s` is closer to the data | DLMKit's convention (`GaussianSchedule`); checked at the ends in check 1 of Appendix A |
| `x_0` | The clean state: the embedding of the tokens (Gaussian embedding diffusion) or the normalised encoder states (ELF) | `representation.encode(...)` |
| `x_t` | The state at time `t` | `state.x` |
| `ε` | Standard normal noise of the shape of `x_0` | `noise` |
| `α(t)`, `σ(t)` | The scale of the data and the standard deviation of the noise: `x_t = α(t) x_0 + σ(t) ε` | `schedule.alpha(t)`, `schedule.sigma(t)` |
| `α'`, `σ'` | Their time derivatives, written out analytically | `schedule.alpha_prime(t)`, `schedule.sigma_prime(t)` |
| `D(t)` | `α σ' − α' σ` | Computed inside `velocity_from_x0`, `x0_from_velocity`, `velocity_loss_weight`, `VelocityParameterization` |
| `SNR(t)` | `α² / σ²` (VDM equation (2)) | A derived quantity. Not in the code |
| `x̂_0` | The model's prediction of `x_0` | `model.predict(state).x0` |
| `u` | The velocity `dx_t/dt` of the path in this library's time | `velocity_from_x0(...)` |
| `c` | The noise scale of `LinearGaussianSchedule` | `schedule.noise_scale` |

The width `D` of a state and the function `D(t)` share a letter; which one is meant is clear from the context (`D(t)` always appears in `D/σ` or with `σ'`).

### 2.1 Mapping each paper's notation

| Paper | The paper's convention | Mapping to this document |
|---|---|---|
| DDPM | Discrete steps `t = 1, …, T`, `x_T` noise. `q(x_t \| x_0) = N(√ᾱ_t x_0, (1 − ᾱ_t) I)` (equation (4)) | `α = √ᾱ_t`, `σ = √(1 − ᾱ_t)`: variance preserving, `α² + σ² = 1` |
| VDM | `t ∈ [0, 1]`, `t = 0` least noisy, `q(z_t \| x) = N(α_t x, σ_t² I)` (equation (1)) | The same direction and the same symbols (`z_t` is `x_t`, `x` is `x_0`). VDM assumes `α_t, σ_t > 0` and a strictly decreasing SNR (section 3.1); here `α(1) = 0` and `σ(0) = 0`, so the SNR is `+∞` at `t = 0` and `0` at `t = 1` |
| Song | `t ∈ [0, T]`, data at 0. Forward SDE `dx = f(x, t) dt + g(t) dw` (equation (5)) | For a path `x_t = α x_0 + σ ε` the drift and diffusion are `f = α'/α` and `g² = 2σσ' − 2(α'/α)σ²` (derived; for the VP SDE, equation (11), they give the kernel of equation (29)) |
| FM | Time `τ ∈ [0, 1]` runs from noise (`τ = 0`) to data (`τ = 1`); `p_τ(x \| x_1) = N(μ_τ(x_1), σ_τ(x_1)² I)` (equation (10)) | `τ = 1 − t`, `x_1` (FM) is `x_0` (here). A velocity in FM's time is `−u` |
| EDM | `x = s(t)(y + σ(t) n)`; the ODE in its time `t` (equation (1), with Algorithm 1 for general `σ(t)`, `s(t)`) | Only the structure of Algorithm 1 (an Euler predictor and a trapezoidal corrector) is used, applied in this library's time |
| Diffusion-LM | Discrete steps with `ᾱ_t` as in DDPM, `x_0` a latent near `EMB(w)` (section 4.1) | As DDPM; see section 6.3 for what is not mapped |
| ELF | `τ ∈ [0, 1]`, `z_τ = τ x + (1 − τ) ε`, noise at `τ = 0` and data at `τ = 1`, with `ε` rescaled by 2 (section 3.1; Appendix C.1, "We rescale the Gaussian noise by a factor of 2") | `τ = 1 − t`, `z_τ = (1 − t) x + 2 t ε'` with `ε'` standard normal: `LinearGaussianSchedule(noise_scale=2)`. ELF's velocity `dz/dτ` is `−u` |

## 3. The forward process

### 3.1 Marginal

`GaussianDiffusion(schedule).corrupt(x_0, t)` draws

```text
x_t = α(t) x_0 + σ(t) ε,    q(x_t | x_0) = N(α(t) x_0, σ(t)² I)                     (M)
```

(VDM equation (1); DDPM equation (4) with `α = √ᾱ_t`). The time is one per row (`[B]`) or one per position (`[B, L]`); padded positions (`attention_mask` False) keep `x_0` and get zero noise. The empirical mean and variance of the draws agree with (M) within five standard errors at three times on each schedule (check 2 of Appendix A).

The two schedules:

| Schedule | `α(t)` | `σ(t)` | `α'`, `σ'` | `D(t)` | Ends |
|---|---|---|---|---|---|
| `CosineGaussianSchedule` | `cos(πt/2)` | `sin(πt/2)` | `−(π/2) sin(πt/2)`, `(π/2) cos(πt/2)` | `π/2` | `α(0) = 1`, `σ(0) = 0`, `σ(1) = 1`, `α(1) = 0` up to rounding (its docstring) |
| `LinearGaussianSchedule(c)` | `1 − t` | `c t` | `−1`, `c` | `c` | `α(0) = 1`, `σ(0) = 0`, `α(1) = 0`, `σ(1) = c` |

- The cosine schedule is variance preserving (`α² + σ² = 1`). It is Nichol's schedule without its offset (derived: Nichol equation (17) sets `ᾱ_t = f(t)/f(0)`, `f(t) = cos²((t/T + s)/(1 + s) · π/2)`, with `s = 0.008`; with `s = 0` and `α = √ᾱ` this is `cos(πt/2)`).
- The linear schedule with `c = 1` is FM's optimal-transport path with `σ_min = 0` (FM equation (20), `μ_τ = τ x_1`, `σ_τ = 1 − (1 − σ_min) τ`, read in this library's time). It is not variance preserving. With `c = 2` it is ELF's path (section 2.1).
- `α(0) = 1` and `σ(0) = 0` on both schedules: the state at time 0 is the clean state itself, so there is no reconstruction latent between the data and `x_0` (contrast Diffusion-LM, section 6.3).
- The prior: `GaussianDiffusion.sample_prior` draws `σ(1) N(0, I)`, which is the law of `x_1` exactly when `α(1) = 0` (both schedules, up to the cosine's rounding). The starting distribution of the samplers is therefore the marginal at `t = 1`; VDM's `p(z_1) = N(0, I)` (equation (7)) is an approximation there because VDM keeps `SNR(1) > 0`.

### 3.2 Two couplings with the same marginals

The marginal (M) fixes the law of `x_t` at each time, not the joint law of the states at two times. `GaussianDiffusion.corrupt` draws one time per row or position from (M), so it implements the marginals only, and no joint. Two joints with these marginals appear in this document:

- **The Markov coupling** (this section and section 3.3): `x_t` is drawn from `x_s` with fresh noise by the transition (T) below, so that `Cov(x_s, x_t | x_0) = α_{t|s} σ(s)²` (derived). The posterior (P) and `GaussianAncestralSampler` (section 7.1) use it.
- **The shared-noise path** (section 4.1): one `ε` for all times, `x_t = α(t) x_0 + σ(t) ε`, a differentiable path with `Cov(x_s, x_t | x_0) = σ(s) σ(t)` (derived). The velocity (V), the probability-flow ODE (section 4.2), the velocity weighting (section 5.2) and ELF's straight path (section 8.2) use it. `GaussianODESampler` integrates the probability-flow ODE (section 4.2), which preserves the population marginals `p_t(x_t) = ∫ q(x_t | x_0) p_data(x_0) dx_0`, the data-averaged form of (M); in general its trajectories are draws from neither joint (an exception: for data concentrated on one point, the ODE's trajectories are exactly the shared-noise path, derived).

The two joints differ unless `α_{t|s} σ(s) = σ(t)`, which does not hold for `0 < s < t` on either schedule (derived; check 3 measures both covariances).

For the Markov coupling, for `0 ≤ s < t ≤ 1` with `α(s) > 0`,

```text
q(x_t | x_s) = N(α_{t|s} x_s, σ_{t|s}² I),    α_{t|s} = α(t)/α(s),    σ_{t|s}² = σ(t)² − α_{t|s}² σ(s)²     (T)
```

(VDM Appendix A.1, equations (20)–(22)). `σ_{t|s}² > 0` exactly when `σ(t)/α(t) > σ(s)/α(s)` (derived), which holds for `s < t` on both schedules: `tan(πt/2)` and `c t/(1 − t)` are strictly increasing.

### 3.3 Posterior

```text
q(x_s | x_t, x_0) = N(μ_Q, σ_Q² I),
μ_Q = (α_{t|s} σ(s)² x_t + α(s) σ_{t|s}² x_0) / σ(t)²,    σ_Q² = σ_{t|s}² σ(s)² / σ(t)²            (P)
```

This is the posterior under the Markov coupling of section 3.2 (VDM Appendix A.2, equations (23)–(26); DDPM equations (6), (7) are the same posterior for one discrete step). `gaussian_posterior(x0, xt, alpha_s, sigma_s, alpha_t, sigma_t)` computes (P), clamping `σ_{t|s}²` at 0 against rounding. At `s = 0` (`σ(s) = 0`) the mean is `x_0` and the standard deviation is exactly 0, so the last step of a reverse chain returns the prediction itself (derived). `gaussian_posterior` agrees with the conditioning of the joint Gaussian of `(x_s, x_t)` given `x_0` under the Markov covariance `Cov(x_s, x_t | x_0) = α_{t|s} σ(s)²` to float64 rounding on both schedules, `s = 0` and `t = 1` included (check 3). This checks the function against the formula of that coupling; it does not show that `corrupt` implements a coupling, which it does not.

Precision: `σ_{t|s}²` is a difference of nearly equal numbers when `s` is close to `t`; the docstring of `gaussian_posterior` gives the measured effect on fine float32 grids, and `GaussianAncestralSampler(float64_posterior=True)` computes the posterior in float64.

## 4. The prediction and the velocity

### 4.1 The velocity of the path

On the shared-noise path of section 3.2, `x_t = α(t) x_0 + σ(t) ε` with one `ε` for all times, the state moves with `u = α' x_0 + σ' ε`. Eliminating `ε = (x_t − α x_0)/σ` gives, and solving the pair for `x_0` gives back (derived),

```text
u = (σ' x_t − D x_0) / σ,                x_0 = (σ' x_t − σ u) / D,         D = α σ' − α' σ           (V)
```

`velocity_from_x0` computes the first (it divides by `σ`, so it is not defined at `t = 0`); `x0_from_velocity` computes the second (it divides only by `D`, defined on all of `[0, 1]` for both schedules). They invert each other, and `velocity_from_x0` equals the central difference of `α x_0 + σ ε` in time (check 4, with `c = 1` and `c = 2`).

`VelocityParameterization` reads the network's output as `u` and fills `Prediction.x0` by the second formula. On a variance-preserving schedule `u = D v` with Salimans's `v = α ε − σ x_0` (section 4), so on the cosine schedule `u = (π/2) v` (derived); on the linear schedule with `c = 1`, `u` is FM's velocity with its sign changed (`u = ε − x_0`, while the target of FM equation (23) with `σ_min = 0` is `x_1 − x_0` in FM's names, where FM's `x_1` is the data and its `x_0` the noise: derived).

### 4.2 The probability-flow ODE

With `x_0` replaced by `E[x_0 | x_t]` (the conditional velocity of the shared-noise path averaged over the `x_0` compatible with `x_t`), (V) is the velocity of the probability-flow ODE of the forward process (derived): Song's equation (13), `dx = [f x − ½ g² ∇log p_t(x)] dt`, with `f` and `g²` of section 2.1 and the score from Tweedie's formula, `∇log p_t(x) = (α E[x_0 | x_t = x] − x)/σ²`, simplifies to `(σ' x − D E[x_0 | x_t = x])/σ`. The same field is the marginal velocity of conditional flow matching on the Gaussian path (FM equations (9), (15), in this library's time). This form does not divide by `α`, so it holds at `t = 1` on both schedules, where `f = α'/α` is singular. Started from the law of `x_1`, the ODE's solution has the population marginal `p_t` (the data average of (M)) at every time, the property that defines the probability-flow ODE in Song, around equation (13). In general its trajectories are draws from neither joint of section 3.2. The exception is data concentrated on one point `x_0 = c`: then `E[x_0 | x_t] = c`, and `α(t) c + σ(t) ε` solves `dx/dt = (σ' x − D c)/σ` (derived from (V)), so each trajectory is the shared-noise path of its own `ε`.

## 5. The loss of Gaussian embedding diffusion

### 5.1 What `GaussianX0Objective` computes

For each sequence it draws `t` from its time sampler (default `UniformTimeSampler()`: `t` in `[10⁻³, 1]`), embeds the tokens with the representation (`x_0 = representation.encode(input_ids)`), corrupts them by (M), and predicts `x̂_0 = model.predict(state).x0`. With `N` the number of valid tokens, `D` the width and `λ_r = rounding_weight`,

```text
weighting="x0":        loss = (1/N) Σ_{valid b,l} (1/D) ‖x̂_0 − sg(x_0)‖²  +  λ_r · (1/N) Σ_{valid b,l} −log p(w_{b,l} | x̂_0)
weighting="velocity":  loss = (1/N) Σ_b (D(t_b)/σ(t_b))² Σ_{valid l} (1/D) ‖x̂_0 − sg(x_0)‖²  +  λ_r · (same rounding term)
```

where `sg` stops the gradient (the target is detached) and `p(w | x)` is the rounding distribution of section 6.1. The squared error is the **mean over the `D` coordinates**, not the sum. Both formulas, the mean over coordinates and the per-row weight, agree with the code on a stand-in model (check 6).

- The mean over `D` makes the squared error `1/D` of the `‖·‖²` of the papers (Diffusion-LM section 4.2, VDM equation (15), FM equation (9)), and so sets the relative weight of `rounding_weight` against it: with the sum over coordinates, the same `rounding_weight` would weigh the rounding term `D` times less.
- The target `x_0` is detached; `x_t` is not (`corrupt` receives the embeddings themselves). So no gradient of the squared error flows through the target branch, which would otherwise pull each embedding met in the batch toward its own prediction; the squared error still reaches the embeddings through `x_t`, the denoiser's input. Check 6 shows both: the squared error's gradient on the embedding table equals the one computed with the target replaced by a constant copy, and differs from the one with a target that carries gradient. The rounding term reaches the embeddings through the prediction and through the logits `−‖x̂_0 − e_v‖²/2`. The code's comment gives the motivation for detaching: with a target that carries gradient, the squared error can move the embeddings toward the predictions and toward each other, and without the rounding loss it collapsed the embeddings (an observation recorded in the code, not derived or checked here). Diffusion-LM lets the target carry gradient (section 6.3).
- The rounding term is computed on the prediction `x̂_0`, at every drawn time.
- A target mask (a clean context) is refused.

### 5.2 The weight `(D/σ)²`

For the same `x_t`, (V) gives `û − u = −(D/σ)(x̂_0 − x_0)` (derived), so

```text
(D/σ)² ‖x̂_0 − x_0‖² = ‖û − u‖²                                                       (W)
```

and `weighting="velocity"` is the conditional flow-matching term of the velocity that the prediction implies (FM equation (9) with the Gaussian conditional path of equation (10)), in value and in its gradient with respect to the denoiser's output, apart from the mean over `D`. `velocity_loss_weight` computes `(D/σ)²`; the objective evaluates it from the float64 time and rounds it to float32. Its values (derived; checked in check 5 together with (W)):

| Schedule | `(D/σ)²` | `SNR(t)` | `−SNR'(t)` |
|---|---|---|---|
| Cosine | `(π/2)² / sin²(πt/2)` | `cot²(πt/2)` | `π cos(πt/2) / sin³(πt/2)` |
| Linear, any `c` | `1/t²` | `(1 − t)²/(c² t²)` | `2(1 − t)/(c² t³)` |

The velocity weight on the linear schedule does not depend on `c`. It grows like `1/t²` near the data: at the default smallest time `10⁻³` it is `10⁶`; the metric `weighted_mse_small_t_share` reports the share of the weighted error that comes from the rows with `t < 0.01`.

**Neither weighting is a likelihood bound.** VDM's continuous-time diffusion loss is `−½ E ∫_0^1 SNR'(t) ‖x_0 − x̂_0‖² dt` (equation (15)), a weight `−½ SNR'(t)` on the summed squared error, and the bound adds a prior and a reconstruction term (equation (11)). The weights of `GaussianX0Objective` (`1`, or `(D/σ)²`, on the mean over `D`) differ from `−½ SNR'(t)` on both schedules (compare the columns above), the time is drawn from `[10⁻³, 1]`, and there is no reconstruction term (derived). DLMKit provides no likelihood bound for continuous models ([Likelihood bound](concepts/evaluation/likelihood-bound.md#what-is-not-bounded)).

### 5.3 FLUNG's cross-entropy (`GaussianCrossEntropyObjective`)

FLUNG trains the network that reads continuous states and returns logits with the cross-entropy of the clean tokens at every time: its equation (6) is the expectation, over the data, the time and the noise, of `−Σ_l log p(w_l | x_t, t)`, the sum over a sequence's positions. `GaussianCrossEntropyObjective(self_condition_probability=0.5, time_sampler=None)`, registered as `gaussian_cross_entropy`, computes

```text
loss = (1/N) Σ_{valid b,l} −log p(w_{b,l} | x_t, t)
```

the mean over the `N` valid tokens of the batch. This reduction is DLMKit's, that of its other objectives. For sequences of one length it is equation (6) divided by that length; with padding it weights each sequence by its number of valid tokens.

- Per sequence, it draws `t` from its time sampler (default `UniformTimeSampler()`; FLUNG's is `LogitNormalMixtureTimeSampler`, section 6.5).
- It embeds the tokens (`x_0 = representation.encode(input_ids)`), corrupts them with the process, and reads `log_probs` from `model.predict`, so the parameterization is `SoftmaxParameterization`.
- The paper puts no weight on the time, and neither does the objective.
- `x_t` is built from the embeddings without detaching them, so the loss reaches the embedding table through the network's input.
- The objective does not read the schedule. FLUNG's path is `LinearGaussianSchedule()`, where the straight-path velocity of section 6.4 holds; the cross-entropy is defined on any Gaussian path, so any process with a Gaussian schedule is accepted.
- A target mask is refused.

**Self-conditioning.** From the paper: training with self-conditioning with probability `p = 0.5` (FLUNG section 4, after Chen et al., 2023), and the clean-state estimate `x̂_0 = Σ_v p(v | x_t) e(v)` (equation (7)). DLMKit's choices, where the paper does not say:

- the choice is made per row, with probability `self_condition_probability`;
- the self-conditioning input is the estimate `x̂_0` of a first pass on the chosen rows, without gradient and without a self-conditioning input (`expected_embedding` on the embeddings in use, which the objective reads with `encode` on every token id);
- the estimate uses the predicted probabilities without a temperature or a truncation (the publisher's code is for inference only);
- the training pass reads it detached.

What the objective needs from the network, beyond the capability `"self_condition"` (the model checks the name at assembly; the rest is not checked):

- it reads `self_condition` as an estimate of the clean state in the embedding space, with the state's shape;
- it treats an all-zero value as no estimate. One batch has one `self_condition` tensor, and the rows not chosen carry zeros. DDiT and Transformer with `self_condition=True` do this, since their projection reads zeros for a missing input ([Model structure](concepts/model.md#calling-a-network)). For a network with other semantics, the result is the user's responsibility;
- it computes each row independently of the others (no batch-dependent layers), since the first pass runs on the chosen rows only, as `ELFObjective`'s passes do.

With probability 0 there is no first pass, the network gets no `self_condition`, and any network that returns logits will do. `self_condition_probability` sets the requirement at construction (as `GaussianX0Objective`'s `weighting` sets its own); to change it, build a new objective and pass it to `method.swap`; binding checks the new requirement.

**Cost.** Whenever a row is chosen, each step encodes the whole table (`V × D`) and forms the probabilities of the chosen rows (`rows × L × V`). At FLUNG's `V = 151,936` and `D = 768`, the table takes `151,936 × 768 × 4` bytes, about 445 MiB in float32, and the probabilities take `151,936 × 4` bytes, about 0.58 MiB, per position. Reading the table with `encode` assumes that the representation embeds a token independently of its position and neighbours, as `EmbeddingRepresentation` does.

The draws come from the generator in this order: the times, the noise, then the rows. The metrics are `cross_entropy` (the loss) and `self_conditioned_rows` (the share of rows chosen).

`tests/objectives/test_gaussian_cross_entropy.py` checks the objective in two ways.

- On a stand-in with literal numbers (an embedding table, a linear map to logits, a validity mask with rows of different lengths, fixed times and noise, on the linear and the cosine schedule), it compares the loss with one computed from those numbers by hand (the softmax, the expected embedding and the token mean), with and without self-conditioning, within `1e-12` in float64.
- On a DDiT that reads states and returns logits, with random weights in float64 and float32 log-probabilities (hence `rtol = 1e-5`), it checks:
  - the loss against a computation that repeats the draws, with `p` 0, 0.5 and 1;
  - that a batch in which no row is chosen gives the loss of `p = 0` exactly;
  - that the estimate the network receives is the detached expected embedding of the first pass;
  - that the table's gradient equals that of the loss with a constant estimate, and differs from the one whose estimate carries gradient.

## 6. Embedding and rounding

### 6.1 How tokens enter and leave the continuous space

`EmbeddingRepresentation` holds one table `e_v ∈ R^D`, `v` in the vocabulary (initialised `N(0, 1)`, or with `unit_norm_init=True` those rows divided by their norms, so that the stored rows start on the unit sphere; the rows are normalised in the dtype the table is created in, so their norm is 1 to that dtype's precision). With `normalize=True` (the configuration's default) each row is used rescaled to the norm `row_norm` of the configuration, `√D` when it is `None` (the default); section 6.4 describes a smaller fixed norm. The rows are rescaled when read (`torch.nn.functional.normalize`, which divides by `max(‖w_v‖, ε)`), so every row whose learned norm exceeds that `ε` has the norm, in the precision of the embedding's dtype, after an optimiser step and after loading; a zero row does not, and the `N(0, 1)` initialisation gives none.

- **Entering**: `encode(input_ids)` gives `x_0 = e_w` per position. Since `α(0) = 1` and `σ(0) = 0`, the state at time 0 is the embedding itself.
- **Leaving**: `decode_logits(x)[v] = −‖x − e_v‖²/2`, in float32. This is `log N(x; e_v, I)` up to `(D/2) log 2π`, a constant in `v` (derived; check 10), so the softmax of these logits is the posterior of the token under a uniform prior and the likelihood `p(x | w) = N(x; e_w, I)`:

```text
p(w | x) = exp(−‖x − e_w‖²/2) / Σ_v exp(−‖x − e_v‖²/2)                                (R)
```

`decode(x)` is the argmax of (R), the nearest embedding. Both Gaussian samplers end by applying `decode` to their final state, and the rounding term of section 5.1 is `−log p(w | x̂_0)` under (R).

### 6.2 What a sampler's output is

The output tokens are the nearest embeddings to the final state; no token is drawn from (R). So the sampler defines no explicit categorical decoder whose likelihood could be evaluated; this is one of the reasons given on the [Likelihood bound](concepts/evaluation/likelihood-bound.md#what-is-not-bounded) page for not bounding these models.

### 6.3 Differences from Diffusion-LM as published

DLMKit's `GaussianDiffusion` with `EmbeddingRepresentation`, `GaussianX0Objective` and the Gaussian samplers is Gaussian embedding diffusion in the style of Diffusion-LM, not Diffusion-LM as published. The differences, from Diffusion-LM v1:

| Point | Diffusion-LM | DLMKit |
|---|---|---|
| The latent at time 0 | `q_φ(x_0 \| w) = N(EMB(w), σ_0 I)`, a Markov step from the words to `x_0` (section 4.1) | `x_0 = e_w` exactly (`α(0) = 1`, `σ(0) = 0`) |
| The loss | `L^e2e_{x_0-simple}`: a prior term `‖μ̂(x_T; x_0)‖²`, `Σ_{t ≥ 2} ‖x_0 − f_θ(x_t, t)‖²`, `‖EMB(w) − f_θ(x_1, 1)‖²` and `−log p_θ(w \| x_0)`, under `q_φ(x_{0:T} \| w)` (Appendix E; equation (2) for the `μ` form) | Section 5.1: no prior term (with `α(1) = 0` the prior is exact), a continuous time drawn from `[10⁻³, 1]`, the squared error averaged over the coordinates (the paper's is `‖·‖²`) |
| Gradient through the target | The embeddings are trained through `q_φ` with the reparameterisation trick (section 4.1), so the squared error's target carries gradient | Detached (section 5.1) |
| The rounding term | `−log p_θ(w \| x_0)` on the latent `x_0` drawn from `q_φ` | `−log p(w \| x̂_0)` on the prediction |
| The rounding distribution | `p_θ(w_i \| x_i)` "a softmax distribution" (section 4.1); its logits are not given in the paper's text | (R): logits `−‖x − e_v‖²/2` |
| The schedule | A `sqrt` schedule (section 4.2, Appendix A) | Cosine or linear; no `sqrt` schedule |
| Sampling | Ancestral steps from `x̂_0`, optionally with the clamping trick (section 4.2: `x̂_0` replaced by its nearest embedding before each step) | No clamping trick (section 7.1) |

Diffusion-LM's publishers' code (which the paper's equations do not fix, such as the form of the rounding logits) was not read for this document.

### 6.4 A fixed row norm and the decodability boundary

FLUNG learns the table and reads each row as `e(v) = c ẽ(v)/‖ẽ(v)‖` with a constant `c` (FLUNG equation (9) writes `c = √D`; section 4.3 makes `c` free and chooses `c = 1.2` for `D = 768`). `EmbeddingRepresentationConfig(row_norm=c)` is this embedding: the learned rows are free and normalised when read, as in equation (9) (with the qualification of section 6.1 for rows of norm near zero; `c` multiplies the normalised rows in the embedding's dtype, so in a low-precision dtype the norm holds only to that dtype's precision); the rows start `N(0, 1)`, so their directions start uniformly on the sphere, as FLUNG initialises them. FLUNG's path is `x_t = (1 − t) x_0 + t ε` (equation (2)), `LinearGaussianSchedule()` (noise scale 1). In this section `c` is the row norm, not the noise scale of section 2; on a path with noise scale `k` the boundary below is that of the row norm `c/k`.

**The decodability boundary** (FLUNG Proposition 1, equation (10), proof in Appendix B). Decode a noisy state `x_t = (1 − t) c u_{v*} + t ε` to the nearest vertex, which for rows of one norm is the row with the largest inner product. Treating the unit rows as independent random directions (the overlap of two rows is about `N(0, 1/D)`), each competitor scores about `N(0, t² + (1 − t)² c²/D)` (equation (17)), and the strongest of `V − 1` of them about `√(2 ln V)` times that standard deviation (equation (18)). Neglecting the true token's own noise `t g`, decoding succeeds while `(1 − t) c` exceeds it, that is below

```text
t* = 1 / (1 + r*/c),    r* = √(2 ln V) (1 − 2 ln V / D)^(−1/2)                       (B)
```

(equation (20), with the assumption `2 ln V < D`). In log-SNR, the boundary is `2 ln((1 − t) c / t) = 2 ln r*`, which does not depend on `c`. `decodability_boundary(c, V, D)` computes (B). With `V = 151,936` and `D = 768` it gives `t* = 0.1947` for `c = 1.2` and `0.8481` for `c = √768`; the paper prints "about 0.19" and "about 0.85" (section 4.3, Figure 3a). The test `tests/functional/test_gaussian_embedding_scale.py` recomputes both.

The proposition is a leading-order statement in `V`. For rows drawn uniformly on the sphere the recovery probability can be written exactly (derived): writing `ε = g u_{v*} + ε_⊥`, it is `E[F(a)^(V−1)]` with `a = (r + g)/√((r + g)² + ‖ε_⊥‖²)`, `r = (1 − t) c/t` and `F` the distribution function of one coordinate of a uniform unit vector in `R^D`. It depends on `c` and `t` only through `r`, so the recovery at a given log-SNR does not depend on `c` at any `V`, not only to leading order. The log-SNR `2 ln((1 − t) c/t)` falls as `t` rises, so a log-SNR above the boundary's is a cleaner state (`t < t*`) and one below it a noisier state (`t > t*`).

`tests/functional/test_gaussian_embedding_scale.py` evaluates this probability numerically (Monte Carlo over `g` and `‖ε_⊥‖²`, with `F` by the trapezoidal rule; a test bounds the quadrature's share by comparing two grid resolutions) and establishes:

- a simulation of nearest-vertex decoding on random unit rows (`V = 1024`, `D = 64`, 2,000 positions, each with its own table) agrees with the probability within five binomial and five Monte Carlo standard errors at the boundary and two units of log-SNR on either side of it, and gives identical decodings for `c = 1.2` and `c = 8` at the same log-SNR;
- at that size, the probability exceeds 0.99 two units of log-SNR above the boundary's (cleaner) and is below 0.1 two units below it (noisier);
- at `V = 151,936`, `D = 768`, it exceeds 0.99 one unit above the boundary's and is below 0.1 one unit below it.

**The expected embedding.** A network that predicts a distribution `p(v | x_t)` over the clean token gives the clean-state estimate `x̂_0 = Σ_v p(v | x_t) e(v)` (FLUNG equation (7)), which `expected_embedding(probs, table)` computes; with it the velocity of the straight path is `(x_t − x̂_0)/t` (FLUNG equation (8); (V) of section 4.1 on `LinearGaussianSchedule()`). Such a network is a DDiT or Transformer that reads continuous states with `output="logits"` ([Model structure](concepts/model.md#calling-a-network)); its head is a projection of its own, not the embedding table, as FLUNG counts the embedding and the output head as separate layers (section 1, footnote 2). Of FLUNG, the representation, these two functions, that network, its objective (section 5.3), its time distribution (section 6.5), its stochastic sampler without blocks (section 7.3) and a preset that assembles them (section 6.6) are implemented; what is not is listed in section 9.

### 6.5 FLUNG's time distribution

FLUNG draws the training time from a logit-normal body mixed with two thin uniform tails (FLUNG equation (11)):

```text
t ~ α_b σ(N(µ, s²)) + α_hi U[t_hi, 1] + α_lo U[0, t_lo],    α_b = 1 − α_hi − α_lo
```

with `s = 0.40`, `α_hi = α_lo = 0.05`, `t_hi = 0.55`, `t_lo = 0.2` (FLUNG Appendix A). FLUNG's time runs like this library's: `x_t = (1 − t) x_0 + t ε`, `t = 1` is pure noise and generation runs from `t = 1` to `t = 0`. So `U[t_hi, 1]` is the tail at the noisy end and `U[0, t_lo]` the one at the clean end. This agrees with the paper's statement that the schedule puts about 1% of the blocks above `t = 0.9` (its appendix on likelihood evaluation): with the body at the boundary below, that share is almost all the noisy tail's `0.05 × 0.1/0.45 ≈ 0.011`.

`LogitNormalMixtureTimeSampler(mean, std=0.4, noisy_tail_weight=0.05, noisy_tail_start=0.55, clean_tail_weight=0.05, clean_tail_end=0.2)`, registered as `logit_normal_mixture`, draws it. Its defaults are the paper's. As `LogitNormalTimeSampler` does, it maps the draw onto `[eps, 1]` (`eps = 10⁻³` by default) to keep `t` away from 0, so its distribution is not exactly (11).

**The body's mean.** The paper centres the body at the band at and above the decodability boundary `t*` and moves it with `c` as `µ(c) = µ_ref + ln(c/√D)` (Appendix A, equations (15) and (16)), which shifts it in logit space as `t*` moves. It does not give a value for `µ_ref`, and the publisher's code is for inference only and does not give it either. Since `t*` barely depends on `D` at a fixed `c`, the paper uses the same `µ` at all model sizes. `mean` therefore has no default. `mean = logit(t*)`, with `t*` from `decodability_boundary(c, V, D)` (section 6.4), is DLMKit's choice, not the paper's value, and so is computing it again for each `V` and `D` (as `flung_objective` does without `time_mean`, section 6.6): with `c = 1.2`, `V = 151,936` and `D = 768` it is `logit(0.1947) ≈ −1.42`.

**Stratification.** One position `u` in `[0, 1)` gives one time. `[0, 1)` is cut into the clean tail's `[0, α_lo)`, the body's `[α_lo, 1 − α_hi)` and the noisy tail's `[1 − α_hi, 1)`, and `u` is mapped linearly within its part onto that part's distribution (through `Φ⁻¹` and the logistic function for the body). A uniform `u` gives a draw of the mixture. `u` is drawn as for `LogitNormalTimeSampler`: with `low_discrepancy` (the default), stratified by one offset shared by the batch, so a batch of `B` has one position in each of the `B` strata of `[0, 1)`, and `⌊B α⌋` or `⌈B α⌉` times in each part of weight `α`. Without it, the positions are independent. With both tails' weights 0, the sampler draws as `LogitNormalTimeSampler` with the same arguments.

`tests/schedules/test_time_logit_normal_mixture.py` checks the independent draws against the mixture's distribution function (Kolmogorov–Smirnov at the 10⁻³ level, with the same body without tails as a negative control), that the draws of a sampler whose tails' weights are exchanged, with the body unchanged, are rejected, the share above `t = 0.9` at the boundary's mean (within five binomial standard errors of `0.011`), and the counts and strata of stratified batches.

<a id="66-flungs-preset-flung_config"></a>

### 6.6 FLUNG's method (`flung_method`)

`flung_method(objective=flung_objective(...))` assembles the parts of FLUNG above, and `FLUNGSampler` samples from it; the network and the embedding table are an `EmbeddingDiffusionModel` of the caller's ([FLUNG's flow over a learned embedding](models/embedding-diffusion.md#flungs-flow-over-a-learned-embedding)). The table gives the values of the paper and DLMKit's choices, for the model of the paper's small-scale size too, which no function builds. DLMKit reads the published weights into another network, `FlungModel`, for inference only and with the same method without its training objective ([FLUNG](models/flung.md)). For the training described here there are no published weights that DLMKit reads, and nothing in the paper has been reproduced with it: it is the method's structure, checked by tests on small random networks on the CPU. One model was trained with `flung_config()` at a small size and compared with MDLM under a registered rule ([FLUNG against MDLM on OpenWebText](validation/by-use.md#flung-against-mdlm-on-openwebtext)).

| Part | Value | Source |
|---|---|---|
| Representation | `EmbeddingRepresentationConfig(151936, 768, row_norm=1.2)` | The paper: the Qwen3 tokenizer's `V = 151,936`, `D = d_model = 768`, `c = 1.2` (section 4, Table 3) |
| Network | DDiT, `output="logits"`, `self_condition=True`, 12 layers of width 768, time conditioning | The paper: 12 layers of width 768 (section 4). DLMKit's choices: the DDiT itself, 12 heads, `cond_dim=128` and dropout 0.1 (those of MDLM's DDiT), which the paper does not state |
| Process | `GaussianDiffusion(LinearGaussianSchedule())` | The paper: `x_t = (1 − t) x_0 + t ε` (equation (2)) |
| Objective | `GaussianCrossEntropyObjective(0.5, LogitNormalMixtureTimeSampler(time_mean))` | The paper: the cross-entropy (equation (6)), self-conditioning with `p = 0.5`, the mixture's width and tails (Appendix A). DLMKit's choices: the token mean, the per-row choice and the first-pass estimate (section 5.3), and, without `time_mean`, `logit(t*)` computed again for each `c`, `V` and `D` (section 6.5; −1.4196 with the defaults): the paper gives the mean only relative to an unstated `µ_ref` and uses the same mean at all model sizes |
| Sampler | `FLUNGSampler(LinearTimeGrid(128, t_end=0.01))`, `γ = 5`, temperature 1, top-p 1 | Section 7.3. The paper's small-scale experiments sample with a 64-step Euler ODE on times drawn as quantiles of the training distribution, at temperature 1.0 and top-p 0.9 (Table 6), which is not implemented. Its 1B and 8B models use this stochastic sampler on a linear grid per block with `γ = 5`, temperature 0.3 and top-p 0.9, with 128 steps per block unless stated otherwise (Appendix D; Table 6: the 1B models with 128, 64, 32 or 16 steps, the 8B base and the 8B teacher with 128, the released, distilled 8B model with 64 or 32, and 64 is the default of its published generation settings). From those larger models' default settings, adapted to a sampler without blocks: the linear grid of 128 steps and `γ = 5`. DLMKit's choices: temperature 1 and top-p 1 (the estimate the objective trains the self-conditioning input with) and `t_end = 0.01` |

With these values the model has 327,677,312 parameters in total, of which 94,151,680 are outside the embedding table (116,686,848) and the head (116,838,784). The paper gives its small-scale model as about 360 million parameters (Table 3) without saying whether the embedding and the head are counted (it states their exclusion for the 8B model only), so the two numbers are not compared here. The stored rows start `N(0, 1)` by default, of norm about `√D`. The paper initialises them uniformly on the unit sphere (after its equation (9)), as the publisher's code does; `unit_norm_init=True` does the same. The embeddings in use are the same at the start either way, since the rows are rescaled to `c` when read. The stored rows differ in norm (1 against about `√D`), so the same small additive change perpendicular to a row turns the direction of the shorter row more; what an optimiser does with this difference is not characterised here.

Not implemented: the semi-autoregressive block training and the block-by-block sampling with a cache, the early stop, self-conditioning guidance, the flow-map and distillation parts, the 64-step ODE sampler of the paper's small-scale experiments, and its post-training (section 9).

## 7. Samplers of Gaussian embedding diffusion

The first two samplers start from `sample_prior` at `t = 1`, step down a `TimeGrid` (strictly decreasing times starting at 1; the last may be 0), call the model through `model.predict`, and return `decode` of their final state as the tokens and the state itself as `final_state`. FLUNG's sampler (section 7.3) steps down a grid in the same way, but reads its tokens from its last prediction.

### 7.1 `GaussianAncestralSampler`

Each step from `t = t_i` to `s = t_{i+1}` predicts `x̂_0` at `x_t` and draws `x_s` from (P) with `x_0 = x̂_0`:

```text
x_s = μ_Q(x_t, x̂_0) + σ_Q ξ,    ξ ~ N(0, I)
```

This is VDM's reverse model `p(z_s | z_t) = q(z_s | z_t, x = x̂_θ(z_t; t))` (equation (9), Appendix A.3), and DDPM's reverse step with the variance `σ_t² = β̃_t` of section 3.2 (DDPM parameterises the mean by `ε`, Algorithm 2; DLMKit by `x_0`).

- **The last step**: the step from the second-to-last grid time is not a draw; the sampler returns `x̂_0` predicted there, as the posterior (P) at `s = 0` would (section 3.3). The grid's last time therefore does not enter the computation: a grid ending at `10⁻³` (the default of `LinearTimeGrid`) and one ending at 0 give the same computation for the same other times. `nfe` is the number of grid intervals.
- **Not exact with exact predictions**: the true reverse kernel is the mixture `q(x_s | x_t) = ∫ q(x_s | x_t, x_0) q(x_0 | x_t) dx_0`. Its mean is (P)'s mean at `E[x_0 | x_t]`, because `μ_Q` is affine in `x_0`, but its covariance adds `(α(s) σ_{t|s}²/σ(t)²)² Cov(x_0 | x_t)` to `σ_Q² I` (derived). A step from the mean prediction drops that term. On one-dimensional data `N(0.5, 0.3²)` with the exact `E[x_0 | x_t]`, 16 steps on the cosine schedule give an output variance of `0.0559` instead of the data's `0.09` (the affine recursion and a sample of 100,000 agree, check 8); ending at the prediction at `t = 1/16` instead of drawing `x_0` accounts for `0.0812`, the rest is the dropped term.
- No clamping, no self-conditioning, no guidance.

### 7.2 `GaussianODESampler`

It integrates `dx/dt = u(x, t) = (σ' x − D x̂_0(x, t))/σ` (section 4.2) from `t = 1` down the grid:

```text
Euler:   x ← x + (t_{i+1} − t_i) u(x, t_i)
Heun:    x* = x + (t_{i+1} − t_i) u(x, t_i);   x ← x + (t_{i+1} − t_i) (u(x, t_i) + u(x*, t_{i+1}))/2
```

Heun's step has the structure of EDM's Algorithm 1 (an Euler step and an explicit trapezoidal correction), applied in this library's time `t` with the velocity (V); EDM writes its ODE in its own `σ(t)`, `s(t)` (equation (1)).

- **The last interval is not integrated**: the final state is `x̂_0` predicted at the second-to-last grid time `t_last`, and the grid's last time does not enter the computation (`nfe` is the number of intervals with Euler, `2 × intervals − 1` with Heun). EDM's Algorithm 1 integrates the last interval to `σ = 0` with an Euler step (line 6 skips only the correction there). On the linear schedule the Euler step from `t` to 0 is `x − t (x − x̂_0)/t = x̂_0` (derived), so the two coincide; on the cosine schedule they differ. On a grid whose `t_last` does not approach 0 as the steps increase (the default `t_end = 10⁻³` of `LinearTimeGrid`), the final prediction keeps a bias that more steps do not remove.
- **Arithmetic**: the schedule is evaluated in float64 at the grid times, each step is computed in float64, and the state is rounded to its dtype after every step.
- **Only schedules that end at `α(1) = 0`, `σ(1) = 1`** (within `10⁻⁶`): checked when sampling starts, with `σ > 0`, `D > 0`, `α ≥ 0` and finite values at the times used, and a violation raises `ValueError` before any model call. `LinearGaussianSchedule(noise_scale=c)` with `|c − 1|` above that tolerance, ELF's path `c = 2` included, is refused (check 7). The ODE of section 4.2 itself holds for any `c`, and `sample_prior` draws `σ(1) N(0, I)` correctly, so this is a restriction of the sampler, not of the mathematics. The ELF components have their own sampler (section 8.4).
- With the exact `E[x_0 | x_t]` of one-dimensional Gaussian data `N(μ, s²)`, the exact flow is affine: `x_t = α μ + r(t) z` with `r² = α² s² + σ²` and `z = x_1` (derived), so the sampler's output for each draw can be compared with the exact `E[x_0 | x_{t_last}] = μ + α s² z / r` at `t_last`. The largest error over 512 draws decreases with the number of steps for both methods, and Heun's is smaller than Euler's at each step count (check 7: on the cosine schedule, Euler `4.9e-2`, `2.5e-2`, `8.8e-3` and Heun `1.9e-2`, `2.8e-3`, `1.9e-4` at 8, 32, 128 steps). The order of convergence is not claimed.

### 7.3 `FLUNGSampler`

FLUNG samples a network that reads continuous states and returns logits, with a self-conditioning input (sections 5.3, 6.4). `FLUNGSampler(time_grid, *, gamma=5.0, temperature=1.0, top_p=1.0)`, registered as `flung`, starts from `sample_prior`, `c N(0, I)` at `t = 1` (`c` the noise scale; FLUNG's path has `c = 1`), and each step from a grid time `t` to the next `t′`:

```text
a = clip(1 − γ (t − t′), 0, 1),   t_s = 1 − a (1 − t)
x_ts = a x_t + c √(t_s² − a² t²) z,              z ~ N(0, I)       (21)
log p = model.predict(x_ts, t_s, self_condition = x̂_0 of the previous step, or 0)
x̂_0 = Σ_v q(v) e(v),   q = the estimate's probabilities below
x_t′ = (1 − t′) x̂_0 + c t′ ε′,                   ε′ ~ N(0, I)      (22)
```

The last step stops after the prediction, and the tokens are its argmax. `nfe` is the number of grid intervals; `final_state` is `None`, since no state is rounded.

- **The marginal of the backtrack**: if `x_t | x_0 ~ N((1 − t) x_0, c² t² I)`, then `x_ts | x_0` has mean `a (1 − t) x_0 = (1 − t_s) x_0` and variance `c² (a² t² + t_s² − a² t²) = c² t_s²`: the path's law at `t_s` (FLUNG states this after equation (21)). `flung_backtrack` computes the variance as `(1 − a)(1 − a + 2 a t)`, which equals `t_s² − a² t²` (derived: `t_s − a t = 1 − a`) and cannot be negative after rounding. The share `a` and the time `t_s` are those of ELF's re-noising (`elf_renoise_time`, section 8.4); the noise is not: ELF mixes it linearly, with standard deviation `c (1 − a)`, which keeps the data coefficient but not the noise of the path. A seeded test draws 400,000 values of the path at fixed `x_0`, backtracks them and checks that the standardised residual has mean 0 and variance 1 within five standard errors (`1/√N`, `√(2/N)`), and that ELF's linear mixing fails the same check.
- **The estimate's probabilities**: with `temperature = 1` and `top_p = 1`, `q` is the prediction itself (`log_probs.exp()`), the estimate the objective trains the self-conditioning input with (section 5.3). Otherwise `q = softmax(nucleus(log p / temperature))`: the nucleus of `top_p` over the tempered distribution, as `top_p_filter` defines it (tokens by decreasing probability, ties in `torch.sort`'s order, each kept when the mass before it is at most `top_p`, the first always), skipped at `top_p = 1`. Each row's maximum is subtracted before the division by the temperature, which leaves the distribution unchanged and keeps the top token finite however small the temperature (a temperature that sends every other value to `-inf` gives a one-hot distribution). A token whose preceding mass equals `top_p` exactly is kept, so the set can exceed the smallest one that reaches `top_p` by one token.
- **From the paper** (Appendix D): the backtrack (21) before each step, the prediction from `(x_ts, t_s)`, the arrival (22) with fresh noise, the last step decoding `x̂_0`; its evaluations use, unless stated otherwise, a linear grid of 128 steps per block, `γ = 5`, temperature 0.3, top-p 0.9 and self-conditioning guidance `ω = 1.5`, and `ω = 1` for distilled models (Table 6 lists the settings of each model: the 1B models at temperature 0.3 and top-p 0.9 with `ω = 1`; the released, distilled 8B model with 64 or 32 steps per block; the small-scale ablations of its section 4 use a 64-step Euler ODE on times drawn as quantiles of the training distribution, at temperature 1.0 and top-p 0.9, not this sampler).
- **As the publisher's released inference code does**: the temperature and top-p act on the probabilities of the clean-state estimate (the code divides the logits by the temperature, then keeps the nucleus); the previous estimate is the self-conditioning input, zeros in the first step; the backtrack also precedes the last call; the last step's tokens are the argmax of its prediction; its default grid is linear from 1 to 0.01. The code was read for cross-checking; no part of it is copied.
- **DLMKit's choices**: the defaults `γ = 5` (the paper's) and `temperature = top_p = 1` (the estimate as trained; the paper's evaluation values are arguments); the grid is the caller's `TimeGrid`; the noise scale `c`; the backtrack's `z` is drawn also when `a = 1`, so the generator advances by the same draws whatever `γ` is.
- **Times**: the model is called at `t_s ∈ [t, 1]`, so never at 0; the grid's last time enters only through the last step's share `a`. With `γ = 0`, `a = 1` and `t_s = t` exactly, and the sampler is the fresh-noise update alone (a test compares it with a loop written without the backtrack).
- **Arithmetic and cost**: the times, the backtrack and the arrival are computed in float64 and the state is rounded to its dtype after each; the estimate is computed in the dtype of `log_probs`, or in float32 when they are of a lower precision. The table is encoded at most once per call (not at all in a one-step run) and converted once to the estimate's dtype (about 445 MiB at `V = 151,936`, `D = 768` in float32); each step holds the probabilities (about 0.58 MiB per position at that `V`), and with `top_p < 1` also their sorted copy and its int64 order.
- **What the network must do with `self_condition`** (declared, not checked), as for the objective: read it as an estimate of the clean state in the embedding space, with the state's shape, and treat zeros as no estimate.
- **Checks** when sampling starts (`IncompatibleComponentsError`): a Gaussian process whose schedule is of the class `LinearGaussianSchedule` itself, a representation with `encode` and a width, `log_probs` from the parameterization, and a network that declares `self_condition`.
- **Tests**: besides those above, a case with literal weights and two steps is repeated by hand in Python floats (the backtracked states, their times, the self-conditioning input and the tokens), the step form gives the loop's tokens, and every draw comes from the generator.

## 8. ELF

ELF (Embedded Language Flows) is a flow on the states of a frozen T5 encoder. Its components are `ELF` (the network, with the inputs of `ELFState`, and the representation: the frozen encoder and the unembedding), `ELFObjective` and `ELFSampler`, with `GaussianDiffusion(LinearGaussianSchedule(noise_scale=2))` and `X0Parameterization`. The functions are `elf_*` and `sample_logit_normal` in `dlmkit.functional.gaussian`.

### 8.1 How ELF differs from the Gaussian pieces above

| | Gaussian embedding diffusion | ELF |
|---|---|---|
| Entering the space | A learnable table, `x_0 = e_w` | `x_0 = (h − m)/s`, `h` the last hidden state of the frozen T5 encoder (contextual), `m`, `s` two scalars of the configuration |
| Leaving the space | Nearest embedding, (R) | A learned unembedding: logits `y Uᵀ + b` of the output `y` of a decoding call (ELF equation (2)); `y` need not lie in the encoder's space |
| Path | Cosine or linear | Straight, `c = 2` |
| Loss | Section 5.1 | Section 8.3: a velocity term with a clipped weight and learned guidance, and a cross-entropy branch |
| Sampler | Section 7 | Section 8.4: a random logit-normal grid, re-noising, self-conditioning and a final decoding call |

The representation satisfies neither `HasTokenEncoding` nor `HasTokenDecoding` (its docstring), so the objective and the samplers of sections 5 and 7 refuse it at assembly or when sampling starts.

### 8.2 The path and the velocity

The path is `x_t = (1 − t) x_0 + c t ε` (`LinearGaussianSchedule(c)`, section 3.1), ELF's `z_τ = τ x + (1 − τ)·2ε'` in its time `τ = 1 − t` (section 2.1); the endpoints are `x_0` at `t = 0` and `c ε` at `t = 1`, exactly (check 9). ELF's velocity toward the data is `dz/dτ = x_0 − c ε = (x_0 − x_t)/t = −u` (derived from (V) with `D = c`, `σ = c t`; ELF section 3.1 writes `v = (x − z_τ)/(1 − τ)`). `elf_velocity(x0, xt, t)` computes

```text
v(x̂_0, x_t, t) = (x̂_0 − x_t) / max(t, 0.05)
```

which is `−u` of (V) for `t ≥ 0.05` (check 9). The clip at `min_time = 0.05` is not in ELF's equations; it follows the publishers' code, which clips the same denominator (read in their sampling code).

### 8.3 `ELFObjective`

Each row draws its branch, decoding with probability `decode_probability = 0.2`, otherwise denoising (the 80% / 20% split of ELF section 4, "Training and inference").

**Denoising rows.**

- The time is `t = sigmoid(1.5 + 0.8 n)`, `n` standard normal, with no floor: ELF's `τ = sigmoid(N(−1.5, 0.8²))` (Appendix C.1) in this library's time, since `1 − sigmoid(y) = sigmoid(−y)` (derived).
- `x_t` is drawn by the process (`c = 2`); the guidance scale `ω` is drawn per row with `1 + ω` log-uniform on `[1.5, 6]` (`sample_elf_guidance_scale`; ELF Appendix C.1 says `ω ∈ [0.5, 5.0]` from "a power distribution biased toward smaller values"; the code's law is the publishers' setting according to its docstring, not re-checked here).
- With probability 0.5 a row is self-conditioned: two passes without gradient give `x̂_u` (conditioned on zero) and `x̂_c` (conditioned on `x̂_u`), and the training pass is conditioned on `x̂_u`. In the other rows the training pass is conditioned on zero.
- The loss per position is `(1/D) ‖v(x̂_0, x_t, t) − v_target‖²`, the mean over the width, with the target below. For an unguided row this is `(1/D) ‖x̂_0 − x_0‖² / max(t, 0.05)²` (derived from the form of `v`), ELF equation (1)'s `‖x_θ − x‖²/(1 − τ)²` with the clip and the mean over the width in place of the sum. Compared with `GaussianX0Objective(weighting="velocity")` on the same path, the weight is `1/max(t, 0.05)²` instead of `1/t²`.

The target of a self-conditioned row is ELF equation (5) (`elf_guided_velocity`); that of the other rows is `v(x_0, x_t, t)`:

```text
v_target = v(x_0, x_t, t) + (1 − 1/ω) (v(x̂_c, x_t, t) − v(x̂_u, x_t, t))
```

**Decoding rows.** Per position `λ = sigmoid(0.8 + 0.8 n)` and the input `λ x_0 + (1 − λ) 5 ε`, at time 0 (ELF's `τ = 1`), conditioned on zero, with the row's `ω`; the loss per position is the cross-entropy of the unembedding's logits of the prediction against the tokens (ELF equation (2); Appendix C.1 gives `P_mean = 0.8`, `P_std = 0.8` and the noise scale 5 for OpenWebText).

**Total.** `(Σ_{denoising positions} squared error + Σ_{decoding positions} cross-entropy) / N`, one denominator over the valid positions. The branch is drawn per row (the class docstring records that the publishers' JAX training draws it per device).

This objective is not a likelihood bound, for the reasons of section 5.2 and because of the guidance target.

### 8.4 `ELFSampler`

Each call draws a grid `1 = t_0 > t_1 ≥ … ≥ t_{N−1} > t_N = 0` whose interior times are `N − 1` sorted draws of `sigmoid(1.5 + 0.8 n)` (ELF Appendix C.2, read in this library's time). Starting from `x = c ε` at `t = 1`, every interval from `t` to `t_next` but the last first steps back toward noise, then follows the flow:

```text
a = clip(1 − γ (t − t_next), 0, 1),    t_back = 1 − a (1 − t),    z_back = a x + (1 − a) c ξ
x̂_0 = model.predict(z_back, t_back, self-conditioned on the previous x̂_0, ω)
x ← z_back + (t_back − t_next) v(x̂_0, z_back, t_back)
```

The last interval is the deterministic step (`a = 1`, `t_back = t`), and `γ = 0` makes every interval deterministic. The final state at `t = 0` is passed through one more call in the decoding mode, whose output is unembedded to tokens (argmax). `nfe = N + 1`.

- **Relation to the ODE sampler**: with `a = 1` and `t ≥ 0.05` the update is `x + (t_next − t) u(x, t)` with `u` of (V) for the straight path, the Euler step of section 7.2 on `LinearGaussianSchedule(c)` (derived; check 9 for `c = 2`). The differences from `GaussianODESampler` are the random grid, the re-noising, the self-conditioning and guidance inputs, the clip, the final state (`ELFSampler` integrates the last interval to `t = 0` with a deterministic step and then makes one more call in the decoding mode, whose output is unembedded, where `GaussianODESampler` replaces the last interval by the prediction and rounds it to the nearest embedding), and the schedule check of section 7.2, which refuses `c = 2`.
- **Re-noising is not the path's law**: from a state of the path at `t`, `x = (1 − t) x_0 + c t ε`, the re-noised state has data coefficient `a(1 − t) = 1 − t_back`, as on the path, but noise of standard deviation `c √(a² t² + (1 − a)²)`, below the path's `c t_back = c(a t + 1 − a)` whenever `0 < a < 1` and `t > 0` (derived: the difference of the squares is `2 a t (1 − a) c²`; check 9 measures `0.745` against `0.980` at `t = 0.4`, `t_next = 0.3`, `γ = 1.5`). The docstring of `elf_renoise` states the same.
- **Difference from ELF's Algorithm 6**: the paper's SDE step re-noises with unscaled noise `e`, computes `v` at `z_back` with the unclipped `1 − τ_back`, and updates the **original** state over the interval, `z ← z + dt · v` (Appendix C.2: "its clean-embedding prediction is used to update the original state"). DLMKit scales the noise by `c`, clips the denominator, and updates **the re-noised state** from `t_back` to `t_next`. The publishers' sampling code does the same as DLMKit on these three points (read for cross-checking). The sampler is checked against recorded reference outputs ([Validation](validation/reference-outputs.md)), not against the paper's algorithm.

## 9. Not implemented

Stated so that the components above are not read as more than they are:

- Diffusion-LM's `sqrt` schedule, its clamping trick, its `σ_0` step from words to `x_0`, and its prior and `t = 1` terms (section 6.3).
- Learned or variational schedules (VDM sections 3.2, 5), and any continuous-time likelihood bound for continuous models (VDM equations (11), (15)); see [Likelihood bound](concepts/evaluation/likelihood-bound.md#what-is-not-bounded).
- Self-conditioning in sampling outside ELF and FLUNG (DDiT and Transformer read the state field `self_condition` when configured with `self_condition=True`; `GaussianCrossEntropyObjective` trains with it, section 5.3, and `FLUNGSampler` passes the previous estimate, section 7.3; no other built-in sampler uses it); classifier or classifier-free guidance for Gaussian embedding diffusion; ELF's classifier-free guidance on a condition and its conditional generation (the ELF objective refuses a target mask, and the sampler takes no prompt).
- An `ε`-prediction parameterisation (the parameterisations are `X0Parameterization` and `VelocityParameterization`).
- `GaussianODESampler` on schedules with `σ(1)` farther than `10⁻⁶` from 1 (section 7.2); higher-order or adaptive ODE solvers; stochastic samplers other than the ancestral one, ELF's and FLUNG's.
- A context kept clean in the continuous space (`GaussianX0Objective`, `ELFObjective` and `GaussianCrossEntropyObjective` refuse a target mask).
- Of FLUNG, for a network trained with DLMKit (the published model has its block-by-block generation, [FLUNG](models/flung.md)): its semi-autoregressive block training, its block-by-block generation with a cache, its early stop, its self-conditioning guidance, its flow-map and distillation parts, the ODE sampler of its small-scale ablations, and its post-training; no published weights are read, and nothing in the paper has been reproduced. The fixed row norm, the two functions of section 6.4, its training objective with self-conditioning (section 5.3), its time distribution (section 6.5), its stochastic sampler without blocks (section 7.3) and a network that reads continuous states and returns logits over the vocabulary (DDiT or Transformer with `output="logits"`), which can also read a self-conditioning input (`self_condition=True`), exist. `flung_method(objective=flung_objective(...))` returns the method, for an `EmbeddingDiffusionModel` built in code (section 6.6).

## 10. Results of checking against the code

| Code | Paper | Result |
|---|---|---|
| `gaussian_corrupt`, `GaussianDiffusion.corrupt` | VDM equation (1); DDPM equation (4) | Agrees (check 2) |
| `CosineGaussianSchedule` | Nichol equation (17) with `s = 0` | Agrees with the offset removed, as its docstring says |
| `LinearGaussianSchedule` | FM equation (20) with `σ_min = 0` (`c = 1`); ELF section 3.1 and Appendix C.1 (`c = 2`) | Agrees |
| `gaussian_posterior` | VDM equations (20)–(26); DDPM equations (6), (7) | Agrees (check 3) |
| `velocity_from_x0`, `x0_from_velocity` | Song equation (13) with Tweedie's formula; FM equation (15) | Agrees (derived in section 4; check 4) |
| `velocity_loss_weight`, `GaussianX0Objective(weighting="velocity")` | FM equation (9) | Agrees, up to the mean over the width (section 5.2; checks 5, 6) |
| `GaussianX0Objective` | Diffusion-LM Appendix E | Differs as listed in section 6.3 |
| `GaussianAncestralSampler` | VDM equation (9); DDPM section 3.2 with `σ_t² = β̃_t` | Agrees; not exact with exact predictions (check 8) |
| `GaussianODESampler` | Song equation (13); EDM Algorithm 1 | Agrees, except that the last interval is replaced by the prediction (section 7.2; check 7) |
| `elf_velocity`, `ELFObjective` | ELF equations (1), (2), (5), Appendix C.1 | Agrees, except for the clip at 0.05 and the mean over the width (sections 8.2, 8.3) |
| `ELFSampler`, `elf_renoise_time`, `elf_renoise`, `elf_flow_step` | ELF Appendix C.2, Algorithm 6 | Differs from Algorithm 6 on three points (section 8.4); agrees with the publishers' sampling code on them |
| `decodability_boundary` | FLUNG equation (10), Appendix B equation (20) | Agrees; the paper's two values recomputed, and the statement checked against the recovery probability on random unit rows and a simulation of nearest-vertex decoding (section 6.4) |
| `expected_embedding`, `EmbeddingRepresentationConfig(row_norm=c)` | FLUNG equations (7), (9) | Agrees |
| `flung_backtrack`, `FLUNGSampler` | FLUNG Appendix D, equations (21), (22) | Agrees; the settings the paper does not state follow the publisher's released inference code or are DLMKit's choices (section 7.3) |

**Validation status.** Gaussian embedding diffusion is checked against recorded reference outputs of tiny configurations with random weights ([Validation](validation/reference-outputs.md)), never against a published number. ELF-B's published weights are checked against recorded reference outputs on the same page.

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
# (x_s, x_t) given x_0 under the Markov coupling: Cov(x_s, x_t) =
# alpha_t|s sigma_s^2, Var(x_t) = sigma_t^2. This checks the function against
# the formula; GaussianDiffusion.corrupt draws marginals only.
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

# The two couplings of section 3.2 share the marginals and differ as joints:
# shared noise gives Cov(x_s, x_t | x_0) = sigma_s sigma_t, the Markov
# transition alpha_t|s sigma_s^2 (cosine, s = 0.3, t = 0.6, x_0 = 0).
schedule = SCHEDULES["cosine"]
a_s, s_s, _, _ = values(schedule, [0.3])
a_t, s_t, _, _ = values(schedule, [0.6])
eps = torch.randn(N, generator=gen, dtype=f64)
fresh = torch.randn(N, generator=gen, dtype=f64)
shared_s, shared_t = s_s * eps, s_t * eps
markov_t = (a_t / a_s) * shared_s + (s_t**2 - (a_t / a_s) ** 2 * s_s**2).sqrt() * fresh
cov_shared = (shared_s * shared_t).mean().item()
cov_markov = (shared_s * markov_t).mean().item()
expected = {"shared": (s_s * s_t).item(), "markov": ((a_t / a_s) * s_s**2).item()}
print(
    f"Cov(x_s, x_t): shared noise {cov_shared:.4f} (closed form "
    f"{expected['shared']:.4f}), Markov {cov_markov:.4f} ({expected['markov']:.4f}); "
    f"Var(x_t) {shared_t.var().item():.4f} and {markov_t.var().item():.4f}"
)
# Each product has variance at most 2 sigma_s^2 sigma_t^2 here, so 5 standard
# errors are within 5 sqrt(2) sigma_s sigma_t / sqrt(N).
tol = 5 * math.sqrt(2) * expected["shared"] / math.sqrt(N)
assert abs(cov_shared - expected["shared"]) < tol
assert abs(cov_markov - expected["markov"]) < tol
assert expected["shared"] - expected["markov"] > 10 * tol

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


# The target is detached and x_t is not: the gradient of the squared error
# alone (no rounding term) on the embedding table equals the gradient with the
# target replaced by a constant copy, which flows through x_t only, and differs
# from the gradient with a target that carries gradient. The by-hand losses
# repeat the objective's draws (the times, then the noise) from the same seed.
def embedding_grad(loss_of):
    model = AffineStandIn(schedule)
    model.zero_grad()
    loss_of(model).backward()
    return model.representation.embedding.weight.grad.clone()


def by_hand(detach):
    def loss_of(model):
        draws = torch.Generator().manual_seed(1)
        x0 = model.representation.encode(ids)
        t = objective.time_sampler.sample(4, device=x0.device, generator=draws)
        xt = model.process.corrupt(x0, t, generator=draws).state.x
        target = x0.detach() if detach else x0
        return ((0.5 * xt + 0.1 - target) ** 2).mean()

    return loss_of


objective = GaussianX0Objective(rounding_weight=0.0)
g_objective = embedding_grad(
    lambda m: objective(m, ids, generator=torch.Generator().manual_seed(1)).loss
)
g_constant = embedding_grad(by_hand(detach=True))
g_carrying = embedding_grad(by_hand(detach=False))
gap_constant = (g_objective - g_constant).abs().max().item()
gap_carrying = (g_objective - g_carrying).abs().max().item()
print(
    f"squared error's embedding gradient: vs constant target {gap_constant:.1e}, "
    f"vs target with gradient {gap_carrying:.1e} (norm {g_objective.norm().item():.3f})"
)
assert gap_constant < 1e-6 and gap_carrying > 1e-3 and g_objective.norm().item() > 0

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
            sampler = GaussianODESampler(
                LinearTimeGrid(steps, t_end=0.0), method=method
            )
            out = sampler.sample_bound(
                model,
                batch_size=B,
                seq_len=1,
                generator=torch.Generator().manual_seed(2),
            )
            # The prior is the sampler's only draw.
            z = torch.randn(
                B, 1, 1, generator=torch.Generator().manual_seed(2)
            ).double()
            a, s, _, _ = values(schedule, [1.0 / steps])
            exact = MU + a * S**2 * z / (a**2 * S**2 + s**2).sqrt()
            errors[method, steps] = (
                (out.final_state.double() - exact).abs().max().item()
            )
    print(
        f"ODE, {name}: "
        + ", ".join(f"{m} {k}: {e:.1e}" for (m, k), e in errors.items())
    )
    for method in ("euler", "heun"):
        assert errors[method, 8] > errors[method, 32] > errors[method, 128]
    assert all(errors["heun", k] < errors["euler", k] for k in (8, 32, 128))

# The ODE sampler refuses sigma(1) != 1, ELF's straight path with c = 2 included.
try:
    GaussianODESampler(LinearTimeGrid(4)).sample_bound(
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
out = GaussianAncestralSampler(LinearTimeGrid(steps, t_end=0.0)).sample_bound(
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
    end = (
        schedule.alpha(t)[:, None, None] * x + schedule.sigma(t)[:, None, None] * noise
    )
    assert torch.equal(end, expected)
t = torch.tensor([0.05, 0.6], dtype=f64)
zt = (1 - t)[:, None, None] * x + 2 * t[:, None, None] * noise
gap_v = elf_velocity(x, zt, t) + velocity_from_x0(x, zt, *values(schedule, t))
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
rep = EmbeddingRepresentation(
    EmbeddingRepresentationConfig(vocab_size=6, embedding_dim=4)
)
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
Cov(x_s, x_t): shared noise 0.3664 (closed form 0.3673), Markov 0.1356 (0.1360); Var(x_t) 0.6530 and 0.6582
velocity vs finite differences: 3.0e-10; round trip: 4.4e-16
weighted x0 error vs velocity error: 6.5e-15; closed forms: 1.8e-16
GaussianX0Objective (x0) vs the formula: relative 8.0e-08
GaussianX0Objective (velocity) vs the formula: relative 0.0e+00
squared error's embedding gradient: vs constant target 0.0e+00, vs target with gradient 4.7e-02 (norm 0.020)
ODE, cosine: euler 8: 4.9e-02, euler 32: 2.5e-02, euler 128: 8.8e-03, heun 8: 1.9e-02, heun 32: 2.8e-03, heun 128: 1.9e-04
ODE, linear c=1: euler 8: 1.2e-01, euler 32: 5.3e-02, euler 128: 1.5e-02, heun 8: 2.1e-02, heun 32: 1.4e-03, heun 128: 8.6e-05
ODE sampler, linear c=2: ValueError (LinearGaussianSchedule: the sampler supports only schedules ...)
ancestral, 16 steps: variance 0.0559 (recursion), 0.0560 (sample); E[x0 | x_t] at t_last 0.0812; data 0.0900
ELF velocity + u: 0.0e+00
ELF deterministic step vs ODE Euler step (c=2): 0.0e+00
ELF renoise: a 0.850, t_back 0.490; noise std 0.7447 (closed form 0.7432), path 0.9800
decode_logits - log N(x; e_v, I): spread 2.1e-06, mean 3.6758 ((D/2) log 2 pi = 3.6758)
```
