# Block diffusion (BD3-LMs)

This page describes block diffusion (BD3-LMs) in DLMKit: its components, its loss, where it differs from the paper and the publishers' code, and its sampler. It is for readers who train or sample block-diffusion models; reading the published checkpoints is on [BD3-LMs](../models/bd3lm.md).

Status: implemented (0.2.0): training, a sampler (["Sampling"](#sampling) below; with an optional exact cache of the clean prefix and an optional end-of-sequence rule, both since 0.2.9), the reading of the published checkpoints (["BD3-LMs"](../models/bd3lm.md)) and the block likelihood bound (`masked_diffusion_nelbo(..., block_size=...)`, ["Likelihood bound"](evaluation/likelihood-bound.md)). The published checkpoints were compared with the paper's Table 4 on a subset of the validation split (`docs/validation.md`); a one-hour fine-tune of the pretrained checkpoint to block size 16 through the Lightning path lowered the block-size-16 NELBO estimate truncated at `t_min = 1e-3` (not an upper bound) on held-out rows by the pre-registered trend criterion (`docs/validation.md`); fine-tuning at the paper's length is not verified

Block diffusion (Arriola et al., 2025, "Block Diffusion: Interpolating Between Autoregressive and Diffusion Language Models", arXiv:2503.09573) splits a sequence of `L` tokens into `L / L'` blocks of `L'` tokens (`block_size`), models the blocks autoregressively, `log p(x) = Σ_b log p(x^b | x^{<b})` (eq. 4), and each block by masked diffusion given the clean earlier blocks. The negative log-likelihood is bounded by the sum of the blocks' bounds (eq. 6); for masked diffusion this is the NELBO of eq. 8, `Σ_b E_{t ~ U[0, 1]} E_q [α'_t / (1 − α_t)] log p(x^b | x_t^b, x^{<b})`, estimated with one time `t(k, b)` for each sequence `k` and block `b` (eq. 9). It is built from the core of ["Attention structure, position ids and a time per position"](attention-structure.md) and adds no kind of component:

| Part | Name | What it does |
|---|---|---|
| Pure functions | `dlmkit.functional.block` | `block_ids(length, block_size)`, `block_causal_structure(length, block_size)` (`[1, 1, L, L]`), `block_diffusion_structure(length, block_size)` (`[1, 1, 2L, 2L]`, the masks `M_BD`, `M_OBC`, `M_BC` of Suppl. B.6), `two_stream_position_ids(length)` (`[1, 2L]`, both halves at `0 .. L - 1`), `block_masked_nll(log_probs, x0, xt, mask_token_id, block_size, scored=None)` (`[B, L / L']`). `ValueError` when `L` is not a whole number of blocks. `two_stream_structure(groups, clean_ranks=None)` (unreleased) is the general two-stream structure (below); `block_diffusion_structure` is it with the blocks as groups |
| State | `dlmkit.objectives.two_stream_state(xt, x0, t, attention_mask, structure)` (unreleased) | The two-stream input `x_t ⊕ x` under a given structure (below), on which the objective and the block likelihood bound predict |
| Time distribution | `ClippedUniformTimeSampler(low, high, low_discrepancy=True, independent_strata=True, permute_strata=False)`, registered as `clipped_uniform` | Times uniform on `[low, high]` (`0 < low <= high <= 1`), stratified like `UniformTimeSampler`, with the same `permute_strata`. `ClippedUniformTimeSampler(eps, 1.0, ...)` draws the same times as `UniformTimeSampler(eps, ...)`, and leaves the generator in the same state, bit for bit |
| Objective | `BlockDiffusionObjective(block_size, time_sampler=None, resample=False, *, clean_stream="block_causal", time_per="block", ar_weight=0, diffusion_weight=1)`, registered as `block_diffusion` (the four keyword-only options are unreleased) | The loss below (the options in [A causal clean stream and the autoregressive term](#a-causal-clean-stream-and-the-autoregressive-term)). Requires `"attention_structure"`, `"position_ids"` and `"positionwise_time"` of the network and `"positionwise_time"` of the process, so a time-conditioned DDiT, `TransformerModel`, Dream with `shift_logits` (its published configuration; without the shift it is accepted, see the capability table in [Attention structure, position ids and a time per position](attention-structure.md)), ELF, and a user process that does not declare a time per position are refused at assembly (`IncompatibleComponentsError`). LLaDA is accepted. |
| Sampler | `dlmkit.samplers.BlockDiffusionSampler(block_size, *, reveal="first_hitting", time_grid=None, top_p=None, sampling_dtype="float64", use_cache=False, eos_token_id=None, pad_token_id=None)`, registered as `block_diffusion` (the sampler kind; the objective of the same name is another component), and its step form `BlockDiffusionScheduler` | Generates block by block, by default without a cache (["Sampling"](#sampling) below) |
| Range tuning | `dlmkit.objectives.clipped_range_variance(model, batches, candidates, *, block_size, generator)` | An estimate of the criterion of Sec. 5.3, `min_{β, ω} Var_{X, t}[L(X; θ, β, ω)]`, the variance over batches and their draws of the batch estimator of eq. 9 (a proxy for the variance of its gradient): for each candidate `(low, high)`, the sample variance over the given batches (at least two) of the objective's loss with `ClippedUniformTimeSampler(low, high)`, each batch with its own draws, without gradients. The paper states the criterion `Var_{X, t}[L]` and gives an explicit `M`-batch sample-variance formula for the gradient variance (eq. 10); the loss-variance estimate here is the analogous one. The result is a sample variance over the given batches, so the smallest one estimates the range that minimises the population variance (with few batches the ranking can differ). The loss is per scored token: when every row of every batch has the same number `L` of scored tokens, it is eq. 9's per-sequence estimate divided by `L` for every batch, so the chosen range is the same; with different numbers of scored tokens across batches, the ranking can differ from that of eq. 9's estimate. The model runs under `dlmkit.samplers.sampling_mode` (eval mode, each module's mode restored afterwards, also on an exception); fewer than two batches, or a length that is not a whole number of blocks, is refused before anything is drawn. The publisher's code computes another statistic (the variance over the blocks of one batch of each block's loss, summed over the batches) |
| Preset | `dlmkit.models.bd3lm_config(*, block_size=4, vocab_size=None, mask_token_id=None, network=None, time_sampler=None, objective=None, sampler=None, **network_options)` | The DDiT layout of the released BD3-LM checkpoints (that of `mdlm_config`, without time conditioning), `MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), 50257)`, SUBS, `BlockDiffusionObjective(block_size, time_sampler)`, and the default sampler `BlockDiffusionSampler(block_size)` |

One call of the objective draws, from its generator and in this order: `B × L / L'` times from the time distribution; when there is more than one block per row, a permutation `order` of the `B × L / L'` cells (`torch.randperm`), cell `j` (row-major: the blocks of the first sequence, then the next) taking time number `order[j]`; then the corruption.

A stratified distribution returns its times in stratum order, so without the permutation a block's time would depend on its position (with `independent_strata`, the first block of the first row would always be in the lowest stratum, which can bias the loss when the blocks' losses depend differently on the time); with it, each cell's time follows the pooled distribution of the distribution's draws whatever its position (uniform over the range for `UniformTimeSampler` and `ClippedUniformTimeSampler`; another distribution's own law otherwise, such as `LogitNormalTimeSampler`'s), and the set of times keeps its strata. The paper's low-discrepancy sampler (Suppl. C.4, `t(k, b) ∼ U[((k − 1)B + b − 1) / KB, ((k − 1)B + b) / KB]`) and the publisher's code assign the strata to the cells in row-major order, without a permutation. With one block per row no permutation is drawn, so the draws are those of `MDLMObjective`, and, as for `MDLMObjective`, a stratified distribution with `independent_strata=True` and `permute_strata=False` (the default) gives row `i` the `i`-th stratum: the estimate is then unbiased over batches whose rows are exchangeable (shuffled data), and for a batch whose row order is related to its rows' content it can be biased ([Row order and per-row strata](data-and-training.md#row-order-and-per-row-strata)).

`permute_strata=True` on the time distribution assigns its strata by a permutation drawn at each call. With one block per row it gives each row a time uniform over the range whatever its position, as for `MDLMObjective`. With more than one block per row the objective's own permutation already does that: the option is then redundant, leaves the distribution of the cells' times as it is, and draws one more permutation from the generator (so the draws differ from those without it from the same seed). The objective's behaviour without it, the default, is unchanged.

The times are read as one per block under the rule of "The shape of a time", each position takes its block's time, and the process corrupts at that time per position; context positions (`target_mask` False, `labels` of -100) are restored to their clean tokens and padding is left as it is. The objective then predicts every block in one forward pass over the two-stream input `x_t ⊕ x` (`2L` positions, the clean half at time 0, the padding mask repeated for both halves) with `block_diffusion_structure` and `two_stream_position_ids`, and keeps the predictions of the noisy half.

The two-stream input is public (unreleased), for methods that predict every group of a sequence given the clean earlier groups in one call. `dlmkit.functional.block.two_stream_structure(groups, clean_ranks=None)` builds the structure `[B, 1, 2L, 2L]` (`B` is 1 when both arguments have one row) from integer `groups` and `clean_ranks`, each `[B, L]` or `[1, L]`: a noisy query attends to the noisy keys of its own group and to the clean keys of the earlier groups, a clean query attends to the clean keys whose rank is at most its own (the groups when `clean_ranks` is `None`), and no clean query attends to a noisy key; every query may attend to its own key. With the blocks as groups, `two_stream_structure(block_ids(L, L')[None])` is `block_diffusion_structure(L, L')`, bit for bit. With the positions as clean ranks, `two_stream_structure(block_ids(L, L')[None], torch.arange(L)[None])`, the clean stream is causal token by token (each clean position sees the clean positions up to itself, as in a causal call on the clean sequence); no built-in objective uses this form yet. With per-row ranks as groups it is the structure of `examples/set_diffusion.py`. A non-integer argument raises `TypeError`, a shape other than these `ValueError`. `dlmkit.objectives.two_stream_state(xt, x0, t, attention_mask, structure)` builds the state from the noisy and clean tokens `[B, L]`, a time per noisy position `[B, L]` and the structure, as described above (`ValueError` when the shapes of the tokens, the time and the padding mask differ; the structure is not changed for padding: when the model combines it with the padding mask, no valid query attends to a padded key, while a padded query still attends to its own key, so that no attention row is empty); the objective and the block likelihood bound predict on `two_stream_state(..., block_diffusion_structure(L, L'))`. The structure and every field of the state are exactly those of the previous construction, written out in `tests/objectives/test_block_diffusion_previous.py`, over a grid of lengths, block sizes, layouts and dtypes, and on small models on the CPU the objective's loss and metrics and the bound's values, run with either construction from the same weights and generator, are equal bit for bit, as are the generator states after them.

Each block's NLL over its masked, scored positions is summed and multiplied once by the block's weight `-α'(t_b) / (1 - α(t_b))`; the batch's sum is divided by the number of scored tokens (nats per token, as in `MDLMObjective`). Only the noisy half's masked, scored positions carry gradient to the loss; the clean half reaches it only through attention.

What the loss estimates depends on the time distribution and on `resample`:

- The full range (`UniformTimeSampler(eps)`, the default, `eps = 1e-3`): an estimate of the NELBO of eq. 8 per scored token (unbiased under the conditions above), except that the times lie in `[eps, 1]`. The estimate is `1 / (1 − eps)` times the integral over `[eps, 1]`; it leaves out the integral over `[0, eps)`, about `eps` times the integrand near 0 (each token's negative log-likelihood given the rest of its block and the earlier blocks). With context positions (`labels` of -100) in a later block than the row's first scored block, the earlier blocks do not see that context (each attends to its own and the earlier blocks only): the loss then leaves it out of the conditioning, and does not estimate a bound of `−log p(targets | context)` with all the context. (The likelihood bound with a `block_size` refuses such inputs, [Likelihood bound](evaluation/likelihood-bound.md).)
- A clipped range (`ClippedUniformTimeSampler(β, ω)`): the times are drawn only in `[β, ω]`, with the weight of the schedule at the drawn time. Times are mask rates only for the linear schedule `α_t = 1 − t` (`LogLinearInterpolatingSchedule(eps=0.0)`, the schedule of `bd3lm_config`), whose weight is `1 / t`; the rest of this item is for that schedule. For `β < ω` the loss estimates `1 / (ω − β)` times the part of the eq. 8 integral over mask rates in `[β, ω]`: the interior, renormalised by the length of the range. For `β = ω` it is the integrand at the single mask rate `β` (with `β = ω = 1` every eligible token is masked). Either way it is a training objective intended to reduce the variance of the loss (Sec. 5.2 and 5.3; whether it does depends on the range and the model), not in general a bound on the negative log-likelihood.
- Training with `resample=True`: the corruption is further conditioned on each block's masked fraction lying in the range. Not a bound either.

The paper and the implementation describe the clipped schedule in two ways. Sec. 5.2 states it through its time derivative, `α'_t ≈ 1 / (β − ω)` inside the range, the mask probability being about 0 before the range and about 1 after it; Suppl. C.4 describes drawing `t` uniformly and setting `1 − α_t = β + (ω − β) t`. The publisher's code, with which the released weights were trained, and DLMKit draw `t` uniformly in `[β, ω]` under the linear schedule, so that `t` is the mask rate, and weight by `1 / t`.

Written in the mask rate `m = 1 − α_t` (`dm = −α'_t dt`), eq. 8 is an integral over `m ∈ [0, 1]` whatever the schedule, so the descriptions agree on the interior `[β, ω]` up to the normalisation, and differ in the contributions of the mask rates outside the range (the steep transitions of Sec. 5.2's schedule), which the clipped objective leaves out. The publisher's code also sets the weight to 1 when the lower end of the range is above 0.5 (for block size 1 under the linear schedule at `t = 1`, `1 / t` is 1 as well); DLMKit uses the schedule's weight in every case. The released checkpoints store the ranges `[0.45, 0.95]` (`L' = 4`), `[0.35, 0.85]` (`L' = 8`) and `[0.30, 0.80]` (`L' = 16`).

Two further differences from the publisher's code, both deliberate:

- The loss is divided by the number of scored tokens; the publisher keeps the first position of each training row clean and divides by all positions, whereas here a clean position is a context position and is not counted.
- `resample=True` is the publisher's rejection step for clipped ranges (off by default, as in the published configurations). A block's masked fraction is counted over its eligible positions (valid and not context), and blocks without one are skipped; after corrupting and restoring the context, every block whose fraction is outside `[low, high]` is corrupted again, at the same time and with its context restored, until none is, so the input the network sees satisfies the condition. A batch with a block whose `n` eligible positions admit no fraction `k / n` in the range is refused with `ValueError` before anything is drawn, and resampling stops with `RuntimeError` after 1000 rounds. The publisher counts over the whole block (its training rows are packed, without padding) and skips a bound that sits at the end of the range; here both bounds always apply.

No code of the publisher was copied; the objective is written from the equations.

Other consumers. A model whose current objective is this one reads the network's predictions under the structure the objective builds, so the consumers that predict on states without a structure refuse it with `IncompatibleComponentsError` (`dlmkit.protocols.check_required_structure`, a rule on the objective's declared `requires_network`, not on its class):

- the likelihood bound `masked_diffusion_nelbo` and `check_masked_bound` (and so the task `MaskedLikelihoodBound`, the evaluation runner and the lm-evaluation-harness bridge);
- every built-in sampler's `check` (called when sampling starts, by the runner, by the harness bridge and when a step form is built);
- the generic loop for its scheduler (which must also build structured states with `model_state`);
- the Diffusers bridge (`PipelineModel`, `DiffusersSchedulerSampler`).

A consumer that builds the structure declares `"attention_structure"` in its own `requires_network` and is accepted, as `BlockDiffusionSampler` does (["Sampling"](#sampling) below), and so is the likelihood bound with a `block_size` (`masked_diffusion_nelbo(..., block_size=...)`, ["Likelihood bound"](evaluation/likelihood-bound.md)), which predicts on this objective's two-stream input. The check reads the current objective, not the training history: swapping in an objective that requires no structure lifts the refusal, whether or not the weights were trained that way.

In tests on the CPU with a deterministic forward pass (eval mode, or a dropout of 0), one block (`L' = L`) gives `MDLMObjective`'s loss with the same time distribution and generator bit for bit, in float32 and float64, with and without padding and context positions; under the preset's linear schedule, blocks of one at `t = 1` give the autoregressive negative log-likelihood within float32 rounding (with times below 1 only in expectation over the masks, and only under the linear schedule, SUBS and a prediction that does not depend on the time); and a block's prediction agrees with a call on the clean earlier blocks followed by the noisy block within float32 rounding, and with float64 parameters the log-probabilities are equal bit for bit ([Validation](../validation.md#block-diffusion-against-other-methods)).

```python
import torch
from dlmkit.models import DiffusionLanguageModel, bd3lm_config
from dlmkit.objectives import BlockDiffusionObjective, clipped_range_variance
from dlmkit.schedules import ClippedUniformTimeSampler

# BD3-LM at a small size: blocks of 4 tokens, times clipped to [0.45, 0.95].
config = bd3lm_config(
    block_size=4,
    vocab_size=32,
    hidden_size=32,
    num_layers=2,
    num_heads=2,
    time_sampler=ClippedUniformTimeSampler(0.45, 0.95),
)
model = DiffusionLanguageModel(config)
batch = torch.randint(0, 31, (2, 16))
loss = model(input_ids=batch, generator=torch.Generator().manual_seed(0)).loss
loss.backward()

# One block is MDLM; the network must declare the structure, positions and time.
model.swap(objective=BlockDiffusionObjective(16))

# Choose a clipped range by the variance of the batch loss over batches.
variances = clipped_range_variance(
    model,
    [batch, torch.randint(0, 31, (2, 16))],
    [(0.45, 0.95), (0.3, 0.8)],
    block_size=4,
    generator=torch.Generator().manual_seed(1),
)
best = min(variances, key=variances.__getitem__)
```

## A causal clean stream and the autoregressive term

Unreleased. Four keyword-only options of `BlockDiffusionObjective` change the clean stream, how times are drawn and what the loss sums; their defaults are the objective above, and with them its losses, metrics, gradients and random draws are bit for bit those of the objective before the options existed (compared in the same process with the previous objective written out in `tests/objectives/test_block_diffusion_previous.py`). The defaults are left out of the saved configuration, so a configuration written before them is read as before.

| Option | Values | Meaning |
|---|---|---|
| `clean_stream` | `"block_causal"` (default), `"causal"` | The clean half's structure: Suppl. B.6's, or causal token by token (`two_stream_structure(block_ids(L, L')[None], torch.arange(L)[None])`; each clean position sees the clean positions up to itself, as in a causal call on the clean sequence). The noisy half sees the clean positions of the earlier blocks in both |
| `time_per` | `"block"` (default), `"row"` | One time per block (drawn and permuted as above), or one per row given to all of its blocks: `B` times from the distribution, no permutation, then the corruption. Both estimate the sum of the blocks' bounds without bias (the expectation is linear; a shared time only correlates the blocks' terms); with one block per row they are the same |
| `ar_weight` | at least 0, default 0 | The weight of the autoregressive term (below); 0 leaves it out. Above 0 it needs `clean_stream="causal"` (`ValueError` otherwise) |
| `diffusion_weight` | at least 0, default 1 | The weight of the diffusion term |

The loss is `diffusion_weight · diffusion_loss + ar_weight · ar_loss`, each term the mean over its own counted tokens. `diffusion_loss` is the loss above (per scored token). `ar_loss` is the next-token cross-entropy of the clean half's `logits`, cast to float32 as the parameterizations' log-softmax: the output at clean position `j − 1` predicts the token at `j`, counted at the positions `j ≥ 1` that are scored (valid and not context) and whose previous position is valid (context may be conditioned on, padding is not). A batch with no such position raises `ValueError`. The two terms come from the same forward pass. With the term, the metrics `ar_loss` and `ar_loss_bits` are added to `diffusion_loss` and `diffusion_loss_bits` (each its term before its weight), and the objective requires `("log_probs", "logits")` from the parameterization, so `SUBSParameterization` (which provides no `logits`) is refused when the model is assembled; `SoftmaxParameterization` provides both.

Under the block-causal clean stream a clean position sees the later positions of its block, so its output is not a next-token prediction: that is why the term needs the causal clean stream. With it, on the tiny Nemotron-Labs-Diffusion port in float64 on the CPU (random weights), the clean half's logits equal bit for bit those of a causal call on the clean sequence alone and of transformers' `Ministral3ForCausalLM` with the same weights, each noisy block's logits equal bit for bit those of `NemotronDiffusionSampler`'s uncached block call, the autoregressive term reaches no noisy input and the diffusion term of a block no clean input of that block or later (gradients exactly zero, with padding and context), and the loss and gradient equal those of the separate calls (relative tolerances 1e-6 and 1e-5: the log-probabilities are float32) (`tests/objectives/test_causal_clean_block_diffusion.py`).

**Which sampler.** The clean stream the model was trained with should be the one the sampler computes the committed prefix with, or training and generation use different conditionals. `clean_stream="causal"` matches `NemotronDiffusionSampler` (its prompt and commit calls are causal token by token); `"block_causal"` matches `BlockDiffusionSampler` (its prefix is block-causal). No sampler checks this: the pairing is the user's choice.

**The likelihood bound.** `masked_diffusion_nelbo(..., block_size=...)` predicts each block given a block-causal clean prefix, so it (and `check_masked_bound` with `block_size`) refuses with `IncompatibleComponentsError` a model whose current objective is a `BlockDiffusionObjective` with `clean_stream="causal"`; it would evaluate other conditionals than those trained. A time per row does not change what the bound evaluates and is accepted.

**Nemotron-Labs-Diffusion's recipe.** The technical report's training objective, `L = L_AR + 0.3 L_diff` with a causal clean stream and one masked fraction per row, is this combination of the options (the preset `nemotron_diffusion_config()` keeps `MDLMObjective` as its default objective; the block size is a choice, the model card decodes with blocks of 32):

```python
from dlmkit.objectives import BlockDiffusionObjective
from dlmkit.schedules import UniformTimeSampler

objective = BlockDiffusionObjective(
    32,
    UniformTimeSampler(eps=1e-3, low_discrepancy=False),
    clean_stream="causal",
    time_per="row",
    ar_weight=1.0,
    diffusion_weight=0.3,
)
```

It differs from the publisher's training in these ways:

- **Normalisation.** Each term is a mean over its own counted tokens. The publisher's code divides the sum of both terms by the number of masked and autoregressive tokens together. The relative weight of the two terms is the same in both forms (the ratio of the two sums stays 0.3); the overall scale differs (about 2/3 with uniform times, varying from batch to batch).
- **Which positions the autoregressive term counts.** Only scored positions `j ≥ 1` (not context, not padding, with a valid previous position). The publisher's training code counts every position of the micro-batch; the technical report states that in fine-tuning only the answer is counted.
- **The query scaling of Llama 4's attention** is computed from each half's positions (`0 .. L − 1`, as in a generation call), and differs from the publisher's two-stream computation only when `2L` exceeds 16384.
- **Masked fractions per data-parallel rank.** The seeds of the corruption on each rank are the distributed training's seed handling, outside the objective.


## Sampling

`BlockDiffusionSampler(block_size, *, reveal="first_hitting", time_grid=None, top_p=None, sampling_dtype="float64", use_cache=False, eos_token_id=None, pad_token_id=None)` generates block by block, by default without a cache (["The cache"](#the-cache) below) and without ending rows at EOS (["Ending rows at EOS"](#ending-rows-at-eos) below). Each model call is on the clean prefix and the current block, under the structure with which `BlockDiffusionObjective` trains the block's predictions. Step by step:

1. The canvas of `L` positions is split into blocks of `L'` positions aligned to position 0; `L` must be a whole number of blocks (`ValueError` when sampling starts, before anything is drawn, also from the evaluation runner's check of each batch). A fixed position in a later block than a free position of its row is refused (`ValueError`, before anything is drawn): generation goes left to right over blocks, and an earlier block's calls cannot see it. The prior (all masks) is drawn and the prompt placed.
2. The calls are planned from the fixed positions. A block whose positions are all fixed is skipped without a call. With `"first_hitting"` a block takes as many calls as its row with the most free positions has; with `"ancestral"`, the grid's number of steps.
3. For the block `lo .. hi − 1`, each call is on `x[:, :hi]`, with `block_causal_structure(hi, L')`, the explicit positions `0 .. hi − 1` and one time per position: 0 on the prefix and the block's time on the block (first hitting: the row's drawn hitting time, step 4; ancestral: the grid time). The prediction of the block's positions is used.
4. `"first_hitting"`: the first-hitting form of the reverse process (Zheng et al., 2024; the paper's Suppl. C.5, `t_{n−1} = t_n u^{1/n}` under the linear schedule). Under independent masking, the `n` masked positions of a row's block at mask probability `m` were masked until independent times whose mask probabilities are uniform on `[0, m]`, so the next reveal is at mask probability `m u^{1/n}` for a uniform `u`, at a position uniform among the masked ones. Each block starts, for every row, at the mask probability of `t = 1`, `m_0 = 1 − α(1)` (1 for the preset's linear schedule; a position masked at `t = 1` has its threshold uniform on `[0, m_0]`), and `n` counts the row's masked free positions (a block that starts partly fixed starts with fewer).

    `m_0` is computed with `schedule.one_minus_alpha(1)` in `sampling_dtype`, which a schedule may compute without the cancellation of `1 − α(1)` (`LogLinearInterpolatingSchedule` does, so `eps` near 1 keeps a positive `m_0` in float32). First hitting needs `α(0) = 1` (within `1e-12` in float64: no position masked at `t = 0`, whose reveal would fall outside `[0, 1]`) and that `m_0`, as the run computes it, be positive; another schedule is refused when sampling starts (`IncompatibleComponentsError`, whose message says what to do: a schedule with a positive mask probability at `t = 1`, `sampling_dtype="float64"` when it only rounds to 0 in float32, or the ancestral mode, which takes such schedules).

    Per call, from the generator in `sampling_dtype` and in this order: one uniform per row gives the next mask probability, which `schedule.time_at_masked_fraction` maps to the time of the call, in `sampling_dtype`, rounded to float32 for the state (the identity under the linear schedule); the model is called at that time on the state before the reveal; one uniform per position of the block chooses the revealed position (the masked one with the largest uniform); its token is drawn from the prediction at that position by the exponential race (`dlmkit.functional.sample_exponential_race`). A row with no masked position left in the block keeps its state and mask probability.

    Without nucleus filtering (`top_p` unset or 1), with independent masking and predictions that are the exact conditionals of a model, the output follows that model's distribution exactly (an any-order autoregressive sampler within each block, the blocks in order); with `top_p < 1` the distribution is altered on purpose. For a network that does not read the time, the drawn times do not change the distribution of the tokens. The released code also draws the hitting time (`t ← t u^{1/n}`, one draw per step, starting at 1 in each block).

5. `"ancestral"`: the steps of `MaskedAncestralSampler` with `final_step="reveal"` over `time_grid`, restricted to the block (each masked position unmasked with probability `(α(t_{i+1}) − α(t_i)) / (1 − α(t_i))`, every position still masked revealed at the last step). Positions revealed in the same step are drawn independently, so with exact predictions the output can differ from the model's distribution when two positions of a block are revealed in one step (the error shrinks as the grid gets finer).
6. `top_p` (`None` or 1: none) filters each prediction with `dlmkit.functional.remasking.top_p_filter` before the draw: tokens are ordered by decreasing probability, and a token is kept when the probability of the tokens before it is at most `top_p` (the first is always kept); when the tokens before one reach exactly `top_p`, that one is kept too, one more than the smallest set whose probability reaches `top_p`.

Cost without a cache. `nfe` counts the model calls: with first hitting, `Σ_b max_rows(free positions of block b)` (`L` minus the prompt's length for a prefix prompt that fixes the same positions in every row); with the ancestral mode, the grid's number of steps times the number of blocks with a free position (the prediction is recomputed even when the block did not change). A call on the block ending at `hi` processes `hi` positions (attention over `hi²` pairs), so first hitting without a prompt processes `Σ_b L' (b + 1) L' = L' L (L/L' + 1) / 2 = L (L + L') / 2` positions in all (about `L² / 2` when `L'` is much smaller than `L`, and `L²` for one block covering the canvas), against `L` for an autoregressive model with a cache. The evaluation runner records `nfe` (and `nfe_per_batch`) and the sampler's configuration, from which the number of positions processed follows for a given canvas; it is not recorded separately, and an `nfe` of this sampler is not comparable with the `nfe` of a sampler that calls the model on the whole canvas at every step.

### The cache

With `use_cache=True` (since 0.2.9) the sampler keeps the clean prefix's keys and values in a transformers `DynamicCache` that it creates for the run and drops at its end ([The cache of a clean prefix](attention-structure.md#the-cache-of-a-clean-prefix)). The cached and uncached runs follow the same call plan as far as both run; only what each call computes changes. Floating-point differences can change sampled tokens and, with the end-of-sequence rule, the call at which a run stops.

- Every call passes `commit_until = lo`, the start of its block. At a block's first call the cache ends at the previous block's start, so the call computes the previous block (now clean, at time 0) and the current one, and keeps the previous block's keys and values; under the block-causal structure the previous block's rows do not see the current block, so this is allowed. The block's other calls start at `lo` and keep nothing. Fully fixed prompt blocks, which have no call, are computed and kept by the first call (the cache is empty then).
- There is no call that only writes the cache: the last block's keys and values are never written. So the plan of calls and `nfe` are those of the run without the cache, as far as both run (with the end-of-sequence rule, a cached and an uncached run are not promised to end at the same call: a small numerical difference can change where an EOS is drawn). A block's first call passes the previous block and the current one through the network (at the run's first call, the fixed prompt blocks and the current one), the other calls the current block only, each attending to the cached keys as well. With first hitting and no prompt, the calls process `L (L' + 1) − L'` positions in all, against `L (L + L') / 2` without the cache (counted positions, not a measured speed).
- Each call reads its prediction from the cache's length before it (the prediction covers only the positions after the cache).
- The model's network must declare `"prefix_cache"` (the DDiT network without time conditioning, as in the published BD3-LMs; the LLaDA port; the Nemotron-Labs-Diffusion port, and the Dream port without `shift_logits`, under the rotary embeddings `"default"` and `"yarn"`) and its parameterization must guarantee `"positionwise"` (SUBS does); both are checked when sampling starts, before the model is called (`IncompatibleComponentsError`). `use_cache` must be a `bool` (`TypeError`). A saved configuration writes `use_cache` only when it is true.
- The step form does not take the cache: `scheduler(model)` raises `ValueError` with `use_cache=True`.

What is promised is that each call's prediction is, within rounding, the uncached prediction of the same state; the tests compare them call by call along whole runs. The tokens of a cached and an uncached run are not promised to be equal, since a small numerical difference can change a discrete choice; on the tested float64 runs they were equal, which the tests keep as a regression observation, not as a proof. With `use_cache=False` (the default) the sampler draws exactly what it drew before the option existed (a test compares with recorded outputs bit for bit).

Which models it samples. The sampler requires `"attention_structure"`, `"position_ids"` and `"positionwise_time"` of the network (refused otherwise with `IncompatibleComponentsError`, as a time-conditioned DDiT is), and a parameterization that guarantees `zero_mask_probability` (a drawn token is never the mask token, so each first-hitting call reveals a position and the ancestral mode's last step leaves no mask; SUBS guarantees it, the softmax parameterization does not). When sampling starts it also refuses a model whose current objective requires no attention structure (such as `MDLMObjective`) unless one block covers the canvas: its network is not declared to have been trained under block-causal attention, and smaller blocks could sample from predictions it was not trained to make. A user who knows it was swaps in an objective that requires the structure (`model.swap(objective=BlockDiffusionObjective(block_size))`); the check reads the current objective, not the training history. With one block (`block_size == L`) the structure allows every position, and the ancestral mode with no nucleus gives the tokens of `MaskedAncestralSampler(time_grid, sampling_dtype=...)` bit for bit (tested on the CPU with an MDLM model and DDiT, whose output does not depend on explicit positions `0 .. L − 1`, an all-allowing structure or a constant per-row time; for another network this rests on the same properties).

The sampler's block size is not compared with a block objective's: sampling with another block size than the one trained with is allowed, changes the attention pattern the network sees, and is not validated as equivalent.

Padding is not taken (the released models were trained on packed rows, and padding before a row's text would move its block boundaries); prompts and fixed positions are kept, and the sampler conditions on the fixed positions of the current and earlier blocks (every call of a block sees them as clean context; a prompt that ends inside a block leaves its positions clean inside the noisy block, as context positions are in training). A fixed position after a free one in the same block conditions it (tested against the exact joint).

Step form, generic loop and bridges. `sampler.scheduler(model)` returns `BlockDiffusionScheduler`, whose `set_timesteps` takes `fixed_positions` (the generic loop passes them) to plan the calls, whose `model_state` returns the call's state (the prefix and the block, shorter than the canvas, with its structure and positions) and, with first hitting, draws the hitting time, and whose `step` reveals in the block. A custom loop calls `model_state` exactly once per step, with the same generator, before `step` (first hitting draws the hitting time there); `step` without it, or a second `model_state` for the same step, raises `RuntimeError`. Its `timesteps` are nominal: for first hitting the time corresponding to the expected mask probability of each reveal, `m_0 (n − k) / (n + 1)` for the `k`-th call of a block whose most-free row has `n` free positions (not the expected time, since the inverse is not linear in general); for the ancestral mode the grid time and start again at each block (["The step-form protocol"](samplers.md#the-step-form-protocol)). Under `StepSampler` it gives the loop form's tokens and `nfe` bit for bit.

The Diffusers bridge refuses it (`DLMKitScheduler` raises `ValueError` when built for a step form whose `model_state_fields` name an attention structure or position ids, which `LLaDA2Pipeline` cannot pass, and when preparing a step for a state that carries them; what a step form requires of the network is not read), and `PipelineModel` refuses a model whose objective requires a structure.

What is and is not the publisher's routine. The defaults (first hitting with drawn hitting times, no nucleus, float64 draws) follow the sampling configuration of the paper's released code, and the call's input matches its uncached path (the prefix and the current block). Not reproduced:

- its draws (the released code uses global random states and one hitting time per step for the batch; here every draw comes from the generator, one hitting time per row);
- its key-value cache as the publisher implements it (the cache here is DLMKit's own use of transformers' `DynamicCache`, off by default, and has not been compared with the publisher's cached path);
- its sliding window beyond the network's context;
- variable-length generation and its stopping rules (an EOS token, a low entropy; DLMKit's end-of-sequence rule, below, is its own and was not compared with that code);
- its nucleus rule, which keeps the tokens whose cumulative probability including their own is at most `p` (at least one), a set that can be smaller than `top_p_filter`'s.

The released models were sampled with `<|endoftext|>` (50256) fixed at position 0: pass it as a one-token prompt. The paper's Table 7 used nucleus sampling with `p = 0.9`, `T = 5000` steps per block with first hitting and 64-bit Gumbel draws, variable-length generation with the stopping rules, and 300 samples of lengths 1024 and 2048 (Suppl. C.5); that configuration is not a default here, and only part of it can be expressed (`BlockDiffusionSampler(block_size, top_p=0.9)`).

```python
import torch
from dlmkit.models import DiffusionLanguageModel, bd3lm_config
from dlmkit.samplers import BlockDiffusionSampler, StepSampler, default_sampler

model = DiffusionLanguageModel(
    bd3lm_config(block_size=4, vocab_size=32, hidden_size=32, num_layers=2, num_heads=2)
)
batch = torch.randint(0, 31, (2, 16))
model(input_ids=batch, generator=torch.Generator().manual_seed(0)).loss.backward()

# The preset's default sampler: first hitting, one call per generated position.
sampler = default_sampler(model)
out = sampler.sample(
    model,
    prompt_ids=batch[:, :3],
    seq_len=16,
    generator=torch.Generator().manual_seed(1),
)
assert torch.equal(out.tokens[:, :3], batch[:, :3]) and out.nfe == 13

# The step form under the generic loop: the same tokens, bit for bit.
again = StepSampler(sampler.scheduler(model)).sample(
    model,
    prompt_ids=batch[:, :3],
    seq_len=16,
    generator=torch.Generator().manual_seed(1),
)
assert torch.equal(again.tokens, out.tokens)
assert isinstance(sampler, BlockDiffusionSampler)
```

### Ending rows at EOS

With `eos_token_id` (since 0.2.9; one id or a sequence of ids) and `pad_token_id` (required with it), rows end at the end-of-sequence rule of ["Variable-length output"](samplers.md#variable-length-output). The committed positions are the generated positions that do not hold the mask token: both reveal modes write only masked positions, so a revealed token never changes.

- After each call's reveal, `dlmkit.functional.eos_end` reads where each row ends: one past its first generated position holding an EOS id, once every generated position before it is revealed. An EOS revealed while a position before it is still masked ends nothing yet. EOS ids in the prompt are not read. The reading draws no random number and changes nothing.
- Ended rows are not frozen: they are computed, take part in the draws and change as without the rule. Once every row has ended the loop makes no further call; otherwise it makes every planned call (no block or step is skipped, so the exit is decided by the row that ends last).
- The output's `tokens` are a copy of the final tokens with `pad_token_id` from each row's end on; `lengths` gives each row's end (`L` for a row that did not end); `nfe` is the number of calls made. `num_masked` stays `None`: no mask is left before a row's end. The running state is never padded.
- With `use_cache=True`, the calls are those of the cached loop up to the exit, with the same `commit_until`: no call only writes the cache, nothing written to the cache is written again, and no call is made after every row has ended (the block in progress is then never written to the cache, and nothing reads it). The step form does not take the cache, with or without the rule.
- Refused: `eos_token_id` without `pad_token_id`, an id that is not a non-negative integer, or no id (when the sampler is built); an EOS id or `pad_token_id` equal to the model's mask token (`ValueError` when sampling starts, before any call); a canvas with a fixed position after a generated one (`ValueError`, before any call), which the sampler takes without the rule (a fixed position after a free one in the first free block) but whose fixed positions would be cut off at a row's end. Padding stays refused (`supports_padding = False`): the evaluation runner does not left-pad requests for this sampler (it batches requests of the same width), and the lm-evaluation-harness exit, which left-pads the contexts of a batch, serves a batch only when its contexts encode to the same number of tokens (for example with `batch_size=1`); otherwise it raises `IncompatibleComponentsError`.
- The options are saved in the sampler's configuration (`to_config`, `config.sampler`, `save_pretrained`) only when set: a configuration without them is the one written before they existed.

When each model call is deterministic for its input state, the tokens up to each row's end and `lengths` are, bit for bit, those of the run without the rule from the same generator state cut afterwards with `eos_end`, and `nfe` is at most that run's. The step form `BlockDiffusionScheduler` (attributes `eos_token_id` and `pad_token_id`, member `row_ends(sample)`) gives the loop form's `tokens`, `lengths` and `nfe` under the generic loop, bit for bit. A cached and an uncached run are not promised to stop at the same time: their predictions agree within rounding only. A batch is not promised the results of its rows run one by one: first hitting draws one token per row that still has a masked position in the block, so the draws of a row depend on the others, with or without the rule. The tests are listed in ["Variable-length output"](samplers.md#the-built-in-sampler-with-the-rule); the rule was not compared with the publishers' stopping rules, run on a GPU, or timed.
