# Samplers

This page describes how samplers are called, the built-in samplers, prompts and padding, the default sampler and `model.generate`, the step-form protocol and the rules on randomness. It is for anyone who generates from a model or writes a sampler.

Status: implemented (first released in 0.1.0; later additions are noted where they are described)

Samplers live outside the model (`dlmkit.samplers`). A sampler takes the model as an argument, obtains predictions only from `model.predict(state)` (it never calls the network directly), and draws every random number from the `torch.Generator` passed to it. The main form is a class that owns the whole loop (a subclass of `Sampler`), whose state exists only within one call. Beside it there are a step-form protocol (`StepScheduler`) and a generic loop that drives it (`StepSampler`). A researcher can choose to write the whole loop or just one step.

## Calling convention

Every sampler is called the same way.

```text
sampler.sample(model, *, batch_size=None, seq_len=None, prompt_ids=None, prompt_mask=None,
               attention_mask=None, generator=None, device=None) -> SamplerOutput
```

- The sequences are given either by `batch_size` and `seq_len` or by a prompt. A prompt is either a prefix `prompt_ids` (`[B, P]`, with `seq_len` the total length, longer than `P`) or `prompt_ids` with `prompt_mask` (both `[B, L]`; the positions where the mask is True are fixed). Every sequence must keep at least one position to generate.
- `attention_mask` (only with a prompt): a mask that is False (or 0) at padding positions, of the same shape as `prompt_ids` (the `attention_mask` a tokenizer returns for a left-padded batch can be passed as it is). See ["Padding"](#padding) below.
- `generator`: every random number is drawn from it. With `None`, they are drawn from torch's default generator of the sampling device.
- `device`: the sampling device. If omitted, the model's `device` (if there is none, the device of the first parameter; if there is none either, the CPU). The generator must belong to this device. Devices are compared by type and index (CUDA without an index is treated as the current CUDA device, and other types without an index as index 0; a generator on `cuda:0` cannot sample on `cuda:1`). Every random number is drawn on this device, so a generator on another device raises `ValueError` before the model is called (torch would fail where the first random number is drawn, which can be after the model has been called).
- Length: if the model's network has a maximum length in its configuration (`max_position_embeddings`, ELF), a longer canvas raises `ValueError` before any random number is drawn and before the model is called. For a model without a maximum, no maximum is imposed. Continuous states are held in the dtype the process's prior draws in (float32 by default), and the network reads them cast to its parameters' dtype (["Dtypes"](rules.md#dtypes)).
- The return value is a `SamplerOutput` (a transformers `ModelOutput`): `tokens` (`[B, L]`; the prompt's tokens at prompt positions), `nfe` (the number of model calls), for continuous methods `final_state` (the state passed to the representation's `decode` or `unembed`, `[B, L, D]`; `None` for discrete methods), `num_masked` (the masks left at generated positions, for the samplers that can leave some; `None` otherwise) and `lengths` (where each row ends, for a sampler with an end-of-sequence rule; `None` otherwise, every row having the full width; ["Variable-length output"](#variable-length-output) below). A `None` field is left out of `to_tuple()` and of integer indexing, as for every `ModelOutput`; `lengths` is the last field, so the indices of the others do not depend on it. These fields are a documented contract that the built-in samplers are written to keep; it is not checked at run time.
- A call checks, in order, the arguments, the generator, the combination of components (`check(model)`) and the canvas (`check_canvas(model, canvas)`), and then runs the loop inside `sampling_mode` (evaluation mode, no gradients; at the end each module's mode is restored). If the combination does not fit, `IncompatibleComponentsError` is raised before the model is called. A sampler declares what it requires in the same form as an objective (`requires`, `requires_representation`, `requires_prediction`, and the capabilities `requires_network` and `requires_process` of [Attention structure, position ids and a time per position](attention-structure.md)). Checks that the declarations cannot express are added by overriding `check` for checks about the model, or `check_canvas` for checks about the canvas (both call the base's version first).
- `check_canvas(model, canvas)` is the public entry point of the pre-sampling check: it verifies, without drawing random numbers or calling the model, that the sampler can fill the canvas. The base checks the network's maximum length, and the prompt and padding (that the sampler declares `supports_prompt`, that fixed tokens are not the mask and are within the vocabulary, and that only `fixed_by_position` samplers accept padding that holds the mask token). Confidence unmasking adds that the number of free positions per row is equal, and `LLaDASampler` adds to that that the blocks and steps divide evenly. `NemotronDiffusionSampler` adds that there is a prompt, that it is a prefix of the same length in every row, and that the positions after it are a whole number of blocks. `sample()` calls it, and the evaluation runner calls it for every batch before the first sample ([Running and records](evaluation/index.md#running-and-records)). So a mismatch in a later batch also fails before anything is generated.
- A model object that is being trained, or that another call is sampling, must not be sampled from another thread. The modes that `sampling_mode` switches are attributes of the model's modules, shared between threads: during sampling the model is in evaluation mode as seen from other threads too, and at the end it returns to the modes it had at the start (training would proceed without dropout, and the restore could overwrite modes that another call changed in the meantime). DLMKit takes no lock.
- The model's type does not matter: anything with `process`, `representation`, `parameterization` and `predict` (`SamplingModel`, a structural Protocol) will do. If present, `device`, `network.vocab_size` (the range of prompt tokens) and `network.state_type` (ELF) are also read.

The return value is named `tokens` rather than `sequences` (after transformers' `generate`) because its meaning is the same for discrete and continuous methods; the final state of continuous methods is a separate field.

## Built-in samplers

The samplers' formulas call pure functions of `dlmkit.functional`, and the samplers own only the loops. Two reproduce the generation routines of published models (["Generation"](../models/llada-and-dream.md#generation)), and one, since 0.2.0, is the block-diffusion sampler (["Block diffusion (BD3-LMs)"](block-diffusion.md)). One more (since 0.3.0), `NemotronDiffusionSampler`, follows the generation routine of Nemotron-Labs-Diffusion's publisher. GPU, confirmation set: fail. Under the GPU criterion fixed after the exploratory set, 3 of the 18 forms of its 9 primary runs (11 single-row runs of 8B Instruct in bfloat16 on one GPU model) were not accepted: `countdown-card-256` in both forms and `countdown-count-256` uncached, each with a decision that differs under teacher forcing at a top-k order respect outside the near-tie bounds. An investigation after the verdict, which leaves it unchanged, showed for the replayed calls that the cached form's differences come from the attention kernel, a bfloat16 rounding of equivalent computations; in the uncached form the cause was not isolated, and the differences are consistent with bfloat16 rounding ([Validation](../validation/published-ports.md)). Tokens were equal in 10 cached and 9 uncached of its 11 runs, and no teacher-forced or paired call's logits were bit for bit equal. GPU, second confirmation set (fixed after the port was changed to pass its attention structure through transformers' own mechanisms): pass in the cached form. In its 12 fixed primary runs (single-row runs of 8B Instruct in bfloat16 on one GPU model, on three prompts not run before), every paired call of the cached form was bit for bit equal to the routine's, and the tokens and corrected call counts were equal. The uncached form was not judged: its tokens were equal, but 4 of its 12 primary runs are not classed as matching, and the earlier two-sided GPU criterion, applied to this set, does not accept the uncached form of one run ([Validation](../validation/published-ports.md)). On the CPU in float32, the first fixed set of 16 runs failed its strict bitwise criterion and the second, fixed after a change to the port, passed it (two of its runs had been replayed in development before it was fixed); behaviour matched in both forms in both sets. GPU, exploratory set (run before the criterion, no verdict): in 11 single-row runs, behaviour matched in 7 cached and 9 uncached runs; one cached run was numerically explained, 3 cached and 2 uncached runs were unexplained, tokens differed in one run, and no teacher-forced or paired call's logits were bit for bit equal (["Generation" in "Nemotron-Labs-Diffusion"](../models/nemotron-labs-diffusion.md#generation)).

| Sampler | Registered name | Process | Prediction | Options |
|---|---|---|---|---|
| `MaskedAncestralSampler` | `masked_ancestral` | Absorbing (`HasMaskingSchedule`) | `log_probs` | `time_grid`, `top_p` (since 0.3.0), `sampling_dtype`, `final_step` (`"reveal"` / `"argmax"`) |
| `ReMDMSampler` (since 0.3.0) | `remdm` | Absorbing (`HasMaskingSchedule`) | `log_probs` | `time_grid`, `eta`, `sigma_schedule` (`"max_capped"` / `"rescaled"`), `t_on`, `t_off`, `alpha_on` (the loop), `top_p`, `sampling_dtype`, `final_step` (`"reveal"` / `"argmax"`) ([below](#remasking-remdm)) |
| `ConfidenceUnmaskingSampler` | `confidence_unmasking` | Absorbing (the parameterization must guarantee `zero_mask_probability`) | `log_probs` | `num_steps`, `confidence` (`"max_probability"` / `"margin"`) |
| `InterpolatingAncestralSampler` | `interpolating_ancestral` | Absorbing and uniform (`HasInterpolatingMarginal`) | `log_probs` (and `logits` with `"greedy"`) | `time_grid`, `sampling_dtype` (since 0.3.0), `final_step` (`"to_zero"` / `"stop"` / `"denoise"` / `"greedy"`, since 0.3.0; see the notes below) |
| `AnalyticScoreSampler` | `analytic_score` | Absorbing and uniform | `log_score` | `time_grid`, `sampling_dtype`, `final_step` (`"to_zero"` / `"denoise"`) |
| `GaussianAncestralSampler` | `gaussian_ancestral` | Gaussian | `x0` | `time_grid`, `float64_posterior` |
| `GaussianODESampler` | `gaussian_ode` | Gaussian (a schedule with a derivative, ending at `alpha(1) = 0`, `sigma(1) = 1` within `1e-6`: `LinearGaussianSchedule` with a `noise_scale` outside that tolerance, ELF's `2` included, is refused when sampling starts) | `x0` | `time_grid`, `method` (`"euler"` / `"heun"`) |
| `ELFSampler` | `elf` | Gaussian (`LinearGaussianSchedule`); a network with `self_condition` | `x0` | `num_steps`, `gamma`, `guidance_scale` |
| `FLUNGSampler` | `flung` | Gaussian (`LinearGaussianSchedule`); a representation with `encode`; a network with `self_condition` | `log_probs` | `time_grid`, `gamma`, `temperature`, `top_p` |
| `LLaDASampler` | `llada` | Absorbing | `logits` | `num_steps`, `block_length`, `temperature`, `remasking`, `cfg_scale` (["Generation"](../models/llada-and-dream.md#generation)) |
| `BlockDiffusionSampler` | `block_diffusion` | Absorbing; a network with `attention_structure`, `position_ids`, `positionwise_time` | `log_probs` | `block_size`, `reveal` (`"first_hitting"` / `"ancestral"`), `time_grid` (ancestral), `top_p`, `sampling_dtype`, `use_cache` (an exact cache of the clean prefix, off by default; it also needs a network with `prefix_cache` and a parameterization that guarantees `positionwise`) (["Block diffusion (BD3-LMs)"](block-diffusion.md)) |
| `DreamSampler` | `dream` | Absorbing | `logits` | `num_steps`, `eps`, `algorithm`, `temperature`, `top_p`, `top_k`, `algorithm_temperature` (["Generation"](../models/llada-and-dream.md#generation)) |
| `NemotronDiffusionSampler` (since 0.3.0) | `nemotron_diffusion` | Absorbing; a network with `attention_structure`, `position_ids` | `logits` | `block_length`, `threshold`, `temperature`, `eos_token_id`, `pad_token_id`, `use_cache` (an exact cache of the clean prefix, off by default; it also needs a network with `prefix_cache` and a parameterization that guarantees `positionwise`) (["Generation" in "Nemotron-Labs-Diffusion"](../models/nemotron-labs-diffusion.md#generation)) |

The two Gaussian samplers end on the prediction of `x_0` at the grid's second-to-last time, so the grid's last time does not enter their computation; their formulas, and those of `ELFSampler`, are in [The mathematics of continuous diffusion](../continuous-diffusion.md#7-samplers-of-gaussian-embedding-diffusion). `FLUNGSampler` backtracks the state before each call, estimates the clean state as the expected embedding under its prediction (with a temperature and a nucleus), passes that estimate to the next call as the self-conditioning input, and returns the argmax of its last prediction as the tokens, with no `final_state`; the grid's last time enters only through the last step's backtrack ([its formulas and which of its settings come from the paper, the publisher's released inference code or DLMKit](../continuous-diffusion.md#73-flungsampler)).

`ConfidenceUnmaskingSampler` spreads the reveals as evenly as possible over its `num_steps` steps, and steps that would reveal nothing are skipped, so `nfe == min(num_steps, n)` for `n` positions to generate.

On argument names:

- The number of steps is `num_steps` in the samplers that own their loop, and Diffusers' conventional `num_inference_steps` in the generic loop `StepSampler` and in `DiffusersSchedulerSampler`, which wraps a Diffusers scheduler (because the step-form protocol follows the shape of a Diffusers scheduler).
- The guidance strengths are `cfg_scale` of `LLaDASampler` (which combines the conditional and unconditional logits as `u + (cfg_scale + 1)(c - u)`; 0 is no guidance) and `guidance_scale` of `ELFSampler` (the learned scale `omega` that the ELF network reads as an input; no formula is applied to the output). Their formulas and the meanings of their values differ, so the two scales are not interchangeable.
- The generator can be omitted in samplers (with `None`, they draw from the device's default generator), and is required in the evaluation's `evaluate` and `masked_diffusion_nelbo` (so that the seed and the state are written to the record and the result can be reproduced).

Notes on the built-in samplers (those covered by the [recorded reference outputs](internals.md#agreement-with-the-recorded-reference-outputs) agree with them):

- `sampling_dtype` is held as a name (`"float32"`, `"float64"`). A torch dtype is also accepted, and held as its name, because the configuration holds only JSON values.
- `ConfidenceUnmaskingSampler` counts the positions it selects as revealed, so it requires a prediction that puts no probability on the mask token. Unless the parameterization lists `zero_mask_probability` in `guarantees` (SUBS does), it rejects the combination with `IncompatibleComponentsError`. The recorded reference combinations all use SUBS, so the check does not affect them.
- `confidence` of `ConfidenceUnmaskingSampler` is how the positions to reveal are ranked. `"max_probability"` (the default) is the largest probability of the predicted distribution, and `"margin"` (since 0.1.2) the difference between the top two probabilities (the top probability and top probability margin of Kim et al. (2025)); both are compared in float32, and ties are left to `torch.topk`. The rule only selects positions; the tokens are drawn from the distribution. It serves the comparison with the published Sudoku numbers (`docs/validation/by-use.md`). The step form has it too, and its result under the generic loop matches the loop form bit for bit.
- `top_p` of `MaskedAncestralSampler` (since 0.3.0) and of `BlockDiffusionSampler` is one nucleus rule (`dlmkit.functional.remasking.top_p_filter`): the tokens of each prediction are ordered by decreasing probability, a token is kept when the probability of the tokens before it is at most `top_p` (the first always), and the token of each reveal is drawn from the kept tokens, renormalised, in `sampling_dtype`. The nucleus is therefore the smallest set of leading tokens whose probability reaches `top_p`, plus the next token when that set's probability is exactly `top_p`; tied tokens are ordered by `torch.sort`. The released code of ReMDM keeps instead the tokens whose cumulative probability including their own is at most `top_p` (at least one), which leaves out the token whose cumulative probability first exceeds `top_p`. DLMKit's rule follows the common convention of keeping the token that crosses `top_p`, as transformers' `TopPLogitsWarper` does; implementations of that convention can still differ at the boundary through the order of tied tokens and rounding. The difference from ReMDM's code is known and kept: in the publisher's code with its samplers at 128 steps, `top_p = 0.9` and its filter in float64, replacing its rule by DLMKit's raised Gen PPL by 3.5% (MDLM) and 7.4% (ReMDM) in those runs ([Follow-up](evaluation/benchmarks.md#follow-up-the-publishers-code-at-the-pinned-revision-exploratory-not-pre-registered)); DLMKit has no option for the publisher's rule. `None` or 1 filters nothing: the draws are then those without the option. In `MaskedAncestralSampler` the filter applies to the grid steps, not to the `"argmax"` call of `final_step`, which takes the argmax of the unfiltered prediction over the tokens other than the mask. The option is left out of the configuration when it is `None` and written otherwise (`1.0` included), so configurations saved earlier keep their form. With `top_p` below 1 the sampler's statements about exact output distributions do not hold.
- `final_step` of `InterpolatingAncestralSampler` (since 0.3.0) chooses how the chain ends, with `T` grid steps and the grid's last time `t_end`: `"to_zero"` (the default, the behaviour before the option) goes to `s = 0` from the second-to-last time, with `T` calls, and does not use `t_end`; `"stop"` (UDLM's form) returns the state at `t_end`, with `T` calls; `"denoise"` (Duo's ancestral form) calls the model once more at `t_end`, on the state there, and draws one more step of the posterior mixture to `s = 0`, with `T + 1` calls: under uniform diffusion that is a draw from the prediction at every position; under absorbing diffusion a masked position is drawn from the prediction and an unmasked token (the prompt's included) is carried over; `"greedy"` (Duo's Greedy-Tail) calls the model once more at `t_end`, on the state there, and returns at every position the token with the largest `logits`, the lowest id among ties, with `T + 1` calls (an entry `-inf` is never chosen; a NaN, a `+inf` or a position without a finite logit raises `ValueError`). `"stop"` returns the chain's state at `t_end`, not a state at `t = 0`; a small `t_end` alone does not say how close that state is to the data for a given model. Every value but `"to_zero"` needs `t_end > 0` (`ValueError` at construction). `"greedy"` also requires `logits` of the parameterization and has no step form (`ValueError` from `scheduler`: its last call reads another prediction field). `"stop"` and `"greedy"` are refused under absorbing diffusion when sampling starts (`IncompatibleComponentsError`): the first may leave mask tokens, the second may choose the mask token. `"greedy"` never runs with a prompt: a prompt is taken under absorbing diffusion only, where it is refused. The formulas are in [section 3.7 of the discrete-diffusion page](../discrete-diffusion.md#37-the-plug-in-reading-of-udlm-and-duo). The discrete-time likelihood bound takes `"to_zero"` only.
- `sampling_dtype` of `InterpolatingAncestralSampler` (since 0.3.0) takes the values of `MaskedAncestralSampler` and `AnalyticScoreSampler`: with `None` (the default, the behaviour before the option) each step is computed in the prediction's dtype and drawn with `torch.multinomial` on float32 probabilities; with `"float32"` or `"float64"` the prediction is converted to that dtype as the model returns it, the step is computed in it, and every position is drawn by an exponential race in it (`sample_exponential_race`, one uniform of that dtype per entry). Before the conversion, the rows the step reads (every position under uniform diffusion, the masked ones under absorbing diffusion) are checked in the prediction's own dtype by the rules of the posterior mixture (no NaN, the mask token's entry `-inf`, normalised within `(V + 8)` machine epsilons of that dtype), with `ValueError` otherwise; after it, the rows are renormalised in the new dtype, whose precision the posterior mixture requires. The arithmetic of the schedule differs from `MaskedAncestralSampler`'s: that sampler converts the grid times to its sampling dtype and computes the schedule in it, while this one computes `alpha` and `1 − alpha` in float64 and rounds them to the dtype of the step, with or without a `sampling_dtype`. Every draw comes from the given generator (the device's default without one) on the sampling device; on one device the same generator state and predictions give the same tokens and leave the generator in the same state, and the random streams, so the tokens and the generator's state, are not specified to agree between devices. With both options at their defaults, the tokens, `nfe` and the generator's state after the run are those of the sampler before the options (tested on the CPU against that loop, written out in the test, for both processes, three parameterizations, three grids, two batch shapes, and a prompt with padding, in both forms), and both options are left out of the configuration while they have their defaults, so saved configurations keep their form.
- A token fixed at position 0 is a one-token prefix prompt (the golden `masked_float64` checks it against the reference outputs this way).

## Remasking (ReMDM)

Status: implemented (since 0.3.0). `ReMDMSampler(time_grid, *, eta, sigma_schedule="max_capped", t_on=None, t_off=None, alpha_on=None, top_p=None, sampling_dtype=None, final_step="reveal")`, registered as `remdm`, is ancestral sampling of masked diffusion in which a decoded token can be remasked, from the remasking posterior of Wang et al. (2025, "Remasking Discrete Diffusion Models with Inference-Time Scaling"); the mathematics and the functions it calls are in [The mathematics of discrete diffusion](../discrete-diffusion.md#73-the-remasking-posterior-remdm), section 7.3.

- Each step from grid time `t` to `s` reveals each masked position with probability `(α_s − (1 − σ) α_t)/(1 − α_t)` and remasks each decoded generated position with probability `σ`; a decoded token is kept or remasked, never replaced. `σ` is `min(η, (1 − α_s)/α_t)` (`"max_capped"`) or `η σ^max` (`"rescaled"`, `σ^max = min(1, (1 − α_s)/α_t)`).
- The loop (`t_on`, `t_off`, `alpha_on`, all three or none): `α` at a grid time is `loop_alpha` (from the schedule's `α(1)` at grid time 1 to `alpha_on` at `t_on`, held down to `t_off`, then to 1), evaluated at both ends of each step; only the steps whose two ends lie in `[t_off, t_on]` remask. The model is called at the schedule's time of each step's `α`. Without the loop `α` is the schedule at the grid times and every step may remask.
- What is refused, before any draw or call: `eta` outside `[0, 1]`, an unknown `sigma_schedule`, only some of the loop's settings, `0 < t_off < t_on < 1` or `0 < alpha_on < 1` broken, and, with the loop, a grid that does not start after `t_on`, does not end before `t_off` or has no step inside the loop (a coarse grid that jumps over it), all at construction; when sampling starts, a model whose `α` decreases along the grid or is 1 at the start of a step in the sampling dtype (at the first grid time, or in the loop when `alpha_on` rounds to 1, as 0.99999999 does in float32) and, with the loop, a schedule whose `α` rises on `[0, 1]` or whose `α(1)` is not below `alpha_on` (`ValueError`).
- `final_step="reveal"`: the last step reveals every masked position and remasks nothing, so no generated position ends masked when the prediction puts no probability on the mask token (as `SUBSParameterization`'s does; as in `MaskedAncestralSampler`, this is not checked, and a position that draws the mask stays masked). `"argmax"`: the last grid step may remask, and one more call, at the model time of the grid's last time (with the loop, the schedule's time of its `α` there), fills every remaining mask with the argmax of its prediction.
- `nfe`: one model call per grid step, plus one for `"argmax"`. Every call is made on the current state; no prediction is reused, also when a step changes nothing or when a loop step's remasking changes the state at a constant `α`.
- With `eta = 0` and no loop, the draws, tokens, `nfe` and the generator's state after the run are those of `MaskedAncestralSampler` with the same `time_grid`, `top_p`, `sampling_dtype` and `final_step`, bit for bit. With the loop and `eta = 0` they are not: the steps are `MaskedAncestralSampler`'s steps between the loop's `α` values, and the loop's steps reveal and remask nothing but each still costs a call and draws.
- Prompt and fixed positions are never remasked and never change; the sampler takes padding as `MaskedAncestralSampler` does. It has no end-of-sequence rule: a generated token can be remasked until the last step, so no generated position is committed before the run ends.
- What is not claimed. With exact predictions, `final_step="reveal"` and no nucleus filtering the output follows the target exactly only when the target factorizes over positions (`"argmax"` puts the mode where the grid left masks, which is not a draw); for correlated targets no exactness is claimed, since positions that change in the same step are drawn independently and, with a fixed `eta`, the number of changes per step does not vanish as the grid is refined. One comparison with published numbers has been run, by a rule registered before the run: with `T = 128`, `eta = 0.04` (max-capped) and `top_p = 0.9` on the converted `mdlm-owt` checkpoint, against the ReMDM† row of Table 1 of the ReMDM paper (with `MaskedAncestralSampler` against the MDLM† row), and all four (row, metric) pairs of Gen PPL and entropy are **not reproduced** ([Result of the registered run with 128 steps](evaluation/benchmarks.md#result-of-the-registered-run-with-128-steps)). The registered comparison does not establish the cause. An exploratory follow-up made afterwards found that the publisher's code computes its nucleus filter in bfloat16 on a GPU, where it can keep the whole vocabulary; run here, the code as published gives values close to both published rows, and computing its filter in float64 instead changes its Gen PPL by the paired ratios 1.420 and 1.372, to values 2.8% and 5.2% below DLMKit's registered runs; with DLMKit's nucleus rule in place of the publisher's as well, it lands slightly above them (0.6% and 1.8%). This makes the bfloat16 filter a plausible explanation of much of the difference, conditional on the paper's numbers having been produced with this code under similar conditions, which is not known ([Follow-up](evaluation/benchmarks.md#follow-up-the-publishers-code-at-the-pinned-revision-exploratory-not-pre-registered)). It concerns these settings only, does not show that the sampler equals or differs from the publisher's code, and its known differences from the published protocol are listed on that page. The sampler differs from the publishers' released code as section 7.3 of the mathematics page describes (the schedule's `ε`, the loop's boundaries, the draws) and in the nucleus rule (above).
- It has a step form, `ReMDMScheduler`, which takes the fixed positions (prompt and padding) from the generic loop and agrees with the sampler bit for bit. With `eta` above 0 it declares `edits_decoded_positions`, and the Diffusers bridge (`DLMKitScheduler`) refuses it when built, since `LLaDA2Pipeline` cannot tell the remasking of a decoded token from a reveal; with `eta = 0` the bridge takes it.

## Prompts

Prompts are accepted by the absorbing-diffusion samplers (`MaskedAncestralSampler`, `ReMDMSampler` (since 0.3.0), `ConfidenceUnmaskingSampler`, and `InterpolatingAncestralSampler` and `AnalyticScoreSampler` with the absorbing process). The prompt's tokens are placed right after the prior (all masks) is drawn. Those positions are not masks, so no step of absorbing diffusion (not even the last) changes them (`ReMDMSampler` never remasks them either), and the model sees them as clean context from its first call. This is the same treatment as the context positions in training (["Prediction and loss"](model.md#prediction-and-loss): kept clean, attended to, not scored). Without padding, no attention mask is passed (every position is valid).

- `prompt_mask` marks the positions to fix. Padding is marked with `attention_mask` (["Padding"](#padding) below).
- Confidence unmasking counts the number to reveal and the model's time over the positions to generate. The masked fraction is "remaining masks / positions to generate", which has the same meaning as the fraction of target positions that are masked in training. So the number of positions to generate must be the same in every sequence (otherwise `ValueError`).
- The uniform-diffusion, Gaussian, ELF and FLUNG samplers, and user samplers and schedulers that do not declare prompts (that do not have `supports_prompt = True`), reject a prompt with `IncompatibleComponentsError`, because in uniform diffusion positions that are not masks can also change at every step.
- Prompt tokens must not be the mask token, and must be within the range of `vocab_size` if the network has it (both raise `ValueError` before the model is called).
- With a model of exact predictions (per position, the distribution conditioned on the visible positions) and no nucleus filtering (`top_p` unset or 1), the generated positions follow the distribution conditioned on the prompt exactly when at most one position is revealed per step (`ConfidenceUnmaskingSampler` with `num_steps` at least the number of positions to generate) or when that distribution factorizes over the generated positions. Otherwise the ancestral samplers (`MaskedAncestralSampler` with `final_step="reveal"`, and `InterpolatingAncestralSampler` with the absorbing process) follow it only approximately: their only error comes from positions revealed in the same step, which are drawn independently; the total variation distance is at most the probability that some step reveals two or more positions, which vanishes when the largest reveal interval of the grid tends to zero, the forced final reveal (a step to time zero) included: for example a linear grid ending at 0, or with `t_end` tending to 0; adding steps to a grid that ends at `t_end = 0.5` does not make it vanish, since the last step still reveals at once every position left masked ([The mathematics of discrete diffusion](../discrete-diffusion.md#34-reverse-process-from-x0-predictions), section 3.4). `tests/samplers/test_prompt.py` checks this on a small correlated distribution of three positions with a one-token prompt: `ConfidenceUnmaskingSampler` with one position per step within five standard deviations of the frequencies, and the two ancestral samplers at 256 steps within five standard deviations plus `1e-2` for simultaneous reveals. With `final_step="argmax"` the positions left masked take the mode, which is not a draw. None of this is claimed for `ReMDMSampler` ([above](#remasking-remdm)).

A blockwise semi-autoregressive canvas and classifier-free guidance are available only in `LLaDASampler`, which reproduces LLaDA's routine ([Generation](../models/llada-and-dream.md#generation)). Ending rows at EOS is described in ["Variable-length output"](#variable-length-output) below; the built-in samplers that do it are `BlockDiffusionSampler` and (since 0.3.0) `NemotronDiffusionSampler`, with `eos_token_id` and `pad_token_id`.

## Padding

A batch of prompts of different lengths (chat questions, for example) is left-padded to one length, and the padding is marked with `attention_mask`, a single argument of `sample`, with the following meaning.

- Padding positions are fixed: they keep the tokens of `prompt_ids` (the padding tokens), are not generated, and are not counted among the positions to generate (confidence unmasking's number to reveal and model time, and LLaDA's allocation, count the positions to generate).
- They are not attended to: the sampler passes the state's `attention_mask` (a `[B, L]` bool; the positions to generate are valid) at every model call, and the network reads it.
- With a prefix prompt, the mask covers the prefix (`[B, P]`), and the positions to generate after it are valid. On a whole canvas with `prompt_mask`, the mask also covers the whole canvas (`[B, L]`).
- A mask without padding (all valid) is discarded. So a call that passes no mask and one that passes it are bit for bit the same, and existing calls and goldens do not change (`tests/samplers/test_padding.py`).
- It is accepted by samplers that declare `supports_padding = True` (like `supports_prompt`, an explicitly queryable capability; samplers that do not declare it reject a canvas with padding with `IncompatibleComponentsError` in `check_canvas`). Every built-in sampler that accepts prompts declares it, except `BlockDiffusionSampler` (padding before a row's text would move its block boundaries).
- The generic loop follows the scheduler's `supports_padding` if it has one; if not, it accepts padding with a scheduler that declares `supports_prompt` (fixing the padding and passing the mask to the model is done by the loop itself). The generic loop passes the mask to the scheduler's `model_state` if it takes the keyword `attention_mask`, and otherwise puts it into the returned state. In the latter case, if the returned state's batch and length do not match the mask (a scheduler that changes the state's shape), it raises `ValueError`. A scheduler that changes the state's shape must take `attention_mask` and put it into the state itself.
- When the padding token has the same id as the diffusion's mask token: `LLaDASampler` and `DreamSampler` (and their step forms) tell fixed positions from positions to generate by position, not by token (`fixed_by_position = True`; the update functions write only the positions that are "to generate and currently masked"). So they neither generate nor count such padding. The other built-in samplers recognise the positions to generate by the mask token, so they would generate such padding. They reject a call whose padding holds the mask token with `ValueError` (a limitation of the padding contract; padding with another token works). A call whose prompt (fixed positions that are not padding) holds the mask token is rejected by every sampler.
- Confidence unmasking and LLaDA require the number of positions to generate to be the same in every row. Left-padding and generating the same number satisfies this.

## Variable-length output

Status: output contract, generic loop, evaluation and bridges implemented (since 0.2.9); two built-in samplers set the end-of-sequence rule with `eos_token_id` and `pad_token_id`: `BlockDiffusionSampler` (and its step form; [below](#the-built-in-sampler-with-the-rule)) and, since 0.3.0, `NemotronDiffusionSampler` (["Generation" in "Nemotron-Labs-Diffusion"](../models/nemotron-labs-diffusion.md#generation)). No other built-in sampler stops early or returns `lengths`

The output keeps the canvas's fixed width `[B, L]`, and a sampler with an end-of-sequence rule says where each row ends in `SamplerOutput.lengths` (`[B]` long). Row `b`'s output is `tokens[b, :lengths[b]]`, prompt included; it ends one past its first EOS (the EOS is part of the output, as in transformers' `sequences`), or at `L` for a row that did not end. The positions from `lengths[b]` on hold the sampler's `pad_token_id`; the lengths, not the padding, tell where a row ends. The width is not cut, because the evaluation runner and the tasks read rows in the canvas's coordinates (the prompt's positions, the runner's padding).

The rule (`dlmkit.functional.eos_end(tokens, committed, free, eos_token_id) -> (ended, lengths)`): a row ends at the first of its generated positions (`free`) that is committed (its token does not change for the rest of the run) and holds an id of `eos_token_id` (one id or a sequence of ids), provided every generated position before it is committed. EOS tokens of the prompt and of other fixed positions are not counted. Which positions are committed is the sampler's to say: for the built-in samplers of absorbing diffusion other than `ReMDMSampler`, which never change a token once it is not a mask, the generated positions that do not hold the mask token. A sampler whose tokens can change at every step (uniform diffusion, Gaussian, ELF, and `ReMDMSampler`, which can remask a generated token until its last step) has no committed position before its last step. On a final output no token changes any more, but a mask left there is still not committed: build `committed` from the generated positions that do not hold the mask token, as the example below does. The function is public so that the final output of a sampler without the rule (for example `LLaDASampler` or `DreamSampler`) can be cut the same way:

```python
import torch
from dlmkit.functional import eos_end
from dlmkit.models import DiffusionLanguageModel, mdlm_config
from dlmkit.samplers import MaskedAncestralSampler
from dlmkit.schedules import LinearTimeGrid

model = DiffusionLanguageModel(
    mdlm_config(vocab_size=16, hidden_size=32, num_layers=1, num_heads=2)
)
prompt = torch.tensor([[3, 4], [5, 6]])
out = MaskedAncestralSampler(LinearTimeGrid(8)).sample(
    model, prompt_ids=prompt, seq_len=10, generator=torch.Generator().manual_seed(0)
)
assert out.lengths is None  # this sampler has no end-of-sequence rule

# Cut the final output after each row's first EOS (here token 2) at a
# generated position. On a final output nothing changes any more, but a mask
# left there is not committed, so the mask token's positions are excluded.
free = torch.ones_like(out.tokens, dtype=torch.bool)
free[:, :2] = False
committed = free & (out.tokens != model.process.mask_token_id)
ended, lengths = eos_end(out.tokens, committed, free, eos_token_id=2)
texts = [row[:end].tolist() for row, end in zip(out.tokens, lengths)]
```

What the contract says about the other fields:

- `nfe` keeps its meaning (the model calls of the run, counted by the sampler; one call evaluates every row of the batch). With the rule it depends on the data: at most the planned number of calls.
- `num_masked` counts the masks at the generated positions before each row's end, on the state before padding.
- Rows that have ended are not frozen: until the loop exits they are computed, take part in the draws and change as in a run without the rule, and the positions after their end are overwritten in the output only. Whether to exit is decided without drawing a random number and without changing the state, so a run with the rule computes what the run without it computes up to the exit.
- The loop exits once every row has ended at a check; otherwise every planned call is made (no block or step is skipped).

`Sampler.variable_length` (a class attribute, `False` by default) declares that a sampler, as configured, ends rows and returns `lengths`; the evaluation runner reads it before generating. `StepSampler.variable_length` is True when its scheduler's `eos_token_id` is not `None`. `BlockDiffusionSampler` and `NemotronDiffusionSampler` set it on the instance from their `eos_token_id`.

The generic loop ([below](#the-step-form-protocol)) supports the rule through three optional members of a scheduler, with transformers' names: `eos_token_id`, `pad_token_id` and `row_ends(sample) -> (ended, lengths)` (`[B]` bool and `[B]` long, typically `eos_end` over the positions the scheduler will not change any more). There is no separate declaration on the scheduler: `eos_token_id` not `None` is the declaration. So a scheduler that only stores an EOS id as metadata under that name is read as declaring the rule (it needs `row_ends` and `pad_token_id`, and the Diffusers bridge refuses it): name the attribute otherwise, or set it to `None`. A `pad_token_id` alone declares nothing. With it, the loop:

- checks at the start of sampling, before any model call, that `row_ends` is callable and `pad_token_id` is given (`ValueError` otherwise), that neither `pad_token_id` nor any EOS id is the model's mask token (`ValueError`: padding would be indistinguishable from masks left in the output, and a mask is never committed; `pad_token_id` may be an EOS id), and that every row's generated positions come after its fixed positions (`ValueError` for a canvas with a fixed position after a generated one, as in fixed-position infilling: cutting at the end would drop it; a prefix prompt with left padding is taken);
- calls `row_ends` once after each step (once the prompt is put back) and leaves the loop when every row has ended; the reading after the last step run (whether the loop exits early or runs its whole plan) gives `lengths`. Only when the plan has no step does it call `row_ends`, once, on the initial state (the prior with the prompt). `row_ends` must only read: it must not change the state or the scheduler's run, and must not draw random numbers;
- for a scheduler with `remaining_masks`, counts `num_masked` itself: the mask tokens (the model's process's `mask_token_id`; `None` without one) at the generated positions before each row's end, on the state before padding;
- returns as `tokens` a copy of the final tokens with `pad_token_id` from each row's end on. The running state is never padded.

With a scheduler without an `eos_token_id` attribute (or with it `None`), the loop runs exactly as before (it reads no other member of the rule and makes no other call): `lengths` is `None` and nothing else differs (`tests/samplers/test_output_lengths.py` checks the loop with small schedulers written in the test: early exit, padding of the output only, masks left after an EOS, several EOS ids, a padding id equal to an EOS id, rows that never end, a run of zero steps, and the refusals above; `tests/samplers/test_block_diffusion_eos.py` checks it with `BlockDiffusionScheduler`).

Not included: freezing ended rows, removing them from the batch, skipping a block's remaining steps in the step form, stopping inside a block by a method-specific criterion, transformers' `StoppingCriteria` at call time, and stop strings. (`NemotronDiffusionSampler`'s own loop goes to the next block once no row's block holds a mask, as the routine it follows does; that is part of its reveal, not of the rule, and is why it has no step form.)

### The built-in sampler with the rule

`BlockDiffusionSampler(block_size, ..., eos_token_id=None, pad_token_id=None)` takes the rule as two construction arguments with transformers' names ([Block diffusion](block-diffusion.md#ending-rows-at-eos)). `eos_token_id` is one id or a sequence of ids; with it, `pad_token_id` is required (`ValueError` when the sampler is built). The committed positions are the generated positions that do not hold the mask token (a revealed token never changes in this sampler), so a row ends one past its first generated EOS once every generated position before it is revealed. The rule is read after each call's reveal; the loop exits once every row has ended, and otherwise makes every planned call. Ended rows are not frozen. With the rule, `variable_length` is True, a canvas with a fixed position after a generated one is refused, and an id equal to the model's mask token is refused when sampling starts. The step form, `BlockDiffusionScheduler`, has the attributes `eos_token_id` and `pad_token_id` and the member `row_ends(sample)`, and under the generic loop gives the loop form's `tokens`, `lengths` and `nfe` bit for bit, with the generator in the same state after the run. The options are written to the sampler's configuration only when set, so a configuration without them reads and saves as before. `num_masked` stays `None`: the sampler leaves no mask before a row's end.

```python
import torch
from dlmkit.models import DiffusionLanguageModel, bd3lm_config
from dlmkit.samplers import BlockDiffusionSampler

model = DiffusionLanguageModel(
    bd3lm_config(block_size=4, vocab_size=16, hidden_size=32, num_layers=1, num_heads=2)
)
sampler = BlockDiffusionSampler(4, eos_token_id=[2, 3], pad_token_id=0)
assert sampler.variable_length
out = sampler.sample(
    model,
    prompt_ids=torch.tensor([[5, 6], [7, 8]]),
    seq_len=16,
    generator=torch.Generator().manual_seed(0),
)
assert out.lengths is not None and out.nfe <= 14
texts = [row[:end].tolist() for row, end in zip(out.tokens, out.lengths)]
```

What the tests show (`tests/samplers/test_block_diffusion_eos.py`, on the CPU with a small random BD3-LM and stand-ins): with the rule, the tokens up to each row's end and `lengths` equal, bit for bit, those of the run without the rule from the same generator state cut afterwards with `eos_end`, and `nfe` is at most that run's; the calls up to the exit see the same states with the generator in the same state, and each reading of the rule, the last one included, leaves the supplied and the global generators, the run and the step form's counters unchanged; a run in which some row never ends makes every call and leaves the generator where the run without the rule does. This rests on each model call being deterministic for its input state; it was tested for both reveal modes (first hitting also with nucleus filtering and with float32 draws), with and without a prompt, one and several EOS ids, rows that end at different times, rows that never end and EOS at the first generated position. With `use_cache=True`, a stopped cached run equals the cached run without the rule cut afterwards in the same way, and makes no call after every row has ended. Not promised: that a cached and an uncached run stop at the same time or give the same lengths (their predictions agree within rounding only, and a near tie can change a token); that a batch gives the results of its rows run one by one (the draws depend on the batch, as without the rule).

## Registration and the default sampler

Samplers are registered components, like the other components (["Registry"](registry.md)). `to_config(sampler)` returns `{"type": "masked_ancestral", "time_grid": {...}, ...}`, and `from_config` rebuilds the sampler.

The composed model's configuration holds the default sampler in `sampler` (a registered configuration, or `None`). The model's computation (`forward`, `predict`) does not use it; `dlmkit.samplers.default_sampler(model)` builds it, and `model.generate` uses it when no sampler is given (["`model.generate`"](#modelgenerate) below). It is in the configuration so that a saved model can carry "how to generate" with it; the sampler is not made a child of the model (samplers hold no weights, and one model can be generated from in many ways). The configuration's `sampler` is neither built nor checked at assembly (it is built when it is used, and the combination is checked then).

The presets put in the sampler of the method they reproduce: `mdlm_config` has `MaskedAncestralSampler(LinearTimeGrid(1000, t_end=1e-5), final_step="argmax")`, `sedd_config` has `AnalyticScoreSampler(LinearTimeGrid(1024, t_end=1e-5), final_step="denoise")`, and `elf_config` has `ELFSampler(32, gamma=1.5, guidance_scale=3.0)`. `udlm_config` has `InterpolatingAncestralSampler(LinearTimeGrid(128, t_end=1e-5), final_step="stop")` and `duo_config` has `InterpolatingAncestralSampler(LinearTimeGrid(1024, t_end=1e-5), sampling_dtype="float64", final_step="denoise")` (since 0.3.0; [UDLM and Duo](../models/udlm-and-duo.md)). `bd3lm_config` has `BlockDiffusionSampler(block_size)` (first hitting, no nucleus, float64 draws; ["Block diffusion (BD3-LMs)"](block-diffusion.md)). `llada_config` has `LLaDASampler()` and `dream_config` has `DreamSampler()` (the defaults of the publishers' generation routines; [Generation](../models/llada-and-dream.md#generation)). Every preset can change it with `sampler=`. On a built model it is changed with `model.config.sampler = to_config(sampler)`, and `save_pretrained` saves it.

## `model.generate`

Status: implemented (0.2.1)

`DiffusionLanguageModel.generate(*, sampler=None, batch_size=None, seq_len=None, prompt_ids=None, prompt_mask=None, attention_mask=None, generator=None, device=None) -> SamplerOutput` is a shortcut for users used to transformers' `model.generate(...)`. It only hands the call over: with `sampler=None` it builds `default_sampler(self)` (anew on every call), and it returns `sampler.sample(self, ...)` with the other arguments as given. The checks, the random draws and the restoring of the training modes are those of `Sampler.sample`, so `model.generate(...)` is bit for bit `default_sampler(model).sample(model, ...)` with the same generator (`tests/models/test_generate.py` checks masked, block and continuous methods). The rule "samplers live outside the model" holds: the model holds no sampling code and no sampler.

```python
import torch
from dlmkit.models import DiffusionLanguageModel, mdlm_config
from dlmkit.samplers import ConfidenceUnmaskingSampler

model = DiffusionLanguageModel(
    mdlm_config(vocab_size=32, hidden_size=32, num_layers=2, num_heads=2)
)
# A sampler passed as sampler= is used instead of the default one.
out = model.generate(
    sampler=ConfidenceUnmaskingSampler(4),
    batch_size=2,
    seq_len=8,
    generator=torch.Generator().manual_seed(0),
)
assert out.tokens.shape == (2, 8) and out.nfe == 4
```

- `sampler` takes a `Sampler`, or anything with a callable `sample` of the same call (`StepSampler`). A configuration or a registered name is not taken: `Sampler.from_config(config)` builds one, and keeping `generate` a pass-through keeps one way of naming a sampler. Anything without a callable `sample` raises `TypeError` before anything else happens, with a message that points to `Sampler.from_config`.
- The arguments are those of `Sampler.sample`, keywords only. They are not those of transformers' `GenerationMixin.generate`: `max_new_tokens`, `do_sample`, streaming and the like are not taken, and an unknown keyword is Python's `TypeError`. The length is `seq_len`, the full length prompt included.
- A model whose configuration names no sampler raises `default_sampler`'s `ValueError`, unless `sampler=` is given.

For transformers the model stays non-generative (checked with transformers 5.26.0 and in the source of 5.24.0; `can_generate()` is False, it has no `generation_config`, and `save_pretrained` still writes only `config.json` and `model.safetensors`); how transformers treats the method is in [Design notes](internals.md#modelgenerate-and-transformers).

A sampler with a prompt, the same sampler in its step form under the generic loop ([below](#the-step-form-protocol)), the preset's default sampler, and `model.generate`, on a small MDLM model with random weights:

```python
import torch
from dlmkit.models import DiffusionLanguageModel, mdlm_config
from dlmkit.samplers import ConfidenceUnmaskingSampler, StepSampler, default_sampler

model = DiffusionLanguageModel(
    mdlm_config(vocab_size=64, hidden_size=32, num_layers=2, num_heads=2)
)
batch = torch.randint(0, 63, (4, 16))

# Sample outside the model, every random number from the generator given; the
# prompt's tokens stay fixed and the model sees them as clean context.
sampler = ConfidenceUnmaskingSampler(num_steps=8)
prompt = batch[:2, :4]
out = sampler.sample(
    model, prompt_ids=prompt, seq_len=16, generator=torch.Generator().manual_seed(0)
)
assert torch.equal(out.tokens[:, :4], prompt) and out.nfe == 8

# The same sampler as one step in the shape of a Diffusers scheduler, driven
# by the generic loop: the same tokens, bit for bit.
loop = StepSampler(sampler.scheduler(model))
again = loop.sample(
    model, prompt_ids=prompt, seq_len=16, generator=torch.Generator().manual_seed(0)
)
assert torch.equal(again.tokens, out.tokens)

# The preset names its default sampler in the configuration.
print(default_sampler(model).to_config()["type"])  # masked_ancestral

# model.generate hands the call to that sampler, or to the one given, and
# returns its output unchanged; the sampling stays outside the model.
same = model.generate(
    sampler=sampler,
    prompt_ids=prompt,
    seq_len=16,
    generator=torch.Generator().manual_seed(0),
)
assert torch.equal(same.tokens, out.tokens)
```

## The step-form protocol

`StepScheduler` is a structural Protocol and does not import Diffusers. Its shape follows the conventions of Diffusers schedulers.

- `set_timesteps(num_inference_steps=None, device=None)`: prepares `timesteps` and the internal state for one run. `None` means the scheduler's own number of steps.
- `timesteps`: the times the loop goes through, one per model call, non-increasing (`t = 1` is noise; a second-order scheduler such as Heun repeats a time). One exception: `BlockDiffusionScheduler` generates block by block, and its nominal entries (not the model's times, which its `model_state` builds) do not increase within a block and start again at each block, so they are non-increasing only block by block. The generic loop only iterates over `timesteps` and passes each entry on, so it does not rely on their order; the Diffusers bridge refuses that step form.
- `step(model_output, timestep, sample, *, generator=None, return_dict=True)`: the next state. With `return_dict`, a `StepOutput` with `prev_sample`; otherwise `(prev_sample,)`.

The generic loop reads the following optional extensions if they are present. The built-in step forms use some of them.

| Extension | Meaning | Used by |
|---|---|---|
| `prediction` | The prediction field to pass as `model_output` (default `"log_probs"`) | `AnalyticScoreScheduler` (`log_score`), the Gaussian ones and ELF (`x0`) |
| `set_timesteps(..., generator=)` | Draws the times from the generator | `ELFScheduler` |
| `set_timesteps(..., num_positions=)` | The steps depend on the number of positions to generate | `ConfidenceUnmaskingScheduler`, `LLaDAScheduler` |
| `set_timesteps(..., fixed_positions=)` | Receives the fixed positions (prompt and padding, a `[B, L]` bool) and distinguishes by position | `LLaDAScheduler`, `DreamScheduler`, `BlockDiffusionScheduler` (plans its calls from them) |
| `remaining_masks(sample)` | The number of masks left in the output (per row). The loop makes it the output's `num_masked` (with the end-of-sequence rule, the loop counts the masks before each row's end itself) | `LLaDAScheduler`, `DreamScheduler` |
| `eos_token_id`, `pad_token_id`, `row_ends(sample)` | The end-of-sequence rule ([Variable-length output](#variable-length-output)): with `eos_token_id` not `None`, the loop calls `row_ends` after each step, exits once every row has ended and pads the output after each row's end | `BlockDiffusionScheduler` (with `eos_token_id`) |
| `model_state(sample, timestep, *, generator=None)` | The state to call the model with (default: `sample` and its time) | Confidence (the time is determined by the masked fraction of the state), ELF (renoises before the call, drawing random numbers, and adds the fields of `ELFState`), FLUNG (backtracks before the call, drawing random numbers, and adds the self-conditioning input), `BlockDiffusionScheduler` (returns the clean prefix and the current block with its structure, positions and per-position time, shorter than the canvas; with first hitting it draws the hitting time) |
| `model_state_fields` | The fields of `DiffusionState` its `model_state` sets beyond the tokens and the time (read by the Diffusers bridge, which refuses `attention_structure` and `position_ids`) | `BlockDiffusionScheduler` |
| `decode(sample)` | Turns the final state of a continuous method into tokens | The two Gaussian ones, ELF |
| `check(model)` | Rejects before the model is called. A scheduler bound to a model checks here that the model passed is that model and that the current components fit | All built-in ones (they reject a model other than the one they were made from with `ValueError`, and redo the sampler's checks) |
| `check_canvas(model, canvas)` | Rejects a canvas that cannot be filled, before random numbers are drawn and before the model is called. If it takes the keyword `num_inference_steps`, the generic loop's number of steps is passed | All built-in ones (the sampler's `check_canvas`; `LLaDAScheduler` checks the blocks against the generic loop's number of steps) |
| `supports_prompt = True` | Accepts prompts (rejected unless declared) | The four for absorbing diffusion, LLaDA, Dream, block diffusion |
| `requires_network`, `requires_process` | Capabilities the scheduler needs of the network and the process ([Attention structure, position ids and a time per position](attention-structure.md)); the generic loop checks them before the model is called | `BlockDiffusionScheduler` (`attention_structure`, `position_ids`, `positionwise_time`) |

`StepSampler(scheduler, num_inference_steps=None).sample(...)` is called the same way as a sampler. In order:

1. `set_timesteps`;
2. drawing the prior (`[B, L]`, or `[B, L, D]` if there is a representation) with the generator and placing the prompt;
3. at each time of `timesteps`, building the model's state, predicting with `model.predict` and passing the `prediction` field to `step`;
4. after each step, placing the prompt's tokens again (the scheduler cannot change them);
5. with the end-of-sequence rule, after each step, `row_ends`, leaving the loop once every row has ended;
6. at the end, `decode` (if present; the prompt is placed again after it), and with the rule, the output's `lengths` and its padding after each row's end.

Before the model is called, it calls the scheduler's `check(model)`, and rejects with `IncompatibleComponentsError` a model whose parameterization does not produce the `prediction` field, and a prompt to a scheduler that does not declare `supports_prompt`. So that it can be queried like the samplers that own their loop, `StepSampler` has `supports_prompt` (which returns the scheduler's declaration as it is), `check(model)` (the scheduler's `check` and the check of the prediction field) and `check_canvas(model, canvas)` (the maximum length, the prompt and padding, the number of free positions when `set_timesteps` takes `num_positions`, and the scheduler's `check_canvas`). With these, the evaluation runner does the pre-sampling checks without distinguishing the two ([Running and records](evaluation/index.md#running-and-records)).

A scheduler holds the state of one run, so one instance can be used for only one sampling at a time (two `StepSampler`s must not drive one scheduler at the same time). `set_timesteps` rebuilds the whole state (also after a run in which an exception occurred; there is a test). When calling `step` directly, call it after `set_timesteps`, once per time, in the order of `timesteps`.

Every built-in sampler has its step form, with three exceptions. `BlockDiffusionSampler(use_cache=True)` refuses it (the step form does not take the cache). `InterpolatingAncestralSampler(final_step="greedy")` (since 0.3.0) refuses it with `ValueError`, before the model is called: its last call reads the prediction's `logits` and the others its `log_probs`, but a step form steps on one prediction field. `NemotronDiffusionSampler` (since 0.3.0) has none, with or without the cache: its `scheduler(model)` raises `ValueError` with the reason, before the model is called. Its number of calls depends on the data (a block ends once no row's block holds a mask, so a block takes from zero to `block_length` calls), and the generic loop has no way to skip planned entries; such a way will be designed when a use of the step form needs it. For the others, `sampler.scheduler(model)` returns the paired step object (`MaskedAncestralScheduler` and so on), bound to that model by a weak reference (`weakref`); `check` rejects driving it with another model with `ValueError`.

- When it is built, it holds only the sampler's settings and the weak reference, not the model's components. A successful `set_timesteps` redoes the sampler's checks against the model's current components before it stores the components that run needs (depending on the step form: the schedule or values read from it, the mask id, the process, the representation); the next call of `set_timesteps` reads them anew from the model. So if components are changed with `model.swap(...)` between runs, the next run uses the new components, or is rejected if they do not fit (it never silently runs with the old components).
- Because the reference is weak, a step form does not keep the model object alive; `check` and `set_timesteps` raise `RuntimeError` when they reach the bound model after it is gone. The components stored for a run are held by ordinary references, so those with weights (such as a representation with a learned embedding table, which the Gaussian step forms store) stay alive until the next `set_timesteps` replaces them or the step form is dropped, even after the model is gone. `copy.copy` and `copy.deepcopy` stay bound to the same model and do not copy the model. It cannot be pickled (`TypeError`); save the sampler (a registered component) and rebuild the step form.

The step form is a paired class rather than the sampler's own class in order to keep the property of the classes that own their loop that "the state exists only within a call". The step form, like a Diffusers scheduler, holds the state of the run in the instance (the step index, Heun's first velocity, ELF's self-conditioning and renoised state, FLUNG's previous estimate and embedding table, `log pi`). The step index is kept by counting the calls of `step`, not looked up from the value of `timestep` (the grid `1 − i/n` of Diffusers' proposed convention (PR #14741) and the grid of DLMKit's `LinearTimeGrid` can differ by 1 ulp at times that should be equal, so looking up the index by exact equality of times can fail). Heun, like Diffusers' second-order schedulers, is called twice per interval, and `timesteps` lists the two times of each interval. `set_timesteps(n)` changes the number of steps of `LinearTimeGrid` to `n` (`ValueError` with other grids).

The result of driving a step form with the generic loop matches the loop form bit for bit (tokens, NFE, call times, the final state and the generator afterwards; checked on all the goldens and on combinations with different seeds, prompts and numbers of steps).

The bridge with Diffusers schedulers (wrapping a step form as a `SchedulerMixin`, using a Diffusers scheduler with a DLMKit model) is in `dlmkit.integrations.diffusers` ([The Diffusers bridge (extra `diffusers`)](integrations.md#the-diffusers-bridge-extra-diffusers)).

## Randomness rules

- A sampler draws every random number from the generator passed to it. The global generator is not used. The tests (`tests/samplers/test_samplers.py`) check, for all seven built-in samplers, in both the loop form and the step form (and `tests/samplers/test_nemotron_diffusion_sampler.py` for `NemotronDiffusionSampler`, which has the loop form only, and `tests/samplers/test_flung_sampler.py` for `FLUNGSampler`), that (1) the global generator's state is the same before and after the call, (2) disturbing the global generator gives the same result with the same seed, and (3) another seed changes the result.
- The order of the draws matches the recorded reference outputs. ELF draws the time grid, the prior, and then each interval's noise (in the generic loop, `set_timesteps` draws the grid, and the prior is drawn after it). FLUNG, which has no recorded reference outputs, draws the prior, then in each step the backtrack's noise and, in every step but the last, the arrival's noise.
- The generator must belong to the sampling device (["Calling convention"](#calling-convention) above). Unlike Diffusers' image pipelines (which draw on the generator's device and then move the result), this is the same rule as Diffusers' discrete pipelines. The same seed gives different random numbers on a different device.
- With `generator=None`, they are drawn from the default generator of the sampling device. `torch.manual_seed` reproduces them.
