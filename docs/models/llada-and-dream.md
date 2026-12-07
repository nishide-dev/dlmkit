# LLaDA and Dream

This page covers the LLaDA and Dream ports: their presets and training objective, the agreement with the publishers' networks, PEFT and quantization, and how their samplers reproduce the publishers' generation routines. It is for anyone who fine-tunes or generates with these models.

Status: implemented (first released in 0.1.0; later additions are noted where they are described)

## Presets and the training objective

`llada_config()` and `dream_config()` return a `DiffusionLanguageModelConfig` in the shape of the published model. The process, the parameterization and the objective are the same for both.

- Process: `MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), mask_token_id)`. `alpha(t) = 1 - t`, so the masked fraction is `t` itself. The mask token is 126336 for LLaDA and 151666 for Dream.
- Parameterization: `SoftmaxParameterization()`. As in the publisher's cross-entropy, the mask token is included in the normalisation.
- Objective: `MDLMObjective(UniformTimeSampler(eps=1e-3, low_discrepancy=False))`. This is the loss of equation 3 of the LLaDA paper and of the publisher's training guide (`GUIDELINES.md` of GitHub's `ML-GSAI/LLaDA`): draw a ratio `p` uniformly and independently from `[1e-3, 1]`, mask each token with probability `p`, weight the cross-entropy of the masked tokens by `1 / p`, and divide the sum by the number of tokens. MDLM's weight `-alpha'(t) / (1 - alpha(t))` becomes `1 / t`. The weight computes `1 - alpha(t)` in float32, so it differs from the publisher's `1 / p` by about 1e-5 relative at small `t` (`test_the_fine_tuning_loss_is_llada_s`).
- Prompt–completion training is expressed with the context positions of [Prediction and loss](../concepts/model.md#prediction-and-loss) (`labels` `-100`). The context is attended to while clean, and is not scored. LLaDA's SFT pads after the completion with EOS and scores that EOS as part of the completion, so it is passed as valid target positions.
- Maximum length: LLaDA has `max_position_embeddings = 4096` (the length of the publisher's RoPE table; the port builds the table for longer inputs too, but agreement with the publisher is checked only up to this length). Dream has 131072 (the value of `Qwen2Config`).

**LLaDA's SFT normalisation (`MDLMObjective(normalization="sequence")`, since 0.1.2).** The option `normalization` of `MDLMObjective` selects it: LLaDA's SFT divides each sequence's loss by the length of its completion and then averages over the batch. In Nie et al. (2025), arXiv:2502.09992, Algorithm 2 of Appendix A.3 divides the estimator of equation 5, whose terms carry the weight `1 / t`, by `L'`, so that each masked token of a sequence is weighted by `1 / (t L')`; `L'` is the completion length, which includes the padding EOS, as in Appendix B.1. The SFT loss in the publisher's `GUIDELINES.md` is the same formula.

- `"token"` (default): the batch's sum of weighted NLL, divided by the number of scored tokens. The default loss is bit for bit this token-normalised sum (`test_the_default_loss_is_bitwise_the_token_normalised_sum`; the recorded reference outputs agree). A saved configuration without this option is read as `"token"`.
- `"sequence"`: for each sequence `b`, the sum of weighted NLL `(1 / t_b) Σ_i 1[x_t^i = M] (−log p(x_0^i))` (the sum over the scored positions) is divided by the sequence's number of scored positions `L'_b` (the number of valid positions that are not context), and the result is averaged over the sequences. A sequence with no scored position has no `L'_b`, so it enters neither the terms nor the count (LLaDA's guide does not define this case; this is DLMKit's choice). The metric `diffusion_loss` is this value.
- Agreement with hand computation: on a small example of three sequences with different completion lengths, with padding and context (`-100`), the loss is checked to be the hand-computed value (`tests/objectives/test_mdlm_normalization.py`). When the completion lengths are equal, the two normalisations give the same value.
- The presets' objective uses the default, `"token"`. To train in the form of LLaDA's SFT, use `model.swap(objective=MDLMObjective(UniformTimeSampler(eps=1e-3, low_discrepancy=False), normalization="sequence"))`.

**Dream's CART (not implemented).** Context-adaptive token-level noise rescheduling (CART) of section 4.2 of Ye et al. (2025) (Dream 7B, arXiv:2508.15487) weights the loss of a masked position `n` by `w(t, x_t, n) = ½ Σ_i 1[x_t^i ≠ MASK] Geo(p, |n − i| − 1)` (equation 5), and makes `−E[Σ_n 1[x_t^n = MASK] w(t, x_t, n) log p(x_0^n | x_t)]` (equation 4) the loss. It is not implemented, because the missing details cannot be filled in without guesswork: the paper's text and appendix (the full text of the HTML version) were read, but the following are not stated, and the implementation cannot be decided from the formulas alone.

- The definition of `Geo(p, k)`. The probability mass function of the geometric distribution has two conventions: `(1 − p)^k p`, starting at `k = 0`, and `(1 − p)^(k−1) p`, starting at `k = 1`. `|n − i| − 1` is 0 at a neighbouring position, so the former seems likely, but the paper does not give the definition.
- The value of `p`. The paper only says that `p ∈ (0, 1]` determines the sharpness of the distribution, and does not give the value used in training.
- The relation to the `1 / t` weight. Equations 4 and 5 have no `1 / t`, and `w` is described as "a term that generalises `w(t)` and can be designed flexibly". Whether it replaces `1 / t` or multiplies it is not stated.
- The normalisation of the loss (whether it is divided by the number of tokens, the number of sequences or the completion length). Equation 4 is an unnormalised sum.
- The `eps` of the training time distribution (not verified).
- Reference values. There is neither a CART ablation nor numbers to check against.

To add it, confirm these from the publisher's training code or the authors' statements, write what was confirmed here with its sources, and then make it an option of the objective, with a hand-computed test.

Not expressible with the existing components, and not built:

- LLaDA's pre-training cuts 1 % of the data to uniform lengths in `[1, 4096]`. This is handled on the data side, not by the objective.
- CART of the Dream paper (above).
- The value of `eps` in Dream's training is not stated in the paper and is not verified. The Dream preset uses the same value as LLaDA.

## Agreement with the publishers' networks

The logits of the publishers' networks for fixed inputs (seven: random tokens, masks, left padding, chat-template questions with masks) were recorded with the publishers' code in a disposable environment with the transformers each publisher pins (LLaDA 4.38.2, Dream 4.46.2), and stored in the repository as small reference files (`tests/models/ports/references/`: the SHA-256 of the whole logits tensor, the argmax at every position, the values at fixed coordinates, the numerical settings). How they are made is in `tests/models/ports/generate_references.py`.

The comparisons that need downloaded weights are the tests marked `published_ports` (`tests/models/ports/test_published_ports.py`). They run only when `DLMKIT_PORT_WEIGHTS` points to a directory of weights (if it points to one and a model's directory is missing, they fail), and do not run in CI.

All seven matched bit for bit in bf16 on the GPU, and the two short inputs and one with padding in float32 on the CPU (the results are in `docs/validation.md`). In the same way, references were also recorded for LLaDA-8B-Base, LLaDA 1.5, Dream-v0-Base-7B and DiffuCoder-7B-cpGRPO (for DiffuCoder only, the environment of the publisher's network had the transformers commit `acdbe627` that the publisher's GitHub pins); their results are in `docs/validation.md`. The weights of DiffuCoder-7B-Base and -Instruct were not downloaded, and their agreement is not verified (their network code is the same file as cpGRPO's).

The properties that need no weights are CI tests on small random configurations (`tests/models/ports/test_ports.py`):

- construction;
- that the renaming exactly covers the published names;
- loading from files in the published layout;
- that saving and reading back matches bit for bit with DLMKit's names;
- bidirectional attention (changing a later token changes the logits at earlier positions);
- padding (a left-padded row gives the same output as the same sequence given alone; training on a left-padded prompt–completion batch);
- bf16;
- the SDPA kernel settings (restored after the call with sequential calls; never touched when disabled);
- the precision of the RoPE table and rotation;
- the handling of the publishers' configuration fields;
- the presets' shape and LLaDA's loss.

## PEFT, quantization, `device_map`

Like the other networks, the ports call their layers as modules (`test_every_layer_is_called_as_a_module`), have `get_input_embeddings`, and their `_no_split_modules` (`LLaDADecoderLayer`, `Qwen2DecoderLayer`) reach the composed model; the general checks were done for 0.1.0. LLaDA also supports gradient checkpointing. Gradient checkpointing is enabled on the network (`model.network.activation_checkpointing_enable()`), not on the composed model.

For these ports, it was checked by hand, with the real weights, that one training step of LoRA (`q_proj`, `v_proj`) on 4-bit quantization (bitsandbytes NF4) works (the results are in `docs/validation.md`). For LLaDA-8B-Instruct, LoRA on 4 bits was trained at real size (4 × 4 Sudoku, 50 minutes on one GPU), and it was also checked that saving the adapter and reading it back onto a freshly loaded quantized base reproduces the logits and the generation bit for bit ([validation.md](../validation.md#qlora-fine-tuning-of-llada-8b-instruct)). transformers 5.26 fetches Hub kernels (`kernels`) for bitsandbytes quantization, so pass `use_kernels=False` offline.

## Generation

Two samplers reproduce the publishers' generation routines (`dlmkit.samplers.llada` and `dlmkit.samplers.dream`; the step formulas are in `dlmkit.functional.remasking`). Both have a loop form and a step form (`LLaDAScheduler`, `DreamScheduler`), and the results under the generic loop match bit for bit. Every random number is drawn from the generator passed in (the publishers' routines draw from torch's global generator, but drawing in the same order from a generator with the same seed gives the same random numbers).

`LLaDASampler` is `generate` of `generate.py` in LLaDA's GitHub.

- The positions to generate are split into blocks of `block_length` and filled from the front (one block by default; short blocks are LLaDA's semi-autoregressive remasking). The steps are divided equally among the blocks, and the number of masks at the start of each block is allocated over its steps, `n // steps` to each and one more to each of the first `n % steps` steps.
- Each step calls the model once, and the candidate is the argmax of the logits plus Gumbel noise of `temperature`, added in float64 (the argmax itself at temperature 0). The confidence is the candidate's probability under the softmax in the logits' dtype (bf16 for a bf16 network) (`"low_confidence"`), or a uniform random number (`"random"`); positions after the current block are not selected. In each row, the allocated number of positions are revealed in decreasing order of confidence (`torch.topk` per row).
- If `cfg_scale` is positive, the batch and a copy with the prompt (padding included) masked are predicted in one call and combined as `u + (scale + 1)(c - u)`. The doubled batch is called once because splitting it into two calls changes the matrix-multiplication kernel, and the result no longer matches bit for bit. The number of model calls stays `num_steps`.
- Not reproduced: the options that change the logits of particular tokens (`logits_eos_inf`, `confidence_eos_eot_inf`, the boost after the end of thinking), and `var_generate`.
- The default (`LLaDASampler()`, the default sampler of `llada_config`) is the default of `generate`: 128 steps, one block, temperature 0, `"low_confidence"`, no guidance. The length to generate is set by `seq_len`, not by the sampler (the routine's default is 128 tokens). This default reproduces the routine's default; it is not a recommendation of the best generation settings.
- Difference from the routine (only in cases that do not occur in the reference runs): when a row has fewer writable positions (positions to generate that are masked) than the number allocated to the step, only those are revealed. The routine then also writes candidates to masked positions after the current block (this happens only when the mask token was chosen at an earlier step).

`DreamSampler` is `diffusion_generate` of `generation_utils.py` in Dream's weight repository.

- The time grid is `linspace(1, eps, num_steps + 1)` (float32), and step `i` goes from `t = times[i]` to `s = times[i + 1]`, calling the model once with the state at `t = times[i]`, the larger of its two times.
- `algorithm="origin"`: reveals each masked position with probability `1 - s/t` (1 at the end), and draws its token. This is the same algorithm as `MaskedAncestralSampler` with `alpha(t) = 1 - t`, this grid and `final_step="reveal"`, but the way the tokens are drawn (temperature, top-p, top-k, softmax in the logits' dtype, the validation of `Categorical`) is the routine's, so the tokens are not the same. It is therefore a separate sampler, not further options on the existing one.
- `"maskgit_plus"`, `"topk_margin"`, `"entropy"`: a token and a confidence (the probability, the difference between the top two probabilities, the negative entropy) are computed for each masked position, and in each row `int(m (1 - s/t))` positions (all of them at the last step; `m` is the average number of masks per row) are revealed in decreasing order of confidence (drawn from the softmax of the confidences if `algorithm_temperature` is positive).
- How the tokens are drawn: divide by the temperature, narrow by top-p and then top-k, and take the softmax in the logits' dtype. With a positive temperature, renormalise and validate as `torch.distributions.Categorical` does, and draw with `torch.multinomial`. When this validation (or the draw) fails, the publisher's routine switches to the most probable token in every row of that step. In bf16 this happens occasionally (once in about 560 steps at positive temperatures in the reference runs). The sampler does the same.
- The default (`DreamSampler()`, the default sampler of `dream_config`) is what the routine uses when no generation configuration is passed to `diffusion_generate`: 512 steps, `eps=1e-3`, `"origin"`, temperature 1.0, `top_k=50`, no top-p. The routine builds the configuration from the model's configuration (`DreamGenerationConfig.from_model_config`), and the old generation defaults that model configurations had in transformers 4.46.2 (`temperature=1.0`, `top_k=50`, `top_p=1.0`) go into it. The routine does not read `top_k: null` in the repository's `generation_config.json`. The routine's actual values were recorded in the reference runs to check this. This default reproduces the actual settings under the transformers the publisher pins; it is not a recommendation of the best generation settings.
- Difference from the routine (only in cases that do not occur in the reference runs): the confidence algorithms reveal the same number in every row (determined from the average number of masks per row). If every row has at least that many writable positions, the selection is the same as the routine's (one `topk` or `multinomial` over the whole batch). When some row has fewer writable positions than that (prompts of different lengths per row on a whole canvas, or the mask token chosen at an earlier step), the routine selects the same number in that row too, and writes the mask token to prompt or padding positions, or fails to draw. The sampler reveals all the writable positions of that row (with a per-row `topk` or `multinomial`), and leaves a row without writable positions unchanged. Fixed positions are never written in either form.
- DiffuCoder: the publisher's `generation_utils.py` is a copy of Dream's, and the only difference that changes generation is that `_sample` sets the end of the time grid to `1e-12` regardless of the configuration's `eps` (["Published models that share a network"](index.md#published-models-that-share-a-network)). `DreamSampler(eps=1e-12)` gives the same. The default sampler of `diffucoder_config` is this one, and its other values were decided by recording, in the reference runs, the values the routine actually used under the transformers that DiffuCoder's publisher pins (`routine_defaults` in `references/diffucoder-7b-cpgrpo.generation.json`).
- Shift: the Dream port shifts the output to align it with the positions (the first valid position of each row has its own output; [the table in "What a port is"](index.md#what-a-port-is)). The routine shifts every row by one physical position, but it reads outputs only at positions after the prompt, so the generation is the same.

**Parameterization and the mask token.** Neither publisher routine excludes the mask token from the tokens it chooses (LLaDA takes the argmax over the whole vocabulary, Dream draws from the softmax over the whole vocabulary). A position where the mask token was chosen stays masked while being counted as revealed, and the numbers of later steps do not make up for it (a mask that remains can be chosen again at a later step). The probabilities are normalised over the whole vocabulary. This matches `SoftmaxParameterization` of the port presets (which puts probability on the mask token too).

The two samplers do not require the `zero_mask_probability` guarantee (the check of `ConfidenceUnmaskingSampler` is unchanged). Instead, they require the network's raw logits as the prediction field `logits` (`Prediction.logits`, in the network's dtype), because the routines' outputs depend bit for bit on computations on the bf16 logits (ties of the bf16 softmax and so on) and cannot be reproduced from float32 `log_probs`. A model whose parameterization does not produce `logits` (SUBS and others) is rejected by the two samplers with `IncompatibleComponentsError`.

`SoftmaxParameterization` produces `logits` in addition to `log_probs` (`logits` is the network's output tensor itself). `log_probs` (the float32 log-softmax) is computed when it is first read (`SoftmaxPrediction`). The two samplers read only `logits`, so they do not create the float32 `[B, L, V]` tensor: for LLaDA, whose vocabulary is 126,464, that tensor is 9 GiB for a batch of 32 rows of length about 600, which exceeded the memory of one GPU (48 GiB). Prediction types have `has(field)`, which answers whether a field is held without computing it, and the `provides` check of `model.predict` uses it.

Since the mask token can remain in the output, the output of the two samplers (`SamplerOutput`) holds, per row, the number of masks left at generated positions in `num_masked` (`[B]`) (`None` for the other samplers), so callers do not have to scan the tokens.

**How they were written.** The step functions (`dlmkit.functional.remasking`) were implemented in DLMKit's own way after reading the routines, writing out their behaviour, and writing that specification (what is computed, and the tie and edge rules that decide the tokens) in each function's docstring. For example, the nucleus filtering maps a keep-mask, built in DLMKit's own form from the sorted cumulative probabilities, back with the inverse permutation, and the selection of positions is expressed with masks of the writable positions and torch functions. Only the numerical operations that decide the output's bits, and their order, were made the same as the routines' (softmax in the logits' dtype, the float64 Gumbel formula, the order of temperature, top-p, top-k and softmax, how the cumulative sum is taken, per-row `topk`, the normalisation and validation of `Categorical`, the order of the random draws), and comments say so at those places.

**Agreement.** The publishers' routines were run with the publishers' code in fixed environments (the same as for the logit references), and the tokens they produced were stored in reference files (`tests/models/ports/references/*.generation.json`, made by `generate_generation_references.py`). Seeded runs were called after `torch.manual_seed`. The configurations:

- LLaDA, 8: the routine's default, temperature 0, blocks, a left-padded batch of 3 questions, temperatures 0.7 and 0.5, `"random"`, guidance.
- Dream, 8: the default, the 3 confidences, a left-padded batch, temperature 0.2 with top-p, `"origin"` at temperature 0.2, `algorithm_temperature`.

The tests marked `published_ports` (`tests/models/ports/test_published_generation.py`) check that the samplers on the ports give the same tokens, in both the loop form and the step form. All 16 matched in bf16 on the GPU (`docs/validation.md`). In the same way, 33 more configurations also matched: LLaDA-8B-Base and LLaDA 1.5 (the same 8 as LLaDA; for Base, the questions were plain text), Dream-v0-Base-7B (the same 8 as Dream, with plain-text questions) and DiffuCoder-7B-cpGRPO (9, including runs with the model card's settings and questions).
