# Comparisons with published numbers

**Which model the results are about.** DLMKit's runs on this page, but for those of [ESPO's adapters](#espos-adapters-for-llada-8b-instruct-against-the-published-accuracies), were made with the `DiffusionLanguageModel` of the release or commit they name, a class that has since been removed. They were not repeated with the models under the publishers' names. What was compared with those on the same checkpoints, on the CPU in float32, is not the numbers of this page: for `mdlm-owt`, the predictions with the `DiffusionLanguageModel` of that commit, and predictions and four-step samples with the recorded outputs of DLMKit's earlier implementation ([record](published-ports.md#the-publisher-named-mdlm-and-bd3-lm-models-on-the-published-files)); for `sedd-small`, `udlm-lm1b` and `duo`, the predictions, a short sample, and the loss, metrics and gradients of one batch with the `DiffusionLanguageModel` of that commit, and for `sedd-small` also predictions and four-step samples with the earlier implementation's recorded outputs ([record](published-ports.md#the-publisher-named-sedd-udlm-duo-and-elf-models-on-the-published-files)). No publisher's code was run in these comparisons.

## MDLM against the BD3-LMs paper's Table 4 (the whole OpenWebText validation split)

The published MDLM OpenWebText checkpoint was evaluated with `MaskedLikelihoodBound` through `evaluate`, with the masked-diffusion NELBO truncated at `t_min = 1e-3`, on every row of the OpenWebText validation split. The result was turned into a paper-scale truncated estimate and compared with the MDLM row of Table 4 of Arriola et al. (arXiv:2503.09573v3, "Test perplexities on OWT for models trained for 524B tokens", MDLM ≤ 22.98). The MDLM row of Table 2 of Sahoo et al. (arXiv:2406.07524v2, ≤ 23.21) is shown without a verdict.

This is the first comparison of the task `MaskedLikelihoodBound` and of the bound conditioned on the all-mask end (`alpha(1) > 0`, [The likelihood bound when alpha(1) is positive](mechanisms.md#the-likelihood-bound-when-alpha1-is-positive)) with a published number. The script is `experiments/mdlm_owt_bound/run.py` with its `config.json`. The protocol, the seeds, the precision rule, the thresholds and the meaning of each category were written down and fixed before any of the runs reported here. They were not changed afterwards. Before that, only a short run on a prefix of the split was made, to estimate the cost; its values were not used for any choice, and a prefix is not representative of the split. The five evaluation records were produced by the code of commit `389abc6`, each recorded with a clean working tree. The validation rows were built at commit `654063e` (recorded in the rows' record); between the two commits the functions that build the rows and draw the subsets, and `config.json`, did not change. Later changes to the script (refusing to overwrite an existing result, and writing non-finite row values as strings so that such a record is still written) do not change what is computed for the recorded runs: the decision and the summary computed again from copies of the five records with the later code are identical byte for byte to those of the runs.

**Protocol.**

- **Checkpoint.** `kuleshov-group/mdlm-owt` at revision `d0958fa851335ece6c15260ce0025f030673c0fb`. Its `model.safetensors` has SHA-256 `47149e73…2aa4`. It is read with `convert_checkpoint("mdlm-owt", ...)` and the weights are used as supplied.
  - Each record checks the converted model: the network has `time_conditioning=False`, the process is `MaskedDiffusion` with `LogLinearInterpolatingSchedule` (`eps = 1e-3`), `alpha(1) = 0.001`, and the parameterization is SUBS.
  - Since `alpha(1) > 0`, the masks are drawn from the process conditioned on the all-mask end: mask probability `t`, weight `1/t`. These are the defaults of the BD3-LMs repository's MDLM evaluation (`scripts/ppl/ppl_owt_mdlm.sh`, which names this Hub checkpoint, with `ignore_bos=false`).
- **Data.** The last 100,000 documents of the train split of `Skylion007/openwebtext` (revision `79d93d786212f7344586290adb811d4ae6a1762c`), encoded with GPT-2's tokenizer (`openai-community/gpt2` at `607a30d783dfa663caf39e06633721c8d4cfcd7e`) without special tokens, each followed by `<|endoftext|>`.
  - Consecutive groups of 1,000 documents are each joined, cut into pieces of 1,022 tokens, and each piece is framed by `<|endoftext|>` on both sides, with each group's remainder dropped (`pack_documents` per group). The grouping of 1,000 documents is a reconstruction chosen from the publisher's batched preprocessing, not a verified copy of it.
  - This gives 110,473 rows of 1,024 tokens (113,124,352 tokens; 100 groups; 48,360 tokens dropped; SHA-256 of the rows `994f8bdc…2f12`).
  - Every position is scored, the framing tokens included, as in MDLM's wrapped evaluation and the BD3-LMs script with `ignore_bos=false`.
- **Estimator.** `num_time_samples = 2` strata, `num_replicates = 1` and `t_min = 1e-3`, in batches of 32 rows in ascending order (the last batch is smaller). One CUDA generator is seeded per run. Dropout is off (evaluation mode).
- **Scale.** For a per-token loss `f(t)`, the publishers' evaluation averages draws of `t` uniform on `[1e-3, 1]`, so it estimates `∫_{1e-3}^1 f(t) dt / (1 − 1e-3)`. DLMKit's `truncated_nelbo` weights its strata by `(1 − t_min)/K`, so it estimates the integral itself.
  - The compared number is therefore `P = exp(truncated_nelbo / 0.999)`, the paper-scale truncated estimate. It is not an upper bound on the perplexity: it leaves out the times below `1e-3`, and the "≤" of the tables is attached to a quantity truncated in the same way.
- **Standard error.** Let `Y_i` be row `i`'s estimate, in nats per token, from its two strata. Every row has 1,024 scored tokens, so the estimate is the mean of the `Y_i`. The registered relative standard error is `SE = s_Y / (0.999 √N)`.
  - This is a row-spread proxy that is conservative in expectation: it also holds the differences of difficulty between rows, and it assumes the rows' draws are independent. With one replicate, the task's own replicate standard error is NaN.
  - A non-finite `Y_i` would have meant no verdict.
- **Precision.** A paired run, on 8,192 rows drawn uniformly without replacement (seed 101) with generator seed 11, compared float32 (autocast explicitly disabled, TF32 off) with bfloat16 autocast (`torch.autocast("cuda", dtype=torch.bfloat16)`). Parameters stayed float32 in both runs.
  - `D = exp(mean_i(Y_i^bf16 − Y_i^fp32) / 0.999) − 1`, with `SE_D` from the spread of the per-row differences.
  - The later runs use bfloat16 only if `abs(D) + 2 SE_D ≤ 0.3%`, the pairing is verified (the same rows and settings, and the same SHA-256 of every network call's inputs: the corrupted ids, the times and the mask), and every difference is finite. Otherwise they use float32.
  - bfloat16 autocast is the chosen approximation to the publishers' precision (their DiT runs its blocks and output layer under bfloat16 autocast), not a verified identical precision.

**Categories.** With `d = P / 22.98 − 1`, the category is decided by the point estimate:

| Category | Condition | What it means |
|---|---|---|
| consistent | `abs(d) ≤ 1%` | The pinned Hub checkpoint's estimate under this protocol is within 1% of 22.98. This is numerical agreement, not proof of identical estimands, of the checkpoint's provenance, of the conversion or of the components' correctness |
| inconclusive | `1% < abs(d) ≤ 3%` | The comparison does not resolve the cause of the difference |
| not reproduced | `abs(d) > 3%` | The number 22.98 was not reproduced within 3% with this checkpoint and protocol. This is not a failed reproduction of the historical experiment, nor a defect of the library |
| no verdict | `SE > 0.5%`, or a non-finite `Y_i` | The estimate is reported with the reason |

The bands are conventions carried over from the [BD3-LM Table 4 comparison](bd3lm.md#bd3-lms-against-the-papers-table-4-a-subset-of-the-validation-split), not empirically established equivalence or confidence bounds. The interval `d ± 2 SE` is reported, and whether it straddles a band boundary is stated.

**Descriptive pair.** 16,384 rows (an independent uniform draw, seed 202; 1,254 of them are also in the precision subset) were evaluated at `t_min = 0` and at `t_min = 1e-3`, with the same generator seed 22 and the precision the rule chose. The difference describes the contribution of the times below `1e-3`. It is descriptive only: at `t_min = 0` the ideal estimator's second moment is infinite, and no verdict is drawn from it.

**Results.** All runs used one NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition GPU with Python 3.11.17, torch 2.15.0+cu132 (CUDA 13.2), transformers 5.26.0 and DLMKit 0.2.5 plus the experiment, in order, once each, with no retry. No row value was non-finite in any run.

*Precision pair.*

| Run | Rows | Truncated NELBO, nats per token | Network calls | Peak memory |
|---|---|---|---|---|
| float32, autocast disabled | 8,192 | 3.110861 | 512 | 26.7 GiB |
| bfloat16 autocast | 8,192 | 3.111289 | 512 | 23.9 GiB |

The pairing was verified: the same rows, the same settings and identical input hashes at all 512 network calls. The hook observed autocast off in the float32 run and bfloat16 in the bfloat16 run, with float32 parameters in both. `D = +0.0429%` and `SE_D = 0.0019%`, so `abs(D) + 2 SE_D` is below 0.3%. By the rule, the later runs used bfloat16 autocast.

*Main run (registered).*

| Rows | Truncated NELBO, nats per token | Paper-scale truncated estimate | Relative SE (row-spread proxy) | Target | `d` | `d ± 2 SE` | Category |
|---|---|---|---|---|---|---|---|
| 110,473 | 3.139021 | 23.154 | 0.245% | 22.98 (Table 4) | +0.757% | +0.267% to +1.246% | **consistent** |
| — | — | — | — | 23.21 (MDLM Table 2), no verdict | −0.242% | −0.731% to +0.248% | — |

By the registered rule, the result is **consistent**: the pinned Hub checkpoint's paper-scale truncated estimate under this protocol is within 1% of 22.98. The interval `d ± 2 SE` straddles the 1% boundary of the band. The run made 6,906 network calls.

*Descriptive pair (no verdict).* On the same 16,384 rows with the same seed:

| Quantity | Value, nats per token |
|---|---|
| Estimate at `t_min = 0` | 3.133408 |
| Truncated estimate at `t_min = 1e-3` | 3.133042 |
| Mean per-row difference | 0.000367 |
| Per-row spread of the difference over `√N` | 0.000374 |

**What this shows.** Through the task `MaskedLikelihoodBound`, the all-mask conditioning and the conversion of `mdlm-owt`, DLMKit gives on the whole validation split, as reconstructed here, a paper-scale truncated estimate within 1% of the MDLM row of Table 4. It does not show that the same quantity was computed as for the table, or by the same code, or from the same weights.

Not verified for this comparison:

- Which code and which checkpoint produced the published 22.98 (and 23.21). The BD3-LMs script that names this Hub checkpoint is evidence of the intended recipe, not of the historical run.
- Whether the Hub weights are an exponential moving average.
- The training length: the model card says 1M steps and 33B tokens, and the papers say 262B (MDLM Table 2) and 524B (BD3-LMs Table 4).
- The publishers' grouping of documents (the 1,000-document grouping is a chosen reconstruction; worker shards and caches may have grouped otherwise), their document order and their shuffled loader.
- Their precision: bfloat16 autocast is a chosen approximation, and its measured effect here is the paired `D` above.
- Their batch-level low-discrepancy assignment of times. Its expectation equals the full-time average only under an exchangeable assignment, whereas DLMKit covers every stratum for each row.
- The MDLM repository's own code masks with probability `(1 − 1e-3) t` rather than `t`. A rough estimate of the effect (about −0.3% in perplexity, if a masked token's loss did not depend on the mask rate) is only an illustration, not a correction, and none was applied.
- The numerical details of attention kernels and SUBS against the publishers' code.
- The publishers' evaluation code on these rows (not run).
- Other seeds, GPUs and precisions: one run with one seed per plan.

## SEDD small absorbing against its zero-shot WikiText-103 value (descriptive, no verdict)

The published SEDD small absorbing checkpoint was evaluated on the WikiText-103 test split, and its numbers were set beside the SEDD Small Absorb value of Table 1 of Lou, Meng and Ermon (arXiv:2310.16834v3, WikiText103 column, ≤ 40.62). The comparison is descriptive only: it has no categories, no bands and no gate. It reports three registered descriptions, each with its distance from the published value and, for the two diffusion quantities, its Monte Carlo uncertainty, and it says what each one is and is not.

The script is `experiments/sedd_zero_shot/run.py` with its `config.json` and `detokenize.py`. The protocol, the plans, the seeds, the precision rule, the statistics and the failure rules were written down and fixed before any of the runs reported here, and were not changed afterwards. Before that, dry runs on a few rows were made only to check the code paths and to estimate the cost; their values were not used for any choice. The registered batch size is 4 rows.

The five evaluation records were produced by the code of commit `0dd765a`, each recorded with a clean working tree and the same SHA-256 of `config.json`; `config.json` has not changed since. Later changes to the script (stricter failure and provenance checks: a plan with a failure record is refused and reported as unavailable, and every record is bound to the current `config.json`, the registered rows and checkpoint, and the decision) do not change what is computed for the recorded runs: the decision and the summary computed again from copies of the records with the later code are identical byte for byte to those of the runs. The publisher's repository has no script for its likelihood evaluation, so how Table 1 was computed is not known in any of the items below.

**Protocol.**

- **Checkpoint.** `louaaron/sedd-small` at revision `bf0d9f70a1617e52b452d181f6734cd7ecffc20b`. Its `pytorch_model.bin` has SHA-256 `4a93557e…01ee`. It is read with `convert_checkpoint("sedd-small", ...)` and the weights are used as supplied; whether they are a moving average is unknown.
  - The four SEDD records (the precision pair, C and D; not the GPT-2 control) record the converted model's network time conditioning, process, schedule and its `eps`, `alpha(1)` and parameterization: a network conditioned on the total noise (`time_conditioning=True`), `MaskedDiffusion`, `LogLinearInterpolatingSchedule` with `eps = 1e-3`, `alpha(1) = 0.001`, and `LogScoreParameterization` (scaled by the noise). The code checks explicitly that the process is `MaskedDiffusion`, the schedule `LogLinearInterpolatingSchedule`, the network time-conditioned and `alpha(1) = 0.001`, and that the checkpoint file's hash is the registered one; the parameterization is recorded, not checked.
- **Data.** The test split of WikiText-103 (`Salesforce/wikitext`, revision `b08601e04326c79dfdd32d625aee71d232d685c3`, `wikitext-103-raw-v1`), one example per line.
  - Each line is detokenized and encoded with GPT-2's tokenizer (`openai-community/gpt2` at `607a30d783dfa663caf39e06633721c8d4cfcd7e`), then followed by `<|endoftext|>`.
  - The WikiText detokenization rules are adapted from the publisher's MIT-licensed code (`wt_detokenizer` in `data.py` of `louaaron/Score-Entropy-Discrete-Diffusion` at commit `0605786`). Their notice is in `THIRD_PARTY_NOTICES.md`. The pinned publisher preprocessing applies these rules; that they were used for the reported evaluation is not verified.
  - The lines are cut as the publisher's batched preprocessing does with `datasets` 5.2.0, which is version-dependent library behaviour: 8 contiguous shards of lines, each in batches of 1,000 lines, each batch joined and cut into rows of 1,024 tokens without BOS, and each batch's remainder dropped.
  - This gives 264 rows (270,336 tokens; 4,460 tokens dropped; SHA-256 of the rows `06d065e7…82f8f`). A registered run refuses rows of another count, length or hash.
  - C and D score every position; the GPT-2 control scores positions 2 to 1,024 (below).
- **C, the conditioned estimate.** `ScoreEntropyLikelihoodBound` through `evaluate`, with `t_min = 1e-3`, `num_time_samples = 8` strata and four replicate runs (seeds 0 to 3). Each run has one CUDA generator, seeded once and advanced across batches of 4 rows.
  - The reported number is `exp(V / 0.999)`, the library's conditioned estimator's paper-time-normalised truncated estimate. It is not an upper bound, and it is not the paper's loss.
  - Under absorbing diffusion with `eps > 0` the estimator draws the masks from the process conditioned on the all-mask end, with mask probability `t`. The publisher's training loss masks with probability `(1 − 1e-3) t`. The two expectations therefore differ through the mask distribution; neither the sign nor the size of that difference is established.
  - The exact relation, with `c = 1 − 1e-3` and `m` masked positions out of `L`, is `E_q[F] = E_q̃[F c^m ((1 − ct)/(1 − t))^{L − m}]` for `t < 1`. This is not a scalar correction.
  - For the unconditioned process the omitted prior term is not zero; for the conditioned process it is zero.
- **D, the configured objective.** The model's own training objective, as the preset configures it (`ScoreEntropyObjective(UniformTimeSampler(eps=1e-3, low_discrepancy=False), score_from="log_score")`), evaluated with `HeldOutBatchOneLoss`: each row alone, sixteen replicates, one generator seeded once with seed 5, in float32.
  - Its draws are a time uniform on `[1e-3, 1)` per call, the unconditioned mask probability `(1 − 1e-3) t`, and the weight `dσ̄/dt` on the score entropy, with the total noise given to the network. It sums over positions, divides by the tokens, and adds no prior term.
  - This is the same mathematical functional as the pinned publisher loss (`get_loss_fn` in `losses.py`) under the idealised sampling law, up to finite-precision and implementation differences. It is an evaluation-mode, batch-one version of the configured objective, not necessarily the exact scalar minimised in training.
  - The time draw already averages over `[1e-3, 1]`, so the reported number is `exp(V)` with no rescaling. It is an exponentiated, truncated, prior-free objective average: neither a perplexity of the model nor a bound.
- **GPT-2 sanity check.** GPT-2 small (`openai-community/gpt2` at the tokenizer's revision, float32) scores positions 2 to 1,024 of each row with the causal context before each, and the mean of the rows' means is exponentiated. It is set beside the table's GPT-2 Small value (41.60), which the authors recomputed. The paper does not say how its GPT-2 evaluation cut or scored the text, so this number neither verifies nor disproves the rows.
- **Statistics.** `Y_{i,r}` is row `i`'s value in replicate `r`, in nats per token. For C it is the summed estimate of the row divided by its tokens; for D it is the row's objective.
  - `V = Σ_i n_i Ȳ_i / Σ_i n_i`, and `SE² = Σ_i n_i² s_i² / (R (Σ_i n_i)²)`, with `s_i²` the row's variance over the `R` replicates.
  - The SE is Monte Carlo uncertainty conditional on the fixed 264 retained rows. It is not uncertainty about the data construction or about systematic differences, and it treats the pseudorandom streams of rows and replicates as independent.
  - The relative SE is a delta-method approximation, and the interval is `exp((V ± 2 SE)/s)/40.62 − 1` with `s = 0.999` for C and `s = 1` for D. It is not a calibrated confidence interval.
  - The replicate-wide estimates and the normal-theory effective degrees of freedom are reported as diagnostics. A relative SE above 0.5% sets a precision flag, which is not a gate.
- **Precision.** A paired run on 64 rows (seed 101, uniform without replacement, in ascending order) with `K = 8` and generator seed 11 compared float32 (autocast explicitly disabled, TF32 off) with bfloat16 autocast. Parameters stayed float32 in both runs.
  - `D_p = exp(token-weighted mean of the per-row differences / 0.999) − 1`, and `SE_D` is the spread of the per-row differences over `0.999 √64`, on the log scale.
  - C uses bfloat16 only if `abs(D_p) + 2 SE_D ≤ 0.3%`, the pairing is verified (the same rows and settings, and the same SHA-256 of every network call's inputs), and every difference is finite.
  - bfloat16 autocast is the chosen approximation to the publisher's precision (its DiT runs its blocks and output layer under bfloat16 autocast), not a verified identical precision. D runs in float32.
- **Failures.** A plan that raises once its evaluation has started, from loading the rows on (an interrupt included), is aborted and leaves a failure record that is never overwritten; completed records are kept and nothing is rerun to obtain a number. A refusal by the registration checks (other rows, another checkpoint file, a modified working tree) is not a plan failure and writes none. A registered plan with a failure record is refused afterwards, and the summary reports its quantity as unavailable with the cause, even if a completed record exists (a failed precision pair makes C unavailable). A written decision or summary is never regenerated, and a registered plan with a completed record is refused before anything runs, without a failure record. None of the runs raised, and no value was non-finite.

**Results.** All runs used one NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition GPU with Python 3.11.17, torch 2.15.0+cu132 (CUDA 13.2), transformers 5.26.0 and DLMKit 0.2.5 plus the experiment, in the registered order, once each, with no retry.

*Precision pair.* The pairing was verified: the same rows, the same settings and identical input hashes at all 128 network calls of each run. The hook observed autocast off in the float32 run and bfloat16 in the bfloat16 run, with float32 parameters in both. `D_p = +0.0316%`, `SE_D = 0.0095%`, and the largest per-row difference was 0.00295 nats per token. By the rule, C used bfloat16 autocast.

*The three descriptions.*

| Quantity | Value, nats per token | Exponentiated | Published value | Distance | Relative SE | Interval |
|---|---|---|---|---|---|---|
| GPT-2 small on the rows (sanity check) | — | 39.730 | 41.60 (GPT-2 Small) | −4.49% (ratio 0.9551) | — | — |
| C: conditioned, paper-time-normalised truncated estimate | 3.655626 (SE 0.004477) | 38.834 | 40.62 (SEDD Small Absorb) | −4.40% | 0.448% | −5.25% to −3.54% |
| D: the configured objective, evaluation mode, batch one | 3.663813 (SE 0.027159) | 39.010 | 40.62 (SEDD Small Absorb) | −3.96% | 2.72% (precision flag set) | −9.04% to +1.40% |

- C's replicate-wide estimates were 3.6606, 3.6450, 3.6604 and 3.6565 nats per token, with 379 effective degrees of freedom. Its precision flag is not set.
- D's sixteen replicate-wide estimates ranged from 3.4583 to 3.8291 nats per token, with 3,649 effective degrees of freedom. D is coarse: its relative SE is 2.72%, and its flag is set.

All three numbers are below the published values, by the distances in the table. C's interval excludes 0, and D's interval includes 0.

**What this shows.** On the WikiText-103 test rows as reconstructed here, the library's conditioned estimate for the pinned checkpoint lies 4.40% below 40.62, with a Monte Carlo interval that excludes 0. The configured objective evaluated by the library lies 3.96% below it, with an interval wide enough to include 0. The GPT-2 number on the same rows lies 4.49% below the table's GPT-2 value.

The cause of these distances is not established by this study. The candidate differences that the protocol names as unknown are:

- the rows used for the published evaluation and its allocation of the 1,000 timesteps;
- the checkpoint and its moving average;
- the precision;
- the prior term;
- the per-token normalisation;
- for C, the mask-distribution difference.

No verdict is drawn: the study does not validate or invalidate the port, the conversion or the estimators.

Not verified for this comparison:

- How the published 40.62 and 41.60 were computed: the rows (detokenization, grouping, boundaries), the timestep allocation and aggregation, whether a prior term or this truncation was used, and the precision.
- Whether the Hub revision is the checkpoint of Table 1, and whether its weights are a moving average.
- The sign and size of the difference between C's expectation and the publisher's loss.
- A numerical check of the score-entropy integrand against the publisher's code (the correspondence of D was established by reading the code; the conversion agrees with the recorded reference outputs on network outputs, predictions and samples, not on this evaluation).
- The publisher's code on these rows (not run).
- Other seeds, GPUs and precisions: one run with the registered seeds per plan.

## MDLM on the zero-shot suite against the BD3-LMs paper's Table 5

The published MDLM OpenWebText checkpoint was evaluated, without further training, on six datasets of the zero-shot suite (Wikitext, LM1B, Lambada, AG News, Pubmed and Arxiv; PTB was not enabled), and compared with the MDLM row of Table 5 of Arriola et al. (arXiv:2503.09573v3, "models trained for 524B tokens on OWT") by the comparison rule of the benchmarks page ([Zero-shot perplexity](../concepts/evaluation/benchmarks.md#the-comparison-rule)). The MDLM row of Table 3 of Sahoo et al. (arXiv:2406.07524v2) is shown with its distance, without a category.

The script is `experiments/zero_shot/run.py` with its `config.json`. The rule (targets, estimator, gate, categories and statuses) was fixed before any run; its sizing procedure was amended after a first pilot and before the registered run ([Amendment to the sizing procedure](../concepts/evaluation/benchmarks.md#amendment-to-the-sizing-procedure)). A pilot under the amended procedure sized each dataset's number of time samples, and its record and the registration computed from it were committed before the registered run, which refuses to start otherwise. The pilot under the amended procedure was run once and was not rerun, and the registered run was invoked once; this is the maintainers' account, and the single invocation record is consistent with it but does not prove it. The registered run used the code of merge commit `2c2edd2`, the code the pilot ran; the judgement was then written once from its records. The judgement is committed in `experiments/zero_shot/registered/results/`, with a manifest of the SHA-256 of the result and invocation records, which are kept in the maintainers' records outside the repository (in its history up to commit `6b5c371`); a test that runs only when the records are given checks that the committed judgement equals the one recomputed from them and the registration.

**Protocol.** The checkpoint `kuleshov-group/mdlm-owt` at revision `d0958fa851335ece6c15260ce0025f030673c0fb` (`model.safetensors`, SHA-256 `47149e73…2aa4`), read with `convert_checkpoint("mdlm-owt", ...)`. The rows are those of the BD3-LMs script's variant (no EOS between documents, rows of 1,024 framed by EOS, position 0 as context), with that script's detokenizers (none for AG News), cut as one stream per dataset that drops only its final remainder; the sources, splits and rows are on the benchmarks page. The estimate is `masked_diffusion_nelbo` with `t_min = 1e-3`, `R = 2` replicates and the registered `K` time samples, one seeded generator per dataset; the compared number is the paper-scale truncated estimate `P = exp(V / 0.999)`, not an upper bound. With `d = P / target − 1`, a dataset whose estimated relative standard error is at most 0.5% is **consistent** if `|d| ≤ 2%`, **inconclusive** if `2% < |d| ≤ 5%` and **not reproduced** beyond; these are the maintainers' categories, not a statistical test, and the status follows from the point estimate.

**Results.** One NVIDIA RTX 6000 Ada Generation GPU with Python 3.11.17, torch 2.15.0 (CUDA 13.2), transformers 5.26.0 and DLMKit at 0.2.9 plus later development code (merge commit `2c2edd2`), in bfloat16 autocast with float32 parameters and TF32 disabled, batches of 32 rows. One invocation of the registered run completed all six datasets; none raised and every value was finite. Every dataset met the 0.5% gate.

| Dataset | `K` | Rows | `P` | Target (Table 5) | `d` | Relative SE | Status | MDLM Table 3 (no category) | Distance |
|---|---|---|---|---|---|---|---|---|---|
| PTB | — | — | — | 90.96 | — | — | **not evaluated** | 95.26 | — |
| Wikitext | 32 | 231 | 32.230 | 33.22 | −2.981% | 0.245% | **inconclusive** | 32.83 | −1.829% |
| LM1B | 4 | 8,444 | 65.900 | 64.94 | +1.478% | 0.222% | **consistent** | 67.01 | −1.657% |
| Lambada | 16 | 414 | 48.190 | 48.29 | −0.207% | 0.316% | **consistent** | 47.52 | +1.410% |
| AG News | 32 | 384 | 61.510 | 62.78 | −2.022% | 0.206% | **inconclusive** | 61.15 | +0.589% |
| Pubmed | 2 | 26,182 | 43.564 | 43.13 | +1.007% | 0.314% | **consistent** | 41.89 | +3.997% |
| Arxiv | 2 | 52,203 | 38.126 | 37.89 | +0.623% | 0.215% | **consistent** | 37.37 | +2.023% |

The numbers of scored and dropped tokens and the degrees of freedom `ν` are in the full table on the benchmarks page ([Result of the registered run](../concepts/evaluation/benchmarks.md#result-of-the-registered-run)), which also gives the rounding. AG News's `|d|` lies 0.022 percentage points beyond the 2% boundary, about a tenth of its relative standard error. The judgement's summary: "Of 6 evaluated datasets, 4 are consistent, 2 inconclusive, 0 not reproduced and 0 without a verdict; 0 failed and 1 were not evaluated."

**What this shows.** Under this protocol, the pinned Hub checkpoint's paper-scale truncated estimate is within 2% of the MDLM row of Table 5 on LM1B, Lambada, Pubmed and Arxiv, and between 2% and 5% below it on Wikitext and AG News, where the comparison does not resolve the difference. It does not show that the same quantity, rows, code or weights produced the published numbers.

Not verified for this comparison:

- Which code and which checkpoint produced the published Table 5 row (and the Table 3 row). The BD3-LMs script that names this Hub checkpoint is evidence of the intended recipe, not of the historical run, and whether the two tables' MDLM rows come from the same weights is not known.
- The publishers' rows: their loaders drop a remainder per batch of their grouping, in a number of processes that is not known, and whether the Hub's parquet conversions hold the rows the loading scripts produced.
- The publishers' evaluation code on these rows (not run), their precision and their assignment of times.
- PTB (not enabled: its terms restrict it to research use), MDLM's public-code variant of the rows, and AG News with the detokenizers the papers name.
- Other seeds, GPUs and precisions: one run with one seed per dataset.

## The MDLM and ReMDM samplers against the ReMDM paper's Table 1 with 128 steps

DLMKit's `MaskedAncestralSampler` (MDLM†) and `ReMDMSampler` with the max-capped schedule and `eta = 0.04` (ReMDM†), both with 128 steps, nucleus sampling with `top_p = 0.9`, float64 draws and a final argmax call, generated 2,500 unconditional samples of 1,024 tokens each from the published MDLM OpenWebText checkpoint. Their generative perplexity (Gen PPL, under the pinned GPT-2 Large) and mean per-sample unigram entropy were compared with the two `T = 128` rows of Table 1 of Wang et al. (arXiv:2503.00307v4) by the rule of the benchmarks page ([Unconditional generation with 128 steps (ReMDM)](../concepts/evaluation/benchmarks.md#the-comparison-rule-with-128-steps)).

The script is `experiments/remdm/run.py` with its `config.json`. The rule (targets, estimators, gates, bands and statuses) was fixed before any run; its number of samples and its seeds were amended after a first pilot and before the registered run ([Amendment to the number of samples](../concepts/evaluation/benchmarks.md#amendment-to-the-number-of-samples)). The committed pilot record and the registration computed from it come from one completed pilot run under the amended rule, and were committed before the registered run, which refuses to start otherwise. The registered run used the code the pilot ran (that of merge commit `c436cec`, by the code digest in every record); there is one invocation record, and the judgement was then written from the stored records. The judgement is committed in `experiments/remdm/registered/results/`, with a manifest of the SHA-256 of the chunk and invocation records, which are kept in the maintainers' records outside the repository (in its history up to commit `6b5c371`) (the tokens files were never committed). A test checks that the registration is the one recomputed from the committed pilot record and `config.json`; a test that runs only when the records are given checks that the committed judgement equals the one recomputed from them and the registration, without any check of the tokens files (their existence, rows, lengths, ids and SHA-256).

**Protocol.** The checkpoint `kuleshov-group/mdlm-owt` at revision `d0958fa851335ece6c15260ce0025f030673c0fb` (`model.safetensors`, SHA-256 `47149e73…2aa4`), read with `convert_checkpoint("mdlm-owt", ...)`. Each run draws its 2,500 samples in 313 chunks (312 of 8 and one of 4), each from its own seed. Each sample is decoded with the scorer's pinned `tokenizer.json` and scored by `openai-community/gpt2-large` at `32b71b12589c2f8d625668d2335a01cac3249519` (`eos_targets="first"`, token-weighted, `truncation="allow"`). Gen PPL is `exp` of the token-weighted mean negative log-likelihood, with a delta-method relative standard error; the entropy is the mean over samples, with its standard error. With `d = value / published − 1`, a pair whose estimated relative standard error is within its gate (1% for Gen PPL, 0.1% for entropy) is **consistent** if `|d|` is at most 5% (Gen PPL) or 0.5% (entropy), **inconclusive** up to 10% or 1.0%, and **not reproduced** beyond. These are the maintainers' categories, not a statistical test. The known differences from the published protocol (the checkpoint's provenance, the schedule's `ε`, the nucleus rule, the draws, the batch size, the number of samples, the decoding before scoring, the scorer's pin) are listed on the benchmarks page.

**Results.** One NVIDIA RTX 6000 Ada Generation GPU with Python 3.11.17, torch 2.15.0 (CUDA 13.2), transformers 5.26.0 and DLMKit at 0.2.9 plus later development code (merge commit `c436cec`), with float32 parameters, no autocast, and the nucleus filter and draws in float64. The one invocation of the registered run completed both runs; none raised, and every value was finite. Every pair met its gate.

| Run | Metric | Value | Relative SE | Published | `d` | Status |
|---|---|---|---|---|---|---|
| MDLM† | Gen PPL | 43.51 | 0.530% | 61.5 | −29.247% | **not reproduced** |
| MDLM† | Entropy | 5.3848 | 0.055% | 5.52 | −2.449% | **not reproduced** |
| ReMDM† | Gen PPL | 33.03 | 0.533% | 42.5 | −22.293% | **not reproduced** |
| ReMDM† | Entropy | 5.3096 | 0.066% | 5.43 | −2.217% | **not reproduced** |

The contrast ReMDM† − MDLM† is −10.49 in Gen PPL (published −19.0) and −0.075 in entropy (published −0.09), without a category. The scored tokens, the truncated texts and the standard errors are in the full table on the benchmarks page ([Result of the registered run with 128 steps](../concepts/evaluation/benchmarks.md#result-of-the-registered-run-with-128-steps)), which also gives the rounding. The judgement's summary: "Of 4 evaluated (row, metric) pairs, 0 are consistent, 0 inconclusive, 4 not reproduced and 0 without a verdict; 0 failed."

**What this shows.** Under this protocol, neither sampler reproduces its published row: both runs are below the published values, in Gen PPL by 29% and 22% and in entropy by 2.4% and 2.2%, beyond the inconclusive bands. Remasking lowers both metrics, as in the paper, but the Gen PPL difference is about 55% of the published one and the entropy difference about 84%. The registered comparison does not establish the cause of the deviations.

**MAUVE (descriptive, no verdict).** MAUVE of the same samples was measured afterwards against 5,000 reference blocks from the OpenWebText validation rows, with features from the pinned GPT-2 Large and five k-means seeds (by the code of merge commit `9d1d5a8`; `experiments/remdm_mauve/`). Mean ± sample standard deviation over the seeds: MDLM† 0.0276 ± 0.0012 and ReMDM† 0.1327 ± 0.0063, ReMDM† − MDLM† 0.1051 ± 0.0066; the published values are 0.015, 0.057 and 0.042. The setup differs from the paper's (2,500 samples per run instead of 5,000, reference blocks that are not the publisher's, the featurisation path and the decoding), and the measurement has no verdict: it is neither a reproduction nor a non-reproduction, and it changes no status above. The values per seed and the record are on the benchmarks page ([MAUVE of the registered runs (descriptive)](../concepts/evaluation/benchmarks.md#measured-values)); the report is committed in `experiments/remdm_mauve/results/`, and the separate records of its inputs are kept in the maintainers' records outside the repository (in its history up to commit `6b5c371`).

**Follow-up (exploratory, not pre-registered, no verdict).** After the result had been read, the publisher's code (`kuleshov-group/remdm` at `f830d659fb98d9b2c79ff71bfa12d578312b688a`) was run on one GPU to look for the cause; the statuses above do not change. Its network runs under bfloat16 autocast, and on a GPU its nucleus filter sums the sorted bfloat16 probabilities with every addition rounded to bfloat16, so where the prediction is spread out it keeps the whole vocabulary. Within that code, run here with the Hub weights on 500 samples per row, computing the nucleus filter and the step in float64 instead of bfloat16 changes Gen PPL by the paired ratios 1.420 (MDLM†) and 1.372 (ReMDM†). The code as published gives Gen PPL 60.02 and entropy 5.507, and 42.95 and 5.436, close to the paper's rows (61.5 and 5.52, 42.5 and 5.43); its float64 variant gives 42.28 and 5.377, and 31.30 and 5.305, close to the registered runs (43.51 and 5.385, 33.03 and 5.310). The bfloat16 filter is therefore a plausible explanation of much of the difference, conditional on the paper's numbers having been produced with this code under similar conditions, which is not known. With DLMKit's nucleus rule in place of the publisher's as well (the token that crosses 0.9 kept), the code gives 43.76 and 5.384, and 33.63 and 5.325, slightly above the registered runs (Gen PPL by 0.6% and 1.8%; the ReMDM† entropy 0.016 higher, about 1.8 combined standard errors): in these runs the rule closes most of the remaining difference in Gen PPL, and the other differences were not isolated. Running the network in float32 instead of bfloat16 showed no measurable effect. The checks, the table and what they do not establish (the weights, the publisher's GPU and torch release, the seeding, 500 samples, one seed) are on the benchmarks page ([Follow-up](../concepts/evaluation/benchmarks.md#follow-up-the-publishers-code-at-the-pinned-revision-exploratory-not-pre-registered)); the scripts and the records and summaries are in `experiments/publisher_agreement/`, except the per-sample records, which are kept in the maintainers' records outside the repository (in its history up to commit `6b5c371`).

Not verified for this comparison:

- What causes the deviations from the published values, beyond what the follow-up above measured in the publisher's own code (each of its variants run once, on 500 samples). Within the registered comparison, the effect of none of the known differences from the published protocol was measured.
- Which code and which checkpoint produced the published Table 1 rows: the checkpoint behind them is not known to be `kuleshov-group/mdlm-owt`, and whether it holds EMA weights is not known.
- How the published numbers were produced: the follow-up ran the publisher's code with the Hub weights on one GPU type and torch release, not the authors' checkpoint, GPU or release.
- The loop strategy, other numbers of steps and the other rows of Table 1 (not run).
- Other seeds, GPUs and precisions: one run with one seed per sampler.

## Duo against its paper's Table 1 (the OpenWebText likelihood bound)

The published Duo checkpoint (`s-sahoo/duo` at `ef8ad7a25a4bf9624306230913dd7ae5cb2a00bd`, `model.safetensors` checked by SHA-256, read with `convert_checkpoint("duo", ...)`) was evaluated with `score_entropy_nelbo`, truncated at `t_min = 1e-3` and without its prior term, on the 110,473 OpenWebText validation rows of the MDLM comparison above, and `P = exp(D / (1 − t_min))` was compared with the Duo row of Table 1 of Sahoo et al. (arXiv:2506.10892v3, OWT, 25.2) by the rule of the benchmarks page (["OpenWebText likelihood bound of Duo"](../concepts/evaluation/benchmarks.md#openwebtext-likelihood-bound-of-duo)). The rule and its constants were approved before the pilot; the pilot record and the registration computed from it were committed before the registered run (commit `d7f532c`), which refuses to start otherwise. The script is `experiments/duo_owt_bound/run.py` with its `config.json`.

**Results.** One invocation of the registered run, under the pilot's code digest (the digest of the tree of merge commit `a1e015d`; the records name the digest, not a commit), on an NVIDIA RTX 6000 Ada Generation GPU (the model the chunk records hold, as they hold the versions below; the repository's current files do not hold the chunk records, so they cannot show this environment; the maintainers state that one GPU was used) with Python 3.11.17, torch 2.15.0 (CUDA 13.2), transformers 5.26.0 and DLMKit at 0.2.9 plus later development code: the main run under bfloat16 autocast with `K = 2` time samples per row, and 16 chunks (8,192 rows) again in float32 with the same draws. Both runs completed; none raised, and every value was finite.

| `P` | Relative SE | Published | `d` | Consistent band | Status |
|---|---|---|---|---|---|
| 25.239 | 0.208% | 25.2 | +0.153% | 1.238% | **consistent** |

The float32 pair on 8,192 rows gives a relative effect of bfloat16 on `P` of +0.030%; adjusted to float32, `P` is 25.231 and `d` is +0.123%, in the same category. The judgement's summary: "The likelihood bound of the published Duo checkpoint on OpenWebText, against Table 1 of arXiv:2506.10892v3: consistent." The records and the judgement are committed in `experiments/duo_owt_bound/registered/results/`; the full table is on the benchmarks page ([Result of the registered run (Duo)](../concepts/evaluation/benchmarks.md#result-of-the-registered-run-duo)).

**What this shows.** Under the registered rule, `P` falls within the registered band around the published value. This is not proof that the true difference is within the estimated errors. Before the run, the publisher's loss code was called on the CPU beside DLMKit's estimator on a few short rows; those checks support, and do not prove, the correspondence of the two estimates ([CPU checks against the publisher's loss code](../concepts/evaluation/benchmarks.md#cpu-checks-against-the-publishers-loss-code)).

Not verified for this comparison:

- That the Hub file holds the weights behind Table 1 (the publisher's README says the reported results come from a checkpoint saved before the end of training).
- That DLMKit's rows are the publisher's rows; the publisher's evaluation was not run on the split.
- The publisher's network precision and kernels (flash-attn, its time embedding in float32): the float32 pair measures only the effect of DLMKit's bfloat16 autocast against float32.
- Other seeds and GPUs: one run with one seed.

## Duo against its paper's Table 5 with 128 steps (generative perplexity and entropy)

DLMKit's `InterpolatingAncestralSampler` (128 steps from `t = 1` to `1e-5`, float64 draws, a final denoising call) drew unconditional samples of 1,024 tokens from the published Duo checkpoint (`s-sahoo/duo` at `ef8ad7a25a4bf9624306230913dd7ae5cb2a00bd`, `model.safetensors` checked by SHA-256), decoded them as the publisher does (the extra id 50257 as `[PAD]`, then the clean-up of tokenization spaces), and scored them with the pinned GPT-2 Large; the generative perplexity and the mean unigram entropy were compared with the Duo row of Table 5 of Sahoo et al. (arXiv:2506.10892v3, `T = 128`: 80.02 and 5.55) by the rule of the benchmarks page (["Unconditional generation of Duo with 128 steps"](../concepts/evaluation/benchmarks.md#unconditional-generation-of-duo-with-128-steps)). The rule and its constants were approved before the pilot; the pilot record and the registration computed from it were committed before the registered run (commit `ca17630`), which refuses to start otherwise. The script is `experiments/duo_gen_ppl/run.py` with its `config.json`.

**Results.** One invocation of the registered run, under the pilot's code digest (the digest of the tree of merge commit `e8be8b9`; the records name the digest, not a commit), on an NVIDIA RTX 6000 Ada Generation GPU (the model the chunk records hold, as they hold the versions below; the repository's current files do not hold the chunk records, so they cannot show this environment; the maintainers state that one GPU was used) with Python 3.11.17, torch 2.15.0 (CUDA 13.2), transformers 5.26.0 and DLMKit at 0.2.9 plus later development code: a main run of 512 samples in the publisher's precision path (bfloat16 autocast and the log-softmax rounded to bfloat16) and an independently sampled float32 pair of 256 samples. Both runs completed; none raised, and every value was finite. The maintainers state that no rerun was made and that the rule was not changed after the result was seen; the run's records show one invocation, and cannot show more than that.

| Metric | Value (main run) | Relative SE | Published | `d` | Status |
|---|---|---|---|---|---|
| Gen PPL | 79.70 | 1.511% | 80.02 | -0.405% | **no verdict** |
| Entropy | 5.5482 | 0.125% | 5.55 | -0.033% | **consistent** |

The generative perplexity has no verdict: its relative standard error, 1.511%, is above the registered gate of 1.5% (the pilot had predicted 1.186%), so no category was computed; its estimate is reported as an observed value only. The entropy of the float32 pair is 5.5365 (`d` = -0.243%), in the same category as the main run. The judgement's summary: "Of 2 evaluated (row, metric) pairs, 1 are consistent, 0 inconclusive, 0 not reproduced and 1 without a verdict; 0 failed." The records and the judgement are committed in `experiments/duo_gen_ppl/registered/results/`; the full table is on the benchmarks page ([Result of the registered run (Duo, 128 steps)](../concepts/evaluation/benchmarks.md#result-of-the-registered-run-duo-128-steps)).

**What this shows.** Under the registered rule, the entropy estimates of both runs fall within the registered band of 0.5% around the published value. This is agreement of finite-sample estimates within a band, not equality of the underlying quantities, and not proof that the true difference is within the estimated errors. Nothing is claimed about the generative perplexity.

Not verified for this comparison:

- That the Hub file holds the weights behind Table 5.
- The publisher's numerics: its bfloat16 kernels, and its use of the rounded log-probabilities without renormalizing them (DLMKit renormalizes them in float32).
- The number of samples behind the published values (800, inferred from the publisher's script) and the publisher's sample stream.
- Other seeds and GPUs: one run per precision, with one seed each.

## UDLM against its paper's Table 1 (the LM1B likelihood bound)

The published UDLM LM1B checkpoint (`kuleshov-group/udlm-lm1b` at `00dfee2a0578719ea93739884173d4393906a8fd`, `model.safetensors` checked by SHA-256, read with `convert_checkpoint("udlm-lm1b", ...)`) was evaluated on the 306,688 sentences of the LM1B test split, one padded row of 128 bert-base-uncased ids per sentence, as UDLM's evaluation script evaluates them: every position, `[PAD]` included, corrupted and seen by the network without an attention mask, and only `[CLS]`, the sentence and `[SEP]` scored, token-weighted. The value compared is `P = exp(D / (1 − t_min))` with `D` the diffusion term of the score-entropy bound over `[t_min, 1]` at `t_min = 1e-3`, without the prior term, in nats per scored token; it is not a full bound. It was compared with the UDLM row of Table 1 of Schiff et al. (arXiv:2412.10193v3, LM1B, ≤31.28) by the rule of the benchmarks page (["LM1B likelihood bound of UDLM"](../concepts/evaluation/benchmarks.md#lm1b-likelihood-bound-of-udlm)), the Duo bound's rule with its own constants. The rule and its constants were approved before the pilot; the pilot record and the registration computed from it were committed before the registered run (commit `29c5118`), which refuses to start otherwise. The script is `experiments/udlm_lm1b_bound/run.py` with its `config.json`. The library's bound task keeps the positions it does not score clean, so the script computes each row's value from the library's public pieces with the draws of `score_entropy_nelbo` (a CPU test checks that with every position scored the two agree bit for bit).

**Results.** One invocation of the registered run, under the pilot's code digest (the digest of the tree of commit `29c5118`; the records name the digest, not a commit), on an NVIDIA RTX 6000 Ada Generation GPU (the model the chunk records hold, as they hold the versions below; the repository's current files do not hold the chunk records, so they cannot show this environment; the maintainers state that one GPU was used) with Python 3.11.17, torch 2.15.0 (CUDA 13.2), transformers 5.26.0 and DLMKit at 0.2.9 plus later development code: the main run under bfloat16 autocast with `K = 4` time samples per row, and 16 chunks (16,384 rows) again in float32 with the same draws. Both runs completed; none raised, and every value was finite.

| `P` | Relative SE | Published | `d` | Consistent band | Status |
|---|---|---|---|---|---|
| 31.373 | 0.370% | 31.28 | +0.299% | 1.087% | **consistent** |

The relative standard error, 0.370%, is below the registered gate of 0.5% and above the target of 0.25% that the rule's choice of `K` aims for: the pilot showed that no `K` of the menu could meet it, because most of the spread of the row values comes from the differences between the rows, not from the time draws, so the rule registered the largest, `K = 4`. The standard error is that of the mean of the row values over the rows; it includes the variation of the rows' lengths and mean integrands as well as the Monte Carlo variation. The float32 pair on 16,384 rows gives a relative effect of bfloat16 on `P` of +0.004%; adjusted to float32, `P` is 31.372 and `d` is +0.295%, in the same category. The judgement's summary: "The likelihood bound of the published UDLM checkpoint on the LM1B test split, against Table 1 of arXiv:2412.10193v3: consistent." The judgement and the manifest of the records are committed in `experiments/udlm_lm1b_bound/registered/results/`; the records are kept outside the repository. The full table is on the benchmarks page ([Result of the registered run (UDLM, LM1B)](../concepts/evaluation/benchmarks.md#result-of-the-registered-run-udlm-lm1b)).

**What this shows.** Under the registered rule, `P` falls within the registered band around the published value, for one checkpoint, in the padded convention of UDLM's evaluation script. This is not proof that the true difference is within the estimated errors.

Not verified for this comparison:

- That the Hub file holds the weights behind Table 1.
- Which rows produced 31.28: UDLM's Table 8 says the LM1B data was padded, and its evaluation script evaluates padded rows, but its appendix reports, "after chunking the data", sequence counts that look like packed rows. The agreement is consistent with the padded convention and does not establish it.
- That DLMKit's rows are the publisher's rows on the whole split: they were compared with the publisher's encoding on 20,453 sentences only, and the publisher's evaluation was not run on the split.
- The publisher's network precision and kernels: the float32 pair measures only the effect of DLMKit's bfloat16 autocast against float32.
- Other seeds and GPUs: one run with one seed.

## ESPO's adapters for LLaDA-8B-Instruct against the published accuracies

ESPO (Ou et al., 2025, arXiv:2512.03759) fine-tunes LLaDA-8B-Instruct with a reward and publishes LoRA adapters for Countdown and 4 x 4 Sudoku. The two adapters (`GSAI-ML/ESPO-Countdown` at `c8851b8`, `GSAI-ML/ESPO-Sudoku` at `38c144b`) were loaded with PEFT onto DLMKit's `LLaDAModelLM` and evaluated with `LLaDASampler` under the publisher's prompts and settings: half as many steps as positions, blocks of 32, temperature 0, one problem at a time, float16 autocast. The base model without an adapter is the control. The rule was committed before the run: a cell agrees if the accuracy is within 1.96 binomial standard errors (256 problems, at the published accuracy) of the published one, and if the adapter's gain over the control is above 1.96 of its own standard errors. The margin is a yardstick fixed in advance: it takes the problems as independent draws and the published accuracy as the true one, while both evaluations use the same problems as far as the publisher's code shows, so no probability is attached to it. The published accuracies are those of arXiv:2512.03759v1, Table 1, row "+ ESPO (ours)" under LLaDA. Nothing was trained, and no publisher's code was run.

**Results.** One run per cell with DLMKit 0.5.2 and development code of the experiment, on one NVIDIA RTX 6000 Ada Generation GPU, with torch 2.15.0, transformers 5.26.0 and PEFT 0.22.0. All six cells agree. Countdown is the share of answers that the checker accepts. It follows ESPO's released script and is more lenient than the prompt (it would accept `**`, `//` and decimals made of the given digits); counted after the run, no accepted answer uses any of these. Sudoku is the share of the empty cells that are right; differences and margins are in points.

| Task | Positions | Base | Adapter | Published | Difference | Margin | Outcome |
|---|---|---|---|---|---|---|---|
| Countdown | 128 | 32.03 % | 78.12 % | 81.6 % | -3.47 | 4.75 | agrees |
| Countdown | 256 | 16.80 % | 81.64 % | 82.0 % | -0.36 | 4.71 | agrees |
| Countdown | 512 | 21.09 % | 76.17 % | 79.3 % | -3.13 | 4.96 | agrees |
| Sudoku | 128 | 25.20 % | 93.02 % | 92.7 % | +0.32 | 3.19 | agrees |
| Sudoku | 256 | 16.89 % | 88.13 % | 84.7 % | +3.43 | 4.41 | agrees |
| Sudoku | 512 | 5.71 % | 79.69 % | 80.5 % | -0.81 | 4.85 | agrees |

**What this shows.** On 256 problems, the accuracies of the published adapters on DLMKit's network and sampler fall within the registered margins around the published ones. That is not proof that there is no difference: all three Countdown values are below the published ones, two of them by more than 3 points, and the cause was not examined. Sudoku says little about reasoning: every solution of the test puzzles is among the solutions of the training file in ESPO's repository.

The registration, the known differences from the publisher's setup and the judgement are in [`experiments/espo_adapters/`](https://github.com/nishide-dev/dlmkit/blob/main/experiments/espo_adapters/README.md).

Not verified for this comparison:

- Agreement with the publisher's answers, which are not published, and with the publisher's network and generation loop run on the same inputs.
- Which training step the published adapters are from, how the evaluated checkpoint was chosen, and which revision of the base model the publisher used: none is documented.
- That the released evaluation script produced the paper's Table 1, which does not say whether Sudoku counts cells or puzzles, and that the released Sudoku prompt used here, whose instruction holds one solved example, is the one behind the table.
- The base model's accuracies under these prompts, against a published value.
- Training with a reward; ESPO's other adapters and its full model; other GPUs, seeds and precisions.
