# Registration: the likelihood bound of the published Duo checkpoint on OpenWebText

Status: draft, written before the pilot. The constants in `config.json` (`rule`) are proposals while `rule.provisional` is `true`; the pilot refuses to start until the maintainers set it to `false` in a commit. Every value marked *[after the pilot]* is not chosen by hand: `rule.build_registration` computes it from the pilot record and `config.json`, and `registration.json` holds it. The pilot record and the registration are committed in `registered/`, alone, before the registered run.

## Target

The Duo row of Table 1 of Sahoo et al., *The Diffusion Duality* (ICML 2025, arXiv:2506.10892v3), column OWT: a test perplexity of **25.2**. For diffusion models the table reports the bound on the likelihood. The value is rounded to 0.1, so the unrounded value lies within 0.05 of it (0.2% relative).

Conditions stated by the paper and its code: OpenWebText, the last 100,000 documents of the training split as validation, documents wrapped into rows of 1,024 tokens with `<|endoftext|>` between documents; GPT-2's tokenizer with an added `[PAD]` token (50,258 ids); the bound computed with `alpha_t = 1 - t` and one draw of `t` per row from a low-discrepancy sampler, the true ELBO rather than the training curriculum's objective.

## Compared quantity

The publisher's evaluation draws, for each row, one `t` uniformly on `[1e-3, 1]` (stratified over the rows of a batch), corrupts the row with `alpha_t = 1 - 0.999 t`, and averages the continuous-time integrand of the bound over the rows' tokens; it adds no prior term. Its expectation is the mean of the integrand over `t` uniform on `[1e-3, 1]`.

DLMKit computes the same integrand (`score_entropy_nelbo`, the score entropy of the plug-in score of `PlugInParameterization` under `UniformDiffusion(LogLinearInterpolatingSchedule(eps=1e-3), 50258)`), integrated over `[t_min, 1]` with `t_min = 1e-3`. With `D` the mean over the rows of each row's diffusion term (the truncated bound without its exact prior term), in nats per token, the compared value is

    P = exp(D / (1 - t_min)).

`P` is not an upper bound on the perplexity of DLMKit's chain: it leaves out the integral over `[0, 1e-3]` and the prior term, as the publisher's evaluation does. Every position of every row is scored, the framing `<|endoftext|>` tokens included.

## Checkpoint and data

- Checkpoint: `s-sahoo/duo` at revision `ef8ad7a25a4bf9624306230913dd7ae5cb2a00bd`, `model.safetensors` with SHA-256 `c9e98629579f5dc7c7fcf15cd10c66f585fd6cfa31a9ce4ac09255bc84ec9ad3`, read with `convert_checkpoint("duo", path)`. That this file is the checkpoint behind Table 1 is not established.
- Rows: built by the data functions of `experiments/mdlm_owt_bound` (`run.py data` here), 110,473 rows of 1,024 tokens with SHA-256 `994f8bdc7bb6ec5119eeffd9ffddbf07ee25af6b7b9dfe53edf660166d1f2f12` (int32 bytes); `run.py` refuses other rows. The grouping of documents (1,000 per group) is a reconstruction of the publisher's batched preprocessing, not verified.

## Estimator and precision

- Main run: every row, in chunks of 512 rows (the last with the remainder) and batches of 4, `K` time samples per row (stratified), one replicate. `K` = *[after the pilot]* (`num_time_samples`).
- Precision: the main run in bfloat16 autocast around the evaluation (float32 parameters, TF32 off), the chosen approximation to the publisher's evaluation (its transformer blocks and output layer under bfloat16 autocast; the log-softmax of the logits and the loss in float32). The pair run repeats the pair chunks (16 of the chunks, drawn with the seed `C + 200`; *[after the pilot]*: `pair_chunks`) in float32 with the same seeds; both runs record the SHA-256 of every network input, which must agree.
- Seeds: `C = 20267000`. The registered run uses `C + 100`; chunk `b` gets a new generator on the device seeded `(C + 100) * 1,000,000 + b`, so a resumed run computes what an uninterrupted run would.

## Pilot

`pilot_rows = 1,024` rows drawn without replacement with the seed `C + 400`. A warm-up batch (seed `C + 999`, discarded), then two independent passes over the pilot rows at each `K` in {1, 2, 4} in bfloat16 (seeds `C + 1000 + 10 i + p`), and one float32 pass with the seed of the first pass at `K = 1` (the same draws). From the two passes at each `K`:

- the total variance `v_K` of a row's value (the mean of the two passes' sample variances: the spread of the rows and of the draws) and the Monte Carlo variance `m_K` (half the sample variance of the per-row differences);
- the predicted relative standard error of `P` over all rows, `s_K = sqrt(v_K / N) / (1 - t_min)` with `N = 110,473`.

`K` is the smallest of the menu with `s_K <= 0.25%` (`target_relative_standard_error`), or 4 if none is, then flagged when `s_4` is above the gate.

## Standard error

`SE(D) = sd / sqrt(N)` with `sd` the sample standard deviation of the per-row values; the relative standard error of `P` is `SE(D) / (1 - t_min)`. It holds the spread of the rows themselves, so it overstates the Monte Carlo error of the bound of these fixed rows.

The publisher's value carries its own Monte Carlo error. It is estimated as that of one draw of `t` per row, `s_pub = sqrt(m_1 / N) / (1 - t_min)`, an upper estimate (the publisher stratifies the draws over each batch of 8 shuffled rows, which can only lower it). `s_pub` = *[after the pilot]* (`publisher_relative_standard_error`).

## Decision rule

With `d = P / 25.2 - 1`:

- **Gate.** If the relative standard error of `P` is above 0.5% (`gate`), a value or a standard error is not finite, or the pair run failed or is not paired with the main run (rows and network inputs), the status is **no verdict**.
- **Bands.** Consistent: `|d| <= c` with `c = max(1%, 0.2% + 2 sqrt(s_K^2 + s_pub^2))` (`consistent_floor`, the rounding, `interval_multiplier`). Inconclusive: `c < |d| <= c + 2%` (`inconclusive_margin`). Not reproduced: `|d| > c + 2%`. The boundaries are inclusive (within `1e-9`). `c` = *[after the pilot]* (`bands`); it uses the predicted, not the realised, standard error, so the bands are fixed before any registered value exists.
- **Precision.** The category is computed for `P` and for the value adjusted to float32, `exp((D - delta) / (1 - t_min))` with `delta` the mean paired difference (bfloat16 minus float32) over the pair rows. If the two categories differ, the status is **inconclusive** ("the category depends on the precision").
- **Failed.** A main-run chunk without a valid record, or a record that does not match the registration.

The judgement reports `P`, `d`, the standard errors, `c`, the paired precision difference and its standard error, and the single sentence of `rule.summary`.

What the statuses mean:

- *consistent*: DLMKit's evaluation of the published file gives the published number within the rounding and the combined Monte Carlo errors (or 1%, whichever is larger). It does not show that the file is the checkpoint of the paper, nor that every detail of the publisher's evaluation is reproduced.
- *not reproduced*: the difference is larger than the band by more than 2%. Among the causes not excluded: another checkpoint behind the table (the publisher's README says the reported results come from a checkpoint saved before the end of training), another evaluation setting, or an error on either side.
- *inconclusive*: between the two, or dependent on the precision.

## Fixed before the pilot

`config.json` (all constants), `rule.py`, `run.py`, this text, the rows and the checkpoint. The pilot is the first computation of any value on the validation rows for this comparison (CPU checks on a handful of rows of the first group of documents were made while preparing it, at other seeds, and do not enter the rule).

## Fixed by the pilot

`num_time_samples`, `predicted`, `publisher_relative_standard_error`, `bands`, `pair_chunks`, `chunks` and the code digest, all in `registration.json`.

## Differences from the publisher's evaluation

- Arithmetic: DLMKit's score entropy in float64, the publisher's in float32 (on identical inputs the two agree to about `3e-6` relative per row).
- Attention: SDPA in DLMKit, flash-attn in the publisher's code. The time-embedding MLP runs in bfloat16 under DLMKit's autocast and in float32 in the publisher's code.
- Time draws: `K` stratified draws per row (DLMKit) against one draw per row stratified over a batch of 8 shuffled rows (publisher). Both are unbiased for the same quantity; only the Monte Carlo error differs.
- Checkpoint: the publisher evaluates a Lightning checkpoint with its EMA weights; the Hub file is used here.
- Batching: the publisher's last batch and any rows it drops are not established.
