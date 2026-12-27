# FLUNG against MDLM on OpenWebText

Status: registered, then run once and judged; the result is in [Result of the registered run](#result-of-the-registered-run), added after the run. The script the commands below name, `run.py`, and its test are no longer in the tree: they are those of commit `6d50f8a` ([`run.py`](https://github.com/nishide-dev/dlmkit/blob/6d50f8ae2b58fabd4bee1991791b076f3d0d4bd3/experiments/flung_mdlm_owt/run.py)). Apart from this status line, that section and the notes that the script was removed (in [Commands](#commands)), this file is the registration as committed at `6d50f8a`, the commit the run trained, sampled, scored and judged at. This file, `config.json` and `rule.py` are the registration. They were committed before the timing probe and before any training run. After the probe, two values were set, both before any training run: the budget, `training.budget_hours` = 8, and the step count, `training.max_steps` = 17,000. The batch, the rule, the arms and every other setting are unchanged. Nothing changes once a training run has started.

## What this is and what it is not

Two models are trained in the same way on the same OpenWebText rows: FLUNG (Abdessaied et al., 2026, "Towards Training Your Language Flow Model from Scratch", arXiv:2612.06003v1) and MDLM (Sahoo et al., 2024, arXiv:2406.07524). Both are built from DLMKit's presets. The comparison uses the GPT-2 Large generative perplexity and the unigram entropy of unconditional samples.

This is a comparison of the two methods as DLMKit composes them, at one small size, with one seed each. It is not a reproduction of the FLUNG paper. Its small-scale experiments differ from this one as follows:

| | The paper's small-scale experiments | This comparison |
|---|---|---|
| Tokenizer, vocabulary | Qwen3, `V` = 151,936 | GPT-2, `V` = 50,257 (MDLM adds a mask id, 50,258) |
| Data | FineWeb-Edu, 10.5B tokens | OpenWebText (the pinned snapshot), as many tokens as `max_steps` steps of 256 rows of 256 tokens read |
| Sequence length | 2048 | 256 |
| Network | DiT, 12 layers of width 768, `d_e` = 768, "about 360M" parameters (whether the embedding and the head are counted is not stated) | DLMKit's DDiT, 12 layers of width 768, `embedding_dim` 768; 12 heads, conditioning width 128 and dropout 0.1 are DLMKit's choices |
| Time distribution | logit-normal mixture, `µ = µ_ref + ln(c/√d_e)` with `µ_ref` not given | the same mixture, its body at the decodability boundary `logit(t*)` for `c` = 1.2, `V` = 50,257, `D` = 768 (−1.3695) |
| Initial table | rows uniform on the unit sphere | the same (`unit_norm_init=True`) |
| Sampler | 64-step Euler ODE on quantiles of the training time distribution, temperature 1.0, top-p 0.9 | `FLUNGSampler`, the stochastic sampler, 128 steps on a linear grid, `γ = 5`, temperature 1, top-p 1 (the ODE sampler is not implemented) |
| Evaluation | MAUVE on 2,000 samples, generative perplexity as a fallback | GPT-2 Large generative perplexity and unigram entropy on 1,000 samples per arm |
| Training | EMA 0.999, AdamW (0.9, 0.95), weight decay 0.1, clip 1.0, learning rate 3e-4 warmup-stable-decay | the same values; the warmup and decay fractions are DLMKit's |

So a result here says how the two trained models compare under these settings. It does not say whether DLMKit's FLUNG matches the paper's numbers.

## Arms

Both arms use the same data rows, the same order of batches, batch size, optimiser, schedule, number of steps, moving average, precision and training seed. They also use the same backbone size: `DDiTConfig` with 12 layers, width 768, 12 heads, conditioning width 128 and dropout 0.1.

- **FLUNG**: `flung_config(vocab_size=50257, embedding_dim=768, row_norm=1.2, unit_norm_init=True)`. The preset's objective is `GaussianCrossEntropyObjective(0.5, LogitNormalMixtureTimeSampler(logit(t*)))`. Its network reads continuous states, with self-conditioning and time conditioning.
- **MDLM**: `mdlm_config(vocab_size=50258)`, with the last id as the mask. It uses the MDLM objective and the preset's DDiT, which has no time conditioning, as MDLM trains it.

The two networks differ where the methods need them to. FLUNG has an input projection from the embedding space, a self-conditioning projection and time conditioning. MDLM reads token ids. Both have a head over their vocabulary.

## Data

- **Source.** The pinned `Skylion007/openwebtext` snapshot, read from the Hugging Face cache.
- **Training rows.** The first 1,000,000 documents of the training split, in the split's order. Each document is encoded with the pinned GPT-2 tokenizer without special tokens and followed by `<|endoftext|>`. The documents are joined into one stream and cut into rows of 256 ids; the remainder is dropped.
- **Memory.** The documents are read one shard at a time and encoded in batches of 1,000; each batch is converted to int32 at once, so the peak memory is about twice the rows' int32 size (about 4 bytes per token) rather than that of the documents as Python strings and integers.
- **Batches.** `dlmkit.data.ShuffledBatches` with the training seed reads the batches, epoch after epoch. The training record gives the number of epochs started.
- **Reference rows.** The last 100,000 documents are never trained on. They are cut in the same way, and 1,000 rows are drawn from them with seed 31. These rows are scored like the samples, as a description of real text under the same scorer and length. They carry no verdict.

## Training

| Setting | Value |
|---|---|
| Steps | 17,000 (`max_steps`, fixed from the timing probe before any training run; see below) |
| Batch | 256 rows of 256 tokens, in 4 micro-batches of 64 (one optimiser step per batch) |
| Optimiser | AdamW, learning rate 3e-4, betas (0.9, 0.95), eps 1e-8, weight decay 0.1 on matrices (the embedding included), none on vectors |
| Schedule | warmup-stable-decay: linear warmup over 2% of the steps, constant, linear decay to 0 over the last 20% |
| Gradient clipping | 1.0 |
| Moving average | 0.999, sampled from |
| Precision | float32 parameters and optimiser, forward pass and loss under bfloat16 autocast, TF32 off |
| Seeds | training seed 0; each step's draws come from generators seeded with `derive_seed("train", 0, step, micro_batch)`, and dropout from `derive_seed("dropout", 0, step)` |
| Checkpoints | every 1,000 steps |

**The step count.** `training.max_steps` was `null` when this registration was first committed, and `train` refuses to start until it is a positive integer. The timing probe (`probe`) times 30 training steps of each arm after 5 warm-up steps, on one GPU, on random ids; a timed step is the optimiser step over the four micro-batches and the update of the moving average. It does not time reading the rows, logging or checkpoints. For those and for the variation of the step time, a margin of 20% of the budget is kept (`training.probe_margin` = 0.2, a chosen fraction, not derived). The probe suggests the number of steps the slower arm trains in 80% of the budget at its mean step time, rounded down to a multiple of 1,000, and suggests nothing (it stops) if that is zero. Both arms then train that same number of steps.

**The budget.** The budget is `training.budget_hours` = 8 GPU-hours of training per arm, each arm on one device; the two arms may train in parallel on two devices. Sampling and scoring are outside it. The probe also times one sampling chunk of each arm; it does not time scoring. The registration first named one GPU-hour. The step count that fitted it was judged too few for the comparison, so the budget was raised to eight hours after the probe and before any training run. Only the budget and the step count changed. The step count is the probe's suggestion for eight hours, 17,000, written into `config.json` and committed before the first training run. The probe's timings are kept with the experiment's records, not in this repository.

## Sampling

1,000 samples of 256 tokens per arm, in chunks of 50. Each chunk is drawn with a generator seeded with `derive_seed("sample", 20268100, arm, chunk)` from the moving average of the weights, in float32.

- **FLUNG**: `FLUNGSampler(LinearTimeGrid(128, t_end=0.01), gamma=5.0, temperature=1.0, top_p=1.0)`.
- **MDLM**: `MaskedAncestralSampler(LinearTimeGrid(128, t_end=1e-5), sampling_dtype="float64", final_step="argmax")`, with no nucleus.

**What each sampler does.** Neither arm applies a temperature or a nucleus. Neither output is an unmodified draw from a distribution over sequences, and the two end differently:

- **FLUNG.** 128 network calls per sample. Each step backtracks the state with `γ = 5` before calling the network, so the calls are at the backtracked times, from 1 down to about 0.056 for the last step (which starts at 0.0177 on the grid from 1 to 0.01). The tokens are the argmax, at every position, of the last call's prediction. Temperature 1 and top-p 1 make the expected embedding that each step moves towards the one under the prediction itself, the estimate the objective trains the self-conditioning input with.
- **MDLM.** 129 network calls per sample: one at each of the 128 grid times from 1 down to about 0.0078, and one at `t_end` = 1e-5. Each grid step unmasks positions and draws their tokens from the prediction. After the last step, the positions still masked take the argmax of the prediction at `t_end` (`final_step="argmax"`). The probability that a position is still masked at `t_end` is about 1e-5 under the preset's schedule, so this affects about 0.003 positions per sample on average.

So the comparison includes these sampler choices: the end times, the number of network calls (128 against 129), and how each method turns its last prediction into tokens. It does not separate them from the trained models.

**Why these values.**

- **128 steps in both arms.** The paper's default for its generative evaluations is 128 steps per block on a linear grid (its Appendix D and Table 6); MDLM takes the same number so that the grids match.
- **FLUNG `γ = 5` and `t_end` = 0.01.** `γ = 5` is the paper's value for its stochastic sampler in the same appendix. 0.01 is the end of the default grid of the publisher's released inference code. Both are the defaults of `flung_config`. The paper's temperature 0.3 and top-p 0.9 are not used (see the last item).
- **MDLM `t_end` = 1e-5 and `final_step="argmax"`.** These are the defaults of `mdlm_config`'s sampler, taken from MDLM's reference sampling. The preset's default has 1,000 steps; 128 are used here to match FLUNG.
- **MDLM `sampling_dtype="float64"`.** This is not the preset's default, which draws with `torch.multinomial` on float32 probabilities. It is a choice made here so that the categorical draws are not limited by float32 precision. Zheng et al. (2024, "Masked Diffusion Models are Secretly Time-Agnostic Masked Models and Exploit Inaccurate Categorical Sampling") report that this limitation lowers MDLM's generative perplexity together with its token diversity.
- **No temperature and no nucleus.** A temperature or a nucleus lowers the generative perplexity and the entropy. Each arm would apply it to a different quantity: the estimate's distribution in FLUNG, the token draws in MDLM. So the same value would not mean the same thing in both arms. The paper's small-scale setting, top-p 0.9, belongs to its ODE sampler, which is not implemented here.

These settings are fixed now. No other setting is tried on the scored samples or on samples of the trained models.

## Scoring

The scorer is the pinned GPT-2 Large (`dlmkit.evaluation.GPT2_LARGE`), through `UnconditionalGeneration`:

- **Decoding.** Each sample is decoded with the scorer's GPT-2 tokenizer (`decode(ids, skip_special_tokens=False)`) and re-tokenised.
- **Perplexity targets.** The perplexity counts targets up to and including the first `<|endoftext|>` (`eos_targets="first"`). Texts longer than 1,024 scorer ids are cut, and the counts of dropped ids are recorded.
- **Entropy.** Each sample's unigram entropy is that of its 256 generated ids, in nats.

## The rule

The values are computed per arm (`rule.py`):

- the generative perplexity `G = exp(Σ nll / Σ scored tokens)` over the arm's samples (token-weighted);
- the entropy `H`, the mean over samples of each sample's unigram entropy.

The compared quantities are the ratio `G_FLUNG / G_MDLM` and the difference `H_FLUNG − H_MDLM`. Their 95% intervals are percentile bootstrap intervals over 10,000 resamples (seed 20268200). Each resample draws every arm's 1,000 samples with replacement, independently: FLUNG first, then MDLM, from one generator.

Verdicts, with `b` = 0.1 for the ratio and `e` = 0.05 nats for the entropy. Both bands are chosen in advance by convention: they are not derived from any measurement, published number or run, and no run will change them.

| Quantity | Verdict | Condition on the 95% interval |
|---|---|---|
| ratio | `flung_lower` | entirely below `1/(1 + b)` |
| ratio | `mdlm_lower` | entirely above `1 + b` |
| ratio | `comparable` | inside `[1/(1 + b), 1 + b]` |
| ratio | `inconclusive` | otherwise |
| entropy | `flung_higher` | entirely above `e` |
| entropy | `flung_lower` | entirely below `−e` |
| entropy | `comparable` | inside `[−e, e]` |
| entropy | `inconclusive` | otherwise |

How each pair of verdicts is reported:

| Ratio | Entropy | Reported as |
|---|---|---|
| `flung_lower` | `comparable` | FLUNG has the lower generative perplexity at a comparable entropy |
| `flung_lower` | `flung_higher` | FLUNG has the lower generative perplexity and the higher entropy |
| `flung_lower` | `flung_lower` | FLUNG has the lower generative perplexity but also the lower entropy: not read as better samples |
| `mdlm_lower` | `comparable` | MDLM has the lower generative perplexity at a comparable entropy |
| `mdlm_lower` | `flung_lower` | MDLM has the lower generative perplexity and the higher entropy |
| `mdlm_lower` | `flung_higher` | MDLM has the lower generative perplexity but also the lower entropy: not read as better samples |
| `comparable` | `comparable` | comparable in generative perplexity and entropy |
| any other pair | | the two verdicts, with no reading |

The judgement also gives each arm's values, the reference rows' values (descriptive), and the dropped scorer ids. It is written once.

## Limits, stated before the run

- **One training seed per arm.** The intervals cover the sampling of 1,000 samples from each trained model. They do not cover the variation between training runs or data orders, so a verdict is about these two trained models.
- **Scale.** One small size and one training budget. The step count is set by the slower arm's speed, not by convergence.
- **The metrics.** The generative perplexity under GPT-2 Large favours text GPT-2 Large finds likely, and it can be lowered by repetitive samples. The entropy verdict is there to show this. Samples of 256 tokens make both values differ from those of the published 1,024-token evaluations. No MAUVE is computed.
- **Different networks.** The two networks share the backbone size, not every module (see Arms).

## Commands

These are the registered commands, for the script as of commit `6d50f8a` ([`run.py`](https://github.com/nishide-dev/dlmkit/blob/6d50f8ae2b58fabd4bee1991791b076f3d0d4bd3/experiments/flung_mdlm_owt/run.py)). The script was removed afterwards, so they do not run in the current tree; whether they still run at that commit was not checked. This section describes the script of that commit.

They were given for the repository root. The device comes only from the environment: the GPU commands use the one device that `CUDA_VISIBLE_DEVICES` exposes. `data` reads the parquet shards with pyarrow, which comes with the extra `datasets`, so its command installs that extra; the other commands need no extra.

```bash
RUN="uv run --locked python experiments/flung_mdlm_owt/run.py"
RUN_DATA="uv run --locked --extra datasets python experiments/flung_mdlm_owt/run.py"
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 $RUN smoke       # the whole pipeline, tiny, CPU
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 $RUN_DATA data   # the rows, CPU
CUDA_VISIBLE_DEVICES=<gpu> HF_HUB_OFFLINE=1 $RUN probe    # timings and the suggested max_steps
# done once, before any training run: training.max_steps = 17000 set from the probe and committed
CUDA_VISIBLE_DEVICES=<gpu> HF_HUB_OFFLINE=1 $RUN train --arm flung
CUDA_VISIBLE_DEVICES=<gpu> HF_HUB_OFFLINE=1 $RUN train --arm mdlm
CUDA_VISIBLE_DEVICES=<gpu> HF_HUB_OFFLINE=1 $RUN sample --arm flung
CUDA_VISIBLE_DEVICES=<gpu> HF_HUB_OFFLINE=1 $RUN sample --arm mdlm
CUDA_VISIBLE_DEVICES=<gpu> HF_HUB_OFFLINE=1 $RUN score
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 $RUN judge
```

**Resuming and failing.**

- `train` saves a checkpoint (model, optimiser, moving average and the position in the batches) every 1,000 steps and at the end. Run again, it continues from the checkpoint. It stops on a loss or a gradient norm that is not finite, before that step changes the weights and without writing a checkpoint.
- Resumption: on the CPU, a run interrupted and continued from its checkpoint gives the same weights, bit for bit, as an uninterrupted one (a test checked it on a tiny model; [the test](https://github.com/nishide-dev/dlmkit/blob/6d50f8ae2b58fabd4bee1991791b076f3d0d4bd3/tests/test_flung_mdlm_owt_run.py) existed at commit `6d50f8a` and was removed with the script). On a GPU this is not established: deterministic algorithms are not enforced, and it was not tested.
- `sample` and `score` write one record per chunk and skip chunks already written, so a failed command is simply run again.
- Every output records what it was made from, and is reused only if that matches:
  - the rows hold the hash of the data configuration;
  - the checkpoint and the finished arm (`train.json`) hold a hash of the rows, the data configuration, the arm's model and the training settings, and `train.json` also holds the hash of the saved model (every file in `final/`: the weights and the configuration); `sample`, `score` and `judge` recompute the first hash from the current rows record and configuration and check both;
  - each sample chunk holds a hash of that model and the sampling settings;
  - each score chunk holds a hash of the ids it scored and the scoring settings.
- Nothing is regenerated silently. A command that finds an output made from something else stops and names the output to remove.
- Every record is written to a temporary file and renamed, except `log.jsonl`, to which `train` appends a line every 100 steps. When `train` continues from a checkpoint, it first cuts the log back to the lines up to the checkpoint's step and drops a cut-off last line, so the log has one line per logged step.
- Each record also holds the commit it was made at, and `judge` copies the commits of the data, training, sampling and scoring records into the judgement. They are reported, not compared: an output made at another commit is not refused.
- `train` refuses to start while `src`, this directory or `uv.lock` differ from the commit.
- `judge` refuses to overwrite its judgement.

**Outputs.** Everything goes under the git-ignored `outputs/flung_mdlm_owt/`:

- `data/`
- `probe/`
- `<arm>/checkpoint.pt`, `<arm>/log.jsonl`, `<arm>/final/` and `<arm>/train.json`
- `<arm>/samples/chunk-<i>.pt`
- `<arm>/scores/chunk-<i>.json` and `reference/scores/chunk-<i>.json`
- `judgement.json`

The records hold the library versions and the GPU model. Only the probe's records hold timings.

## Result of the registered run

Added after the run; nothing above it changed.

**The run.** The rows were written once, at commit `a978556`, with uncommitted changes under the guarded paths (the data record says so); its hash of the data settings is the registration's, which `sample`, `score` and `judge` check. After the run, the rows were made again with `data` at commit `6d50f8a` from a clean tree. That rows record equals the run's in every field but the commit: the same 4,412,774 training rows and 441,217 held-out rows, and the same SHA-256 for the training rows and for the reference rows. So the rows the arms trained on, and the reference rows that were scored, are those the registered procedure produces at the run's commit. This rests on the pinned snapshot as the Hugging Face cache held it, which was not checked against the Hub again; it says nothing about the training, the sampling or the scoring. Both arms were then trained, sampled, scored and judged once at commit `6d50f8a` on a clean tree (every record names that commit). Each arm trained 17,000 steps on the 4,412,774 training rows, reading 4,352,000 of them, in its first epoch. The training records name an NVIDIA RTX 6000 Ada Generation GPU, Python 3.11.17, torch 2.15.0, transformers 5.26.0, tokenizers 0.23.3 and DLMKit at 0.3.0 plus later development code. The scorer counted 250,459 scored ids over FLUNG's 1,000 samples, 254,391 over MDLM's and 254,979 over the 1,000 reference rows, and dropped no id in either arm. The judgement is committed in `results/judgement.json`. The run's other records were never committed to this repository; `results/records-manifest.json` lists them with their SHA-256 and sizes (`experiments/README.md`, "Records kept outside the repository").

**The registered verdicts.**

| Quantity | FLUNG | MDLM | FLUNG / MDLM or FLUNG − MDLM | 95% interval | Band | Verdict |
|---|---|---|---|---|---|---|
| Generative perplexity (GPT-2 Large) | 283.70 | 264.73 | ratio 1.0716 | [0.9079, 1.2638] | [1/1.1, 1.1] | `inconclusive` |
| Unigram entropy (nats) | 3.559 | 4.810 | difference −1.251 | [−1.340, −1.162] | [−0.05, 0.05] | `flung_lower` |

The registered reading of this pair is "no reading: generative perplexity inconclusive, entropy flung_lower". Under the rule, the generative perplexities of the two arms are neither shown to differ beyond the band nor shown to lie within it, and FLUNG's samples have the lower unigram entropy. The rule gives no reading of which samples are better, and none is made here.

**The reference rows (descriptive, as registered).** The 1,000 held-out OpenWebText rows, scored the same way: generative perplexity 19.04, unigram entropy 4.700.

**Observations outside the registered rule.** These are not part of the rule and carry no verdict:

- FLUNG's mean unigram entropy (3.559) is 1.141 nats below the reference rows' (4.700); MDLM's (4.810) is 0.110 above it. Both arms' generative perplexities are more than ten times the reference rows'.
- An unregistered look at the samples, made after the judgement (its script and output are with the records, under `unregistered/`): a FLUNG sample has on average 103.9 distinct ids of its 256, an MDLM sample 168.0 and a reference row 153.1. The most frequent id in FLUNG's samples is " Services" (16,581 of 256,000 ids); in MDLM's and the reference rows', the most frequent ids are " the", ",", "." and the newline. The two decoded FLUNG samples looked at read as a list of numbers and a list of title-like words; the two MDLM samples read as English sentences without a coherent topic. Two samples per arm describe nothing beyond themselves.

**Limits.** One training seed per arm, so the verdicts concern these two trained models. 17,000 steps at one small size, set by the training budget, not by convergence. The comparison includes the sampler choices of the registration (FLUNG: 128 network calls ending in the argmax of the last prediction; MDLM: 129 calls, float64 draws and a final argmax of the positions still masked), which are not separated from the training. It is not the paper's setup: tokenizer, data, sequence length, network details, sampler and evaluation differ (see the table at the top), so nothing here reproduces or contradicts the paper's results.
