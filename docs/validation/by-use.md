# Validation by use

**Which model the results are about.** The runs on this page were made with the `DiffusionLanguageModel` of the release or commit they name, a class that has since been removed. They were not repeated with the models under the publishers' names; what was compared with those is in [What the tests compare](models-and-methods.md).

Each comparison below had its target, its tolerance or band and its criterion written down and committed before its main runs; for the QLoRA comparison, this was after an exploratory timing and reload probe, which informed the step count and the zero tolerance of the reload check. The bands and verdicts were not changed after the results. Notes added after registration are marked as such. Every run used one GPU locally, not CI, and one training seed per configuration unless stated. The runs used code from before the renames of 0.1.2 (all or part of them) and have not been repeated since.

## MDLM on text8, both training paths

The configuration is the text8 MDLM validation configuration of the earlier internal implementation described in [Agreement with recorded reference outputs](reference-outputs.md) (a 38.9M-parameter Transformer, 8,000 steps, EMA 0.999, `bf16-mixed`). With that same configuration, the model was trained from scratch on one NVIDIA RTX 6000 Ada Generation GPU, through `DiffusionLanguageModule` and through `Trainer` with `EMATrainerCallback`, and compared with the value recorded for the earlier runs of that configuration (1.86707). The compared value is the validation `diffusion_loss_bits` of the EMA weights, averaged over five validation seeds: the average over `t` in `[1e-3, 1]` of MDLM's integrand, which is not a NELBO (no likelihood bound is computed for this schedule).

| Run | Value | Earlier runs | Tolerance | Verdict |
|---|---|---|---|---|
| Lightning module | 1.86964 | 1.86707 | ±0.03 | Within |
| `Trainer` | 1.87227 | 1.86707 | ±0.03 | Within |

- With one seed per path, whether the differences lie within seed-to-seed variation cannot be said from these runs.
- A run resumed from a mid-epoch checkpoint reached the uninterrupted run's training and EMA weights bit for bit (deterministic algorithms). After the experiment was moved to `dlmkit.data.ShuffledBatches` and to the frameworks' logging, only this resume check was run again, with the code of commit `bb7d6c3` (clean working tree; Python 3.11.17, torch 2.15.0+cu132, transformers 5.26.0, Lightning 2.6.6; one NVIDIA RTX 6000 Ada Generation GPU, `bf16-mixed`, deterministic algorithms): 400 steps, resumed from the checkpoint of step 200, in the middle of the first epoch (1,373 batches of 256 sequences per epoch). The resumed run again reached the uninterrupted run's training and EMA weights bit for bit (equal SHA-256). This is one run on one GPU; the 8,000-step runs and the other comparisons were not run again with the moved code. After 1,000 steps, the `bf16-true` validation value was within 0.018 of `32-true` (one seed each; the registered limit was 0.15).
- Deviation from the registered rule: the rule asks for every training loss to be finite, but per-step losses were not recorded; finiteness was checked only at the recorded values (the training loss every 50 steps and every validation).

Scripts (no longer in the tree): the 8,000-step runs and the other comparisons were recorded at commit `aab9cbf` ([`experiments/validation_training/`](https://github.com/nishide-dev/dlmkit/tree/aab9cbf6b1ad3e218aeb2cc8db79ed59d4952fb0/experiments/validation_training)), the repeated resume check at `bb7d6c3` ([scripts](https://github.com/nishide-dev/dlmkit/tree/bb7d6c34d767e56a6714c5a89d299b2bd6677165/experiments/validation_training)). Protocol and results: [validation-training.md](https://github.com/nishide-dev/dlmkit/blob/v0.1.2/docs/results/validation-training.md) at `v0.1.2`.

## Sudoku-Extreme against published numbers

A 28.6M masked diffusion model (MDLM's DDiT) was trained from scratch on 1,000 difficulty-balanced Sudoku-Extreme puzzles (40,000 steps, three seeds, `bf16-mixed`, one NVIDIA RTX 6000 Ada Generation GPU per run) and compared with the solve rates that Helbling et al. (2026) report for MDLM and for the adaptive MDLM of Kim et al. (2025). The verdict is on the mean of the three seeds over the same 1,000 test puzzles.

| Sampling | Published | Band | Seeds 0 / 1 / 2 | Mean | Verdict |
|---|---|---|---|---|---|
| Vanilla ancestral (MDLM) | 3.9 % | 1.9-5.9 % | 2.6 / 2.4 / 2.8 % | 2.60 % | Inside |
| Confidence unmasking (adaptive MDLM) | 19.1 % | 15.1-23.1 % | 15.3 / 15.0 / 14.5 % | 14.93 % | **Outside**, 0.17 points below |

- Confidence unmasking is above vanilla sampling on every seed. Seed 0 was inside its band, seeds 1 and 2 below it; the verdict is on the mean, as registered.
- The puzzles solved are almost all in the easiest rating bucket. Two candidate causes have a measurable size, and neither can be decided from what the source publishes: how the test subset is composed (reweighting the per-bucket rates to the composition of the whole test split, a calculation made after the results and not used for the verdict, gives 16.85 %) and the training length (validation solves were still rising at the last checkpoints).
- Noted after registration: the band's justification assumed that the three seeds' evaluations are independent, which they are not (they share the same 1,000 puzzles), so its "below 1 % chance of falling outside" is not shown for this evaluation. The seed 1 training took 69.7 minutes, over the one-hour limit per run (seeds 0 and 2 were within it).

Scripts: `experiments/sudoku_validation/`. Protocol and results: [sudoku-validation.md](https://github.com/nishide-dev/dlmkit/blob/v0.1.2/docs/results/sudoku-validation.md) at `v0.1.2`.

## QLoRA fine-tuning of LLaDA-8B-Instruct

A 4-bit NF4 base with LoRA of rank 16 on the seven linear layers was trained for 2,984 steps on 4 x 4 Sudoku training pairs whose puzzle strings exclude every test puzzle (50 minutes on one NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition GPU, one training seed). It was evaluated on the 256 test puzzles of the d1 convention, with the recorded zero-shot settings, on the same hardware.

| Model | Cell accuracy | Puzzles fully solved |
|---|---|---|
| Zero-shot, 4-bit base | 7.42 % | 0 of 256 |
| Fine-tuned (4-bit base and adapter) | 93.26 % | 217 of 256 |

- The registered criterion, an increase larger than three paired standard errors (4.27 points), was met.
- The adapter saved and loaded back in another process into a freshly loaded quantised base reproduced the logits bit for bit and every generated token (all four checkpoints in the selection run, and the selected one in the test run). All 2,984 recorded training losses were finite.
- **What it shows.** A 4 x 4 Sudoku has only 288 solution boards; the training examples hold all of them, and every test puzzle's board occurs as a training solution. Success on this task may reflect memorising recurring solution boards rather than solving Sudoku in general: the result shows that the fine-tuning path works at real size (4-bit base, LoRA training, adapter save and reload, evaluation), not reasoning ability.
- Noted after registration: the LoRA initialisation was not seeded in the recorded runs, so the adapter's initial values cannot be reproduced from the recorded seed (the script was changed afterwards to seed it); the runs after the timing probe used Python 3.12.7 instead of the registered 3.11.17, with the same torch, transformers, bitsandbytes, peft and CUDA versions.

Scripts (no longer in the tree): [`experiments/llada_qlora/`](https://github.com/nishide-dev/dlmkit/tree/v0.1.2/experiments/llada_qlora) as of `v0.1.2`; the comparison was registered at commit `3e678cb`, and the commit the runs were made at is not recorded. Protocol and results: [llada-qlora.md](https://github.com/nishide-dev/dlmkit/blob/v0.1.2/docs/results/llada-qlora.md) at `v0.1.2`.

## The prompted tasks against d1

- **Scoring.** DLMKit's 4 x 4 Sudoku and Countdown scorers, applied to the LLaDA-8B-Instruct generations that d1 (Zhao et al., 2025) published (256 per task and length), give the six aggregate scores of d1's Table 1 after rounding to one decimal: Sudoku 11.7 / 6.7 / 5.5 and Countdown 20.7 / 19.5 / 16.0 at lengths 128 / 256 / 512. This is agreement of the aggregates only; whether DLMKit judges each answer as d1's scorer does was not compared. The Countdown checker's safety bounds, added later, change none of the verdicts on the 768 published Countdown answers.
- **Generation.** The LLaDA-8B-Instruct port with `LLaDASampler` in d1's settings (half as many steps as positions, blocks of 32, temperature 0, d1's 256 problems; bfloat16 on one RTX 6000 Ada GPU) falls within the margin of ±3.0 points fixed before the runs:

| Task | Length 128 | Length 256 | Length 512 |
|---|---|---|---|
| 4 x 4 Sudoku, DLMKit (d1) | 10.45 % (11.7) | 6.49 % (6.7) | 6.15 % (5.5) |
| Countdown, DLMKit (d1) | 21.09 % (20.7) | 21.09 % (19.5) | Not run (16.0) |

Falling within the margin does not show that there is no difference: the settings differ from d1's (attention to padding, the precision of the confidence softmax, the batch size), each value is from one run on 256 problems, and the tokens were not compared with d1's.

Script: `experiments/model_comparison.py`, which keeps only the plans of this comparison; the commit the runs were made at is not recorded. The [script as of `v0.1.2`](https://github.com/nishide-dev/dlmkit/blob/v0.1.2/experiments/model_comparison.py) also has the plans of the runs under [Other recorded runs](#other-recorded-runs). Criteria and results, including the runs below: [model-comparison.md](https://github.com/nishide-dev/dlmkit/blob/v0.1.2/docs/results/model-comparison.md) at `v0.1.2`.

## FLUNG against MDLM on OpenWebText

FLUNG (`flung_config` with unit-norm initial rows and its time distribution at the decodability boundary, sampled by `FLUNGSampler`) and MDLM (`mdlm_config`, sampled by `MaskedAncestralSampler`) were trained in the same way on the same OpenWebText rows (GPT-2 tokenizer, rows of 256 ids, DDiT of 12 layers of width 768, batch 256, 17,000 steps, one seed each) and compared by the GPT-2 Large generative perplexity and the unigram entropy of 1,000 unconditional samples per arm, with 95% bootstrap intervals and verdicts registered before the first training run. The registration and the rule are in `experiments/flung_mdlm_owt/` (`README.md`, `config.json`, `rule.py`; not part of the package); the script is no longer in the tree and is [`run.py` at commit `6d50f8a`](https://github.com/nishide-dev/dlmkit/blob/6d50f8ae2b58fabd4bee1991791b076f3d0d4bd3/experiments/flung_mdlm_owt/run.py), the commit the run was recorded at. This compares the two methods as DLMKit composes them at one small size; it is not a reproduction of the FLUNG paper, whose small-scale setup differs in tokenizer, data, length, network details, sampler and evaluation.

**Results.** One run of each arm at commit `6d50f8a`, on an NVIDIA RTX 6000 Ada Generation GPU per arm (the model the training records hold), with Python 3.11.17, torch 2.15.0, transformers 5.26.0 and DLMKit at 0.3.0 plus later development code; the rows were written at commit `a978556` with uncommitted changes in the experiment's guarded paths. Made again after the run with the same command at `6d50f8a` from a clean tree, the rows have the same counts and the same SHA-256 for the training rows and for the reference rows, so the arms trained on the rows the registered procedure produces at the run's commit; this rests on the cached snapshot of the data and says nothing about the training or the scoring.

| Quantity | FLUNG | MDLM | FLUNG / MDLM or FLUNG − MDLM | 95% interval | Band | Verdict |
|---|---|---|---|---|---|---|
| Generative perplexity (GPT-2 Large) | 283.70 | 264.73 | ratio 1.0716 | [0.9079, 1.2638] | [1/1.1, 1.1] | `inconclusive` |
| Unigram entropy (nats) | 3.559 | 4.810 | difference −1.251 | [−1.340, −1.162] | [−0.05, 0.05] | `flung_lower` |

The registered reading of this pair is "no reading: generative perplexity inconclusive, entropy flung_lower". The 1,000 held-out reference rows, scored the same way and described without a verdict, have a generative perplexity of 19.04 and an entropy of 4.700. The judgement is committed in `experiments/flung_mdlm_owt/results/` with `records-manifest.json`; the other records are kept outside the repository.

**What this shows.** Under the registered rule, FLUNG's samples have the lower unigram entropy, and the generative perplexities are not shown either to differ beyond the band or to lie within it. The rule gives no reading of which samples are better, and none is made here.

**Outside the registered rule.** FLUNG's entropy is 1.141 nats below the reference rows' and MDLM's 0.110 above it. An unregistered look at the samples after the judgement counted on average 103.9 distinct ids per FLUNG sample of 256, 168.0 per MDLM sample and 153.1 per reference row; details are in the experiment's `README.md` ("Result of the registered run").

Not verified for this comparison:

- Other seeds, data orders, model sizes and training lengths: one run per arm, 17,000 steps, set by the training budget rather than by convergence.
- The effect of the sampler choices, which the comparison includes: FLUNG's 128 network calls ending in the argmax of the last prediction, and MDLM's 129 calls with float64 draws and a final argmax of the positions still masked.
- Any number of the FLUNG paper: nothing here reproduces or contradicts it.

## Other recorded runs

These record values under fixed settings and are not compared with published values.

- HumanEval single-line infilling with the reference line's length given (207 of the 1,033 examples, 32 steps, temperature 0): exact match 0.6812 for both LLaDA-8B-Instruct and Dream-v0-Instruct-7B (the results differ on 26 examples). This is not the pass rate that papers report.
- LLaDA-8B-Instruct on 4 x 4 Sudoku at length 128 with 16, 32 and 64 steps: cell accuracy 10.55 %, 10.84 % and 10.45 %.
- Unconditional samples of length 1,024 from each preset's default sampler, scored by GPT-2 Large (generative perplexity, unigram entropy in nats): mdlm-owt 109.02 and 5.611 (128 samples), sedd-small 61.21 and 5.437 (32), sedd-noeos-owt 65.23 and 5.441 (32), ELF-B 25.51 and 5.133 (64). One seed and few samples: not precise enough to compare the models.
