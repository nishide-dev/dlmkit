# Experiments

The place for validation training and comparisons of methods. What is here is not part of the package, and it uses DLMKit as a user of the public API.

What goes here:

- Validation training: short training configurations and scripts that check that an implemented method trains as expected under conditions close to the paper's.
- Comparisons: comparisons made by a procedure in which the targets, the metrics and the decision rules are written down before the run.
- Records are written by default to `outputs/`, which git does not track. The user-facing summary is written to `docs/validation.md`; every number written there is taken from the run's result files, and what was not verified is written as "not verified". The detailed records (preregistrations, run records, details of the environment) are kept in the maintainers' records, not in the repository.

What does not go here:

- Library features. Anything that several experiments use goes into `src/dlmkit/`.
- Datasets and weights themselves. They are referred to by Hub id and revision. `data/` and `outputs/` are not tracked by git.

## What is here

| Script | Contents | Default destination of the records |
|---|---|---|
| `elf_bf16_unembedding.py` | The effect that computing ELF's projections and heads in bf16 has on the tokens the unembedding selects (a small random model, and the published ELF-B weights if they are available locally) | Standard output (JSON) |
| `validation_training/` | MDLM validation training on text8. The configuration is `config.json`, the training is `train_lightning.py` (the Lightning module) and `train_trainer.py` (`Trainer`), and the summary and verdict are `summarize.py`. The data is the Hub's `ardMLX/text8`, referred to by revision; after checking that its SHA-256 is the same as the original text8's, it is cut with `dlmkit.data.text8_sequences`. Run by hand on one GPU (the commands are in "Commands for the text8 validation training" below) | `outputs/validation_training/` (a `record.json` per run, and the summary `validation-training.json`) |
| `bd3lm_table4/` (`config.json`, `run.py`) | The perplexities of the published BD3-LM OWT checkpoints from the block-diffusion NELBO truncated at `t_min = 1e-3` (`masked_diffusion_nelbo`; not an upper bound with `t_min > 0`) on a subset of the OpenWebText validation split, compared with Table 4 of Arriola et al. (2025) by thresholds fixed in `config.json`. Five commands: building the validation rows, a pilot that sizes the subset, the size, the evaluation (one GPU), and a summary; `--full-split` evaluates every row, kept apart from the fixed-subset comparison (its own records, no verdict); the summary shows the subset's first 8,192 rows as a descriptive table without verdicts. The weights come from the Hub at pinned revisions or from `--weights` | `outputs/bd3lm_table4/` (`data/`, `records/`, `sizing.json`, `summary.json`, `summary.md`) |
| `bd3lm_finetune/` (`config.json`, `run.py`) | Fine-tunes the published BD3-LM block-size-1024 pretrained OWT checkpoint to block size 16 with `BlockDiffusionObjective` (clipped range 0.3-0.8, `resample`) through `DiffusionLanguageModule` and Lightning for one hour on one GPU, and estimates the block-diffusion NELBO truncated at `t_min = 1e-3` (not an upper bound) on the first 1,024 rows of the Table 4 validation rows before, during and after it. A trend check by the criterion in `config.json`; no value of the paper is targeted. Five commands: building the training rows, training (one GPU), evaluation (one GPU; the start checkpoint, every saved snapshot, and the published block-size-16 checkpoint as a reference), a summary, and, for a training record without a run identifier, a manifest of the hashes of the snapshot and record files present, which ties those files to one another (that the training run saved those snapshots stays unverified). The summary gives no verdict for a run that is shortened or stopped before the time limit, an incomplete loss record, settings, start checkpoint or data settings other than `config.json`'s, or evaluation records that are not tied to the training record (snapshot hash, run identifier and validation-row hashes, or the manifest). The validation rows are read from `bd3lm_table4`'s `data` output (`--validation-data`); the weights from `--weights` | `outputs/bd3lm_finetune/` (`data/`, `snapshots/`, `records/`, `summary.json`, `summary.md`, `manifest.json`) |
| `mdlm_owt_bound/` (`config.json`, `run.py`) | The truncated masked-diffusion NELBO (`MaskedLikelihoodBound` through `evaluate`, `t_min = 1e-3`, every position scored) of the published MDLM OpenWebText checkpoint on the whole OpenWebText validation split, rows built by the MDLM recipe as reconstructed here (each document followed by `<|endoftext|>`, groups of 1,000 documents cut into pieces of 1,022 tokens framed by `<|endoftext|>`, each group's remainder dropped; the grouping is a chosen reconstruction, not verified), turned into a paper-scale truncated estimate `exp(value / (1 - 1e-3))` and compared with the MDLM row of Table 4 of Arriola et al. (2025) by the rules in `config.json`, written down before the runs. Commands: building the rows and two seeded subsets, a paired precision run (float32 and bfloat16 autocast on the same rows and draws, verified by hashes of every network call's inputs), the precision decision, the main run on the whole split, a paired descriptive run of `t_min = 0` and `t_min = 1e-3` on a subset, and a summary. `--limit` with `--precision` makes a dry run, written apart. The result is under Validation | `outputs/mdlm_owt_bound/` (`data/`, `records/`, `decision.json`, `summary.json`) |
| `bitsandbytes_check.py` | bitsandbytes 8-bit and 4-bit loading, and one step of LoRA on 4 bits (run by hand on one GPU) | Standard output (JSON) |
| `model_comparison.py` | Runs published weights (mdlm-owt, sedd-small, sedd-noeos-owt, ELF-B, LLaDA-8B-Instruct, Dream-v0-Instruct-7B) through DLMKit's tasks with fixed settings, and writes records and tables (run by hand on one GPU. It downloads nothing. Local files are passed with `--file name=path`, and in the records the paths are replaced by the names). One JSON file and one Markdown table per plan (`--plan`) | `outputs/comparison/` (changed with `--output`; `<plan>.json` and `<plan>.md` per plan) |
| `sudoku_validation/` (`config.json`, `run.py`) | Trains a masked diffusion model on Sudoku-Extreme and compares it with the published numbers (Table 1 of Helbling et al., 2026). Five commands: drawing a subset, training, evaluation, a breakdown by difficulty, and a summary (one GPU) | `outputs/sudoku_validation/` (checkpoints), `outputs/sudoku_validation/records/` (records) |
| `llada_qlora/` (`config.json`, `run.py`) | Fine-tunes LLaDA-8B-Instruct with QLoRA (LoRA on 4-bit NF4) on the 4 × 4 Sudoku training pairs of d1's convention, and evaluates it with the same settings as the recorded zero-shot values. Six commands: measuring the speed, training, choosing the checkpoint on validation puzzles, evaluating on test puzzles (one GPU), the overlap of the solution boards of training and test, and a summary (no GPU). It downloads nothing | `outputs/llada_qlora/` (adapters), `outputs/llada_qlora/records/` (records). The summary reads the zero-shot record from `outputs/comparison/d1-llada-128.json` (`baseline` in `config.json`) |

## Commands for the text8 validation training

Run them at the repository root on one GPU (limited to one with `CUDA_VISIBLE_DEVICES`). The main runs use `bf16-mixed` from `config.json`; the other precisions are as in the commands.

```bash
E=experiments/validation_training
# Main runs (8,000 steps; after training, evaluation and generation with validation seeds 0-4)
uv run python $E/train_lightning.py --name lightning
uv run python $E/train_trainer.py --name trainer
# Resumption (deterministic algorithms)
uv run python $E/train_lightning.py --name resume_uninterrupted --max-steps 400 --val-every-n-steps 200 --deterministic --final-evaluation seed0
uv run python $E/train_lightning.py --name resume_first --max-steps 200 --val-every-n-steps 200 --deterministic --final-evaluation none
uv run python $E/train_lightning.py --name resume_resumed --max-steps 400 --val-every-n-steps 200 --deterministic --final-evaluation seed0 \
    --ckpt-path outputs/validation_training/resume_first/final.ckpt
# bf16 and float32 (1,000 steps)
uv run python $E/train_lightning.py --name bf16_true --max-steps 1000 --val-every-n-steps 500 --precision bf16-true --final-evaluation seed0
uv run python $E/train_lightning.py --name float32 --max-steps 1000 --val-every-n-steps 500 --precision 32-true --final-evaluation seed0
# Summary and verdict (CPU)
CUDA_VISIBLE_DEVICES="" uv run python $E/summarize.py
```
