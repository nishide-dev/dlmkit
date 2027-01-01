# ESPO's published LoRA adapters against the publisher's accuracies

Status: registered, then run once and judged; the result is in [Result of the registered run](#result-of-the-registered-run), added after the run. Apart from this status line and that section, this file is the registration as committed at `d548dae`, the commit of the runs.

This file, `config.json`, `tasks.py`, `rule.py` and `run.py` are the registration. They are committed before any answer to a registered problem was generated.

## What is compared

ESPO (Ou et al., 2025, "Principled RL for Diffusion LLMs Emerges from a Sequence-Level Perspective", arXiv:2512.03759) fine-tunes LLaDA-8B-Instruct with a reward. Its authors publish LoRA adapters for two planning tasks. Here DLMKit loads the published adapters onto its own LLaDA network, generates with its own sampler, and compares the accuracies with the published ones. Nothing is trained, and no publisher's code is run.

| | Countdown | 4 x 4 Sudoku |
|---|---|---|
| Adapter (MIT) | `GSAI-ML/ESPO-Countdown` at `c8851b8` | `GSAI-ML/ESPO-Sudoku` at `38c144b` |
| Problems | all 256 of `countdown_cd3_test.jsonl` | 256 of the 500 of `4x4_test_sudoku.csv`, chosen as ESPO's evaluation chooses them (NumPy's seed 42) |
| Metric | share of problems with a correct expression | share of the empty cells that are right (not the share of solved puzzles); every puzzle has 8 empty cells, 2,048 in all |
| Published, 128 / 256 / 512 positions | 81.6 / 82.0 / 79.3 % | 92.7 / 84.7 / 80.5 % |

The base is `GSAI-ML/LLaDA-8B-Instruct` at `08b83a6`. The files of the base, the adapters and the problems are pinned by SHA-256 in `config.json`. The problems are those of ESPO's repository (Apache-2.0) at `b5f2dac`.

Both the base model without an adapter (the control) and the base with the task's adapter are run on both tasks at the three lengths, with the same prompts: twelve runs.

The settings follow ESPO's evaluation script: half as many steps as positions, blocks of 32, temperature 0, low-confidence remasking, no guidance, one problem at a time, seed 42 (nothing is drawn at temperature 0), the network in bfloat16 with the adapter applied and not merged, and CUDA autocast in its default dtype, float16, around the network and the sampler. The prompts, the opening `<reasoning>` and the rule that reads the Countdown answer (from `\boxed{}`, then the `<answer>` tags) are ESPO's, in `tasks.py`. Its prompts and answer rule differ from those of DLMKit's own tasks, which follow d1.

## The rule

Everything is in percentage points, with `p` the published accuracy and `n` = 256 problems. For each task and length:

1. **The adapter must have an effect.** The gain of the adapter over the control, paired by problem, must exceed 1.96 of its standard errors. If it does not, the cell has *no conclusion*: the accuracy would then not be evidence about the adapter.
2. **Agreement.** The cell *agrees* if the adapter's accuracy is within `1.96 sqrt(p (100 - p) / n)` of `p`, and *differs* otherwise, in either direction.

| Margin, points | 128 | 256 | 512 |
|---|---|---|---|
| Countdown | 4.75 | 4.71 | 4.96 |
| Sudoku | 3.19 | 4.41 | 4.85 |

The comparison as a whole *differs* if a cell differs, has *no conclusion* if none differs and a cell has none, and *agrees* only if all six cells agree. All cells are reported, whatever the verdict.

What the margin is and is not:

- It is the binomial sampling error of one accuracy on 256 problems. For Sudoku, whose score of a puzzle can lie between 0 and 1, it is the largest that this error can be.
- The publisher's evaluation takes the same 256 problems, as far as its code shows, so the two accuracies share the choice of problems. The margin is therefore a yardstick for how much an accuracy on 256 problems says, not the error of the difference. If the setups were the same, a difference this large would be rarer than one in twenty.
- Agreement does not show that the answers are the same, nor that a difference smaller than the margin is absent.
- The six cells are not independent (three lengths of one adapter on the same problems), and no correction for their number is made.

The control is not judged against a published number. The standard errors in the result are computed from the scores of the problems.

A run that stops with an error is started again unchanged, and this is stated. A completed run is not repeated. Nothing in the registration changes after the first registered run starts; if a defect makes that necessary, it is stated and all twelve runs are made again.

## What is not documented by the publisher

- **The training step** of either published adapter. The evaluation script in the repository names a checkpoint at step 9,500 for Countdown, but nothing says that it is the published one, or the one of the published table.
- **The revision of the base model.** The adapter's configuration names a local directory.
- Which run, environment and problems gave the published table. That it used 256 problems and the settings above is read from the evaluation script. The Countdown accuracies are multiples of 1/256 after rounding (209, 210 and 203 correct), which fits.

The published accuracies were noted from the paper when this comparison was planned; they are not in the publisher's repository, and the paper was not read again for this registration.

## Known differences from the publisher's setup

- **The network and the sampler are DLMKit's.** ESPO runs the network code published with the checkpoint and a generation loop of its own. DLMKit's `LLaDASampler` follows LLaDA's published routine. By reading, both loops take the largest logit at every position, rank the masked positions of the current block by the softmax probability, and reveal the same number per step. The two were not run side by side.
- **Autocast.** The dtype and the extent are the same, by reading. DLMKit's own evaluation of LLaDA elsewhere uses bfloat16 without autocast, where the sampler ranks by a bfloat16 softmax; that is not what is run here. That each operation runs in the same dtype as in the publisher's network was not checked. The script casts the linear layers' weights to float16 once, where autocast does it at every call. On four inputs of random tokens, the logits were bit for bit the same either way, with the base and with the Countdown adapter (a check made once, not kept as a test).
- **Library versions.** ESPO pins torch 2.6.0, PEFT 0.17.0 and a development commit of transformers. The versions used here are in the result. The publisher's GPU is not documented.
- **Loading the adapter.** Its configuration states PEFT's task type for causal language models, whose class needs a method that DLMKit's network does not have. The task type is dropped when loading; the layers and weights are the published ones, and the script checks that every tensor is loaded.
- **Special tokens.** ESPO encodes the prompt with the tokenizer's default, which may add special tokens; DLMKit encodes it without adding any. For all 512 prompts here the token ids were the same. Both decode the answer with special tokens kept, and neither stops at an end-of-text token.
- **Checking a Countdown expression.** ESPO evaluates the text with Python's `eval`. DLMKit parses it and evaluates arithmetic only, with limits on size (`check_countdown_answer`): an expression beyond them, or with a complex value, is wrong here.
- **Order.** ESPO shuffles the Countdown problems. At one problem at a time and temperature 0 the order has no effect on the answers.

## What was looked at before the registration

- The pipeline was tried on problems outside the registered ones: four Countdown problems made by the script and the first four Sudoku puzzles that ESPO's selection leaves out. They were run with the adapters at 128 positions, the Countdown ones also with the base at 512, and the Sudoku ones with the base at 128. With the adapters, all four Countdown answers were right, and 24 of 32 Sudoku cells; none of the base's four was right.
- The base model's accuracies on the same problems with d1's prompts are known from an earlier comparison (Countdown about 21 %, Sudoku about 6 to 10 %).
- The rule was written after the pilot runs. Its margins depend on the published accuracies and the number of problems only.

## Commands

From the repository root, on one GPU, with a clean tree:

```bash
export HF_HUB_OFFLINE=1
RUN="uv run --locked --all-extras python experiments/espo_adapters/run.py"
for length in 128 256 512; do
  for task in countdown sudoku; do
    for model in adapter base; do
      $RUN run --task $task --model $model --length $length \
        --base <dir> --adapters <dir> --data <dir>
    done
  done
done
$RUN judge
```

Each run writes `outputs/espo_adapters/<task>-<model>-<length>.json`, with every answer, and `judge` writes `outputs/espo_adapters/judgement.json`.

## Result of the registered run

**The comparison agrees: all six cells are within their margins.** The twelve runs were made once each, at commit `d548dae40b2c735f4400ff612e615934ba756892` from an unmodified tree, on one NVIDIA RTX 6000 Ada Generation GPU with Python 3.11.17, torch 2.15.0 (CUDA 13.2), transformers 5.26.0, PEFT 0.22.0 and DLMKit 0.5.2. None stopped with an error. The judgement is `results/judgement.json`. Each row is on 256 problems (for Sudoku, 2,048 cells); differences and margins are in points.

| Task | Positions | Base | Adapter | Published | Difference | Margin | Outcome |
|---|---|---|---|---|---|---|---|
| Countdown | 128 | 32.03 % | 78.12 % | 81.6 % | -3.47 | 4.75 | agrees |
| Countdown | 256 | 16.80 % | 81.64 % | 82.0 % | -0.36 | 4.71 | agrees |
| Countdown | 512 | 21.09 % | 76.17 % | 79.3 % | -3.13 | 4.96 | agrees |
| Sudoku | 128 | 25.20 % | 93.02 % | 92.7 % | +0.32 | 3.19 | agrees |
| Sudoku | 256 | 16.89 % | 88.13 % | 84.7 % | +3.43 | 4.41 | agrees |
| Sudoku | 512 | 5.71 % | 79.69 % | 80.5 % | -0.81 | 4.85 | agrees |

- The adapter's gain over the control is between 46.1 and 74.0 points, each more than 12 of its standard errors, so every cell has a conclusion.
- The Countdown accuracies are 200, 209 and 195 correct answers of 256, where the published ones are 209, 210 and 203 after rounding. All three are below the published value and two by more than 3 points; for Sudoku the signs differ. The rule does not judge the signs, and the cause of the differences was not examined.
- The adapter solves 83.2, 71.5 and 60.9 % of the Sudoku puzzles completely at the three lengths, the base at most 0.4 %.

What this shows is that the published adapters, on DLMKit's network and sampler, give accuracies that 256 problems do not tell apart from the published ones under the rule. It does not show that DLMKit gives the publisher's answers, which are not published, or that a difference of a few points is absent.

**Sudoku says little about reasoning.** A 4 x 4 Sudoku has only 288 solved boards. The file of a million training puzzles in ESPO's repository holds all of them, so every test puzzle's solution is among the training solutions, and 44 of the 500 test puzzles are themselves in that file. This was counted after the run and changes no verdict.

The records of the runs, with every answer, are kept by the maintainers; `results/records-manifest.json` lists them.
