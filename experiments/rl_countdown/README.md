# wd1 on Countdown with LLaDA-8B-Instruct

Status: **registered, not run.** No result of the registered run exists. What was run and seen before the registration is in [What was seen before the registration](#what-was-seen-before-the-registration).

This file, `config.json`, `tasks.py`, `rule.py` and `run.py` are the registration. The run is made at one commit that holds them unchanged, from a clean tree.

## What is asked

Does a LoRA adapter that DLMKit's `DiffusionRLTrainer` trains with wd1 improve LLaDA-8B-Instruct on d1's 256 Countdown test problems? wd1 is the method of Tang et al., 2025, "wd1: Weighted Policy Optimization for Reasoning in Diffusion Language Models", arXiv:2507.08838.

**This is not a reproduction of wd1's published result**, and the verdict uses no published number: see [Known differences from wd1's training](#known-differences-from-wd1s-training). It uses DLMKit's public API only; no publisher's code is run or imported.

| | Registered |
|---|---|
| Training | One run: seed 42, 1,008 optimizer steps (84 rollouts, 12 updates on each), 48 completions of 8 prompts in each step, one GPU |
| Evaluated adapter | The one after step 1,008 (`checkpoint-1008`). No other checkpoint is evaluated on the test problems |
| Evaluation | The base model and the base with the adapter, each on all 256 test problems at 128, 256 and 512 positions, with the same prompts, sampler, seed and batches: six evaluations |
| Metric | The share of correct answers (`correct` of `CountdownPrompted`), under d1's convention of a correct answer (see [Prompt and reward](#prompt-and-reward)) |
| Implementation of the layers | transformers' Hub kernels are off (`use_kernels=False`) in the training and the evaluation. The script refuses a layer computed by anything but the installed libraries |
| Memory allocator | `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, which the script requires and records. It is a setting of how torch reserves GPU memory |

| File | Content |
|---|---|
| `config.json` | The constants of the rule, the base model and the data with their hashes, the library versions, and every setting |
| `tasks.py` | The training prompt and the reward of d1 and wd1, and the choice of the training problems |
| `rule.py` | The rule, as pure functions |
| `run.py` | Training, continuing a stopped run, evaluation and judgement |

## The rule

For each length, let `d_i` be the adapter's score minus the base model's on problem `i` (each score is 1 for a correct answer, else 0). The gain is the mean of the 256 `d_i`, and its standard error is their sample standard deviation divided by `sqrt(256)`. The outcome of the length is:

- **improves**, if the gain is above 1.96 standard errors;
- **worse**, if the gain is below minus 1.96 standard errors;
- **no difference shown**, otherwise.

**The verdict is the outcome at 256 positions**, and nothing else. The outcomes at 128 and 512 positions are secondary: they are reported whatever they are, and do not change the verdict or stand in for it.

If the loss becomes infinite or not a number, the verdict is **training failed**, and nothing is evaluated. A training that stops too often to be finished has no verdict ([Stopping, continuing and invalid runs](#stopping-continuing-and-invalid-runs)).

Why this rule:

- *256 positions* is the length of the training's completions, and the only one of the three that the training sees. Choosing one length beforehand leaves no choice among three results afterwards, and only the outcome at 256 positions decides the verdict. No correction is applied to the secondary outcomes, which are descriptive.
- *Paired by problem*, because both models answer the same problems: how hard a problem is then drops out of the difference.
- *1.96 standard errors* is a yardstick fixed beforehand, the one used for the gain in `espo_adapters/`. It is not a probability statement: the evaluation uses the greedy sampling setting (temperature 0) and is made once, the 256 problems are a given file and not a random sample, and a single training run is made. The margin depends on how many problems only one of the two models solves: if that is 10, 20 or 40 % of the 256, a gain must be above about 3.9, 5.5 or 7.7 points.

What the verdict can say is about this one adapter on these problems. It says nothing about other seeds, other numbers of steps, other tasks, or wd1 against other methods. *No difference shown* does not show that there is none.

### Published numbers, for reference only

They are shown beside the result and are **not part of the verdict**. Accuracies in per cent, as listed in Table 1 of arXiv:2512.03759v1 (the ESPO paper), which marks them as taken from the original papers; the wd1 paper itself was not read:

| Positions | 128 | 256 | 512 |
|---|---|---|---|
| LLaDA-8B-Instruct | 20.7 | 19.5 | 16.0 |
| d1 | 33.2 | 31.3 | 37.1 |
| wd1 | 47.7 | 51.2 | 46.1 |

## Stopping, continuing and invalid runs

- **A training run that stops** with an error or is killed is started again with the same command, unchanged. It continues from its last complete checkpoint; one is saved every 4 rollouts (48 steps), always between two rollouts. Without one it starts from the beginning. The rollouts after the checkpoint are made again. Every start is recorded (`attempt-<n>.json`: where it began and how it ended) with its own file of completions, and the number of starts is stated with the result. At the end, `training.json` is written and then the last start is marked as complete; if the process stops between the two, the same command does only the latter. The gradients on a GPU need not be reproducible, so a continued run is not the run that would have been without the stop.
- **Not completed.** If two consecutive starts end without writing a new checkpoint, the run ends as *not completed*: there is no verdict, nothing is evaluated, and any changed setting needs a new registration. The next call of the command starts nothing and records this end. A start counts from the moment its record is written; a refusal before that (a wrong file, environment or tree) is not a start.
- **Training failed** is another end, and a verdict: the loss was not finite. The script refuses to continue the run, and it is not repeated.
- **No look at the rewards changes anything.** The training reward is logged and may be watched, but the run is not stopped early, prolonged or repeated because of it.
- **An evaluation that stops** leaves no record, because a record is written under another name and then renamed, and the evaluation is started again unchanged. A completed one is not repeated.
- **Nothing in the registration changes after the registered run has started.** If a defect makes a change necessary, it is stated, the registration is replaced, and the training and all six evaluations are made again. The records of the abandoned run are kept and described.

What the script refuses:

- **Before a start of the training and before an evaluation:** a tree with changes or untracked files; library versions or an allocator setting other than the registered ones; more or less than one visible GPU, or more than one process; a data file or a file of the base model with another hash; and a directory of the base model with a file that `config.json` does not name (all are named, also those that are not used). The training problems must have the registered hash.
- **At the end of each step,** before its checkpoint is written, **and after each evaluation:** a layer computed by anything but the installed libraries.
- **Before every evaluation, of the base model too:** a training that is not complete at step 1,008, records of its starts that do not fit, another commit, configuration or environment than the training's, and a last checkpoint whose files are not exactly those whose hashes were recorded at the end of the training.

What `judge` checks. For every end of the training:

- there is a record of every start, numbered without a gap; the first began from the beginning, each later one from a multiple of 48 steps and not before the last one's; no start follows two consecutive ones that wrote no new checkpoint, whatever it ended with;
- the records have one commit, this `config.json`, one environment (library versions, allocator setting, number of GPUs and processes, CUDA version, GPU model), and none is of a pilot; the library versions, the allocator setting, the one GPU and the one process are the registered ones.

Then, by the end of the training:

- **Not completed** (no verdict): the script recorded this end, the last two starts are two consecutive ones without a new checkpoint, no start ended as complete or with a loss that is not finite, and there is no `training.json`. No evaluation is read.
- **Training failed:** the last start, and no other, ended with a loss that is not finite, no start ended as complete, and there is no `training.json`. No evaluation is read.
- **Improves, worse or no difference shown:** these need `training.json` and the six evaluations.
  - Only the last start ended as complete, and `training.json` has step 1,008 and the same number of starts.
  - Each evaluation is of the model and length of its name, and the adapter's hashes are those of `training.json`.
  - Each evaluation holds the 256 registered test problems in their order, by their hash (`problems_sha256`), each with its answer and its score, and the score is the one that the checker gives that answer again.

If a check fails, `judge` gives no verdict, and the run is invalid.

It reads the records only: that the recorded commit and environment are those of the run is taken from them.

## Data

| | Source | Licence |
|---|---|---|
| Training problems | [`Jiayi-Pan/Countdown-Tasks-3to4`](https://huggingface.co/datasets/Jiayi-Pan/Countdown-Tasks-3to4) at `408f70d177020686d34a56bba5952feb45aaaee4`, `data/train-00000-of-00001.parquet`, SHA-256 `a1b37bea0f439c858b11b908daa682e521f13f9592f1866b08650f58b730d126` | See [the licence of the training problems](#the-licence-of-the-training-problems) |
| Test problems | `dataset/countdown_cd3_test.jsonl` of [d1](https://github.com/dllm-reasoning/d1) at `faf85d6`, SHA-256 `9916f614621e26fb2b035ed4ea641e35e4fff0d533bb9b9c7bcaaa61017d88c6`. All 256, in the file's order; `problems_sha256` is `6c62b1af4be702d0187536bcd075da630559b789e27e9f1a0c469383ae89bae5` | Apache-2.0 |

Neither file is in this repository, and the script downloads nothing: it takes local files and checks their hashes.

### The licence of the training problems

The dataset card of `Jiayi-Pan/Countdown-Tasks-3to4` specifies no licence. The publisher's project, [TinyZero](https://github.com/Jiayi-Pan/TinyZero), whose preprocessing script loads the dataset, is licensed under the Apache License, Version 2.0. The data is used here on that basis; this does not say that the dataset itself is under that licence. The data is not redistributed here.

### The choice of the training problems

The training problems are those that wd1's `run_train.py` takes, by reading it:

| Step | Rows |
|---|---|
| The file | 490,364 |
| With three numbers | 240,632 |
| Shuffled by `datasets` with seed 42, without the last 500 | 240,132 |
| Without the test problems (not done by wd1) | 240,040 |

92 of the 240,132 rows are one of the test problems when the order of the numbers is ignored (16 with the numbers in the same order); 75 of the 256 test problems are among them. wd1's code does not look for them. They are left out here. The problems used, in their order, have the SHA-256 `65c2b8ff26b4586da1f9132fac316961f42ae9ba7ae9853f95d6a8fc7292aa12` (`rows_sha256` in `config.json`, as `rows_sha256` in `tasks.py` computes it), which the script checks. The trainer shuffles them with the run's seed and takes each at most once: 8 in each rollout, 672 in the whole run.

## Prompt and reward

Both are those of d1 (`diffu-grpo/data_utils.py`, `diffu-grpo/reward_func.py`), and wd1's repository has the same. The reward reads the last `<answer>...</answer>`: 1 if it is an expression that uses each number once and equals the target, 0.1 for any other text between the tags, 0 without the tags. DLMKit's `check_countdown_answer` evaluates the expression, where the published code uses Python's `eval`; the expressions that it refuses for safety (see its documentation) get 0.1.

The evaluation has another prompt, d1's evaluation prompt (`CountdownPrompted`), which asks for `\boxed{}` and opens the answer with `<reasoning>`. It takes the answer from `\boxed{}`, and from the `<answer>` tags if there is none. **The score is under d1's convention**, whose checker is more lenient than the prompt: it also accepts `**`, `//` and decimals made of the given digits. It is the checker of the comparison with ESPO's published numbers (`espo_adapters/`), it is left as it is, and it is the same for both models. The results will report, for each evaluation, how many accepted answers rely on each of these forms (`accepted_forms` in the judgement).

## Settings and where they come from

wd1's files are at commit `1a2e254`. "Script" is `run/wll_NP_countdown.sh`, which trains LLaDA-8B-Instruct without supervised fine-tuning first.

| Setting | Value | Source |
|---|---|---|
| LoRA | `r` 128, `lora_alpha` 64, `lora_dropout` 0.05 | `wd1/train.yaml` |
| LoRA's layers | `q_proj`, `k_proj`, `v_proj`, `up_proj` | `wd1/run_train.py` lists seven names; LLaDA's blocks have these four |
| Learning rate | 3e-6, constant after a warm-up of 0.0001 of the steps | `wd1/train.yaml` |
| AdamW | betas 0.9 and 0.99, weight decay 0.1 | `wd1/train.yaml` |
| `max_grad_norm` | 0.2 | `wd1/train.yaml` |
| Batch | 48 completions of 8 prompts in an optimizer step: 6 of one prompt in a micro-batch, 8 accumulation steps, one process | 6 in a micro-batch and 2 accumulation steps in `wd1/train.yaml`, 4 processes in the script |
| Completions of a prompt | 6 | `wd1/train.yaml` |
| Updates on a rollout | 12 | Script (`--num_iterations`) and `wd1/train.yaml` |
| Completion length, steps, block length | 256, 128, 32 | `wd1/train.yaml` |
| Temperature, guidance | 0.9, 0 | Defaults of `wd1/trainers/diffu_grpo_config.py` |
| Probability of masking a prompt token | 0.15 | `wd1/train.yaml` |
| Seed | 42 | `wd1/train.yaml` |
| Optimizer steps | 1,008 | Chosen here. wd1's files do not say how many steps the published result took |
| Checkpoints | Every 48 steps | Chosen here |
| Evaluation | Half as many steps as positions, blocks of 32, temperature 0, batches of 8, autocast to float16 | d1's `eval/eval.py`, `eval/generate.py` and `eval/run_eval.sh` |

The evaluation here uses batches of 8 at every length; d1's script uses 4 for 512 positions.

With these warm-up settings the first optimizer step has a learning rate of 0 (transformers' schedule).

The library versions are fixed by `uv.lock`, and the script checks these: torch 2.15.0, transformers 5.26.0, peft 0.22.0, accelerate 1.16.0, datasets 5.2.0, tokenizers 0.23.3, safetensors 0.8.0. The version of DLMKit is the commit of the run.

## Known differences from wd1's training

- **The base's weights** are in bfloat16. wd1 loads them in 4 bits (NF4, double quantization), for which `bitsandbytes` is needed; it is not in this repository's lock file.
- **One process.** wd1 takes an optimizer step on 48 completions as 4 processes with 2 accumulation steps, here it is one process with 8. By reading, in both each micro-batch is 6 completions of one prompt, whose advantages and softmax weights are its own; a rollout is 8 such micro-batches, made once and used for 12 updates; and here the loss of a step is the mean over the 8. What differs:
  - *The views.* In wd1's trainer the index of the masked view goes on with every micro-batch, so that with 2 accumulation steps each micro-batch uses 6 of its 12 views, each twice. `DiffusionRLTrainer` uses 12 views, one for each update. This does not come from the number of processes.
  - *The random numbers* come from other generators, and the prompts of a rollout are others.
  - *DeepSpeed.* wd1 trains with ZeRO stage 2, and its configuration also sets a `gradient_clip` of 1. Here there is none. How DeepSpeed averages and clips was not examined.
- **The number of steps** of the published Countdown result is not in wd1's files: `wd1/train.yaml` has 10 epochs, and the script sets no number. The paper was not read. 1,008 steps are a small part of one epoch.
- **The test problems are left out of the training.** wd1's selection holds 75 of the 256. Whether its run drew any of them is not known.
- **LoRA's layers.** wd1's list of seven names matches four kinds of layers of LLaDA's blocks by name (`q_proj`, `k_proj`, `v_proj`, `up_proj`), which are those registered here. This is by reading; the published adapter was not looked at.
- **The network and the sampler** are DLMKit's, and the library versions are newer (wd1 pins torch 2.6.0, transformers 4.49.0 and PEFT 0.15.1). The Hub kernels, which wd1's version of transformers does not have, are off.
- **Checkpoints** can be saved only between rollouts, so wd1's interval of 500 steps is not possible with 12 updates.
- **Evaluation during training.** wd1 evaluates every 1,000 steps; here only the last adapter is evaluated.
- **The trainer's own differences** (no dropout in the generation, hidden padding, the reward on the text up to the first end-of-sequence token, and the views) are in [The trainer](../../docs/concepts/reward-based-training.md#the-trainer). wd1 cuts prompts to their last 200 tokens; the first 2,000 prompts here have 167 to 171 tokens, and the others were not counted.

## What was seen before the registration

The runs below were made on one GPU. Unless said otherwise, the Hub kernels were on and a step was on 12 completions (2 prompts, 2 accumulation steps):

- **Training with wd1, seed 42:** one rollout, then three rollouts (36 steps), and the third rollout twice more from a checkpoint; while the defect below was traced, parts of these were repeated on the same kind of prompts. Their completions, rewards and losses were looked at. Of the 36 completions of the three rollouts, 3 had the reward 1, 28 the reward 0.1 and 5 the reward 0. The registered run has the same seed, so its prompts begin with the 6 of these rollouts.
- **Training with d1's diffu-GRPO:** one rollout of 12 completions, 8 steps.
- **Test problems:** the first 8 were answered by the adapter after 36 steps at 128, 256 and 512 positions (2, 2 and 1 correct) and by the base model at 256 (1 correct), and these answers were looked at.
- **The base model on all 256 test problems** was evaluated in earlier comparisons. With d1's evaluation prompt, as here: 21.09 % at 128 and at 256 positions, in bfloat16 without autocast ([the comparison](../../docs/validation/by-use.md#the-prompted-tasks-against-d1)); 512 positions were not run. With ESPO's prompt, in float16 autocast and one problem at a time (`espo_adapters/`): 32.03, 16.80 and 21.09 % at 128, 256 and 512 positions. The registered base measurements (d1's prompt, float16 autocast, batches of 8, Hub kernels off) are not known at any of the three lengths.
- **Measurements of memory at the registered settings** (Hub kernels off, 48 completions in a step), on training problems with seed 43, so that the registered run's own beginning was not made:
  - The first, with torch's default allocator, stopped for lack of GPU memory (48 GB) in its second rollout. Of its 54 recorded completions, 7 had the reward 1, 44 the reward 0.1 and 3 the reward 0.
  - The second, with the registered allocator setting, ran its 4 rollouts (48 steps) to the end, and the memory that torch reserved did not grow after the second. The rewards 1, 0.1 and 0 were given 4, 41 and 3 times in the first rollout, then 12, 36 and 0, then 7, 40 and 1, then 9, 37 and 2 times. Its losses were finite and were looked at.
  - That adapter and the base model then answered the eight problems made by the script (not test problems), to check the evaluation: 2, 6 and 5 correct for the adapter at 128, 256 and 512 positions, and 3, 5 and 2 for the base.
- **A defect was found and fixed** through the first of these runs, before the measurements: the first rollout of a run was generated with other implementations of some layers than the later ones. The fix is in the trainer that is registered here.

Decided after the first runs, for these reasons and not from any reward or accuracy: the batch of 48 (the size of wd1's), the Hub kernels off (a run should not depend on what can be loaded), the allocator's setting (the stop for lack of memory, after which it was chosen), 1,008 steps (what the time on one GPU allows). The rule was also written after them. It was not chosen with the values above in view, but they were known.

**Changes after a review.** The registration was reviewed before the run, and changed: the checks of the script and of `judge`, the end *not completed*, and the wording of this file. The rule of the verdict and the settings of the training and the evaluation did not change. No new output on test problems was made or seen between the first version and this one. The changed script was tried with one rollout of training problems with seed 43, whose 48 completions were those of the second measurement's first rollout, and with its adapter and the base model on the eight problems made by the script at 128 positions (4 and 3 correct).

## What is not verified

- **No learning effect is shown.** The runs above are short, and their rewards and answers say nothing about whether the training improves the model.
- **Memory** is shown to suffice for 4 rollouts at the registered settings, not for 84.
- **Resuming on a GPU at the registered settings** was not tried. It was tried with the settings of the first runs, and is tested on the CPU with a tiny random model.
- **The whole evaluation** of 256 problems was not run with the registered settings, only its pipeline on eight problems made by the script.

## Commands

From the repository root, on one GPU, with a clean tree:

```bash
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
RUN="uv run --locked --all-extras python experiments/rl_countdown/run.py"
$RUN train --base <dir> --data <file> --test <file>
for length in 128 256 512; do
  for model in base adapter; do
    $RUN evaluate --model $model --length $length --base <dir> --test <file>
  done
done
$RUN judge
```

The records are written to `outputs/rl_countdown/` (`--records` names another directory): `training/` with the checkpoints, every completion with its reward and what was logged, one file for each evaluation with every answer, and `judgement.json`. `--pilot` makes a short run with another seed, or an evaluation on eight problems made by the script, and writes them to `pilot/`.
