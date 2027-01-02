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
| Metric | The share of correct answers (`correct` of `CountdownPrompted`) |
| Implementation of the layers | transformers' Hub kernels are off (`use_kernels=False`) in the training and the evaluation. The script refuses a model with a layer computed by anything but the installed libraries, at every checkpoint and after each evaluation |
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

If the loss becomes infinite or not a number, the verdict is **training failed**, and nothing is evaluated.

Why this rule:

- *256 positions* is the length of the training's completions, and the only one of the three that the training sees. Choosing one length beforehand leaves no choice among three results afterwards, so no correction for their number is needed for the verdict; none is made for the secondary outcomes.
- *Paired by problem*, because both models answer the same problems: how hard a problem is then drops out of the difference.
- *1.96 standard errors* is a yardstick fixed beforehand, the one used for the gain in `espo_adapters/`. It is not a probability statement: the generation at temperature 0 is the same each time, the 256 problems are a given file and not a random sample, and a single training run is made. The margin depends on how many problems only one of the two models solves: if that is 10, 20 or 40 % of the 256, a gain must be above about 3.9, 5.5 or 7.7 points.

What the verdict can say is about this one adapter on these problems. It says nothing about other seeds, other numbers of steps, other tasks, or wd1 against other methods. *No difference shown* does not show that there is none.

### Published numbers, for reference only

They are shown beside the result and are **not part of the verdict**. Accuracies in per cent, as listed in Table 1 of arXiv:2512.03759v1 (the ESPO paper), which marks them as taken from the original papers; the wd1 paper itself was not read:

| Positions | 128 | 256 | 512 |
|---|---|---|---|
| LLaDA-8B-Instruct | 20.7 | 19.5 | 16.0 |
| d1 | 33.2 | 31.3 | 37.1 |
| wd1 | 47.7 | 51.2 | 46.1 |

## Stopping, continuing and invalid runs

- **A run that stops** with an error or is killed is continued with the same command, unchanged, from its last complete checkpoint. One is saved every 4 rollouts (48 steps), always between two rollouts; without one the run starts again. The rollouts after the checkpoint are made again. Every start is recorded (`attempt-<n>.json`: where it began and how it ended) with its own file of completions, and the number of starts is in the judgement and is stated with the result. The gradients on a GPU need not be reproducible, so a continued run is not the run that would have been without the stop.
- **A loss that is not finite** is a result, not a stop: the script refuses to continue the run, and it is not repeated.
- **No look at the rewards changes anything.** The training reward is logged and may be watched, but the run is not stopped early, prolonged or repeated because of it.
- **An evaluation that stops** leaves no record and is started again unchanged. A completed one is not repeated.
- **The run is invalid, and `judge` gives no verdict,** if its records (every start, the training, the six evaluations) are not of one commit, this `config.json` and one environment (library versions, allocator setting, CUDA version, GPU model), if the training did not reach step 1,008, if an evaluated adapter's files are not those recorded at the end of the training, or if the evaluations are not of the same problems. The script does not start with files, training problems, library versions or an allocator setting other than the registered ones, or with changes in the tree.
- **Nothing in the registration changes after the registered run has started.** If a defect makes a change necessary, it is stated, the registration is replaced, and the training and all six evaluations are made again. The records of the abandoned run are kept and described.

## Data

| | Source | Licence |
|---|---|---|
| Training problems | [`Jiayi-Pan/Countdown-Tasks-3to4`](https://huggingface.co/datasets/Jiayi-Pan/Countdown-Tasks-3to4) at `408f70d177020686d34a56bba5952feb45aaaee4`, `data/train-00000-of-00001.parquet`, SHA-256 `a1b37bea0f439c858b11b908daa682e521f13f9592f1866b08650f58b730d126` | **The dataset itself states no licence.** It is used here under the licence of the publisher's project, [TinyZero](https://github.com/Jiayi-Pan/TinyZero) (Apache-2.0), whose preprocessing script loads it |
| Test problems | `dataset/countdown_cd3_test.jsonl` of [d1](https://github.com/dllm-reasoning/d1) at `faf85d6`, SHA-256 `9916f614621e26fb2b035ed4ea641e35e4fff0d533bb9b9c7bcaaa61017d88c6` | Apache-2.0 |

Neither file is in this repository, and the script downloads nothing: it takes local files and checks their hashes.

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

The evaluation has another prompt, d1's evaluation prompt (`CountdownPrompted`), which asks for `\boxed{}` and opens the answer with `<reasoning>`. It takes the answer from `\boxed{}`, and from the `<answer>` tags if there is none. Like d1's, its checker is more lenient than the prompt: it would accept `**`, `//` and decimals made of the given digits.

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
- **The base model's accuracy on the 256 test problems** is known from DLMKit's [earlier comparison](../../docs/validation/by-use.md#the-prompted-tasks-against-d1) (21.09 % at 128 and at 256 positions, without autocast), and with ESPO's prompt from `espo_adapters/`. So the base side of the comparison is not new information, and its registered values are expected to be close to these.
- **Measurements of memory at the registered settings** (Hub kernels off, 48 completions in a step), on training problems with seed 43, so that the registered run's own beginning was not made:
  - The first, with torch's default allocator, stopped for lack of GPU memory (48 GB) in its second rollout. Of its 54 recorded completions, 7 had the reward 1, 44 the reward 0.1 and 3 the reward 0.
  - The second, with the registered allocator setting, ran its 4 rollouts (48 steps) to the end, and the memory that torch reserved did not grow after the second. The rewards 1, 0.1 and 0 were given 4, 41 and 3 times in the first rollout, then 12, 36 and 0, then 7, 40 and 1, then 9, 37 and 2 times. Its losses were finite and were looked at.
  - That adapter and the base model then answered the eight problems made by the script (not test problems), to check the evaluation: 2, 6 and 5 correct for the adapter at 128, 256 and 512 positions, and 3, 5 and 2 for the base.
- **A defect was found and fixed** through the first of these runs, before the measurements: the first rollout of a run was generated with other implementations of some layers than the later ones. The fix is in the trainer that is registered here.

Decided after the first runs, for these reasons and not from any reward or accuracy: the batch of 48 (the size of wd1's), the Hub kernels off (a run should not depend on what can be loaded), the allocator's setting (the stop for lack of memory, after which it was chosen), 1,008 steps (what the time on one GPU allows). The rule was also written after them. It was not chosen with the values above in view, but they were known.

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
