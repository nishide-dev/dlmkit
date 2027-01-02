# wd1 on Countdown with LLaDA-8B-Instruct

Status: **not registered.** The scripts have been run only as a short pilot, to see that training starts, saves and resumes with the published base model on a GPU. No accuracy is claimed here and nothing has been compared with a published result.

`run.py` trains a LoRA adapter for LLaDA-8B-Instruct on three-number Countdown problems with DLMKit's `DiffusionRLTrainer` and wd1 (Tang et al., 2025, "wd1: Weighted Policy Optimization for Reasoning in Diffusion Language Models", arXiv:2507.08838), and evaluates the base model or an adapter on d1's 256 test problems. With `--algorithm d1` it trains with diffu-GRPO (Zhao et al., 2025, arXiv:2504.12216) instead. It uses DLMKit's public API only; no publisher's code is run or imported.

| File | Content |
|---|---|
| `config.json` | The base model, the data and their hashes, and every setting |
| `tasks.py` | The training prompt and the reward of d1 and wd1, and the choice of the training problems |
| `run.py` | Training, resuming and evaluation |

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

92 of the 240,132 rows are one of the test problems when the order of the numbers is ignored (16 with the numbers in the same order); 75 of the 256 test problems are among them. wd1's code does not look for them. They are left out here.

## Prompt and reward

Both are those of d1 (`diffu-grpo/data_utils.py`, `diffu-grpo/reward_func.py`), and wd1's repository has the same. The reward reads the last `<answer>...</answer>`: 1 if it is an expression that uses each number once and equals the target, 0.1 for any other text between the tags, 0 without the tags. DLMKit's `check_countdown_answer` evaluates the expression, where the published code uses Python's `eval`; the expressions that it refuses for safety (see its documentation) get 0.1.

The evaluation has another prompt, d1's evaluation prompt (`CountdownPrompted`), which asks for `\boxed{}` and opens the answer with `<reasoning>`.

## Settings and where they come from

wd1's files are at commit `1a2e254`. "Script" is `run/wll_NP_countdown.sh`, which trains LLaDA-8B-Instruct without supervised fine-tuning first.

| Setting | Value | Source |
|---|---|---|
| LoRA | `r` 128, `lora_alpha` 64, `lora_dropout` 0.05 | `wd1/train.yaml` |
| LoRA's layers | `q_proj`, `k_proj`, `v_proj`, `up_proj` | `wd1/run_train.py` lists seven names; LLaDA's blocks have these four |
| Learning rate | 3e-6, constant after a warm-up of 0.0001 of the steps | `wd1/train.yaml` |
| AdamW | betas 0.9 and 0.99, weight decay 0.1 | `wd1/train.yaml` |
| `max_grad_norm` | 0.2 | `wd1/train.yaml` |
| Batch | 6 completions of one prompt in each process, 2 accumulation steps | `wd1/train.yaml` |
| Completions of a prompt | 6 | `wd1/train.yaml` |
| Updates on a rollout | 12 | Script (`--num_iterations`) and `wd1/train.yaml` |
| Completion length, steps, block length | 256, 128, 32 | `wd1/train.yaml` |
| Temperature, guidance | 0.9, 0 | Defaults of `wd1/trainers/diffu_grpo_config.py` |
| Probability of masking a prompt token | 0.15 | `wd1/train.yaml` |
| Seed | 42 | `wd1/train.yaml` |
| d1: clipping range, KL coefficient | 0.5, 0.04 | `epsilon`, `beta` in d1's `diffu-grpo/slurm_scripts/train.yaml` |
| d1: updates on a rollout | 8 | d1's `diffu-grpo/slurm_scripts/countdown_base.sbatch`; its `train.yaml` has 12 |
| Evaluation | Half as many steps as positions, blocks of 32, temperature 0, batches of 8, autocast to float16 | d1's `eval/eval.py`, `eval/generate.py` and `eval/run_eval.sh` |

The evaluation here uses batches of 8 at every length; d1's script uses 4 for 512 positions.

## Known differences from wd1's training

- **The total batch.** The script starts 4 processes, so an optimizer step is on 48 completions of 8 prompts. One process is on 12 completions of 2 prompts.
- **The base's weights** are in bfloat16. wd1 loads them in 4 bits (NF4, double quantization), for which `bitsandbytes` is needed; it is not in this repository's lock file.
- **DeepSpeed.** wd1 trains with ZeRO stage 2, and its configuration also sets a `gradient_clip` of 1. Here there is one process without DeepSpeed.
- **The number of steps.** Neither `wd1/train.yaml` (10 epochs) nor the script says at how many optimizer steps the published Countdown result was taken.
- **Checkpoints** can be saved only between rollouts, so wd1's interval of 500 steps is not possible with 12 updates.
- **Evaluation during training.** wd1 evaluates every 1,000 steps; here adapters are evaluated after the training.
- **The trainer's own differences** (one view for each update with accumulation, no dropout in the generation, hidden padding, the random numbers, the reward on the text up to the first end-of-sequence token) are in [The trainer](../../docs/concepts/reward-based-training.md#the-trainer). wd1 cuts prompts to their last 200 tokens; the first 2,000 prompts here have 167 to 171 tokens, and the others were not counted.

**The layers' implementation depends on the installation.** transformers 5.26 (which installs the package `kernels`) replaces some layers on a GPU, here the RMS normalisations and the activation, with implementations from the Hub, if they can be loaded. In bfloat16 the completions can differ with and without them. Which ones a run uses is not recorded by the script; a registered run should fix it (`use_kernels=False`, or the environment variable `USE_HUB_KERNELS=0`).

With these warm-up settings the first optimizer step has a learning rate of 0 (transformers' schedule).

## Commands

From the repository root, on one GPU:

```bash
export HF_HUB_OFFLINE=1
RUN="uv run --locked --all-extras python experiments/rl_countdown/run.py"
$RUN train --rollouts 3 --base <dir> --data <file> --test <file> \
  --output outputs/rl_countdown/wd1
$RUN train --rollouts 6 --base <dir> --data <file> --test <file> \
  --resume outputs/rl_countdown/wd1/checkpoint-36 \
  --output outputs/rl_countdown/wd1-continued
$RUN evaluate --length 256 --base <dir> --test <file> \
  --adapter outputs/rl_countdown/wd1/adapter \
  --output outputs/rl_countdown/wd1-256.json
```
