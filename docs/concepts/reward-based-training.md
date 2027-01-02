# Log-probabilities for reward-based training

Status: the estimates, advantages and losses on this page are implemented, and so is a trainer for d1, wd1 and coupled-GRPO (not in a release yet).

Policy-gradient methods such as GRPO need the log-probability of a generated response under several versions of the model: the current one, the one that generated the response, and often a reference. A masked-diffusion model does not give it in closed form. The published methods estimate it from a few corrupted copies of the response, called *views* here, and evaluate every version on the same views.

| Name | What it is |
|---|---|
| `dlmkit.rl.MaskedView` | One corrupted copy: a `DiffusionState` and the weight of each position, `[B, L]` |
| `dlmkit.rl.full_mask_views` | The view of d1 and wd1 |
| `dlmkit.rl.coupled_views` | The three views of coupled-GRPO |
| `dlmkit.rl.response_log_probs` | The estimate per token under a bound model, with gradients |
| `dlmkit.rl.DiffuGRPO`, `dlmkit.rl.WD1`, `dlmkit.rl.CoupledGRPO` | The settings of the algorithms of d1, wd1 and coupled-GRPO, for the trainer |
| `dlmkit.rl.task_reward` | A reward function from an evaluation task |
| `dlmkit.training.DiffusionRLTrainer` | The trainer: completions, rewards and updates, on transformers' `Trainer` ([guide](../guides/reward-based-training.md)) |
| `dlmkit.functional.policy` | `group_advantages`, `grpo_loss`, `wd1_loss`: functions of rewards and log-probabilities only |

The estimates and losses are pieces for writing a training step of your own, so they take the bound model (`method.bind(model)`), as objectives and samplers do.

## The estimate

For the token `x_i` of a response, with `w_v[i]` the weight of position `i` in view `v`,

```text
log p̂(x_i) = sum_v w_v[i] log p_θ(x_i | view v)
```

and the estimate of a response is the sum over its tokens. A view scores only response tokens that it masks.

| Method | Views | Weights | What the loss reads |
|---|---|---|---|
| d1 ([Zhao et al., 2025](https://arxiv.org/abs/2504.12216)) | One: the whole response masked, and each prompt token with probability `prompt_mask_prob` | 1 | Tokens |
| wd1 ([Tang et al., 2025](https://arxiv.org/abs/2507.08838)) | As d1 | 1 | The sum over the response |
| coupled-GRPO ([Gong et al., 2025](https://arxiv.org/abs/2506.20639)) | Three: the whole response masked; each response token masked with probability `r`; exactly the other tokens masked | `1/2`, `1/(2r)`, `1/(2(1 - r))` | Tokens |

None of these is the log-probability of the response, nor a bound on it; the views of d1 score every token without seeing the others. For a bound see [Likelihood bound](evaluation/likelihood-bound.md).

`p_θ` is the method's own prediction. `llada_method` and `dream_method` normalise it over the whole vocabulary, the mask token included, as the published implementations do. `mdlm_method` gives the mask token probability 0.

## One update

The response is every generated position, also those after an end-of-sequence token, because the generation started from all of them masked. The loss counts the tokens up to the first end-of-sequence token. The rows of a prompt are consecutive.

```python
import copy

import torch

from dlmkit.functional.policy import group_advantages, grpo_loss, wd1_loss
from dlmkit.methods import llada_method
from dlmkit.models import LLaDAConfig, LLaDAModelLM
from dlmkit.rl import coupled_views, full_mask_views, response_log_probs

MASK, EOS = 63, 0
torch.manual_seed(0)
config = LLaDAConfig(
    d_model=32,
    n_layers=2,
    n_heads=4,
    mlp_hidden_size=48,
    vocab_size=64,
    max_sequence_length=64,
    mask_token_id=MASK,
    pad_token_id=EOS,
    eos_token_id=EOS,
)
model = LLaDAModelLM(config).eval()
reference = copy.deepcopy(model)  # with a LoRA: the model with the adapter disabled
method = llada_method(mask_token_id=MASK)
generator = torch.Generator().manual_seed(0)

# One prompt, four responses of 8 tokens, and their rewards.
prompt = torch.randint(1, MASK, (1, 5)).expand(4, -1)
rollout = model.generate(prompt, max_new_tokens=8, temperature=1.0, generator=generator)
response = torch.zeros_like(rollout, dtype=torch.bool)
response[:, prompt.shape[1] :] = True
ended = ((rollout == EOS) & response).cumsum(1)
counted = response & ((ended == 0) | ((ended == 1) & (rollout == EOS)))
rewards = torch.tensor([1.0, 0.0, 0.0, 0.5])
advantages = group_advantages(rewards, num_generations=4)

# d1: draw the views once, evaluate every policy on them.
views = full_mask_views(
    rollout, response, method.process, prompt_mask_prob=0.15, generator=generator
)
with torch.no_grad():
    old = response_log_probs(method.bind(model), rollout, views)
    ref = response_log_probs(method.bind(reference), rollout, views)
current = response_log_probs(method.bind(model), rollout, views)
loss = grpo_loss(
    current,
    old,
    advantages,
    counted,
    clip_epsilon=0.5,
    ref_log_probs=ref,
    kl_coef=0.04,
)
loss.backward()

# wd1: the same estimate, summed over the response; no old or reference policy.
current = response_log_probs(method.bind(model), rollout, views)
loss = wd1_loss((current * counted).sum(-1), advantages, num_generations=4)
loss.backward()

# coupled-GRPO: other views, and the baseline of its implementation.
views = coupled_views(rollout, response, method.process, generator=generator)
advantages = group_advantages(rewards, num_generations=4, baseline="leave_one_out")
current = response_log_probs(method.bind(model), rollout, views)
loss = grpo_loss(current, current.detach(), advantages, counted, clip_epsilon=0.5)
loss.backward()
```

- **Several updates on one rollout.** The published implementations draw new views for each update. Those of d1 and coupled-GRPO evaluate the old and the reference policy on all of them before the first update.
- **Dropout.** `response_log_probs` leaves the model's mode as it is. With dropout active, two evaluations of the same parameters on the same views differ, so the ratio to the old policy is not 1 before the first update.
- **Memory.** Each view is one call of the model, and the gradient of the sum keeps the graphs of all of them.
- **A leftover mask token.** A generation may leave the mask token in a response. It is scored like any other token.

## Differences from the published implementations

The formulas follow the published code (d1 at commit `faf85d6`, wd1 at `1a2e254`, DiffuCoder at `9f34510`) where it differs from the paper:

| Method | The paper | The published code, and DLMKit |
|---|---|---|
| d1 | The loss averages over the tokens of a response, then over the responses | The mean over all counted tokens of the batch |
| wd1 | A factor `1/G` before the sum over the group | No such factor |
| wd1 | A scale `ψ` in the weights `softmax(±ψ A)` | `ψ = 1` |
| coupled-GRPO | The loss sums over the tokens of the responses | The mean over all counted tokens of the batch |
| coupled-GRPO | A pair of times `t + t̂ = T`; the range is not stated | One ratio for the whole batch, uniform on `[0.2, 0.8]` |
| coupled-GRPO | The group mean or the leave-one-out baseline | Leave-one-out (`baseline="leave_one_out"`) |

DLMKit differs from the published code in these points:

- **wd1's weights are normalised in each group** of `num_generations` rows, as in the paper, and the loss is the mean over the groups. The published code normalises over the rows of the batch on each device. The two are equal when a batch holds one group, as in its published configuration (6 and 6).
- **Randomness comes from the `generator` argument.** The published code seeds the global generators again before every mask, with one of 4,096 seeds, which also fixes the random numbers drawn afterwards.
- **Padding can be hidden from the model.** The published estimators pass no attention mask, so the model sees the padding of shorter prompts, and d1 and wd1 may mask it. With `attention_mask=None` DLMKit does the same; with a mask, the model does not see padding, and padding is neither masked nor scored.
- **An empty `mask`** gives a loss of 0 in `grpo_loss`; d1's code divides by zero.

Not provided: d1's and wd1's option of classifier-free guidance in the estimate (off in their configurations), dividing the advantages by the standard deviation of the group (an option of DiffuCoder's code, off in its configuration), and separate clipping ranges below and above 1.

## The trainer

`DiffusionRLTrainer` runs the updates of d1, wd1 and coupled-GRPO on transformers' `Trainer`; the [guide](../guides/reward-based-training.md) shows its use. Its defaults for the number of completions (6), updates (12) and positions (256), the clipping range, the KL coefficient and the probability of masking a prompt token are those of d1's `diffu-grpo/slurm_scripts/train.yaml` (wd1's `wd1/train.yaml` and `run/wll_NP_countdown.sh` have the same values where the method has them). By reading the published trainers, it differs from those of d1 and wd1 in these points (for DiffuCoder's see [below](#coupled-grpo-in-the-trainer)):

| Point | The published trainers | `DiffusionRLTrainer` |
|---|---|---|
| Mode | They do not switch the model to evaluation mode, so LoRA's dropout (0.05) is probably active when they generate and when they evaluate the old and the reference policy (not run) | No dropout in these three; the model's dropout in the current policy |
| Text given to the reward functions | All generated positions | Up to the first end-of-sequence token, as in the loss |
| Prompts while a rollout is reused | The loader goes on, and the prompts it gives are not used | Each batch is repeated for its updates, so every prompt that fills a rollout is used once in an epoch |
| Views with gradient accumulation | The index of the view goes on with every micro-batch: with two accumulation steps, as published, each micro-batch uses half of its views, each twice | One view for each update of each micro-batch |
| Long prompts | Cut to their last 200 tokens | Not cut |
| Padding | Attended to | Not attended to |
| A checkpoint inside a rollout | d1 warns | Refused: `save_steps` is a multiple of `updates_per_rollout` |
| Several processes | DeepSpeed in the published launch files | DistributedDataParallel; DeepSpeed and FSDP are refused |
| `clip_ratio` | The share of tokens outside the clipping range whose loss is the unclipped term | The share of tokens whose loss is the clipped term |

- **The reference policy** is the model without its adapter, for the whole run. d1's configuration also has `sync_ref_model`. By reading TRL 0.16.1 and 0.19.1, it does nothing when the model has an adapter; the commit that d1 pins was not read.
- **Randomness.** Completions and views have generators of their own, seeded from the run's seed, the step, the process and the accumulation step. Their numbers are not those of the published code.
- **The sampler** draws its Gumbel noise in float64; the published code draws it in the model's dtype.

Not provided: `Trainer`'s evaluation, evaluation during training in several processes, moving averages of the weights, iterable datasets, asynchronous reward functions and reward models, and a reference policy for a model without an adapter.

### coupled-GRPO in the trainer

`CoupledGRPO`'s defaults are those of DiffuCoder: `clip_epsilon=0.5` and `kl_coef=0.01` are `epsilon` and `beta` in `recipes/config_coupled_code.yaml`, and `mask_ratio_range=(0.2, 0.8)` and the leave-one-out baseline are fixed in `src/open_r1/coupled_grpo.py`. The same file sets 10 completions of a prompt, 2 updates and 256 positions; `DiffusionRLArguments` has 256 by default, and the other two are arguments to set (`num_generations=10, updates_per_rollout=2`).

**The published run trains all weights with a KL penalty, which the trainer refuses**, because its only reference policy is a model without its adapter. With LoRA it runs the same estimate, baseline, loss and penalty; without an adapter it runs them without the penalty. Neither is the published run.

By reading the published trainer, `DiffusionRLTrainer` differs from it in these points:

| Point | The published trainer | `DiffusionRLTrainer` |
|---|---|---|
| Reference policy | A second copy of the model. The configuration sets `sync_ref_model` with 64 steps; by reading TRL 0.16.1 and 0.19.1 (not the pinned commit), every 64 optimizer steps the copy becomes 0.4 times itself plus 0.6 times the current policy | The model without its adapter, for the whole run |
| The completions of a prompt | 10, over two micro-batches of 5 (gradient accumulation); the loss is the mean of the two token means | In one micro-batch, with one token mean. `per_device_train_batch_size` must be a multiple of `num_generations` |
| Views with gradient accumulation | The index of the view goes on with every micro-batch: with the published 2 updates and 2 accumulation steps, each half of the completions has one view, the same in both updates | A new view for each update of each micro-batch |
| One update for each rollout, with the KL penalty | Reads a variable that is set only for more than one update | Runs |
| The end of a completion | The first `<\|im_end\|>`, written in the code | The first `eos_token_id` of the tokenizer: set `tokenizer.eos_token` |
| Text given to the reward functions | All generated positions; the functions also receive `step` and `run_name` | Up to the first end-of-sequence token; the functions receive `completion_ids` |
| Long prompts | Cut to their last 200 tokens | Not cut |
| Padding | Attended to in the estimates, not in the generation | Not attended to in either |
| Tokens whose random number equals the ratio | Scored in neither of the pair | Scored in the third view |
| Sampling options | `DreamSampler(256, eps=1e-12, algorithm="entropy", temperature=1.0, top_p=0.95)` in DLMKit's terms, except `top_k`: the published code does not pass it, and the value that its generation used was not determined | Those of the `sampler` you give |
| Several processes | DeepSpeed (ZeRO stage 2), 8 processes | DistributedDataParallel |
| A checkpoint inside a rollout | The rollout is made again at the next step | Refused |
| Logged values | `clip_ratio/region_mean`, and the two sides of the range with their extremes | `clip_ratio`, with the definition of `region_mean` |

### Hub kernels

transformers 5.26.0 requires the package `kernels` and by default replaces some layers with implementations from the Hub. By reading its source, it chooses them when the model is loaded and again when `train()` or `eval()` changes the model's mode, each time for the device that the weights are on at that moment. A model that is loaded on the CPU and then moved to a GPU therefore keeps torch's layers until its mode first changes. `DiffusionRLTrainer` puts the model in training mode before each rollout, so that the first rollout of a run, or after a resume, uses the same layers as the later ones; the sampler then switches to evaluation mode.

Outside the trainer nothing does this: a model loaded on the CPU, moved to a GPU and sampled without a change of mode uses torch's layers. The logits of LLaDA-8B-Instruct in bfloat16 differed between the two. How to turn the kernels off is in the [guide](../guides/reward-based-training.md#with-a-real-model).

### Run with published weights

On one GPU (NVIDIA RTX 6000 Ada Generation), with LLaDA-8B-Instruct in bfloat16, LoRA and bfloat16 autocast, a short run of wd1 (3 rollouts, 36 optimizer steps) and one rollout of d1 with the KL penalty (8 steps) were made on three-number Countdown. The rollouts, the updates and saving ran, and the losses were finite; for wd1, so did resuming from a checkpoint and evaluating the saved adapter on a few problems. After the resume the completions of the next rollout were those of the uninterrupted run; the later losses differed, since the gradients on the GPU were not reproducible. **These runs say nothing about learning or accuracy.**

### Not verified for the trainer

The tests run a tiny random LLaDA on the CPU, in float32 and in one test under bfloat16 autocast, with and without LoRA, in one process and in two (DistributedDataParallel over gloo, without LoRA). In float32 and one process, they compare the loss of each update with the one assembled by hand from the functions of this page (without an adapter: wd1, and d1 and coupled-GRPO without the KL penalty; under LoRA: d1 and coupled-GRPO with it, where the gradients are compared too), and a resumed run with an uninterrupted one. In two processes, the gradients of d1 and coupled-GRPO without the KL penalty are the mean of those of each process. coupled-GRPO also runs on a tiny random network of DiffuCoder's type (`DreamModel`) with completions of `diffucoder_sampler()` and of a `DreamSampler` with the options that DiffuCoder's trainer passes, without an adapter and, with the latter, under LoRA with the KL penalty. The tests also check that the reward rises on a small task (the share of one word in four positions).

Nothing was compared with a published training result, or with a run of the published trainers. Not run: published weights other than those of the [short runs above](#run-with-published-weights), coupled-GRPO on a GPU, training with the Hub kernels turned off, a 4-bit base, several GPUs, LoRA in several processes, d1 or wd1 on a `DreamModel`, code as completions and rewards that run it, `gradient_checkpointing`, and reward functions under TRL.

## What was compared with the published code

What was compared with the published code, and how closely it agrees, is in [Estimates for reward-based training](../validation/training.md#estimates-for-reward-based-training).
