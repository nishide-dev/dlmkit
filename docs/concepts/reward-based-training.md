# Log-probabilities for reward-based training

Status: the estimates, advantages and losses on this page are implemented (not in a release yet). There is no trainer for them: DLMKit does not generate rollouts for training, call reward functions or run the updates.

Policy-gradient methods such as GRPO need the log-probability of a generated response under several versions of the model: the current one, the one that generated the response, and often a reference. A masked-diffusion model does not give it in closed form. The published methods estimate it from a few corrupted copies of the response, called *views* here, and evaluate every version on the same views.

| Name | What it is |
|---|---|
| `dlmkit.rl.MaskedView` | One corrupted copy: a `DiffusionState` and the weight of each position, `[B, L]` |
| `dlmkit.rl.full_mask_views` | The view of d1 and wd1 |
| `dlmkit.rl.coupled_views` | The three views of coupled-GRPO |
| `dlmkit.rl.response_log_probs` | The estimate per token under a bound model, with gradients |
| `dlmkit.functional.policy` | `group_advantages`, `grpo_loss`, `wd1_loss`: functions of rewards and log-probabilities only |

They are pieces for writing a training step, so they take the bound model (`method.bind(model)`), as objectives and samplers do.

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

What was compared with the published code, and how closely it agrees, is in [Estimates for reward-based training](../validation/training.md#estimates-for-reward-based-training).
