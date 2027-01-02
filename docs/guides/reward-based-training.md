# Train with a reward

This guide trains a masked diffusion language model on a reward, such as
whether an answer is right, with `DiffusionRLTrainer`: DLMKit's subclass of
transformers' `Trainer` for the algorithms of d1
([Zhao et al., 2025](https://arxiv.org/abs/2504.12216)), wd1
([Tang et al., 2025](https://arxiv.org/abs/2507.08838)) and coupled-GRPO
([Gong et al., 2025](https://arxiv.org/abs/2506.20639)). It needs the extra
`accelerate`, and `peft` for the adapter. The blocks up to
[With a real model](#with-a-real-model) run on the CPU with a tiny random
LLaDA and a word-level tokenizer built in memory.

The estimates, advantages and losses behind it, and where the trainer differs
from the published code, are in
[Log-probabilities for reward-based training](../concepts/reward-based-training.md).
Nothing here has been compared with a published training result
([what was not verified](../concepts/reward-based-training.md#not-verified-for-the-trainer)).

## One rollout, several updates

1. The sampler generates `num_generations` completions of each prompt.
2. The reward functions score them. A completion's advantage is its reward
   minus the mean of its prompt's completions (for coupled-GRPO, of the other
   ones).
3. The trainer draws the views of `updates_per_rollout` updates (d1's view masks
   the whole completion and a few tokens of the prompt; coupled-GRPO has three
   views for each update), and takes one optimizer step for each.

Then it generates again. `max_steps`, `save_steps` and the learning-rate
schedule count optimizer steps, not rollouts.

## A model, prompts and a reward

```python
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from dlmkit.models import LLaDAConfig, LLaDAModelLM

WORDS = ["<pad>", "<eos>", "<mask>", "count", "to", "one", "two", "three", "four"]
backend = Tokenizer(models.WordLevel({w: i for i, w in enumerate(WORDS)}))
backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
tokenizer = PreTrainedTokenizerFast(
    tokenizer_object=backend,
    pad_token="<pad>",
    eos_token="<eos>",
    mask_token="<mask>",
)


def tiny_model() -> LLaDAModelLM:
    torch.manual_seed(0)
    return LLaDAModelLM(
        LLaDAConfig(
            d_model=32,
            n_layers=1,
            n_heads=4,
            mlp_hidden_size=48,
            vocab_size=len(WORDS),
            embedding_size=len(WORDS),
            max_sequence_length=32,
            mask_token_id=tokenizer.mask_token_id,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    )


# One row for each prompt. "prompt" is a string, or a list of chat messages to
# which the tokenizer's chat template is applied.
prompts = [
    {"prompt": f"count to {number}", "last": number}
    for number in ["two", "three", "four"] * 4
]


def says_it(*, completions, last, **columns) -> list[float]:
    """1 if the completion says the number asked for, else 0."""
    return [
        float(number in text.split())
        for text, number in zip(completions, last, strict=True)
    ]
```

A reward function is called with keyword arguments, each a list with one entry
for each completion, the completions of a prompt in a row:

| Argument | Content |
|---|---|
| `prompts` | The rows' `prompt` |
| `completions` | The text up to the first end-of-sequence token, without special tokens; for a prompt of messages, `[{"role": "assistant", "content": text}]` |
| `completion_ids` | The tokens, the end-of-sequence token included |
| Each other column of the dataset | The rows' values |

It returns one number for each completion, or `None` where it does not apply.
Accept `**columns` for what you do not read. This is the form that TRL's
`GRPOTrainer` uses for its reward functions, so that a function can serve both;
it was read in TRL 1.21.0, and no function was run under TRL. Asynchronous
functions and reward models are not supported.

With several functions, `reward_funcs=[first, second]` and
`reward_weights=[1.0, 0.5]` in the arguments give the weighted sum.

## d1 with LoRA

The KL penalty of d1 compares the model with a reference, which is the model
with its adapter disabled. It therefore needs a PEFT model; for a model without
an adapter, pass `DiffuGRPO(kl_coef=0)`.

```python extra=peft
import tempfile

from peft import LoraConfig, get_peft_model

from dlmkit.methods import llada_method
from dlmkit.rl import DiffuGRPO
from dlmkit.samplers import LLaDASampler
from dlmkit.training import DiffusionRLArguments, DiffusionRLTrainer


def adapted():
    targets = ["q_proj", "k_proj", "v_proj", "attn_out"]
    return get_peft_model(
        tiny_model(),
        LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=targets),
    )


def train(algorithm) -> DiffusionRLTrainer:
    with tempfile.TemporaryDirectory() as directory:
        trainer = DiffusionRLTrainer(
            adapted(),
            llada_method(mask_token_id=tokenizer.mask_token_id),
            algorithm,
            DiffusionRLArguments(
                output_dir=directory,
                max_steps=8,
                per_device_train_batch_size=12,  # completions: 3 prompts of 4
                num_generations=4,
                updates_per_rollout=4,
                max_completion_length=4,
                learning_rate=1e-2,
                logging_steps=1,
                save_strategy="no",
                use_cpu=True,
                report_to=[],
            ),
            sampler=LLaDASampler(4, temperature=1.0),
            reward_funcs=says_it,
            train_dataset=prompts,
            processing_class=tokenizer,
        )
        trainer.train()
    return trainer


trainer = train(DiffuGRPO(clip_epsilon=0.5, kl_coef=0.04, prompt_mask_prob=0.15))
rollouts = [entry for entry in trainer.state.log_history if "reward" in entry]
assert len(rollouts) == 2  # eight steps, four on each rollout
assert "rewards/says_it" in rollouts[0] and "kl" in rollouts[0]
```

- **The sampler** is any `LLaDASampler` or `DreamSampler`; its steps, blocks and
  temperature are set there. A temperature of 0 is refused: every token is then
  the most probable one, and with `LLaDASampler`'s default low-confidence
  remasking all completions of a prompt are the same. The refusal is
  conservative, since samplers that draw the positions they reveal, such as
  `LLaDASampler(remasking="random")`, can still give different completions.
  `max_completion_length` must be a length the sampler takes (for
  `LLaDASampler`, a multiple of its `block_length`, and steps that divide over
  the blocks).
- **The batch size** counts completions, and is a multiple of
  `num_generations`, so that the completions of a prompt stay in one process.
  By default both are 6. One rollout is
  `per_device_train_batch_size * gradient_accumulation_steps` completions in
  each process.
- **Dropout.** The completions, the old policy and the reference are computed
  without dropout, the current policy with the model's. With LoRA dropout, the
  ratio to the old policy is not 1 in the first update; the examples use 0.

## wd1

wd1 uses the current policy only: no old policy, no clipping, no KL penalty,
and no adapter is required. Only the algorithm changes:

```python extra=peft
from dlmkit.rl import WD1

trainer = train(WD1(prompt_mask_prob=0.15))
assert "kl" not in trainer.state.log_history[0]
```

## coupled-GRPO

coupled-GRPO, the algorithm of DiffuCoder, has the clipped loss and the KL
penalty of d1, so it needs an adapter too unless `kl_coef=0`. It differs in two
points: each update reads three views (the whole completion masked, a random
part of it, and the rest), and the baseline is the mean of the prompt's other
completions. Each policy then takes three calls of the model for an update,
and the gradient keeps three graphs in memory.

```python extra=peft
from dlmkit.rl import CoupledGRPO

coupled = CoupledGRPO(clip_epsilon=0.5, kl_coef=0.01, mask_ratio_range=(0.2, 0.8))
trainer = train(coupled)
assert "kl" in trainer.state.log_history[0]
```

These values are the defaults, and those that DiffuCoder publishes. Its 10
completions of a prompt and 2 updates are not: they are `num_generations` and
`updates_per_rollout`, whose defaults are d1's 6 and 12. Set them, as in
[DiffuCoder's settings](#diffucoders-settings).

## What is logged

`Trainer` logs these with the loss, as means over all processes since the last
log. The values of a rollout are averaged over its completions or prompts.
`clip_ratio` and `kl` are averaged over the counted tokens of each micro-batch,
as in the loss, and then over the micro-batches with equal weight, however many
tokens each has:

| Key | Meaning |
|---|---|
| `reward`, `reward_std` | The weighted reward, and its standard deviation among the completions of a prompt |
| `rewards/<name>` | Each reward function, without its weight |
| `zero_std_ratio` | The share of prompts whose completions all have the same reward. They give no gradient, except through the KL penalty. If it stays near 1, the reward is too rare or too easy |
| `completion_length` | Tokens up to and including the first end-of-sequence token |
| `clip_ratio` | d1, coupled-GRPO: the share of tokens whose loss is the clipped term |
| `kl` | d1, coupled-GRPO: the KL penalty, before its coefficient |

With `logging_steps=1`, the keys of a rollout appear at the step that generated
it only.

## Checkpoints and evaluation

- A checkpoint holds the model (with PEFT, the adapter), the optimizer, the
  scheduler and `Trainer`'s state, but no rollout. `save_steps` and `max_steps`
  must be multiples of `updates_per_rollout`. By default `save_steps` is 480 and
  `updates_per_rollout` is 12. Without `max_steps`,
  `num_train_epochs` must be a whole number; an epoch is made of whole rollouts.
  Resuming from a step inside a rollout is refused, and so is
  `ignore_data_skip=True`.
- With the same weights, arguments, seeds and data, and where the computation is
  deterministic, a resumed run generates the same completions and views as the
  uninterrupted one. Reward functions and callbacks with a state or random
  numbers of their own are outside this. It was tested on the CPU in float32, in
  one process, for the three algorithms: without an adapter, and with a LoRA adapter with
  dropout.
- On a GPU the gradients need not be reproducible. In one resumed run there
  (wd1, LLaDA-8B-Instruct with LoRA in bfloat16), the 12 completions of the
  first rollout after the checkpoint and the first loss were those of the
  uninterrupted run, and the later losses differed.
- `Trainer`'s own evaluation is refused, because there is no loss to compute on
  a dataset without completions. To evaluate a task during training, pass an
  [`EvaluationTrainerCallback`](../concepts/data-and-training.md); it
  runs in one process only. In a run of several processes, evaluate the saved
  models afterwards.

## With a real model

The blocks from here on are not run by the tests, and were not run by hand. This
one shows the settings that d1 publishes, written out. They are not the defaults of
`DiffusionRLArguments`, whose optimizer settings are those of
`TrainingArguments`.

```python downloads
import json

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoTokenizer, BitsAndBytesConfig

from dlmkit.evaluation import CountdownPrompted
from dlmkit.methods import llada_method
from dlmkit.models import LLaDAModelLM
from dlmkit.rl import DiffuGRPO, task_reward
from dlmkit.samplers import LLaDASampler
from dlmkit.training import (
    DiffusionRLArguments,
    DiffusionRLTrainer,
    EvaluationTrainerCallback,
)

NAME = "GSAI-ML/LLaDA-8B-Instruct"
tokenizer = AutoTokenizer.from_pretrained(NAME)
if tokenizer.pad_token_id is None:
    tokenizer.pad_token = tokenizer.eos_token
base = LLaDAModelLM.from_pretrained(
    NAME,
    dtype=torch.bfloat16,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    ),
)
# Of the seven layer names that d1 lists, those that LLaDA's blocks have.
targets = ["q_proj", "k_proj", "v_proj", "up_proj"]
model = get_peft_model(
    base,
    LoraConfig(r=128, lora_alpha=64, lora_dropout=0.0, target_modules=targets),
)


def countdown(path: str) -> CountdownPrompted:
    """Lines such as {"input": "30,100,93", "output": "23"}."""
    with open(path, encoding="utf-8") as file:
        rows = [json.loads(line) for line in file]
    return CountdownPrompted.from_rows(rows, tokenizer=tokenizer, gen_length=256)


task, held_out = countdown("train.jsonl"), countdown("test.jsonl")
dataset = Dataset.from_list(
    [{"prompt": task.prompt_text(e), **e} for e in task.examples()]
)

trainer = DiffusionRLTrainer(
    model,
    llada_method(),
    DiffuGRPO(clip_epsilon=0.5, kl_coef=0.04, prompt_mask_prob=0.15),
    DiffusionRLArguments(
        output_dir="countdown",
        max_steps=1200,
        save_steps=120,
        logging_steps=1,
        bf16=True,
        per_device_train_batch_size=6,
        gradient_accumulation_steps=2,
        num_generations=6,
        updates_per_rollout=12,
        max_completion_length=256,
        learning_rate=3e-6,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=0.0001,  # a share of max_steps
        adam_beta1=0.9,
        adam_beta2=0.99,
        weight_decay=0.1,
        max_grad_norm=0.2,
        seed=42,
    ),
    sampler=LLaDASampler(128, block_length=32, temperature=0.9),
    reward_funcs=task_reward(task, "correct"),
    train_dataset=dataset,
    processing_class=tokenizer,
    callbacks=[
        EvaluationTrainerCallback(
            {"countdown": held_out},
            name="held_out",
            every_n_steps=240,
            seed=0,
            sampler=LLaDASampler(128, block_length=32),
            batch_size=8,
            pad_token_id=tokenizer.pad_token_id,
        )
    ],
)
trainer.train()
```

- **The first optimizer step has a learning rate of 0** with these warm-up
  settings: transformers' schedule warms up for one step, from 0.
- **Memory.** In a short run on one NVIDIA RTX 6000 Ada Generation (48 GB), with
  the base in bfloat16 instead of 4 bits, these LoRA layers and rank, a
  dropout of 0.05, a batch of 6 and completions of 256 positions, torch
  reserved about 46 GiB.
- **The implementation of some layers can change the completions.**
  According to the source of transformers 5.26.0, the library replaces some
  layers of a model on a GPU by default, for LLaDA the RMS normalisations and
  the activation, with kernels from the Hub where it can load them. To keep
  torch's own, pass `use_kernels=False` to `from_pretrained`, or set the
  environment variable `USE_HUB_KERNELS=0`. With LLaDA-8B-Instruct in bfloat16
  on one GPU, the logits differed with and without the kernels; with either
  setting the layers stayed torch's, and the logits were the same before and
  after a change of mode. No training was run with the kernels turned off. See
  [Hub kernels](../concepts/reward-based-training.md#hub-kernels).
- **Where it is not d1's run.** The published configuration has a LoRA dropout
  of 0.05, the number of steps comes from 10 epochs, and it trains in several
  processes, whose total batch is larger. Its Countdown run also has another
  prompt and a reward of 0.1 for a wrong answer that holds an equation, where
  `task_reward(task, "correct")` gives 0. Write a reward function for such a
  rule.
- **wd1** publishes the same values, without the clipping range and the KL
  coefficient in its loss.
- `task_reward` takes any metric that the task's `score_answer` returns:
  `correct` and `uses_numbers` for Countdown; `correct_cells`, a count, and
  `solved` for the 4 x 4 Sudoku.
- **Several processes** (`torchrun`, `accelerate launch`) train with
  DistributedDataParallel. DeepSpeed, which d1's launcher uses, and FSDP are
  refused.

### DiffuCoder's settings

The published configuration of coupled-GRPO trains all weights of
DiffuCoder-7B-Instruct, with a KL penalty to a second copy of the model. The
trainer has no such reference: with a KL penalty it needs an adapter. **The
published run can therefore not be reproduced with it.** What can be set is the
same algorithm with LoRA and the sampling settings that the published code and
configuration state, as below (the published generation's `top_k` was not
determined), or the training of all weights without the KL penalty
(`CoupledGRPO(kl_coef=0)` on the model itself). Neither is a published run, and
neither was tried.

```python downloads
import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import Qwen2Tokenizer

from dlmkit.methods import dream_method
from dlmkit.models import DreamModel
from dlmkit.rl import CoupledGRPO
from dlmkit.samplers import DreamSampler
from dlmkit.training import DiffusionRLArguments, DiffusionRLTrainer

NAME = "apple/DiffuCoder-7B-Instruct"
tokenizer = Qwen2Tokenizer.from_pretrained(NAME)
# The published code ends a completion at this token, whatever the
# tokenizer's own end-of-sequence token is.
tokenizer.eos_token = "<|im_end|>"
# An adapter of your choice: the published run has none.
model = get_peft_model(
    DreamModel.from_pretrained(NAME, dtype=torch.bfloat16),
    LoraConfig(r=64, lora_alpha=64, target_modules=["q_proj", "k_proj", "v_proj"]),
)


def as_messages(row: dict) -> dict:
    return {
        "prompt": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": row["question"]},
        ]
    }


def code_block(*, completions, **columns) -> list[float]:
    """1 if the answer has a Python code block, else 0."""
    return [float("```python" in message["content"]) for (message,) in completions]


trainer = DiffusionRLTrainer(
    model,
    dream_method(),
    CoupledGRPO(clip_epsilon=0.5, kl_coef=0.01, mask_ratio_range=(0.2, 0.8)),
    DiffusionRLArguments(
        output_dir="coupled-grpo",
        num_generations=10,
        updates_per_rollout=2,
        per_device_train_batch_size=10,  # published: 5, with 2 accumulation steps
        max_completion_length=256,
        num_train_epochs=1,
        save_steps=2000,
        logging_steps=10,
        bf16=True,
        learning_rate=1e-6,
        lr_scheduler_type="cosine_with_min_lr",
        lr_scheduler_kwargs={"min_lr_rate": 0.1},
        warmup_steps=0.0001,  # a share of the steps
        adam_beta1=0.9,
        adam_beta2=0.99,
        weight_decay=0.1,
        max_grad_norm=0.2,
        seed=42,
    ),
    sampler=DreamSampler(
        256, eps=1e-12, algorithm="entropy", temperature=1.0, top_p=0.95, top_k=None
    ),
    reward_funcs=code_block,
    train_dataset=load_dataset("json", data_files="train.jsonl")["train"].map(
        as_messages
    ),
    processing_class=tokenizer,
)
trainer.train()
```

- **The group stays in one micro-batch.** The published configuration splits the
  10 completions of a prompt over two micro-batches of 5. Here
  `per_device_train_batch_size` is a multiple of `num_generations`, so a
  micro-batch has 10, and needs the memory for it.
- **The rewards are not the published ones.** Those are the share of tests that
  pass, run in a sandbox (weight 2.0), and the format of the code (weight 0.5).
  DLMKit has no reward that runs code; write one and pass both with
  `reward_weights=[2.0, 0.5]`.
- **The published run also** uses eight processes under DeepSpeed, gradient
  checkpointing, prompts cut to their last 200 tokens, and test cases appended to
  some questions. The published code does not pass `top_k`, and the value that
  its generation used was not determined.
- **DiffuCoder's weights** are licensed for non-commercial research only
  ([licences](../licensing.md)).
