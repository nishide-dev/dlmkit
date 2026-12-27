# Fine-tune on chat data

This guide fine-tunes a masked diffusion language model on conversations
(supervised fine-tuning, SFT) with DLMKit's public API, transformers'
tokenizer and chat templates, and `DiffusionTrainer`, DLMKit's subclass of
transformers' `Trainer`. It uses a tiny randomly initialised LLaDA network and a word-level
tokenizer built in memory, so every block runs in seconds on the CPU and
nothing is downloaded; with a published model, the same steps take its
tokenizer and weights ([Loading weights](../models/loading.md)). The test
suite runs the plain Python blocks in order. Each extra's tests run its
blocks after the preceding plain Python blocks and preceding blocks of the
same extra, in a separate namespace for the page and extra.

It builds on [Data and training](../concepts/data-and-training.md), which
describes the collator, the randomness of training and resuming.

## What fine-tuning changes

Pre-training corrupts and scores the whole sequence.
Fine-tuning on a prompt and a response keeps the prompt clean, as the
condition, and trains the model to fill in the response: only the response
is noised, and only the response is scored. At generation the prompt is
fixed in the same way and the response is generated
([Prompts](../concepts/samplers.md#prompts)).

DLMKit expresses this with the three kinds of position of a training batch
([Prediction and loss](../concepts/model.md#prediction-and-loss)):

| Position | In the batch | Noised | Attended to | Scored |
|---|---|---|---|---|
| Padding | `attention_mask` 0 | No | No | No |
| Context (the prompt) | `labels` -100 | No | Yes | No |
| Target (the response) | `labels` equal to the tokens | Yes | Yes | Yes |

`DiffusionCollator` builds such batches from examples of
`prompt_ids` and `completion_ids`, or of `input_ids` with `labels`. The
objectives that keep context clean are `MDLMObjective` (the objective of
`mdlm_method`, `llada_method` and `dream_method`), `BlockDiffusionObjective`,
and `D3PMObjective` and `ScoreEntropyObjective` under an absorbing process;
the other built-in objectives refuse a batch with context with `ValueError`
([Prediction and loss](../concepts/model.md#prediction-and-loss)). Nothing
else is needed: no SFT trainer and no SFT objective.

## Prepare chat data

### A tokenizer with a chat template

The chat template is the tokenizer's, applied by transformers. The one
below is a toy: every turn is `<role> text <eot>`, and the assistant's text
and its `<eot>` are wrapped in `{% generation %}`, which lets transformers
return a mask of the assistant's tokens (used for
[conversations of several turns](#conversations-of-several-turns)).

```python
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

SPECIAL = ["<pad>", "<eos>", "<eot>", "<user>", "<assistant>", "<mask>", "<unk>"]
NUMBERS = ["zero", "one", "two", "three", "four", "five", "six", "seven"]
VOCABULARY = SPECIAL + NUMBERS + ["repeat", "reverse"]

backend = Tokenizer(
    models.WordLevel({word: i for i, word in enumerate(VOCABULARY)}, unk_token="<unk>")
)
backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
tokenizer = PreTrainedTokenizerFast(
    tokenizer_object=backend,
    pad_token="<pad>",
    eos_token="<eos>",
    mask_token="<mask>",
    unk_token="<unk>",
    additional_special_tokens=["<eot>", "<user>", "<assistant>"],
)
tokenizer.chat_template = (
    "{% for message in messages %}"
    "{% if message['role'] == 'assistant' %}"
    "<assistant> {% generation %}{{ message['content'] }} <eot> {% endgeneration %}"
    "{% else %}<{{ message['role'] }}> {{ message['content'] }} <eot> {% endif %}"
    "{% endfor %}"
    "{% if add_generation_prompt %}<assistant> {% endif %}"
)
EOT = tokenizer.convert_tokens_to_ids("<eot>")
```

### One prompt and one response

The prompt is the conversation up to the assistant's turn, rendered with
`add_generation_prompt=True`, exactly as it will be rendered at generation.
The response is the rest of the full conversation. Taking it as the
difference of the two renderings keeps the template's own tokens (here
`<eot>`, the end of the turn, which the model must learn to produce) in the
response, and checks that the template renders the prompt as a prefix of
the conversation:

```python
def render(messages: list[dict[str, str]], **options) -> list[int]:
    return tokenizer.apply_chat_template(messages, return_dict=True, **options)[
        "input_ids"
    ]


def prompt_and_completion(question: str, answer: str) -> dict[str, list[int]]:
    user = [{"role": "user", "content": question}]
    prompt = render(user, add_generation_prompt=True)
    full = render(user + [{"role": "assistant", "content": answer}])
    if full[: len(prompt)] != prompt:
        raise ValueError("the template does not render the prompt as a prefix")
    return {"prompt_ids": prompt, "completion_ids": full[len(prompt) :]}


example = prompt_and_completion("reverse one two three", "three two one")
prompt_text = tokenizer.decode(example["prompt_ids"])
assert prompt_text == "<user> reverse one two three <eot> <assistant>"
assert tokenizer.decode(example["completion_ids"]) == "three two one <eot>"
```

### Responses of different lengths: padding or EOS

The collator right-pads a batch to its longest example. Padding is neither
noised, attended to nor scored, so the model is never trained on what
follows a short response. At generation, though, a sampler fills a canvas
of fixed length, and the model then has to decide what to put after the
end of the answer. There are two ways to prepare responses:

- **Leave them as they are.** The loss covers the response's own tokens
  only.
- **Fill them with EOS to a fixed response length** and score the EOS
  tokens like any other target. This is what LLaDA's supervised
  fine-tuning does (the padding EOS counts in the response length `L'`;
  [LLaDA's SFT normalisation](../models/llada-and-dream.md#presets-and-the-training-objective)),
  and what the script of DLMKit's QLoRA run on LLaDA-8B-Instruct does
  ([`experiments/llada_qlora/` as of `v0.1.2`](https://github.com/nishide-dev/dlmkit/tree/v0.1.2/experiments/llada_qlora),
  no longer in the tree).
  The model learns to end an answer and fill the rest of the canvas with
  EOS, which is then cut off after generation. The EOS tokens are part of
  `completion_ids`, so they are attended to and noised; they are not the
  collator's padding.

The second needs only a list operation:

```python
RESPONSE_LENGTH = 6


def fill_with_eos(example: dict[str, list[int]]) -> dict[str, list[int]]:
    completion = example["completion_ids"]
    if len(completion) > RESPONSE_LENGTH:
        raise ValueError(f"a response of {len(completion)} tokens")
    padding = [tokenizer.eos_token_id] * (RESPONSE_LENGTH - len(completion))
    return {"prompt_ids": example["prompt_ids"], "completion_ids": completion + padding}


assert tokenizer.decode(fill_with_eos(example)["completion_ids"]) == (
    "three two one <eot> <eos> <eos>"
)
```

Whichever way is chosen, the mask token must not occur in a valid position
of the data (the objective raises `ValueError`), and the collator's
`pad_token_id` only has to be a token of the vocabulary, since padding is
not attended to, noised or scored.

### Conversations of several turns

To train on every assistant turn of a conversation at once, mark the
assistant's tokens as targets and everything else as context. A template
with `{% generation %}` gives the mask directly
(`return_assistant_tokens_mask=True`, a transformers feature; it depends on
the template's markers, so check that the template of your model has them).
The example is then `input_ids` with `labels`, `-100` outside the
assistant's turns:

```python
conversation = [
    {"role": "user", "content": "repeat four five"},
    {"role": "assistant", "content": "four five"},
    {"role": "user", "content": "reverse four five"},
    {"role": "assistant", "content": "five four"},
]
encoded = tokenizer.apply_chat_template(
    conversation, return_dict=True, return_assistant_tokens_mask=True
)
multi_turn = {
    "input_ids": encoded["input_ids"],
    "labels": [
        token if assistant else -100
        for token, assistant in zip(encoded["input_ids"], encoded["assistant_masks"])
    ],
}
targets = [token for token in multi_turn["labels"] if token != -100]
assert tokenizer.decode(targets) == "four five <eot> five four <eot>"
```

Both answers are targets and are noised together, while the user turns
stay clean; the model fills in the first answer with the later turns in
view. At generation the earlier turns are given and only the last answer is
generated. To train in that form instead, split the conversation into one
prompt and response per assistant turn, with the earlier turns in the
prompt, taking each response as the difference of two renderings as
`prompt_and_completion` does.

<a id="the-model-and-the-loss"></a>

## The model, the method and the loss

A tiny LLaDA network, with the token ids of the tokenizer, and LLaDA's method
([Models and methods](../concepts/methods.md)). `llada_method` trains with
`MDLMObjective`, whose default normalisation divides the batch's
summed loss by its number of scored tokens. LLaDA's supervised fine-tuning
divides each sequence's loss by its own response length and averages over
the sequences; `normalization="sequence"` selects that form. The two agree
when every response has the same length, as with responses filled with EOS.
Dream's published SFT code weights each masked token by its context (CART)
instead of `1 / t` and divides by the number of masked tokens;
`MDLMObjective(cart_p=0.1, normalization="masked")` selects that form
([Dream's SFT loss](../models/llada-and-dream.md#presets-and-the-training-objective)).

```python
import torch

from dlmkit.methods import llada_method
from dlmkit.models import LLaDAModelLM
from dlmkit.models.llada._plain_configuration import LLaDAConfig
from dlmkit.objectives import MDLMObjective
from dlmkit.schedules import UniformTimeSampler
from dlmkit.training import DiffusionCollator


def tiny_model() -> LLaDAModelLM:
    torch.manual_seed(0)  # the same initial weights every time
    return LLaDAModelLM(
        LLaDAConfig(
            vocab_size=len(VOCABULARY),
            embedding_size=len(VOCABULARY),
            d_model=32,
            mlp_hidden_size=64,
            n_layers=2,
            n_heads=4,
            max_sequence_length=64,
            mask_token_id=tokenizer.mask_token_id,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    )


model = tiny_model()
method = llada_method(
    mask_token_id=tokenizer.mask_token_id,
    objective=MDLMObjective(
        UniformTimeSampler(eps=1e-3, low_discrepancy=False), normalization="sequence"
    ),
)
collate = DiffusionCollator(pad_token_id=tokenizer.pad_token_id)
batch = collate([fill_with_eos(example), multi_turn])
```

The prompt reaches the network clean. A forward hook on the network shows
what it is given in one training step: the context reaches it unchanged,
and the masks fall only on the response's positions.

```python
seen = {}


def record_input(module, args, kwargs, output) -> None:
    seen["x"] = kwargs["input_ids"]


hook = model.register_forward_hook(record_input, with_kwargs=True)
loss = method.loss(model, batch, generator=torch.Generator().manual_seed(0)).loss
hook.remove()

valid = batch["attention_mask"].bool()
context = valid & (batch["labels"] == -100)
response = valid & ~context
assert torch.equal(seen["x"][context], batch["input_ids"][context])
assert bool((seen["x"][response] == tokenizer.mask_token_id).any())
# Every position the noise masked is a response position.
new_masks = (seen["x"] == tokenizer.mask_token_id) & (
    batch["input_ids"] != tokenizer.mask_token_id
)
assert not bool((new_masks & ~response).any())
assert torch.isfinite(loss)
```

<a id="train-with-transformers-trainer"></a>

## Train with `DiffusionTrainer`

`DiffusionTrainer(model, method, args=...)` is transformers' `Trainer` with the
method's loss (extra `accelerate`;
[Training](../concepts/methods.md#training)). What matters:

- `data_collator=DiffusionCollator(...)`. It always returns
  `labels`, which `Trainer` needs to report `eval_loss`.
- `remove_unused_columns=False` for examples of `prompt_ids` and
  `completion_ids`: with the default, `Trainer` drops the dataset columns that
  the loss does not read before the collator sees them. Examples of
  `input_ids` and `labels` (the multi-turn form) pass with the default.
- The method computes the loss, so `compute_loss_func`, `compute_metrics` and
  label smoothing (`label_smoothing_factor`) are refused with `ValueError`
  when the trainer is built
  ([Batches and the collator](../concepts/data-and-training.md#batches-and-the-collator)).
- `StepSeedCallback` seeds each step's draws from the seed and the step
  ([Randomness](../concepts/data-and-training.md#randomness)).

The data: the user asks to repeat or reverse two to four numbers.

```python
import random


def make_examples(count: int, seed: int) -> list[dict[str, list[int]]]:
    draw = random.Random(seed)
    examples = []
    for _ in range(count):
        words = draw.choices(NUMBERS, k=draw.randint(2, 4))
        task = draw.choice(["repeat", "reverse"])
        answer = words if task == "repeat" else words[::-1]
        pair = prompt_and_completion(f"{task} {' '.join(words)}", " ".join(answer))
        examples.append(fill_with_eos(pair))
    return examples


train_examples = make_examples(64, seed=0)
eval_examples = make_examples(16, seed=1)
```

Training with an evaluation loss every four steps:

```python extra=accelerate
import tempfile

from transformers import TrainingArguments

from dlmkit.training import DiffusionTrainer, StepSeedCallback


def train(directory: str, *, evaluate: bool, max_steps: int = 16) -> DiffusionTrainer:
    arguments = TrainingArguments(
        directory,
        max_steps=max_steps,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        learning_rate=1e-2,
        eval_strategy="steps" if evaluate else "no",
        eval_steps=4,
        logging_steps=4,
        save_strategy="no",
        use_cpu=True,
        report_to=[],
        disable_tqdm=True,
        # Keep prompt_ids and completion_ids for the collator.
        remove_unused_columns=False,
    )
    trainer = DiffusionTrainer(
        tiny_model(),
        method,
        args=arguments,
        train_dataset=train_examples,
        eval_dataset=eval_examples if evaluate else None,
        data_collator=collate,
        callbacks=[StepSeedCallback()],
    )
    trainer.train()
    return trainer


with tempfile.TemporaryDirectory() as directory:
    trainer = train(directory, evaluate=True)
evaluations = [entry for entry in trainer.state.log_history if "eval_loss" in entry]
assert [entry["step"] for entry in evaluations] == [4, 8, 12, 16]
```

The step seeds make the training independent of the evaluation: the same
run of two epochs without `eval_dataset` reaches the same weights bit for
bit. (Without `StepSeedCallback` it does not: the evaluation draws its noise
from the default generator, which the later training steps then continue
from; checked once by hand.)

```python extra=accelerate
with tempfile.TemporaryDirectory() as directory:
    without_evaluation = train(directory, evaluate=False)
for a, b in zip(
    trainer.model.parameters(), without_evaluation.model.parameters(), strict=True
):
    assert torch.equal(a, b)
```

`eval_loss` is the objective's loss on the evaluation batches, computed in
evaluation mode with the default generator; it depends on how the data is
batched and is not a likelihood
([Validation losses](../concepts/data-and-training.md#validation-losses-and-the-held-out-batch-one-loss)).
To run evaluation tasks during training instead (a likelihood bound,
generation scored by a function of yours), use `EvaluationTrainerCallback`
([With transformers' `Trainer`](../concepts/evaluation/index.md#with-transformers-trainer)).

To save and resume, give `TrainingArguments` a `save_strategy` and resume
with `trainer.train(resume_from_checkpoint=...)`; the conditions for a
resumed run to continue an uninterrupted one bit for bit are in
[Resumable training](../concepts/data-and-training.md#resumable-training).

### Generate an answer

Generation takes the prompt as rendered for training, with
`add_generation_prompt=True`, and a canvas of the response length.
`LLaDASampler` does not stop early at EOS
([Prompts](../concepts/samplers.md#prompts)), so the answer is cut at the
first token that ends it: here the template's end of turn `<eot>` or EOS,
whichever comes first (a model may emit EOS without `<eot>`). Which tokens
end an answer depends on your template: find its end-of-turn token (some
templates use EOS itself) and cut at each of them.

```python extra=accelerate
from dlmkit.samplers import LLaDASampler

prompt = torch.tensor([prompt_and_completion("repeat one two", "")["prompt_ids"]])
out = LLaDASampler(num_steps=RESPONSE_LENGTH).sample(
    method.bind(trainer.model),
    prompt_ids=prompt,
    seq_len=prompt.shape[1] + RESPONSE_LENGTH,
    generator=torch.Generator().manual_seed(0),
)
response = out.tokens[0, prompt.shape[1] :].tolist()
stop_ids = {EOT, tokenizer.eos_token_id}
end = next((i for i, token in enumerate(response) if token in stop_ids), len(response))
answer = response[:end]
assert not stop_ids & set(answer)
print(tokenizer.decode(answer))
```

The model above is tiny and trained for sixteen steps; its answers are not
expected to be right, and the block shows the calls.

## LoRA with PEFT

The PEFT API is used as it is (extra `peft`): `get_peft_model` with the
network's layer names as `target_modules` (in LLaDA's blocks `q_proj`,
`k_proj`, `v_proj`, `attn_out`, `ff_proj`, `up_proj` and `ff_out`, the last
also the name of the output layer; in Dream `q_proj`, `k_proj`, `v_proj`,
`o_proj`, `gate_proj`, `up_proj`, `down_proj` and `lm_head`;
[PEFT](../concepts/data-and-training.md#peft)). The method takes the PEFT
model as it takes the model. Only the adapter's weights
are trained, and `save_pretrained` writes the adapter alone. Here the
training is a plain loop over collated batches.

```python extra=peft
import tempfile

from peft import LoraConfig, PeftModel, get_peft_model

from dlmkit.samplers import LLaDASampler

base = tiny_model()
with tempfile.TemporaryDirectory() as directory:
    base.save_pretrained(f"{directory}/base")
    lora = get_peft_model(
        base, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"])
    )
    trainable = [name for name, p in lora.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in name for name in trainable)

    optimizer = torch.optim.AdamW(
        (p for p in lora.parameters() if p.requires_grad), lr=1e-2
    )
    draws = torch.Generator().manual_seed(0)
    for step in range(4):
        batch = collate(train_examples[8 * step : 8 * (step + 1)])
        loss = method.loss(lora, batch, generator=draws).loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    lora.save_pretrained(f"{directory}/adapter")  # the adapter alone
    reloaded = PeftModel.from_pretrained(
        LLaDAModelLM.from_pretrained(f"{directory}/base"),
        f"{directory}/adapter",
    )

lora.eval()
batch = collate(eval_examples)
with torch.no_grad():
    before = method.loss(lora, batch, generator=torch.Generator().manual_seed(1)).loss
    after = method.loss(
        reloaded, batch, generator=torch.Generator().manual_seed(1)
    ).loss
assert torch.equal(before, after)

# A sampler takes the bound PEFT model as it takes the bound model.
prompt = torch.tensor([prompt_and_completion("repeat one two", "")["prompt_ids"]])


def generate(model) -> torch.Tensor:
    out = LLaDASampler(num_steps=RESPONSE_LENGTH).sample(
        method.bind(model),
        prompt_ids=prompt,
        seq_len=prompt.shape[1] + RESPONSE_LENGTH,
        generator=torch.Generator().manual_seed(0),
    )
    return out.tokens


assert torch.equal(generate(reloaded), generate(lora))
merged = reloaded.merge_and_unload()  # a LLaDAModelLM again
assert isinstance(merged, LLaDAModelLM)
```

To train with `DiffusionTrainer`, pass the PEFT model in the place of the
model, with the arguments of the previous section. This page's training was
run that way by hand (transformers 5.26.0, PEFT 0.22.0: evaluation losses
reported, only the LoRA weights changed); the block above is a plain loop.

## With a real model

- **Response length.** With responses filled with EOS, choose the length
  long enough for the responses you keep, and generate with a canvas of the
  same length; `fill_with_eos` above refuses a longer response rather than
  cutting it.
- **Maximum length and truncation.** The collator neither truncates nor
  checks lengths: it pads to the longest example of the batch. Drop or cut
  long examples yourself before collating, keeping prompt and response
  within the network's `max_position_embeddings`. A response cut before its
  end-of-turn token trains the model on answers that do not end.
- **Padding side.** The collator always pads on the right, whatever the
  tokenizer's `padding_side`. For generation, a batch of prompts of
  different lengths is left-padded and marked with `attention_mask`
  ([Padding](../concepts/samplers.md#padding)).
- **The template.** Decode what the data marks as targets, as the examples
  above do, and check that it is the assistant's text with its end-of-turn
  token, and that the prompt rendered with `add_generation_prompt=True` is
  a prefix of the full conversation.

## What this guide does not cover

- **TRL's `SFTTrainer`.** In TRL 1.19.0, its ordinary training path
  computes the loss itself from the model's outputs, and knows nothing of a
  `DiffusionMethod`: by default the
  negative log-probability of each next token (the labels shifted by one
  position, the autoregressive loss), or `compute_loss_func` applied to the
  model's outputs. (Other configurations, such as its DeepSpeed sequence
  parallelism, take another path.) This comes from reading that version's
  source, not from a run. Use `DiffusionTrainer` as above.
- **Published weights.** The steps above were run on a tiny random model
  only. What [Validation](../validation/overview.md) records for fine-tuning
  published weights is one 4-bit LoRA training step on LLaDA-8B-Instruct and
  on Dream-v0-Instruct-7B, and one QLoRA fine-tuning of LLaDA-8B-Instruct on
  4 x 4 Sudoku pairs, whose adapter, saved and loaded back, reproduced the
  logits and the generated tokens bit for bit. Those runs were made with
  earlier releases, whose model held the method. The last one shows the
  fine-tuning path works at real size, not reasoning ability
  ([QLoRA fine-tuning of LLaDA-8B-Instruct](../validation/by-use.md#qlora-fine-tuning-of-llada-8b-instruct)).
  Real-size LoRA training on Dream and on the models other than
  LLaDA-8B-Instruct is listed as not verified there. Fine-tuning a published
  model on chat data or on conversations of several turns, and the quality
  of a fine-tuned chat model, have not been verified.
- **Recipes of other published models.** Which response padding, time
  distribution and normalisation each publisher used is not covered here;
  the objectives of the presets, the options for LLaDA's and Dream's SFT losses
  and what they do not express are on
  [LLaDA and Dream](../models/llada-and-dream.md#presets-and-the-training-objective).
  Dream's SFT loss was compared with the publisher's training code by
  reading it; no training run was made with it.
