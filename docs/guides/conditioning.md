# Train a conditional method

This guide trains a model conditioned on an input besides the tokens, here a
class label, using only DLMKit's public API. The same steps apply to any
per-row input a method needs (a guidance signal, a task id). You write four
parts, train with a plain loop, transformers' `Trainer` and Lightning,
predict and sample with the label, and save and reload. The test suite runs
the plain Python blocks in order. Each extra's tests run its blocks after the
preceding plain Python blocks and preceding blocks of the same extra, in a
separate namespace for the page and extra.

It builds on [Try a new method from training](new-method.md), which
introduces objectives, samplers and networks one at a time.

## The parts

A label has to reach the network in every call. Four parts carry it:

| Part | What it does |
|---|---|
| A subclass of `DiffusionState` with a `label` field | The state that `model.predict` receives |
| A network with `state_type` and `state_inputs` | Reads that state class; `state_inputs` maps a network argument to a state field, so `predict` passes `class_labels=state.label` |
| An objective with a `label` parameter and the same `state_type` | Receives the batch's labels from the model's training `forward` and builds labelled states |
| A sampler that builds labelled states | Generation with a label of each row |

The model checks at assembly that the network and the objective name the same
`state_type`; the built-in objectives build plain `DiffusionState`s and are
refused with this network.

The data makes the label matter: class 0 counts up through eight letters,
class 1 counts down, from a random first letter. Given only the first letter,
a model that reads the label knows the second; one that does not is right at
most half of the time.

```python
from dataclasses import dataclass, field
from typing import cast

import torch
from torch import Tensor, nn
from transformers import AutoConfig, AutoModel, PreTrainedConfig

from dlmkit.models import DiffusionNetwork, NetworkOutput
from dlmkit.types import DiffusionState

LETTERS, LENGTH, CLASSES = 8, 8, 2  # token ids 0..7; the mask token is id 8


def letters(labels: Tensor, generator: torch.Generator) -> Tensor:
    """Count up (label 0) or down (label 1) from a random first letter."""
    start = torch.randint(0, LETTERS, (labels.shape[0], 1), generator=generator)
    step = 1 - 2 * labels[:, None]
    return (start + step * torch.arange(LENGTH)) % LETTERS


@dataclass
class LabeledState(DiffusionState):
    """A state with each row's class label ([B] long); None asks the
    network for its unconditional prediction."""

    label: Tensor | None = field(default=None, kw_only=True)


class LabelNetConfig(PreTrainedConfig):
    model_type = "label_conv_net"

    def __init__(
        self, vocab_size=LETTERS + 1, num_classes=CLASSES, hidden_size=32, **kwargs
    ):
        self.vocab_size = vocab_size
        self.num_classes = num_classes
        self.hidden_size = hidden_size
        super().__init__(**kwargs)


class LabelNet(DiffusionNetwork):
    """Token, position and label embeddings and two convolutions along the
    sequence. An illustration; it ignores the time."""

    config_class = LabelNetConfig
    reads_time = False
    capabilities = ()
    state_type = LabeledState
    state_inputs = {"class_labels": "label"}  # argument <- state field

    def __init__(self, config: LabelNetConfig) -> None:
        super().__init__(config)
        self.vocab_size = config.vocab_size
        width = config.hidden_size
        self.tokens = nn.Embedding(config.vocab_size, width)
        self.positions = nn.Embedding(LENGTH, width)
        # The last row is the unconditional ("no label") embedding.
        self.labels = nn.Embedding(config.num_classes + 1, width)
        self.mix = nn.ModuleList(
            nn.Conv1d(width, width, kernel_size=3, padding=1) for _ in range(2)
        )
        self.head = nn.Linear(width, config.vocab_size)
        self.post_init()

    def forward(
        self,
        input_ids=None,
        timestep=None,
        attention_mask=None,
        class_labels=None,
        **kwargs,
    ):
        batch, length = input_ids.shape
        device = input_ids.device
        if class_labels is None:
            class_labels = torch.full((batch,), self.config.num_classes, device=device)
        h = (
            self.tokens(input_ids)
            + self.positions(torch.arange(length, device=device))
            + self.labels(class_labels)[:, None, :]
        )
        for conv in self.mix:
            h = h + torch.relu(conv(h.transpose(1, 2))).transpose(1, 2)
        return NetworkOutput(logits=self.head(h))


AutoConfig.register("label_conv_net", LabelNetConfig, exist_ok=True)
AutoModel.register(LabelNetConfig, LabelNet, exist_ok=True)
```

The objective is MDLM's loss on labelled states. Its `forward` names
`label` after the parameters every objective has, so the model's training
`forward` passes it a `label` keyword (the rule is in
[Extra inputs in training](#extra-inputs-in-training)). It corrupts with
the process, copies the noisy state into a `LabeledState` with the labels,
and predicts.

```python
from dlmkit.functional.masked import masked_nll, mdlm_weight
from dlmkit.objectives import (
    DenoisingModel,
    Objective,
    check_target_mask,
    keep_context,
    scored_positions,
)
from dlmkit.protocols import HasMaskingSchedule
from dlmkit.registry import register
from dlmkit.schedules import UniformTimeSampler
from dlmkit.types import LossOutput


@register("class_conditional_mdlm")
class ClassConditionalMDLM(Objective):
    """MDLM's loss on states that carry the batch's class labels."""

    requires = (HasMaskingSchedule,)
    requires_prediction = ("log_probs",)
    state_type = LabeledState  # must be the network's

    def __init__(self) -> None:
        super().__init__()
        self.time_sampler = UniformTimeSampler()

    def forward(
        self,
        model: DenoisingModel,
        input_ids: Tensor,
        attention_mask: Tensor | None = None,
        *,
        generator: torch.Generator | None = None,
        target_mask: Tensor | None = None,
        label: Tensor | None = None,
    ) -> LossOutput:
        check_target_mask(target_mask, input_ids)
        process = cast(HasMaskingSchedule, model.process)
        scored = scored_positions(attention_mask, target_mask)
        t = self.time_sampler.sample(
            input_ids.shape[0], device=input_ids.device, generator=generator
        )
        noisy = model.process.corrupt(
            input_ids, t, attention_mask=attention_mask, generator=generator
        ).state
        state = LabeledState(
            x=noisy.x, t=noisy.t, attention_mask=noisy.attention_mask, label=label
        )
        state = keep_context(state, input_ids, target_mask)
        log_probs = model.predict(state).log_probs
        assert log_probs is not None  # guaranteed by requires_prediction
        weight = mdlm_weight(process.schedule.alpha(t), process.schedule.alpha_prime(t))
        nll = masked_nll(log_probs, input_ids, state.x, process.mask_token_id, scored)
        count = input_ids.numel() if scored is None else int(scored.sum())
        return LossOutput(loss=(weight * nll).sum() / count)
```

It keeps context positions (`target_mask`, labels of `-100`) clean as the
[worked example](new-method.md#write-the-component) does. Like that
example, a real objective should also refuse a batch with no scored token
and a valid position that holds the mask token.

## Assemble and train

The built-in `MDLMObjective` builds `DiffusionState`s, which this network
cannot read, so the model refuses the pair when it is built:

```python
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models import DiffusionLanguageModel, mdlm_config

try:
    DiffusionLanguageModel(mdlm_config(network=LabelNetConfig()))
except IncompatibleComponentsError as error:
    refusal = str(error)
else:
    raise AssertionError("the built-in objective was accepted")
assert "LabelNet reads LabeledState but MDLMObjective builds DiffusionState" in refusal

torch.manual_seed(0)  # the network's initial weights
model = DiffusionLanguageModel(
    mdlm_config(network=LabelNetConfig(), objective=ClassConditionalMDLM())
)
```

Training passes the labels to `forward` as the keyword `label`; the model
hands it to the objective.

```python
data = torch.Generator().manual_seed(0)
draws = torch.Generator().manual_seed(1)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
for step in range(150):
    labels = torch.randint(0, CLASSES, (32,), generator=data)
    output = model(input_ids=letters(labels, data), label=labels, generator=draws)
    optimizer.zero_grad()
    output.loss.backward()
    optimizer.step()

# A keyword the objective does not take is refused, not dropped.
try:
    model(input_ids=letters(labels, data), label=labels, guidance=labels)
except TypeError as error:
    refusal = str(error)
else:
    raise AssertionError("the keyword was accepted")
assert "ClassConditionalMDLM.forward does not take 'guidance'" in refusal
```

## Predict with the label

`model.predict` takes a `LabeledState`; the prediction call of `forward`
(with `timestep`) takes the same field as a keyword. Given only the first
letter, the trained model predicts the second from the label, and the other
label gives the other direction:

```python
model.eval()
labels = torch.arange(16) % CLASSES
clean = letters(labels, torch.Generator().manual_seed(2))
x = torch.full_like(clean, LETTERS)  # all masks ...
x[:, 0] = clean[:, 0]  # ... but the first letter
t = torch.full((16,), 0.99)


def second_letter(label: Tensor) -> Tensor:
    log_probs = model.predict(LabeledState(x=x, t=t, label=label)).log_probs
    return log_probs[:, 1].argmax(-1)


assert torch.equal(second_letter(labels), clean[:, 1])
assert not bool((second_letter(1 - labels) == clean[:, 1]).any())
same = model(input_ids=x, timestep=t, label=labels).log_probs
assert torch.equal(same, model.predict(LabeledState(x=x, t=t, label=labels)).log_probs)
```

The smoke test above holds for these seeds; the tests check the same
property after training through `forward`, `Trainer` and Lightning.

## Sample with the label

The built-in samplers build plain `DiffusionState`s, so `predict` refuses
their states for this network (`TypeError: LabelNet reads LabeledState, got
DiffusionState`). Write the loop: this sampler reveals the positions left to
right, an equal share per step, each drawn from the prediction for its row's
label. Its labels are a constructor argument, a JSON value, as a registered
component's arguments must be.

```python
from dlmkit.functional import sample_categorical
from dlmkit.samplers import Canvas, Sampler, SamplerOutput, SamplingModel


@register("class_conditional_unmasking")
class ClassConditionalSampler(Sampler):
    """Reveal the positions left to right, an equal share per step, drawn
    from the prediction for each row's label. An illustration."""

    requires = (HasMaskingSchedule,)
    requires_prediction = ("log_probs",)

    def __init__(self, labels: list[int], num_steps: int = 4) -> None:
        self.labels = list(labels)
        self.num_steps = num_steps

    def generate(
        self,
        model: SamplingModel,
        canvas: Canvas,
        *,
        generator: torch.Generator | None = None,
    ) -> SamplerOutput:
        if canvas.batch_size != len(self.labels):
            raise ValueError(f"{len(self.labels)} labels for {canvas.batch_size} rows")
        process = cast(HasMaskingSchedule, model.process)
        label = torch.tensor(self.labels, device=canvas.device)
        shape = (canvas.batch_size, canvas.seq_len)
        x = model.process.sample_prior(shape, device=canvas.device, generator=generator)
        share = -(-canvas.seq_len // self.num_steps)  # ceiling division
        for step in range(self.num_steps):
            masked = x == process.mask_token_id
            t = process.schedule.time_at_masked_fraction(masked.float().mean(-1))
            log_probs = model.predict(LabeledState(x=x, t=t, label=label)).log_probs
            assert log_probs is not None  # guaranteed by requires_prediction
            draws = sample_categorical(log_probs, generator=generator)
            reveal = torch.zeros(shape, dtype=torch.bool, device=canvas.device)
            reveal[:, step * share : (step + 1) * share] = True
            x = torch.where(reveal & masked, draws, x)
        return SamplerOutput(tokens=x, nfe=self.num_steps)


out = model.generate(
    sampler=ClassConditionalSampler(labels=[0, 1, 0, 1], num_steps=LENGTH),
    batch_size=4,
    seq_len=LENGTH,
    generator=torch.Generator().manual_seed(3),
)
assert out.tokens.shape == (4, LENGTH) and not bool((out.tokens == LETTERS).any())
```

## Save and reload

The network and the objective are written to `config.json` as any user
component is ([Save and reload](new-method.md#save-and-reload)): whoever
loads the model imports the module that defines and registers them first,
or the model is shared together with that module
([Share a model that holds your components](new-method.md#5-share-a-model-that-holds-your-components)).

```python
import tempfile

with tempfile.TemporaryDirectory() as directory:
    model.save_pretrained(directory)
    reloaded = DiffusionLanguageModel.from_pretrained(directory)
assert isinstance(reloaded.network, LabelNet)
assert isinstance(reloaded.objective, ClassConditionalMDLM)
state = LabeledState(x=x, t=t, label=labels)
assert torch.equal(reloaded.predict(state).log_probs, model.predict(state).log_probs)
```

## Extra inputs in training

The model's training `forward` (without `timestep`) treats a keyword it does
not name itself as a model-specific input, as transformers models do: it
passes the keyword to the objective's `forward`, which must name it as a
parameter that can be passed by keyword (`label` above). The objective's
first three positional parameters (the model, the tokens, the validity mask),
`generator` and `target_mask` are filled by the model and do not count, nor
does a `**kwargs` parameter. Any other keyword raises `TypeError`, naming the
objective, the keyword and the keywords the objective takes. With
`timestep`, `forward` predicts, and the same keywords are fields of the state
the network reads (`state_type`), as before.

So a batch key reaches the objective when the training framework puts it in
the call:

- **Collator.** `DiffusionLanguageModelCollator` keeps only `input_ids`,
  `attention_mask` and `labels` (the target tokens, not the class) and drops
  other keys. Wrap it and add the key to the batch it returns, as below.
  (transformers' `default_data_collator` renames a `label` key to `labels`,
  which `forward` reads as the target tokens; do not use it for this.)
- **`Trainer`.** It calls `model(**batch)`. With the default
  `remove_unused_columns=True` it drops the dataset columns that the model's
  `forward` does not name, keeping `label`, `label_ids` and
  `TrainingArguments.label_names`; the model's `forward` names its extra
  inputs only as `**state_fields`. A column named `label` or `label_ids`, or
  listed in `TrainingArguments.label_names`, is therefore kept. Other names
  that `forward` does not name, such as `class_id` when it is not in
  `label_names`, are dropped before the collator unless you pass
  `TrainingArguments(remove_unused_columns=False)`. The tests run both cases
  with a map-style PyTorch dataset. The `datasets.Dataset` column-removal
  path uses the same signature-column list, as read from the transformers
  source; it has not been run here.
- **Lightning.** `DiffusionLanguageModule` calls `model(**batch,
  generator=...)` with the whole batch, so a key in the batch reaches
  `forward`.

```python extra=accelerate
from transformers import Trainer, TrainingArguments

from dlmkit.training import DiffusionLanguageModelCollator, StepSeedCallback

collate = DiffusionLanguageModelCollator(pad_token_id=0)


def collate_with_label(examples):
    batch = collate(examples)  # input_ids, attention_mask, labels
    batch["label"] = torch.tensor([example["label"] for example in examples])
    return batch


generator = torch.Generator().manual_seed(4)
classes = torch.randint(0, CLASSES, (64,), generator=generator)
examples = [
    {"input_ids": row.tolist(), "label": int(label)}
    for row, label in zip(letters(classes, generator), classes)
]
with tempfile.TemporaryDirectory() as directory:
    arguments = TrainingArguments(
        directory,
        max_steps=4,
        per_device_train_batch_size=16,
        learning_rate=1e-2,
        use_cpu=True,
        report_to=[],
        disable_tqdm=True,
        # Not needed for label, label_ids, or names in label_names; needed for
        # other columns that forward does not name.
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=examples,
        data_collator=collate_with_label,
        callbacks=[StepSeedCallback()],
    )
    trainer.train()
```

```python extra=lightning
import lightning as L

from dlmkit.training import DiffusionLanguageModelCollator, DiffusionLanguageModule

collate = DiffusionLanguageModelCollator(pad_token_id=0)
generator = torch.Generator().manual_seed(5)
batches = []
for _ in range(4):
    classes = torch.randint(0, CLASSES, (16,), generator=generator)
    batch = collate([{"input_ids": row} for row in letters(classes, generator)])
    batch["label"] = classes  # the collator keeps only the token inputs
    batches.append(batch)

module = DiffusionLanguageModule(model, seed=0, learning_rate=1e-2)
with tempfile.TemporaryDirectory() as directory:
    trainer = L.Trainer(
        max_steps=4,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        default_root_dir=directory,
    )
    # Any iterable of batches, such as a DataLoader whose collate_fn adds the
    # label; validation batches carry it too.
    trainer.fit(module, iter(batches), iter(batches[:1]))
```

## What this does not cover

- The built-in samplers, and the evaluation tasks that sample or predict
  (`UnconditionalGeneration`, the likelihood bounds), build plain
  `DiffusionState`s, so they cannot drive this network; `predict` refuses
  their states. `HeldOutBatchOneLoss` calls the model's `forward` with the
  tokens (and their `labels`) only, so the objective above computes its loss
  there without class labels. The sampler refusal is tested with a built-in
  sampler. The evaluation-task behaviour above is based on reading the code,
  not an execution of those tasks with this network. GPU, distributed
  training, and dependency lower bounds were not verified for this example.
- Classifier-free guidance (dropping labels in training, mixing the
  conditional and unconditional predictions in sampling) is not shown; the
  network's unconditional row (`label=None`) is where it would start.
- What else the closed sets of names allow, and their limits, is in
  [Extension points](new-method.md#extension-points).
