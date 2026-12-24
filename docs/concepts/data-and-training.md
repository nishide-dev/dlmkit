# Data and training

This page covers the data functions and the collator, and how a model is trained: batches, randomness, Lightning, PEFT, `device_map` and quantization. It is for readers who prepare data or set up a training run.

## Data

Status: implemented (first released in 0.1.0; later additions are noted where they are described)

DLMKit neither holds nor distributes datasets. Data is referred to by Hub id and revision, and read with `datasets` (extra `datasets`). What the library holds is the preprocessing that is part of a method's definition (tokenisation conventions, how sequences are packed, the special tokens added, lengths), as pure functions, and a collator. Nothing that adds noise is provided (noise is added by the model's objective, with an explicit generator).

| Name | Contents |
|---|---|
| `pack_documents(documents, block_size, *, separator_id=None, bos_id=None, eos_id=None)` | Appends `separator_id` after each document, concatenates the documents in order into one stream, cuts it into pieces of `block_size` minus the number of frame tokens, and puts `bos_id` before and `eos_id` after each piece. The remainder short of a last piece is dropped and counted (`documents`, `tokens`, `dropped` of `Packed`). A pure function that uses only the standard library; apart from that, it neither loses nor duplicates tokens (the tests check this as a property) |
| `truncate_and_pad(rows, max_length, *, pad_id=0)` | Cuts the rows as stored (without adding tokens) at `max_length`, pads the right with `pad_id`, and adds `attention_mask` (1 and 0) |
| `packing_map(block_size, *, column="input_ids", ...)` | `pack_documents` as a function for `datasets.Dataset.map(..., batched=True)`. It packs per batch, so the remainder is dropped per batch, and the result depends on `batch_size` |
| `tokenize_documents(tokenizer, texts)` | Tokenisation without adding special tokens (a transformers tokenizer or a `tokenizers.Tokenizer`). The tokens a method adds are added by the packing functions |
| `load_hub_dataset(repo_id, *, revision, split, **kwargs)` | Passes to `datasets.load_dataset`, requiring the revision to be a full commit id (extra `datasets`). The cache, streaming, tokens and so on are as in `datasets` |
| `DiffusionLanguageModelCollator(pad_token_id)` | Right-pads examples into a training batch (["Batches and the collator"](#batches-and-the-collator)). Also available as `dlmkit.training.DiffusionLanguageModelCollator` |
| `ShuffledBatches(dataset, batch_size, *, seed, collate_fn=None, drop_last=True)` (since 0.2.7) | Training batches of a map-style dataset in a seeded order per epoch, with the epoch and the position in its state (`state_dict`, `load_state_dict`), so that a resumed Lightning run reads the batches of an uninterrupted one (["Resumable training"](#resumable-training)) |
| `text8_sequences(corpus, split, *, seq_len=256)`, `encode_text8`, `decode_text8`, `TEXT8_*` (since 0.1.2) | The text8 conventions. The 27 characters are ids 0–26 and the mask is 27 (vocabulary 28); the corpus is split in order into 90 million training, 5 million validation and 5 million test characters, and each split is cut into pieces of `seq_len` by `pack_documents` without adding anything (the remainder is dropped). Only the size of the corpus is checked; the content is checked by the caller against `TEXT8_SHA256`. The encoding is returned as `bytes` (one byte per character), using only the standard library |
| `sudoku_symmetry(puzzle, solution, *, generator=None)` (since 0.1.2) | Draws one Sudoku symmetry (a transpose with probability 1/2, permutations of the bands and of the rows within a band, of the stacks and of the columns within a stack, a relabelling of the digits) and applies the same one to the puzzle and the solution (the augmentation of HRM, Wang et al. (2025)). The tests check that each map sends rows, columns and boxes to rows, columns and boxes, so a solved board maps to a solved board, and the given digits map to the same number of given digits |
| `balanced_subset(ratings, count, *, edges=(0, 5, 20, 50), exclude=(), generator=None)` (since 0.1.2) | The indices of rows drawn in equal numbers from difficulty intervals (the shortfall of an interval drawn uniformly from the rest). The default intervals are the `rating` intervals that Helbling et al. (2026) used on Sudoku-Extreme |
| `SudokuCollator(*, digit_token_ids, symmetry_probability=0.0, generator=None)` (since 0.1.2) | Turns Sudoku examples (`puzzle` and `solution`) into `input_ids` of the solution's tokens and `labels` with the given digits as context (`-100`). Applies `sudoku_symmetry` with probability `symmetry_probability` |

### Packing per method

The packing rule of each method. Which packing the training of each published model used is undecided. The MDLM, SEDD and SEDD no-EOS rules give the same sequences and counts on fixed inputs as the reference functions of the [recorded reference outputs](../validation/reference-outputs.md); ELF's has no reference function. What is checked and what is not verified for each method is in [Validation](../validation/reference-outputs.md#packing-rules-per-method).

| Method | Rule | How to write it in DLMKit |
|---|---|---|
| MDLM (OpenWebText) | Encode with the GPT-2 tokenizer without adding special tokens, append EOS (50256) after each document, concatenate, cut into pieces of 1,022 tokens, and put BOS and EOS (both 50256) before and after. Length 1,024 | `pack_documents(docs, 1024, separator_id=50256, bos_id=50256, eos_id=50256)` |
| SEDD (small) | Append EOS after each document, concatenate, and cut at 1,024. Nothing is put before or after | `pack_documents(docs, 1024, separator_id=50256)` |
| SEDD no-EOS (BD3-LM's `sedd-noeos-owt`) | Concatenate without adding anything, and cut at 1,024 | `pack_documents(docs, 1024)` |
| ELF | Rows stored tokenised with the T5 tokenizer are cut at 1,024 as they are, the right is padded with id 0, and the marks of valid positions become `attention_mask`. EOS remains if it is in the stored row (it is not added) | `truncate_and_pad(rows, 1024, pad_id=0)` |

MDLM's own data processing drops the remainder per group of documents (the grouping depends on the loading batches and the processes); `pack_documents` drops only the last remainder of one stream, and `packing_map` drops per batch, so neither reproduces MDLM's grouping. SEDD's training packing is undecided: the SEDD rule is that of an exploratory comparison on WikiText-103. The SEDD no-EOS rule is BD3-LM's validation rule; if the settings of BD3-LM's training script are followed, the training data has EOS between documents and nothing before or after (the SEDD rule), but the publisher's code reads a cache if there is one, so the data actually used in training is not verified.

### Why the collator is in `dlmkit.data`

The collator (`DiffusionLanguageModelCollator`) depends on neither Lightning nor transformers, and it decides the form of the data (the dict of training inputs), so it is in `dlmkit.data` with the packing functions. The same class is also available from `dlmkit.training`.

## Training and integrations

Status: implemented (first released in 0.1.0; later additions are noted where they are described)

Since the loss is inside `forward`, transformers' `Trainer` can be used without subclassing, and the gradients are synchronised under distributed mechanisms such as DDP (which wrap `forward`).

The loss normalisation contract is the usual one. Each `forward` returns the mean per target token of its batch. Gradient accumulation and distributed training (`Trainer`, Lightning, DDP) average these per-batch means with equal weights. When the batches have different numbers of target tokens, this is not one mean over all the target tokens of the optimisation step (`test_accumulated_micro_batches_average_their_means` pins the gradient for two micro-batches with 2 and 24 targets). The training utilities are in `dlmkit.training`, and every name is imported on first use (`import dlmkit.training` imports neither Lightning nor transformers). What is not verified for training (Lightning's FSDP and DeepSpeed, multi-GPU training, `push_to_hub`, bitsandbytes in CI) is listed under [Not verified](../validation/overview.md#not-verified) in Validation.

### Batches and the collator

A training batch is the composed model's dict of training inputs: `input_ids`, and optionally `attention_mask` and `labels` (the three kinds of position of [Prediction and loss](model.md#prediction-and-loss)). `DiffusionLanguageModelCollator(pad_token_id)` (in `dlmkit.data`, also available from `dlmkit.training`; [Data](#data)) right-pads examples into a batch. It can be used both as `Trainer`'s `data_collator` and as `DataLoader`'s `collate_fn`.

- An example is either `input_ids` (optionally with `labels` of the same length) or a pair of `prompt_ids` and `completion_ids`; the latter makes the prompt context (labels `-100`). An example with neither labels nor a prompt uses its own tokens as labels.
- A key whose value is `None` counts as absent. One `datasets.Dataset` that holds examples of several forms gives every row every column, with `None` where the example has none; its rows give the batches of the same examples written without those keys, bit for bit. The rule holds for any mapping, so an example that was refused or failed only because of a key given as `None` is now read by its other keys: `input_ids` beside a `prompt_ids` or `completion_ids` of `None` (refused before as an incomplete prompt form) is a plain sequence, and `labels` of `None` (a `TypeError` before) are no labels. Refusals are the same as for the examples without those keys; the message of an example without token ids also names the keys given as `None` (a label-length mismatch gives the usual length error). `tests/extras/datasets/test_collator_datasets.py` checks each pair of forms and all three, through the collator and a `DataLoader`, and `tests/extras/accelerate/test_plain_trainer.py` through the composed model's `Trainer` and `DiffusionTrainer`.
- **A `labels` column of `None` does not restrict the loss.** An example whose `labels` are `None` (for instance, by mistake, every row of a dataset) trains on all of its own tokens, as if it had no `labels`: no position is context.
- A `None` inside a sequence is not an absent key. The collator converts each token with `int()`; what `int()` refuses (`None`, a NaN, a string, an infinity) raises the same type of error as before, now naming the key and the example. Nothing else is validated: a finite float is truncated.
- Read such a dataset in `datasets`' default format. Under `with_format("torch")`, the tests cover rows indexed one at a time (`dataset[i]`), not a batch read by a `DataLoader`: there `datasets` 5.2.0 itself fails to read a batch whose first row has `None` in a column that a later row fills, before the collator is called.
- `attention_mask` is 1 and 0 in the transformers convention, and the labels of padding are `-100`.
- `labels` are always included, because `Trainer` computes the evaluation loss (`eval_loss`) only when every name in `TrainingArguments.label_names` (by default `["labels"]`, read from the arguments of `forward`) is in the batch. Labels equal to the tokens (with `-100` only at padding) give the same training as a batch without labels (every valid position is a target; `tests/models/test_golden_tiny.py` checks that the golden losses match bit for bit with and without labels). A custom collator must include `labels` too (equal to `input_ids`, with `-100` at padding); otherwise `Trainer.evaluate` returns no loss.
- `Trainer` drops the columns that `forward` does not name, so for examples of `prompt_ids` and `completion_ids`, pass `TrainingArguments(remove_unused_columns=False)`.
- A batch may also hold an input that the objective takes besides the tokens, such as a class label: the model's training `forward` passes a keyword it does not name itself to the objective, whose `forward` must name it ([Prediction and loss](model.md#prediction-and-loss)). The collator drops keys other than the token inputs, so wrap it and add the key to the batch it returns. `Trainer` keeps a column named `label` or `label_ids` (or one of `TrainingArguments.label_names`) and drops any other name that `forward` does not name before the collator sees it, unless `remove_unused_columns=False`. The Lightning module passes the whole batch to `forward`. [Train a conditional method](../guides/conditioning.md) has both.

Further rules:

- A collator batch is training input, so it cannot be passed to a prediction (`forward` with `timestep`) expanded as `model(**batch, timestep=...)`. A prediction rejects `labels` with `ValueError`. To a prediction, pass `input_ids` or `latents`, `timestep`, optionally `attention_mask`, and the state fields the network reads, and do not pass `labels` or `generator`.
- The loss is inside the composed model's `forward`; it is not a loss computed from logits and labels. So a positive value of `TrainingArguments(label_smoothing_factor=...)` (label smoothing) cannot be used. `Trainer`'s smoothing reads the output logits, but the training output has no logits, so it fails. A structured output (`DiffusionLanguageModelOutput`) has no `logits` field, and with the tuple of `config.return_dict=False`, the first element (the loss) is read as the logits (both checked with transformers 5.26).
- When `Trainer(compute_loss_func=...)` is passed, `Trainer` (as with label smoothing) removes `labels` from the batch before calling the model, and passes the model's output, the removed `labels` and `num_items_in_batch` to the function. The output is a `DiffusionLanguageModelOutput` (with `loss` and `metrics`, and without logits) for structured output, or the tuple `(loss, metrics)` with `config.return_dict=False`. The model is called without `labels`, so on a prompt–completion batch the context positions (labels `-100`) are also noised and scored as targets. To use DLMKit's loss, do not pass `compute_loss_func`.

Fine-tuning on prompt–completion pairs with `Trainer` (extra `accelerate`), with the step seeds ([Randomness](#randomness)) and a moving average of the weights saved at the end. [Fine-tune on chat data](../guides/sft.md) takes the same path from a tokenizer's chat template, with conversations of several turns, responses filled with EOS, an evaluation loss and LoRA:

```python extra=accelerate
import tempfile

from transformers import Trainer, TrainingArguments

from dlmkit.models import DiffusionLanguageModel, mdlm_config
from dlmkit.training import (
    DiffusionLanguageModelCollator,
    EMATrainerCallback,
    StepSeedCallback,
)

# Fine-tune on prompt-completion pairs with transformers' Trainer, unchanged:
# the prompt is context (kept clean, not scored), the completion is noised.
model = DiffusionLanguageModel(
    mdlm_config(vocab_size=64, hidden_size=32, num_layers=2, num_heads=2)
)
examples = [{"prompt_ids": [1, 2, 3], "completion_ids": [4, 5, 6, 7]}] * 8
ema = EMATrainerCallback(decay=0.999)
with tempfile.TemporaryDirectory() as directory:
    arguments = TrainingArguments(
        directory,
        max_steps=2,
        per_device_train_batch_size=4,
        use_cpu=True,
        report_to=[],
        disable_tqdm=True,
        # Keep prompt_ids and completion_ids for the collator.
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=examples,
        # Always gives labels (-100 at padding and over the prompt), which
        # Trainer needs to report eval_loss; a custom collator should too.
        data_collator=DiffusionLanguageModelCollator(pad_token_id=0),
        # Seeds each step from (seed, step, process); keeps a moving average.
        callbacks=[StepSeedCallback(), ema],
    )
    trainer.train()
    # Save the moving average of the weights.
    with ema.ema_weights(model):
        trainer.save_model(directory)
    reloaded = DiffusionLanguageModel.from_pretrained(directory)
```

### Row order and per-row strata

With `independent_strata=True`, `UniformTimeSampler` and `ClippedUniformTimeSampler` divide the time range into `B` equal strata for a batch of `B` rows and, by default (`permute_strata=False`), give row `i` stratum `i`. This is the time distribution of `mdlm_config()` and `bd3lm_config()`; with `bd3lm_config()` it reaches the rows only when a row is one block (`block_size` equal to the training length), since with more blocks per row `BlockDiffusionObjective` permutes the cells itself ([Block diffusion](block-diffusion.md)). A row's time is then uniform over its own stratum only, not over the range.

The requirement: the rows of each training batch must be exchangeable, that is, which example sits at which position must be random and unrelated to the example. Then the expected loss and gradient are those of times uniform over the range. When the order of the rows is related to their content, rows that respond differently to the time are trained on different parts of the range, and the expected loss and gradient differ from those of uniform times. This holds for rows of equal length that differ only in content as well as for rows of different lengths (unequal token counts add to it).

Settings that break the requirement:

- A collator that sorts the rows of a batch (by length, say). `DiffusionLanguageModelCollator` keeps the order it is given.
- `DataLoader(shuffle=False)`, a `SequentialSampler`, or `DistributedSampler(shuffle=False)`, over a dataset whose order is related to its content (sorted, grouped, or in corpus order).
- A streaming or iterable dataset consumed in its own order: a `DataLoader` does not shuffle an `IterableDataset`, and `Trainer` (transformers 5.26.0) ignores its sampling strategy for one.
- Length grouping in `TrainingArguments`: with transformers 5.26.0, `train_sampling_strategy="group_by_length"` sorts each group of batches by length, longest first, so the rows of a batch are in order of length; `"sequential"` keeps the dataset's order; the documented algorithm of `"batch_rebalance"` also sorts the samples by length (not run here).
- A fixed batch passed repeatedly, as in the example of [Lightning](#lightning-extra-lightning), which passes one batch twice to show the API.

Shuffled loading makes the rows exchangeable over the shuffle: `DataLoader(shuffle=True)`, `Trainer`'s default `train_sampling_strategy="random"` on a dataset with a length, `DistributedSampler(shuffle=True)` with `set_epoch` called each epoch.

`permute_strata=True` (since 0.2.5; with `independent_strata=True`; refused otherwise) removes the requirement for the time. At each call it draws a permutation of the strata from the objective's generator, after the draws within the strata, and gives each row the stratum the permutation assigns. Every call still has one time in each stratum, and each row's time is uniform over the range whatever its position, so the expected loss of a fixed batch no longer depends on its order. What it costs and changes:

- The times by position differ (without it, row 0 always has the lowest stratum; with it, any row can). For rows that are already exchangeable, what is preserved is the distribution of the pairing of examples with times, disregarding the order of the rows, and hence the distribution of any batch loss that does not change when the rows are permuted (such as the built-in objectives' batch losses).
- From the same seed the draws differ: one more `torch.randperm` per call shifts every later draw of the step, so a run with it does not repeat a run without it bit for bit. A batch of one draws no permutation, so its time and the generator's state are the same either way.
- It is not the default of any preset: `mdlm_config()` and `bd3lm_config()` keep the strata in batch order (the reference implementation's draws). Pass it explicitly:

```python
from dlmkit.models import mdlm_config
from dlmkit.objectives import MDLMObjective
from dlmkit.schedules import UniformTimeSampler

config = mdlm_config(
    objective=MDLMObjective(
        UniformTimeSampler(eps=1e-3, independent_strata=True, permute_strata=True)
    )
)
assert config.objective["time_sampler"]["permute_strata"] is True
```

`permute_strata=False` is not written to a configuration, so configurations written before the option existed are unchanged, and a configuration without `permute_strata` reads as `False` ([Registry](registry.md)).

What the option does not address: the weighting of batches. Each `forward` returns the mean per target token of its own batch, and accumulation and distributed training average these means with equal weights (above). When batches are built by length, a batch of short rows weighs as much as a batch of long ones, which changes the quantity being optimised whatever the time distribution: with independent times, a shared offset, or `permute_strata=True` alike. The option decides which row takes which stratum, not how batches are weighted.

### Randomness

| Entry point | Random numbers of the objective | Dropout (default generator) |
|---|---|---|
| `forward` directly | `generator`, or the default generator if there is none | The default generator |
| `Trainer` | The default generator (seeded by `Trainer`'s `seed`; the same in all processes) | The same |
| `Trainer` with `StepSeedCallback` | The default generator, seeded at the start of the step with `derive_seed("train", seed, global_step, process_index, "default")` | The same |
| `DiffusionLanguageModule` | A generator on the batch's device, seeded with `derive_seed("train", seed, global_step, global_rank, micro_batch, "generator")` | Seeded with `..., "default"` only for the duration of the step, and restored afterwards |
| `EvaluationCallback` and `EvaluationTrainerCallback` (since 0.2.5) | Each task's own generator on the model's device, seeded with `derive_seed("evaluation", seed, label)` at every evaluation | Not drawn by the built-in tasks; the default generators (CPU, the model's CUDA device), Python's `random` and NumPy's global state are restored after the evaluation, so the training draws are the same with and without the callback |

`derive_seed(*parts)` is the first 8 bytes (little-endian) of the BLAKE2b of the ASCII string that joins the parts with `/`. Unlike addition (`seed + step`), the seeds of adjacent parts are unrelated. `micro_batch` is the position of the batch within a gradient-accumulation group.

In this way, two trainings with the same seed, initial values and data give the same weights, DDP processes draw different random numbers, a resumed training draws the same random numbers as an uninterrupted one, and the training randomness does not depend on how often validation runs. The step seed decides only the random numbers of the objective and of dropout. The data order, the data loader's workers and their seeds, and the distributed setup (the number of processes and the data each receives) are fixed by the user.

An interrupted and resumed training gives the same weights as an uninterrupted one only when it also reads the same batches; how to set that up with Lightning and with `Trainer` is in ["Resumable training"](#resumable-training).

`StepSeedCallback` seeds the default generator at the start of each step and does not restore it. Whatever draws from the default generator in the course of a step (the data loader, user callbacks, evaluation at the end of a step) uses the same sequence, so it changes the random numbers of the later micro-batches of the same step. There is no separate generator for the objective. CPU and CUDA generators produce different sequences from the same seed, so the values depend on the device type.

### Resumable training

For a resumed run to continue an uninterrupted one bit for bit, it has to restore the weights, the optimizer and its schedule, the random numbers of the steps, and the position in the data. These are necessary, not sufficient: reading an example and collating a batch must also give the same result in both runs (a dataset or collator that draws random numbers or keeps state of its own is not restored by either framework, nor by `ShuffledBatches`, whose state is only the epoch and the batch position), and the computation must be deterministic under the same configuration (same devices, precision and library versions; operations without a deterministic implementation can differ). The two frameworks restore the weights, the optimizer and the random numbers from their checkpoints (the step seeds above make the random numbers a function of the step); the data position is where they differ.

**Lightning.** Lightning saves and restores the state of the training loader only when the loader object passed to `fit` has `state_dict` and `load_state_dict` (Lightning 2.6.6, read in its source). `torch.utils.data.DataLoader` has neither, so a run resumed with `DataLoader(shuffle=True)` does not continue its order. `dlmkit.data.ShuffledBatches` is such a loader: the order of epoch `e` is `torch.randperm(len(dataset))` from a CPU generator seeded with `derive_seed("data", seed, e)`, each batch is `collate_fn` (by default `default_collate`, as in a `DataLoader`) of its examples, and its state is the epoch and the number of its batches already read. Pass it to `fit` directly, not wrapped in a `DataLoader`:

```python extra=lightning
import tempfile
from pathlib import Path

import lightning as L
import torch

from dlmkit.data import ShuffledBatches
from dlmkit.models import DiffusionLanguageModel, mdlm_config
from dlmkit.training import DiffusionLanguageModule

rows = torch.randint(0, 60, (10, 8), generator=torch.Generator().manual_seed(0))


def input_ids(examples: list[torch.Tensor]) -> dict[str, torch.Tensor]:
    return {"input_ids": torch.stack(examples)}


def fit(directory: str, max_steps: int, ckpt_path: Path | None = None) -> L.Trainer:
    torch.manual_seed(0)  # the same initial weights in every run
    model = DiffusionLanguageModel(
        mdlm_config(vocab_size=64, hidden_size=32, num_layers=2, num_heads=2)
    )
    trainer = L.Trainer(
        max_steps=max_steps,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        limit_val_batches=0,
        default_root_dir=directory,
    )
    batches = ShuffledBatches(rows, 4, seed=0, collate_fn=input_ids)
    validation = iter([{"input_ids": rows[:2]}])
    trainer.fit(
        DiffusionLanguageModule(model, seed=0), batches, validation, ckpt_path=ckpt_path
    )
    return trainer


with tempfile.TemporaryDirectory() as directory:
    uninterrupted = fit(directory, max_steps=5)
    interrupted = fit(directory, max_steps=3)  # stops in the middle of an epoch
    checkpoint = Path(directory) / "step-3.ckpt"
    interrupted.save_checkpoint(checkpoint)
    resumed = fit(directory, max_steps=5, ckpt_path=checkpoint)
    for a, b in zip(
        uninterrupted.lightning_module.parameters(),
        resumed.lightning_module.parameters(),
        strict=True,
    ):
        assert torch.equal(a, b)
```

The checkpoint can as well come from `ModelCheckpoint` during the run. With `EMACallback`, the average is in the checkpoint and resumes with it; `EvaluationCallback`'s resume rules are in [Evaluation during training](evaluation/index.md#evaluation-during-training).

**transformers' `Trainer`.** Nothing beyond `Trainer`'s own mechanism is needed: save with `save_strategy="steps"` and `save_steps`, and resume with `trainer.train(resume_from_checkpoint=...)`. `Trainer` restores the generators from the checkpoint and skips the batches the interrupted run had read, so the same seed (`TrainingArguments.seed`, and `data_seed` when set) gives the same order; the same conditions on the dataset, the collator and deterministic execution apply. `StepSeedCallback` is optional for this. `EMATrainerCallback` refuses a resumed run (the average is not in `Trainer`'s checkpoints, above).

What was checked, all in one process on the CPU with small random MDLM models (dropout on, two batches per optimizer step):

- `ShuffledBatches` alone: the order of each epoch is the seeded permutation, each epoch takes every row once, the last partial batch is dropped or kept (`drop_last`), batches are made by `collate_fn`, and a new instance given the state of one stopped in the middle or at the end of an epoch reads the batches the first would have read next.
- Lightning 2.6.6 with `ShuffledBatches`: resumed after an optimizer step in the middle of the first epoch, at its end, and in the middle of the second (epochs of five batches, so an epoch ends on a step of one batch), from the checkpoint `ModelCheckpoint` saved during an uninterrupted run and from one saved with `save_checkpoint` after a shorter `fit`, the resumed run read the uninterrupted run's batches and reached its weights bit for bit. With `EMACallback`, `EvaluationCallback` and a mid-run checkpoint, the weights, the average and the evaluation records (except their wall time) also matched ([Validation](../validation/training.md#evaluation-during-training-with-lightning)).
- transformers 5.26.0 `Trainer` with `save_steps=1`: resumed in the middle of the first epoch, at its end, and in the middle of the second, with and without `StepSeedCallback`, the resumed run read the uninterrupted run's batches and reached its weights bit for bit.

Not verified: GPUs in general (one run on one GPU, the resume check of the text8 validation training with the Lightning module and `ShuffledBatches`, reached the uninterrupted run's weights bit for bit; [Validation](../validation/by-use.md#mdlm-on-text8-both-training-paths)), distributed training (`ShuffledBatches` does not split the data between processes: every process would read the same batches), data-loader workers (`ShuffledBatches` has none; `Trainer` was run with `dataloader_num_workers=0`), the resumption tests as a whole at the lower bounds declared now (they passed in one run by hand at those declared for 0.3.0, with accelerate 1.7.0; at the present ones, with accelerate 1.15.0, only the plain models' tests run, in which a run saved at step 2 and resumed to step 4 gives the weights of the uninterrupted run, with `Trainer` and with the Lightning module: `test_plain_trainer.py` and `test_plain_module.py`, neither of which resumes in the middle of a later epoch; with accelerate 1.3.0, 1.4.0, 1.5.2 and 1.6.0, below the lower bound, `Trainer` resumed in the middle of the second epoch read other batches than the uninterrupted run; [Validation](../validation/training.md)), iterable and streaming datasets, `Trainer`'s length grouping, and resuming with another dataset size, batch size or seed than the interrupted run's (`ShuffledBatches` then gives another order without an error).

### Validation losses and the held-out batch-one loss

Three numbers are computed from a model's objective on held-out data, and they are different quantities. What follows was read in the code of this repository and, for Lightning and `Trainer`, in the source of the installed versions (Lightning 2.6.6, transformers 5.26.0); it was not checked by a run.

- `val/loss` of `DiffusionLanguageModule`: each validation batch is passed whole (its rows padded together) to `model(**batch, generator=...)`, with a generator seeded from `("val", val_seed, rank, dataloader_idx, batch_idx)`, and the objective's batch loss (whose denominator depends on the objective: the batch's scored tokens for the built-in objectives' default normalisation, the number of rows with targets for `MDLMObjective(normalization="sequence")`, the batch's masked targets for `normalization="masked"`) is logged with `batch_size` equal to the number of rows and `sync_dist=True`. Lightning's mean reduction accumulates `loss × batch_size` and divides by the summed `batch_size`, so the epoch's `val/loss` is the mean of the batch losses weighted by their numbers of rows, not by their target tokens. Lightning calls `eval()` on the module before the validation loop and runs it without gradients (`torch.inference_mode` by default).
- `eval_loss` of `Trainer.evaluate`: `Trainer` calls `model.eval()` and computes each batch's loss under `torch.no_grad()` without a generator (from the default generator; `StepSeedCallback` seeds only training steps). Each batch's loss is repeated `args.eval_batch_size` times (the configured size, also for a smaller last batch) and the repeated values are averaged; with the default `logging_nan_inf_filter=True`, losses that are not finite are dropped when at least one is finite.
- `HeldOutBatchOneLoss` ([Evaluation](evaluation/index.md#the-held-out-batch-one-loss)): each sequence alone, a batch of one without padding, with its own generator per replicate; its primary number weights each sequence's loss by its scored tokens, and a loss that is not finite is reported, not dropped.

The first two depend on how the data is batched (the rows of a batch share one draw of random numbers, a stratified time sampler stratifies over the batch's rows, and the batch losses are weighted by rows), so they change with the batch size and order. They agree with the batch-one number only in expectation, and only under conditions that were derived, not tested here: every row has the same number of target tokens, the objective normalises per target token of the batch, and the time sampler gives each row the same time distribution whatever its position (not `independent_strata=True` without `permute_strata`; see ["Row order and per-row strata"](#row-order-and-per-row-strata)). All three are computed in evaluation mode; the training loss, computed in training mode (dropout on), is a fourth quantity. None of them is a likelihood.

### Lightning (extra `lightning`)

`DiffusionLanguageModule(model, *, seed=0, val_seed=0, learning_rate, weight_decay, betas, eps, warmup_steps, warmup_offset, optimizer, max_grad_norm)` holds a `DiffusionLanguageModel` (or a PEFT wrapper of one) as the submodule `model`, calls `model(**batch, generator=...)` in its steps, and logs the loss as `<stage>/loss` and the metrics as `<stage>/<name>`.

- Optimisation: `"adamw"` (trainable parameters only; gradient clipping with Lightning's `gradient_clip_val`) or `"muon"` (`Muon` and `muon_param_groups`: Muon for the weights of `nn.Linear`, Nesterov Adam for the others, and the global gradient norm clipped inside the optimiser with `max_grad_norm`; combining it with `gradient_clip_val` is rejected). Linear warmup (`warmup_offset` shifts the rate of the first steps).
- Validation: seeds are made from `val_seed` with `("val", val_seed, rank, dataloader_idx, batch_idx)`. The validation loss is a function of the weights and the validation data, and it does not affect the training randomness.
- At the start of `fit`, the model is put in training mode (`from_pretrained` returns it in evaluation mode). Parts that keep themselves in evaluation mode (ELF's frozen encoder) stay as they are.
- `EMACallback(decay)`: an exponential moving average of the weights. The average is held in float32 whatever the model's dtype (float64 for float64 values), and is cast to the model's dtype when it is put into the model (held in bf16, with `decay` 0.9999, the updates vanish in rounding and the average does not move). The average in a checkpoint is converted when it is read, so training can be resumed in another precision. Validation, `test` and `predict` are run with the averaged weights, and the training weights are restored afterwards. The average is saved in checkpoints. `with ema.ema_weights(module): module.model.save_pretrained(...)` saves the average as a transformers model.
- `EvaluationCallback(tasks, *, name, every_n_steps, seed, ...)` (since 0.2.5): runs evaluation tasks at the optimizer steps of a schedule during `fit`, on the training weights or on `EMACallback`'s average, restoring the generators and modes it changes and refusing tracked writes to what the training holds; one record per task and step under `<output_dir>/<name>/<label>/`, the metrics to the loggers as `eval/<label>/<metric>`. Single process on one CPU or CUDA device only. The contract, the resume rules and what is refused are in [Evaluation during training](evaluation/index.md#evaluation-during-training).
- Not provided: bundled training presets (such as a ready MDLM training setup), a function that reads the model's weights out of a training checkpoint, and a text8 data module. The text8 conventions are the functions under [Data](#data).
- EMA for `Trainer`: `EMATrainerCallback(decay)` (since 0.1.2) holds an exponential moving average of `Trainer`'s training weights, with the same rules as `EMACallback` (held in float32, updated at every optimisation step, buffers copied). `Trainer` neither validates nor saves with the average, so put it in with `with ema.ema_weights(model): ...` to evaluate or save. The average is not in `Trainer`'s checkpoints, so resuming a training midway is rejected. Only resuming a training midway from a `Trainer` checkpoint is rejected: starting a new training from a model written with `save_model` or `save_pretrained` starts a new average. That output contains the earlier average only if it was saved inside `ema_weights`. Checked only with one process and one device. Distributed, sharded and multi-GPU training are not verified.
- Evaluation for `Trainer`: `EvaluationTrainerCallback(tasks, *, name, every_n_steps, seed, ...)` (since 0.2.5) does for `Trainer.train` what `EvaluationCallback` does for `fit`, on the training weights or on `EMATrainerCallback`'s average, with the same records; the metrics are appended to `trainer.state.log_history` as `eval/<label>/<metric>` (not passed to `on_log`, so not to `report_to`). It keeps nothing in `Trainer`'s checkpoints, and refuses a resumed run with `ema`. Single process on one CPU or CUDA device only. The differences from the Lightning callback are in [With transformers' `Trainer`](evaluation/index.md#with-transformers-trainer).
- Checks at real size: the result of training MDLM on text8 (the Lightning module, `Trainer`, resumption, EMA, bf16) is in `docs/validation/by-use.md`.
- The module that imports Lightning (`dlmkit.training._lightning`) is listed in `dlmkit._optional.MODULES_WITH_EXTRAS`, and the other modules can be imported without the extra (`scripts/check_wheel.sh` checks that the listed modules raise an `ImportError` that names the extra).
- Training steps of small MDLM and ELF models with `precision="bf16-true"` (parameters in bf16, no autocast) are checked on the CPU.

Training with the Lightning module and saving the moving average as a transformers model:

```python extra=lightning
import tempfile

import lightning as L

from dlmkit.models import DiffusionLanguageModel, mdlm_config
from dlmkit.training import (
    DiffusionLanguageModelCollator,
    DiffusionLanguageModule,
    EMACallback,
)

# Lightning: each step draws from seeds derived from (seed, step, rank), so two
# runs give the same weights and the processes of a DDP run draw differently.
model = DiffusionLanguageModel(
    mdlm_config(vocab_size=64, hidden_size=32, num_layers=2, num_heads=2)
)
collate = DiffusionLanguageModelCollator(pad_token_id=0)
batch = collate([{"input_ids": [5, 6, 7, 8, 9]}, {"input_ids": [1, 2, 3]}] * 2)
module = DiffusionLanguageModule(model, seed=0, learning_rate=3e-4, warmup_steps=10)
ema = EMACallback(decay=0.999)
with tempfile.TemporaryDirectory() as directory:
    trainer = L.Trainer(
        max_steps=2,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        callbacks=[ema],
        default_root_dir=directory,
    )
    # Any iterable of batches, such as a DataLoader with collate_fn=collate.
    # Here one fixed batch twice, to show the API; real training batches
    # should come shuffled (the preset's time strata follow the row order).
    trainer.fit(module, iter([batch] * 2), iter([batch]))
    # Save the moving average as a transformers model.
    with ema.ema_weights(module):
        model.save_pretrained(directory)
```

### PEFT

The PEFT API is used as it is: `get_peft_model(model, LoraConfig(target_modules=[...]))` (without `task_type`, naming the network's layers explicitly; `attn_qkv` and `attn_out` for DDiT), `peft_model.save_pretrained` (the adapter only), `PeftModel.from_pretrained(DiffusionLanguageModel.from_pretrained(base), adapter)`, and `merge_and_unload()` (which gives back a `DiffusionLanguageModel`). With a reloaded adapter, the loss and the samples under a fixed generator match bit for bit. Only the LoRA weights are trained. transformers' `load_adapter` is not used (it gave logits different from PEFT's on a ported network; the cause is not verified). No helpers are needed.

```python extra=peft
import tempfile

import torch
from peft import LoraConfig, PeftModel, get_peft_model

from dlmkit.models import DiffusionLanguageModel, mdlm_config

# LoRA through the PEFT API, with the network's layer names as targets.
base = DiffusionLanguageModel(
    mdlm_config(vocab_size=64, hidden_size=32, num_layers=2, num_heads=2)
)
batch = torch.randint(0, 63, (4, 16))
with tempfile.TemporaryDirectory() as directory:
    base.save_pretrained(f"{directory}/base")
    lora = get_peft_model(
        base, LoraConfig(r=8, target_modules=["attn_qkv", "attn_out"])
    )
    lora(input_ids=batch, generator=torch.Generator().manual_seed(0)).loss.backward()
    lora.save_pretrained(f"{directory}/adapter")  # the adapter alone
    reloaded = PeftModel.from_pretrained(
        DiffusionLanguageModel.from_pretrained(f"{directory}/base"),
        f"{directory}/adapter",
    )
    merged = reloaded.merge_and_unload()  # a DiffusionLanguageModel again
```

### `device_map` and quantization

- With part of the model offloaded to the CPU and disk by `from_pretrained(..., device_map="auto", max_memory=..., offload_folder=...)`, the loss and the predictions match bit for bit. When `"auto"` splits ELF's backbone, accelerate warns about the parameters the backbone holds directly (the time, guidance and mode tokens) (the outputs are the same). The test checks ELF with an explicit device map.
- torchao: loading with `TorchAoConfig(Int8WeightOnlyConfig())` makes the weights of the linear layers int8, and the loss differs little from float32 (the tests of the dependency group `torchao`).
- bitsandbytes: 8-bit and 4-bit (nf4) loading and LoRA on 4 bits were checked by hand on a GPU (not run in CI; `docs/validation/training.md`). bitsandbytes layers hold their weights as integers and cast their inputs themselves. The network decides the input dtype of a layer from its weight's dtype, but uses float32 if the weight is not floating-point (`tests/models/test_quantized_layers.py`).
