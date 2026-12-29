# Evaluation

This page describes DLMKit's evaluation: tasks, running them and the records written, the scorer, the metrics and the rules for comparing results. The likelihood bounds and the benchmark conventions have pages of their own.

Status: implemented (first released in 0.1.0; later additions are noted where they are described). The exit to `lm-evaluation-harness` is implemented too ([The lm-evaluation-harness exit (extra `lm-eval`)](../integrations.md#the-lm-evaluation-harness-exit-extra-lm-eval))

DLMKit's evaluation is centred on its own "task" type. It does not follow the types of the evaluation tools for autoregressive language models (`lm-evaluation-harness` and others), because diffusion language models have evaluations that those cannot express: infilling with fixed positions (Sudoku and others), making the generation settings (sampler, number of steps) part of the evaluation's conditions, the trade-off between the number of model calls (NFE) and quality, and metrics specific to diffusion language models, such as generative perplexity under a fixed scorer, entropy and likelihood bounds. `lm-evaluation-harness` is treated as one optional destination (an exit) ([The lm-evaluation-harness exit (extra `lm-eval`)](../integrations.md#the-lm-evaluation-harness-exit-extra-lm-eval)).

Every public name is imported from `dlmkit.evaluation`, and only from there. The modules inside the package, `tasks/` and `metrics/` included, are internal organisation, not places for public imports (`tasks` and `metrics` are visible as attributes of `dlmkit.evaluation` after modules inside them have been imported, but they are not public API and may change without notice). The internal layout is described in [Design notes](../internals.md#layout-of-dlmkitevaluation).

## Tasks

A task (`Task`) decides where the examples come from (`examples()`: a Hub dataset and revision, or generated ones; the order is fixed) and how they are scored. There are two kinds of task, and the runner tells them apart by class.

- Generation tasks (`GenerationTask`): the task turns an example into a generation request (`request(example) -> GenerationRequest`: the canvas length `seq_len`, the fixed positions and their tokens (`prompt_ids` and `prompt_mask`, both `[seq_len]`), optionally a padding mark (`attention_mask`, a `[seq_len]` bool, False at padding; padding is fixed, not counted among the free positions, and not attended to), and the remaining free positions), the sampler generates, and the task scores the generated tokens (`score(examples, tokens) -> TaskScores`). The task does not call the model. A task that can score rows of different lengths also takes an optional keyword, `score(examples, tokens, *, lengths=None)` (["Running and records"](#running-and-records)); the keyword is not part of the abstract signature, so a task without it stays valid. A prefix prompt and fixed positions placed anywhere on the canvas are expressed in the same form.
- Model-scoring tasks (`ModelScoringTask`): the task scores the examples directly with the model and a generator (`score_with_model(model, examples, *, generator) -> TaskScores`). No sampler is used. For evaluations, such as likelihood, that evaluate given sequences with the model.

Both return per-example metrics and counts that are summed across batches (`TaskScores.totals`), and `aggregate` combines them (by default, the mean of the per-example metrics). `config()` writes the arguments to the record, and `provenance()` the origin of the examples (by default, the number of examples and the SHA-256 of their canonical JSON).

Tasks are registered by name (`@register_task("name")`, `task_class`, `make_task(name, **arguments)`, `registered_tasks()`). Tasks do not use the component registry ([Registry](../registry.md)), because they have arguments that are not JSON values, such as sequences of examples and scorers (models with weights). The registration contract is the same as the component registry's (["Registration contract"](../registry.md#registration-contract-components-and-tasks)). User tasks can be looked up after the module that registers them has been imported.

There are nine built-in tasks. Eight are tied to a named convention in the literature ([Likelihood bound](likelihood-bound.md) and [Benchmarks](benchmarks.md)); the ninth, `HeldOutBatchOneLoss`, reports the model's own objective and is described below ([The held-out batch-one loss](#the-held-out-batch-one-loss)).

| Task | Kind | Registered name | Examples | Metrics |
|---|---|---|---|---|
| `SudokuInfilling` | Generation | `sudoku_infilling` | 9 × 9 puzzles of 81 digits and, if available, their solutions (["Sudoku"](benchmarks.md#sudoku)). On an 81-position canvas, the given digits are fixed and the empty cells are free | `solved`, `exact_match`, `cell_accuracy` |
| `Sudoku4x4Prompted` (since 0.1.1) | Generation | `sudoku_4x4_prompted` | 4 × 4 puzzles of 16 digits and their solutions. After a prompt with d1's instruction and the chat template, `gen_length` free positions (["Sudoku"](benchmarks.md#sudoku)) | `cell_accuracy` (the correct empty cells summed over all puzzles and divided), `solved`, `answer_found` |
| `CountdownPrompted` (since 0.1.1) | Generation | `countdown_prompted` | Sets of numbers and targets. After a prompt with d1's instruction and the chat template, `gen_length` free positions (["Countdown"](benchmarks.md#countdown)) | `correct`, `uses_numbers` |
| `HumanEvalInfilling` (since 0.1.1) | Generation | `humaneval_infilling` | HumanEval single-line infilling. The prefix and the suffix are fixed, and as many free positions as the reference line has tokens are placed between them (["Code infilling"](benchmarks.md#code-infilling)) | `exact_match`, `middle_tokens` |
| `UnconditionalGeneration` | Generation | `unconditional_generation` | Generated ones (`num_samples` indices). `seq_len` positions without a prompt | `generative_perplexity` (if there is a scorer), `scored_tokens`, `samples_without_targets`, `truncated_texts`, `dropped_tokens`, `entropy` |
| `MaskedLikelihoodBound` | Model scoring | `masked_likelihood_bound` | Given sequences and, optionally, marks of the positions to score (the rest is context) | `nelbo`, `nelbo_standard_error`, `bits_per_token`, `perplexity_bound`, `target_tokens`, `alpha_one` (the model's `α(1)`; what was estimated is recorded as `estimand` among the arguments) |
| `DiscreteTimeLikelihoodBound` (since 0.2.5) | Model scoring | `discrete_time_likelihood_bound` | Given sequences and, optionally, marks of the positions to score (the rest is context; absorbing diffusion only), with the `InterpolatingAncestralSampler` whose chain is bounded (it defines the estimand and is not called; ["The discrete-time bound of a sampler's chain"](likelihood-bound.md#the-discrete-time-bound-of-a-samplers-chain)) | `discrete_time_nelbo`, its `_standard_error`, `discrete_time_bits_per_token`, `discrete_time_perplexity_bound`, the terms `discrete_time_nelbo/prior`, `/diffusion`, `/reconstruction` with the standard errors of the last two, `num_steps`, `target_tokens`, `alpha_one` (the sampler, the chain's times and the estimand are recorded among the arguments) |
| `ScoreEntropyLikelihoodBound` (since 0.2.6) | Model scoring | `score_entropy_likelihood_bound` | Given sequences and, optionally, marks of the positions to score (the rest is context; absorbing diffusion only), for a model that outputs `log_score` (SEDD; ["The continuous-time bound of a score's chain"](likelihood-bound.md#the-continuous-time-bound-of-a-scores-chain)) | `score_entropy_nelbo`, its `_standard_error`, `score_entropy_bits_per_token`, `score_entropy_perplexity_bound`, the terms `score_entropy_nelbo/prior`, `/diffusion` with the standard error of the latter, `target_tokens`, `alpha_one`; with `t_min > 0` the names start with `truncated_` and there is no perplexity bound (the estimand is recorded among the arguments) |
| `HeldOutBatchOneLoss` (since 0.2.4) | Model scoring | `held_out_batch_one_loss` | Given sequences and, optionally, marks of the positions to score (the rest is context), each passed to the model alone | `batch_one_loss_token_weighted_mean`, `batch_one_loss_sequence_mean`, their `_standard_error`, `scored_tokens`, `context_tokens`, `non_finite_losses` (not a likelihood; the definition is recorded as `estimand` and `definitions` among the arguments) |

The two tasks solved from prompts (`sudoku_4x4_prompted`, `countdown_prompted`) have the common base `PromptedTask` (`src/dlmkit/evaluation/tasks/prompted.py`). The prompt is the string made by applying the tokenizer's `apply_chat_template` to one user turn `instruction + "\n\n" + question`, with the generation prompt added, and putting `"<reasoning>"` after it, encoded without adding special tokens. The free positions are turned into a string with `tokenizer.decode(..., skip_special_tokens=False)` and scored. The prompt length differs per example, so `evaluate(..., pad_token_id=tokenizer.pad_token_id)` left-pads the prompts into one batch (padding is not attended to). The record holds `gen_length`, the SHA-256 of the instruction and of the template, and the tokenizer's class and `name_or_path`.

### The held-out batch-one loss

Status: implemented (since 0.2.4)

`HeldOutBatchOneLoss(sequences, *, target_masks=None, num_replicates=4)` gives a number for any model whose objective computes a loss, including a new objective that has no likelihood estimate. It is not a likelihood.

What it computes. Each sequence is passed alone, as a batch of one row without padding, to the model's `forward` (`model(input_ids=..., labels=..., generator=...)`, with labels of `-100` at the context positions and no labels when there are none), `num_replicates` times. The model is in evaluation mode (`train(False)` on every module) under `torch.no_grad()`, and each module's previous mode is restored afterwards, also when an error is raised. Let `v[i, r]` be the scalar loss of sequence `i` in replicate `r`, `n[i]` its scored tokens (its target positions, or all its tokens without a mask) and `N` the number of sequences. The metrics are:

- `batch_one_loss_token_weighted_mean`, the primary number: the mean over the replicates of `Σ_i n[i] v[i, r] / Σ_i n[i]`;
- `batch_one_loss_sequence_mean`: the mean over the replicates of `(1/N) Σ_i v[i, r]`;
- for each, `..._standard_error`: the sample standard deviation of the `num_replicates` replicate aggregates divided by `√num_replicates`. It is the Monte Carlo error given these sequences, masks and order, this model and this generator state; it is not the error of sampling the data and not a confidence interval. With one replicate it is unavailable and reported as NaN (`"nan"` in the JSON record), not 0;
- `scored_tokens` (`Σ_i n[i]`), `context_tokens` and `non_finite_losses`.

Per example: `batch_one_loss` (the mean over the replicates), `batch_one_loss/<r>` for each replicate, `scored_tokens` and `context_tokens`. For example, with `n = (1, 9)` and `v = (10, 0)`, the token-weighted mean is 1 and the sequence mean is 5; neither is a total per sequence. The units are those of the objective's loss: nats per scored token for the built-in discrete objectives, whose batch-one loss is the sequence's sum divided by its `n[i]` whatever their `normalization`, and a mixture with squared errors for the Gaussian and ELF objectives. The objective's `LossOutput.metrics` are not aggregated (their denominators are not returned, and some are ratios).

What it is not. It is the evaluation-mode, batch-one output of the model's objective under the objective's configured randomness. It is not in general the quantity that training minimises: dropout is off; a time sampler that stratifies a batch draws as for a batch of one (with `independent_strata=True` and without `permute_strata`, the expected loss of a fixed multi-row batch depends on the order and number of its rows; with `permute_strata=True`, on their number); and multi-row batches have other denominators. It is not a likelihood, a NELBO, a perplexity or a bound; for masked diffusion, `MaskedLikelihoodBound` estimates the NELBO. Two numbers are comparable only between models with the same objective configuration, on the same sequences and target masks in the same order. The record holds the components' configurations (`conditions["model"]["components"]`) to help that comparison; they do not prove it.

Time at a batch of one. The objective's time sampler is asked for one time per call, except block diffusion with several blocks per row: with the default `time_per="block"` it asks for one time per block, as many as the row has blocks, and assigns them to the blocks in a random order; with `time_per="row"` (since 0.3.0) it asks for one time, given to all of the row's blocks. For a request of one time, uniform samplers draw uniformly over their range, and the shared offset and the ordered strata give the same draw (the same time and the same generator state afterwards). For a request of several times (block diffusion with several blocks and `time_per="block"`), each block's time is uniform over the range after the permutation, but the joint draw of the blocks' times differs between the two (the shared offset spaces them evenly from one offset, the ordered strata draw one time in each stratum independently), and so do the draws from the same seed. A logit-normal sampler stays logit-normal; a clipped one stays in its range (`(1, 1)` always gives 1, while still drawing); a discrete one stays on its grid. ELF draws its branch per row, so each replicate of a sequence sees one branch.

Randomness and order. For each example in order, one seed `s` is drawn from the runner's generator (`torch.randint(0, 2**62)`), and replicate `r` runs with a new generator on that generator's device, seeded with `derive_seed("held_out_batch_one_loss", s, r)` (`dlmkit.training.derive_seed`). The seed of replicate `r` of every example therefore does not depend on `num_replicates`: under the conditions below, a run with `R = 1` gives the first replicate of a run with `R = 4` from the same generator state, so records with different `num_replicates` can be compared replicate by replicate (their aggregates and standard errors are over other sets of replicates). The examples are aggregated in a fixed order using `math.fsum`, with scaling when intermediate sums overflow; the aggregation therefore does not depend on the runner's batch grouping. The mean and the standard error are those of the straightforward formulas, and only when a sum or a squared deviation would overflow are the values scaled by a power of two first (halved until no partial sum overflows; this keeps a small residual left by cancelling terms, except a subnormal one, which the halving can lose), so a finite aggregate is reported as finite and only a result that overflows itself is `inf`. The task assigns seeds per example and replicate and aggregates in example order, independently of `batch_size`. With deterministic model execution and all randomness drawn from the generators the task supplies, the same sequences, masks, order, model and generator state give the same values, bit for bit, whatever `batch_size` is given to `evaluate`. Draws from torch's default generators (a user objective or network that uses them) and nondeterministic kernels are not controlled. The order is part of the contract: reordering the sequences gives each sequence other seeds and other values, and the record's `examples_sha256` hashes the ordered sequences and masks. Not promised either: common random numbers across models (an objective may draw differently under another configuration), and equality across devices, dtypes, PyTorch versions or kernels.

Inputs and failures. A sequence with no scored token (a mask without a target) is refused when the task is built, since its loss would divide by zero. The errors of the model's components propagate as they raise them, with the modes restored and no partial result: context given to an objective that cannot keep it clean (uniform diffusion, Gaussian, ELF; a mask whose every position is a target is not context and runs), a length that is not a whole number of blocks, a network that takes only certain lengths (the task does not pad), the mask token in a sequence. A model without an `objective` raises `IncompatibleComponentsError` before any number is drawn. A loss that is not finite is reported, not dropped: the means are then `inf` or NaN, the standard errors NaN, and `non_finite_losses` counts the losses; look at the per-example values to find the sequences. A user objective whose loss couples the rows of a batch (in-batch negatives, a batch statistic) is outside what this task describes: it is still called on one sequence at a time, and its number is not what it computes on a multi-row batch.

Record. The task's arguments hold `estimand` (what is computed and what it is not), `definitions` (the formulas, the summation and the seeds) and `num_replicates`; `data` holds the number of examples, the SHA-256 of the ordered sequences and masks, `scored_tokens` and `context_tokens`; the conditions hold the device, the generator's seed and state hash, and the model's components and dtypes.

Cost. `len(sequences) × num_replicates` calls of the model on one sequence each (more for an objective that calls the network several times), whatever `batch_size`. For 1,000 sequences and 4 replicates that is 4,000 calls. Measured once on a CPU (4 threads, PyTorch 2.15): a DDiT of hidden size 64 with 2 layers, 32 sequences of 16 tokens and 4 replicates (128 calls) took 0.16 s, about 1.2 ms per call, against 0.19 s for `MaskedLikelihoodBound` with 16 time samples and 4 replicates on the same sequences. Larger models, longer sequences and other hardware change this by orders of magnitude; to estimate a run, time `evaluate` on a few sequences of the intended lengths on the intended hardware and scale by the number of sequences and replicates.

## Running and records

`evaluate(model, task, *, method=None, sampler=None, generator, batch_size=32, device=None, keep_tokens=False, weights_sha256=False, pad_token_id=None) -> EvaluationResult` runs a task. `model` is the model (an `nn.Module`, a training wrapper included) and `method` the `DiffusionMethod` to evaluate it with; the two are bound once, however many batches the task has, with the checks of `method.bind(model)` ([Binding](../methods.md#binding)). Every random number is drawn from `generator`. `device` is the device the evaluation runs on, whatever the kind of task (by default the model's device: `model.device`, if there is none the device of the first parameter, and if there is none either the CPU). The generator must belong to this device; otherwise `ValueError` is raised before anything is done. Generation tasks sample on this device, and model-scoring tasks put their inputs on the generator's device (that is, this device). It is written to the record's conditions as `device`.

- `method`, and for a generation task `sampler`, may be left out only when the model's class declares a [default](../samplers.md#the-defaults-of-a-class). Of DLMKit's classes, `LLaDAModelLM`, `DreamModel`, `NemotronLabsDiffusionModel`, `NemotronLabsSigmaModel`, `FlungModel` and `DiffusionGemmaForBlockDiffusion` declare both. `DreamModel`'s sampler needs `eps`, which `evaluate` does not take, so for a generation task pass `sampler=dream_sampler()` or, for DiffuCoder, `sampler=diffucoder_sampler()` ([why](../../models/llada-and-dream.md#dreams-generate)). `NemotronLabsSigmaModel`'s and `FlungModel`'s need `max_new_tokens`, which `evaluate` does not take either: pass `sampler=model.default_sampler(max_new_tokens=N)`, `N` the number of tokens that the task generates, and `batch_size=1` (why: [Nemotron-Labs-Sigma](../../models/nemotron-labs-sigma.md#generate), [FLUNG](../../models/flung.md#generate)). Without a declaration, `TypeError` names the class before the model is called; nothing is guessed from the configuration or the checkpoint. What was used is in the record, and the record is the same whether a component was given or declared. A task that measures the method's own objective (`HeldOutBatchOneLoss`) measures the default method's when `method` is left out.
- `evaluate_bound(bound, task, *, sampler=None, generator, ...)` is the entry for extensions, with the same options but `method`. It takes `method.bind(model)` or an object of your own that predicts (`SamplingModel`), and chooses nothing: without a `sampler`, a generation task raises `ValueError`. Each entry refuses what belongs to the other and names it (`TypeError`): `evaluate` a bound object, and `evaluate_bound` a model that is not bound, for a generation task and for the three likelihood bounds (for another scoring task, what `score_with_model` accepts is the task's own rule).
- Generation tasks:
  - The requests are grouped by canvas length, presence of a prompt and number of free positions (confidence unmasking requires the same number of free positions per row), and generated in the order of their first examples, `batch_size` at a time, with the samplers' call for a bound model, `sample_bound` ([Calling convention](../samplers.md#calling-convention)). A sampler of your own that does not derive from `Sampler` needs that method.
  - Before the first sample, every batch goes through the same checks the sampler makes at the start of `sample_bound` (the generator's device and index, the sampler's `check(model)`, and `check_canvas(model, canvas)`: the network's maximum length, whether prompts and padding are accepted, and the sampler's own canvas rules; for a sampler without `check_canvas`, only the maximum length and the prompt checks are made). So a request that does not fit fails before anything is generated, even if it is in a later batch. The generic loop `StepSampler` also has `supports_prompt` (the scheduler's declaration) and `check(model)` (the scheduler's `check` and the check of the prediction field), like the samplers that own their loop, so the advance checks work without distinguishing them.
  - A request's padding is passed to the sampler's `attention_mask` (it is passed only for batches with padding, so a user sampler that does not take `attention_mask` also works unchanged for tasks without padding). A batch with padding raises `IncompatibleComponentsError` in the advance check (before earlier batches are generated) if the sampler does not declare `supports_padding`.
  - When `pad_token_id` is passed and the sampler declares `supports_padding`, requests that have a prompt and the same number of free positions are grouped into one batch even if their lengths differ, and the shorter ones are left-padded with `pad_token_id` (the padding is fixed and not attended to). The task scores each request's canvas without the padding the runner added. Left-padding moves the request's positions, so the tokens are not necessarily the same as when the request is generated alone. The record's conditions hold, under `padding`, `pad_token_id`, the number of examples the runner padded (`runner_padded_examples`) and the number of examples whose task requests have padding (`task_padded_examples`).
  - Variable-length output ([Variable-length output](../samplers.md#variable-length-output)): a sampler that declares `variable_length` (rows end at different lengths and the output has `lengths`) is refused with `ValueError` before anything is generated when the task's `score` does not name a `lengths` parameter, since such a task would read past each row's end. When the sampler returns `lengths`, the runner passes them to `score` (only when the task names the parameter) in each request's own coordinates: the runner's left padding is taken off (`lengths - extra`), and they follow the rows when the batches are put back in the order of the examples. A sampler that returns `lengths` without declaring `variable_length` is refused with `ValueError` when its first batch would be scored by a task without the parameter. The built-in `UnconditionalGeneration` reads each row up to its end (entropy and decoding), and the prompted tasks (`CountdownPrompted`, `Sudoku4x4Prompted`) decode the free positions up to the end, calling `answer_text(tokens, length)`; without lengths they call `answer_text(tokens)` as before, so a subclass's own one-argument `answer_text` keeps working, and such a subclass is refused with `ValueError` when lengths are given: before anything is generated when the task uses the prompted form's own `score`, and otherwise (a task's own `score` that calls it) when its first batch is scored. `SudokuInfilling` and `HumanEvalInfilling` do not take `lengths` (their fixed positions after the generated ones would be cut off) and are refused with such a sampler. `nfe` and `nfe_per_example` keep their meaning. The built-in sampler that returns `lengths` is `BlockDiffusionSampler` with `eos_token_id` and `pad_token_id` ([Variable-length output](../samplers.md#the-built-in-sampler-with-the-rule)); `tests/evaluation/test_output_lengths.py` checks the runner with a stand-in sampler, and `tests/samplers/test_block_diffusion_eos.py` runs `UnconditionalGeneration` with the block sampler end to end (the recorded lengths and tokens are those of the sampler called directly on the same batches) and checks that `SudokuInfilling` is refused before anything is generated.
  - A failure during generation or scoring propagates as it is, and no partial result is returned.
- Model-scoring tasks: they take no sampler and no `pad_token_id` (`ValueError` if passed). The examples are passed to the task `batch_size` at a time. A model-scoring task may hold a sampler of its own that defines what it estimates (`DiscreteTimeLikelihoodBound`); the runner does not generate with it, and the task records it among its arguments.

The return value holds the task's metrics, the per-example metrics, the conditions and, optionally, the generated tokens (held only with `keep_tokens=True`; each in its request's own width, without the runner's padding). When the sampler returned `lengths`, the record also holds `lengths`, one per example in the coordinates of the tokens (kept whatever `keep_tokens` is; the positions from an example's length on hold the sampler's padding); otherwise it is `None`, and `to_dict()` and `to_json()` leave the entry out, so the record of a fixed-length run has the keys it had before. `to_dict()` and `to_json()` turn the whole record recursively into JSON values (infinities and NaN become strings, tensors and NumPy scalars their values). A value that cannot be made JSON raises a `TypeError` that gives its position (a path like `$.conditions.task.arguments.x`). Memory: the examples, the per-example metrics and the `TaskScores` of each batch are kept to the end (they are part of the result). The generated tokens are kept only with `keep_tokens`, and each batch's tensor is released after scoring.

The conditions recorded are as follows.

- Task: name, kind, arguments, the origin of the data (`data`). Sudoku read from the Hub has the repository, revision, split, columns and the number of rows read. Every task has the number of examples used and their SHA-256. The default `Task.provenance()` computes it as follows: the list of examples is converted to JSON values (mappings with string keys to objects, lists and tuples to arrays; `None`, booleans, integers and strings kept; finite floats kept and non-finite ones written as the strings `"nan"`, `"inf"` and `"-inf"`; tensors to their values and NumPy scalars to `.item()`; any other value, or a mapping key that is not a string, raises `TypeError`), written with Python's `json.dumps(..., sort_keys=True, separators=(",", ":"), allow_nan=False)` (no whitespace between JSON tokens; `ensure_ascii` left at its default, true), and hashed as the UTF-8 bytes of that text. Equal content gives the same hash whatever the order of mapping entries.
- Sampler (generation tasks): `{"class": ..., "config": ...}`, the qualified class name and `to_config(sampler)` (this shape since 0.2.4); when the configuration cannot be written (an unregistered sampler, or any exception while writing it), `{"class": ..., "config": null, "unavailable": ...}` with the exception's type name, as for the model's components below. The sampler's `repr` is not recorded. NFE: the per-batch values (`nfe_per_batch`), their sum (`nfe`), the number of examples per batch (`examples_per_batch`), and the per-example generation budget `nfe_per_example` (the mean over the examples of the number of model calls of the batch each example belongs to; one call evaluates every row of the batch).
- Generator: device, initial seed (`initial_seed()`), and the SHA-256 of the state at the start of the run. A generator that has already drawn random numbers is told apart by the SHA-256 of its state, even with the same seed.
- Model: class, number of parameters. For a transformers model, the configuration's `name_or_path`, `commit_hash`, and the SHA-256 of the configuration's JSON (`config_sha256`). That is the hash of the live configuration when the evaluation runs: `save_pretrained` can change it when it fills or changes configuration fields such as `architectures` and `dtype` (as when transformers' `Trainer` saves a checkpoint), so records of one model written before and after such a save can carry different hashes, and whether a model starts with the earlier or the later hash depends on how it was built (built anew, or loaded from a saved directory). Only with `weights_sha256=True`, the SHA-256 of `state_dict()`. Exactly what it covers: the entries of `state_dict()` sorted by name, and for each entry its name, its dtype and shape, and the raw bytes of a contiguous copy on the CPU. It includes parameters and persistent buffers, and not non-persistent buffers (which are not in the state dict). Tied tensors are counted per name. It does not depend on the order in which the modules registered their tensors. It reads every parameter once, so for a large model it takes seconds to minutes. Records that do not use it cannot tell apart two checkpoints with the same configuration. `commit_hash` does not do it either: it is the configuration's attribute `_commit_hash`, which transformers does not set when it loads a model (checked with 5.26.0; for 5.24.0 only by reading its source), so it is `None`, also for a model read from the Hub with `revision=`, unless the caller sets the attribute to a string (a value of another type is recorded as `None`). Use `weights_sha256=True` to record which weights were evaluated. For a bound method, the class, the configuration and `weights_sha256` are those of the model inside: `weights_sha256` does not cover the method. The method's own `state_dict()` (the parameters and persistent buffers of its components) is hashed separately, in the same format, as `state_sha256` under `method`, next to the method's `time_input`; it is `None` without `weights_sha256=True` or when that state dict is empty. So compare both hashes when a method holds tensors. A method's non-persistent buffers are in neither. The components without weights are written in clear as `components` (since 0.2.4): the model's `process`, `parameterization` and `objective` as they are when the run starts (read from the model's attributes, not from its configuration), each as `{"class": ..., "config": ...}` (the qualified class name and `to_config`, with nested components such as the objective's time sampler and the process's schedule), as `{"class": ..., "config": null, "unavailable": ...}` when the configuration cannot be read, `unavailable` being the type name of the exception raised (`"ComponentConfigError"` for an unregistered or redefined class; any other exception is recorded the same way and does not stop the evaluation), or as `null` when the model has no such attribute (a model that is not a bound method). The class name is the class's `__module__` and `__qualname__` as Python reports them, so a class loaded under a module name that is a file path (for example with `importlib.util.spec_from_file_location` given a path as the name) carries that name into the record. Neither the exception's message nor the component's `repr` is recorded: a default `repr` holds a memory address, which would make records of the same model differ, and a custom one may hold paths or large text. For a `torch.nn.Module`, `parameter_dtypes` and `buffer_dtypes` (since 0.2.4) give the number of elements of each dtype (for example `{"float32": 1200, "bfloat16": 64}`), so that a model with mixed dtypes is not described by one dtype. These fields are aids for comparing two records, not a proof that the records are comparable: the network's configuration is only hashed, and user code, a component changed during the run and the numerical environment are not covered. `config_sha256` is computed as before and does not include them.
- The batch size, the number of examples, and the versions of Python, DLMKit, torch and transformers.

The NFE–quality trade-off is measured with `sweep_samplers(model, task, {"steps=64": ..., "steps=256": ...}, method=method, seed=0, **arguments of evaluate)` (since 0.1.1). It takes the model and `method` as `evaluate` does and binds them once; the samplers are always given. For each setting, it creates a new generator on the evaluation device with the same seed and evaluates the task as `evaluate` does, so only the sampler differs between the settings (the same examples, the same batches, the same initial random numbers). The return value `SamplerSweep` holds an `EvaluationResult` per setting; `table()` lists, per setting, the sampler's configuration, `nfe`, `nfe_per_example` and the metrics; and `to_json()` makes the table and all the records one JSON. It adds no new abstraction (task kind or sampler type): the same can be done by repeating `evaluate`, and it saves writing out every time the recreation of the generator with the same seed for each setting (reusing it would start the second setting with different random numbers) and the alignment of the table's form. Intervals across seeds are obtained by running per seed and passing the results to the comparison rules below.

A generation task and a model-scoring task, on small models with random weights (nothing is downloaded):

```python
import torch
from dlmkit.evaluation import (
    MaskedLikelihoodBound,
    SudokuInfilling,
    evaluate,
    generate_sudoku,
)
from dlmkit.methods import mdlm_method
from dlmkit.models import MDLM, MDLMConfig
from dlmkit.samplers import MaskedAncestralSampler
from dlmkit.schedules import LinearTimeGrid

# A generation task: Sudoku as fixed-position infilling (the givens are fixed,
# the empty cells generated). The record holds the metrics with what produced
# them: the data's hash, the sampler's configuration, the number of model
# calls, the generator's seed and state, the model and the versions.
puzzles, solutions = generate_sudoku(
    4, blanks=30, generator=torch.Generator().manual_seed(0)
)
digits = MDLM(
    MDLMConfig(vocab_size=11, hidden_dim=32, n_blocks=2, n_heads=2, cond_dim=16)
)
result = evaluate(
    digits,
    SudokuInfilling(puzzles, solutions),
    method=mdlm_method(mask_token_id=10),
    sampler=MaskedAncestralSampler(LinearTimeGrid(8), final_step="argmax"),
    generator=torch.Generator().manual_seed(0),
)
print(result.metrics["solved"], result.conditions["nfe"])
record = result.to_json()

# A model-scoring task, without a sampler: an estimate of an upper bound on
# the negative log-likelihood of held-out sequences under masked diffusion (of
# the model that starts from all masks; the method's schedule, with
# alpha(1) = 1e-3, is evaluated as trained), in nats per token, with the
# spread of independent replicates.
batch = torch.randint(0, 63, (4, 16))
text = MDLM(
    MDLMConfig(vocab_size=64, hidden_dim=32, n_blocks=2, n_heads=2, cond_dim=16)
)
bound = evaluate(
    text,
    MaskedLikelihoodBound(batch.tolist(), num_time_samples=8, num_replicates=4),
    method=mdlm_method(mask_token_id=63),
    generator=torch.Generator().manual_seed(0),
)
print(bound.metrics["nelbo"], bound.metrics["nelbo_standard_error"])
```

## Evaluation during training

Status: implemented for Lightning (`EvaluationCallback`, since 0.2.5) and for transformers' `Trainer` (`EvaluationTrainerCallback`, since 0.2.5; [below](#with-transformers-trainer)). The two share the schedule, the supported-task contract, the restores, the tripwire and the records; they differ where the frameworks differ (the hook, resuming, logging, the refusals).

`EvaluationCallback(tasks, *, name, every_n_steps, seed, sampler=None, batch_size=32, pad_token_id=None, ema=None, output_dir=None, evaluate_final_step=True, weights_sha256=False)` (in `dlmkit.training`, extra `lightning`) runs tasks as `evaluate` does during a `fit` of a `DiffusionModule`; each task evaluates the module's model with its method. `tasks` maps labels to tasks; a label and the `name` are letters, digits, `_`, `.` and `-` (not `.` or `..`).

```python extra=lightning
import tempfile

import lightning as L
import torch

from dlmkit.evaluation import HeldOutBatchOneLoss
from dlmkit.methods import mdlm_method
from dlmkit.models import MDLM, MDLMConfig
from dlmkit.training import DiffusionModule, EMACallback, EvaluationCallback

model = MDLM(
    MDLMConfig(vocab_size=64, hidden_dim=32, n_blocks=2, n_heads=2, cond_dim=16)
)
method = mdlm_method(mask_token_id=63)
held_out = [[5, 6, 7, 8, 9, 10], [1, 2, 3, 4, 5, 6]]
ema = EMACallback(decay=0.999)
with tempfile.TemporaryDirectory() as directory:
    evaluation = EvaluationCallback(
        {"heldout": HeldOutBatchOneLoss(held_out, num_replicates=2)},
        name="main",
        every_n_steps=2,
        seed=0,
        ema=ema,  # evaluate the moving average; list the EMA callback first
        output_dir=directory,  # <directory>/main/heldout/step-000000002.json, ...
    )
    trainer = L.Trainer(
        max_steps=3,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        limit_val_batches=0,
        callbacks=[ema, evaluation],
        default_root_dir=directory,
    )
    batch = {"input_ids": torch.tensor(held_out * 2)}
    trainer.fit(DiffusionModule(model, method), iter([batch] * 3), iter([batch]))
    # Steps 2 and 3 (the last, max_steps) were evaluated; only the latest
    # result of each task stays in memory.
    assert evaluation.latest_step == 3
    print(evaluation.latest["heldout"].metrics)
```

The schedule. A task runs at every optimizer step that is a multiple of `every_n_steps` and, with `evaluate_final_step`, at the step that reaches the trainer's `max_steps`. The evaluation happens at the end of the batch whose optimizer step it follows, after `EMACallback` has updated the average and before Lightning's `ModelCheckpoint` saves that step (Lightning moves `ModelCheckpoint` after the other callbacks). Nothing is evaluated inside a gradient-accumulation group, at step 0, or when `fit` ends: a run that ends on `max_epochs`, early stopping or a time limit is not evaluated at its end unless its last step is scheduled; evaluate the final weights with `evaluate` afterwards. Each task draws from a new generator on the model's device seeded with `derive_seed("evaluation", seed, label)`, the same at every evaluation: common random numbers, which can reduce the variance of a comparison between steps. They do not make the weights the only cause of a difference, since other weights can make a task use the numbers differently (another generated length, another branch).

Weights and precision. With `ema`, the average is evaluated (rounded to the model's dtype), otherwise the training weights; the record says which (`weights`, `ema_decay`). Autocast is off and the parameters stay in the dtype they are stored in (bfloat16 under `"bf16-true"`, float32 under `"bf16-mixed"`). With a deterministic configuration, the numbers are those of `evaluate` on the same weights, in the same dtype, on the same device, with the model in eval mode and a generator with the same seed, bit for bit; nothing is promised across devices or precisions. A model or submodule that turns autocast on inside its own `forward` is outside the contract: autocast is off only around the evaluation.

The supported-task contract. A task passed to the callback:

1. draws its random numbers only from the generator it is given (and generators made from it);
2. changes nothing the training holds (the model's parameters and buffers, gradients, the optimizer, the data, other callbacks) and no process-wide setting;
3. is correct with the model in eval mode.

The callback restores what the evaluation itself changes, also when a task raises: torch's CPU generator and the CUDA generator of the model's device, Python's `random` and NumPy's global state, every module's mode (written back to the module's `training` attribute without calling an overridden `train()`), grad mode and autocast, and the EMA swap. Modules whose `train()` or `eval()` has side effects on the training are outside the contract. After the tasks ran, a tripwire compares what it tracks with its state before: the identity and version counter of every parameter, gradient and buffer, `requires_grad`, the number of hooks of each module, the identity and version counter of the optimizer's state tensors, and torch's default dtype and device, deterministic-algorithms, float32 matmul precision, cuDNN and anomaly settings. A difference raises `dlmkit.exceptions.EvaluationContractError` (a `RuntimeError`) and the training stops; the generators and modes are restored, what the task wrote is not. It detects the writes and replacements that torch tracks; it is not a proof that nothing changed. It does not see writes through `.data`, hooks replaced by as many others, the optimizer's scalar settings (such as the learning rate), caches kept in Python attributes, generators held by the data loader or other callbacks, and external state (files, environment variables). It wrongly refuses an in-place operation that leaves the values as they were (`mul_(1)`), since that still advances the version counter. A tracked write to a buffer during evaluation (a model that rebuilds a table) is refused. The tests run the tripwire on small random LLaDA, Dream and Nemotron-Labs-Diffusion models after an AdamW step, with the held-out loss and unconditional generation (with `MaskedAncestralSampler`), and they pass it. Not covered: `torch.compile`d models, PEFT and accelerate hooks, CUDA generators of other devices, and a step scheduler bound to another object than the trained model.

Records. With `output_dir`, each task's `EvaluationResult` is written to `<output_dir>/<name>/<label>/step-<global step, 9 digits>.json`, with `conditions["training"]`: `framework` (`"lightning"`), `framework_version`, `name`, `label`, `global_step`, `every_n_steps`, `seed`, `task_seed`, `weights`, `ema_decay`, `precision` (the trainer's setting), `autocast` (`false`), `model_mode` (`"eval"`) and `seconds` (wall time, not for comparison). A record is written to a new temporary file and linked to its name: a reader sees all of it or nothing, and no file is overwritten (a second record of one step raises `FileExistsError`). It is not made durable against a power loss. When `fit` starts, temporary files left under `<output_dir>/<name>` by an interrupted write are removed (only there), and the run fails with `FileExistsError`, naming the files, if it would contradict records already there: a new run that finds any record, or a resumed run that finds records of steps after its checkpoint's (an earlier attempt evaluated steps whose checkpoint was never saved). Records are never moved or removed by the callback; move them elsewhere or pass another `output_dir`. Passing a directory that belongs to this run is the caller's responsibility: the callback checks the settings only in part. In memory, the callback keeps only the latest result of each task (`latest`, `latest_step`); the history is in the records and the loggers.

Resuming. The callback's state in a Lightning checkpoint is its `name`, `every_n_steps`, `seed` and labels, under the state key `EvaluationCallback{'name': <name>}`; a different saved setting, or a state whose `version` is not the integer 1, raises `ValueError`. A run resumed from the checkpoint of step `G` runs only the evaluations due after `G` (the scheduled steps, and the final step when it is reached). Records exist for the evaluations that were due at step `G` and before and were written (with `output_dir`). When step `G` was due, its record was written before the checkpoint if the checkpoint was saved after the evaluation callbacks of step `G` ran: by Lightning's `ModelCheckpoint`, or by a callback of one's own placed after every `EvaluationCallback`. A checkpoint saved earlier in step `G` (a callback listed before the evaluation callback that calls `trainer.save_checkpoint`) resumes without the record of step `G` when `G` was due and the run stopped before that evaluation, and the resumed run does not detect the gap. A checkpoint saved before the callback was added to the run has no state of it and resumes: the callback's records then cover only the evaluations due after `G`. The ordinary resume, `trainer.fit(..., ckpt_path=...)` with the same `ModelCheckpoint` and its directory left in place, works; Lightning then gives its usual warning for a checkpoint directory that already exists and is not empty ("Checkpoint directory … exists and is not empty."), as it does whenever a run saves into such a `dirpath`, as when resuming into the same one.

Logging. At every evaluation the metrics go to each of the trainer's loggers as `log_metrics({"eval/<label>/<metric>": value, ...}, step=global_step)`, whatever `log_every_n_steps` is, and one line goes to the Python logger `dlmkit.training` at INFO. The evaluation row at step `k` evaluates the weights after `k` optimizer updates (the average with `ema`). Lightning logs `train/loss` with its own counter of optimizer steps before incrementing it: its row at step `k` is the loss of the batch (with accumulation, the last micro-batch) of the `k + 1`-th update, computed in training mode with the weights after `k` updates, before that update. So both rows at step `k` correspond to `k` updates, in different modes and on different data; they are the same weights only without `ema` (with it, the evaluation row is the average, the training row the training weights). With `log_every_n_steps=1` and `max_steps=3`, the training rows are at steps 0, 1 and 2 and the evaluation rows (`every_n_steps=1`) at 1, 2 and 3: the final step's evaluation has no training row at its step. Values that are not finite pass unchanged (a CSV holds `inf` and `nan`, a record the strings `"inf"` and `"nan"`). They are not put into `trainer.callback_metrics`, so `ModelCheckpoint(monitor=...)`, `EarlyStopping` and learning-rate schedules on a metric cannot use them.

Refused when `fit` sets up: any strategy but Lightning's own `SingleDeviceStrategy` on a CPU or CUDA device (DDP, also with one device, FSDP, DeepSpeed, other single-device strategies), a world size other than 1, a module that is not a `DiffusionModule` (`TypeError`), manual optimization, an `ema` that is not among the trainer's callbacks or comes after the evaluation callback, and a label shared by two `EvaluationCallback`s (`ValueError`). Two callbacks with one `name` have one state key, which Lightning refuses when the trainer is built (`RuntimeError`). The arguments are checked when the callback is built: no task, a task of neither kind, a generation task without `sampler`, a `sampler` or `pad_token_id` without a generation task, and a `every_n_steps` or `batch_size` that is not a positive integer. The `sampler` is the runner's, which generates for the generation tasks; a task that holds a sampler of its own to define what it estimates (`DiscreteTimeLikelihoodBound`) keeps it.

Outside the scope: several optimizers, evaluation in another process while training goes on, optimizer steps skipped by fp16 loss scaling (not run), and the partial accumulation group at the end of an epoch (not run; a step that advances `global_step` is treated as any other). What was checked is in [Validation](../../validation/training.md#evaluation-during-training-with-lightning).

### With transformers' `Trainer`

`EvaluationTrainerCallback(tasks, *, name, every_n_steps, seed, sampler=None, batch_size=32, pad_token_id=None, ema=None, output_dir=None, evaluate_final_step=True, weights_sha256=False)` (in `dlmkit.training`, extra `accelerate`, which `Trainer` needs) runs tasks with `evaluate` during `DiffusionTrainer.train`; each task evaluates the trained model bound to the trainer's method. The arguments are those of `EvaluationCallback`, with `ema` an `EMATrainerCallback`; the arguments are checked in the same way when the callback is built.

```python extra=accelerate
import tempfile

from transformers import TrainingArguments

from dlmkit.evaluation import HeldOutBatchOneLoss
from dlmkit.methods import mdlm_method
from dlmkit.models import MDLM, MDLMConfig
from dlmkit.training import (
    DiffusionCollator,
    DiffusionTrainer,
    EMATrainerCallback,
    EvaluationTrainerCallback,
    StepSeedCallback,
)

model = MDLM(
    MDLMConfig(vocab_size=64, hidden_dim=32, n_blocks=2, n_heads=2, cond_dim=16)
)
held_out = [[5, 6, 7, 8, 9, 10], [1, 2, 3, 4, 5, 6]]
ema = EMATrainerCallback(decay=0.999)
with tempfile.TemporaryDirectory() as directory:
    evaluation = EvaluationTrainerCallback(
        {"heldout": HeldOutBatchOneLoss(held_out, num_replicates=2)},
        name="main",
        every_n_steps=2,
        seed=0,
        ema=ema,  # evaluate the moving average; list the EMA callback first
        output_dir=f"{directory}/records",  # records/main/heldout/step-000000002.json
    )
    arguments = TrainingArguments(
        output_dir=f"{directory}/trainer",
        max_steps=3,
        per_device_train_batch_size=2,
        use_cpu=True,
        report_to=[],
        save_strategy="no",
        logging_strategy="no",
        disable_tqdm=True,
    )
    trainer = DiffusionTrainer(
        model=model,
        method=mdlm_method(mask_token_id=63),
        args=arguments,
        train_dataset=[{"input_ids": ids} for ids in held_out * 4],
        data_collator=DiffusionCollator(pad_token_id=0),
        callbacks=[StepSeedCallback(), ema, evaluation],
    )
    trainer.train()
    # Steps 2 and 3 (the last, max_steps) were evaluated; the metrics are also
    # in state.log_history, as "eval/<label>/<metric>" with the step.
    assert evaluation.latest_step == 3
    name = "eval/heldout/batch_one_loss_sequence_mean"
    print([(e["step"], e[name]) for e in trainer.state.log_history if name in e])
```

The schedule is the same: every multiple of `every_n_steps` and, with `evaluate_final_step`, the step that reaches `TrainingArguments.max_steps` when it is set (a run bounded by `num_train_epochs` alone is not evaluated at its end unless its last step is scheduled; nor is a run that a callback stops early). The evaluation runs in `on_step_end`, which `Trainer` calls only at the end of an optimizer step (not within a gradient-accumulation group), after the optimizer and scheduler steps and before it logs, evaluates and saves the step; it does those after every callback's `on_step_end`, so where the evaluation callback is listed does not change that. `StepSeedCallback` seeds at the start of the step, and the generators that the evaluation changes are restored at its end, so the training draws are the same with and without the callback, with or without `StepSeedCallback`.

Weights and precision. With `ema`, the average is evaluated (rounded to the model's dtype). The `EMATrainerCallback` must be listed before the evaluation callback. `Trainer` passes the same state object to every callback's `on_train_begin`, in the order of the callbacks, and each `train` makes a new one; the EMA callback keeps the run it started in, and the evaluation callback refuses, when training begins, an `ema` that has not started in this run: one that is not among the trainer's callbacks (also one that started in an earlier run) or that is listed after the evaluation callback. An `EMATrainerCallback` serves one run at a time: before each evaluation, the callback also refuses an average that another run has since taken over. Autocast is off and the parameters stay in the dtype they are stored in (float32 under `bf16=True`). Under `bf16` or `fp16`, accelerate replaces the trained model's `forward` with one that runs under autocast, which an outer `autocast(enabled=False)` does not reach. The callback relies on the form accelerate 1.16.0 gives it, an attribute `forward` of the instance with the original kept in the private attribute `_original_forward`: it runs the original for the evaluation and puts the replacement back afterwards, also when a task raises. Under `bf16` or `fp16`, a model without that form (another accelerate release that wraps it differently, a model wrapped by other code) is refused with `ValueError` when training begins, rather than evaluated under an autocast the record would not show; in float32 nothing is swapped. Autocast is off around the evaluation and accelerate's own wrapper is bypassed; a model or submodule that turns autocast on inside its own `forward` is outside the contract. The numbers are then those of `evaluate` on the same float32 weights, on the same device, with the model in eval mode and a generator with the same seed, bit for bit, for a deterministic configuration (tested with `bf16=True` on the CPU; `fp16` not run).

The supported-task contract, the restores and the tripwire are those above. The optimizer whose state tensors the tripwire compares is the one `Trainer` passes to its callbacks.

Records are those above, with `framework` `"transformers"`, `framework_version` the transformers version and `precision` `"bf16"`, `"fp16"` or `"fp32"` from `TrainingArguments`; the same refusal of records that a run would contradict applies when training begins. `conditions["model"]["config_sha256"]` is the hash of the live configuration ([Running and records](#running-and-records)): `Trainer` saves checkpoints with `save_pretrained`, which can change it, so the records of one run written before and after a checkpoint can carry different hashes, and the first records of a resumed attempt may have either.

Resuming. The callback keeps nothing in `Trainer`'s checkpoints (`Trainer` restores a callback's state only with `restore_callback_states_from_checkpoint=True`, and then by building a new instance from saved arguments, which the tasks and the sampler cannot be). A run resumed from the checkpoint of step `G` (`trainer.train(resume_from_checkpoint=...)`, also `True` for the latest checkpoint of `output_dir`) runs only the evaluations due after `G`. With `output_dir`, it reads its records of the latest step at or before `G` when training begins and raises `ValueError` if their `every_n_steps`, `seed` or set of labels differ from the callback's; without such a record (no `output_dir`, none written yet, a checkpoint saved before the callback was added), nothing is checked, and the records then cover only the evaluations due after `G`. The tasks themselves, the sampler, `ema` and the precision are not checked. `Trainer` saves the checkpoint of a step after the evaluation of that step, so when `G` was due and records are written, the record of `G` was written before the checkpoint of `G`; a record that is missing nonetheless (removed, or written to another `output_dir`) is not detected by the resumed run. `Trainer` restores `state.log_history` from the checkpoint, so the evaluation entries of steps up to `G` come back and those of the steps after it that an earlier attempt ran are gone; the resumed run adds its own. A resumed run with `ema` is refused (`ValueError`, by the evaluation callback or by `EMATrainerCallback`, whichever begins first): the average is not in `Trainer`'s checkpoints, so there is no average to evaluate after `G`. Evaluate the average of a resumed run by not resuming, or evaluate the training weights.

Logging. At every evaluation, `{"eval/<label>/<metric>": value, ..., "step": global_step}` is appended to `trainer.state.log_history`, whatever `logging_steps` is, before `Trainer` logs that step; the entries are kept in each checkpoint's `trainer_state.json` (values that are not finite as `Infinity` and `NaN`). One line goes to the Python logger `dlmkit.training` at INFO. The evaluation entry at step `k` evaluates the weights after `k` optimizer updates (the average with `ema`). The step axis differs from Lightning's: `Trainer` logs after incrementing its step, and with `logging_steps=1` its `loss` entry at step `k` is the mean loss of the micro-batches of the `k`-th update, computed in training mode with the weights after `k - 1` updates. So at one step, the `loss` entry and the evaluation entry are one update apart (with `logging_steps` larger than 1, the `loss` entry averages the updates since the previous one). The entries do not go through `on_log`, so the `report_to` integrations (W&B, TensorBoard and others) and callbacks that read `on_log` do not receive them, and `metric_for_best_model`, `load_best_model_at_end` and `EarlyStoppingCallback`, which read the metrics of `Trainer.evaluate`, cannot use them.

Refused when training begins (`ValueError`): more than one process or a parallel mode other than `NOT_PARALLEL` (a `torch.distributed` launch, `DataParallel` over several GPUs, DeepSpeed, FSDP), an accelerate distributed type other than `NO`, a device other than a CPU or a CUDA device, a resumed run with `ema`, an `ema` that has not started in this run, a model without accelerate's autocast wrapper under `bf16` or `fp16`, and two `EvaluationTrainerCallback`s of one run with the same `name` or a label in common (callbacks do not see each other; they meet through the run's `TrainerState`, in a registry whose entry goes when that state is collected). Concurrent training runs in threads are not verified. transformers itself logs a warning, not an error, when it is given two callbacks of one class. Outside the scope as for Lightning, and the average of `EMATrainerCallback` across a resume (not saved). What was checked is in [Validation](../../validation/training.md#evaluation-during-training-with-transformers-trainer).

## Scorer

Generative perplexity is measured with a fixed scorer. `GPT2_LARGE` pins (`ScorerPin`) `config.json`, `model.safetensors` and `tokenizer.json` of `openai-community/gpt2-large` at commit `32b71b12589c2f8d625668d2335a01cac3249519` by size and SHA-256.

- `load_scorer(pin=GPT2_LARGE, directory=None, *, download=False, cache_dir=None, local_files_only=False)`: without a directory, reads from the huggingface_hub cache (it calls `hf_hub_download` with the pinned repository and commit; the first use downloads, about 3.2 GB, and later uses read the cache). With a directory, it reads the three files there (with `download=True`, it fetches only the missing ones, anonymously). Either way, it checks the files' sizes and SHA-256 and then interprets only the checked bytes. The loaded configuration always has `return_dict=True`, whatever the file says, because scoring reads the model's outputs by name. Loading is strict (every tensor is float32 with the right shape, and the only extra tensor is the causal mask declared in the pin), and uses neither pickle, remote code nor `from_pretrained`. The output projection is tied to the input embedding.
- `score_texts(scorer, texts, *, max_length=1024, eos_targets)`: encodes each text without adding special tokens (a literal `<|endoftext|>` becomes the EOS id), cuts it to the first `max_length` ids, and computes one text at a time (batch 1, no padding, no attention mask, no BOS) in float32, with TF32 off, with deterministic algorithms and with autocast off. The target at position `j ≥ 1` is scored from the earlier positions (position 0 is never a target). `eos_targets="exclude"` uses the targets that are not EOS; `"first"` adds the sequence's first EOS to them. A text without targets is also returned, with a count of 0 (it is not dropped).
- `generative_perplexity(scorer, texts, *, eos_targets, reduction, max_length=1024, truncation="error")`: the combination of `score_texts` and `perplexity_from_nll`. The return value `GenerativePerplexity` holds the value, the number of targets scored, the number of truncated texts, the number of dropped ids, and the per-position scores. A text longer than `max_length` raises `ValueError` unless `truncation="allow"` (so that a value that scored only a prefix is not silently reported as the same metric). `ScoredTexts` also holds the number of ids before truncation (`encoded_lengths`).
- `text_features(scorer, texts, *, max_length=1024, batch_size=1)` (since 0.3.0): the features of MAUVE ([MAUVE (extra `mauve`)](#mauve-extra-mauve)). Each text is encoded and cut to its first `max_length` ids as in `score_texts`, and run through the scorer's base model (`scorer.model.transformer`) under the same pinned numerics. The feature of a text is the base model's last hidden state (after its final layer norm, the state the scoring head reads) at the text's last id. `TextFeatures` holds the `[N, D]` float32 features on the CPU, the number of ids after truncation (`lengths`), whether each text was truncated (`truncated`) and the number of ids before truncation (`encoded_lengths`). A truncated text is featurised on its prefix and counted, not refused. A text with no id raises `ValueError` (it has no last token). With `batch_size=1` each text is run alone, without padding or attention mask, as in scoring; with more, the texts of a batch are padded on the right and masked out of attention, and each row's feature is read at its own last id. The values then agree with those of `batch_size=1` up to float32 rounding, not bit for bit (the test compares at an absolute `1e-5` on a tiny random scorer).

The GPT-2 Large weights are not included in DLMKit and not distributed. The tests download nothing (they use a small random scorer; ["Agreement with the recorded reference outputs"](#agreement-with-the-recorded-reference-outputs) below).

## Metrics

- `perplexity_from_nll(nll, mask, reduction)`: `"tokens"` is `exp(Σ m l / Σ m)`, which weights every scored token equally, and `"samples"` the mean of the per-row perplexities. Computed in float64.
- `unigram_entropy(tokens, vocab_size)`: the entropy (nats) of the empirical distribution over all positions together. `sequence_unigram_entropy(tokens)`: the per-row entropy (float64). They show degenerate generation (repetition).
- `frequent_word_share(samples, reference_counts, *, min_count=5, drop_edge_words=True)`: the share of the generated words that occur at least `min_count` times in the reference text (`text_words`, `token_words`, `reference_word_counts`).
- `UnconditionalGeneration` takes `decode`, which turns the generated tokens into text, and its description `decoding` (for example `"gpt2 tokenizer.decode, skip_special_tokens=False"`; required if there is a scorer), and writes `decoding` and the truncation policy `truncation` (default `"error"`) to the record, because the value changes with what was turned into text and scored. It returns `truncated_texts` and `dropped_tokens` as metrics. The `"tokens"` aggregation sums the per-batch row sums before dividing, so it can differ, within float64 rounding, from the value computed with `perplexity_from_nll` on everything as one table (the test compares at relative `1e-12`). A `generative_perplexity` that is not finite is reported, not raised, with either reduction, so that a finished run is not lost at its last step: `inf` where the exponential overflows or a sample's negative log-likelihood is `inf`, `nan` where one is `nan`. The standalone `generative_perplexity()` and `perplexity_from_nll` raise `ValueError` there instead.

## MAUVE (extra `mauve`)

Status: implemented (since 0.3.0). The extra `mauve` installs `mauve-text` and its dependencies (faiss-cpu, scikit-learn, numpy and others). `mauve_score` and `mauve_over_seeds` import `mauve-text` when they are called; if it cannot be imported because it is not installed, they raise `ImportError` naming the extra. The rest of DLMKit does not use it.

MAUVE (Pillutla et al., "MAUVE: Measuring the Gap Between Neural Text and Human Text using Divergence Frontiers", NeurIPS 2021, arXiv:2102.01454; Pillutla et al., JMLR 24 (2023), arXiv:2212.14578) compares a set of generated texts with a set of reference texts. Both sets are represented by features, quantised together into clusters, and compared through the histograms of the two sets over the clusters: MAUVE is the area under the divergence curve of the two histograms (1 for equal histograms, small for disjoint ones). DLMKit does not implement the estimator: it calls the reference package `mauve-text`, which the extra installs. `mauve-text` is licensed GPL-3.0 ([Licensing](../../licensing.md#optional-dependencies)).

What DLMKit computes, and what the package computes:

- DLMKit computes the features: `text_features(scorer, texts)` with the pinned scorer ([Scorer](#scorer)), the last hidden state of GPT-2 Large (after its final layer norm) at each text's last retained token, encoded and truncated to 1,024 ids as in scoring. This is the quantity that `mauve-text`'s own featuriser selects, as its behaviour was read: the test suite runs the package's featuriser on a tiny GPT-2 built in the test with the scorer's ids, at batch sizes 1 and 3, and it selects the same values bit for bit. End-to-end equality with the package's text path on the pinned GPT-2 Large has not been verified: the package tokenises with transformers' tokenizer, truncates in its own way, drops empty strings and loads its own model. DLMKit never lets the package compute features itself (its own path passes transformers an argument that transformers has deprecated).
- `mauve_score(reference, samples, *, seed=25, num_buckets="auto", pca_max_data=-1, kmeans_explained_var=0.9, kmeans_num_redo=5, kmeans_max_iter=500, divergence_curve_discretization_size=25, mauve_scaling_factor=5.0)` checks the two `[N, D]` and `[M, D]` float32 or float64 feature tensors (2-D, same width, not empty, finite) and the seed, then calls `mauve.compute_mauve(p_features=reference, q_features=samples, ...)` with every keyword given explicitly, `verbose=False` included. The features go to the package as numpy arrays of their own dtype. `reference` is the package's P and `samples` its Q, the order of the ReMDM paper's code. The defaults are those of `mauve-text` 0.4.0, and the tests check that the result equals a direct call of the package on the same features, with its defaults and with every keyword changed.
- The package does the rest: it normalises each feature row, reduces the dimension with a PCA that keeps `kmeans_explained_var` of the variance, clusters both sets together with faiss's k-means into `num_buckets` clusters (`"auto"`: in `mauve-text` 0.4.0, `max(2, round(min(N, M) / 10))` with Python's `round`, which rounds halves to even, so 45 points give 4 clusters; the tests check this for several sizes; `kmeans_num_redo` runs of at most `kmeans_max_iter` iterations, the best kept), and computes the area under the divergence curve at `divergence_curve_discretization_size` mixture weights with the scaling constant `mauve_scaling_factor` (the `c` of `exp(-c KL)`). `seed` seeds the PCA and the k-means.

`MauveScore` holds `mauve` (the package's value), `mauve_star` (the package's value from histograms smoothed by adding 1/2 to every count, Krichevsky-Trofimov, as the JMLR paper proposes), `num_buckets` (resolved), the numbers of points of each set, `parameters` (every keyword passed besides the features, by its name in the package, `verbose` included) and `versions` (the installed `mauve-text`, `faiss-cpu`, `scikit-learn` and `numpy`, on which the value depends).

`mauve_over_seeds(reference, samples, *, seeds, ...)` calls `mauve_score` once per seed (at least two distinct seeds) with the same other keywords and returns `MauveSeeds`: the seeds, the scores, and the mean and sample standard deviation of `mauve` and of `mauve_star`.

```python extra=mauve
import torch

from dlmkit.evaluation import mauve_over_seeds, mauve_score

# Random features stand in for text features here: 200 reference points and
# 200 sample points of width 16, the samples shifted.
generator = torch.Generator().manual_seed(0)
reference = torch.randn(200, 16, generator=generator)
samples = torch.randn(200, 16, generator=generator) + 0.5

score = mauve_score(reference, samples)
print(score.mauve, score.mauve_star, score.num_buckets, score.versions)

spread = mauve_over_seeds(reference, samples, seeds=range(5))
print(f"MAUVE {spread.mean:.3f} +- {spread.std:.3f} over {len(spread.seeds)} seeds")
```

With text, the features come from the pinned scorer (the first use downloads GPT-2 Large):

```python downloads
from dlmkit.evaluation import load_scorer, mauve_over_seeds, text_features

scorer = load_scorer()
reference = text_features(scorer, reference_texts, batch_size=8)
samples = text_features(scorer, sample_texts, batch_size=8)
result = mauve_over_seeds(reference.features, samples.features, seeds=range(5))
```

Caveats:

- The value depends on the k-means seed (through the PCA and the k-means); a test shows the value moving with it. Measure the size of that effect for your own features with `mauve_over_seeds`, and report a spread over seeds rather than one value.
- The value depends on the number of points: the papers describe smaller samples as giving a more optimistic estimate with a larger variance. Compare values computed with the same numbers of points. With very few points the value says nothing: a test with one point per set, the two points distinct, gives the value of separated sets.
- Disjoint sets give a small positive value, not 0: about 0.004 with the default 25 mixture weights (a test checks a value between 0.0035 and 0.0045 for two separated sets). Values close to it say little more than that the histograms barely overlap.
- Equal histograms need not give exactly 1 for `mauve`: rounding can place points of the divergence curve just above and below 1, and the area then differs. A test builds two identical sets whose clusters hold 1/4, 3/8, 1/8 and 1/4 of the points; `mauve` comes out below 0.99 there (equal to a direct call of the package), while `mauve_star` is 1.
- The value depends on the features (the featuriser, the decoding of the generated tokens into text, the truncation), on the reference texts and on the library versions; values computed under different choices are not comparable.
- faiss prints a line `WARNING clustering N points to K centroids: please provide at least ... training points` to standard error when the two sets together have fewer than 39 points per cluster (checked by calling it with mauve-text 0.4.0 and faiss-cpu 1.16.1: 100 and 100 points with 10 clusters print it; 10 and 1,000 points with 2 clusters do not). With `"auto"` and sets of similar size it is always printed, because the number of clusters is a tenth of the smaller set. It is not a Python warning and does not change the result. With more clusters than points, faiss raises `RuntimeError`, which propagates.
- No published MAUVE value has been reproduced with DLMKit's features and this function yet.

## Comparison rules

- `seed_cluster_interval(values, *, bootstrap_seed)`: a two-sided 90 % interval of the mean, with seeds as the independent units. `values` is `[S, n]` (`n` values for each of `S` seeds). The main interval is Student's t interval on the per-seed means; the sensitivity check is the 5 % and 95 % quantiles of a bootstrap that resamples the per-seed means 10,000 times.
- `equivalence_verdict(interval, *, target, margin, conditions, inconclusive_only=False, protocol_invalid=())`: a verdict against a published value `target`, with the decision margin `margin`. `"protocol-invalid"` (reasons were passed, or there are fewer than 12 seeds), `"consistent"` (both intervals are inside `[target − margin, target + margin]`), `"not consistent"` (both are outside on the same side), `"inconclusive"` (otherwise). A label always states the target, the margin and the assumed conditions.

## Agreement with the recorded reference outputs

The metrics, the scorer and the comparison rules agree with the [recorded reference outputs](../../validation/reference-outputs.md) on fixed inputs in the reference's pinned environment, under a small random scorer (bit for bit, and exactly for the t quantiles, the word shares and the verdict labels), the packing rules give the same sequences and counts, and the scores under the pinned GPT-2 Large match bit for bit with local files (CI skips that test).
