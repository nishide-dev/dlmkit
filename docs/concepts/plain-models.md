# Plain models and methods

This page describes a second form of DLMKit's models: the network is a plain transformers model (a `PreTrainedModel` with its own configuration and weights), and the diffusion method (the process, the parameterization and the objective) is an object outside it, given to the network when it is used. It covers the method, binding a model to it, the LLaDA network under the publishers' names, training with Lightning and with transformers' `Trainer`, evaluation, and what was checked. [Train and sample a plain model](../guides/plain-models.md) is the step-by-step version.

Status: implemented, not public. Everything on this page is in private modules (their names start with an underscore: `dlmkit._methods`, `dlmkit.models._plain_registry`, `dlmkit.models.llada._plain_configuration`, `dlmkit.models.llada._plain_modeling`, `dlmkit.training._lightning`, `dlmkit.training._plain_trainer`). It ships with DLMKit but is not part of the public API: the public names and places are decided in a later stage of this work, and the names below may change until then. The examples import from the private modules for that reason. The composed model ([Model structure](model.md)) is unchanged and remains the public form.

## The two forms

In the composed model, one `DiffusionLanguageModel` holds the network and the components, its `config.json` stores both, and the loss is computed in its `forward`. In the plain form, the two are apart:

| | Composed model | Plain model with a method |
|---|---|---|
| What is saved | The network and the components, in one `config.json` | The network only (`save_pretrained` of the plain model) |
| The components | Children of the model, rebuilt from its configuration | A `DiffusionMethod`, built in code by the caller |
| Prediction and loss | `model.predict(state)`, `model(**batch)` | `method.bind(model).predict(state)`, `method.loss(model, batch)` |
| Sampling | `sampler.sample(model, ...)`, `model.generate(...)` | `sampler.sample(method.bind(model), ...)`; no `generate` |
| Training | `DiffusionLanguageModule`, `Trainer` | `DiffusionModule`, `DiffusionTrainer` |

The prediction and the loss of a bound model are computed by the same functions as the composed model's, so the same weights, components, inputs and random numbers give the same values (["What was checked"](#what-was-checked)).

Nothing about the method is stored with the model, and nothing chooses a method for a model: the caller builds the method in code each time. There is no `generate` on the method, the bound object or the plain LLaDA network; samplers generate.

## The method

`DiffusionMethod(process, parameterization, objective, *, time_input="t")` (in `dlmkit._methods.method`) is an `nn.Module` whose children are the three components. It holds no network and no representation, so an objective that needs a representation is refused. `time_input` is what the network is conditioned on, `"t"` or `"total_noise"`, as in the composed model's configuration.

- **Checked once, at construction.** The method checks its components among themselves when it is built: the composed model's first check (the declarations of the objective and the parameterization, and for `time_input="total_noise"` a finite total noise at `t = 1`). A combination that does not fit raises `IncompatibleComponentsError`, and no method is built. Nothing checks the method again afterwards.
- **Read-only.** Setting a component or `time_input` raises `AttributeError`. `method.swap(objective=...)` (or `process=`, `parameterization=`) returns a new method built from deep copies of the components, so it is checked as a new method; the original method and the components passed in are not changed.
- **The presets** (in `dlmkit._methods.presets`) return the components of the composed presets without a network:

| Function | Components | Equal to the components of |
|---|---|---|
| `mdlm_method(*, mask_token_id, schedule=None, objective=None)` | `MaskedDiffusion(LogLinearInterpolatingSchedule(eps=1e-3), mask_token_id)`, `SUBSParameterization()`, `MDLMObjective(UniformTimeSampler(eps=1e-3, independent_strata=True))` | `mdlm_config` |
| `llada_method(*, mask_token_id=126336, objective=None)` | `MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), mask_token_id)`, `SoftmaxParameterization()`, `MDLMObjective(UniformTimeSampler(eps=1e-3, low_discrepancy=False))` | `llada_config` |
| `mdlm_sampler()` | `MaskedAncestralSampler(LinearTimeGrid(1000, t_end=1e-5), final_step="argmax")` | `mdlm_config`'s `sampler` |
| `llada_sampler()` | `LLaDASampler()` | `llada_config`'s `sampler` |

`mdlm_method` has no default mask token: the composed preset took it from the network's vocabulary, and the method is built apart from the network. The default of `llada_method` is the mask token of the published LLaDA-8B models. Each call builds new objects.

## Binding

`method.bind(model)` checks the model against the method and returns a `BoundMethod`, the object that objectives, samplers and evaluation take in place of a composed model. `method.loss(model, batch, generator=None)` is `method.bind(model)(**batch, generator=generator)`: the training loss.

- **Checked at every bind, and so at every loss.** The check is the composed model's second check, on the network alone: the capabilities the objective requires, the vocabulary (the network's `vocab_size` and the process's mask token), and the state type. It reads declarations and evaluates no tensor. It cannot tell which method the weights were trained with: weights trained with another method bind without an error when the declarations fit.
- **What the bound object has.** `process`, `parameterization`, `objective` (the method's), `representation` (always `None`), `time_input`, `network` (the model inside its wrappers), `config` and `device` (the model's), `get_input_embeddings()`, `predict(state, *, cache=None, commit_until=None)` and, as `forward`, the training loss with the composed model's rules for padding, context positions (`labels` of `-100`) and the objective's extra inputs. `forward` refuses `timestep` and `latents`: a prediction is `predict`'s.
- **Children, not copies.** The bound object is an `nn.Module` whose two children are the objects given: `model` and `method`. Binding changes neither their owners nor their modes. Samplers and evaluation switch both children to evaluation mode while they run and restore each module's mode afterwards, also after an exception.
- **Wrappers.** `model` may be wrapped for training: `DistributedDataParallel`, `DataParallel` or a PEFT `PeftModel`. The declarations are read from the model inside, and every call goes through `model` as given, so the wrapper's hooks run. A `torch.compile` wrapper is not removed; its class declares no capability, so a compiled model can be refused.
- **Devices.** Binding moves nothing. `model.to(...)` moves the model alone, since the model does not hold the method; `bound.to(...)` moves both children. A method's tensors (a schedule's buffers; the presets have none) stay where they are until the caller moves them.

The example below builds a small LLaDA network under the publishers' names (next section) and shows the checks and the save:

```python
import json
import tempfile
from pathlib import Path

import torch

from dlmkit._methods.presets import llada_method, mdlm_method
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.models.llada._plain_configuration import LLaDAConfig
from dlmkit.models.llada._plain_modeling import LLaDAModelLM
from dlmkit.objectives import D3PMObjective

config = LLaDAConfig(
    d_model=32,
    n_layers=2,
    n_heads=4,
    mlp_hidden_size=48,
    vocab_size=64,
    max_sequence_length=64,
    mask_token_id=63,
    pad_token_id=0,
    eos_token_id=0,
)
torch.manual_seed(0)
model = LLaDAModelLM(config)
method = llada_method(mask_token_id=63)

# The method checks its components when it is built: D3PM's objective needs a
# parameterization that SoftmaxParameterization is not, so no method is built.
try:
    method.swap(objective=D3PMObjective())
except IncompatibleComponentsError as error:
    print(error)

# Binding checks the network: a mask token outside its vocabulary is refused.
try:
    mdlm_method(mask_token_id=100).bind(model)
except IncompatibleComponentsError as error:
    print(error)

# The loss binds (and checks) on every call.
batch = {"input_ids": torch.randint(0, 63, (2, 8))}
loss = method.loss(model, batch, generator=torch.Generator().manual_seed(0)).loss
assert loss.ndim == 0 and torch.isfinite(loss)

# The model saves its configuration and weights only: nothing of the method.
with tempfile.TemporaryDirectory() as directory:
    model.save_pretrained(directory)
    saved = json.loads((Path(directory) / "config.json").read_text())
assert saved["model_type"] == "llada"
assert not {"process", "parameterization", "objective", "sampler"} & set(saved)
assert not hasattr(model, "generate") and not hasattr(method.bind(model), "generate")
```

## LLaDA under the publishers' names

`LLaDAConfig` (in `dlmkit.models.llada._plain_configuration`, `model_type` `"llada"`) and `LLaDAModelLM` (in `dlmkit.models.llada._plain_modeling`) are the LLaDA network with the configuration fields and parameter names of the published LLaDA-8B checkpoints, so the published `config.json` and safetensors are read with `from_pretrained` as they are, and `save_pretrained` writes the same names. The computation is that of the port `LLaDAModel` ([LLaDA and Dream](../models/llada-and-dream.md)); only the names differ. They sit beside the port, which keeps its own classes (`model_type` `"dlmkit_llada"`) and is unchanged.

- **The fields.** The configuration stores the publishers' fields under their names (`d_model`, `n_layers`, `n_heads`, `n_kv_heads`, `mlp_hidden_size`, `mlp_ratio`, `embedding_size`, `vocab_size`, `max_sequence_length`, `rms_norm_eps`, `rope_theta`, `rope_full_precision`, `mask_token_id`, `pad_token_id`, `eos_token_id`, `init_std`), DLMKit's `exact_attention_kernel`, and `tie_word_embeddings` (only `False`). transformers' standard names (`hidden_size`, `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, `max_position_embeddings`, `initializer_range`) read and write the same fields. Built in code, the defaults are the published 8B values.
- **Refusals.** The arguments are accounted for as the port's conversion of a published `config.json` accounts for its fields: a publisher's field that the network does not implement at the given value (for example `weight_tying=True`) and any unknown field raise `ValueError`, with the conversion's messages. The configuration cannot tell a publisher's file from its own save, so a publisher's file that holds one of transformers' fields or of DLMKit's own fields (`exact_attention_kernel`, `tie_word_embeddings: false`) is accepted, where the conversion refuses it.
- **Registration.** Importing DLMKit registers neither class. `register_plain_models()` (in `dlmkit.models._plain_registry`) registers them with `AutoConfig` and `AutoModel` for the process; calling it again changes nothing, and it raises `ValueError`, registering nothing, if another class already holds `model_type` `"llada"`. Without the registration, `LLaDAModelLM.from_pretrained(path)` still reads a checkpoint; `AutoModel` needs it.
- **The model.** `LLaDAModelLM` declares the port's capabilities (attention structure, position ids, a time per position, the cache of a clean prefix), does not read the time, supports gradient checkpointing, and has no `generate`.

## Training

Both entry points train the model's parameters only and refuse a method with a parameter that requires a gradient (`ValueError`). Both check the model against the method when they are built and at every loss.

**Lightning (extra `lightning`).** `DiffusionModule(model, method, *, seed, val_seed, learning_rate, weight_decay, betas, eps, warmup_steps, warmup_offset, optimizer, max_grad_norm)` (in `dlmkit.training._lightning`) has the arguments, checks, logging, seeds, optimizers and warmup of `DiffusionLanguageModule` ([Lightning](data-and-training.md#lightning-extra-lightning)). Its steps compute `method.loss(model, batch, generator=...)`. It holds the model and the method as its submodules `model` and `method`, so Lightning moves both. `EMACallback` averages the model alone, and `EvaluationCallback` evaluates the model bound to the module's method.

- A checkpoint's `state_dict` holds the model's tensors under `model.` and the method's own tensors under `method.` (none for the presets); resuming restores both strictly.
- The module saves no hyperparameters. `DiffusionModule.load_from_checkpoint(path)` therefore needs `model=` and `method=` again (without them it raises `TypeError`), and its settings are the defaults unless they are passed too.

**transformers' `Trainer` (extra `accelerate`).** `DiffusionTrainer(model, method, args=None, **kwargs)` (in `dlmkit.training._plain_trainer`) is a `Trainer` whose loss is `method.loss(model, inputs)`, with `model` as `Trainer` passes it (the DDP wrapper under DDP). The objective draws from torch's default generators, which `StepSeedCallback` seeds, as with the composed model under `Trainer`.

- Evaluation and prediction give the same loss without gradients, and no predictions or labels.
- With `remove_unused_columns` (the default), it keeps the columns of the composed model's training `forward` (`input_ids`, `attention_mask`, `labels`), the extra inputs the objective names, and `Trainer`'s label columns. `prompt_ids` and `completion_ids` are dropped, as with the composed model: pass `remove_unused_columns=False` for such examples.
- Every `EvaluationTrainerCallback` among its callbacks evaluates the model bound to the method. A callback belongs to one trainer at a time: one that another trainer still owns is refused with `ValueError`.
- Refused when it is built (`ValueError`): more than one visible GPU in one process without distributed training (`TrainingArguments.n_gpu > 1`, where `Trainer` can use `DataParallel`; launch one process per GPU instead), `TrainingArguments.torch_compile`, `compute_metrics`, `compute_loss_func` and `label_smoothing_factor`.
- Mixed precision (`bf16`, `fp16`): the method's loss is computed inside Accelerate's autocast context, and its outputs are converted to float32 as Accelerate converts a model's outputs. This is not the composed model's computation, a known numerical difference: the network's logits reach the parameterization and the objective in float32, where inside the composed model they stay in autocast's dtype. On the CPU with `bf16`, the Transformer with MDLM and LLaDA with its method train and evaluate bit for bit as the composed model; a parameterization or objective sensitive to the logits' dtype can differ.
- The method is not moved: `Trainer` moves the model, and the caller puts the method on the model's device (`method.to(device)`) before training.
- `Trainer`'s checkpoints hold the model (its configuration and weights), the optimizer, the scheduler and the generator states, nothing of the method. A resumed run is given the method again, and a resumed run with another method is not detected.

## Evaluation

`evaluate`, `sweep_samplers`, the tasks and the training callbacks take a bound model as they take a composed model ([Evaluation](evaluation/index.md)). In the record, `conditions["model"]` names the model inside its wrappers (`class`, `config_sha256`, `weights_sha256`), the method's components under `components`, and, under `method`, the method's `time_input` and, with `weights_sha256=True`, the SHA-256 of the method's own tensors (`None` when it has none). These three identity fields differ from a composed model's record by construction; the other fields and the per-example values are the composed model's.

## What was checked

On the CPU, in float32 unless said otherwise, with small random models, against the composed model with the same weights in the same process and, where the environment is the recorded one, against outputs recorded before this work (DLMKit's Transformer with `mdlm_method`, and `LLaDAModelLM` with `llada_method`):

- predictions (every field, with and without padding, structure and position ids), losses, metrics and gradients, bit for bit; the samplers' tokens and model calls, in the loop and the step forms; for LLaDA, the cached predictions and gradient checkpointing;
- the earlier implementation's golden outputs for the Transformer with MDLM, and the recorded LLaDA samples;
- reading a checkpoint in the published layout with nothing missing, unexpected or mismatched, saving it under the same names and values, and reading the save back; sharded saves; each LLaDA configuration read with its own classes in either order of the two registrations;
- the configuration's refusals against the port's conversion, field by field;
- `DiffusionModule`: three steps with AdamW and with Muon, the moving average, the evaluation records, resuming, and DDP on two CPU processes; `DiffusionTrainer`: the losses and weights, gradient accumulation, `bf16` on the CPU, the columns kept, evaluation and prediction, resuming, the callbacks and DDP on two CPU processes;
- LoRA through PEFT (training and reloading saved adapters) and `device_map` (on the CPU and with a block offloaded to the disk);
- evaluation: every task, a sampler sweep, a prompted LLaDA task, user tasks and the result types read back from JSON.

Not verified: GPUs in general, mixed precision on a GPU, `fp16` and gradient scaling, and training across several GPUs; the published weights (the comparison of `LLaDAModelLM` with the publisher's network on the LLaDA-8B-Instruct weights has a test that runs only where those weights and the reference GPU are available, and CI does not run it), and real checkpoints of any other kind; whether a method left on the CPU works with a model on another device.
