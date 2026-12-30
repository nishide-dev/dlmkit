# Models and methods

This page describes how DLMKit is put together: a model is a transformers model (a `PreTrainedModel` with its own configuration and weights), under the publisher's names where a publisher released it, and the diffusion method (the process, the parameterization and the objective) is an object outside it, given to the model when it is used. It covers the method and its presets, binding, swapping, saving, the model families, training with Lightning and with transformers' `Trainer`, evaluation, and known limitations. [Train and sample a model](../guides/train-and-sample.md) is the step-by-step version, [The networks](model.md) how a network is called, and [What the tests compare](../validation/models-and-methods.md) what was checked and what was not.

Status: implemented (since 0.4.0). The names are public in three places: `dlmkit.methods` has `DiffusionMethod`, `BoundMethod` and the functions that return a method or a sampler, `dlmkit.models` the models, and `dlmkit.training` `DiffusionModule` and `DiffusionTrainer`.

Up to 0.3.0, one `DiffusionLanguageModel` held the network and the components together. That class is removed; the release notes of 0.4.0 (`docs/releases/v0.4.0.md` in the repository) say what replaces each of its names. Those of 0.5.0 say how the calls that took a bound object changed.

## What a model holds, and what a method holds

| | Held by | Saved |
|---|---|---|
| The network's weights and configuration, and an embedding table or an encoder where the family has one | The model, a `PreTrainedModel` | With `save_pretrained`: `config.json` and safetensors, in the publisher's names where the family has a publisher |
| The process, the parameterization, the objective, and what the network is conditioned on | A `DiffusionMethod`, built in code | Not with the model |
| The sampling loop and its settings | A sampler, built in code | Not with the model |

<figure class="dlm-figure">
--8<-- "model-method-sampler.svg"
<figcaption>The three objects, and the calls that take them. An arrow leads from an object to the calls it is used in. Only the model is written by <code>save_pretrained</code>. Simplified: <code>...</code> stands for arguments that are not drawn; some models also hold an embedding table or an encoder; <code>evaluate</code> takes a sampler only for a task that generates; and where the model's class declares defaults, <code>method=</code> and <code>sampler=</code> can be left out, and some of these classes have a <code>model.generate(...)</code> that runs the defaults: the points below name them.</figcaption>
</figure>

- **What takes what.** `method.loss(model, batch)` is the training loss. `sampler.sample(model, method=method, ...)` generates, and `evaluate(model, task, method=method, ...)` evaluates. `DiffusionTrainer(model, method, ...)` and `DiffusionModule(model, method, ...)` train. Each checks that the model fits the method ([Binding](#binding)).
- **No method is saved with the model.** The caller builds the method in code each time. Samplers and the evaluation can do without `method=` where the model's class declares a [default method](samplers.md#the-defaults-of-a-class), as `LLaDAModelLM`, `DreamModel`, `NemotronLabsDiffusionModel`, `NemotronLabsSigmaModel`, `FlungModel` and `DiffusionGemmaForBlockDiffusion` do. The default belongs to the class: it is not read from the weights, and weights trained with another method need theirs passed. The loss and the training always take the method.
- **Values of the method in a checkpoint.** Some checkpoints hold values that belong to their method, which the caller reads from the model and passes to a preset: a published BD3-LM checkpoint holds its block length and its range of training times ([BD3-LMs](../models/bd3lm.md#the-model)), the published `sedd-noeos-owt` a range of training times ([SEDD](../models/mdlm-and-sedd.md#sedd)), and a distilled Nemotron-Labs-Sigma checkpoint its number of steps.
- **`generate`.** The same six classes have a `generate`. Those of `LLaDAModelLM` ([LLaDA](../models/llada-and-dream.md#lladas-generate)), `DreamModel` ([Dream](../models/llada-and-dream.md#dreams-generate)), `NemotronLabsDiffusionModel` ([Nemotron-Labs-Diffusion](../models/nemotron-labs-diffusion.md#generate)), `NemotronLabsSigmaModel` ([Nemotron-Labs-Sigma](../models/nemotron-labs-sigma.md#generate)) and `FlungModel` ([FLUNG](../models/flung.md#generate)) run the default method and the default sampler of the class, and take neither as an argument. That of `DiffusionGemmaForBlockDiffusion` is transformers' own and does not go through DLMKit's method and sampler. The other classes, and methods, have none: call a sampler.

## The method

`DiffusionMethod(process, parameterization, objective, *, time_input="t")` (in `dlmkit.methods`) is an `nn.Module` whose children are the three components. It holds no network and no representation: an embedding table is the model's, and the model declares how it is read. So a method whose objective requires a representation (`requires_representation`: the Gaussian objectives and ELF's) is built, and `bind` checks the requirement against the representation the model declares ([Binding](#binding)). `time_input` is what the network is conditioned on, `"t"` or `"total_noise"` (the total noise `-log alpha_t` of the discrete family, which SEDD, UDLM and Duo read). The total noise is computed from the process in float64 and passed cast to float32.

- **Components checked once, at construction.** The method checks its components among themselves when it is built (the declarations of the objective and the parameterization, the objective's own `check`, and for `time_input="total_noise"` a finite total noise at `t = 1`, in float64 and float32). A combination that does not fit raises `IncompatibleComponentsError`, and no method is built. This check is not run again, not after `.to(...)` nor after a schedule's tensors are changed in place; each bind reads the process's and the objective's declarations again, but only to check them against the network ([Binding](#binding)).
- **Read-only.** Setting a component or `time_input` raises `AttributeError`; `swap` returns a new method ([below](#swapping)).

### The presets

`dlmkit.methods` has a function for the method and one for the sampler of each family. They return the components only, without a network, and they do not look at a model. The tables list all of them.

| Method | Components |
|---|---|
| `mdlm_method(*, mask_token_id, schedule=None, objective=None)` | `MaskedDiffusion(LogLinearInterpolatingSchedule(eps=1e-3), mask_token_id)`, `SUBSParameterization()`, `MDLMObjective(UniformTimeSampler(eps=1e-3, independent_strata=True))` |
| `bd3lm_method(*, mask_token_id, block_size, time_range)` | `MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), mask_token_id)`, `SUBSParameterization()`, `BlockDiffusionObjective(block_size, ClippedUniformTimeSampler(*time_range))`; with `time_range=None` the objective's own `UniformTimeSampler(eps=1e-3, independent_strata=True)` |
| `sedd_method(*, mask_token_id, time_range, schedule=None)` | `MaskedDiffusion(LogLinearInterpolatingSchedule(eps=1e-3), mask_token_id)`, `LogScoreParameterization(scale_by_noise=True)`, `ScoreEntropyObjective(UniformTimeSampler(eps=1e-3, low_discrepancy=False), score_from="log_score")`, `time_input="total_noise"`; with a `time_range`, the times are `ClippedUniformTimeSampler(*time_range, low_discrepancy=False, independent_strata=False)` |
| `sedd_uniform_method(*, vocab_size, schedule=None)` | `UniformDiffusion(LogLinearInterpolatingSchedule(eps=1e-3), vocab_size)`, `LogScoreParameterization()`, the objective of `sedd_method` with `time_range=None`, `time_input="total_noise"` |
| `udlm_method(*, vocab_size, schedule=None)` | `UniformDiffusion(LogLinearInterpolatingSchedule(eps=1e-3), vocab_size)`, `PlugInParameterization()`, `ScoreEntropyObjective(UniformTimeSampler(eps=1e-3, low_discrepancy=True), score_from="log_score")`, `time_input="total_noise"` |
| `duo_method(*, vocab_size, schedule=None)` | Those of `udlm_method` |
| `llada_method(*, mask_token_id=126336, objective=None)` | `MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), mask_token_id)`, `SoftmaxParameterization()`, `MDLMObjective(UniformTimeSampler(eps=1e-3, low_discrepancy=False))` |
| `dream_method(*, mask_token_id=151666, objective=None)` | Those of `llada_method`, with Dream's mask token |
| `nemotron_diffusion_method(*, mask_token_id=100, objective=None)` | Those of `llada_method`, with Nemotron-Labs-Diffusion's mask token |
| `diffusion_gemma_method(*, vocab_size=262144)` | `UniformDiffusion(LogLinearInterpolatingSchedule(eps=0.0), vocab_size)`, `SoftmaxParameterization()`, `InferenceOnlyObjective()` |
| `flung_method(*, objective=None)` | `GaussianDiffusion(LinearGaussianSchedule())`, `SoftmaxParameterization()`, `InferenceOnlyObjective()`; to train, pass the objective of `flung_objective` (below) |
| `elf_method(*, objective=None)` | `GaussianDiffusion(LinearGaussianSchedule(noise_scale=2.0))`, `X0Parameterization()`, `ELFObjective` with the values of the published training, `mask_padding_in_denoiser=False` among them ([ELF](../models/elf.md)) |
| `nemotron_sigma_method()` | `GaussianDiffusion(CosineGaussianSchedule())`, `SoftmaxParameterization()`, `InferenceOnlyObjective()` |
| `gaussian_embedding_method(*, prediction="x0", objective=None)` | `GaussianDiffusion(CosineGaussianSchedule())`, `X0Parameterization()`, `GaussianX0Objective()`; with `prediction="velocity"`, `GaussianDiffusion(LinearGaussianSchedule())`, `VelocityParameterization()`, `GaussianX0Objective(weighting="velocity")` |

`gaussian_embedding_method`'s combinations are DLMKit's choices. The objective of `nemotron_sigma_method`, `diffusion_gemma_method` and, unless one is given, `flung_method` refuses the loss: these are for inference only.

The training objective of FLUNG has a function of its own, for `flung_method(objective=...)` over an `EmbeddingDiffusionModel`:

| Objective | Settings |
|---|---|
| `flung_objective(*, vocab_size=None, embedding_dim=None, row_norm=None, time_mean=None)` | `GaussianCrossEntropyObjective(0.5, LogitNormalMixtureTimeSampler(time_mean))`; without `time_mean`, the mean is the logit of the decodability boundary of the other three values |

It takes `time_mean` alone or all three of the other values, and raises `ValueError` otherwise. `FlungModel`, the network of the published weights, cannot be trained: `bind` refuses this objective with it.

| Sampler | Settings |
|---|---|
| `mdlm_sampler()` | `MaskedAncestralSampler(LinearTimeGrid(1000, t_end=1e-5), final_step="argmax")` |
| `bd3lm_sampler(*, block_size)` | `BlockDiffusionSampler(block_size)` |
| `sedd_sampler()` | `AnalyticScoreSampler(LinearTimeGrid(1024, t_end=1e-5), final_step="denoise")` |
| `udlm_sampler()` | `InterpolatingAncestralSampler(LinearTimeGrid(128, t_end=1e-5), final_step="stop")` |
| `duo_sampler()` | `InterpolatingAncestralSampler(LinearTimeGrid(1024, t_end=1e-5), sampling_dtype="float64", final_step="denoise")` |
| `duo_distilled_sampler()` | `InterpolatingAncestralSampler(LinearTimeGrid(8, t_end=1e-5), sampling_dtype="float64", final_step="greedy")` |
| `llada_sampler()` | `LLaDASampler()` |
| `dream_sampler()` | `DreamSampler()` |
| `diffucoder_sampler()` | `DreamSampler(eps=1e-12)` |
| `nemotron_diffusion_sampler(*, block_length=32, threshold=0.9, eos_token_id=11, pad_token_id=11, use_cache=True)` | `NemotronDiffusionSampler` with these values |
| `diffusion_gemma_sampler(*, canvas_length=256)` | `DiffusionGemmaSampler(canvas_length=canvas_length)` |
| `flung_sampler()` | `FLUNGBlockSampler(eos_token_id=151645, pad_token_id=151643)` |
| `elf_sampler()` | `ELFSampler(32, gamma=1.5, guidance_scale=3.0)` |
| `nemotron_sigma_sampler()` | `NemotronSigmaSampler()` |
| `nemotron_sigma_distilled_sampler(steps)` | `NemotronSigmaSampler(steps, method="fresh_x0", block_length=32, score_temp=1.0)` |
| `gaussian_ancestral_sampler(num_steps, *, float64_posterior=False)` | `GaussianAncestralSampler(LinearTimeGrid(num_steps), float64_posterior=float64_posterior)` |
| `gaussian_ode_sampler(num_steps, *, method="euler")` | `GaussianODESampler(LinearTimeGrid(num_steps, t_end=0.0), method=method)` |

`mdlm_method`, `bd3lm_method` and `sedd_method` have no default mask token, and `sedd_uniform_method`, `udlm_method` and `duo_method` no default vocabulary: the method is built apart from the network, so the caller gives them. `bd3lm_method` also requires the block length and the range of training times (or `None`), which a published BD3-LM checkpoint holds: a method reads nothing from a model, so the caller reads them from the network under the publisher's names, `model.config.block_size` and `model.time_range()`, and passes them. When to read the range, and what a file without it gives, is in [BD3-LMs](../models/bd3lm.md#the-model). `sedd_method` requires the range (or `None`) for the same reason: [SEDD](../models/mdlm-and-sedd.md#sedd). `flung_objective` takes the number of tokens, the width and the row norm of the model's table, which place its distribution of times, or the mean of the times itself, for the same reason: [FLUNG's flow](../models/embedding-diffusion.md#flungs-flow-over-a-learned-embedding). The defaults of the other masked methods are the mask tokens of the published models. Each call builds new components, except that a `schedule` or `objective` passed in is used as it is, not copied (`swap`, by contrast, copies every component, the replacements included).

D3PM has no preset: build a `DiffusionMethod` with `D3PMObjective`, on absorbing or uniform diffusion.

### Swapping

`method.swap(objective=...)` (or `process=`, `parameterization=`) returns a new method built from deep copies of the components, so it is checked as a new method; the original method and the components passed in are not changed. Another time input needs a new `DiffusionMethod`; another network is another model bound to the same method. [Swap one component](../guides/swap-a-component.md) is the step-by-step version.

```python
from dlmkit.methods import mdlm_method
from dlmkit.objectives import MDLMObjective
from dlmkit.schedules import UniformTimeSampler

method = mdlm_method(mask_token_id=63)
variant = method.swap(
    objective=MDLMObjective(UniformTimeSampler(low_discrepancy=False))
)
assert variant is not method and variant.process is not method.process
assert method.objective.time_sampler.low_discrepancy
assert not variant.objective.time_sampler.low_discrepancy
```

## Binding

`method.bind(model)` checks the model against the method and returns a `BoundMethod`, the object that predicts. The loss, the samplers, the evaluation and the training bind the model they are given, so using a model takes no call of `bind`. It is for code that extends DLMKit: a prediction outside a sampler, a sampling loop or an objective of your own ([Write a new method](../guides/new-method.md)). `method.loss(model, batch, generator=None)` is `method.bind(model)(**batch, generator=generator)`.

The checks run at every bind, and so at every loss and every run of a sampler, in this order; a mismatch raises `IncompatibleComponentsError`:

1. When the model declares a representation (its `token_representation`) or the objective requires one, the components are checked with the declared one (`dlmkit.protocols.check_components`). A model that declares none is refused with `<objective> requires a representation satisfying <protocol>, but the model has none`. Otherwise the check at construction, made without a representation, is not repeated.
2. The network's `vocab_size` equals the process's `vocab_size` and contains its `mask_token_id`.
3. The network's `embedding_dim` equals the representation's, and its `vocab_size` equals the representation's (a network that reads continuous states and returns logits over the representation's tokens).
4. The state type the network reads (`state_type`) is the one the objective produces.
5. The network and the process have the capabilities the objective requires (`check_capabilities`, [Attention structure, position ids and a time per position](attention-structure.md)).

What the checks do not see:

- They read declarations, and evaluate no tensor, except that an objective's own check may evaluate the schedule (`ScoreEntropyObjective` with `score_from="log_score"` does). They cannot tell which method the weights were trained with: weights trained with another method bind without an error when the declarations fit ([Known limitations](#known-limitations)).
- What a parameterization reads from the network's raw output (logits or a continuous state) is not checked: a parameterization that expects a state, such as `X0Parameterization`, binds a network that returns logits, and the converse; the mismatch shows only later, as a shape error or, when the shapes broadcast, as a misleading loss.
- A method whose objective requires nothing, as `InferenceOnlyObjective` does, also binds a model that declares nothing ([DiffusionGemma](../models/diffusiongemma.md#a-bare-transformers-model-is-not-refused-everywhere)).

The bound object:

- **What the bound object has.** `process`, `parameterization`, `objective` (the method's), `representation` (`None`, unless the model declares how an embedding table that it holds is read, as `FlungModel`, `EmbeddingDiffusionModel` and `ELF` do), `time_input`, `network` (the model inside its wrappers), `config` and `device` (the model's; while its first parameter is offloaded, [the device it runs on](#known-limitations)), `get_input_embeddings()`, `predict(state, *, cache=None, commit_until=None)` and, as `forward`, the training loss ([Prediction and loss](model.md#prediction-and-loss)).
- **Children, not copies.** The bound object is an `nn.Module` whose two children are the objects given: `model` and `method`. Binding changes neither their owners nor their modes. Samplers and evaluation switch both children to evaluation mode while they run and restore each module's mode afterwards, also after an exception.
- **Wrappers.** `model` may be wrapped for training: `DistributedDataParallel`, `DataParallel` or a PEFT `PeftModel`. The declarations are read from the model inside, and every call goes through `model` as given, so the wrapper's hooks run. A `torch.compile` wrapper is not removed; its class declares no capability, so a compiled model can be refused. The declaration of a representation is read through it.
- **Devices.** Binding moves nothing. `model.to(...)` moves the model alone, since the model does not hold the method; `bound.to(...)` moves both children. A method's tensors (a schedule's buffers; the presets have none) stay where they are until the caller moves them.

The example below builds a small LLaDA network ([LLaDA](../models/llada-and-dream.md#the-llada-model)) and shows the checks and the save:

```python
import json
import tempfile
from pathlib import Path

import torch

from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods import llada_method, mdlm_method
from dlmkit.models import LLaDAConfig, LLaDAModelLM
from dlmkit.objectives import D3PMObjective
from dlmkit.types import DiffusionState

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
else:
    raise AssertionError("the swap should have been refused")

# Binding checks the network: a mask token outside its vocabulary is refused.
try:
    mdlm_method(mask_token_id=100).bind(model)
except IncompatibleComponentsError as error:
    print(error)
else:
    raise AssertionError("the binding should have been refused")

# The loss binds, and so checks, on every call.
batch = {"input_ids": torch.randint(0, 63, (2, 8))}
generator = torch.Generator().manual_seed(0)
output = method.loss(model, batch, generator=generator)
loss = output.loss
assert loss.ndim == 0 and torch.isfinite(loss)

# The model saves its configuration and weights only: nothing of the method.
with tempfile.TemporaryDirectory() as directory:
    model.save_pretrained(directory)
    saved = json.loads((Path(directory) / "config.json").read_text())
assert saved["model_type"] == "llada"
assert not {"process", "parameterization", "objective", "sampler"} & set(saved)

# In an extension: the bound object holds the objects given, and predicts.
bound = method.bind(model)
assert bound.model is model and bound.method is method
state = DiffusionState(x=torch.full((2, 8), 63), t=torch.ones(2))
with torch.no_grad():
    prediction = bound.predict(state)
assert prediction.logits.shape == (2, 8, 64)
```

## Saving and loading

- `model.save_pretrained(directory)` writes the model's configuration and weights, and `from_pretrained` of its class or `AutoModel.from_pretrained` reads them back ([Loading weights](../models/loading.md)). Nothing of the method is in the directory: keep the code that builds it with the model.
- A registered component can be written as a plain dict and rebuilt from it (`dlmkit.registry.to_config`, `from_config`, [Registry](registry.md)); evaluation records use this. Nothing writes that dict beside a model for you.
- A method's own trainable weights, if a component of yours has any, are saved in the Lightning module's checkpoints only ([Training](#training)).
- A directory saved by the `DiffusionLanguageModel` of 0.3.0 or earlier is not read by these classes, and there is no conversion.

## The families

The published checkpoints one by one, each with its pinned revision, its method and its sampler, are in [Known checkpoints](../models/loading.md#known-checkpoints).

| Family | The model, and how the published files are read | Method | Sampler | Training |
|---|---|---|---|---|
| LLaDA | `LLaDAModelLM`, with `from_pretrained` | `llada_method()` | `llada_sampler()` | Yes |
| Dream, DiffuCoder | `DreamModel`, with `from_pretrained` | `dream_method()` | `dream_sampler()`, or `diffucoder_sampler()` for DiffuCoder | Yes |
| Nemotron-Labs-Diffusion | `NemotronLabsDiffusionModel`, with `from_pretrained` | `nemotron_diffusion_method()` | `nemotron_diffusion_sampler()` (other values for the Base models, [why](../models/nemotron-labs-diffusion.md#the-end-of-sequence-id-of-the-base-models)) | Yes |
| MDLM | `MDLM`, with `from_pretrained` | `mdlm_method(mask_token_id=...)` | `mdlm_sampler()` | Yes |
| BD3-LM | `BD3LM`, with `from_pretrained` | `bd3lm_method(...)`, with the values the checkpoint holds ([which](../models/bd3lm.md#the-model)) | `bd3lm_sampler(block_size=...)` | Yes |
| SEDD | `SEDD`, converted once with `convert_checkpoint("sedd-small", ...)`; or `BD3LM`, with `from_pretrained`, for `sedd-noeos-owt` ([SEDD](../models/mdlm-and-sedd.md#sedd)) | `sedd_method(mask_token_id=..., time_range=...)`, or `sedd_uniform_method(vocab_size=...)` | `sedd_sampler()` | Yes, with `SEDD`; not tried with `BD3LM` in the layout of `sedd-noeos-owt` |
| UDLM | `UDLM`, with `from_pretrained` | `udlm_method(vocab_size=...)` | `udlm_sampler()` | Yes |
| Duo | `DUO`, with `from_pretrained` | `duo_method(vocab_size=...)` | `duo_sampler()`, or `duo_distilled_sampler()` for `duo-distilled` | The loss is tested; the entry points and LoRA were tried with UDLM only, whose network and method are the same |
| ELF | `ELF`, converted once with `convert_checkpoint("elf-b", ...)` ([ELF](../models/elf.md)) | `elf_method()` | `elf_sampler()` | Yes; under DDP `DiffusionTrainer` needs a setting ([Known limitations](#known-limitations)) |
| FLUNG, the published network | `FlungModel`, with `from_pretrained` | `flung_method()` | `flung_sampler()` | No: inference only, the loss raises `ValueError` |
| Nemotron-Labs-Sigma | `NemotronLabsSigmaModel`, with `from_pretrained` | `nemotron_sigma_method()` | `nemotron_sigma_sampler()`, or `nemotron_sigma_distilled_sampler(steps)` for a distilled checkpoint | No: inference only, the loss raises `ValueError` |
| Gaussian embedding diffusion | `EmbeddingDiffusionModel`, built in code; DLMKit reads no published weights for it | `gaussian_embedding_method(...)` | `gaussian_ancestral_sampler(num_steps)` or `gaussian_ode_sampler(num_steps)` | The loss and the two entry points; LoRA was not checked |
| FLUNG's flow over a learned embedding | `EmbeddingDiffusionModel` over a DDiT, built in code; DLMKit reads no published weights for it | `flung_method(objective=flung_objective(...))`, with the sizes of the model's table ([its section](../models/embedding-diffusion.md#flungs-flow-over-a-learned-embedding)) | `FLUNGSampler(LinearTimeGrid(128, t_end=0.01))` | The loss and the two entry points, self-conditioning included; LoRA was not checked |
| DiffusionGemma | `DiffusionGemmaForBlockDiffusion.from_pretrained(...)` of `dlmkit.models`, which extends transformers' class; the Auto classes give transformers' | `diffusion_gemma_method()` | `diffusion_gemma_sampler()` | No: inference only, the loss raises `ValueError` |

"Yes" means that the loss, the two training entry points and LoRA are tested at small sizes ([What the tests compare](../validation/models-and-methods.md)); it does not mean that the publishers' training is reproduced. In particular, the published Nemotron-Labs-Diffusion loss also has an autoregressive term, which `nemotron_diffusion_method` leaves out.

The pages of the families: [LLaDA and Dream](../models/llada-and-dream.md), [Nemotron-Labs-Diffusion](../models/nemotron-labs-diffusion.md), [MDLM and SEDD](../models/mdlm-and-sedd.md), [BD3-LMs](../models/bd3lm.md), [UDLM and Duo](../models/udlm-and-duo.md), [ELF](../models/elf.md), [Diffusion over an embedding table](../models/embedding-diffusion.md), [DiffusionGemma](../models/diffusiongemma.md), [FLUNG](../models/flung.md) and [Nemotron-Labs-Sigma](../models/nemotron-labs-sigma.md).

D3PM needs no class of its own: a `DiffusionMethod` with `D3PMObjective` is tested over DLMKit's own `TransformerModel`.

### Registration with transformers' Auto classes

`import dlmkit.models` registers the classes of every family of the table but DiffusionGemma with `AutoConfig` and `AutoModel` for this process, and nothing else. They are the twelve `model_type`s `"llada"`, `"Dream"`, `"nemotron_labs_diffusion"`, `"mdlm"`, `"udlm"`, `"DUO"`, `"bd3lm"`, `"sedd"`, `"elf"`, `"flung"`, `"dlmkit_embedding_diffusion"` and `"nemotron_labs_sigma"`. DLMKit's other networks, such as `DDiTModel` and `TransformerModel`, are read with `from_pretrained` of their own class. `import dlmkit` alone registers nothing. If another class is already registered under one of the `model_type`s that DLMKit registers, the import raises `ValueError` with the names of both classes and registers nothing: transformers' own `register` replaces a registration made by another library without an error, so DLMKit looks first. Importing again, or reloading `dlmkit.models`, raises nothing. Removing DLMKit's modules from `sys.modules` and importing them again in the same process defines new classes, and raises the same error. The import does not see a library that registers the same `model_type` after it. `from_pretrained` of a model class does not use the registration. DiffusionGemma is registered by transformers, and DLMKit adds nothing to that.

## Training

Both entry points train the families of [the table above](#the-families) that have a loss; `FlungModel`, Nemotron-Labs-Sigma and DiffusionGemma cannot be trained, since their loss is refused. BD3-LM's objective needs every batch to be a whole number of blocks long. No method DLMKit ships has trainable weights. For a component of your own that has them, only the Lightning module trains them; `DiffusionTrainer` refuses a method with a parameter that requires a gradient (`ValueError`), since `Trainer`'s optimizer holds the model's parameters only. ELF under DDP needs a setting of `DiffusionTrainer` ([Known limitations](#known-limitations)). Both check the model against the method when they are built and at every loss.

**Lightning (extra `lightning`).** `DiffusionModule(model, method, *, seed, val_seed, learning_rate, weight_decay, betas, eps, warmup_steps, warmup_offset, optimizer, max_grad_norm)` (in `dlmkit.training`) is a Lightning module ([Lightning](data-and-training.md#lightning-extra-lightning) has its seeds, optimizers, warmup and logging). Its steps compute `method.loss(model, batch, generator=...)`. It holds the model and the method as its submodules `model` and `method`, so Lightning moves both. `EMACallback` averages the model alone, and `EvaluationCallback` evaluates the model bound to the module's method.

- A checkpoint's `state_dict` holds the model's tensors under `model.` and the method's own tensors under `method.` (none for the presets); resuming restores both strictly.
- A method's trainable weights are trained with the model's, by the same optimizer and settings. Those that only the method holds are in the module's checkpoints and in `module.method.state_dict()`, but not in what `module.model.save_pretrained(...)` writes, which is the model alone: there is no saved format for a method. `EMACallback` does not average them, so the validation during `fit`, and `EvaluationCallback` with `ema`, use the averaged model with the method's current training weights.
- A parameter that a component shares with the model (the same tensor object) is the model's: the optimizer takes it once, `save_pretrained` writes it, and the moving average is swapped into it, so the method uses the average too. A checkpoint names it under `model.` and under `method.`. Build such a method with `DiffusionMethod(...)`; `swap` copies the components, so the copy is no longer shared. This is for parameters: if a shared buffer changed after the last optimizer step, a checkpoint saved while the average is in place holds the average's older copy under `method.`.
- The module saves no hyperparameters. `DiffusionModule.load_from_checkpoint(path)` therefore needs `model=` and `method=` again (without them it raises `TypeError`), and its settings are the defaults unless they are passed too.

**transformers' `Trainer` (extra `accelerate`).** `DiffusionTrainer(model, method, args=None, **kwargs)` (in `dlmkit.training`) is a `Trainer` whose loss is `method.loss(model, inputs)`, with `model` as `Trainer` passes it (the DDP wrapper under DDP). The objective draws from torch's default generators, which `StepSeedCallback` seeds.

- Evaluation and prediction give the same loss without gradients, and no predictions or labels.
- With `remove_unused_columns` (the default), it keeps the columns the loss reads (`input_ids`, `attention_mask`, `labels`), the extra inputs the objective names, and `Trainer`'s label columns. `prompt_ids` and `completion_ids` are dropped: pass `remove_unused_columns=False` for such examples.
- Every `EvaluationTrainerCallback` among its callbacks evaluates the model bound to the method. Such a callback belongs to one `DiffusionTrainer` at a time: a `DiffusionTrainer` refuses, with `ValueError`, an `EvaluationTrainerCallback` that another `DiffusionTrainer` still owns. Remove it from that trainer first (`remove_callback` or `pop_callback`), or build one per trainer. Other callbacks, and other trainers, are not concerned.
- Refused when it is built (`ValueError`): more than one visible GPU in one process without distributed training (`TrainingArguments.n_gpu > 1`, where `Trainer` can use `DataParallel`; launch one process per GPU instead), `TrainingArguments.torch_compile`, `compute_metrics`, `compute_loss_func` and a nonzero `label_smoothing_factor`. The GPU check is conservative: it also refuses models that `Trainer` would not wrap in `DataParallel`.
- Mixed precision (`bf16`, `fp16`): the method's loss is computed inside Accelerate's autocast context and, when Accelerate's native mixed precision is on, its outputs are converted to float32 as Accelerate converts a model's outputs. Accelerate also wraps the model's `forward`, as `Trainer` does for any model, so the network's raw output (the logits) reaches the parameterization in float32, not in autocast's dtype. Accelerate's public `unwrap_model(model, keep_fp32_wrapper=False)` removes that wrapper (there is no configuration option for it); DLMKit does not use it because it changes the model's wrapper for good: `EvaluationTrainerCallback` then refuses the model under mixed precision, and `evaluate()` before `train()` wraps the model again. The parameterizations of the discrete methods (`SUBSParameterization`, `SoftmaxParameterization`, `LogScoreParameterization` and `PlugInParameterization`) cast the raw output to float32 before they compute, so the wrapper does not change the values, and for a single use of the raw output its gradient is rounded to the lower precision once either way. The wrapper can change the gradients when the raw output receives gradients from more than one use at the same positions, or is computed on in the lower precision before a cast; a custom objective can do so. Block diffusion's autoregressive term is not such a case: its diffusion term reads the noisy half of the two-stream state and its autoregressive term the clean half. Other discrete objectives were read, not measured: D3PM's bound and auxiliary cross-entropy both read the same parameterized log-probabilities, not the raw output. With `EmbeddingDiffusionModel` and `ELF` both entry points are tested in float32, not under mixed precision (some of these methods use the raw output in its own dtype or in two places). What was measured is in [`DiffusionTrainer` under mixed precision](../validation/models-and-methods.md#diffusiontrainer-under-mixed-precision).
- The method is not moved: `Trainer` moves the model, and the caller puts the method on the model's device (`method.to(device)`) before training.
- `Trainer`'s checkpoints hold the model (its configuration and weights), the optimizer, the scheduler and the generator states, nothing of the method. A resumed run is given the method again, and a resumed run with another method is not detected.

## Evaluation

`evaluate(model, task, method=method, ...)` and `sweep_samplers` take the model and the method; without `method=`, with the [default method of the model's class](samplers.md#the-defaults-of-a-class) ([Evaluation](evaluation/index.md)). The training callbacks evaluate the model and the method being trained. In the record, `conditions["model"]` describes the model inside its wrappers (`class`, `config_sha256`, and `weights_sha256`, which is the SHA-256 of its weights with `weights_sha256=True` and `None` without), the method's components under `components`, and, under `method`, the method's `time_input` and `state_sha256`, the SHA-256 of the method's own tensors, which is `None` without `weights_sha256=True` and also when the method holds no tensor. `buffer_dtypes` counts the model's buffers, among them the tensors that the files of the five DDiT classes store and the network does not compute with. DiffusionGemma, `FlungModel` and Nemotron-Labs-Sigma run generation tasks only.

The lm-evaluation-harness adapter ([Integrations](integrations.md#the-lm-evaluation-harness-exit-extra-lm-eval)) takes the model, the method and the sampler in the same way (`HarnessLM(model, tokenizer, method=method, sampler=...)`). A model can be read quantized with `AutoModel.from_pretrained(..., quantization_config=...)`; one torchao configuration (int8, weight-only) is tested, on small Dream and Nemotron-Labs-Diffusion models.

## Known limitations

Where the weights are placed (`device_map`, offloading):

- **DiffusionGemma's embeddings offloaded.** With a `device_map` that offloads the token embeddings (`"disk"`, or `"cpu"` when other modules are on a GPU), a prediction with a self-conditioning estimate is refused before either stack runs or the cache is modified (`IncompatibleComponentsError`). A prediction without an estimate is not refused; on small CPU models it was, bit for bit, that of the model loaded whole. transformers' decoder embeds the estimate with the embedding's weight, which it reads outside the embedding's own call, where Accelerate has not loaded it. On the CPU torch multiplies by that placeholder without an error and returns uninitialized memory, so transformers' own `generate`, which DLMKit does not check, gives wrong tokens or fails there. The sampler self-conditions from a canvas's second step, so put the token embeddings and `lm_head`, which share one weight, on the device the model runs on. A model dispatched with Accelerate's `dispatch_model(..., preload_module_classes=["DiffusionGemmaDecoderModel"])`, with the whole decoder offloaded, is not refused, and on a small model on the CPU its predictions were those of the model loaded whole; each call then loads the whole decoder. transformers' `from_pretrained` does not pass that option. None of this was run on a GPU: the case of `"cpu"` was simulated with Accelerate's `cpu_offload(model, execution_device=torch.device("cpu"))`, not run with a `device_map`. The encoder's and the decoder's layer of one index share weights: put both on the disk or neither, since with one of them there the loading or the first call fails (seen in separate runs on small models on the CPU; no test pins it).
- **The first parameter offloaded.** transformers gives the first parameter's device as a model's `device`, which is `meta` while Accelerate offloads that parameter (the token embedding in most families, a tensor of the model itself in `ELF`). `bound.device`, and a sampler or an evaluation called without `device=`, then use the execution device of the first Accelerate hook that names a usable one, in the order of `modules()` (the wrappers around a bound model first). The network's own `device` stays `meta`, as in transformers. The rule suits a model that Accelerate dispatched, whose own hook names the main device, or one offloaded to a single device. It does not find the input device in general: `modules()` is the order of registration, not of the calls, and the hooks of a model on several devices can name different ones. Pass `device=` where it does not hold. On small CPU models of every family but DiffusionGemma and Nemotron-Labs-Sigma, a sampler without `device=` gave the samples of the model in memory bit for bit, with the first parameter on the disk and with every weight kept in CPU memory (simulated with `cpu_offload`, as above); a map cannot put the first parameter of the bound `ELF` on the disk (below). None of this was run on a GPU or on several devices. DiffusionGemma ran the same way with one step per canvas; from a canvas's second step the sampler feeds an estimate back, which the previous item refuses on such a placement, except with the whole decoder loaded for its call. A model on the meta device without a hook that names a device has none to run on: `bound.device` and a sampler without `device=` raise `IncompatibleComponentsError`.
- **Layers on the disk need `accelerate>=1.15.0`**, which the extra `accelerate` requires. With earlier releases that were run (1.7.0, 1.8.0, 1.10.0, 1.13.0 and 1.14.0), DiffusionGemma's shared layers received each other's weights and the calls failed; the other releases before 1.15.0 were not run.
- **Weights that Nemotron-Labs-Sigma reads directly.** The network reads the weights of its `replaid_*` modules, and the sampler reads the embedding table and `gamma_bounds`, outside those modules' own calls, where neither Accelerate's hooks nor PEFT's layers act.

  - Offloaded, such a weight is refused with `IncompatibleComponentsError` before the cache is written: keep the `replaid_*` modules and `gamma_bounds` on the device the model runs on. `gamma_bounds` may be offloaded when the sampler is given `sampling_gamma_bounds`, and the backbone's modules and `diffusion_head` can be offloaded. With Accelerate's `preload_module_classes=["NemotronLabsSigmaModel"]`, which loads every weight for the network's call, that call is not refused, and in a test on a small model on the CPU its output was that of the model in memory. Sampling with that dispatch was not checked: the sampler reads the embedding table and `gamma_bounds` outside the call, where the preload does not act.
  - An active LoRA adapter on `replaid_input_linear`, `replaid_selfcond_linear` or `replaid_gamma_linear` that is not merged is refused with `IncompatibleComponentsError` by the first call that reads the layer's weight, before that call writes to the cache; PEFT attaches it without an error. `target_modules="all-linear"` includes these three layers and is refused too. So is an adapter on the embedding table (`target_parameters=["replaid_embedding_matrix.matrix"]`). `replaid_selfcond_linear` is read only when a noisy position has a self-conditioning estimate. Adapt the backbone's layers and `diffusion_head` instead, or merge the adapter with `merge_and_unload()`. With several active adapters on a layer, every one must be merged, also when they are of different types and PEFT nests their layers (`mixed=True`). An adapter that is disabled and not merged, or not the active one, is not refused: the base weight is then the right one. One that is merged and then disabled is refused, because PEFT takes it out of the weight only in the layer's own call; call `unmerge_adapter()` first. The tests use small models on the CPU. For their seeded non-zero adapters they show that `merge_and_unload()` changes the logits of one call; that the merged model gives the outputs LoRA intends is not verified.
- **ELF's own tensors in a `device_map`.** The five parameters that `ELF` itself holds (`t_emb_tokens`, `self_cond_cfg_tokens`, `mode_tokens`, `proj_bias`, `unembed_bias`) are in no module. A map with several places must name them, Accelerate warns that the names match no submodule, and one that puts `t_emb_tokens` on the disk raises `ValueError`.
- **ELF's referenced encoder offloaded.** An encoder with a source (`encoder_source`) is read from it after the rest of the model has been loaded and placed. With a `device_map` that offloads weights of `encoder` (`"disk"`, or `"cpu"` when other modules are on a GPU), those values would be lost, so `from_pretrained` raises `IncompatibleComponentsError`, also for a model that would only sample. Keep `encoder` on the device the model runs on. An encoder offloaded after the model was read, with Accelerate's `disk_offload(model.encoder, ...)`, gave the encodings of the model in memory bit for bit in a test on a small model on the CPU. None of this was run on a GPU: the case of `"cpu"` was simulated with `cpu_offload`, as above.

Training:

- **ELF with `DiffusionTrainer` under DDP.** Set `ddp_find_unused_parameters=False` in the `TrainingArguments`. By default `Trainer` has DDP look for parameters that the output of `forward` does not depend on; the loss applies ELF's unembedding to that output, outside `forward`, so DDP takes it for unused and the first backward pass raises `RuntimeError` (`... has been marked as ready twice`). Every loss of `ELFObjective` uses every trainable parameter, also without a decoding row, so nothing is unused. `DiffusionModule` is not concerned.
- **Gradient checkpointing.** `LLaDAModelLM`, `DreamModel` and `NemotronLabsDiffusionModel` have it, tested only with transformers' default, `use_reentrant=False`. `MDLM`, `BD3LM`, `SEDD`, `UDLM`, `DUO`, `ELF` and `EmbeddingDiffusionModel` refuse to enable it with `ValueError`: these networks have no checkpointed layers. `FlungModel` and Nemotron-Labs-Sigma are not trained.
- **DiffusionGemma with reentrant gradient checkpointing.** Keep transformers' default, `use_reentrant=False`. With `True`, the backward pass of a prediction in training mode, without a cache, can raise a `RuntimeError`, complete with wrong gradient values, or be right, depending on the configuration; that it completes is no check of the gradients. DLMKit does not check for this. The configurations tested, on small models on the CPU, are in [The cache of a clean prefix](attention-structure.md#the-cache-of-a-clean-prefix).
- **No cache under gradient checkpointing.** In training mode with gradients enabled, a LLaDA, Dream, Nemotron-Labs-Diffusion or DiffusionGemma network with gradient checkpointing on refuses a cache, an empty one included, with `IncompatibleComponentsError` before its backbone runs, through `predict` and called directly: transformers would run the checkpointed layers without it, or, for DiffusionGemma, they would read it again in the backward pass, when it may have changed. ([The cache of a clean prefix](attention-structure.md#the-cache-of-a-clean-prefix).) The training loss uses no cache, and predictions in evaluation mode or under `torch.no_grad()` take one as usual.

What a method, a configuration or a save does not tell:

- **A method's values are not compared with the model.** `bind` reads declarations, and a method keeps no record of the model it was built for. Without an error, a model binds to: a method that its weights were not trained with; `flung_objective` with another table's sizes, which moves only the distribution of times; another `ELFObjective` than the published training's (`elf_method(objective=...)`); and `sedd_method` or `bd3lm_method` with another range of times than the checkpoint stores.
- **BD3-LM's stored range after a cast.** A cast down and back to float32 can round the range of training times without a message: read it before casting ([BD3-LMs](../models/bd3lm.md#the-model)).
- **ELF has no vocabulary to check against.** Neither the model nor its process declares one, so a token id that is a row of the encoder and not of the unembedding (32,100 to 32,127 in ELF-B's configuration) is not refused by a check: the denoising loss takes it, and the decoding loss fails with `IndexError`.
- **An override can leave a refused value in a configuration.** transformers sets the keyword arguments of a configuration's own `from_pretrained` after the configuration was checked, so `UDLMConfig.from_pretrained(path, cfg=True)`, `DUOConfig.from_pretrained(path, causal=True)`, `ELFConfig.from_pretrained(path, latent_std=-1.0)` or `EmbeddingDiffusionConfig.from_pretrained(path, tie_word_embeddings=True)` (and the same with another `network` or `representation` that does not fit) returns a configuration with the refused value. Building or loading a model with it raises the error of that value. An argument that names no attribute is dropped without a message. The tests show this for these four classes; for UDLM, Duo and the embedding model also through `AutoConfig`. When `EmbeddingDiffusionConfig` is given the dict of a child's fields (`representation={"normalize": False, "row_norm": 1.0}`), transformers builds the child again, so the child's constructor refuses the value at once. The `from_pretrained` of `UDLM`, `DUO` and `EmbeddingDiffusionModel` refuses an argument it does not know with `TypeError`.
- **`use_cache` in the configurations of `FlungModel` and Nemotron-Labs-Sigma.** `Trainer` sets this field on the configuration of the model it is given. `FlungConfig` and `NemotronLabsSigmaConfig` refuse it as a field they do not know, so a save whose configuration states it is written but does not read back; tests pin this. The two models cannot be trained anyway. The configurations of the other models keep the field; the networks of `MDLM` and `BD3LM` do not read it.
