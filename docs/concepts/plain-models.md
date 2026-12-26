# Plain models and methods

This page describes a second form of DLMKit's models: the network is a plain transformers model (a `PreTrainedModel` with its own configuration and weights), and the diffusion method (the process, the parameterization and the objective) is an object outside it, given to the network when it is used. It covers the method, binding a model to it, the LLaDA, Dream, Nemotron-Labs-Diffusion, MDLM, BD3-LM, SEDD, UDLM, Duo, ELF, FLUNG 8B and Nemotron-Labs-Sigma networks under the publishers' names, DLMKit's plain model of diffusion over an embedding table (Gaussian embedding diffusion and the flow of `flung_config`), transformers' own DiffusionGemma model, training with Lightning and with transformers' `Trainer`, evaluation, known limitations, and what was checked. [Train and sample a plain model](../guides/plain-models.md) is the step-by-step version.

Status: implemented, not public. The plain-model API this page describes is in private modules (their names start with an underscore: `dlmkit._methods`, `dlmkit.models._plain_registry`, the `_plain_configuration` and `_plain_modeling` modules of `dlmkit.models.llada`, `dlmkit.models.dream`, `dlmkit.models.nemotron_diffusion`, `dlmkit.models.ddit`, `dlmkit.models.elf`, `dlmkit.models.flung`, `dlmkit.models.nemotron_sigma` and `dlmkit.models.embedding`, `dlmkit.models.ddit._plain_udlm_duo`, the `_plain_conversion` modules of `dlmkit.models.ddit` and `dlmkit.models.elf`, `dlmkit.models.diffusion_gemma._plain_modeling`, `dlmkit.training._lightning`, `dlmkit.training._plain_trainer`). It ships with DLMKit but is not part of the public API: the public names and places are decided in a later stage of this work, and these names may change until then. The examples import it from the private modules for that reason. The samplers, objectives, evaluation functions and exceptions it is used with are DLMKit's public ones. The composed model ([Model structure](model.md)) is unchanged and remains the public form.

## The two forms

In the composed model, one `DiffusionLanguageModel` holds the network and the components, its `config.json` describes both, and the loss is computed in its `forward`. In the plain form, the two are apart:

| | Composed model | Plain model with a method |
|---|---|---|
| What is saved | A `config.json` describing the network and the components, and the network's weights | The network's `config.json` and weights only (`save_pretrained` of the plain model) |
| The components | Children of the model, rebuilt from its configuration | A `DiffusionMethod`, built in code by the caller |
| Prediction and loss | `model.predict(state)`, `model(**batch)` | `method.bind(model).predict(state)`, `method.loss(model, batch)` |
| Sampling | `sampler.sample(model, ...)`, `model.generate(...)` | `sampler.sample(method.bind(model), ...)`; no `generate`, except a trial one on Nemotron-Labs-Diffusion and transformers' own on DiffusionGemma |
| Training | `DiffusionLanguageModule`, `Trainer` | `DiffusionModule`, `DiffusionTrainer` |

The prediction and the loss of a bound model are computed by the same functions as the composed model's. With the same weights, components, inputs and random numbers, they gave bit-for-bit the same values in the comparisons listed under ["What was checked"](#what-was-checked); that is a result for those cases, not a guarantee for every wrapper, precision, device or custom component (under `DiffusionTrainer`'s mixed precision the computation differs, [Training](#training)).

No method object is saved with the model, and no method is chosen for it automatically: the caller builds the method in code each time. A checkpoint may still hold values that belong to its method, which the caller reads from the model and passes to a preset: a published BD3-LM checkpoint holds its block length and its range of training times ([BD3-LM](#bd3-lm)), the published `sedd-noeos-owt` a range of training times ([SEDD](#sedd)), and a distilled Nemotron-Labs-Sigma checkpoint its number of steps. Samplers generate: there is no `generate` on the method, on the bound object, or on any plain model but two: `NemotronLabsDiffusionModel`, which has one [on trial](#the-trial-generate), and transformers' DiffusionGemma model, whose `generate` is transformers' own and does not go through DLMKit.

## The method

`DiffusionMethod(process, parameterization, objective, *, time_input="t")` (in `dlmkit._methods.method`) is an `nn.Module` whose children are the three components. It holds no network and no representation: an embedding table is the model's, and the model declares how it is read. So a method whose objective requires a representation (`requires_representation`: the Gaussian objectives and ELF's) is built, and `bind` checks the requirement against the representation the model declares ([Binding](#binding)). `time_input` is what the network is conditioned on, `"t"` or `"total_noise"`, as in the composed model's configuration.

- **Components checked once, at construction.** The method checks its components among themselves when it is built: the composed model's first check (the declarations of the objective and the parameterization, the objective's own `check`, and for `time_input="total_noise"` a finite total noise at `t = 1`). A combination that does not fit raises `IncompatibleComponentsError`, and no method is built. This check is not run again, not after `.to(...)` nor after a schedule's tensors are changed in place; each bind reads the process's and the objective's declarations again, but only to check them against the network ([Binding](#binding)).
- **Read-only.** Setting a component or `time_input` raises `AttributeError`. `method.swap(objective=...)` (or `process=`, `parameterization=`) returns a new method built from deep copies of the components, so it is checked as a new method; the original method and the components passed in are not changed.
- **The presets** (in `dlmkit._methods.presets`) return the components of the composed presets without a network, except where the table says otherwise:

| Function | Components | Equal to the components of |
|---|---|---|
| `mdlm_method(*, mask_token_id, schedule=None, objective=None)` | `MaskedDiffusion(LogLinearInterpolatingSchedule(eps=1e-3), mask_token_id)`, `SUBSParameterization()`, `MDLMObjective(UniformTimeSampler(eps=1e-3, independent_strata=True))` | `mdlm_config` |
| `bd3lm_method(*, mask_token_id, block_size, time_range)` | `MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), mask_token_id)`, `SUBSParameterization()`, `BlockDiffusionObjective(block_size, ClippedUniformTimeSampler(*time_range))`; with `time_range=None` the objective's own `UniformTimeSampler(eps=1e-3, independent_strata=True)` | `bd3lm_config` |
| `sedd_method(*, mask_token_id, time_range, schedule=None)` | `MaskedDiffusion(LogLinearInterpolatingSchedule(eps=1e-3), mask_token_id)`, `LogScoreParameterization(scale_by_noise=True)`, `ScoreEntropyObjective(UniformTimeSampler(eps=1e-3, low_discrepancy=False), score_from="log_score")`, `time_input="total_noise"`; with a `time_range`, the times are `ClippedUniformTimeSampler(*time_range, low_discrepancy=False, independent_strata=False)` | `sedd_config`, with `time_range=None` |
| `sedd_uniform_method(*, vocab_size, schedule=None)` | `UniformDiffusion(LogLinearInterpolatingSchedule(eps=1e-3), vocab_size)`, `LogScoreParameterization()`, the objective of `sedd_method` with `time_range=None`, `time_input="total_noise"` | `sedd_config(graph="uniform")` |
| `udlm_method(*, vocab_size, schedule=None)` | `UniformDiffusion(LogLinearInterpolatingSchedule(eps=1e-3), vocab_size)`, `PlugInParameterization()`, `ScoreEntropyObjective(UniformTimeSampler(eps=1e-3, low_discrepancy=True), score_from="log_score")`, `time_input="total_noise"` | `udlm_config` |
| `duo_method(*, vocab_size, schedule=None)` | Those of `udlm_method` | `duo_config` |
| `llada_method(*, mask_token_id=126336, objective=None)` | `MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), mask_token_id)`, `SoftmaxParameterization()`, `MDLMObjective(UniformTimeSampler(eps=1e-3, low_discrepancy=False))` | `llada_config` |
| `dream_method(*, mask_token_id=151666, objective=None)` | Those of `llada_method`, with Dream's mask token | `dream_config` and `diffucoder_config` |
| `nemotron_diffusion_method(*, mask_token_id=100, objective=None)` | Those of `llada_method`, with Nemotron-Labs-Diffusion's mask token | `nemotron_diffusion_config` |
| `diffusion_gemma_method(*, vocab_size=262144)` | `UniformDiffusion(LogLinearInterpolatingSchedule(eps=0.0), vocab_size)`, `SoftmaxParameterization()`, `InferenceOnlyObjective()` | `diffusion_gemma_config`, but for the objective (there `D3PMObjective()`); both refuse the loss |
| `flung_8b_method()` | `GaussianDiffusion(LinearGaussianSchedule())`, `SoftmaxParameterization()`, `InferenceOnlyObjective()` | `flung_8b_config`, but for the objective (there `GaussianCrossEntropyObjective`, which needs a representation that rounds, `decode_logits`: `bind` refuses it with `FlungModel`, whose declaration does not round) |
| `flung_method(*, vocab_size, embedding_dim, row_norm, time_mean=None, objective=None)` | `GaussianDiffusion(LinearGaussianSchedule())`, `SoftmaxParameterization()`, `GaussianCrossEntropyObjective(0.5, LogitNormalMixtureTimeSampler(time_mean))`; with `time_mean=None`, the logit of the decodability boundary of the three sizes | `flung_config` (DLMKit's composed model, not FLUNG 8B) |
| `elf_method(*, objective=None)` | `GaussianDiffusion(LinearGaussianSchedule(noise_scale=2.0))`, `X0Parameterization()`, `ELFObjective` with the values of the published training, `mask_padding_in_denoiser=False` among them ([ELF](#elf-under-the-publishers-names)) | `elf_config` |
| `nemotron_sigma_method()` | `GaussianDiffusion(CosineGaussianSchedule())`, `SoftmaxParameterization()`, `InferenceOnlyObjective()` | `nemotron_sigma_config` |
| `gaussian_embedding_method(*, prediction="x0", objective=None)` | `GaussianDiffusion(CosineGaussianSchedule())`, `X0Parameterization()`, `GaussianX0Objective()`; with `prediction="velocity"`, `GaussianDiffusion(LinearGaussianSchedule())`, `VelocityParameterization()`, `GaussianX0Objective(weighting="velocity")` | No composed preset: DLMKit's choices, the combinations of its tests ([Gaussian embedding diffusion](#gaussian-embedding-diffusion-a-table-and-a-network)) |
| `mdlm_sampler()` | `MaskedAncestralSampler(LinearTimeGrid(1000, t_end=1e-5), final_step="argmax")` | `mdlm_config`'s `sampler` |
| `bd3lm_sampler(*, block_size)` | `BlockDiffusionSampler(block_size)` | `bd3lm_config`'s `sampler` |
| `sedd_sampler()` | `AnalyticScoreSampler(LinearTimeGrid(1024, t_end=1e-5), final_step="denoise")` | `sedd_config`'s `sampler`, for both processes |
| `udlm_sampler()` | `InterpolatingAncestralSampler(LinearTimeGrid(128, t_end=1e-5), final_step="stop")` | `udlm_config`'s `sampler` |
| `duo_sampler()` | `InterpolatingAncestralSampler(LinearTimeGrid(1024, t_end=1e-5), sampling_dtype="float64", final_step="denoise")` | `duo_config`'s `sampler` |
| `llada_sampler()` | `LLaDASampler()` | `llada_config`'s `sampler` |
| `dream_sampler()` | `DreamSampler()` | `dream_config`'s `sampler` |
| `diffucoder_sampler()` | `DreamSampler(eps=1e-12)` | `diffucoder_config`'s `sampler` |
| `nemotron_diffusion_sampler(*, block_length=32, threshold=0.9, eos_token_id=11, pad_token_id=11, use_cache=True)` | `NemotronDiffusionSampler` with these values | No composed preset stores one |
| `diffusion_gemma_sampler()` | `DiffusionGemmaSampler()` | No composed preset stores one |
| `flung_8b_sampler()` | `FLUNGBlockSampler(eos_token_id=151645, pad_token_id=151643)` | `flung_8b_config`'s `sampler` |
| `flung_sampler()` | `FLUNGSampler(LinearTimeGrid(128, t_end=0.01))` | `flung_config`'s `sampler` |
| `elf_sampler()` | `ELFSampler(32, gamma=1.5, guidance_scale=3.0)` | `elf_config`'s `sampler` |
| `nemotron_sigma_sampler()` | `NemotronSigmaSampler()` | `nemotron_sigma_config`'s `sampler` |
| `nemotron_sigma_distilled_sampler(steps)` | `NemotronSigmaSampler(steps, method="fresh_x0", block_length=32, score_temp=1.0)` | The `sampler` of a composed model read from a distilled checkpoint |
| `gaussian_ancestral_sampler(num_steps, *, float64_posterior=False)` | `GaussianAncestralSampler(LinearTimeGrid(num_steps), float64_posterior=float64_posterior)` | No composed preset stores one |
| `gaussian_ode_sampler(num_steps, *, method="euler")` | `GaussianODESampler(LinearTimeGrid(num_steps, t_end=0.0), method=method)` | No composed preset stores one |

`mdlm_method`, `bd3lm_method` and `sedd_method` have no default mask token, and `sedd_uniform_method`, `udlm_method` and `duo_method` no default vocabulary: the composed presets took them from the network's vocabulary, and the method is built apart from the network. `bd3lm_method` also requires the block length and the range of training times (or `None`), which a published BD3-LM checkpoint holds: a method reads nothing from a model, so the caller reads them from the network under the publisher's names, `model.config.block_size` and `model.time_range()`, and passes them. When to read the range, and what a file without it gives, is in [BD3-LM](#bd3-lm). `sedd_method` requires the range (or `None`) for the same reason: [SEDD](#sedd). `flung_method` requires the number of tokens, the width and the row norm of the model's table, which place its default distribution of times, for the same reason: [FLUNG's flow](#flungs-flow-over-a-learned-embedding). The defaults of the other masked methods are the mask tokens of the published models. Each call builds new components, except that a `schedule` or `objective` passed in is used as it is, not copied (`swap`, by contrast, copies every component, the replacements included).

## Binding

`method.bind(model)` checks the model against the method and returns a `BoundMethod`, the object that objectives, samplers and evaluation take in place of a composed model. `method.loss(model, batch, generator=None)` is `method.bind(model)(**batch, generator=generator)`: the training loss.

- **Checked at every bind, and so at every loss.** The check is the composed model's second check, on the network and the representation it declares (its `token_representation`, `None` when it declares none): the capabilities the objective requires, the vocabulary (the network's `vocab_size` and the process's mask token), the widths and vocabularies of the network and the declared representation, and the state type. When the model declares a representation or the objective requires one, the components are first checked with the declared one, as the composed model checks them with its own (`dlmkit.protocols.check_components`): a model that declares none is refused with `IncompatibleComponentsError`, `<objective> requires a representation satisfying <protocol>, but the model has none`, the message with which construction refused such a method before, and a declaration that the objective refuses is refused with the composed model's message. Construction checks everything else among the components, the objective's own check included, with `None` as the representation; when the model declares none and the objective requires none, that check is not repeated. The checks read declarations, and evaluate no tensor, except that an objective's own check may evaluate the schedule (`ScoreEntropyObjective` with `score_from="log_score"` does). It cannot tell which method the weights were trained with: weights trained with another method bind without an error when the declarations fit ([Known limitations](#known-limitations)). A method whose objective requires nothing, as `InferenceOnlyObjective` does, also binds a model that declares nothing ([DiffusionGemma](#a-bare-transformers-model-is-not-refused-everywhere)).
- **What the bound object has.** `process`, `parameterization`, `objective` (the method's), `representation` (`None`, unless the model declares how an embedding table that it holds is read, as `FlungModel`, `EmbeddingDiffusionModel` and `ELF` do), `time_input`, `network` (the model inside its wrappers), `config` and `device` (the model's; while its first parameter is offloaded, [the device it runs on](#known-limitations)), `get_input_embeddings()`, `predict(state, *, cache=None, commit_until=None)` and, as `forward`, the training loss with the composed model's rules for padding, context positions (`labels` of `-100`) and the objective's extra inputs. `forward` refuses `timestep` and `latents`: a prediction is `predict`'s.
- **Children, not copies.** The bound object is an `nn.Module` whose two children are the objects given: `model` and `method`. Binding changes neither their owners nor their modes. Samplers and evaluation switch both children to evaluation mode while they run and restore each module's mode afterwards, also after an exception.
- **Wrappers.** `model` may be wrapped for training: `DistributedDataParallel`, `DataParallel` or a PEFT `PeftModel`. The declarations are read from the model inside, and every call goes through `model` as given, so the wrapper's hooks run. A `torch.compile` wrapper is not removed; its class declares no capability, so a compiled model can be refused. The declaration of a representation is read through it.
- **Devices.** Binding moves nothing. `model.to(...)` moves the model alone, since the model does not hold the method; `bound.to(...)` moves both children. A method's tensors (a schedule's buffers; the presets have none) stay where they are until the caller moves them.

The example below builds a small LLaDA network under the publishers' names ([below](#llada-under-the-publishers-names)) and shows the checks and the save:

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
else:
    raise AssertionError("the swap should have been refused")

# Binding checks the network: a mask token outside its vocabulary is refused.
try:
    mdlm_method(mask_token_id=100).bind(model)
except IncompatibleComponentsError as error:
    print(error)
else:
    raise AssertionError("the binding should have been refused")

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

## The families

| Family | The model, and how the published files are read | Method | Sampler | Training |
|---|---|---|---|---|
| LLaDA | `LLaDAModelLM`, with `from_pretrained` | `llada_method()` | `llada_sampler()` | Yes |
| Dream, DiffuCoder | `DreamModel`, with `from_pretrained` | `dream_method()` | `dream_sampler()`, or `diffucoder_sampler()` for DiffuCoder | Yes |
| Nemotron-Labs-Diffusion | `NemotronLabsDiffusionModel`, with `from_pretrained` | `nemotron_diffusion_method()` | `nemotron_diffusion_sampler()` (other values for the Base models, [below](#the-end-of-sequence-id-of-the-base-models)) | Yes |
| MDLM | `MDLM`, with `from_pretrained` | `mdlm_method(mask_token_id=...)` | `mdlm_sampler()` | Yes |
| BD3-LM | `BD3LM`, with `from_pretrained` | `bd3lm_method(...)`, with the values the checkpoint holds ([below](#bd3-lm)) | `bd3lm_sampler(block_size=...)` | Yes |
| SEDD | `SEDD`, converted once with `convert_sedd_checkpoint`; or `BD3LM`, with `from_pretrained`, for `sedd-noeos-owt` ([below](#sedd)) | `sedd_method(mask_token_id=..., time_range=...)`, or `sedd_uniform_method(vocab_size=...)` | `sedd_sampler()` | Yes, with `SEDD`; not tried with `BD3LM` in the layout of `sedd-noeos-owt` |
| UDLM | `UDLM`, with `from_pretrained` | `udlm_method(vocab_size=...)` | `udlm_sampler()` | Yes |
| Duo | `DUO`, with `from_pretrained` | `duo_method(vocab_size=...)` | `duo_sampler()`, or for `duo-distilled` the few-step setting ([below](#udlm-and-duo)) | The loss was compared; the entry points and LoRA were tried with UDLM only, whose network and method are the same |
| ELF | `ELF`, converted once with `convert_elf_checkpoint` ([below](#elf-under-the-publishers-names)) | `elf_method()` | `elf_sampler()` | Yes; under DDP `DiffusionTrainer` needs a setting ([below](#known-limitations)) |
| FLUNG 8B | `FlungModel`, with `from_pretrained` | `flung_8b_method()` | `flung_8b_sampler()` | No: inference only, the loss raises `ValueError` |
| Nemotron-Labs-Sigma | `NemotronLabsSigmaModel`, with `from_pretrained` | `nemotron_sigma_method()` | `nemotron_sigma_sampler()`, or `nemotron_sigma_distilled_sampler(steps)` for a distilled checkpoint | No: inference only, the loss raises `ValueError` |
| Gaussian embedding diffusion | `EmbeddingDiffusionModel`, built in code; DLMKit reads no published weights for it | `gaussian_embedding_method(...)` | `gaussian_ancestral_sampler(num_steps)` or `gaussian_ode_sampler(num_steps)` | The loss and the two entry points; LoRA was not checked |
| FLUNG's flow over a learned embedding (`flung_config`) | `EmbeddingDiffusionModel` with `flung_config`'s DDiT, built in code; DLMKit reads no published weights for it | `flung_method(...)`, with the sizes of the model's table ([below](#flungs-flow-over-a-learned-embedding)) | `flung_sampler()` | The loss and the two entry points, self-conditioning included; LoRA was not checked |
| DiffusionGemma | transformers' `DiffusionGemmaForBlockDiffusion`, with its own `from_pretrained`, then `DiffusionGemmaWrapper(upstream)` | `diffusion_gemma_method()` | `diffusion_gemma_sampler()` | No: inference only, the loss raises `ValueError` |

"Yes" means that the loss, the two training entry points and LoRA run and were compared with the composed model at small sizes ([What was checked](#what-was-checked)); it does not mean that the publishers' training is reproduced. In particular, the published Nemotron-Labs-Diffusion loss also has an autoregressive term, which `nemotron_diffusion_method` leaves out.

D3PM needs no class of its own: a `DiffusionMethod` with `D3PMObjective`, on absorbing or uniform diffusion, was compared over DLMKit's own `TransformerModel`. No preset returns it, as no composed preset does.

`register_plain_models()` (in `dlmkit.models._plain_registry`) registers the classes of every family of the table but DiffusionGemma, with `AutoConfig` and `AutoModel` for the process. Only that call registers them: importing DLMKit registers none. Calling it again changes nothing. It raises `ValueError`, registering nothing, if another configuration class already holds one of the twelve `model_type`s (`"llada"`, `"Dream"`, `"nemotron_labs_diffusion"`, `"mdlm"`, `"udlm"`, `"DUO"`, `"bd3lm"`, `"sedd"`, `"elf"`, `"flung"`, `"dlmkit_embedding_diffusion"`, `"nemotron_labs_sigma"`), or if `AutoModel` already maps one of the configuration classes to another model. Without the registration, `from_pretrained` of the model class itself still reads a checkpoint; `AutoConfig` and `AutoModel` need it. DiffusionGemma is registered by transformers, and DLMKit adds nothing to that.

## LLaDA under the publishers' names

`LLaDAConfig` (in `dlmkit.models.llada._plain_configuration`, `model_type` `"llada"`) and `LLaDAModelLM` (in `dlmkit.models.llada._plain_modeling`) are the LLaDA network with the configuration fields and parameter names of the published LLaDA-8B checkpoints, so the published `config.json` and safetensors are read with `from_pretrained` as they are, and `save_pretrained` writes the same names. The computation is that of the port `LLaDAModel` ([LLaDA and Dream](../models/llada-and-dream.md)); only the names differ. They sit beside the port, which keeps its own classes (`model_type` `"dlmkit_llada"`) and is unchanged.

- **The fields.** The configuration stores the publishers' fields under their names (`d_model`, `n_layers`, `n_heads`, `n_kv_heads`, `mlp_hidden_size`, `mlp_ratio`, `embedding_size`, `vocab_size`, `max_sequence_length`, `rms_norm_eps`, `rope_theta`, `rope_full_precision`, `mask_token_id`, `pad_token_id`, `eos_token_id`, `init_std`), DLMKit's `exact_attention_kernel`, and `tie_word_embeddings` (only `False`). transformers' standard names (`hidden_size`, `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, `max_position_embeddings`, `initializer_range`) read and write the same fields. Built in code, the defaults are the published 8B values.
- **Refusals.** The arguments are accounted for as the port's conversion of a published `config.json` accounts for its fields. The publishers' fields fall in three groups, with the conversion's rules: read; checked, and refused with `ValueError` unless at the value the network implements (for example `weight_tying=True` is refused); and ignored as irrelevant to the network (accepted at any value and kept). An argument that is none of these, nor one of transformers' configuration fields, nor DLMKit's own (`exact_attention_kernel`, `tie_word_embeddings`), is refused with `ValueError`. The arguments are checked when the configuration is built, and the fields `to_dict()` exposes are checked again when a network is built from it, so a configuration changed after it was built into a refused state builds no network. Fields that transformers removes from `to_dict()` (its transient fields) are outside that check, and nothing is checked for a configuration changed on a network already built. The configuration cannot tell a publisher's file from its own save, so a publisher's file that holds one of transformers' fields or of DLMKit's own fields (for example `exact_attention_kernel`, or `tie_word_embeddings: false`) is accepted, where the conversion refuses it.
- **The model.** `LLaDAModelLM` declares the port's capabilities (attention structure, position ids, a time per position, the cache of a clean prefix), does not read the time, supports gradient checkpointing, and has no `generate`.

## Dream and DiffuCoder under the publishers' names

`DreamConfig` (`model_type` `"Dream"`) and `DreamModel`, in `dlmkit.models.dream._plain_configuration` and `dlmkit.models.dream._plain_modeling`, read the published Dream-7B and DiffuCoder-7B files as they are. The parameter names are transformers' Qwen2 names, which the publishers use. The two classes have the Python names of the port's classes in `dlmkit.models`, which are unchanged (`model_type` `"dlmkit_dream"`), so import them from their modules. The computation is the port's, in one shared copy ([LLaDA and Dream](../models/llada-and-dream.md)).

- **The configuration.** A `Qwen2Config` with `mask_token_id`, `shift_logits` (the default `True` moves each output to the position it predicts) and `is_causal` (only `False`). As for LLaDA, the publishers' fields are read, refused unless at the published value, or ignored, by the port's lists, and an unknown argument is refused. The published `rope_scaling` (`null`) is read and not saved: transformers deprecates the field, and warns when its `Trainer` resumes from a checkpoint whose `config.json` has it. The saved file keeps `rope_theta`.
- **The precision.** `from_pretrained` loads in the dtype the file names, `bfloat16` for the published files, unless `dtype=` gives another. The port's conversion ignores that field.
- **The configuration object is changed.** Building a `DreamModel` sets `layer_types` and `rope_parameters` again on the configuration object it is given, and the model keeps that object as `model.config`. After `config.num_hidden_layers = 1`, for example, `DreamModel(config)` also shortens `config.layer_types`. Give each model its own configuration, or a `copy.deepcopy`, when the object is used elsewhere.
- **What the network takes.** With the shift, padding but no attention structure, position ids or cache; without it, all of them.
- **The tokenizer.** Read it with `Qwen2Tokenizer.from_pretrained(...)`. The published files name a tokenizer class in the publisher's own code, so `AutoTokenizer.from_pretrained(...)` raises `ValueError` without `trust_remote_code=True`.

## Nemotron-Labs-Diffusion under the publishers' names

`NemotronLabsDiffusionConfig` (`model_type` `"nemotron_labs_diffusion"`) and `NemotronLabsDiffusionModel`, in `dlmkit.models.nemotron_diffusion._plain_configuration` and `dlmkit.models.nemotron_diffusion._plain_modeling`, read the published files as they are. The backbone is `encoder` (transformers' `Ministral3Model`) and the output layer `diffusion_head`. The computation is the port's, in one shared copy ([Nemotron-Labs-Diffusion](../models/nemotron-labs-diffusion.md)); the port keeps its own classes and names.

- **The configuration.** A `Ministral3Config` with `mask_token_id` and `is_causal` (only `False`), under the port's lists of fields, with one difference: `tie_word_embeddings=True`, which the port's conversion refuses, is accepted with transformers' meaning. As for Dream, the file's dtype is the default precision.
- **Causal calls.** The network takes an attention structure, position ids and, with the `"default"` and `"yarn"` rotary embeddings, the cache of a clean prefix. A causal structure gives the autoregressive mode. During such a call the network sets `config.is_causal` and restores it afterwards, so do not use the model or its configuration object from another thread meanwhile.
- **The tokenizer.** `AutoTokenizer.from_pretrained(...)` reads the published files without remote code. On the 8B Instruct files it gave the publisher's recorded token ids for the chats and prompts compared.

### The end-of-sequence id of the Base models

`nemotron_diffusion_sampler()` has the values of the example call on the 8B model's card, with the end-of-sequence id 11 of the **Instruct** models. The published Base models' id is 2. The default sampler does not use a Base model's own end-of-sequence token as its stopping rule: a generated 2 does not end the output. It stops instead at a generated 11, if one occurs with no mask token left at an earlier generated position. Nothing reports this, because a sampler does not read the model's configuration. Pass the configuration's id:

```python
from dlmkit._methods.presets import nemotron_diffusion_sampler
from dlmkit.models.nemotron_diffusion._plain_configuration import (
    NemotronLabsDiffusionConfig,
)

base = NemotronLabsDiffusionConfig(eos_token_id=2)  # as in a Base model's file
assert nemotron_diffusion_sampler().eos_token_id == 11
sampler = nemotron_diffusion_sampler(
    eos_token_id=base.eos_token_id, pad_token_id=base.eos_token_id
)
assert sampler.eos_token_id == sampler.pad_token_id == 2
```

`pad_token_id` is written after each row's end; the publisher's routine has no such id. Read the sampler output's `lengths` for the ends. The trial `generate` below takes the id from the model's configuration and is not affected.

### The trial `generate`

`NemotronLabsDiffusionModel.generate(prompt_ids, max_new_tokens, block_length, threshold=None, causal_context=True, temperature=0.0, eos_token_id=None, max_thinking_tokens=None, end_think_token_id=None)` has the arguments and the return value of the publisher's method, `(ids, nfe)`: the prompt with the generated tokens, and the publisher's count of calls. The output is cut one past the first *generated* end-of-sequence token; one in the prompt does not count, and without a generated one the full output is returned. It is on trial: whether plain models have a `generate`, and in which form, is not decided, and no other family has one from DLMKit. It runs `NemotronDiffusionSampler` with the cache on `nemotron_diffusion_method` bound to the model, and contains none of the publisher's code.

- **Defaults.** They are the publisher's method's, not the model card's example: no threshold, temperature 0, the end-of-sequence id of the model's configuration. Random draws come from torch's default generator.
- **Refused.** More than one row, `causal_context=False`, `max_thinking_tokens` and `end_think_token_id` raise `NotImplementedError`; a `max_new_tokens` that is not a positive multiple of `block_length` raises `ValueError`. For batches, use the sampler.
- **What was compared.** On small random models, one row against a reference written from a description of the routine. On the published 8B Instruct weights, the ids and `nfe` against the publisher's recorded outputs, one row each: 16 runs on the CPU in float32 (64 new tokens at most; 15 at temperature 0 and one at 0.5) and 12 on a GPU in bfloat16 (at most 128 or 256 new tokens, all at temperature 0), with block lengths 1, 2, 8 and 32. All were equal.
- **Not judged.** Batches, `causal_context=False`, the thinking budget, a positive temperature beyond that one run (block length 1), longer outputs and the other checkpoints, the Base models included.
- **The count is tied to the sampler.** The sampler counts its calls differently from the publisher's routine, so `generate` records the tokens given to each block call while the sampler runs and derives `nfe` from them. This relies on how `NemotronDiffusionSampler` makes its calls. When a mask token is left before the end-of-sequence token, the sampler goes on to the full length, so more calls are made than `nfe` says.
- **`GenerationMixin`.** Like the publisher's class, the model inherits transformers' `GenerationMixin`. So `can_generate()` is `True`, the model has a `generation_config`, and `save_pretrained` also writes `generation_config.json`, in `Trainer`'s checkpoints too. `generate` reads nothing of it. The mixin's other, autoregressive entry points (`generate_batch`, for example) are inherited but not a supported interface; calling them is not refused.

## MDLM, BD3-LM, SEDD, UDLM and Duo under the publishers' names

Five classes hold the DDiT network with the publishers' configuration fields and parameter names. The computation is that of `DDiTModel`, in one shared copy.

| Model and configuration | `model_type` | In | Reads |
|---|---|---|---|
| `MDLM`, `MDLMConfig` | `"mdlm"` | `dlmkit.models.ddit._plain_modeling`, `_plain_configuration` | the layout of `mdlm-owt`, as it is |
| `BD3LM`, `BD3LMConfig` | `"bd3lm"` | the same | the layouts of the four BD3-LM checkpoints and of `sedd-noeos-owt`, as they are |
| `SEDD`, `SEDDConfig` | `"sedd"` (DLMKit's name) | the same | `sedd-small`, through a conversion made once ([SEDD](#sedd)) |
| `UDLM`, `UDLMConfig` | `"udlm"` | `dlmkit.models.ddit._plain_udlm_duo` | the layout of `udlm-lm1b`, as it is |
| `DUO`, `DUOConfig` | `"DUO"` (in capitals, as published) | the same | the layouts of `duo` and `duo-distilled`, as they are |

"As it is" means with `from_pretrained`, without a conversion; `save_pretrained` writes the same names and values back. The composed model reads the same weights with `convert_checkpoint`, and those of BD3-LM with `DiffusionLanguageModel.from_pretrained`.

- **The configuration.** The fields that give the network are `vocab_size`, `hidden_dim`, `n_blocks`, `n_heads`, `cond_dim`, `dropout` and `model_length`; transformers' standard names (`hidden_size`, `num_hidden_layers`, `num_attention_heads`, `max_position_embeddings`) read and write the same fields. Built in code, the defaults are the values of the published files, for BD3-LM those of the block-size-4 file. Tied embeddings, unknown fields and values that the class does not implement are refused with `ValueError`, also when the configuration is changed before a network is built from it. Those values are: for `MDLMConfig`, `time_conditioning` other than `False`; for `BD3LMConfig`, `time_conditioning=True` with more than one block ([SEDD](#sedd)), other values of `adaln` and `causal` than the published ones, and a `cross_attn` that does not match the block length; for `UDLMConfig` and `DUOConfig`, those [below](#udlm-and-duo). `use_cache`, which transformers' `Trainer` writes, is kept and not read.
- **The rotary frequencies.** The files store them (`rotary_emb.inv_freq`), and the network computes its own from the formula. The stored values are read into a float32 buffer and saved again, and nothing computes with them. What `from_pretrained` does with values that deviate from the formula depends on the class. The networks that read the time (`SEDD`, `UDLM`, `DUO`, and `BD3LM` with `time_conditioning=True`) refuse a relative deviation above `2^-20` with `ValueError`; they also accept the formula rounded to bfloat16 or float16, which a model cast with `model.to(dtype)` saves. The others (`MDLM`, and `BD3LM` otherwise) load such a file without a message and predict as with values that do not deviate, where the composed reading of the same files refuses it.
- **No gradient checkpointing** ([Known limitations](#known-limitations)), and **no `generate`**: use a sampler.

### The length bound

The five configurations show `model_length`, the length the network was trained on (1024 by default, 128 for UDLM), as `max_position_embeddings`, which is where DLMKit looks for a length limit:

- A sampler refuses a longer canvas with `ValueError` before the network runs.
- The lm-evaluation-harness adapter takes it as its length limit. For generation it cuts a context that does not fit from the left and counts the cut, and refuses a request whose generated part alone is longer. For likelihood requests, with `MDLM` and `mdlm_method`, it cuts the context in the same way, and refuses a request whose scored part alone is longer and a longer text in `loglikelihood_rolling`. With `BD3LM` and `bd3lm_method` no likelihood request is scored: the adapter's bound has no block size, so `HarnessLM(..., likelihood_time_samples=...)` raises `IncompatibleComponentsError` when it is built, and without that argument it refuses every likelihood request. With `SEDD`, `UDLM` and `DUO` none is scored either: that bound needs an absorbing process and log-probabilities, which their methods do not have together, and building the adapter with `likelihood_time_samples` raises the same error, for the plain and the composed models. The tests of the adapter with these classes cover one small `MDLM` and one small `SEDD` (generation only), with no request as long as the limit. On a small composed LLaDA the tests cover a cut context and a refused length in generation, and a refused `loglikelihood_rolling` text, but not a scored part longer than the limit; on a small composed BD3-LM, generation and the refused bound.

It is the length of the training, not a limit of the architecture. `predict` takes longer inputs. The publisher's code does not check the length either: this rests on reading `modeling_mdlm.py` of `kuleshov-group/mdlm-owt` at revision `d0958fa851335ece6c15260ce0025f030673c0fb`, which never uses `model_length` and builds its rotary table for the length of the input; that code was not run for this. The composed models have no such bound, since the networks of `mdlm_config`, `bd3lm_config`, `sedd_config`, `udlm_config` and `duo_config` state none. A composed BD3-LM read from a file in the published layout has the same bound as the plain one.

### BD3-LM

Each of the four published BD3-LM checkpoints holds two values of its method. The network computes with neither, and the method and the sampler do not look for them: the caller reads them from the model and passes them to the presets.

- **The block length** is `model.config.block_size`.
- **The range of training times** is `model.time_range()`, the two stored float32 scalars `sampling_eps_min` and `sampling_eps_max`, each as the shortest decimal that rounds to it. It is `None` when `config.var_min` is `False`: the model then has no such scalars, and a file that holds them all the same is read with the two reported in `unexpected_keys`. The configuration's fields of the same names are not the range of a file that stores its own: they give the range of a new model.

```python
from dlmkit._methods.presets import bd3lm_method, bd3lm_sampler
from dlmkit.models.ddit._plain_configuration import BD3LMConfig
from dlmkit.models.ddit._plain_modeling import BD3LM

bd3lm = BD3LM(
    BD3LMConfig(
        vocab_size=64,
        hidden_dim=32,
        n_blocks=2,
        n_heads=4,
        cond_dim=16,
        model_length=16,
        block_size=8,
        sampling_eps_min=0.35,
        sampling_eps_max=0.85,
    )
)
time_range = bd3lm.time_range()  # before any cast
assert time_range == (0.35, 0.85)
method = bd3lm_method(
    mask_token_id=63, block_size=bd3lm.config.block_size, time_range=time_range
)
sampler = bd3lm_sampler(block_size=bd3lm.config.block_size)

# A known limit: a cast down and back rounds this range, unnoticed.
bd3lm.to(torch.bfloat16).to(torch.float32)
assert bd3lm.time_range() != time_range
```

Read the range before casting the model:

- `from_pretrained(..., dtype=torch.bfloat16)` keeps the two scalars in float32 with their stored values. `model.to(torch.bfloat16)` casts them with the weights, which can round them, so `time_range()` refuses with `ValueError` while they have any dtype but float32.
- A cast to a lower precision and back to float32 can round the scalars, and this is not detected: `time_range()` returns the values as they then are, and a save writes them.
- A file that lacks the scalars although its `var_min` is `True` still loads. `from_pretrained` reports them in `missing_keys` and initialises them from the configuration (0.001 and 0.999 by default; with one of them missing, the range mixes the stored bound and the configuration's), and `time_range()` returns that. For a checkpoint known to store the range, check that `missing_keys` is empty in the loading information (`from_pretrained(..., output_loading_info=True)`).
- Reading the range while Accelerate offloads the two scalars (to the disk or to CPU memory) is not verified.

The two scalars (present when `config.var_min` is `True`) belong to the model itself and not to a module, so a `device_map` over modules does not cover them. In tests on a small model, a written-out map over the CPU and the disk that leaves both out is refused by `from_pretrained` with `ValueError`; with both named, Accelerate warns that these names match no submodule, and the predictions are, bit for bit, those of the composed model's network with the same weights. With `var_min=False`, the map without the two names loads ([What was checked](#what-was-checked)).

### SEDD

- **`louaaron/sedd-small`** has no `config.json` that transformers reads, and its weights are a pickle. `convert_sedd_checkpoint(directory)` (in `dlmkit.models.ddit._plain_conversion`) reads the two files once into `SEDD` (`model_type` `"sedd"`, DLMKit's name), and `save_pretrained` then writes a model that `from_pretrained` reads. The parameter names stay the published ones. The pickle is read with `weights_only=True`. The sizes come from the publisher's settings: `tokens`, and `hidden_size`, `n_blocks`, `n_heads`, `cond_dim`, `dropout` and `length` of the section `model`. The sections `model`, `graph` and `noise` are checked field by field: an unknown field is refused, and so is another value than the published one of `model.type`, `model.scale_by_sigma`, `graph.type` and `noise.type`; `model.name`, `graph.file`, `graph.report_all`, `noise.sigma_min` and `noise.sigma_max` are ignored. The sections `training`, `data`, `sampling`, `eval` and `optim`, and the fields `ngpus` and `work_dir`, are ignored whole, so an unknown setting inside them is not noticed. Any other top-level field is refused. In the publisher's source, which was read and not run, the network's code reads only `tokens`, `graph.type` and the section `model`.
- **`kuleshov-group/sedd-noeos-owt`** has BD3-LM's layout and `model_type`, with `time_conditioning` true. `BD3LM.from_pretrained` reads that layout as it is. `BD3LMConfig` accepts `time_conditioning=True` only with one block (`block_size` equal to `model_length`, `cross_attn` false).
- **The output** is the raw logits in both. The publisher's `sedd-small` network also scales its output by the noise; here that belongs to the method (`LogScoreParameterization(scale_by_noise=True)` in `sedd_method`).
- **The method.** For the two published models it is `sedd_method(mask_token_id=50257, time_range=...)`. A file in the layout of `sedd-noeos-owt` stores a range of times in the two scalars `sampling_eps_min` and `sampling_eps_max`, as BD3-LM's do: read it with `model.time_range()` ([when](#bd3-lm)) and pass it. For `SEDD`, which has no such tensors, pass `None`. Only the training loss reads the range; the prediction, the sampler and the likelihood bound do not. The composed reading of `sedd-noeos-owt` (`convert_checkpoint`) drops the two scalars and has the times of `None`, uniform on `[0.001, 1]`. The weights of the published file store `(0.001, 1.0)`, which gives those same times; another range, such as the 0.001 and 0.999 of its `config.json`, gives another loss than the composed model. `bd3lm_method` is refused for this network with `IncompatibleComponentsError`, since it reads one time per row.
- **Uniform diffusion.** `sedd_uniform_method` takes a `SEDD` network built from a `SEDDConfig`, whose `vocab_size` then counts no mask token. The conversion accepts only the published absorbing graph.
- **The rotary frequencies** are computed as `1 / 10000^(2j / d)` in float32, the expression in the source of both publishers' networks. That source was read, not run: the values were not compared with its output. They are, bit for bit, the 32 frequencies that each of the two published files stores. `sedd_config` uses `10000^(-2j / d)` by default: the same numbers rounded differently, so the logits of the two can differ in the last bits. With `sedd_config(rotary_frequencies="reciprocal")` the expression is the same. The conversion refuses stored frequencies that deviate from the formula by more than a relative `2^-20`; for `from_pretrained` see [above](#mdlm-bd3-lm-sedd-udlm-and-duo-under-the-publishers-names).

```python
import torch

from dlmkit._methods.presets import sedd_method, sedd_sampler
from dlmkit.models.ddit._plain_configuration import SEDDConfig
from dlmkit.models.ddit._plain_modeling import SEDD
from dlmkit.samplers import AnalyticScoreSampler
from dlmkit.schedules import LinearTimeGrid

torch.manual_seed(0)
sedd = SEDD(
    SEDDConfig(
        vocab_size=64,
        hidden_dim=32,
        n_blocks=2,
        n_heads=4,
        cond_dim=16,
        model_length=16,
    )
)
method = sedd_method(mask_token_id=63, time_range=None)
batch = {"input_ids": torch.randint(0, 63, (2, 16))}
loss = method.loss(sedd, batch, generator=torch.Generator().manual_seed(0)).loss
assert loss.ndim == 0 and torch.isfinite(loss)

assert sedd_sampler().time_grid.num_steps == 1024
sampler = AnalyticScoreSampler(LinearTimeGrid(8, t_end=1e-5), final_step="denoise")
output = sampler.sample(
    method.bind(sedd),
    batch_size=2,
    seq_len=16,
    generator=torch.Generator().manual_seed(0),
)
assert output.nfe == 9 and not (output.tokens == 63).any()
```

### UDLM and Duo

`UDLM` reads files in the layout of `kuleshov-group/udlm-lm1b`, and `DUO` those of `s-sahoo/duo` and `s-sahoo/duo-distilled`, which have the same fields and layout and differ in the weights. The checkpoints and the composed models are described in [UDLM and Duo](../models/udlm-and-duo.md).

- **The configuration.** For UDLM, `time_conditioning` must be `True`, `cfg` `False` and `cfg_num_classes` `-1`: a network trained for classifier-free guidance has a label embedding, which the class does not have. For Duo, `causal` must be `False`, and `var_min` is kept and not read. Duo's file has no `time_conditioning` field; the network always reads the time, and giving the field is refused.
- **The publishers' code.** The files' `auto_map` names it. After `register_plain_models()`, `AutoConfig` and `AutoModel` use the classes here, also with `trust_remote_code=True`: transformers prefers a registered class that is not its own. The classes are not registered with `AutoModelForMaskedLM`, which the `auto_map` also names.
- **The call.** `timestep` is required: the total noise, one value per row. The logits are the raw output of the last layer.
- **The rotary frequencies** are computed as `1 / 10000^(2j / d)` in float32, as in the presets `udlm_config` and `duo_config`.
- **A Duo file read with `BD3LM`.** After `register_plain_models()`, `AutoConfig` and `AutoModel` give Duo's classes. `BD3LM.from_pretrained` on the same file is not refused, because `BD3LMConfig` accepts every field the file has: transformers warns that the model types differ, the resulting network does not read the time, and the two scalars of the range of training times, which the file does not hold, are reported in `missing_keys`. Use `DUO` or `AutoModel`.
- **The method.** `udlm_method(vocab_size=30522)` and `duo_method(vocab_size=50258)` for the published files: `model.config.vocab_size`. The two have the same components, as `udlm_config` and `duo_config` do; the presets differ in the sampler. The files hold no value of the method. Binding a network of another vocabulary raises `IncompatibleComponentsError`.
- **The sampler.** `udlm_sampler()` takes 128 steps in the model's precision and stops at `t = 1e-5`. `duo_sampler()` takes 1,024 steps in float64 and one more call at `1e-5`, from which it draws. No preset gives the few-step setting of `duo-distilled`, as `duo_config` gives none: build it as in the example. Its last step, `"greedy"`, has no step form.

```python
import torch

from dlmkit._methods.presets import duo_method, duo_sampler
from dlmkit.models.ddit._plain_udlm_duo import DUO, DUOConfig
from dlmkit.samplers import InterpolatingAncestralSampler
from dlmkit.schedules import LinearTimeGrid

torch.manual_seed(0)
duo = DUO(
    DUOConfig(
        vocab_size=64,
        hidden_dim=32,
        n_blocks=2,
        n_heads=4,
        cond_dim=16,
        model_length=16,
    )
)
method = duo_method(vocab_size=duo.config.vocab_size)
batch = {"input_ids": torch.randint(0, 64, (2, 16))}
loss = method.loss(duo, batch, generator=torch.Generator().manual_seed(0)).loss
assert loss.ndim == 0 and torch.isfinite(loss)

assert duo_sampler().time_grid.num_steps == 1024
few_steps = InterpolatingAncestralSampler(  # the setting of duo-distilled
    LinearTimeGrid(8, t_end=1e-5), sampling_dtype="float64", final_step="greedy"
)
output = few_steps.sample(
    method.bind(duo),
    batch_size=2,
    seq_len=16,
    generator=torch.Generator().manual_seed(0),
)
assert output.nfe == 9
```

## ELF under the publisher's names

`ELFConfig` (`model_type` `"elf"`, DLMKit's name) and `ELF`, in `dlmkit.models.elf._plain_configuration` and `dlmkit.models.elf._plain_modeling`, hold ELF's network, its frozen T5 encoder and its unembedding in one model. (`dlmkit.models` has another `ELFConfig`, that of the composed model's network alone.) The computation is that of the composed model's `ELFModel` and `ELFRepresentation`, in one shared copy. `elf_method` and `elf_sampler` return the components and the sampler of `elf_config` ([The method](#the-method)).

- **The conversion.** `embedded-language-flows/ELF-B-owt-torch` holds a training checkpoint and a dump of the training settings, so transformers cannot read it. `convert_elf_checkpoint(directory)` (in `dlmkit.models.elf._plain_conversion`) reads its two files once, and `save_pretrained` then writes a model that `from_pretrained` reads. Of `checkpoint_95085`, read with `weights_only=True`, it takes the moving average `ema_params1`; the whole file is loaded, and the other entries are not looked at.
- **The names.** 165 of the 167 tensors keep the publisher's names. `proj_kernel` and `unembed_kernel`, stored as `(in, out)`, become `decode_proj.weight` and `unembedding.weight`, transposed: the weights of two linear layers, which can take LoRA adapters. Their biases stay `proj_bias` and `unembed_bias`, parameters of the model itself, so the two layers have no bias of their own and are called with it.
- **The settings.** Read from `config.yml`: `model`, `encoder_model_name`, `max_length`, `bottleneck_dim`, `latent_mean` and `latent_std`. The file does not state the width, the layers, the heads and the unembedding's tokens, so `model` must be `ELF-B` and `encoder_model_name` `t5-small`, whose values DLMKit holds. Refused at another value than the published one: `num_time_tokens`, `num_self_cond_cfg_tokens`, `num_model_mode_tokens`, `denoiser_p_mean`, `denoiser_p_std`, `denoiser_noise_scale`, `t_eps`, `time_schedule`, `decoder_prob`, `decoder_noise_scale`, `decoder_p_mean`, `decoder_p_std` and `self_cond_prob`; all but the first three describe the method, and the model does not record them. Every one of these fields must be present. The settings of the run's data, optimization, logging and evaluation (23 fields in the published file) are ignored without a look at their values, and an unknown field is refused.
- **The frozen encoder.** The model holds the encoder as its child `encoder`. With `encoder_source` in the configuration (after a conversion, `google-t5/t5-small` at a pinned revision), a save has none of its weights, and `ELF.from_pretrained`, also through `AutoModel`, reads them from the source. The conversion reads them too, from a local copy when given one (`encoder=`). Without a source the encoder's weights are saved with the model. The encoder's parameters do not require gradients, and it stays in evaluation mode after `train()`. A model built from its configuration has a random encoder and refuses to encode with `RuntimeError` until `load_referenced_weights()` or `load_state_dict` has read the weights; `allow_random_encoder=True` lifts the refusal, for tests.
- **The representation.** The model has `encode(input_ids, attention_mask)`, `unembed_logits` and `unembed`, and `token_representation` declares them, in a view of the model made at each access. That is what `ELFObjective` requires, so a method with it binds to the model. `forward` runs the network only, not the encoder. The view has the `vocab_size` of the unembedding; the model itself has none (`config.vocab_size` states it), as the composed model's network has none.
- **The method.** `elf_method()` takes no value of the model: the objective encodes the tokens and reads the unembedding through the model's declaration. Its values are those of the published training. `config.yml` states most of them, and the model does not record them, so `bind` cannot compare them. `bind` and the loss refuse a model without a representation that encodes with a mask and unembeds, one whose network reads another state than `ELFState`, and one that does not declare `self_condition`. Each row is decoded with probability 0.2 and otherwise denoised, and a denoised row is self-conditioned with probability 0.5: two passes without gradient on those rows come before the training pass. The padding mask reaches the encoder and the losses, not the network (`ELFObjective`'s own default is to pass it there too).
- **The sampler.** `elf_sampler()` takes 32 steps and one decoding call. The guidance scale is an input of every call of the network, which learned the guidance in training: there is no second call without it. The sampler takes no prompt.
- **No gradient checkpointing** ([Known limitations](#known-limitations)), and **no `generate`**: use a sampler.
- **Reading in `float16`.** `from_pretrained(..., dtype=torch.float16)` gives the network's weights in `float16`. The composed model keeps them in `float32`: transformers matches the encoder's `wo`, which T5 keeps in `float32`, inside the name `network`. In the tests, `ELF` read this way predicts as the composed model cast with `.to(torch.float16)`.

```python
import torch

from dlmkit._methods.presets import elf_method, elf_sampler
from dlmkit.models.elf._plain_configuration import ELFConfig
from dlmkit.models.elf._plain_modeling import ELF
from dlmkit.samplers import ELFSampler

config = ELFConfig(  # small, with random weights: no file is read
    vocab_size=32,
    hidden_size=32,
    num_layers=2,
    num_heads=2,
    max_position_embeddings=16,
    bottleneck_dim=8,
    encoder={
        "vocab_size": 32,
        "d_model": 16,
        "d_kv": 4,
        "d_ff": 32,
        "num_layers": 1,
        "num_heads": 4,
    },
    allow_random_encoder=True,
)
torch.manual_seed(0)
model = ELF(config)
method = elf_method()

batch = {"input_ids": torch.randint(0, 32, (4, 8))}
output = method.loss(model, batch, generator=torch.Generator().manual_seed(0))
output.loss.backward()
print(output.metrics)  # each branch's own loss: velocity_mse and decode_ce
assert all(p.grad is None for p in model.encoder.parameters())  # frozen

assert elf_sampler().num_steps == 32
short = ELFSampler(4, gamma=1.5, guidance_scale=3.0)  # the preset's, at 4 steps
sample = short.sample(
    method.bind(model),
    batch_size=2,
    seq_len=8,
    generator=torch.Generator().manual_seed(1),
)
assert sample.tokens.shape == (2, 8) and sample.nfe == 5
```

## FLUNG 8B under the publisher's names

`FlungConfig` (`model_type` `"flung"`) and `FlungModel`, in `dlmkit.models.flung._plain_configuration` and `dlmkit.models.flung._plain_modeling`, read a file in the layout of the published FLUNG 8B checkpoint as it is. The computation is that of the port's `FLUNGModel` ([FLUNG 8B](../models/flung-8b.md)), in one shared copy, and so are the rules for the configuration's fields.

- **Inference only.** `flung_8b_method()` refuses the loss with `ValueError` before anything is computed. The publisher's distillation and reinforcement learning are not implemented. The configuration accepts `gradient_checkpointing: true`, as the published format allows, and ignores it.
- **The embedding table.** The network reads a continuous state, whose clean values are rows of a table that the model also holds (`embed_table`). A method holds no representation, so the model declares how its table is read, in the property `token_representation`, and `BoundMethod.representation` returns that declaration: a view of the table with the rows rescaled to the published norm 1.2, not a copy. `FLUNGBlockSampler` reads the table there, and refuses a model without the declaration. An objective that needs a representation is checked against this declaration when the method is bound: `GaussianCrossEntropyObjective` (the composed preset's) is refused, because the declaration does not round (it has no `decode_logits`); the composed model's `EmbeddingRepresentation` does.
- **The velocity head.** The published layout's `flow_velocity_head.{weight, bias}` are not part of the model. Loading ignores the two without looking at their values, and a save has neither.
- **LoRA.** Adapters on the linear layers work for inference. An adapter on `embed_table` itself is refused by the sampler with `IncompatibleComponentsError`, as on the composed model.

## Nemotron-Labs-Sigma under the publisher's names

`NemotronLabsSigmaConfig` (`model_type` `"nemotron_labs_sigma"`) and `NemotronLabsSigmaModel`, in `dlmkit.models.nemotron_sigma._plain_configuration` and `dlmkit.models.nemotron_sigma._plain_modeling`, read files in the layout of the published checkpoints as they are. The computation is that of the port's `NemotronSigmaModel` ([Nemotron-Labs-Sigma](../models/nemotron-labs-sigma.md)), in one shared copy, and so are the rules for the configuration's fields.

- **Inference only.** `nemotron_sigma_method()` refuses the loss with `ValueError` before anything is computed. The publisher's training is not implemented.
- **The sampler of a distilled checkpoint.** Such a checkpoint names the number of steps it was distilled for in `config.native_nfe`. Pass that to `nemotron_sigma_distilled_sampler(steps)`: when sampling starts, `NemotronSigmaSampler` refuses any other number of steps with `IncompatibleComponentsError`, the 32 steps of `nemotron_sigma_sampler()` included. For a checkpoint that is not distilled it refuses the method `"fresh_x0"`.
- **The default precision rounds two tensors.** The published files are in bfloat16 but for three float32 tensors, of which the model holds two: the embedding table (`replaid_embedding_matrix.matrix`) and the ends of the noise level (`gamma_bounds.endpoint_values`). `from_pretrained` without `dtype=` reads everything in bfloat16 and so rounds these two, as the composed model does, and a save of that model writes the rounded values. With `dtype=torch.float32` the model has the file's values, and a save keeps them. The tests show this on small files with the published layout and dtypes, where the predictions after the load without `dtype=` are also the composed model's. Saving the published weights from the plain model and reading them back was not verified; what was compared on them is in [The published weights](#the-published-weights).
- **What a save holds.** The increments of the noise schedule (`noise_schedule.increment_values`) and the distilled checkpoints' autoregressive head (`ar_head.weight`) are ignored at loading, without looking at their values, and a save has neither. A distilled checkpoint's `include_ar_head: true` is kept in the saved `config.json` all the same, so there the field does not mean that the file has the head. The composed model does not read every save ([Known limitations](#known-limitations)).

## Gaussian embedding diffusion: a table and a network

`EmbeddingDiffusionConfig` and `EmbeddingDiffusionModel` (`model_type` `"dlmkit_embedding_diffusion"`), in `dlmkit.models.embedding._plain_configuration` and `dlmkit.models.embedding._plain_modeling`, hold the two parts of the composed model of Gaussian embedding diffusion that have weights: an embedding table, whose rows are the clean states, and a network over continuous states. DLMKit reads no published weights for this family, and the names are DLMKit's, not a publisher's.

- **The children** are those of the composed model: `network`, DLMKit's `TransformerModel` or `DDiTModel` reading continuous states, and `representation`, an `EmbeddingRepresentation`. So the parameters have the composed model's names, `network.*` and `representation.embedding.weight`, and `save_pretrained` writes them. The weights of a composed model with the same network and table load into the plain model by those names, with nothing missing, unexpected or mismatched (`from_pretrained(directory, config=...)` with the plain configuration: the composed model's `config.json` is not this class's), and the plain model's save loads into the composed model the same way. A new model built after the same seed has the composed model's weights.
- **The configuration** holds the two nested configurations, as objects or as dicts with their `model_type`. It refuses (`ValueError`) any other argument, a network of another class or one that reads tokens, a field of a nested configuration that its class does not define, a value of a nested configuration that its own constructor refuses (with that constructor's `ValueError` or `TypeError`, also when the value was set after the nested configuration was built), a network whose `embedding_dim` is not the table's or whose logits (`output="logits"`) are over another number of tokens than the table's, and `tie_word_embeddings` true. `use_cache`, which transformers' `Trainer` writes, is kept and not read. The model checks the configuration again when it is built, so a configuration changed in between to a refused value builds no model. A value set in between that a nested constructor takes is stored as that constructor stores it.
- **The call** is the network's: `forward` passes every argument to `network`. The model declares the network's `capabilities`, `reads_time`, `embedding_dim` and, for a network that returns logits, `vocab_size`, and the table, as `token_representation`, which a bound method gives as its `representation`. The objective encodes the data and rounds the predictions with it, and the samplers decode with it.
- **No gradient checkpointing** ([Known limitations](#known-limitations)), and **no `generate`**: use a sampler.

The method and the samplers have no composed preset to follow, so `gaussian_embedding_method`, `gaussian_ancestral_sampler` and `gaussian_ode_sampler` ([The method](#the-method)) are DLMKit's choices. The class also takes the network of `flung_config`, with `flung_method` and `flung_sampler` ([below](#flungs-flow-over-a-learned-embedding)).

```python
import tempfile

import torch

from dlmkit._methods.presets import (
    gaussian_ancestral_sampler,
    gaussian_embedding_method,
)
from dlmkit.models import EmbeddingRepresentationConfig, TransformerConfig
from dlmkit.models.embedding._plain_configuration import EmbeddingDiffusionConfig
from dlmkit.models.embedding._plain_modeling import EmbeddingDiffusionModel

config = EmbeddingDiffusionConfig(
    network=TransformerConfig(
        embedding_dim=8, hidden_size=16, num_layers=2, num_heads=2
    ),
    representation=EmbeddingRepresentationConfig(vocab_size=32, embedding_dim=8),
)
torch.manual_seed(0)
model = EmbeddingDiffusionModel(config)
method = gaussian_embedding_method()  # the clean state, on the cosine schedule

batch = {"input_ids": torch.randint(0, 32, (2, 8))}
loss = method.loss(model, batch, generator=torch.Generator().manual_seed(0)).loss
loss.backward()
assert model.representation.embedding.weight.grad is not None  # the table learns

output = gaussian_ancestral_sampler(8).sample(
    method.bind(model),
    batch_size=2,
    seq_len=8,
    generator=torch.Generator().manual_seed(1),
)
assert output.tokens.shape == (2, 8) and output.nfe == 8

with tempfile.TemporaryDirectory() as directory:
    model.save_pretrained(directory)
    again = EmbeddingDiffusionModel.from_pretrained(directory)
assert "representation.embedding.weight" in again.state_dict()
```

### FLUNG's flow over a learned embedding

`flung_config` composes a flow over an embedding table of fixed row norm, trained with the cross-entropy of the clean tokens and self-conditioning (DLMKit's model of the method of FLUNG's paper; the published FLUNG 8B is [another model](#flung-8b-under-the-publishers-names)). Its plain form is `EmbeddingDiffusionModel` with the two configurations that `flung_config` holds: the DDiT with `output="logits"` and `self_condition=True`, and the table with its `row_norm`. The model then also declares the network's `vocab_size`, and its capabilities include `self_condition`. `flung_method` and `flung_sampler` return the components and the sampler of `flung_config` ([The method](#the-method)).

- **The values of the model's table are the caller's.** Without `time_mean`, the objective centres its times at the decodability boundary of the table's number of tokens, width and row norm, as `flung_config` does. The method reads nothing from a model, so these three are required arguments: read them from `model.config.representation` (`vocab_size`, `embedding_dim`, `row_norm`). The three values are used only to compute the default time mean, and the method keeps none of them. The Gaussian process declares no vocabulary or width, so `bind` cannot compare them with the model's table: values that are not the model's bind without an error, and only the distribution of times moves. With `time_mean` or `objective` given, the three values are not used at all, though they are still required.
- **Self-conditioning.** The objective chooses each row with probability 0.5 and gives the chosen rows the estimate of the clean state from a first pass without gradient, as in the composed model. `bind` and the loss refuse a network without `self_condition` with the message the composed model gives when it is built, naming `EmbeddingDiffusionModel`; with a probability of 0 (`method.swap(objective=GaussianCrossEntropyObjective(0.0, ...))`) the method binds it, and `FLUNGSampler` still refuses it when sampling starts. The sampler gives each call the previous step's estimate, zeros at the first.

```python
import torch

from dlmkit._methods.presets import flung_method, flung_sampler
from dlmkit.models import flung_config
from dlmkit.models.embedding._plain_configuration import EmbeddingDiffusionConfig
from dlmkit.models.embedding._plain_modeling import EmbeddingDiffusionModel
from dlmkit.samplers import FLUNGSampler
from dlmkit.schedules import LinearTimeGrid

composed = flung_config(
    vocab_size=32,
    embedding_dim=16,
    hidden_size=32,
    num_layers=2,
    num_heads=2,
    cond_dim=8,
)
torch.manual_seed(0)
model = EmbeddingDiffusionModel(
    EmbeddingDiffusionConfig(
        network=composed.network, representation=composed.representation
    )
)
table = model.config.representation
method = flung_method(
    vocab_size=table.vocab_size,
    embedding_dim=table.embedding_dim,
    row_norm=table.row_norm,
)

batch = {"input_ids": torch.randint(0, 32, (4, 8))}
output = method.loss(model, batch, generator=torch.Generator().manual_seed(0))
output.loss.backward()
print(output.metrics["self_conditioned_rows"])  # the share of rows chosen

assert flung_sampler().time_grid.num_steps == 128
short = FLUNGSampler(LinearTimeGrid(8, t_end=0.01))  # the preset's, at 8 steps
sample = short.sample(
    method.bind(model),
    batch_size=2,
    seq_len=8,
    generator=torch.Generator().manual_seed(1),
)
assert sample.tokens.shape == (2, 8) and sample.nfe == 8
```

## DiffusionGemma: transformers' model in a wrapper

transformers has its own DiffusionGemma, so DLMKit has no class under the publisher's names. Load transformers' `DiffusionGemmaForBlockDiffusion` (or `AutoModelForImageTextToText` or `AutoModelForMultimodalLM`; `AutoModel` gives the base model without the output layer, which the wrapper refuses), and wrap it. In this outline each `...` is a placeholder for your own value; [the guide](../guides/plain-models.md#11-diffusiongemma) has a complete example that runs:

```text
upstream = DiffusionGemmaForBlockDiffusion.from_pretrained(checkpoint, dtype=...)
bound = diffusion_gemma_method().bind(DiffusionGemmaWrapper(upstream))
output = diffusion_gemma_sampler().sample(bound, prompt_ids=..., seq_len=...)
```

`DiffusionGemmaWrapper` (in `dlmkit.models.diffusion_gemma._plain_modeling`) is an `nn.Module` whose only child is the upstream model. It gives that model DLMKit's declarations and the network call of the port `DiffusionGemmaModel`, for text and for inference: one form of state (a clean prefix read causally, then a canvas), and only the cache that its `new_cache()` builds ([the DiffusionGemma network](model.md)). The wrapper is the entrance to DLMKit; the upstream object is not changed and stays the one to load, save and adapt.

- **Saving.** The wrapper has no weights, configuration or `save_pretrained` of its own. Save with `wrapper.upstream.save_pretrained(...)`; the wrapper's `state_dict` has the same tensors under `upstream.`, which is not the published layout.
- **Vision.** transformers' class always builds the vision tower, and the text call does not use it. At the published size the tower and its projection have 572,792,112 parameters, about 1.1 GB in bfloat16 (computed from the count, not measured). The composed port does not load them. With `device_map` they can stay on the disk.
- **`layer_scalar`.** Each encoder and decoder layer has this buffer, stored separately for the two. When a checkpoint lacks the encoder's, transformers reports them as missing keys and leaves their values undefined; the port sets them to 1. The wrapper cannot see this and repairs nothing, so for a checkpoint of unknown origin check `missing_keys` with `from_pretrained(..., output_loading_info=True)`.
- **Hooks.** The wrapper calls the text encoder, the decoder and the output layer directly. Hooks on those and on the modules inside them run. Hooks on the `forward` of the upstream model, of its base model or of its encoder with vision do not.
- **PEFT.** Adapt the upstream model and wrap `peft_model.get_base_model()`; the wrapper refuses a `PeftModel` (`TypeError`). Name the text layers in `target_modules`: `"q_proj"` alone also matches the vision tower, and PEFT then raises. The adapters can be used, not trained, through this method.
- **The cache is checked after writing.** After the encoder writes, each cache layer must report the clean prefix's length and hold the keys and values transformers keeps of it (the last `sliding_window - 1` positions in a sliding layer, all in a full one). Otherwise the call raises `ValueError`, with a note to discard the cache when it is the number held that is wrong. The check counts positions; it does not show that their contents are right. The port has the same check.

### A bare transformers model is not refused everywhere

`diffusion_gemma_method().bind(upstream)`, without the wrapper, does not raise: binding compares what the components require, and this method's objective requires nothing. The sampler then refuses the model when it starts, and `predict` refuses the network's one form of state, both with `IncompatibleComponentsError` before the model runs. A state of tokens and one time alone is **not** refused: the upstream model's own `forward` runs, and its logits are not this method's prediction. The wrapper refuses that state. A `PeftModel` around the upstream model behaves in the same way.

## Training

Both entry points train the families of [the table above](#the-families) that have a loss; FLUNG 8B, Nemotron-Labs-Sigma and DiffusionGemma cannot be trained, since their loss is refused. BD3-LM's objective needs every batch to be a whole number of blocks long. No method DLMKit ships has trainable weights. For a component of your own that has them, only the Lightning module trains them; `DiffusionTrainer` refuses a method with a parameter that requires a gradient (`ValueError`), since `Trainer`'s optimizer holds the model's parameters only. ELF under DDP needs a setting of `DiffusionTrainer` ([Known limitations](#known-limitations)). Both check the model against the method when they are built and at every loss.

**Lightning (extra `lightning`).** `DiffusionModule(model, method, *, seed, val_seed, learning_rate, weight_decay, betas, eps, warmup_steps, warmup_offset, optimizer, max_grad_norm)` (in `dlmkit.training._lightning`) has the arguments, checks, logging, seeds, optimizers and warmup of `DiffusionLanguageModule` ([Lightning](data-and-training.md#lightning-extra-lightning)). Its steps compute `method.loss(model, batch, generator=...)`. It holds the model and the method as its submodules `model` and `method`, so Lightning moves both. `EMACallback` averages the model alone, and `EvaluationCallback` evaluates the model bound to the module's method.

- A checkpoint's `state_dict` holds the model's tensors under `model.` and the method's own tensors under `method.` (none for the presets); resuming restores both strictly.
- A method's trainable weights are trained with the model's, by the same optimizer and settings. Those that only the method holds are in the module's checkpoints and in `module.method.state_dict()`, but not in what `module.model.save_pretrained(...)` writes, which is the model alone: there is no saved format for a method. `EMACallback` does not average them, so the validation during `fit`, and `EvaluationCallback` with `ema`, use the averaged model with the method's current training weights.
- A parameter that a component shares with the model (the same tensor object) is the model's: the optimizer takes it once, `save_pretrained` writes it, and the moving average is swapped into it, so the method uses the average too. A checkpoint names it under `model.` and under `method.`. Build such a method with `DiffusionMethod(...)`; `swap` copies the components, so the copy is no longer shared. This is for parameters: if a shared buffer changed after the last optimizer step, a checkpoint saved while the average is in place holds the average's older copy under `method.`.
- The module saves no hyperparameters. `DiffusionModule.load_from_checkpoint(path)` therefore needs `model=` and `method=` again (without them it raises `TypeError`), and its settings are the defaults unless they are passed too.

**transformers' `Trainer` (extra `accelerate`).** `DiffusionTrainer(model, method, args=None, **kwargs)` (in `dlmkit.training._plain_trainer`) is a `Trainer` whose loss is `method.loss(model, inputs)`, with `model` as `Trainer` passes it (the DDP wrapper under DDP). The objective draws from torch's default generators, which `StepSeedCallback` seeds, as with the composed model under `Trainer`.

- Evaluation and prediction give the same loss without gradients, and no predictions or labels.
- With `remove_unused_columns` (the default), it keeps the columns of the composed model's training `forward` (`input_ids`, `attention_mask`, `labels`), the extra inputs the objective names, and `Trainer`'s label columns. `prompt_ids` and `completion_ids` are dropped, as with the composed model: pass `remove_unused_columns=False` for such examples.
- Every `EvaluationTrainerCallback` among its callbacks evaluates the model bound to the method. Such a callback belongs to one `DiffusionTrainer` at a time: a `DiffusionTrainer` refuses, with `ValueError`, an `EvaluationTrainerCallback` that another `DiffusionTrainer` still owns. Remove it from that trainer first (`remove_callback` or `pop_callback`), or build one per trainer. Other callbacks, and other trainers, are not concerned.
- Refused when it is built (`ValueError`): more than one visible GPU in one process without distributed training (`TrainingArguments.n_gpu > 1`, where `Trainer` can use `DataParallel`; launch one process per GPU instead), `TrainingArguments.torch_compile`, `compute_metrics`, `compute_loss_func` and a nonzero `label_smoothing_factor`. The GPU check is conservative: it also refuses models that `Trainer` would not wrap in `DataParallel`.
- Mixed precision (`bf16`, `fp16`): the method's loss is computed inside Accelerate's autocast context and, when Accelerate's native mixed precision is on, its outputs are converted to float32 as Accelerate converts a model's outputs. Accelerate also wraps the plain model's `forward`, as `Trainer` does for any model, so the network's raw output (the logits) reaches the parameterization in float32, where inside the composed model it stays in autocast's dtype. Accelerate's public `unwrap_model(model, keep_fp32_wrapper=False)` removes that wrapper (there is no configuration option for it), and in the runs below the loss then matched the composed model's; DLMKit does not use it because it changes the model's wrapper for good: `EvaluationTrainerCallback` then refuses the model under mixed precision, and `evaluate()` before `train()` wraps the model again. The parameterizations of the discrete methods a plain model can be trained with (`SUBSParameterization`, `SoftmaxParameterization`, `LogScoreParameterization` and `PlugInParameterization`) cast the raw output to float32 before they compute, so the values are the same, and for a single use of the raw output its gradient is rounded to the lower precision once on both paths. The two paths can differ when the raw output receives gradients from more than one use at the same positions, or is computed on in the lower precision before a cast; a custom objective can do so. Block diffusion's autoregressive term is not such a case: its diffusion term reads the noisy half of the two-stream state and its autoregressive term the clean half. Other discrete objectives were read, not measured: D3PM's bound and auxiliary cross-entropy both read the same parameterized log-probabilities, not the raw output. The continuous methods need a model that declares its embedding table. With `EmbeddingDiffusionModel` and `ELF` both entry points were checked in float32, not under mixed precision (some of these methods use the raw output in its own dtype or in two places). What was checked is in [What was checked](#what-was-checked).
- The method is not moved: `Trainer` moves the model, and the caller puts the method on the model's device (`method.to(device)`) before training.
- `Trainer`'s checkpoints hold the model (its configuration and weights, and Nemotron-Labs-Diffusion's `generation_config.json`), the optimizer, the scheduler and the generator states, nothing of the method. A resumed run is given the method again, and a resumed run with another method is not detected.

## Evaluation

`evaluate`, `sweep_samplers`, the tasks and the training callbacks take a bound model as they take a composed model ([Evaluation](evaluation/index.md)). In the record, `conditions["model"]` describes the model inside its wrappers (`class`, `config_sha256`, and `weights_sha256`, which is the SHA-256 of its weights with `weights_sha256=True` and `None` without), the method's components under `components`, and a field `method` that a composed model's record does not have: the method's `time_input` and `state_sha256`, the SHA-256 of the method's own tensors, which is `None` without `weights_sha256=True` and also when the method holds no tensor. `class`, `config_sha256` and `weights_sha256` differ from a composed model's record by construction, and `method` is the bound record's own. In the tested cases ([below](#what-was-checked)), the records' other fields and the per-example values equal the composed model's. One more field differs for the five DDiT classes: `buffer_dtypes` counts the tensors that their files store and the network does not compute with, which the composed model does not hold; and FLUNG 8B's method has another objective than its composed preset ([The method](#the-method)). DiffusionGemma, FLUNG 8B and Nemotron-Labs-Sigma run generation tasks only; DiffusionGemma's `class` is the wrapper's.

The lm-evaluation-harness adapter ([Integrations](integrations.md#the-lm-evaluation-harness-exit-extra-lm-eval)) also takes a bound model, with the sampler given explicitly (`HarnessLM(bound, ..., sampler=...)`), since a plain model stores none. A plain model can be read quantized with `AutoModel.from_pretrained(..., quantization_config=...)` after `register_plain_models()`; one torchao configuration was checked, on Dream and Nemotron-Labs-Diffusion ([below](#what-was-checked)).

## Known limitations

Where the weights are placed (`device_map`, offloading):

- **DiffusionGemma's embeddings offloaded.** With a `device_map` that offloads the token embeddings (`"disk"`, or `"cpu"` when other modules are on a GPU), a prediction with a self-conditioning estimate is refused before either stack runs or the cache is modified (`IncompatibleComponentsError`), by the wrapper and by the composed network. A prediction without an estimate is not refused; on small CPU models it was, bit for bit, that of the model loaded whole. transformers' decoder embeds the estimate with the embedding's weight, which it reads outside the embedding's own call, where Accelerate has not loaded it. On the CPU torch multiplies by that placeholder without an error and returns uninitialized memory, so transformers' own `generate`, which DLMKit does not check, gives wrong tokens or fails there. The sampler self-conditions from a canvas's second step, so put the token embeddings and `lm_head`, which share one weight, on the device the model runs on. A model dispatched with Accelerate's `dispatch_model(..., preload_module_classes=["DiffusionGemmaDecoderModel"])`, with the whole decoder offloaded, is not refused, and on a small model on the CPU its predictions were those of the model loaded whole; each call then loads the whole decoder. transformers' `from_pretrained` does not pass that option. None of this was run on a GPU: the case of `"cpu"` was simulated with Accelerate's `cpu_offload(model, execution_device=torch.device("cpu"))`, not run with a `device_map`. The encoder's and the decoder's layer of one index share weights: put both on the disk or neither, since with one of them there the loading or the first call fails (seen in separate runs on small models on the CPU; no test pins it).
- **The first parameter offloaded.** transformers gives the first parameter's device as a model's `device`, which is `meta` while Accelerate offloads that parameter (the token embedding in most families, a tensor of the model itself in `ELF`). `bound.device`, and a sampler or an evaluation called without `device=`, then use the execution device of the first Accelerate hook that names a usable one, in the order of `modules()` (the wrappers around a bound model first). The network's own `device`, and a composed model's, stay `meta`, as in transformers. The rule suits a model that Accelerate dispatched, whose own hook names the main device, or one offloaded to a single device. It does not find the input device in general: `modules()` is the order of registration, not of the calls, and the hooks of a model on several devices can name different ones. Pass `device=` where it does not hold. On small CPU models of every family but DiffusionGemma and Nemotron-Labs-Sigma, bound and composed, a sampler without `device=` gave the samples of the model in memory bit for bit, with the first parameter on the disk and with every weight kept in CPU memory (simulated with `cpu_offload`, as above); a map cannot put the first parameter of the bound `ELF` on the disk (below). None of this was run on a GPU or on several devices. DiffusionGemma ran the same way with one step per canvas; from a canvas's second step the sampler feeds an estimate back, which the previous item refuses on such a placement, except with the whole decoder loaded for its call. A model on the meta device without a hook that names a device has none to run on: `bound.device` and a sampler without `device=` raise `IncompatibleComponentsError`.
- **Layers on the disk need `accelerate>=1.15.0`**, which the extra `accelerate` requires. With earlier releases that were run (1.7.0, 1.8.0, 1.10.0, 1.13.0 and 1.14.0), DiffusionGemma's shared layers received each other's weights and the calls failed; the other releases before 1.15.0 were not run.
- **Weights that Nemotron-Labs-Sigma reads directly.** The network reads the weights of its `replaid_*` modules, and the sampler reads the embedding table and `gamma_bounds`, outside those modules' own calls, where neither Accelerate's hooks nor PEFT's layers act.

  - Offloaded, such a weight is refused with `IncompatibleComponentsError` before the cache is written: keep the `replaid_*` modules and `gamma_bounds` on the device the model runs on. `gamma_bounds` may be offloaded when the sampler is given `sampling_gamma_bounds`, and the backbone's modules and `diffusion_head` can be offloaded. With Accelerate's `preload_module_classes=["NemotronLabsSigmaModel"]`, which loads every weight for the network's call, that call is not refused, and in a test on a small model on the CPU its output was that of the model in memory. Sampling with that dispatch was not checked: the sampler reads the embedding table and `gamma_bounds` outside the call, where the preload does not act.
  - A LoRA adapter on `replaid_input_linear`, `replaid_selfcond_linear` or `replaid_gamma_linear` is attached by PEFT and then changes nothing, without an error or a warning, because the network reads the base weight. The composed model behaves in the same way. A test pins this on small models on the CPU, as a limitation and not as intended behaviour. For the test's seeded non-zero adapters it also shows that `merge_and_unload()` changes the layer's weight and the logits of one call. It does not show that the merged model gives the outputs LoRA intends. Adapt the backbone's layers and `diffusion_head` instead.
- **ELF's own tensors in a `device_map`.** The five parameters that `ELF` itself holds (`t_emb_tokens`, `self_cond_cfg_tokens`, `mode_tokens`, `proj_bias`, `unembed_bias`) are in no module. A map with several places must name them, Accelerate warns that the names match no submodule, and one that puts `t_emb_tokens` on the disk raises `ValueError`.
- **ELF's referenced encoder on the disk.** A `device_map` that puts an encoder read from its source (`encoder_source`) on the disk is not refused: in a separate run on a small model, `from_pretrained` returned, and `encode` then failed with `KeyError`. The composed model did the same. No test pins it. Keep `encoder` in memory.

Training:

- **ELF with `DiffusionTrainer` under DDP.** Set `ddp_find_unused_parameters=False` in the `TrainingArguments`. By default `Trainer` has DDP look for parameters that the output of `forward` does not depend on; the loss applies ELF's unembedding to that output, outside `forward`, so DDP takes it for unused and the first backward pass raises `RuntimeError` (`... has been marked as ready twice`). Every loss of `ELFObjective` uses every trainable parameter, also without a decoding row, so nothing is unused. The composed model, whose `forward` is the loss, and `DiffusionModule` are not concerned.
- **Gradient checkpointing.** `LLaDAModelLM`, `DreamModel` and `NemotronLabsDiffusionModel` have it, tested only with transformers' default, `use_reentrant=False`. `MDLM`, `BD3LM`, `SEDD`, `UDLM`, `DUO`, `ELF` and `EmbeddingDiffusionModel` refuse to enable it with `ValueError`: these networks have no checkpointed layers. The composed models over the DDiT and over the networks of Gaussian embedding diffusion refuse it too. The composed ELF does not, since its T5 encoder has such layers; a test pins this for a small model. FLUNG 8B and Nemotron-Labs-Sigma are not trained.
- **DiffusionGemma with reentrant gradient checkpointing.** Keep transformers' default, `use_reentrant=False`. With `True`, the backward pass of a prediction in training mode, without a cache, can raise a `RuntimeError`, complete with wrong gradient values, or be right, depending on the configuration; that it completes is no check of the gradients. DLMKit does not check for this, in the wrapper or the composed model. The configurations tested, on small models on the CPU, are in [The cache of a clean prefix](attention-structure.md#the-cache-of-a-clean-prefix).
- **No cache under gradient checkpointing.** In training mode with gradients enabled, a LLaDA, Dream, Nemotron-Labs-Diffusion or DiffusionGemma network with gradient checkpointing on refuses a cache, an empty one included, with `IncompatibleComponentsError` before its backbone runs, through `predict` and called directly: transformers would run the checkpointed layers without it, or, for DiffusionGemma, they would read it again in the backward pass, when it may have changed. The composed models behave in the same way ([The cache of a clean prefix](attention-structure.md#the-cache-of-a-clean-prefix)). The training loss uses no cache, and predictions in evaluation mode or under `torch.no_grad()` take one as usual.
- **Gradient clipping can differ from the composed model's in the last bit.** `Trainer` clips by default (`max_grad_norm=1.0`), by the norm of all gradients summed in the order of the model's parameters. `SEDD`, `UDLM`, `DUO`, `MDLM` and `BD3LM` have the publishers' order, the composed model's network another one. A test gives both models equal gradients, drawn at random: for some draws the two norms, and the clipped gradients, differ in bits. Without clipping (`max_grad_norm=0`), the weights of SEDD and UDLM after three steps equal the composed model's bit for bit.

What a method, a configuration or a save does not tell:

- **A method's values are not compared with the model.** `bind` reads declarations, and a method keeps no record of the model it was built for. Without an error, a model binds to: a method that its weights were not trained with; `flung_method` with another table's sizes, which moves only the distribution of times; another `ELFObjective` than the published training's (`elf_method(objective=...)`); and `sedd_method` or `bd3lm_method` with another range of times than the checkpoint stores.
- **BD3-LM's stored range after a cast.** A cast down and back to float32 can round the range of training times without a message: read it before casting ([BD3-LM](#bd3-lm)).
- **ELF has no vocabulary to check against.** Neither the model nor its process declares one, as in the composed model, so a token id that is a row of the encoder and not of the unembedding (32,100 to 32,127 in ELF-B's configuration) is not refused by a check: the denoising loss takes it, and the decoding loss fails with `IndexError`.
- **An override can leave a refused value in a configuration.** transformers sets the keyword arguments of a configuration's own `from_pretrained` after the configuration was checked, so `UDLMConfig.from_pretrained(path, cfg=True)`, `DUOConfig.from_pretrained(path, causal=True)`, `ELFConfig.from_pretrained(path, latent_std=-1.0)` or `EmbeddingDiffusionConfig.from_pretrained(path, tie_word_embeddings=True)` (and the same with another `network` or `representation` that does not fit) returns a configuration with the refused value. Building or loading a model with it raises the error of that value. An argument that names no attribute is dropped without a message. The tests show this for these four classes; for UDLM, Duo and the embedding model also through `AutoConfig`. When `EmbeddingDiffusionConfig` is given the dict of a child's fields (`representation={"normalize": False, "row_norm": 1.0}`), transformers builds the child again, so the child's constructor refuses the value at once. The `from_pretrained` of `UDLM`, `DUO` and `EmbeddingDiffusionModel` refuses an argument it does not know with `TypeError`.
- **`use_cache` in the configurations of FLUNG 8B and Nemotron-Labs-Sigma.** `Trainer` sets this field on the configuration of the model it is given. `FlungConfig` and `NemotronLabsSigmaConfig` refuse it as a field they do not know, so a save whose configuration states it is written but does not read back; tests pin this. The two models cannot be trained anyway. The configurations of the other plain models keep the field; the networks of `MDLM` and `BD3LM` do not read it.
- **A save of Nemotron-Labs-Sigma read by the composed model.** `DiffusionLanguageModel.from_pretrained` does not read a save of this class made from a checkpoint that is not distilled: the save writes `native_family` and `native_nfe` as `null`, which that reading refuses with `ValueError`. The class itself and `AutoModel` read it, and the composed model reads the save of a distilled checkpoint. A test on small files in the published layout pins this.

## What was checked

This section says, family by family, what the tests compare; then what was run at the lower bounds of the dependencies, under mixed precision and on published weights; and [what was not verified](#what-was-not-verified). Where a publisher's code was run, the text says so.

The tests run on the CPU, in float32 unless said otherwise, with small models with random weights. The words used:

- "Composed" means the composed model with the same weights in the same process. The plain and the composed model share the code of the network, the prediction and the loss, so an error in that code does not show in such a comparison. It shows only against the records.
- "Recorded" means the baseline: outputs of the composed model recorded before this work, compared only where the environment is the recorded one.
- "Golden outputs" are those of DLMKit's earlier implementation ([Agreement with recorded reference outputs](../validation/reference-outputs.md)): bit for bit under the recorded torch release with one intra-op thread, and within a tolerance otherwise.
- "Bit for bit" means the same dtype, shape and bit patterns: the sign of a zero counts, and a NaN matches only a NaN with the same payload.

### LLaDA, Dream, Nemotron-Labs-Diffusion, DiffusionGemma and DLMKit's Transformer

The models: DLMKit's Transformer with `mdlm_method` (T), `LLaDAModelLM` with `llada_method` (L), `DreamModel` with `dream_method` (D), `NemotronLabsDiffusionModel` with `nemotron_diffusion_method` (N), and transformers' DiffusionGemma in the wrapper with `diffusion_gemma_method` (G).

- Composed, bit for bit: every field of the prediction, in float64, float32 and bfloat16, for states with and without padding, a structure and position ids (T and L; for L also a time per position and positions past the rotary table); the loss, metrics and gradients on two batches (T, also with dropout; L); the samplers' tokens, model calls and generator state afterwards, in the loop and the step forms (T: the preset sampler, unconditional and prompted; L: the preset sampler and other settings, among them a padded prompt); LLaDA's cached predictions and gradient checkpointing (L).
- Composed and recorded, bit for bit, for the newer families. D: predictions with the shift, and without it with a structure, position ids and the cache; the loss and gradients of the preset and of the objective of Dream's fine-tuning; gradient checkpointing; the sampler's four algorithms and the defaults of Dream and DiffuCoder in both forms. N: predictions under the structures of block decoding, with and without the cache; the loss, gradients and gradient checkpointing; the sampler with and without the cache. G: predictions with and without the cache, inside and beyond the sliding window, with each form of self-conditioning; the sampler with and without the cache. The records hold a part of these cases.
- Other references: N against a reference of the publisher's routine written from its description (logits of the cached calls, tokens, calls) and, in the autoregressive mode, against transformers' `Ministral3ForCausalLM`; G against transformers' own generation calls (logits, cache contents) and its `generate` (tokens and number of calls).
- Recorded, bit for bit, narrower cases: for T, the prediction of one masked state without padding, structure or position ids, the loss, metrics and gradients of one batch, and a six-step masked ancestral sampler's unconditional and prompted samples in both forms; for L, the prediction of one masked state, block-by-block predictions with and without the cache, the loss and gradients with and without gradient checkpointing, and the samples of four sampler settings (two of four steps, the routine's defaults and classifier-free guidance) in both forms.
- The golden outputs: T (the predictions of three states, three MDLM losses and the recorded samplers).
- D3PM: T with a method of `D3PMObjective` on 8 steps, on absorbing and on uniform diffusion (`tests/plain/test_d3pm_method.py`). Composed: the predictions, the loss, its metrics and the gradients, without and with dropout, in float64, float32 and bfloat16; the samples of `InterpolatingAncestralSampler` at 8 steps with each last step the process allows, in both forms (`"greedy"` has no step form), in the model's precision and in float64, with a prompt under absorbing diffusion; and the estimate of `discrete_time_nelbo`. Recorded: a part of these. The golden outputs, on 16 steps: predictions, losses and samples.
- A method whose objective requires a representation (`GaussianX0Objective`, `GaussianCrossEntropyObjective`, `ELFObjective`): built, also by `swap`, with every other check of the components; refused by `bind` and `loss` for a model that declares no representation (also inside `DataParallel`), and for a declaration that lacks a member, whose width differs from the network's or that a test-only objective refuses without requiring any, with the message of the composed model's check of the same parts. With a test-only network that holds the table of the baseline's Gaussian embedding diffusion and declares it, the loss, metrics and gradients (the table's among them) equal the composed model's, bit for bit, with the clean-state prediction on DLMKit's Transformer and the velocity on DDiT. The library's plain model that holds such a table is `EmbeddingDiffusionModel` ([below](#gaussian-embedding-diffusion-and-flungs-flow)).
- Loading: a small checkpoint in the published layout read with nothing missing, unexpected or mismatched, saved under the same names and values, and read back (L, D and N; G through transformers' class, the vision tower included); sharded saves read back whole (T, L, D, N, and G through the upstream model); each LLaDA, Dream and Nemotron-Labs-Diffusion configuration, the port's and the plain one, read with its own classes in either order of the two registrations.
- The configuration against the port's conversion. For D and N, the same kinds of check, with the known differences listed by the tests. For L: every checked field at another value and an unknown field are refused by both with the same message; `tie_word_embeddings: true` is refused by both (`ValueError`); a file without a required field, or without either member of a pair of alternatives, is refused by both (the conversion with `KeyError`, the configuration with `ValueError`); two configurations are accepted by both with the same network: a tiny one in the published layout and the published LLaDA-8B `config.json`. The fields of transformers and of DLMKit that the new configuration accepts in a publisher's file, and the conversion refuses, are listed by a test as the known gap.
- `DiffusionModule`, composed and recorded: three steps with AdamW and with Muon (T and L), the moving average and the evaluation records (T); composed: the validation metrics, resuming and DDP on two CPU processes (T, L, D and N, and for D and N the three training steps, which have no record).
- A method with weights of its own in `DiffusionModule`: T with MDLM and one component that only the tests have (a linear map of the logits), in float32 on the CPU, not against the composed module. Under DDP with two processes, two steps with AdamW: the gradients and weights of the model and the method are the same in both processes, and the gradients are the mean of each process's own within a tolerance. A run of four steps resumed at step two, with AdamW and with Muon: the losses, weights, optimizer state and a prediction equal the uninterrupted run's, bit for bit. With the moving average, the validation loss during `fit` and the metrics of `EvaluationCallback` are, bit for bit, those of the averaged model with the method's training weights. With a component that shares the embedding table with the model, in one process with AdamW: what the optimizer takes, the saved model, the swap of the average, and a checkpoint saved during the swap and read back.
- `DiffusionTrainer`, composed and recorded: the losses and weights, also with gradient accumulation (T and L); composed: the same for D and N, `bf16` on the CPU (T and L), the columns kept (T) and the loss of `evaluate` (T, L, D and N). Not against the composed `Trainer`: the loss of `predict` against the method's, a resumed run against an uninterrupted one, and DDP on two CPU processes, whose gradients are the mean of each process's own (T, L, D and N); the evaluation callbacks' ownership.
- LoRA through PEFT: training with `DiffusionModule` and `DiffusionTrainer` (the adapters against those of the composed model trained the same way) and reloading saved adapters (against the plain model's predictions before the save) (T, L, D and N). Inference after `merge_and_unload()`, in eval mode, with adapters trained for three steps and with seeded random ones (T, L, D and N): the merged model is the plain model again and the method binds it; each adapted weight is within an empirical threshold (4 float32 `eps` relative to the weight's largest magnitude) of `W + scaling * (B @ A)` computed in float64 by the test, and every other tensor is unchanged; every field of the prediction and the loss under a seeded generator are within an empirical threshold of the adapted model's (the largest absolute difference at most 16 float32 `eps` times the output's largest finite magnitude; a global check per output, not bit for bit), with the same non-finite entries. The thresholds come from measurements of these small models at the locked versions and at the lower bounds, not from a derived error bound. The merged model saved with `save_pretrained` reads back with `AutoModel.from_pretrained` with no missing, unexpected or mismatched key, and its weights and prediction are bit for bit the merged model's. `device_map` on the CPU and with a block offloaded to the disk, against the same save read without it (T, L, D and N). G, inference only: seeded random adapters on the text layers against transformers' generation calls on the adapted model; `device_map` on the CPU, with the vision tower on the disk, and with one layer of each stack on the disk too; with the token embeddings offloaded to the disk (the composed network too) or to the CPU's memory with the CPU as the execution device (a simulation of a map that leaves them on the CPU beside a GPU), the refusal of an estimate, with a cache too on the disk, and the predictions without one.
- Evaluation, composed and recorded: `MaskedLikelihoodBound`, `HeldOutBatchOneLoss`, `UnconditionalGeneration` and two registered user tasks (T); a sweep of two samplers (T); a prompted generation task (L). Composed only: a prompted generation task (D, N and G) and the tasks scored by the model (D and N); the lm-evaluation-harness adapter's texts, likelihood bounds and metrics (L, D and N; generated texts only for G); predictions and loss after reading with torchao's int8 weight-only quantization (D and N). The result types read back from JSON.

### MDLM, BD3-LM, FLUNG 8B and Nemotron-Labs-Sigma

The models: MDLM (`MDLM` with `mdlm_method`), BD3-LM (`BD3LM` with `bd3lm_method`), FLUNG 8B (`FlungModel` with `flung_8b_method`) and Nemotron-Labs-Sigma (`NemotronLabsSigmaModel` with `nemotron_sigma_method`).

- Composed and recorded, bit for bit. The records hold a part of these cases, and none of the training, evaluation or adapter comparisons below.

  - MDLM: predictions with padding, structures, positions and the cache; the loss, metrics and gradients, also with dropout; `MaskedAncestralSampler` and `ReMDMSampler` in the loop and the step forms. Also the golden outputs.
  - BD3-LM: the two-stream prediction of the objective; block-by-block predictions with and without the cache; the loss, metrics and gradients, with the whole range of times and a clipped one; `BlockDiffusionSampler` with and without the cache; the likelihood bound.
  - FLUNG 8B: the calls of the block generation, with a target time, a self-conditioning input and the cache; `FLUNGBlockSampler`.
  - Nemotron-Labs-Sigma: the calls of a generation, with and without the cache; the sampler with `ddpm` and `ddim`, each without and with guidance, and with `fresh_x0`.
- FLUNG 8B and Nemotron-Labs-Sigma against outputs recorded from the publishers' own code on DLMKit's small random weights, bit for bit where the environment is the recorded one: the network's calls, and the tokens and calls of the generation. These are not the runs on the published weights ([below](#the-published-weights)).
- Block diffusion on two of the families above (`BlockDiffusionObjective` over LLaDA and Nemotron-Labs-Diffusion, for the latter also with the causal clean stream and the autoregressive term): the loss, metrics and gradients, also with gradient checkpointing; `BlockDiffusionSampler` with and without the cache; the likelihood bound, which refuses the causal clean stream. DLMKit's Transformer refuses the objective when it is bound, as when it is composed.
- Loading: a small file in the published layout read with nothing missing, unexpected or mismatched, saved under the published names and read back; sharded saves; the registrations in either order.
- Training, MDLM and BD3-LM, in float32. Against the composed model: three steps with `DiffusionModule` (AdamW and Muon) and `DiffusionTrainer` (also with gradient accumulation); with `DiffusionModule` also the validation metrics, resuming and DDP on two CPU processes; with `DiffusionTrainer` the loss of `evaluate`. With `DiffusionTrainer`, the loss of `predict`, resuming and DDP were checked as for the families above, not against the composed `Trainer`. The moving average and the evaluation callbacks: MDLM.
- LoRA: training through both entry points (the adapters against those of the composed model trained the same way) and reloading saved adapters (against the plain model's predictions before the save) (MDLM, BD3-LM); an adapter on the token table (against the composed model's network with the same adapters), and merging, where the merged model saved and read back gives the adapted model's logits within an empirical threshold (16 float32 `eps` times the largest logit; the adapters' own effect is checked to be more than ten times that) (MDLM); predictions and samples with seeded random adapters (against the composed model with the same adapters), and after reloading them, against the plain model before the save, the predictions (FLUNG 8B, Nemotron-Labs-Sigma) and the samples (Nemotron-Labs-Sigma); [the limitation](#known-limitations) of adapters on `replaid_*` layers (Nemotron-Labs-Sigma).
- Evaluation against the composed model: the likelihood bound, the held-out loss and generation (MDLM); the block-diffusion bound and generation (BD3-LM); a prompted generation task (FLUNG 8B, Nemotron-Labs-Sigma). The lm-evaluation-harness adapter on one small MDLM: texts, likelihood bounds and metrics.
- `device_map` on the CPU, and with a block on the disk (all four); with the token table on the disk, and `"auto"` with a limit on the CPU's memory (MDLM, BD3-LM); a sampler without `device=` while the first parameter is offloaded (all but Nemotron-Labs-Sigma, whose refusals and accepted placements have their own tests).

### SEDD, UDLM and Duo

SEDD (`tests/plain/test_sedd_config.py`, `test_sedd_loading.py`, `test_sedd_method.py`): `SEDD` on absorbing and on uniform diffusion, and `BD3LM` in the layout of `sedd-noeos-owt` on absorbing diffusion.

- Composed (`sedd_config` with `rotary_frequencies="reciprocal"`), bit for bit: the predictions in float64, float32 and bfloat16; the loss, its metrics and the gradients in the same three dtypes, without and with dropout, and for the `BD3LM` network also with a clipped range; the samples of `AnalyticScoreSampler` at 8 steps in the loop and the step forms, and those of `sedd_sampler()` in the loop form against the sampler that `sedd_config` stores; and the estimate of `score_entropy_nelbo`.
- Recorded, bit for bit: predictions in the three dtypes, and the loss, its metrics and the gradients without dropout, the samples in the loop form and the bound in float32.
- The golden outputs: predictions, losses and samples. They were made with `10000^(-2j / d)`, so they are compared with classes of the tests that compute that expression, not with `SEDD` and `BD3LM` themselves.
- Loading: a small checkpoint in the layout of `sedd-small` converted, saved and read back, and a small file in that of `sedd-noeos-owt` read and saved, with the names, shapes and bits compared; the names and shapes of the full-size networks against lists made from the published files; the refusals of the configuration and of the conversion.

UDLM and Duo (`tests/plain/test_udlm_duo_config.py`, `test_udlm_duo_loading.py`, `test_udlm_duo_method.py`).

- Composed (`udlm_config`, `duo_config`), bit for bit: the predictions, and the loss, its metrics and the gradients without and with dropout, in float64, float32 and bfloat16; and with a float32 model, the samples of `InterpolatingAncestralSampler` at 8 steps with each of its last steps, in the model's precision and in float64, in the loop form and, but for `"greedy"`, the step form; those of `udlm_sampler()` and `duo_sampler()` in the loop form against the samplers that the composed presets store; and the estimates of `score_entropy_nelbo` and `discrete_time_nelbo`. Small files in the three published layouts, `duo-distilled` with its few-step setting, were also read and compared in float32: predictions, samples, the loss and the gradients.
- Recorded, bit for bit: predictions in the three dtypes, and in float32 the loss, its metrics and the gradients without dropout, the samples in the loop form with each last step (for UDLM in the model's precision, for Duo in float64) and both bounds. There are no golden outputs for the two, and no baseline of `duo-distilled` apart from Duo's.
- Loading: small files in the three published layouts read with nothing missing, unexpected or mismatched, saved under the same names and values and read back; the names and shapes of the full-size networks against the published files' lists; the refusals of the configurations.

### ELF

Small networks with small T5 encoders.

- The model (`tests/plain/test_elf_config.py`, `tests/plain/test_elf_loading.py`). Composed, bit for bit: the network's output, the encoder's states and the unembedding in float32, float64, bfloat16 and float16 (both models cast with `.to(dtype)`) and under bfloat16 autocast; and the outputs with LoRA adapters on `decode_proj` and `unembedding`, separate and merged. The 167 names and shapes were compared with a list made from the header of the published file.
- The method and the sampler (`tests/plain/test_elf_method.py`). Composed, bit for bit: the components and the sampler against those `elf_config` stores at its full-size defaults; the predictions of denoising and decoding rows, with and without a self-conditioning input and padding, the encoded tokens and the logits of the unembedding, in float64, float32 and bfloat16; the loss, the metrics and the gradients in the same three dtypes on two padded batches, with the preset's objective and with four others (no row self-conditioned, every row, every row decoded, and the padding masked in the network); the tokens, the final state, the number of calls and the generator afterwards of `elf_sampler()` and of three settings of 4 steps, in float32, in the loop and the step forms (on the composed side the sampler built from the composed model's stored configuration, or the baseline's). In the loss and in sampling, the inputs and the output of every call of the network and of the encoder are compared too, and whether it recorded gradients. The encoder's parameters receive no gradient. The loss, its gradients and `elf_sampler()` were also compared in float32 with a model saved and read back, whose encoder is referenced in a local directory. Enabling gradient checkpointing is refused, and the loss, the gradients and the calls afterwards are the composed model's.
- Recorded, bit for bit: a part of these cases. The golden outputs (one small case): the predictions, the encoder and the unembedding, the losses of two objectives and two samplers. The goldens hold no gradients.

### Gaussian embedding diffusion and FLUNG's flow

- Gaussian embedding diffusion (`tests/plain/test_embedding_diffusion_method.py`): `gaussian_embedding_method()` over a small Transformer, and with `prediction="velocity"` over a small DDiT that reads the time. Composed, bit for bit: the components; the predictions, with padding and with a structure and positions, and the loss, its metrics and the gradients, the table's among them, on two padded batches without and with dropout, in float64, float32 and bfloat16; and the tokens, the final state, the number of calls and their times, and the generator afterwards of `gaussian_ancestral_sampler` (8 steps, the posterior in float32 and in float64) and `gaussian_ode_sampler` (8 Euler steps, 4 Heun steps), in the loop and the step forms. Recorded, bit for bit: a part of these cases. The golden outputs: the predictions, the table's maps, the losses of four objectives and four samplers; they hold no gradients.
- The model (`tests/plain/test_embedding_diffusion_config.py`, `tests/plain/test_embedding_diffusion_loading.py`): the save under the composed model's names, read back; the exchange of weights with the composed model in both directions; the weights drawn by a new model; the refusals of the configuration.
- FLUNG's flow (`tests/plain/test_embedding_flow_method.py`: the model of `flung_config` with a small DDiT). Composed, bit for bit: the components and the sampler against those `flung_config` stores, also at its full-size defaults and for other sizes; the predictions without and with a self-conditioning input, with padding and with a structure and positions, in float64, float32 and bfloat16; the loss, the metrics and the gradients, the table's among them, on two padded batches with the probability of self-conditioning at 0.5, 0 and 1, also with dropout; the tokens, the number of calls and the generator afterwards of `flung_sampler()` (128 steps; on the composed side the sampler built from the composed model's stored configuration) and of three settings of 8 steps, in the loop and the step forms. In the loss and in sampling, the inputs of every network call are compared too (the state, the time, the self-conditioning input and the mask), and each estimate is recomputed from the call before: in the loss, the first pass's on the chosen rows; in sampling, the previous step's. The save: the composed model's names and values, read back with nothing missing, unexpected or mismatched, and the predictions and the loss afterwards. The refusal of gradient checkpointing, after which the loss, the gradients and the calls are the composed model's. Recorded, bit for bit: a part of these cases. There are no golden outputs for this method.

### Training, evaluation and placement of SEDD, UDLM, Duo, ELF and the embedding model

Composed, in float32, bit for bit unless said otherwise. The predictions, losses and samplers themselves are in the sections above, and the entry points with the other families in the sections of those families. SEDD is the class `SEDD`, on absorbing and on uniform diffusion; "the embedding model" is `EmbeddingDiffusionModel` with both methods of `gaussian_embedding_method` and with `flung_method`. ELF holds a small T5 encoder whose weights are saved with it.

- `DiffusionModule` with AdamW, not Muon (SEDD, UDLM, the embedding model, ELF): the losses and weights of three steps, the moving average, the records of `EvaluationCallback`, the validation metrics, and a run resumed at step two of four (against the uninterrupted run; that one also against the composed module's).
- `DiffusionTrainer` (the same): the losses and weights of three steps, without and with gradient accumulation, the moving average, the records of `EvaluationTrainerCallback` and the loss of `evaluate`. SEDD and UDLM were compared without gradient clipping ([why](#known-limitations)). Not against the composed `Trainer`: a resumed run against the uninterrupted one.
- DDP on two CPU processes (the same, but for the velocity method of the embedding model). With both entry points the gradients are the same in both processes and exactly the mean of each process's own. With `DiffusionModule` the losses, gradients and weights are also the composed module's.
- LoRA on `attn_qkv` and `attn_out` (SEDD, UDLM) and on `attn.qkv` and `attn.proj` (ELF): training through both entry points, and saved adapters read back (against the plain model's predictions before the save). On the networks of SEDD and UDLM alone, with an adapter on the token table too: predictions, gradients and one SGD step; and after merging, the model saved and read back gives the adapted model's logits within an empirical threshold (16 float32 `eps` times the largest logit; the adapters' own effect is checked to be more than ten times that).
- Evaluation: the score-entropy bound (SEDD, also in the layout of `sedd-noeos-owt`, UDLM, Duo), the discrete-time bound (UDLM, Duo, and D3PM on both processes over DLMKit's Transformer), and for all of these, the embedding model and ELF the held-out loss, a user's loss task and unconditional generation; prompted generation under absorbing diffusion.
- `device_map` on the CPU, with a block on the disk, and a sampler without `device=` while the first parameter is offloaded; and sharded saves read back with nothing missing, unexpected or mismatched (SEDD in both layouts, UDLM, Duo, the embedding model, ELF). ELF's encoder stayed in memory in the maps with places; with an encoder referenced in a local directory, the maps with the CPU only and with a block on the disk were compared too: the network, the encoder's states, the unembedding and the loss. The embedding model also with its table on the disk, against the model read whole: predictions, a sample and the loss.
- The lm-evaluation-harness adapter: the generated texts and the metrics of one small SEDD on absorbing diffusion. Its likelihood bound needs the log-probabilities of masked diffusion: the refusal when the adapter is built, with the composed model's message, for SEDD, UDLM and Duo.

### At the lower bounds of the dependencies

`scripts/check_wheel.sh --lowest --tests` passed at commit `54f9b00` on the CPU with torch 2.7.0 and transformers 5.24.0: 4554 tests, none skipped. It runs, for every family, the tests of `tests/plain` and the evaluation, training, LoRA, `device_map` and lm-evaluation-harness tests (`test_plain_*.py`), the examples of this page and of the guide, and the tests on small models of the tool that compares FLUNG 8B and Nemotron-Labs-Sigma with the publishers' code (`tests/models/ports/test_plain_8b_validation.py`). Not run there: within those files, the 196 comparisons with outputs recorded in one environment (those with the baseline, for every family, and those with the outputs of the publishers' code for FLUNG 8B and Nemotron-Labs-Sigma); the torchao tests; the tests on the published files, and those of the `plain_gate*.py` harnesses. The comparisons with the composed model in the same process, and with the golden outputs by their tolerance, are run. The versions, the complete list and the reasons are in [Development](../development.md#the-wheel).

### `DiffusionTrainer` under mixed precision

In runs recorded by the maintainers (not part of the test suite), `DiffusionTrainer` on a plain model was compared with the composed model's `Trainer` on the same weights: tiny random models, three optimizer steps with AdamW, no gradient clipping, no dropout, `StepSeedCallback` and deterministic algorithms. Compared: the loss of every step, every gradient at `on_pre_optimizer_step` (with transformers 5.26.0 and accelerate 1.16.0, `Trainer` computes the gradient norm before that callback, which unscales `fp16` gradients, so they were compared unscaled), the final parameter values and the loss of `evaluate`, each for exact numerical equality (`torch.equal` after conversion to float64, which does not distinguish signed zeros). Nine configurations gave exactly the composed model's values on the CPU with `bf16`, and on one NVIDIA RTX 6000 Ada Generation GPU with `bf16` and with `fp16` and gradient scaling (recorded after every step on both paths: the scale stayed 65536 and Accelerate's `optimizer_step_was_skipped` was false, so no step was skipped): DLMKit's Transformer with MDLM, SEDD (absorbing and uniform), UDLM and DUO; `LLaDAModelLM` with `llada_method`; DDiT with MDLM and with BD3LM (block size 4), without and with the autoregressive term. In every run, on both paths and at every step, every gradient tensor had non-zero entries and all were finite, the loss changed from step to step, and every parameter's value changed over the three steps, so the equal gradients are not all-zero ones. Three of them (the Transformer with MDLM, LLaDA, and BD3LM with the autoregressive term) and the objective below were also run on the CPU with `bf16` with transformers 5.24.0 (the declared lower bound), accelerate 1.7.0 (the lower bound declared at the time; it is 1.15.0 now) and torch 2.15.0: the three were exactly equal, and the objective differed by the same rounded amounts. An objective written for the measurement, the MDLM loss plus a z-loss on the raw logits of the same prediction (the raw output used twice at the same positions), differed: no gradient tensor was equal at any of the three steps, and the largest per-step ratio of the largest gradient difference to the largest gradient magnitude was 6.8e-2 on the CPU with `bf16`, 6.7e-3 on the GPU with `bf16` and 1.6e-3 on the GPU with `fp16`. With `unwrap_model(model, keep_fp32_wrapper=False)` called when training begins, every configuration, that objective included, gave exactly the composed model's values; with it, `EvaluationTrainerCallback` refused the model under `bf16` (`ValueError`), on the CPU.

### The published weights

**The published LLaDA-8B-Instruct weights.** The harness `tests/models/ports/plain_gate.py` was run by a maintainer on LLaDA-8B-Instruct at the pinned revision, from the local cache, offline: on one GPU in bfloat16 all 59 comparisons passed, and on the CPU in float32 all 15 passed (a GPU rerun after a fix to the harness's cache lookup also passed all 59). In those runs the plain `LLaDAModelLM` loads with no missing, unexpected or mismatched keys; its logits equal the registered references bitwise; `predict` and `llada_method().loss` equal the composed model's bitwise in the same process; on the GPU the sampler's tokens equal the registered generation references; and the composed entrance reproduces the same references. This is evidence on those finitely many comparisons, one GPU model and those dtypes; it does not prove that every cached file is the pinned revision's, and CI does not run it.

**The published Dream, DiffuCoder and Nemotron-Labs-Diffusion weights.** The harness `tests/models/ports/plain_gate_families.py` was run by a maintainer on Dream-v0-Instruct-7B, Dream-v0-Base-7B, DiffuCoder-7B-cpGRPO and Nemotron-Labs-Diffusion 8B Instruct at their pinned revisions, offline, on the CPU in float32 and on one GPU in bfloat16. Every comparison passed, through the composed model and through the plain one. The composed models and the plain ones meet the registered criteria against the references, bitwise but for one structured call of Nemotron-Labs-Diffusion on the CPU, which has a registered tolerance: logits for the Dream models on both devices and for Nemotron-Labs-Diffusion on the CPU, generation for the Dream models on the GPU and for Nemotron-Labs-Diffusion on both. `predict` and the loss of the plain models equal the composed models' bitwise in the same process, and Nemotron-Labs-Diffusion's trial `generate` returns the publisher's recorded ids and counts. For Nemotron-Labs-Diffusion's generation sets, the registered criteria were applied to new runs. That is not a rerun of the registered comparisons, and the registered fails of the first CPU set and the first GPU confirmation set stand.

**The published DiffusionGemma weights.** The harness `tests/models/ports/plain_gate_diffusion_gemma.py` compared the wrapped model with transformers' own calls and `generate` on the same loaded object, in one process, in bfloat16 on two GPUs: all 255 planned comparisons passed. The run used another split of the layers over the two GPUs than the registered comparison of the port, because runs with that split had stopped with a CUDA error at the largest input. The cause of the error is not established; the conditions under which it was and was not reported are in [the diagnosis](../validation/published-ports.md#the-cuda-error-at-the-largest-input-a-diagnosis). No comparison on the CPU is registered for these weights.

The numbers, the conditions and what these runs do not show, for the paragraphs above on LLaDA, Dream, DiffuCoder, Nemotron-Labs-Diffusion and DiffusionGemma, are in [The plain models on the published weights](../validation/published-ports.md#the-plain-models-on-the-published-weights).

**MDLM and BD3-LM: compared on the CPU in float32.** The tests of `tests/models/ports/test_plain_published_ddit.py` were run locally on copies of `mdlm-owt` and the four BD3-LM checkpoints, and all passed. The files load, save and read back with the same names and bits, the four stored time ranges are read as documented, and the predictions are the composed model's, bit for bit. BD3-LM's logits are those of the publishers' network on twelve recorded inputs. For `mdlm-owt` the recorded reference is DLMKit's earlier implementation, not the publisher's code. The 21 tests that read the published files need the weights and are skipped without them, in CI too; the other two check the SHA-256 check itself on small files and run in CI. The conditions, and what the runs do not show, are in [The plain MDLM and BD3-LM models on the published files](../validation/published-ports.md#the-plain-mdlm-and-bd3-lm-models-on-the-published-files).

**SEDD, UDLM, Duo and ELF: compared on the CPU in float32.** The tests of `tests/models/ports/test_plain_published_score_ddit.py` and `tests/models/ports/test_plain_published_elf.py` were run locally on copies of `sedd-small`, `sedd-noeos-owt`, `udlm-lm1b`, `duo`, `duo-distilled` and ELF-B with T5-small, and all passed. The predictions, a short sample, the loss and the gradients are the composed model's, bit for bit. No publisher's code was run: the only recorded outputs, for the two SEDD files and ELF-B, are those of DLMKit's earlier implementation. The conditions, and what the runs do not show, are in [The plain SEDD, UDLM, Duo and ELF models on the published files](../validation/published-ports.md#the-plain-sedd-udlm-duo-and-elf-models-on-the-published-files).

**FLUNG 8B and Nemotron-Labs-Sigma: compared with the publishers' code on one GPU in bfloat16.** One run compared `FlungModel` and `NemotronLabsSigmaModel`, each bound to its method, with the publishers' code on the published weights of FLUNG 8B and of the Instruct and distilled Nemotron-Labs-Sigma 8B checkpoints. Every item registered for the composed ports passed for the plain models, and so did the items about the loading: `AutoModel` gives the plain class with nothing missing, unexpected or mismatched, the names in the files are those of the model and of the ignored tensors, and the ignored tensors have the registered values in bfloat16. The agreement is on these items, in that run, on that GPU model and with those releases. The counts, the environment, the records and what the run does not show are in [The plain FLUNG 8B and Nemotron-Labs-Sigma 8B models against the publishers' code](../validation/published-ports.md#the-plain-flung-8b-and-nemotron-labs-sigma-8b-models-against-the-publishers-code).

### What was not verified

Nothing below was run, or no agreement was judged.

**Every family**

- Training beyond a few optimizer steps of small random models. With the published weights no optimizer step was made with any plain model: the loss alone was computed for LLaDA, Dream, DiffuCoder and Nemotron-Labs-Diffusion, and one loss with its gradients for SEDD, UDLM, Duo and ELF-B.
- Training on a GPU beyond the mixed-precision runs above; and in those, mixed precision with real-size models, longer training, gradient accumulation, gradient clipping or dropout, with PEFT, under DDP or across several GPUs, on GPUs at the dependency lower bounds, on a GPU without deterministic algorithms, and with other objectives and families than the measured ones. Those runs used DLMKit's own Transformer and DDiT and `LLaDAModelLM`; no other class of this page was trained with `bf16` or `fp16`.
- Training across several GPUs and in other dtypes, and whether a method left on the CPU works with a model on another device.
- `device_map` across several GPUs other than the DiffusionGemma run above, and `device_map="auto"` other than with small MDLM and BD3-LM models on the CPU.
- torchao on models other than Dream and Nemotron-Labs-Diffusion, configurations other than int8 weight-only, saving a quantized model and evaluating one.
- Published weights at the lower bounds of the dependencies.

**LLaDA, Dream and Nemotron-Labs-Diffusion**: gradient checkpointing with `use_reentrant=True`; the published checkpoints not named above, among them the DiffuCoder Base and Instruct models and the other five Nemotron-Labs-Diffusion models.

**DiffusionGemma**: images, and merging adapters into it.

**MDLM and BD3-LM**: a GPU with the two classes; on the published weights, the loss and the gradients, BD3-LM's sampler, and everything else beyond the runs above; the lm-evaluation-harness adapter with BD3-LM, and with MDLM beyond the one small example; merging LoRA adapters into BD3-LM; reading BD3-LM's range of times from an offloaded scalar.

**FLUNG 8B and Nemotron-Labs-Sigma**: on the published weights, everything beyond the run above, among it another GPU model, another dtype or other releases, saving the weights from the plain models and reading them back, the unrounded float32 values of Nemotron-Labs-Sigma's `noise_schedule.increment_values` (other than through the SHA-256 of the whole file), and the Nemotron-Labs-Sigma checkpoints other than those two; the lm-evaluation-harness adapter; merging LoRA adapters into FLUNG 8B, and whether merging into Nemotron-Labs-Sigma gives the adapted model's outputs; sampling from Nemotron-Labs-Sigma dispatched with `preload_module_classes`.

**SEDD, UDLM and Duo**

- An agreement of the plain models with the publishers' code. The [comparison with that code](../models/udlm-and-duo.md#agreement-with-the-publishers-code) for UDLM and Duo was made with the composed models; for SEDD the publishers' source was read and not run, so that the time input and the training times of `sedd_method` are those its publishers used is not verified.
- On the published weights: a GPU, bfloat16, the presets' samplers at their full number of steps, and the likelihood bounds. `louaaron/sedd-medium` was not read.
- Muon; training Duo and `BD3LM` in the layout of `sedd-noeos-owt` through the entry points, and LoRA with them; the lm-evaluation-harness adapter beyond the texts of one small SEDD.

**D3PM**: the training entry points, DDP, resuming, LoRA, `device_map` and sharded saves with its method, and any published weights.

**Gaussian embedding diffusion and FLUNG's flow**: LoRA and Muon; the velocity method under DDP; a GPU; the lm-evaluation-harness adapter; and, for the flow, anything against the publisher's code.

**ELF**

- An agreement with the publisher's code; on the published weights, a GPU and bfloat16. Reading the T5 encoder from the Hub.
- The loss and the sampler in float16, and the sampler in other dtypes than float32; quantized layers.
- Muon; merged adapters other than those on `decode_proj` and `unembedding`; the lm-evaluation-harness adapter.

**A method with weights of its own**: everything beyond the runs above, among it a GPU, other precisions, distributed strategies other than DDP, gradient accumulation and clipping, resuming under DDP, adapters, a parameter shared with the model under DDP, with Muon or in a resumed run, and a component of another kind (a process, a schedule or an objective).
