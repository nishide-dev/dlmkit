# Correspondence with the ecosystem

This page is for readers who know transformers, Diffusers, Lightning or torch and want to know how DLMKit's names and forms relate to theirs.

Status: explanation (nothing new is built)

DLMKit's names and forms are set beside the nearest ones in transformers, Diffusers, Lightning and torch, so that users do not confuse things that work similarly but have different forms, or that have the same name but different meanings. The correspondence was checked against the sources of transformers 5.26, Diffusers 0.43, Lightning 2.6 and torch 2.15.

## Processes, and Diffusers' `add_noise` and `step`

Diffusers' `DDPMScheduler` holds, in one object, adding noise forwards (`add_noise(original_samples, noise, timesteps)`), one reverse step (`step(model_output, timestep, sample)`) and the noise schedule (the configuration's `num_train_timesteps`, `beta_schedule` and so on). Flow matching's `FlowMatchEulerDiscreteScheduler` does the forward direction with `scale_noise`; the text schedulers are described below. What a scheduler holds, and its names and forms, differ per scheduler. DLMKit holds these separately:

- Processes (`dlmkit.processes`): the forward `corrupt(x0, t, generator=...)` and the prior's `sample_prior`. `corrupt` draws the noise itself from the generator passed in, where `add_noise` receives noise that the caller drew, because in absorbing diffusion the noise is not a tensor to add but a draw of whether to hide each token.
- Schedules (`dlmkit.schedules`): components the process holds. The training time distributions and the inference time grids are also here ([Components](index.md#components)).
- The reverse step: samplers and their step forms ([Samplers](samplers.md)). The step form follows in shape the reverse part of Diffusers schedulers (`set_timesteps`, `timesteps`, `step(...).prev_sample`), and holds no forward process.

Diffusers' text schedulers (`BlockRefinementScheduler`, `DiscreteDDIMScheduler`, `EntropyBoundScheduler`) also have `step`. Only `BlockRefinementScheduler` has `add_noise`, and its arguments (the attention mask, the prompt and block lengths, the mask token, the generator) differ from those of the image schedulers.

## Time, and Diffusers' integer timestep

DLMKit's time is continuous, `t ∈ [0, 1]` (`t = 0` is data, `t = 1` is noise), and is a float per row (`[B]`), or per position (`[B, L]`) for the components that declare it ([The shape of a time](attention-structure.md#the-shape-of-a-time)). A network receives it (or the total noise) with the keyword `timestep` ([Calling a network](model.md#calling-a-network)).

The type and the meaning of Diffusers' timestep are decided per scheduler. In the schedulers of the table below, it is an integer index. The flow-matching scheduler (`FlowMatchEulerDiscreteScheduler`) uses continuous `sigmas`, and float `timesteps` that are the `sigmas` multiplied by `num_train_timesteps`.

| Scheduler | timestep | Relation to DLMKit's time |
|---|---|---|
| `DDPMScheduler` | An index into the training grid `0, ..., num_train_timesteps − 1` (default 1000). At inference it goes through the chosen indices in decreasing order | That larger means more noise is the same. It corresponds to continuous time only through the schedule's values on the grid (`alphas_cumprod`) |
| `BlockRefinementScheduler` | The index of the step within the block, decreasing from `num_inference_steps − 1` to 0 | Does not represent time |
| `DiscreteDDIMScheduler` | An index increasing from 0 to `num_inference_steps − 1`. Index `i` is read as `alpha = i/n` (a linear schedule) | In DLMKit's direction, `t = 1 − i/n` |
| `EntropyBoundScheduler` | An index increasing from 0 to `num_inference_steps − 1` | Has no schedule of times |

The `timesteps` of DLMKit's step forms are DLMKit's times themselves (float `t`, in decreasing order). How the time is decided when a DLMKit model is driven by a Diffusers scheduler is described in ["The Diffusers bridge"](integrations.md#the-diffusers-bridge-extra-diffusers).

## Parameterizations and `prediction_type`

Many of Diffusers' continuous schedulers (the one checked in this section is `DDPMScheduler`) choose the meaning of the network's output with the configuration's `prediction_type` (`"epsilon"`, `"sample"`, `"v_prediction"`), and convert it to `x_0` inside `step` (`FlowMatchEulerDiscreteScheduler` has no such setting and reads the output as a velocity).

In DLMKit this is the component called the parameterization, on the model's side, not the scheduler's (`model.predict` applies it to the network's output). Samplers and objectives read only the prediction fields that the parameterization filled, so the same sampler can drive models with different parameterizations.

| DLMKit parameterization (fields it fills) | `prediction_type` | Notes |
|---|---|---|
| `X0Parameterization` (`x0`) | `"sample"` | The output is `x_0` as it is |
| `VelocityParameterization` (`x0`) | A constant multiple of `"v_prediction"` | The output is the velocity `u = dx_t/dt`. For variance-preserving schedules, a constant multiple of Salimans and Ho's v (`u = D v`; `D = π/2` for the cosine schedule). For linear schedules, the velocity of rectified flow and flow matching with its sign changed (because the direction of time is opposite) |
| (none) | `"epsilon"` | There is no parameterization that predicts the noise yet |
| `SUBSParameterization` (`log_probs`), `SoftmaxParameterization` (`log_probs` and `logits`) | (none) | Diffusers' text schedulers take raw logits as `model_output` of `step`, and have no choice of parameterization |
| `LogScoreParameterization` (`log_score`) | (none) | SEDD's score |
| `PlugInParameterization` (`log_probs`, `log_score` and `logits`) | (none) | UDLM's and Duo's reading of the output under uniform diffusion: `log_probs` is the softmax reweighted by the marginal at `x_t` (`p^B`), not the softmax itself ([discrete diffusion, 3.7](../discrete-diffusion.md#37-the-plug-in-reading-of-udlm-and-duo)) |

## Objectives, and transformers' `loss/`

transformers' `transformers.loss` is a collection of stateless functions that compute a loss from a model's output and labels (`ForCausalLMLoss(logits, labels, vocab_size, ...)`, `ForMaskedLMLoss` and others). By default the function is chosen from the name of the model's class (`"ForCausalLM"` for `...ForCausalLM`; `PreTrainedModel.loss_type`), and a model can override (assign) `loss_function` to use another function. The functions do not call the model; they only receive the output after the model has computed it in `forward`.

DLMKit's objectives (`dlmkit.objectives`) have a different role:

- They are components with settings (the time distribution, the weighting and so on), written to a configuration by registered name and arguments, and swapped in one line with `method.swap(objective=...)`, which returns a new method.
- They call the model themselves to compute the loss: they draw times, add noise with the process (both from the generator passed in), predict with `model.predict`, and return the loss (["What an objective requires of the model"](model.md#what-an-objective-requires-of-the-model)). They do so because in diffusion training what decides the loss is not only the computation after the output, but which inputs, corrupted how and at which times, are shown to the model, and because some methods, like ELF, predict several times for one loss.

So DLMKit's losses are neither registered as `transformers.loss` functions nor swapped in through `loss_function`. A model's `forward` returns the network's output and no loss; `method.loss(model, batch)` calls the objective ([Prediction and loss](model.md#prediction-and-loss)).

## Names for lengths and prompts

| DLMKit (`sampler.sample`) | Meaning | Nearest names |
|---|---|---|
| `seq_len` | The length of the whole canvas (including the prompt). With a prefix prompt `[B, P]`, the number of positions to generate is `seq_len − P` | `max_length` of transformers' `generate` (the whole). The names that count the number to generate are `max_new_tokens` of `generate` and of Dream's `diffusion_generate`, `gen_length` of LLaDA's `generate` and of Diffusers' `LLaDA2Pipeline`, and `max_gen_toks` of lm-evaluation-harness |
| `prompt_ids` | The tokens to fix. A prefix (`[B, P]`), or the whole canvas together with `prompt_mask` (`[B, L]`) | `input_ids` of transformers' `generate` and of `LLaDA2Pipeline`, `prompt` of LLaDA's `generate`, `inputs` of Dream's `diffusion_generate`. All are prefix prompts; none has a form that fixes positions anywhere on the canvas |
| `attention_mask` | The mark of the prompt's padding (left padding) | The same name, with the same meaning (what a tokenizer returns) |

For `max_new_tokens` of `n`, use `seq_len = P + n`. The length is the whole length rather than the number to generate, so that infilling with fixed positions (Sudoku and others) and prefix prompts share the same canvas form.

## The registration format, `_class_name` and `_target_`

The configuration of a DLMKit component is `{"type": "<registered name>", **arguments}`, and it can be nested at any depth (["Registry"](registry.md)). `from_config` builds the class that the registered name points to. There are two similar mechanisms.

- Diffusers' `ConfigMixin` writes the class name `_class_name` in the configuration's JSON. The class that is built is chosen by the caller (`SomeScheduler.from_config(config)` builds a `SomeScheduler` even if `_class_name` is another class; this is used to exchange schedulers), and in a pipeline, `model_index.json` points to the components by library and class name. No other component is nested inside a configuration.
- Hydra's `_target_` is the import path of the callable, which `hydra.utils.instantiate` imports and calls.

DLMKit uses registered names for `type` to limit what can be built from a saved configuration to registered classes (a configuration file cannot point to an arbitrary import path). Built-in names are reserved, and user components can be read after the module that registers them has been imported.

Registered names exist per kind of component, and the kind is decided by where the configuration is read (an argument's annotation, or the class whose `from_config` is called), so the JSON does not state the kind. Just as Diffusers' `SomeScheduler.from_config(config)` builds with the caller's class, `Sampler.from_config(config)` looks the name up within the caller's kind.

## Why components are `nn.Module`s

Processes, schedules, parameterizations and objectives are `torch.nn.Module`s (the training time distributions, the inference time grids, the samplers and the step forms are not). A method (`DiffusionMethod`) is a module with the process, the parameterization and the objective as direct children, and a bound method (`method.bind(model)`) is a module that holds the model and the method. So `to(...)`, `train()` and `eval()` of the bound method (including the samplers' `sampling_mode`), and hooks (parameterizations and objectives are called through `nn.Module.__call__`), reach the components too. A user component can hold parameters and buffers (a learnable schedule, for example), which are in the state dict of the method. They are not in the model's: `model.save_pretrained` does not save them, and moving the model alone does not move them. The built-in components hold none, so the state dict of a method made of them is empty ([Models and methods](methods.md)). Diffusers schedulers (`SchedulerMixin` and `ConfigMixin`) and transformers' loss functions are not `nn.Module`s.

## Training utilities and their namesakes in Lightning and torch

| DLMKit | Nearest | Differences |
|---|---|---|
| `EMACallback(decay=0.9999)` (`dlmkit.training`, a Lightning `Callback`) | Lightning's `EMAWeightAveraging(decay=0.999)` (`lightning.pytorch.callbacks`; built on torch's `AveragedModel`) | `EMAWeightAveraging` holds a copy of the model in the model's dtype (averaging the buffers too, by default), puts the average in only during validation, and copies the average into the model at the end of training. `EMACallback` holds only the average of the parameters, in float32 (float64 for float64 values) (the buffers are only copied), puts the average in only during validation, `test` and `predict`, and restores the training weights. To save with the averaged weights, use `ema_weights` ([Training and integrations](data-and-training.md#training-and-integrations)). It holds float32 because in bf16, with `decay` 0.9999, the updates vanish in rounding |
| `Muon` (`dlmkit.training`) and `muon_param_groups` | torch's `torch.optim.Muon` | `torch.optim.Muon` accepts only 2-dimensional parameters (`ValueError` for others) and has decoupled weight decay (default 0.1). DLMKit's `Muon` applies, in one optimiser, Muon to matrices and Nesterov Adam to the other parameters (`"rule"` per group). It has no weight decay, and optionally clips the global gradient norm inside the optimiser (`max_grad_norm`) |
| `max_grad_norm` (an argument of `Muon` and of `DiffusionModule(optimizer="muon")`) | transformers' `TrainingArguments.max_grad_norm` (default 1.0) | With `TrainingArguments.max_grad_norm`, `Trainer` clips the gradients in training with any optimiser of `Trainer`. DLMKit's `max_grad_norm` takes effect only with Muon, and clips inside the optimiser step without changing the gradients (`param.grad`). When using AdamW with the Lightning module, clip with `gradient_clip_val` of Lightning's `Trainer` (combining Muon with `gradient_clip_val` is rejected). When training with `DiffusionTrainer`, `TrainingArguments.max_grad_norm` works as it is |

## One generator

Samplers, step forms and the evaluation's `evaluate` take only one `torch.Generator`, and draw every random number from it in order. DLMKit does not accept a list of generators (`TypeError`), unlike Diffusers' image pipelines (`DDPMPipeline` and others), which also accept a list of generators, one for each sample of the batch; Diffusers' `LLaDA2Pipeline` also takes only one generator.

Since everything is drawn from one sequence, the results depend on how the batch is formed (the same row gets different random numbers if it is drawn in another batch). The samplers that reproduce the generation routines of published models give the same tokens by drawing from one sequence in the same order as the routine ([Generation](../models/llada-and-dream.md#generation)).

## "Time sampler" and "sampler"

- Sampler (`Sampler` of `dlmkit.samplers`): the loop that generates from a trained model. It is outside the model ([Samplers](samplers.md)).
- Time distribution (time sampler, `TimeSampler` of `dlmkit.schedules`): in training, the distribution from which the objective draws the times for the loss (`uniform`, `logit_normal`, `logit_normal_mixture`, `discrete`). It is the objective's argument `time_sampler`, and has nothing to do with generation. The inference time grid is `TimeGrid`, the sampler's argument `time_grid`.
- What corresponds to Diffusers' "scheduler" is DLMKit's step form (`StepScheduler`). DLMKit does not use "scheduler" in the sense of a noise schedule (`*Schedule` of `dlmkit.schedules`).

## The arguments of the LLaDA and Dream samplers

The tables below give the correspondence between the arguments of `LLaDASampler` and `DreamSampler` ([Generation](../models/llada-and-dream.md#generation)) and those of the publishers' generation routines. The names were checked in the publishers' code (`generate` of `generate.py` in LLaDA's GitHub, `diffusion_generate` of `generation_utils.py` in Dream's weight repository). DLMKit's names follow the other samplers (`num_steps` for the number of steps, names without abbreviations).

| `LLaDASampler` | LLaDA's `generate` | Notes |
|---|---|---|
| `num_steps` (default 128) | `steps` (128) | |
| `block_length` (default `None`: all the positions to generate as one block) | `block_length` (128; the same as the default of `gen_length`, so one block by default) | |
| `temperature` | `temperature` | |
| `remasking` | `remasking` | The same values (`"low_confidence"`, `"random"`) |
| `cfg_scale` | `cfg_scale` | |
| `seq_len` − prompt length | `gen_length` | ["Names for lengths and prompts"](#names-for-lengths-and-prompts) above |
| `prompt_ids`, `attention_mask` | `prompt`, `attention_mask` | |
| The process's `mask_token_id` (the model's configuration) | `mask_id` | Not a sampler argument |

| `DreamSampler` | Dream's `diffusion_generate` | Notes |
|---|---|---|
| `num_steps` (default 512) | `steps` (512) | |
| `eps` | `eps` | |
| `algorithm` | `alg` | The same values (`"origin"`, `"maskgit_plus"`, `"topk_margin"`, `"entropy"`) |
| `algorithm_temperature` | `alg_temp` | |
| `temperature`, `top_p`, `top_k` | `temperature`, `top_p`, `top_k` | The defaults are the values the routine actually uses ([Generation](../models/llada-and-dream.md#generation)) |
| `seq_len` − prompt length | `max_new_tokens` (or `max_length` − prompt length) | |
| `prompt_ids`, `attention_mask` | `inputs`, `attention_mask` | |
| The process's `mask_token_id` (the model's configuration) | `mask_token_id` of the generation configuration | Not a sampler argument |
