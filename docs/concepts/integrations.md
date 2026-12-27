# Integrations

This page describes the two optional integrations: the bridge to Diffusers' text pipelines and schedulers, and the exit to lm-evaluation-harness. It is for readers who want to use a DLMKit model from either tool.

## The Diffusers bridge (extra `diffusers`)

`dlmkit.integrations.diffusers` was checked with Diffusers 0.43.0 (the first version with text pipelines and schedulers, and the current latest). The lower bound in `pyproject.toml` is also 0.43.0. Diffusers is not a foundation: neither `import dlmkit` nor the built-in samplers import Diffusers, and this package imports it when a name is used.

Text diffusion in Diffusers is young, and what a pipeline requires of a scheduler and a network is an unwritten contract per pipeline (`LLaDA2Pipeline` passes 11 keyword arguments to `step` and calls two helper methods; `DiffusionGemmaPipeline` chooses the arguments it passes with `inspect.signature`). Diffusers' proposal to align these on a common convention (PR #14741: times as decreasing floats in `(0, 1]`, outputs of a common type, control of the loop in the pipeline) is still open, and if it is merged the contract changes. DLMKit neither fixes the upstream contract on its own side nor adds tricks that work around upstream bugs.

| Name | What it does | Limits |
|---|---|---|
| `DLMKitScheduler(scheduler, block_length=32, num_inference_steps=32)` | Turns a DLMKit step form (any `StepScheduler` object: a built-in `sampler.scheduler(model)`, where `model` is a bound method, or a class a researcher wrote) into a Diffusers scheduler with `SchedulerMixin` and `ConfigMixin`. An unmodified `LLaDA2Pipeline` accepts it | Absorbing diffusion only. The sampling is decided by the step form's settings. The pipeline's sampling and editing options (`temperature`, `top_p`, `top_k`, `sampling_method`, `threshold`, `editing_threshold`, `minimal_topk`, `max_post_steps`) are accepted and do nothing at their default values, and other values are rejected with a `ValueError` that names them. Stopping at EOS is rejected (pass `eos_early_stop=False` when there is an EOS token), and so is a step form with DLMKit's end-of-sequence rule (`eos_token_id` not `None`), with `ValueError` when the scheduler is built: the pipeline owns the loop and would not read where rows end. What the pipeline cannot reproduce ("Inside `LLaDA2Pipeline`" below) is rejected |
| `DiffusersSchedulerSampler(scheduler, num_inference_steps, step_options=None)` | A DLMKit sampler that owns its loop. It drives Diffusers' built-in text schedulers with a DLMKit model: `BlockRefinementScheduler` (absorbing diffusion; the mask mode), and `DiscreteDDIMScheduler` and `EntropyBoundScheduler` (uniform diffusion). Other arguments of `step` are passed with `step_options` | Prompts, the corrector of `DiscreteDDIMScheduler` (`step_correct` needs the output of calling the model again; a scheduler with `corrector_steps` set is rejected with `ValueError` at construction), the uniform mode of `BlockRefinementScheduler`, and other schedulers are not handled. The whole canvas is run as one block. It is not a registered component, so evaluation records keep its class name, with `config` null and `unavailable` `"ComponentConfigError"` |
| `PipelineModel(model, prediction="log_probs")` | Gives a bound method the form in which `LLaDA2Pipeline` calls a network, `model(input_ids, attention_mask=..., position_ids=...).logits` (it also has the `device` the pipeline reads). `logits` is the prediction field `prediction` of `model.predict` (the field the step form uses; `"logits"` for the step forms of LLaDA and Dream) | Rejects with `IncompatibleComponentsError` networks that read the time (those whose `reads_time` is not False: the time-conditioned DDiT (SEDD), DLMKit's Transformer, ELF), processes that are not absorbing, models with a representation, and parameterizations that do not produce `prediction`. Accepts only `position_ids` of `0, ..., L − 1` |

**Combinations that make sense.** What can be run inside the pipeline is an absorbing-diffusion model with a network that does not read the time: LLaDA, Dream, and MDLM (a DDiT without time conditioning). `DiffusionGemmaPipeline` calls the internals of its own encoder and decoder directly and starts from uniformly random tokens, so a DLMKit model does not fit in it, and it is not covered. Diffusers has no Gaussian or ELF text pipelines.

**Time.** Diffusers' text pipelines pass no time to the network. `PipelineModel` sets the state's time to the time at which the model's schedule gives the masked fraction of the window's valid positions, but the models it accepts do not read it. In the opposite direction, in `DiffusersSchedulerSampler`, the Diffusers scheduler does not know the model's time, so the sampler chooses it. For `BlockRefinementScheduler`, it is the time corresponding to the state's masked fraction (as in confidence unmasking). For `DiscreteDDIMScheduler`, it is the time at which the model's schedule reaches the `alpha = i/n` the scheduler fixes (`time_at_masked_fraction(1 − i/n)`; the two schedules agree only through this inverse function, and the scheduler's posterior is the one of its own linear schedule). For `EntropyBoundScheduler`, which has no schedule, the same time is used (this sampler's choice). `BlockRefinementScheduler` can commit more tokens than scheduled because of its threshold, so the loop stops when no masks remain, and `nfe` can be smaller than the number of steps. As in `LLaDA2Pipeline`, the scheduler's tokens are written only at the positions of `transfer_index` or `editing_transfer_index`.

**Inside `LLaDA2Pipeline`.** For each block, the pipeline calls the network with the prefix so far, calls `step(timestep=<index from 0 within the block>, ...)` with that block's tokens, and writes `prev_sample` only at the positions of `transfer_index`. The number of steps is decided by the pipeline: Diffusers 0.43's `LLaDA2Pipeline` passes `min(num_inference_steps, gen_length // minimal_topk)` to `set_timesteps` before calling the scheduler (`minimal_topk` is accepted only at its default of 1, so when `num_inference_steps` is larger than `gen_length`, a block has `gen_length` steps). At the first step of a block, `DLMKitScheduler` calls the step form's `set_timesteps` with that number and with the same options as the generic loop (`generator`, `num_positions` set to the number of positions of the block that are not prompt, and `fixed_positions` set to the block's prompt positions). A step form whose resulting number of `timesteps` differs from it (one that keeps its own number of steps) is rejected with `ValueError`. After that, `step` is called with the step form's time `timesteps[i]`, and the positions that changed become `transfer_index`. If the step form's `mask_token_id` differs from the pipeline's, `ValueError` is raised. The block ends when the step form's steps are used up or when no masks remain (the pipeline counts the masks before the call, so in a block whose masks ran out early, it calls the network once more).

**What the pipeline cannot reproduce is rejected.** The pipeline calls the network with the block's tokens only (without a time), and writes the result of `step` as final. So `DLMKitScheduler` rejects the following with `ValueError`.

- The state that `model_state` returns differs from what the network saw: the batch's shape differs (LLaDA's classifier-free guidance calls with a doubled batch), the token values differ, or the state is not a plain `DiffusionState`, or has an attention mask or other inputs (ELF's inputs and so on). `model_state` is called in the same order as in the generic loop, and is used for what it prepares (LLaDA's step form learns the fixed positions there); the returned state is only compared.
- `step` changes a position that is not a mask (a prompt token, or a token revealed earlier). Only changing a masked position that is not prompt (revealing it) is allowed. The generic loop silently restores a changed prompt, but inside the pipeline editing cannot be told apart from revealing, so it is rejected. Step forms that put committed tokens back (remasking) also fall here. Every built-in absorbing-diffusion step form changes only masked positions.

**Agreement.** When one block covers the prompt and the positions to generate (`block_length` = prompt length + `gen_length`), the pipeline calls the network on the whole canvas at every step. Then, for a network that does not read the time, the pipeline's tokens are bit for bit the same as the tokens that the generic loop `StepSampler` produces with the same step form, generator and prompt. This is checked in tests on small random models on the CPU (nothing downloaded), with a scheduler written in the test over three seeds and with the built-in step forms ([Validation](../validation/training.md#the-diffusers-bridge)).

**Saving.** The configuration of `DLMKitScheduler` is only `block_length` and `num_inference_steps`; the step form cannot be made JSON, so it is not saved. A pipeline that contains it cannot be read back after `save_pretrained` (build it again).

DLMKit's step form as the scheduler of an unmodified `LLaDA2Pipeline`, on a small MDLM model with random weights:

```python extra=diffusers
import torch
from diffusers.pipelines.llada2.pipeline_llada2 import LLaDA2Pipeline

from dlmkit.integrations.diffusers import DLMKitScheduler, PipelineModel
from dlmkit.methods import mdlm_method
from dlmkit.models import MDLM, MDLMConfig
from dlmkit.samplers import MaskedAncestralSampler
from dlmkit.schedules import LinearTimeGrid

# MDLM's network ignores the time, which Diffusers' text pipelines never pass.
network = MDLM(
    MDLMConfig(vocab_size=64, hidden_dim=32, n_blocks=2, n_heads=2, cond_dim=16)
).eval()
model = mdlm_method(mask_token_id=63).bind(network)
sampler = MaskedAncestralSampler(LinearTimeGrid(8))

# DLMKit's step form as the scheduler of an unmodified LLaDA2Pipeline, and the
# model in the call the pipeline makes of its network.
pipe = LLaDA2Pipeline(
    model=PipelineModel(model), scheduler=DLMKitScheduler(sampler.scheduler(model))
)
pipe.set_progress_bar_config(disable=True)
prompt = torch.tensor([[1, 2, 3, 4]])
out = pipe(
    input_ids=prompt,
    gen_length=12,
    block_length=16,  # one block over the prompt and the generated positions
    num_inference_steps=8,
    mask_token_id=63,
    output_type="seq",
    generator=torch.Generator().manual_seed(0),
)

# With one block, the pipeline gives the tokens of DLMKit's own sampler.
own = sampler.sample(
    model, prompt_ids=prompt, seq_len=16, generator=torch.Generator().manual_seed(0)
)
assert torch.equal(out.sequences, own.tokens[:, 4:])
```

**Limitations remaining upstream (0.43.0).**

- CPU generators and GPU pipelines: Diffusers' discrete pipelines and schedulers pass the generator as it is to `torch.multinomial` and the like, and draw on the state's device, so PyTorch rejects running a CUDA or MPS pipeline with a CPU generator (Diffusers issue #15285; the PR that fixes it is still open). This is the same as DLMKit's rule (the generator belongs to the sampling device; [Samplers](samplers.md)), so the bridge does not intervene. Create the generator on the pipeline's device. Not checked on a GPU.
- `DiffusionGemmaPipeline` fails with 0.43.0 and transformers 5.26 even with its built-in schedulers (the keyword `past_key_values`; fixed on Diffusers' `main`). The bridge does not use this pipeline.
- If the contract changes as in PR #14741 (the arguments of `step`, moving helper methods such as `check_eos_finished` to the pipeline, the time grid `1 − i/n`), `DLMKitScheduler` will need rewriting. DLMKit's step forms keep their index by counting the calls of `step` and do not look it up from the time's value, so they are not affected by the 1 ulp difference between the grids ([Samplers](samplers.md)).

## The lm-evaluation-harness exit (extra `lm-eval`)

`dlmkit.integrations.lm_eval.HarnessLM` implements the model interface (`lm_eval.api.model.LM`) of lm-evaluation-harness (`lm-eval` on PyPI, MIT), so that the harness can evaluate a model bound to its method on its tasks. It was checked with lm-eval 0.4.13 (the current latest; the lower bound in `pyproject.toml`). DLMKit's evaluation uses its own task type ([Evaluation](evaluation/index.md)); this is only an exit to general LLM benchmarks. The task type is not made to follow the harness.

```text
lm_eval.simple_evaluate(model=HarnessLM(model, tokenizer, sampler=..., seed=0,
    max_gen_toks=256, batch_size=1, likelihood_time_samples=None, likelihood_replicates=1,
    ignored_generation_kwargs=()), tasks=[...])
```

It is not registered for `--model` on the harness's command line (pass it from Python). Chat templates (`apply_chat_template`) are not implemented.

An example on LLaDA-8B-Base (downloads about 16 GB in bf16 and needs a GPU):

```python downloads
import lm_eval
import torch
from transformers import AutoModel, PreTrainedTokenizerFast

import dlmkit.models  # registers the networks with AutoModel
from dlmkit.integrations.lm_eval import HarnessLM
from dlmkit.methods import llada_method
from dlmkit.samplers import LLaDASampler

# LLaDA-8B-Base at its pinned revision, whose outputs were validated.
checkpoint = "GSAI-ML/LLaDA-8B-Base"
revision = "0f2787f2d87eac5eed8a087d5ecd24277e6255b2"
network = AutoModel.from_pretrained(
    checkpoint, revision=revision, dtype=torch.bfloat16
).to("cuda")
model = llada_method().bind(network)
tokenizer = PreTrainedTokenizerFast.from_pretrained(checkpoint, revision=revision)

# An exit to lm-evaluation-harness's benchmarks: generation with an explicit
# sampler and seed; log-likelihoods are Monte Carlo estimates of a lower bound
# (the masked-diffusion ELBO), not exact. The settings are recorded in
# results["config"]["dlmkit"].
lm = HarnessLM(
    model,
    tokenizer,
    sampler=LLaDASampler(num_steps=64),
    seed=0,
    max_gen_toks=64,
    likelihood_time_samples=128,
)
results = lm_eval.simple_evaluate(model=lm, tasks=["arc_easy"])
print(results["results"]["arc_easy"], results["config"]["dlmkit"]["likelihood"])
```

| Request | How it is answered |
|---|---|
| `generate_until` | The context is tokenised into a prefix prompt, and the sampler generates the `max_gen_toks` positions after it (the request's value, or the default if it has none). The generated positions are decoded with `skip_special_tokens=True` and cut at the first occurrence of the request's `until` strings. With a sampler whose rows end at different lengths (`SamplerOutput.lengths`, [Variable-length output](samplers.md#variable-length-output)), only the generated positions before each row's end are decoded. The contexts of a batch are left-padded, with the padding marked by `attention_mask` (only samplers that accept prompts and padding can be used; a sampler that takes no padding, such as `BlockDiffusionSampler`, serves a batch only when its contexts encode to the same number of tokens, for example with `batch_size=1`, and otherwise raises `IncompatibleComponentsError`). Generation arguments other than `until` and `max_gen_toks` (`do_sample`, `temperature` and others) are rejected with `ValueError` unless their names are listed in `ignored_generation_kwargs`. How to generate is decided by the sampler's settings |
| `loglikelihood` | Only when `likelihood_time_samples` (`K`; the estimator's `num_time_samples`) is passed. The continuation's log-likelihood is estimated by the absorbing-diffusion bound with its sign changed (`masked_diffusion_nelbo`, with the context positions kept clean). This is a Monte Carlo estimate of a lower bound on the log-likelihood, not the log-likelihood itself. Trailing whitespace of the context is moved to the continuation. The greedy flag is not computed; it is always returned as False |
| `loglikelihood_rolling` | Estimates the same lower bound for the whole text, without context and without prefix tokens. Texts longer than the model's maximum length are rejected (rolling windows are not handled) |

Without `likelihood_time_samples`, likelihood requests raise a `ValueError` that states the reason. With it, `check_masked_bound(model)` checks the bound's assumptions at construction (models that do not satisfy them, for example SEDD, which predicts a score, are rejected; MDLM with `mdlm_method`, with `α(1) = ε = 10⁻³`, is accepted and bounded under the forward process conditioned on the all-mask end). If the context, together with the positions to generate or score, does not fit within the model's maximum length (the network's `max_position_embeddings`), it is cut from the left, and the number cut is counted.

**Randomness and records.** Each call of a request method draws from a new generator made from `seed` on the sampling device. The requests are processed `batch_size` at a time in the order the harness passes them (for generation, those with the same `max_gen_toks` together), so the results depend on the seed, the batch size and that order. `get_model_info()` writes, under `results["config"]["dlmkit"]` of the harness's results, the model's identification (the same as in the records of [Running and records](evaluation/index.md#running-and-records)), the sampler's configuration, the seed, the device, the batch size, `max_gen_toks`, the maximum length, `add_special_tokens`, the decoding, the settings of the likelihood estimator (`K`, `R`, the estimator's name, the fact that the greedy flag is not computed), the ignored generation arguments, the numbers of requests and of NFE, the number of contexts cut, and the versions of Python, DLMKit, torch, transformers and lm-eval. The harness's own seeds (`random_seed` and others) and the task settings are written in the same place by the harness.

**What can and cannot be compared with the results of autoregressive models.**

- The scores of generation tasks (`generate_until`) can be put side by side with the values of autoregressive models for the same task, context and scoring. But the generation conditions differ. A diffusion model generates the whole canvas of `max_gen_toks` positions and then cuts at the stop string, so the length budget also affects the tokens before the stop string (for an autoregressive model it does not). The sampler, the number of steps, the NFE and the seed are part of the result's conditions and remain in the record. The harness's generation arguments (temperature and others) have no effect.
- The values of tasks based on log-likelihoods (`multiple_choice`, `loglikelihood`, `loglikelihood_rolling`) are not exact log-likelihoods but Monte Carlo estimates of a lower bound on them. Multiple-choice accuracy is a comparison of the estimates of the lower bound per choice, and the variance of the estimator (which depends on `K` and `R`; the heavy tail in ["Likelihood bound"](evaluation/likelihood-bound.md)) can change the choice. The values of perplexity tasks are estimates of an upper bound. Do not compare them as being on the same scale as the exact values of autoregressive models. When comparing with the harness values of other diffusion language models too, check that the estimator and its settings (`K`, `R`, how the times are drawn) are the same.
- Metrics that use the greedy flag (`acc` of `loglikelihood` tasks such as LAMBADA) are meaningless (always 0).
- `loglikelihood_rolling` does not condition on BOS (the harness's autoregressive models score after BOS or EOS). Long texts are not split into windows.

The context and the continuation of `loglikelihood` are encoded the way the harness does it for its own models (`TemplateLM._encode_pair`): the trailing whitespace of the context is moved to the continuation, the joined text is encoded, and the tokens after as many tokens as the context alone encodes to become the continuation's tokens. What the model sees is the tokens of the context alone followed by the continuation's tokens. When the tokenizer merges across the boundary, this is not exactly the same as the tokenisation of the joined text (the same holds in the harness). When no token remains for the continuation, it is rejected with `ValueError`. If the context is empty, only the continuation is encoded, without special tokens, and no prefix token is placed (the harness places BOS or EOS).

**The harness's response cache cannot be used.** The responses depend on the seed, on the order of the requests and how batches are formed, and on the sampler's settings, but the key of the harness's cache (`simple_evaluate(use_cache=...)`) is only the request's arguments. A cached response may have been produced under other conditions, so `HarnessLM` rejects being given a hook with the cache attached, with `ValueError`.

Tests on a small random LLaDA and a tokenizer built in the test check that each request method agrees, on the tested requests, with passing them directly to the sampler or the bound function it uses, with a generator of the same seed ([Validation](../validation/training.md#the-lm-evaluation-harness-exit)).
