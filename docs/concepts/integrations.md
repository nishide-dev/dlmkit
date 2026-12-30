# Integrations

This page describes the optional integration with an external tool: the exit to lm-evaluation-harness. It is for readers who want to evaluate a DLMKit model with it.

## The lm-evaluation-harness exit (extra `lm-eval`)

`dlmkit.integrations.lm_eval.HarnessLM` implements the model interface (`lm_eval.api.model.LM`) of lm-evaluation-harness (`lm-eval` on PyPI, MIT), so that the harness can evaluate a model with its method on its tasks. It was checked with lm-eval 0.4.13 (the current latest; the lower bound in `pyproject.toml`). DLMKit's evaluation uses its own task type ([Evaluation](evaluation/index.md)); this is only an exit to general LLM benchmarks. The task type is not made to follow the harness.

```text
lm_eval.simple_evaluate(model=HarnessLM(model, tokenizer, method=..., sampler=..., seed=0,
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
model = AutoModel.from_pretrained(
    checkpoint, revision=revision, dtype=torch.bfloat16
).to("cuda")
tokenizer = PreTrainedTokenizerFast.from_pretrained(checkpoint, revision=revision)

# An exit to lm-evaluation-harness's benchmarks: generation with an explicit
# sampler and seed; log-likelihoods are Monte Carlo estimates of a lower bound
# (the masked-diffusion ELBO), not exact. The settings are recorded in
# results["config"]["dlmkit"].
lm = HarnessLM(
    model,
    tokenizer,
    method=llada_method(),
    sampler=LLaDASampler(num_steps=64),
    seed=0,
    max_gen_toks=64,
    likelihood_time_samples=128,
)
results = lm_eval.simple_evaluate(model=lm, tasks=["arc_easy"])
print(results["results"]["arc_easy"], results["config"]["dlmkit"]["likelihood"])
```

The adapter checks that the model fits `method` once, when it is built. `method` may be left out only when the model's class declares a [default](samplers.md#the-defaults-of-a-class), and so may `sampler`. A default sampler is built and checked at the first `generate_until` request, so an adapter for likelihood requests needs none; when there is none, that request raises `TypeError` before the model is called. Of DLMKit's classes, `LLaDAModelLM`, `DreamModel`, `NemotronLabsDiffusionModel`, `NemotronLabsSigmaModel`, `FlungModel` and `DiffusionGemmaForBlockDiffusion` declare both. `DreamModel`'s sampler needs `eps`, which `HarnessLM` does not take, so to generate pass `sampler=dream_sampler()` or, for DiffuCoder, `sampler=diffucoder_sampler()`; without it, the request raises that `TypeError`. `NemotronLabsSigmaModel`'s and `FlungModel`'s need `max_new_tokens`, which `HarnessLM` does not pass either: give `sampler=model.default_sampler(max_new_tokens=N)` with the `N` of `max_gen_toks` (256 by default) and keep `batch_size=1`. Such a sampler takes requests of `N` tokens only, so a task whose requests set another `max_gen_toks` needs an adapter with that `N`. In a run that mixes both kinds of request, the error can therefore come only after the likelihood requests have been computed: pass `sampler=` when you build the adapter for a run that includes generation tasks. A sampler that is passed is checked against the model at that point. An object that is already bound is refused, and there is no form of the adapter for an object of your own that predicts.

| Request | How it is answered |
|---|---|
| `generate_until` | The context is tokenised into a prefix prompt, and the sampler generates the `max_gen_toks` positions after it (the request's value, or the default if it has none). The generated positions are decoded with `skip_special_tokens=True` and cut at the first occurrence of the request's `until` strings. With a sampler whose rows end at different lengths (`SamplerOutput.lengths`, [Variable-length output](samplers.md#variable-length-output)), only the generated positions before each row's end are decoded. The contexts of a batch are left-padded, with the padding marked by `attention_mask` (only samplers that accept prompts and padding can be used; a sampler that takes no padding, such as `BlockDiffusionSampler`, serves a batch only when its contexts encode to the same number of tokens, for example with `batch_size=1`, and otherwise raises `IncompatibleComponentsError`). Generation arguments other than `until` and `max_gen_toks` (`do_sample`, `temperature` and others) are rejected with `ValueError` unless their names are listed in `ignored_generation_kwargs`. How to generate is decided by the sampler's settings |
| `loglikelihood` | Only when `likelihood_time_samples` (`K`; the estimator's `num_time_samples`) is passed. The continuation's log-likelihood is estimated by the absorbing-diffusion bound with its sign changed (`masked_diffusion_nelbo`, with the context positions kept clean). This is a Monte Carlo estimate of a lower bound on the log-likelihood, not the log-likelihood itself. Trailing whitespace of the context is moved to the continuation. The greedy flag is not computed; it is always returned as False |
| `loglikelihood_rolling` | Estimates the same lower bound for the whole text, without context and without prefix tokens. Texts longer than the model's maximum length are rejected (rolling windows are not handled) |

Without `likelihood_time_samples`, likelihood requests raise a `ValueError` that states the reason. With it, the checks of `check_masked_bound(model, method=method)` are made at construction (models that do not satisfy them, for example SEDD, which predicts a score, are rejected; MDLM with `mdlm_method`, with `α(1) = ε = 10⁻³`, is accepted and bounded under the forward process conditioned on the all-mask end). If the context, together with the positions to generate or score, does not fit within the model's maximum length (the network's `max_position_embeddings`), it is cut from the left, and the number cut is counted.

**Randomness and records.** Each call of a request method draws from a new generator made from `seed` on the sampling device. The requests are processed `batch_size` at a time in the order the harness passes them (for generation, those with the same `max_gen_toks` together), so the results depend on the seed, the batch size and that order. `get_model_info()` writes, under `results["config"]["dlmkit"]` of the harness's results, the model's identification (the same as in the records of [Running and records](evaluation/index.md#running-and-records)), the sampler's configuration, the seed, the device, the batch size, `max_gen_toks`, the maximum length, `add_special_tokens`, the decoding, the settings of the likelihood estimator (`K`, `R`, the estimator's name, the fact that the greedy flag is not computed), the ignored generation arguments, the numbers of requests and of NFE, the number of contexts cut, and the versions of Python, DLMKit, torch, transformers and lm-eval. The harness's own seeds (`random_seed` and others) and the task settings are written in the same place by the harness.

**What can and cannot be compared with the results of autoregressive models.**

- The scores of generation tasks (`generate_until`) can be put side by side with the values of autoregressive models for the same task, context and scoring. But the generation conditions differ. A diffusion model generates the whole canvas of `max_gen_toks` positions and then cuts at the stop string, so the length budget also affects the tokens before the stop string (for an autoregressive model it does not). The sampler, the number of steps, the NFE and the seed are part of the result's conditions and remain in the record. The harness's generation arguments (temperature and others) have no effect.
- The values of tasks based on log-likelihoods (`multiple_choice`, `loglikelihood`, `loglikelihood_rolling`) are not exact log-likelihoods but Monte Carlo estimates of a lower bound on them. Multiple-choice accuracy is a comparison of the estimates of the lower bound per choice, and the variance of the estimator (which depends on `K` and `R`; the heavy tail in ["Likelihood bound"](evaluation/likelihood-bound.md)) can change the choice. The values of perplexity tasks are estimates of an upper bound. Do not compare them as being on the same scale as the exact values of autoregressive models. When comparing with the harness values of other diffusion language models too, check that the estimator and its settings (`K`, `R`, how the times are drawn) are the same.
- Metrics that use the greedy flag (`acc` of `loglikelihood` tasks such as LAMBADA) are meaningless (always 0).
- `loglikelihood_rolling` does not condition on BOS (the harness's autoregressive models score after BOS or EOS). Long texts are not split into windows.

The context and the continuation of `loglikelihood` are encoded the way the harness does it for its own models (`TemplateLM._encode_pair`): the trailing whitespace of the context is moved to the continuation, the joined text is encoded, and the tokens after as many tokens as the context alone encodes to become the continuation's tokens. What the model sees is the tokens of the context alone followed by the continuation's tokens. When the tokenizer merges across the boundary, this is not exactly the same as the tokenisation of the joined text (the same holds in the harness). When no token remains for the continuation, it is rejected with `ValueError`. If the context is empty, only the continuation is encoded, without special tokens, and no prefix token is placed (the harness places BOS or EOS).

**The harness's response cache cannot be used.** The responses depend on the seed, on the order of the requests and how batches are formed, and on the sampler's settings, but the key of the harness's cache (`simple_evaluate(use_cache=...)`) is only the request's arguments. A cached response may have been produced under other conditions, so `HarnessLM` rejects being given a hook with the cache attached, with `ValueError`. If you use that cache with another model of the harness, point it only at cache files that you created and that nobody you do not trust can write to (the file and its directory): lm-eval 0.4.13 reads them with `sqlitedict`, which unpickles the entries ([Security policy](https://github.com/nishide-dev/dlmkit/blob/main/SECURITY.md)).

Tests on a small random LLaDA and a tokenizer built in the test check that each request method agrees, on the tested requests, with passing them directly to the sampler or the bound function it uses, with a generator of the same seed ([Validation](../validation/training.md#the-lm-evaluation-harness-exit)).
