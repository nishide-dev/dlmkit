# Nemotron-Labs-Sigma

This page covers reading the published Nemotron-Labs-Sigma weights (`nvidia/Nemotron-Labs-Sigma-*`; NVIDIA, 2026, "Large Language Continuous Diffusion Models", arXiv:2610.02665) into DLMKit's network, what the network computes, the generation, how both were compared with the publisher's code, the licence of the weights, and the limits of the port.

Status: implemented (since 0.4.0): the network `NemotronLabsSigmaModel`, the inference-only method `nemotron_sigma_method()`, and the publisher's generation as the sampler `NemotronSigmaSampler` ([Generation](#generation)), which the model's [`generate`](#generate) runs. The computation was compared with the publisher's code on small configurations with DLMKit's seeded weights on the CPU ([Agreement with the publisher's code](#agreement-with-the-publishers-code)). On the published weights of two of the twelve checkpoints, 8B Instruct and the distilled 8B `nfe4`, in bfloat16 on one GPU, `NemotronLabsSigmaModel` with its method passed the comparison with the publisher's code: the 39 items of the registered comparison of the earlier model, network calls and six generation runs, bit for bit ([The published weights](../validation/models-and-methods.md#the-published-weights)). The comparison was repeated for 0.5.0 against the same recorded outputs of the publisher's code and passed, and `generate` gave the publisher's tokens in the six generation runs ([the evidence](../validation/published-ports.md#evidence-flung-8b-and-two-nemotron-labs-sigma-8b-checkpoints)). The other ten checkpoints are read by the same code, but their outputs were not compared.

Nemotron-Labs-Sigma is continuous diffusion in a 16-dimensional space of token embeddings, generated block by block. The backbone is a Ministral 3 network run bidirectionally; for each block the network reads a Gaussian state, its noise level `gamma` (the negative log signal-to-noise ratio), an optional self-conditioning estimate and, through a cache, the clean tokens before the block, and returns logits over the vocabulary. The publisher's code is neither run nor contained by DLMKit; the layers around the backbone are written from a description of the computation, with its order of operations and casts ([Licensing](../licensing.md#reference-implementations)).

## The model

`NemotronLabsSigmaConfig` (`model_type` `"nemotron_labs_sigma"`) and `NemotronLabsSigmaModel`, in `dlmkit.models`, read files in the layout of the published checkpoints as they are. The method is `nemotron_sigma_method()`. [The guide](../guides/train-and-sample.md#15-nemotron-labs-sigma) has an example.

- **Inference only.** `nemotron_sigma_method()` refuses the loss with `ValueError` before anything is computed. The publisher's training is not implemented.
- **The sampler of a distilled checkpoint.** Such a checkpoint names the number of steps it was distilled for in `config.native_nfe`. [`generate`](#generate) and the default sampler of the class take it from there; when you build the sampler yourself, pass it to `nemotron_sigma_distilled_sampler(steps)`. When sampling starts, `NemotronSigmaSampler` refuses any other number of steps with `IncompatibleComponentsError`, the 32 steps of `nemotron_sigma_sampler()` included. For a checkpoint that is not distilled it refuses the method `"fresh_x0"`.
- **The default precision rounds two tensors.** The published files are in bfloat16 but for three float32 tensors, of which the model holds two: the embedding table (`replaid_embedding_matrix.matrix`) and the ends of the noise level (`gamma_bounds.endpoint_values`). `from_pretrained` without `dtype=` reads everything in bfloat16 and so rounds these two, and a save of that model writes the rounded values. With `dtype=torch.float32` the model has the file's values, and a save keeps them. The tests show this on small files with the published layout and dtypes. Saving the published weights and reading them back was not verified; what was compared on them is in [The published weights](../validation/models-and-methods.md#the-published-weights).
- **What a save holds.** The increments of the noise schedule (`noise_schedule.increment_values`) and the distilled checkpoints' autoregressive head (`ar_head.weight`) are ignored at loading, without looking at their values, and a save has neither. A distilled checkpoint's `include_ar_head: true` is kept in the saved `config.json` all the same, so there the field does not mean that the file has the head.
- **Placement and adapters.** The network reads some weights outside their modules' own calls, where neither offloading nor a LoRA adapter acts. A call that would read such a weight is refused with `IncompatibleComponentsError` when the weight is offloaded, when an active adapter on its layer is not merged, or when a merged adapter on it has been disabled; an adapter that is disabled and not merged, or not active, is not refused. Keep the `replaid_*` modules and `gamma_bounds` on the device the model runs on, and adapt the backbone's layers and `diffusion_head`, not `"all-linear"`, or merge the adapter with `merge_and_unload()` ([Known limitations](../concepts/methods.md#known-limitations)).

## Loading

`AutoModel.from_pretrained` reads a checkpoint after `import dlmkit.models`; pass the pinned revision ([Known checkpoints](loading.md#known-checkpoints)). There are twelve: the four Base and Instruct models (`nvidia/Nemotron-Labs-Sigma-{8B,3B}` and `-instruct`) and the eight distilled ones (`-distill-{8B,3B}-nfe{2,4,8,16}`). The self-speculative distilled checkpoints (`-distill-spec-*`) are not known and not supported.

```python downloads
import torch
from transformers import AutoModel

import dlmkit.models  # registers NemotronLabsSigmaModel with AutoModel

model = AutoModel.from_pretrained(
    "nvidia/Nemotron-Labs-Sigma-8B-instruct",
    revision="cd032e1bb5e3890d285b0e30ea189ebd1f889f12",
)
# The publisher's model card converts the loaded model with .to(torch.bfloat16).
model = model.to("cuda").to(torch.bfloat16).eval()
table = model.normalized_embedding_matrix()  # [131072, 16], float32
gamma_clean, gamma_noisy = model.gamma_endpoints()  # float64 scalars
```

- The parameters keep the publisher's names: the backbone `encoder.*` (transformers' `Ministral3Model`), the output layer `diffusion_head`, the projections (`replaid_input_linear`, `replaid_selfcond_linear`, `replaid_gamma_linear`), the embedding table (`replaid_embedding_matrix.matrix`) and the learned ends of the noise level (`gamma_bounds.endpoint_values`). The checkpoints are sharded behind an index, which transformers reads as usual.
- The increments of the learned noise schedule and the distilled checkpoints' autoregressive head are left out ([The model](#the-model)): the publisher's generation reads neither (the head serves only its self-speculative decoding, which is not implemented).
- `config.json` is checked field by field. The rotary embedding becomes YaRN with the factor `max_position_embeddings / 16384` (0.25 for the Base models' 4096 positions, 0.5 for the Instruct models' 8192): the publisher's network computes this ratio and ignores the nominal `factor` of 16 in its configuration. Each time such a configuration is built or loaded, transformers' logger (`transformers.modeling_rope_utils`, a logging message on standard error, not a Python warning) prints ``[transformers] `rope_parameters`'s factor field must be a float or int >= 1, got 0.25`` (`0.5` for the Instruct models), as for the Nemotron-Labs-Diffusion Base models. The message is expected: the factor is the publisher's, and the rotary frequencies computed with it are the publisher's (the comparison below covers both ratios). When the publisher's code was loaded for the comparison on the published weights, transformers logged a different message about the same field: that the published configuration's explicit `factor` (16.0) differs from the ratio implied by its context lengths, and that it uses the explicit factor (the message is emitted at most once per process, and the kept records do not hold log output). The publisher's network computes its rotary frequencies itself from the ratio, and the compared keys and backbone outputs of the two compared checkpoints equal the port's ([Validation](../validation/published-ports.md#nemotron-labs-sigma-8b-against-the-publishers-code-on-the-published-weights)). Fields that would change the network (a disabled output prior, time conditioning or self-conditioning projection, another schedule parameterization than `projected_bernstein`, other rotary parameters, a context beyond the 16384 original positions, among others) and unknown fields are refused. The distilled checkpoints' fields (`native_family`, `native_nfe`, `include_ar_head`, `phased_dmd_training_config`, `sampling_gamma_bounds`) are accepted at their published values and do not change the network. `native_family`, `native_nfe` and `sampling_gamma_bounds` are kept in the model's configuration (saved and read back with it), where the generation reads them ([Generation](#generation)); the other two are not read. The repository's `generation_config.json` is not read.
- The tokenizer is read with `PreTrainedTokenizerFast`, without the publisher's code. For the two compared checkpoints it gave the publisher's token ids (`AutoTokenizer` with its code) for the registered prompts of the comparison on the published weights (the Instruct model's chat template included); it has not been checked on other texts.
- The method is for inference only. Its objective is `InferenceOnlyObjective`, because a method needs one; computing the loss raises `ValueError`. The model declares no representation: the network holds the embedding table and reads it itself.
- `nemotron_sigma_sampler()` returns `NemotronSigmaSampler()`, with the defaults of the publisher's `generate` signature (`ddpm`, 32 steps, blocks of 64, score temperature 0.75, no guidance, 128 new tokens), which the Base and Instruct checkpoints' `generation_config.json` does not change. For a distilled checkpoint (`native_family` `"phased_dmd"`), `nemotron_sigma_distilled_sampler(model.config.native_nfe)` returns `NemotronSigmaSampler(native_nfe, method="fresh_x0", block_length=32, score_temp=1.0)`, the settings the publisher's `generate` takes for such a checkpoint by default.

Precision. Three tensors of the published checkpoints are stored in float32 (the embedding table, the ends of the noise level and the schedule's increments), the others in bf16. The publisher's model card reads a checkpoint with `from_pretrained` and then calls `.to(torch.bfloat16)`, which also rounds the backbone's rotary frequencies (a buffer) to bf16. DLMKit's comparison follows that reading: `from_pretrained` without `dtype=`, followed by `.to(torch.bfloat16)` gives the same buffers. `from_pretrained(..., dtype=torch.bfloat16)` alone reads every weight in bf16 but keeps transformers' rotary frequencies float32, so its outputs are not those of the publisher's reading.

## The network

The network's call takes the state `latents` (`[B, L, 16]`), a time per position, and three optional fields of the state ([The model](../concepts/model.md#calling-a-network)):

- `clean_tokens`, the ids of the clean positions (time 0), which read the backbone's token embedding;
- `log_snr`, the log signal-to-noise ratio of the noisy positions (positive time), whose negative is the publisher's `gamma`; a single value, one per row or one per position, in any floating dtype (it is made float64, which is exact for float32 and float64);
- `self_condition`, the previous estimate of the clean embedding (`[B, L, 16]`).

Each position is computed as a clean one or a noisy one. The values of a field at the positions where it has no meaning are replaced before anything is computed (the id by 0, the noise level and the state by 0), and the result of each kind of position is then taken with `torch.where`; nothing the network computes depends on them, NaN, infinities and ids out of range included. A call whose positions are all of one kind, as every call of the publisher's generation, computes the publisher's values. At a noisy position the input is the state divided by `sqrt(alpha^2 / 16 + sigma^2)` and projected, plus the projected self-conditioning estimate scaled by 4 when there is one, plus a projection of 64 sine and cosine features of `gamma`; the logits are the output layer's plus the output prior `((alpha / sigma^2) z) E_n^T`, with `E_n` the table with its rows normalised (`normalized_embedding_matrix`). A clean position's logits are the output layer's alone; the publisher's network does not compute them. Refused before anything is computed (`ValueError`): a position of time 0 without `clean_tokens`, a positive time without `log_snr`, an id outside the vocabulary at a clean position, a log-SNR that is not finite at a noisy position, and a position outside `0 .. original_max_position_embeddings - 1` or a cache and call that together hold more than `original_max_position_embeddings` positions (YaRN's original context, 16384 in the published networks; positions past `max_position_embeddings` are taken, below).

Self-conditioning. A position whose `self_condition` values are all `-inf` has no estimate, and the projection is not added there; `None` is the same as no estimate anywhere. This expresses the publisher's first step of each block, which passes no estimate, in a state that always carries the field (the rule that a cached position must be shown with the input it was written with is unchanged). At a noisy position the values must be all `-inf` or all finite; at a clean position they are not read.

Attention. The backbone's attention is a function registered with transformers (`attn_implementation` `"dlmkit_nemotron_sigma"`, the only one the network takes; another is refused at construction, at loading and by `set_attn_implementation`). It repeats each key and value head to the query heads and calls `torch.nn.functional.scaled_dot_product_attention` with the mask given and the scale `head_dim ** -0.5`. On CUDA, when a mask is given and cuDNN's SDPA is enabled, the call is limited to the memory-efficient and math kernels, as the publisher's network does when its override variable (`SIGMA_HF_ALLOW_CUDNN_SDPA`) is not set; DLMKit does not read that variable. Masks follow the publisher's calls: a call with a cache always passes a boolean mask (every key allowed when the call gives none), and a call without a cache passes none when every key is allowed and the boolean mask otherwise. This differs from the other ports, which pass no mask for a structure that allows every key.

The cache of a clean prefix. The network declares `"prefix_cache"`: outside the attention each position is computed from its own inputs and position, and the rotary frequencies do not depend on the call. The publisher's generation writes the prompt and each denoised block with causal attention and reads the cache in each denoising step; `method.bind(model).predict(state, cache=..., commit_until=...)` takes the same calls.

## Generation

`NemotronSigmaSampler` is the publisher's generation (its `generate` with the grid `time_schedule="log_snr"` and the readout `last_step_sampling="argmax"`) on top of `predict` with a cache ([Samplers](../concepts/samplers.md#nemotron-labs-sigma)). Its defaults are those of the publisher's `generate` signature, which the Base and Instruct checkpoints' `generation_config.json` does not change; for a distilled checkpoint, use `nemotron_sigma_distilled_sampler` ([Loading](#loading)):

```python downloads
from transformers import PreTrainedTokenizerFast

from dlmkit.methods import nemotron_sigma_method, nemotron_sigma_sampler

tokenizer = PreTrainedTokenizerFast.from_pretrained(
    "nvidia/Nemotron-Labs-Sigma-8B-instruct",
    revision="cd032e1bb5e3890d285b0e30ea189ebd1f889f12",
)
text = tokenizer.apply_chat_template(
    [
        {"role": "system", "content": ""},
        {"role": "user", "content": "What is 15% of 240?"},
    ],
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False,
)
prompt = tokenizer(text, return_tensors="pt")["input_ids"].to("cuda")
method = nemotron_sigma_method()
output = nemotron_sigma_sampler().sample(
    model,
    method=method,
    prompt_ids=prompt,
    seq_len=prompt.shape[1] + 128,
    generator=torch.Generator("cuda").manual_seed(0),
)
print(tokenizer.decode(output.tokens[0, prompt.shape[1] :], skip_special_tokens=True))
```

The publisher's model card recommends other settings for the Base and Instruct checkpoints (both sizes): the DDIM sampler on the `log_snr` grid with 32-token blocks, and, for 32 steps, guidance 3 and score temperature 0.3 (16 steps: 3 and 0.4; 8 steps: 3 and 0.6; 4 steps: 2 and 0.8). It warns that DDPM degenerates at low step counts, and that below roughly 16 steps the pretrained models lose quality noticeably, for which it recommends the distilled checkpoints. Its example, as a sampler:

```python downloads
from dlmkit.samplers import NemotronSigmaSampler

recommended = NemotronSigmaSampler(
    32,
    method="ddim",
    block_length=32,
    guidance_scale=3.0,
    score_temp=0.3,
    max_new_tokens=256,
)
output = recommended.sample(
    model,
    method=method,
    prompt_ids=prompt,
    seq_len=prompt.shape[1] + 256,
    generator=torch.Generator("cuda").manual_seed(0),
)
```

- One row, a prompt of at least one token, and `seq_len` equal to the prompt's length plus `max_new_tokens` (otherwise `ValueError` before any call). Neither `seq_len` nor the positions of the last block, which is denoised whole, are bounded by `max_position_embeddings`, as in the publisher's routine; a run whose blocks reach past the original context (16384 positions) is refused ([Limits](#limits)).
- The settings are the routine's: `steps`, `method` (`"ddpm"`, `"ddim"` or `"fresh_x0"`), `block_length`, `score_temp`, `guidance_scale` (guidance in the embedding space, with an unconditional call of the block alone without the cache) and `sampling_gamma_bounds` (the ends of the grid). Without `sampling_gamma_bounds` the sampler takes the network configuration's (the distilled checkpoints' `[-3, 6]`), else the network's learned ends, as the routine does. The arithmetic follows the routine's order and precision: the grid, the state, the noise and the update in float64, the estimates in float32.
- What the routine refuses by the checkpoint's configuration, `NemotronSigmaSampler` refuses when sampling starts, with `IncompatibleComponentsError`: for a distilled checkpoint, a number of steps other than its `native_nfe` (any method is taken with it, as the routine takes it); for the Base and Instruct checkpoints (no `native_family`), the method `"fresh_x0"`. The checks are part of `NemotronSigmaSampler`'s check at the start of sampling and read the network's configuration, so they hold for every `NemotronSigmaSampler`, also on a model saved and read back. Another sampler class does not make these checks.
- Every random draw comes from the generator passed in, in the routine's order: each block's initial state, then (with `"ddpm"` and `"fresh_x0"`) the noise of each transition. The same results as the publisher's routine need a generator on the same device with the same seed.
- `nfe` counts every network call: the routine's count (its denoising calls) plus the prompt's write and the write of every block but the last.

What the port does differently from the publisher's routine, by scope:

- No stop strings. Given stop strings, the publisher's `generate` decodes the generated tokens (skipping special tokens) at the end of each block and stops after the block in which a stop string first appears, without cutting at the string. Its earlier blocks are the same as here. Against such a run, the port returns more tokens, makes more calls and advances the generator further only when that block is not the last; when it is the last, both return the same. Cutting the port's text at the string does not reconstruct the publisher's token output, and rebuilding that output block by block from the port's run is not verified. `lengths` is `None`.
- `max_new_tokens` must be at least 1: the publisher returns the prompt with `nfe` 0 for `max_new_tokens <= 0`, and the sampler refuses it. An empty prompt (zero-width `prompt_ids` or a prompt mask with no position) is refused before any call; the publisher's routine fails on one.
- One row only, without padding; the publisher's routine takes several rows of a padded batch.
- Not implemented: the routine's other grid (`"edm_sigma"`), the softmax readout of the last step, and the self-speculative decoding of the `distill-spec-*` checkpoints.
- The routine fills the arguments it is not given from the checkpoint (for a distilled checkpoint, the steps, method, score temperature and block length); the sampler's arguments are always explicit, and only `sampling_gamma_bounds` falls back to the configuration.

### `generate`

`NemotronLabsSigmaModel.generate` runs `nemotron_sigma_method()` and the sampler that the model's configuration chooses, the defaults that the class declares. It returns the tokens of `sampler.sample(model, ...)`, with the same generator state:

```python
import torch

from dlmkit.models import NemotronLabsSigmaConfig, NemotronLabsSigmaModel
from dlmkit.samplers import NemotronSigmaSampler

torch.manual_seed(0)
model = NemotronLabsSigmaModel(
    NemotronLabsSigmaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        native_family="phased_dmd",  # a distilled checkpoint's two fields
        native_nfe=4,
    )
).eval()
prompt = torch.tensor([[5, 6, 7]])  # one row

output = model.generate(
    prompt,
    max_new_tokens=8,
    generator=torch.Generator().manual_seed(0),
    return_dict_in_generate=True,
)
assert output.sequences.shape == (1, 3 + 8)

# The same with the sampler, whose method can be left out too.
sampler = NemotronSigmaSampler(
    4, method="fresh_x0", block_length=32, score_temp=1.0, max_new_tokens=8
)
sampled = sampler.sample(
    model,
    prompt_ids=prompt,
    seq_len=3 + 8,
    generator=torch.Generator().manual_seed(0),
)
assert torch.equal(sampled.tokens, output.sequences)
assert sampled.nfe == output.nfe
```

Without `return_dict_in_generate`, the tokens alone are returned.

The configuration of the model chooses the defaults, as in the publisher's routine:

| `config.native_family` | Checkpoints | Default sampler | Its settings |
|---|---|---|---|
| none | Base, Instruct | `nemotron_sigma_sampler()` | 32 steps, `"ddpm"`, blocks of 64, score temperature 0.75 |
| `"phased_dmd"` | `-distill-*-nfe{2,4,8,16}` | `nemotron_sigma_distilled_sampler(config.native_nfe)` | `native_nfe` steps, `"fresh_x0"`, blocks of `config.block_size` (32), score temperature 1 |

| `generate` | `NemotronSigmaSampler` and `sample` | The publisher's `generate` | Default |
|---|---|---|---|
| `input_ids` | `prompt_ids` | `input_ids` | required; one row |
| `attention_mask` | `attention_mask` | `attention_mask` | none; one that marks padding is refused |
| `max_new_tokens` | `max_new_tokens`, and `seq_len` − prompt length | `max_new_tokens` | 128 |
| `steps` | `steps` | `steps` | by the configuration; a distilled checkpoint takes no other |
| `transition` | `method` | `sampler` | by the configuration: `"ddpm"` or `"fresh_x0"`; `"ddim"` |
| `block_length` | `block_length` | `block_length` | by the configuration |
| `score_temp` | `score_temp` | `score_temp` | by the configuration |
| `guidance_scale` | `guidance_scale` | `guidance_scale` | 1 (none) |
| `sampling_gamma_bounds` | `sampling_gamma_bounds` | `sampling_gamma_bounds` | the configuration's, else the network's learned ends |
| `generator` | `generator` | `generator` | torch's default generator |

- **The recommended settings are not the defaults.** The defaults are what the publisher's routine uses when it is given none. For the Base and Instruct checkpoints the model card recommends others ([above](#generation)): `model.generate(prompt, transition="ddim", steps=32, block_length=32, guidance_scale=3.0, score_temp=0.3)`.
- **The length.** 128 is the default of `max_new_tokens` in the publisher's routine, `generate` in `modeling_nemotron_labs_sigma.py`; the examples of the model cards ask for 256. That file was read from local copies of two of the twelve repositories, `Nemotron-Labs-Sigma-8B-instruct` and `Nemotron-Labs-Sigma-distill-8B-nfe4`, at the pinned revisions. Of the other ten it was not read: a saved copy of the Hub's list of their files, taken earlier and not queried again, gives it the same content hash (git blob id) at the pinned revisions. It need not be a whole number of blocks: the last block is cut.
- **What it returns.** The prompt and the generated tokens. With `return_dict_in_generate=True`, a `dlmkit.models.DiffusionGenerateOutput` (a `ModelOutput`) with `sequences` and `nfe`, which counts the writes to the cache too, so it is larger than the publisher's count; `lengths` and `num_masked` are `None`.
- **No end-of-sequence rule.** The output always has the full length, and `eos_token_id` is a `TypeError`: the publisher's routine stops at stop strings only, never at a token. To end a text yourself, note that the published files of the Instruct models disagree: `config.json` has the end-of-sequence id 2, `generation_config.json` has 11 (`<|im_end|>`), with a note that this is where a turn ends. DLMKit does not resolve this: `model.config.eos_token_id` is 2, and nothing here reads either.
- **One row, without padding**, as the sampler takes. Everything that is refused is refused before the model is called.
- **Not taken.** The publisher's `sampler` (it is `transition`), `time_schedule`, `time_rho`, `last_step_sampling`, `stop_strings` and `tokenizer` raise `TypeError`, whatever their value.
- **It is not transformers' `generate`.** The model does not derive from `GenerationMixin`: `can_generate()` is false, and no `generation_config` is read, attached or saved; a `generation_config.json` beside the weights is ignored. Arguments of transformers' that are not in the table (`generation_config`, `max_length`, `do_sample`, `logits_processor`, `streamer`, ...) raise `TypeError`. Of the published `generation_config.json` files, eight were read once, from local copies: the Base and Instruct ones hold token ids only (and the note), and those of the distilled `nfe4` and `nfe8` checkpoints repeat the default sampler's settings; none sets a length. Those of the four `nfe2` and `nfe16` checkpoints were not read ([the table](loading.md#known-checkpoints)).
- **Another method or sampler.** `generate` takes neither: call `sampler.sample(model, method=method, ...)`. Whether the weights were trained with the default method is not checked.
- **The evaluation needs the sampler.** The sampler generates one number of tokens, which `evaluate` and `HarnessLM` do not tell the class. So `default_sampler()` without `max_new_tokens` is a `TypeError`, and so are `evaluate` with a generation task and a `HarnessLM` that generates, without `sampler=`, before the model is called. Pass `sampler=model.default_sampler(max_new_tokens=N)`, for a distilled checkpoint too: `N` is the number of positions that the task generates after each prompt, or `max_gen_toks` of the harness (256 by default). It takes the other settings of `generate` as well. A request of another length raises `ValueError` before the model is called. Batches are of one row: `batch_size=1`. The method can be left out.
- **Subclasses.** A subclass that overrides `forward` does not generate until it declares `default_method` and `default_sampler` again (`TypeError`). `generate` passes `max_new_tokens`, and the settings that are given, to `default_sampler` by name, so one of your own must take `max_new_tokens`; with a default for it, the evaluation needs no `sampler=`.
- **Wrapped models.** A PEFT `PeftModel` with LoRA adapters, made without a `task_type`, hands `generate` to the model inside, which has the adapters in its layers. `DataParallel` and `DistributedDataParallel` have no `generate`: call `sampler.sample(wrapper, ...)`, which goes through the wrapper; `generate` of the model inside bypasses it. Which modules can be adapted is in [The model](#the-model).
- **Checked** on small random models on the CPU (`tests/models/test_sigma_generate.py`): the tokens, `nfe` and the generator's state are those of the sampler, bit for bit, and with the configuration values of each of the twelve checkpoints the sampler that runs is that of its [row](loading.md#known-checkpoints).
- **Compared with the publisher's routine** on the published weights, in bfloat16 on one GPU: in four recorded runs of 8B Instruct and two of the distilled 8B `nfe4` the tokens are the routine's, and `nfe` is its number of calls and one write per block ([the evidence](../validation/published-ports.md#evidence-flung-8b-and-two-nemotron-labs-sigma-8b-checkpoints)). Not verified: the other ten checkpoints, other prompts and settings, and the CPU with published weights.

## Agreement with the publisher's code

The comparisons of this section were recorded with the `DiffusionLanguageModel` of the time and its network `NemotronSigmaModel`; `NemotronLabsSigmaModel` runs the same network call, and [its own comparisons](../validation/models-and-methods.md) with the recorded files are described apart.

The publisher's code (`modeling_nemotron_labs_sigma.py` and its configuration, from `nvidia/Nemotron-Labs-Sigma-8B` at the pinned revision) was run in a separate, disposable environment, offline, on the CPU with one thread, by `tests/models/ports/generate_sigma_references.py`, which loads it from a directory it is given and contains none of it. The weights are DLMKit's, drawn from a seed (`tests/models/ports/sigma_cases.py`), not the published weights; the publisher's network reads them from a checkpoint in the published layout as its model card reads the published ones. The recorded files (`tests/models/ports/references/nemotron-labs-sigma-network.*.json`) hold SHA-256 digests, shapes and dtypes only, with the environment of the recording: the releases, one thread, the device of the seeded generators (the CPU), and torch's SDPA kernel flags (all enabled; on the CPU they do not choose the kernel). Every pinned checkpoint's `config.json` at its pinned revision converts; a test keeps their values.

Settings, each in float32 and with bf16 weights:

| Setting | Sizes | Context and YaRN factor | Calls |
|---|---|---|---|
| `tiny-base` | 97 tokens, width 64, 2 layers, 4 heads of 16, 2 key-value heads | 4096, 0.25 | Prompt of 37 tokens, blocks of 32 |
| `tiny-instruct-published-vocabulary` | 131,072 tokens, otherwise as above | 8192, 0.5 | Prompt of 5 tokens, blocks of 8, at positions 8171 to 8191 |
| `head-128` | 97 tokens, width 256, 1 layer, 4 heads of 128, 1 key-value head | 4096, 0.25 | Prompt of 20 tokens, blocks of 16, at positions from 3000 |
| `tiny-one-copy-past-context` | As `tiny-base`, with 4 key-value heads (one per query head) | 4096, 0.25 | Prompt of 37 tokens, blocks of 32, at positions 4011 to 4111: the second block runs past `max_position_embeddings` |

The calls are those of the publisher's generation on one row, in order, with one cache: the prompt written; a step on the first block at `gamma = 5.75` without a self-conditioning estimate and with guidance 3; a step at `gamma = 1.25` with an estimate and guidance 3; the block written; a step on the next block at `gamma = -2.5` with an estimate and no guidance. A guided step also makes the publisher's call of the block alone, without the cache, the estimate or a mask. The publisher's calls were made through the methods its generation calls (`_encode_clean` and `_denoise_block`) with seeded states and estimates, not through `generate`; the values were observed with forward hooks on its backbone and output layer, and from what the methods return and leave in the cache. DLMKit makes the same calls through `predict`.

Compared, and equal in dtype, shape and SHA-256 of the bytes in every setting and dtype (`tests/models/ports/test_nemotron_sigma.py`, and through `from_pretrained` of a checkpoint in the published layout, `tests/models/ports/test_nemotron_sigma_published.py`):

- the backbone's input and output and the output layer's output of every call (the call with the cache, and the call of the block alone);
- the logits of every step, the output prior included;
- the keys and values in the cache after each write;
- the two estimates the publisher's step forms from the logits, the mean `softmax(logits) E_n` and the guided one, computed on DLMKit's side from the port's logits by those formulas (no sampler is involved);
- the normalised embedding table and the ends of the noise level returned by `normalized_embedding_matrix()` and `gamma_endpoints()`;
- the layouts (shape, strides, contiguity, dtype) of the query, key, value, mask and output of every call of `scaled_dot_product_attention`, observed by wrapping the torch function on each side; the settings include several, one and a single key-value head per group (the port materialises the repeated heads with `repeat_interleave`, as the publisher does, and gives each call's mask the strides of a new tensor).

Not compared in these network references: the publisher's `generate` and its sampler arithmetic (compared separately, [below](#generation-references)), the logits of the clean positions (the publisher computes none), calls with padding or several rows, the published weights, sizes of the published networks, GPUs, and other releases of torch and transformers (the references record torch 2.15.0 and transformers 5.26.0). DLMKit's own promises are tested separately on small networks on the CPU: the rules of the fields `clean_tokens` and `log_snr`, the self-conditioning marker, and the agreement of the cached and the uncached prediction of the same state (to `torch.testing.assert_close`'s defaults for float32).

### Generation references

The publisher's `generate` was run in the same way, by `tests/models/ports/generate_sigma_generation_references.py`, which loads the publisher's code from a directory it is given and contains none of it, on DLMKit's seeded weights in a checkpoint of the published layout, a seeded prompt and a CPU generator of the run's seed, in float32 and with bf16 weights, on one thread. The recorded files (`tests/models/ports/references/nemotron-labs-sigma-generation.*.json`) hold the run's settings, SHA-256 digests, shapes and dtypes, the generated tokens and `nfe`.

| Run | Setting | Prompt, new tokens, block, steps | Method | Guidance | Score temperature | Noise-level ends |
|---|---|---|---|---|---|---|
| `ddpm-two-blocks` | `tiny-base` | 37, 50, 32, 4 | `ddpm` | 1 | 0.75 | learned |
| `ddim-guided` | `tiny-base` | 37, 50, 32, 4 | `ddim` | 3 | 0.3 | learned |
| `ddim-three-blocks` | `tiny-base` | 20, 40, 16, 3 | `ddim` | 1 | 1 | learned |
| `fresh-x0-distilled` | `tiny-base` | 37, 64, 32, 4 | `fresh_x0` | 1 | 1 | `[-3, 6]` |
| `ddpm-guided-gamma-bounds` | `head-128` | 20, 24, 16, 3 | `ddpm` | 2 | 0.5 | `[-2.5, 5.5]` given |
| `ddpm-guided-published-vocabulary` | `tiny-instruct-published-vocabulary` | 5, 20, 8, 3 | `ddpm` | 1.5 | 1 | learned |
| `ddim-guided-past-context` | `tiny-one-copy-past-context` | 4070, 20, 32, 2 | `ddim` | 1.5 | 0.75 | learned |
| `ddpm-guided-returned-past-context` | `tiny-one-copy-past-context` | 4080, 40, 32, 2 | `ddpm` | 2 | 0.75 | learned |

The run `fresh-x0-distilled` gives the publisher a distilled checkpoint's configuration (`native_family` `"phased_dmd"`, `native_nfe` 4, `sampling_gamma_bounds` `[-3, 6]`, an autoregressive head) and only `max_new_tokens`, so its routine takes its own settings; DLMKit builds the network's configuration from that `config.json` with the published format and takes the sampler its `method_options` gives, whose grid ends come from the network's configuration. The other runs give the publisher every setting, with `time_schedule="log_snr"` and `last_step_sampling="argmax"`. The last block of every run but `fresh-x0-distilled` is cut, `ddim-guided-past-context` denoises its one block at positions 4070 to 4101, past `max_position_embeddings` (4096), and returns tokens up to position 4089; `ddpm-guided-returned-past-context` denoises blocks up to position 4143 and returns tokens up to position 4119, so the returned sequence itself is longer than `max_position_embeddings`.

Compared, and equal in dtype, shape and SHA-256 of the bytes in every run and dtype (`tests/models/ports/test_nemotron_sigma_generation.py`):

- the generated tokens;
- for every step, its state `z`, its conditional logits (the output prior included), the conditional estimate (the mean `softmax(logits) E_n`), the guided estimate, the argmax, and the number of calls it made;
- the backbone's input and output of every call in order (the conditional call, the unconditional call of the block alone, the writes) and the output layer's output of every denoising call;
- the keys and values in the cache after every write;
- the normalised embedding table and the ends of the noise level;
- `nfe`: DLMKit's equals the publisher's plus the number of blocks (the prompt's write and every block's but the last).

The publisher's values were observed with forward hooks on its backbone and output layer, and by wrapping, on the model instance, the methods its `generate` calls for a step and a write. Also tested, without the publisher's code: every call shows each cached position with the inputs it was written with; the self-conditioning input follows the marker flow (the `-inf` marker at the cached positions and at each block's first step, the previous step's conditional estimate after); the draws are float64 `torch.randn` of the block's shape from the generator in the documented order, and the global generator is not used; the cached and the uncached prediction of the sampler's states agree to `torch.testing.assert_close`'s defaults (float32), for a clean prefix and for a prefix with committed noisy positions; and other orders or precisions of the update (another grouping of the ancestral step, the estimate in float32, the score temperature applied in another order, the grid in float32) change the recorded states.

Not compared: stop strings, padding and several rows, the grid `"edm_sigma"`, the softmax readout, self-speculative decoding, `max_new_tokens <= 0` (refused here), the published weights, sizes of the published networks, GPUs and CUDA generators, and other releases of torch and transformers.

## Licence

The model cards state the NVIDIA Nemotron Open Model License (`license_name: nvidia-nemotron-open-model-license`) and call the models ready for commercial or non-commercial use. The names differ between the publisher's files: the header of the publisher's code names the "NVIDIA Open Model License", and the licence text's attribution notice (section 3 (c)) names the "NVIDIA Nemotron Model License". DLMKit neither ships the weights nor runs the publisher's code; the user reads the weights from the Hub ([Licensing](../licensing.md#weights-dlmkit-can-load)).

## Limits

- Generation: one row with a prompt, without padding or stop strings, on the `log_snr` grid with the argmax readout ([Generation](#generation)); no self-speculative decoding.
- No training: the objective refuses the loss.
- Offloading with `device_map`: the network reads the weights of its `replaid_*` modules and of `gamma_bounds` outside those modules' own calls, where Accelerate has not loaded them. Reading one while it is offloaded raises `IncompatibleComponentsError`, before the backbone runs or the cache is written: keep these modules on the device the model runs on (not on `"disk"`, nor on `"cpu"` when other modules are on a GPU). `gamma_bounds` is read only when neither the sampler nor the configuration gives `sampling_gamma_bounds`. The backbone's token embedding and layers and `diffusion_head` can be offloaded: with them on the disk, the tokens of a small model on the CPU were those of the model in memory. A network whose weights a hook loads for its whole call (Accelerate's `preload_module_classes=["NemotronLabsSigmaModel"]`) is not refused in that call, but the sampler also reads the embedding table outside it, and is refused. None of this was run on a GPU.
- The publisher's CUDA kernel choice is reproduced only as described above. Agreement on a GPU and with the published weights is verified for two checkpoints (8B Instruct and the distilled 8B `nfe4`), on one GPU model, one row and the registered prompts and settings only ([Validation](../validation/published-ports.md#nemotron-labs-sigma-8b-against-the-publishers-code-on-the-published-weights)); not for the other ten.
- Positions: a call is refused when a position id is outside `0 .. original_max_position_embeddings - 1` or when the cache and the call together hold more than `original_max_position_embeddings` positions (16384 in the published networks; a configuration with a `max_position_embeddings` above it is refused). Positions between `max_position_embeddings` and the original context are taken: the publisher's generation has no check of the context, denoises whole blocks and cuts the returned tokens, so its last block can run past `max_position_embeddings` (a 4080-token prompt and 16 new tokens on a 4096-position model make a call that reaches position 4111). The publisher computes its rotary angles from the position ids without a table, and scales each query by `1 + 0.1 log(1 + floor(slot / 16384))` of its slot in its cache, where Ministral 3 takes the position id; below the original context both scalings are 1, and the setting `tiny-one-copy-past-context` checks a block past `max_position_embeddings`. Above it they can differ, and the port refuses. The publisher's unguided call of a block takes slots after its cache too; the port's call of the block alone has no cache, so it is bounded by its own positions only, and the conditional call of the same block, which has the cache, is refused first.
