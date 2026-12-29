# Nemotron-Labs-Diffusion

This page covers the port of Nemotron-Labs-Diffusion's network in its diffusion and autoregressive modes, how the port differs from the publisher's code, and the sampler that follows the publisher's generation routine.

Status: implemented (since 0.1.1; the class `NemotronLabsDiffusionModel` since 0.4.0): the network, loading, the autoregressive mode (since 0.3.0: the port under a causal attention structure), and logits that match the publisher's network for 8B Instruct. The comparisons in this paragraph and under [Generation](#generation) were made with the `DiffusionLanguageModel` of the time; what was repeated with `NemotronLabsDiffusionModel` is in [The published weights](../validation/models-and-methods.md#the-published-weights) and under [`generate`](#generate). For 0.5.0 the network, the sampler and the present `generate` were compared again with the publisher's recorded outputs of 8B Instruct, on the CPU in float32 only, and every comparison passed ([the evidence](../validation/published-ports.md#evidence-nemotron-labs-diffusion-8b-instruct)). Implemented since 0.3.0: `NemotronDiffusionSampler`, which follows the publisher's generation routine, with an optional cache of the clean prefix. GPU, confirmation set: fail. Under the GPU criterion fixed after the exploratory set, 3 of the 18 forms of its 9 primary runs (11 single-row runs of 8B Instruct in bfloat16 on one GPU model) were not accepted: `countdown-card-256` in both forms and `countdown-count-256` uncached, each with a decision that differs under teacher forcing at a top-k order respect outside the near-tie bounds. An investigation after the verdict, which leaves it unchanged, showed for the replayed calls that the cached form's differences come from the attention kernel, a bfloat16 rounding of equivalent computations; in the uncached form the cause was not isolated, and the differences are consistent with bfloat16 rounding ([Validation](../validation/published-ports.md)). Tokens were equal in 10 cached and 9 uncached of its 11 runs, and no teacher-forced or paired call's logits were bit for bit equal. GPU, second confirmation set (fixed after the port was changed to pass its attention structure through transformers' own mechanisms): pass in the cached form. In its 12 fixed primary runs (single-row runs of 8B Instruct in bfloat16 on one GPU model, on three prompts not run before), every paired call of the cached form was bit for bit equal to the routine's, and the tokens and corrected call counts were equal. The uncached form was not judged: its tokens were equal, but 4 of its 12 primary runs are not classed as matching, and the earlier two-sided GPU criterion, applied to this set, does not accept the uncached form of one run ([Validation](../validation/published-ports.md)). Two fixed CPU sets, each of 16 single-row runs of the 8B Instruct checkpoint on CPU in float32. CPU, first set: fail: tokens and corrected call counts matched the publisher's routine in both sampler forms, but the strict bitwise criterion set before the runs was not met in two runs. CPU, second set (fixed after the port's change for one-position cached calls): pass: every paired call of the cached form was bit for bit equal to the routine's, and tokens and corrected call counts matched in both sampler forms. Two of the 16 runs had been replayed in development before the set was fixed and are not independent evidence; the other 14 runs use four prompts not previously run. GPU, exploratory set (run before the criterion, no verdict): in 11 single-row runs, behaviour matched in 7 cached and 9 uncached runs; one cached run was numerically explained, 3 cached and 2 uncached runs were unexplained, tokens differed in one run, and no teacher-forced or paired call's logits were bit for bit equal ([below](#generation)). The results on published weights on this page are from the code of 0.4.0 or earlier and are not repeated yet for 0.5.0 ([what this means](../validation/published-ports.md#the-known-checkpoints-status-and-evidence)).

Nemotron-Labs-Diffusion (NVIDIA, 2026; technical report "Nemotron-Labs-Diffusion: A Tri-Mode Language Model Unifying Autoregressive, Diffusion, and Self-Speculation Decoding") is a Ministral 3 network trained further with an autoregressive (AR) loss and a blockwise diffusion loss. The same weights run both as AR (causal attention) and as diffusion (bidirectional attention), only by changing the direction of attention. The publisher's code switches the direction with an attribute of each attention layer.

## The model

`NemotronLabsDiffusionConfig` (`model_type` `"nemotron_labs_diffusion"`) and `NemotronLabsDiffusionModel`, in `dlmkit.models`, read the published files as they are. The backbone is `encoder` (transformers' `Ministral3Model`) and the output layer `diffusion_head`. The method is `nemotron_diffusion_method()`. [The guide](../guides/train-and-sample.md#10-nemotron-labs-diffusion) has an example.

- **The configuration.** A `Ministral3Config` with `mask_token_id` and `is_causal` (only `False`), with the publishers' fields read, refused unless at the published value, or ignored, as for Dream; `tie_word_embeddings=True` is accepted with transformers' meaning. As for Dream, the file's dtype is the default precision.
- **Causal calls.** The network takes an attention structure, position ids and, with the `"default"` and `"yarn"` rotary embeddings, the cache of a clean prefix. A causal structure gives the autoregressive mode. During such a call the network sets `config.is_causal` and restores it afterwards, so do not use the model or its configuration object from another thread meanwhile.
- **The tokenizer.** `AutoTokenizer.from_pretrained(...)` reads the published files without remote code. On the 8B Instruct files it gave the publisher's recorded token ids for the chats and prompts compared.

### The end-of-sequence id of the Base models

`nemotron_diffusion_sampler()` has the values of the example call on the 8B model's card, with the end-of-sequence id 11 of the **Instruct** models. The published Base models' id is 2. That sampler does not use a Base model's own end-of-sequence token as its stopping rule: a generated 2 does not end the output. It stops instead at a generated 11, if one occurs with no mask token left at an earlier generated position. Nothing reports this, because a sampler does not read the model's configuration. Pass the configuration's id:

```python
from dlmkit.methods import nemotron_diffusion_sampler
from dlmkit.models import NemotronLabsDiffusionConfig

base = NemotronLabsDiffusionConfig(eos_token_id=2)  # as in a Base model's file
assert nemotron_diffusion_sampler().eos_token_id == 11
sampler = nemotron_diffusion_sampler(
    eos_token_id=base.eos_token_id, pad_token_id=base.eos_token_id
)
assert sampler.eos_token_id == sampler.pad_token_id == 2
```

`pad_token_id` is written after each row's end; the publisher's routine has no such id. Read the sampler output's `lengths` for the ends. [`generate`](#generate) and the class's own `default_sampler()` take the id from the model's configuration and are not affected.

### `generate`

`NemotronLabsDiffusionModel.generate` runs `nemotron_diffusion_sampler()` with `nemotron_diffusion_method()`, the defaults that the class declares with the mask token and the end-of-sequence id of the model's configuration. It returns the tokens of `sampler.sample(model, ...)` with the same generator state, cut where the longest row ends:

```python
import torch

from dlmkit.models import NemotronLabsDiffusionConfig, NemotronLabsDiffusionModel
from dlmkit.samplers import NemotronDiffusionSampler

torch.manual_seed(0)
model = NemotronLabsDiffusionModel(
    NemotronLabsDiffusionConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        eos_token_id=2,
    )
).eval()
prompt = torch.tensor([[5, 6, 7], [8, 9, 10]])  # prompts of one length

output = model.generate(
    prompt, max_new_tokens=8, block_length=4, return_dict_in_generate=True
)
assert output.sequences.shape[1] == output.lengths.max() <= 3 + 8
answers = [row[3:end] for row, end in zip(output.sequences, output.lengths)]

# The same with the sampler, whose method can be left out too.
sampler = NemotronDiffusionSampler(
    4, threshold=0.9, eos_token_id=2, pad_token_id=2, use_cache=True
)
sampled = sampler.sample(model, prompt_ids=prompt, seq_len=3 + 8)
assert torch.equal(sampled.tokens[:, : output.lengths.max()], output.sequences)
assert sampled.nfe == output.nfe
```

Without `return_dict_in_generate`, the tokens alone are returned.

| `generate` | `NemotronDiffusionSampler` and `sample` | The publisher's `generate` | Default (the publisher's method's) |
|---|---|---|---|
| `input_ids` | `prompt_ids` | `prompt_ids` | required |
| `attention_mask` | `attention_mask` | none | none; one that marks padding is refused |
| `max_new_tokens` | `seq_len` − prompt length | `max_new_tokens` | required (required) |
| `block_length` | `block_length` | `block_length` | 32 (required) |
| `threshold` | `threshold` | `threshold` | 0.9 (no threshold) |
| `threshold=False` | `threshold=None` | `threshold=None` | |
| `temperature` | `temperature` | `temperature` | 0 (0) |
| `eos_token_id` | `eos_token_id` | `eos_token_id` | the configuration's: 2 in the Base models, 11 in the Instruct ones |
| `pad_token_id` | `pad_token_id` | none | the end-of-sequence id, or the first of several |
| `use_cache` | `use_cache` | none (it always caches) | `True` |
| `generator` | `generator` | none (torch's global generator) | torch's default generator |

- **Defaults.** Blocks of 32 and a threshold of 0.9 are the values of the example call on the 8B model's card, as in `nemotron_diffusion_sampler()`, and not the defaults of the publisher's method, which requires a block length and has no threshold. `None` means the default for every setting, so revealing by count, `None` for the sampler and the publisher, is `threshold=False` here.
- **The length.** `max_new_tokens` is required, as in the publisher's method, and is a whole number of blocks: with the default block length, a multiple of 32. (The publisher's two other routines, autoregressive and self-speculative, have a default of 128, and the card's example asks for 512.)
- **What it returns.** The prompts and the generated tokens. With `return_dict_in_generate=True`, a `dlmkit.models.DiffusionGenerateOutput` (a `ModelOutput`) with `sequences`, `lengths` (where each row ends, the prompt included), `nfe` and `num_masked` (per row, the generated positions that still hold the mask token).
- **The end of a row.** A row ends one past its first generated end-of-sequence token; one in the prompt does not count. The positions of a row that ended before the longest one hold `pad_token_id`. A mask token left before the end-of-sequence token keeps the row from ending: it has the full length, and `num_masked` is not 0. The publisher's method stops there. If the configuration has no end-of-sequence id and none is given, no row ends early and `lengths` is `None`. To run without the rule although the configuration has an id, use a sampler.
- **The count.** `nfe` is the number of calls the model received, the one on the prompt included, as from the sampler. For one row whose choices are the publisher's, it is the publisher's count, or one fewer when the end-of-sequence token is the first position of a block of more than one, drawn from the call before the block: the publisher's method still makes a call on that block. With a mask token left before the end-of-sequence token there is no such relation, because `generate` goes on.
- **Not taken.** `causal_context`, `max_thinking_tokens` and `end_think_token_id`, the publisher's other arguments, raise `TypeError`, whatever their value. Prompts of different lengths are not supported: neither `generate` nor the sampler takes padding (`IncompatibleComponentsError`).
- **It is not transformers' `generate`.** The model does not derive from `GenerationMixin`, which the publisher's class does: `can_generate()` is false, and no `generation_config` is read, attached or saved. A `generation_config.json` beside the weights, as in the published repositories, is ignored. Arguments of transformers' that are not in the table (`generation_config`, `max_length`, `do_sample`, `logits_processor`, `streamer`, ...) raise `TypeError`. The `generation_config.json` of the six published checkpoints was read once, from local copies: it holds token ids, a version and `use_cache: false`, none of the values above but the end-of-sequence id, which is the configuration's.
- **Another method or sampler.** `generate` takes neither: call `sampler.sample(model, method=method, ...)`. Whether the weights were trained with the default method is not checked.
- **Subclasses.** A subclass that overrides `forward` does not generate until it declares `default_method` and `default_sampler` again (`TypeError`).
- **Wrapped models.** A PEFT `PeftModel` with LoRA adapters, made without a `task_type`, hands `generate` to the model inside, which has the adapters in its layers. With `task_type="CAUSAL_LM"`, PEFT expects a `prepare_inputs_for_generation`, which this model does not have, and fails when it wraps the model. To read an adapter that was saved with that task type, clear it: `config = PeftConfig.from_pretrained(directory)`, `config.task_type = None`, `PeftModel.from_pretrained(model, directory, config=config)`. `DataParallel` and `DistributedDataParallel` have no `generate`: call `sampler.sample(wrapper, ...)`, which goes through the wrapper; `generate` of the model inside bypasses it.
- **Checked** on small random models on the CPU (`tests/models/test_nemotron_generate.py`): the tokens up to the cut, `nfe`, `lengths`, `num_masked` and the generator's state are those of the sampler, bit for bit, for one row and for two that end at different places. One row was also compared with a reference written from a description of the publisher's routine. The same tests, with those of the refused arguments, `can_generate()` and saving, also pass with transformers 5.24.0, the lower bound.
- **Compared with the publisher's routine** on the published 8B Instruct weights, on the CPU in float32: in 16 recorded runs of one row the ids up to and including the first end-of-sequence token are the routine's, and `nfe` is its count corrected by the rule above ([the evidence](../validation/published-ports.md#evidence-nemotron-labs-diffusion-8b-instruct)).
- **Not verified:** this `generate` on a GPU or in bfloat16, and on the published weights of the other checkpoints. Up to 0.4.0 the class had another `generate`, with the publisher's arguments, return value and count, over the same sampler. That one returned the publisher's recorded ids and count on the published 8B Instruct weights, one row each, in 16 runs on the CPU in float32 (64 new tokens at most; 15 at temperature 0 and one at 0.5) and 12 on a GPU in bfloat16 (at most 128 or 256 new tokens, all at temperature 0), with block lengths 1, 2, 8 and 32. The 16 runs on the CPU are those repeated with this one; the 12 on a GPU were not repeated.

## The network

**Network correspondence.** The publisher's network (`modeling_ministral.py` and `modeling_nemotron_labs_diffusion.py`) is a copy of transformers' Ministral3 with the switch of attention direction and the output layer `diffusion_head` added. The port uses transformers' own `Ministral3Model` with `config.is_causal = False` (the configuration defines it so; another value is not supported). It masks padding keys and counts positions from the first valid token of each row, which the publisher's diffusion mode does not do (it discards `attention_mask`); agreement on padded inputs and on inputs longer than 16384 positions is not verified, and the table of the other differences, and why each does not affect the numbers, is in [Design notes](../concepts/internals.md#nemotron-labs-diffusion-network-correspondence).

The `attention_mask` of the port's call ([Calling a network](../concepts/model.md#calling-a-network)) is either a `[B, L]` padding mask or a `[B, 1, L, L]` structured mask (True where a query may attend to a key), with the same `B` and `L` as the input `[B, L]`. Other dimensions and shapes (including broadcasting across rows) are rejected. The values must be bool, or integers or floats that are only 0 and 1; other values, such as additive masks (negative values), are rejected (both with `ValueError`). The value check examines all the values of the mask on every call, but a bool mask skips this check, so a structured mask that is reused over many calls is better passed as bool.

A structured mask is passed to attention as an additive bias (0 where attention is allowed, the minimum of the activation dtype elsewhere), and the positions are `0 .. L - 1`. It is made a bias because transformers' eager attention only adds a 4-dimensional mask to the scores, and a bool mask would not exclude the forbidden keys (a test checks that SDPA and eager give the same result). With attention implementations other than SDPA and eager (FlexAttention, FlashAttention and others), a structured mask is rejected. The bias's dtype, like that of transformers' own masks, is the dtype of the parameters (the input embeddings), even under autocast. Two structures are given with transformers' own mechanisms instead (since 0.3.0), decided from the mask the network receives (padding included), every row of the batch alike: a structure that allows every key is given as no mask, the backbone's bidirectional call (for one new position after a cache, the call transformers' own decoding makes); a causal one over more than one position (row `i` allows the keys up to its own position, after any cached ones) with consecutive positions is given as no mask with transformers' per-call `is_causal=True`, so that transformers handles the causality itself: under SDPA the attention runs causally without a mask when nothing is cached, and with a boolean causal mask that transformers builds after cached positions; under eager attention transformers builds an additive causal mask. Every other structure keeps the bias, and so does any structure when `sliding_window` or `attention_chunk_size` is set or a layer type other than full attention is configured, since the backbone given no mask would then restrict attention by itself. A configuration that is causal by itself (`config.is_causal` true; the ports define it as False, and their configurations refuse True when they are built; a value set afterwards, by assignment or by a loading keyword, is not checked) keeps the bias for every structure of more than one query position, since no mask would then attend causally; one query position attends to every key either way. In SDPA, no mask also lets transformers keep the grouped key and value heads (`enable_gqa`) rather than repeat them, as for the prompt and block calls of the publisher's generation routine. For the same inputs and cache, the keys attended and the mathematical computation are unchanged, while the attention kernel, and with it the rounding, may change; on small random networks on the CPU the outputs were bit for bit those of the bias (float32 and bfloat16, SDPA and eager). `is_causal` sets the configuration's `is_causal` for the duration of the backbone's call (transformers restores it afterwards, also when the call raises), so a network must not be called again while such a call runs: not from another thread, not from inside the call (a hook or callback), and not through another network that shares its configuration object. DLMKit itself does none of these.

Every query row of a structured mask must allow attention to at least one key (its own, for example). The output of a row that attends to no key is undefined, as with transformers' additive masks (all keys get the same minimum and are attended to uniformly, and in eager float16 it can be NaN); it is not rejected.

One call of the publisher's block decoding (the prefix is run with causal attention and stored in the cache, and the block attends bidirectionally to the cache and to itself) is mathematically the same as one pass over the whole sequence with a mask that is causal on the prefix and all True on the rows of the block. But the shapes of the matrices differ, so it does not match bit for bit (the agreement paragraph below records the difference). To reproduce the same call bit for bit, call the port's backbone `model.encoder` twice with transformers' cache (`DynamicCache`) and the forward argument `is_causal` (`is_causal=True` for the prefix, `is_causal=False` for the block). This is transformers' mechanism as it is.

**The cache of a clean prefix** (since 0.2.9). The port declares `"prefix_cache"` under the rotary embeddings `"default"` and `"yarn"` (the six published models use `"yarn"`, with the factor fixed by the configuration), so `method.bind(model).predict(state, cache=..., commit_until=...)` and `BlockDiffusionSampler(use_cache=True)` take it ([The cache of a clean prefix](../concepts/attention-structure.md#the-cache-of-a-clean-prefix)). Its call takes `cache`, a `DynamicCache` holding `p` positions, with a `[B, 1, q, p + q]` boolean mask (made the same additive bias as a square one) or a `[B, p + q]` padding mask; the positions default to `p .. p + q − 1`. The port passes the cache to `Ministral3Model` as `cache`. The query scaling of Ministral 3 depends only on each query's own position, so it does not change cached keys. Under another rotary embedding the port does not declare it and a call with a `cache` raises `ValueError`, as does a cache with `p > 0` whose number of layers is not `num_hidden_layers`. On small random networks on the CPU, the publisher's form (a causal prefix, then a block that attends to it and to itself) through `predict` agrees with the uncached prediction of the same state, and the port's two calls with the rectangular mask give the bits of the `is_causal` form above ([Validation](../validation/mechanisms.md#the-cache-of-a-clean-prefix)). The cached path was subsequently compared with the publisher's generation calls on the 8B Instruct checkpoint in CPU float32; the strict CPU criterion failed in two of 16 runs ([Validation](../validation/published-ports.md)). The sampler that follows the publisher's decoding ([below](#generation)) takes it with `use_cache=True` (since 0.3.0).

**Autoregressive mode.** The publisher's code keeps one model and switches the direction of its attention for the autoregressive mode (a per-layer attribute, with its own generation loop); it has no causal-language-model entry. The port does the same: the autoregressive mode of the same weights is the port's network under a causal attention structure, a `[B, 1, L, L]` mask where row `i` allows the positions up to `i` (or `DiffusionState.attention_structure` through `predict`). The port gives such a structure to transformers as its own causal call (`is_causal=True` without a mask). On the 8B Instruct checkpoint in float32 on the CPU, this call gives the publisher's AR-mode logits bit for bit on the recorded input ([Validation](../validation/published-ports.md)).

For transformers' autoregressive `generate` (with its cache) or a model shaped like `AutoModelForCausalLM`, build transformers' `Ministral3ForCausalLM` from the model's configuration and load the model's weights into it, with two prefixes renamed: `encoder.` to `model.`, and `diffusion_head.` to `lm_head.`. The configuration drops `model_type` and `architectures` (the port's), `is_causal` (False in the port, which would make the causal model attend bidirectionally) and `mask_token_id` (not a field of Ministral 3), and `use_cache` (False in the port, so that `generate` uses the cache by default). The new model is built in float32 on the default device, and `load_state_dict(..., strict=True)` checks the names and shapes but not the dtype or the device, so move it to the model's dtype and device before loading. The weights are copied: until the port is deleted, two sets of weights are in memory (for the 8B models in bfloat16, about 16 GB each). The example runs on a tiny random network in bfloat16, and its logits are those of the port's causal call; it has not been run on the published weights.

```python
import torch
from transformers import Ministral3Config, Ministral3ForCausalLM

from dlmkit.models import NemotronLabsDiffusionConfig, NemotronLabsDiffusionModel

# A tiny random network stands in for a published one.
torch.manual_seed(0)
model = NemotronLabsDiffusionModel(
    NemotronLabsDiffusionConfig(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
)
model = model.to(torch.bfloat16).eval()
ids = torch.randint(0, 100, (2, 12))
batch, length = ids.shape

# The autoregressive mode: the port under a causal attention structure (row i
# attends to the positions up to i).
causal_structure = torch.ones(length, length, dtype=torch.bool).tril()
with torch.no_grad():
    logits = model(
        input_ids=ids,
        attention_mask=causal_structure.expand(batch, 1, length, length),
    ).logits

# transformers' causal language model on the same weights, for its generate:
# the configuration without the fields Ministral3Config does not have or that
# would make it bidirectional, and the weights under Ministral 3's names.
fields = model.config.to_dict()
for key in ("model_type", "architectures", "is_causal", "mask_token_id", "use_cache"):
    del fields[key]
weights = {
    name.replace("encoder.", "model.", 1).replace(
        "diffusion_head.", "lm_head.", 1
    ): value
    for name, value in model.state_dict().items()
}
# The new model is built in float32 on the default device: give it the port's
# dtype and device before loading (load_state_dict copies values into the
# existing parameters and checks neither).
causal = Ministral3ForCausalLM(Ministral3Config(**fields))
causal = causal.to(device=model.device, dtype=model.dtype)
causal.load_state_dict(weights, strict=True)
causal.eval()
assert next(causal.parameters()).dtype == torch.bfloat16
with torch.no_grad():
    assert torch.equal(causal(input_ids=ids).logits, logits)
out = causal.generate(ids[:1, :4], max_new_tokens=4, do_sample=False)
```

The diffusion mode, the block decoding and the autoregressive mode on the published 8B Instruct weights (downloads about 16 GB in bfloat16):

```python downloads
import torch
from transformers import AutoModel, AutoTokenizer

import dlmkit.models  # registers NemotronLabsDiffusionModel with AutoModel

repository = "nvidia/Nemotron-Labs-Diffusion-8B"
# The pinned revision: the files that were compared with the publisher's.
revision = "16c67f0560b912e93e0cabb6e0c4f5c3086d95fc"
model = AutoModel.from_pretrained(repository, revision=revision, dtype=torch.bfloat16)
model = model.to("cuda").eval()
tokenizer = AutoTokenizer.from_pretrained(repository, revision=revision)
text = tokenizer.apply_chat_template(
    [{"role": "user", "content": "What is the capital of France?"}],
    add_generation_prompt=True,
    tokenize=False,
)
prompt = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"]

# The diffusion mode: the network attends bidirectionally; the output at a
# position is the prediction for that position.
mask_id = model.config.mask_token_id
canvas = torch.cat([prompt, torch.full((1, 32), mask_id)], dim=1).to("cuda")
with torch.no_grad():
    logits = model(input_ids=canvas).logits

# A causal prefix and a block that attends to every position, as in the
# publishers' block decoding (computed in one pass).
length, prefix = canvas.shape[1], prompt.shape[1]
allowed = torch.ones(length, length, dtype=torch.bool, device="cuda").tril()
allowed[prefix:] = True
with torch.no_grad():
    block = model(input_ids=canvas, attention_mask=allowed[None, None])

# The autoregressive mode of the same weights: the network under a causal
# attention structure; the output at a position predicts the next token.
length = prompt.shape[1]
causal = torch.ones(length, length, dtype=torch.bool, device="cuda").tril()
with torch.no_grad():
    next_logits = model(
        input_ids=prompt.to("cuda"), attention_mask=causal[None, None]
    ).logits[:, -1]
print(tokenizer.decode(next_logits.argmax(-1)))
```

**Configuration.** `NemotronLabsDiffusionConfig` sorts every field of the published `config.json` into fields that are read, fields that are rejected unless they hold the publisher's value (`dlm_paradigm` other than `"bidirectional"`, `attention_bias`, `mlp_bias`, `sliding_window`), and fields that are ignored because they do not concern the network (the training loss weights, the training block length, `attn_implementation`, `use_cache`, `torch_dtype` and so on). `"block_diff"` of `dlm_paradigm` attends, in the publisher's code, with FlexAttention's two-stream training mask, so it is rejected. `pad_token_id` is set to None because the published configuration does not have it (the default 11 of `Ministral3Config` is Instruct's end-of-turn token, and it would become the embedding's `padding_idx` and receive no gradient).

**Names and sizes.** The six known checkpoints are `"nemotron-labs-diffusion-{3b,8b,14b}-{base,instruct}"` ([Known checkpoints](loading.md#known-checkpoints)), and the Instruct repositories on the Hub have no suffix (`nvidia/Nemotron-Labs-Diffusion-8B`). Each is pinned to the revision that was read. The publisher's code in the six repositories has the same MD5, and the `config.json` files differ only in:

- shape (3B: width 3072, 26 layers; 8B: 4096, 34 layers; 14B: 5120, 40 layers, `rope_theta` 1e9);
- the Base lengths (3B-Base and 8B-Base have `max_position_embeddings` 4096 and a YaRN `factor` of 0.25; 14B-Base is the same as Instruct);
- `eos_token_id` (2 for Base, 11 for Instruct).

transformers warns about a `factor` below 1, but the table has the same values in 5.0.0 and 5.26.0. Agreement with the publisher's network was checked only for 8B Instruct; the other five are not verified (their weights were not downloaded). The tokenizer is read with `AutoTokenizer` or `PreTrainedTokenizerFast` (there is no `auto_map`, and the publisher's code is not needed). The mask token 100 is registered as `<SPECIAL_100>`.

**Agreement.** For 8B Instruct on four short recorded inputs in float32 on the CPU (two for the diffusion mode, one of 16 tokens for the AR mode, one for the block call), the diffusion and AR modes and the two-call form with the cache match the publisher's logits bit for bit, and the one-pass form with the structured mask matches in the argmax, with differences of at most 5.36e-6 on 32 fixed coordinates; there is no record of a comparison in bf16 on the GPU ([Validation](../validation/published-ports.md)).

**Method.** `nemotron_diffusion_method()` is `MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), 100)`, `SoftmaxParameterization()` and `MDLMObjective(UniformTimeSampler(eps=1e-3, low_discrepancy=False))`. The objective expresses with existing components the training loss of `"bidirectional"` in the published code (LLaDA's form: masked fraction `p = (1 - 1e-3) t + 1e-3`, the cross-entropy at masked positions weighted by `1 / p`), and is the same as that of `llada_method()`. The technical report's training objective is expressed with `BlockDiffusionObjective`'s options (since 0.3.0):

- The technical report's training objective `L = L_AR + α L_diff` (`α = 0.3`, equation 3). `L_diff` is the blockwise diffusion loss (equation 2), computed in one forward pass over the concatenation of the noisy sequence and the clean sequence, with a mask that is bidirectional inside a noisy block, blockwise causal towards the clean prefix and causal inside the clean sequence, and added to the AR loss of the same forward pass. It is `BlockDiffusionObjective(block_size, UniformTimeSampler(eps=1e-3, low_discrepancy=False), clean_stream="causal", time_per="row", ar_weight=1.0, diffusion_weight=0.3)` with `SoftmaxParameterization` (the method's), passed as `objective`; [Block diffusion](../concepts/block-diffusion.md#a-causal-clean-stream-and-the-autoregressive-term) describes the options and lists the differences from the publisher's training: each term is normalised by its own counted tokens, `0.3 · D / N + A / M` (the publisher's training step, in Megatron-Bridge at commit `d88be3081f5cc3ddeb3e7c62bb28cd758641a79f`, returns `0.3 · D' + A'` with the count of masked and AR positions together, `n_masked + n_AR`; Megatron-LM's schedule at the pinned `d6679f488a4091ed5fd2622cc3aadf08bb402569` divides the sum by the count per micro-batch when `calculate_per_token_loss` is off, and otherwise passes the summed counts to a gradient finalisation that was not read, nor was which setting the publisher used; the report's equation 5 describes global token averaging. If the sum is divided by the count, the terms' relative weight is the same as here only when `M = N`, and differs by the factor `M / N` otherwise), the AR term counts only scored positions, the query scaling of Llama 4's attention is computed from each half's positions, and the masked fractions per data-parallel rank are left to the training's seeds. A model trained with it is generated from with `NemotronDiffusionSampler`, whose prefix calls are causal as this clean stream is (no sampler checks the pairing).
- Two-stage training (AR only, then both) is not built in; each stage can be run with its own weights (`diffusion_weight=0` for AR only; the noisy half is still computed).

## Generation

Status: implemented (since 0.3.0), without and with the cache of the clean prefix. Compared with the publisher's routine on two fixed CPU sets, each of 16 single-row runs of the 8B Instruct checkpoint on CPU in float32. GPU, confirmation set: fail. Under the GPU criterion fixed after the exploratory set, 3 of the 18 forms of its 9 primary runs (11 single-row runs of 8B Instruct in bfloat16 on one GPU model) were not accepted: `countdown-card-256` in both forms and `countdown-count-256` uncached, each with a decision that differs under teacher forcing at a top-k order respect outside the near-tie bounds. An investigation after the verdict, which leaves it unchanged, showed for the replayed calls that the cached form's differences come from the attention kernel, a bfloat16 rounding of equivalent computations; in the uncached form the cause was not isolated, and the differences are consistent with bfloat16 rounding ([Validation](../validation/published-ports.md)). Tokens were equal in 10 cached and 9 uncached of its 11 runs, and no teacher-forced or paired call's logits were bit for bit equal. GPU, second confirmation set (fixed after the port was changed to pass its attention structure through transformers' own mechanisms): pass in the cached form. In its 12 fixed primary runs (single-row runs of 8B Instruct in bfloat16 on one GPU model, on three prompts not run before), every paired call of the cached form was bit for bit equal to the routine's, and the tokens and corrected call counts were equal. The uncached form was not judged: its tokens were equal, but 4 of its 12 primary runs are not classed as matching, and the earlier two-sided GPU criterion, applied to this set, does not accept the uncached form of one run ([Validation](../validation/published-ports.md)). GPU, exploratory set (run before the criterion, no verdict): in 11 single-row runs, behaviour matched in 7 cached and 9 uncached runs; one cached run was numerically explained, 3 cached and 2 uncached runs were unexplained, tokens differed in one run, and no teacher-forced or paired call's logits were bit for bit equal. The strict criterion, set before the runs, requires every paired call of the cached form to be bit for bit equal. CPU, first set: fail. Tokens and corrected call counts matched the publisher's routine in both sampler forms; the strict criterion was met in 14 runs, and in the two runs with `block_length = 1` only the call on the prompt was bit for bit equal; the failure was traced afterwards to a rounding difference between the two transformers releases used, and the recorded result is unchanged. CPU, second set: pass. It was fixed after the port was changed to pass a cached call of one position that may attend to every key to attention without a mask; in all 16 runs, seven of them with `block_length = 1` (two of those had been replayed in development before the set was fixed), every paired call of the cached form was bit for bit equal to the routine's, and tokens and corrected call counts matched in both sampler forms ([Validation](../validation/published-ports.md)). The exploratory GPU set has no verdict; the GPU criterion was fixed after it, and the confirmation set, run under that criterion, failed; the second confirmation set, run under its own criterion fixed before it, passed in the cached form, with the uncached form not judged ([Validation](../validation/published-ports.md)). Beyond those runs, what exists is tested on the CPU with small randomly initialised models (below).

The publisher's diffusion decoding (`generate` of `modeling_nemotron_labs_diffusion.py` in the weight repository, at the pinned revision, with its default `causal_context=True`, which the model card's call uses) runs the prompt causally and keeps it in a key-value cache, takes the first token of a block (its seed) from the prediction at the last position, reveals the rest of the block with bidirectional calls that read the cache, in confidence order and optionally with a threshold, then runs the block causally to keep it in the cache and to take the next block's seed, and stops at EOS. DLMKit does not copy the publisher's generation code (its licence for code is not established); the sampler is written from a description of what that code does.

`NemotronDiffusionSampler(block_length, *, threshold=None, temperature=0.0, eos_token_id=None, pad_token_id=None, use_cache=False)` (`dlmkit.samplers`, registered as `nemotron_diffusion`) is that procedure as a sampler that owns its loop. The canvas is a prompt of `P ≥ 1` tokens, a prefix of the same length in every row (no padding: the routine takes none), followed by blocks of `block_length` positions aligned to the prompt's end; `L − P` must be a whole number of blocks. Every prediction comes from the bound method's `predict` on the tokens `0 .. n − 1`, the positions `0 .. n − 1`, one time per row and an attention structure. The calls are of three kinds:

| Call | State | Structure | Output read |
|---|---|---|---|
| The prompt call | `x[:, :P]` | causal (lower triangular) | the last position: the first block's seed |
| A block call (block `lo .. hi − 1`) | `x[:, :hi]` | causal over the positions before `lo`; every position of the block attends to `0 .. hi − 1` | the block's positions: the reveal |
| The causal call after a block, when another follows | `x[:, :hi]` | causal | the last position: the next block's seed |

Each call computes in one pass what the routine computes with the cache (the same in exact arithmetic; the matrices have other shapes, so not necessarily bit for bit; [above](#nemotron-labs-diffusion)). The model time is 0 for the causal calls and, for a block call, the schedule's time at the masked fraction of the positions to generate (as for `LLaDASampler`); the network does not read it.

- **The seed.** The argmax of the logits at temperature 0; otherwise one draw from `softmax(logits / temperature)` in the logits' dtype (`torch.multinomial`). It is chosen from the whole vocabulary, so it may be the mask token; the position then stays masked for the block calls, as in the routine.
- **The reveal** is `dlmkit.functional.remasking.llada_step` on the block's logits `[B, block_length, V]`: candidates by the argmax (with Gumbel scores from float64 uniforms at a positive temperature), confidence the candidate's probability under the softmax in the logits' dtype. Without a threshold, the block's masks at its start (after the seed) are split over `block_length` calls as LLaDA splits them. With `threshold`, each call ranks every masked position of the row's block with one `torch.topk`, reveals the first whatever its confidence and drops each later one whose confidence is below the threshold (`confidence < threshold`). A candidate that is the mask token leaves its position masked.
- **The end of a block.** Before each block call, the loop goes to the next block when no row's block holds a mask; a block takes at most `block_length` calls. Masks left after the last call (a mask seed, or a mask candidate) stay for the rest of the run, as in the routine.
- **Draws** come from the `generator` given, in the routine's order: the prompt call's seed, the Gumbel uniforms of each block call (temperature above 0), each causal call's seed (the routine also draws a seed after its last block, where the sampler makes no call). At temperature 0 nothing is drawn.
- **Stopping.** With `eos_token_id` (and `pad_token_id`, required with it), rows end at the end-of-sequence rule of ["Variable-length output"](../concepts/samplers.md#variable-length-output): a row ends one past its first generated EOS once every generated position before it holds a token that is not the mask (a seed or a revealed token never changes). The rule is read after every call that changes the tokens (the seed's placement included); ended rows are not frozen, and the loop stops once every row has ended. `eos_token_id=None` (the default) means no rule; the routine uses the configured EOS (11 for the Instruct models) when given none, so pass it to stop as the model card does. `num_masked` counts the masks left at the generated positions (before each row's end, with the rule).
- **The prediction field.** The sampler reads `logits` (`SoftmaxParameterization` provides them). It assumes, without being able to check it, that under the causal structure the network's output at position `i` is the raw logits of the token at `i + 1`, and that `logits` is that output unchanged. That holds for the published weights (trained by the publisher with an autoregressive loss too) with `SoftmaxParameterization`; another network that takes the structures, or the port with random weights, runs without an error and gives meaningless seeds.
- **No step form.** `scheduler(model, method=method)` raises `ValueError`: the number of calls depends on the data, and the generic loop cannot skip planned entries ([The step-form protocol](../concepts/samplers.md#the-step-form-protocol)).
- **The cache.** Off by default: every call recomputes the prefix. `use_cache=True` keeps the clean prefix's keys and values between calls ("The cached form" below).
- The model card calls the routine with `block_length=32`, `threshold=0.9`, 512 new tokens and the tokenizer's EOS; the corresponding sampler is `nemotron_diffusion_sampler()` for the Instruct models, with the cache, and `seq_len` the prompt's length plus 512. The padding id may be any id other than the mask token; the preset uses the EOS id.

```python
import torch

from dlmkit.methods import nemotron_diffusion_method
from dlmkit.models import NemotronLabsDiffusionConfig, NemotronLabsDiffusionModel
from dlmkit.samplers import NemotronDiffusionSampler

# A tiny network with random weights: the calls run, the tokens mean nothing.
config = NemotronLabsDiffusionConfig(
    vocab_size=128,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=8,
    mask_token_id=100,
)
model = NemotronLabsDiffusionModel(config).eval()
sampler = NemotronDiffusionSampler(4, threshold=0.9, eos_token_id=11, pad_token_id=11)
prompt = torch.tensor([[1, 5, 6], [1, 7, 8]])
out = sampler.sample(
    model,
    method=nemotron_diffusion_method(),
    prompt_ids=prompt,
    seq_len=3 + 12,
    generator=torch.Generator().manual_seed(0),
)
assert out.lengths is not None and out.nfe <= 1 + 3 * 4 + 2
texts = [row[:end].tolist() for row, end in zip(out.tokens, out.lengths)]
```

**The cached form.** With `use_cache=True`, every call keeps the state of the table above and passes a transformers `DynamicCache`, which the sampler creates for the run and drops at its end, to `predict(state, cache=..., commit_until=...)` ([The cache of a clean prefix](../concepts/attention-structure.md#the-cache-of-a-clean-prefix)). Writing `p` for the number of positions the cache holds before a call:

| Call | Keywords | `p` | Positions computed and returned | Positions the cache holds after |
|---|---|---|---|---|
| The prompt call | `cache`, `commit_until=P` | 0 | `0 .. P − 1` | `P` |
| A block call (block `lo .. hi − 1`) | `cache` only (it reads the cache) | `lo` | `lo .. hi − 1` | `lo` (what the call appended is cut) |
| The causal call after a block | `cache`, `commit_until=hi` | `lo` | `lo .. hi − 1` | `hi` |

A cached prediction holds only the positions from `p` on, so the sampler reads the block's logits at `0 .. hi − lo − 1` of the prediction of a block call, and a seed at the last position, as without the cache. Every position the cache keeps is one that no later call changes: a block is kept by the causal call after it, once its calls are over, and a mask left in it (a mask seed or a mask candidate) is kept as the mask token and never revealed later, as without the cache. The causal call cannot be folded into the next block's first call, as `BlockDiffusionSampler` folds its writes: the input of that call already holds the seed that the causal call gives. So the cached run follows the same call plan as the uncached run as far as both run. With the end-of-sequence rule they are not guaranteed to stop on the same call, because rounding can change a sampled EOS (or another decision: a candidate, an order, a threshold comparison, a seed), and their `nfe` may then differ too. The table of `nfe` below is read the same way for the cached form: a prediction from the routine's control flow as read, for one row, under the same two conditions (the same decisions in both computations, no mask before the EOS).

The network must declare `"prefix_cache"` (the port does under `"default"` and `"yarn"`, so in every published configuration) and the parameterization guarantee `"positionwise"` (`SoftmaxParameterization` does); otherwise sampling raises `IncompatibleComponentsError` when it starts, before any draw or call. What is promised is the cache's promise: each call's prediction is, within rounding, the uncached prediction of the same state. The agreement is numerical, not bitwise, and the tokens of a cached and an uncached run are not promised to be equal. The cached calls have the shapes of the routine's calls (queries on the prompt or the block, keys on the cache and them), but the port passes the structure as an additive bias where the routine passes no mask to its block calls and transformers' causal mask to the others; no comparison with the publisher's cached path has been made.

**Where the sampler differs from the routine, by design.**

- *Batches.* The routine ends the block of every row as soon as one row's block holds an EOS with no mask before it, leaving the other rows' masks in place for good. The sampler ends rows only by the rule above and never shortens another row's block. On the CPU in float64 at temperature 0, each row of a batch gives the tokens of that row run alone (a test on a small random model); a positive temperature draws in the batch's shape, so a batch is not promised its rows' results run one by one. Only single rows are to be compared with the routine.
- *A mask before an EOS.* The routine returns once every row holds an EOS anywhere in its generated part; the rule does not end a row whose EOS comes after a mask. With one row, this is one way the two can differ: a mask that stays in a block (a mask seed or a mask candidate) before an EOS; whether the published weights ever choose the mask token there is not known. Numerical differences between the two computations can also change a decision (a candidate, an order, a comparison with the threshold, a seed), after which the runs differ.
- *`nfe`.* The sampler counts every call of `predict`, the prompt call included, and makes no causal call after the last block it runs (no block would read its seed). The routine does not count its prompt call, and makes and counts a causal call after its last block. The table below is a prediction from the routine's control flow as read; in each of the two CPU sets (16 runs each) all four rows occurred and the counts corresponded as stated, which checks it on those runs only. It holds for one row, with the same EOS given to both, under two conditions: the two computations make the same decisions (the same candidates, orders, threshold comparisons and seeds), and no mask remains before the EOS. Writing `D` for the block calls both make:

| How the run ends | The routine's count | The sampler's `nfe` |
|---|---|---|
| At the last of `N` blocks, without EOS | `D + N` | `1 + D + (N − 1)`: the same |
| An EOS revealed in block `k + 1` | `D + (k + 1)` | `1 + D + k`: the same |
| The seed of block `k + 1` is EOS, `block_length > 1` | `D + 1 + (k + 1)` (it still calls that block once) | `1 + D + k`: one fewer |
| The seed of block `k + 1` is EOS, `block_length = 1` | `D + (k + 1)` | `1 + D + k`: the same |

The tokens to compare are the routine's (cut one past the EOS) and `tokens[:, :lengths]`; in the third case the routine's extra call reveals only positions after the EOS.

Also by design, not included: `causal_context=False`, the thinking budget (`max_thinking_tokens`, `end_think_token_id`), self-speculation (`linear_spec_generate`) and its draft LoRA (`linear_spec_lora`), and the routine's draws from torch's global generator (the sampler draws from the generator given, in the same order).

**What the tests show** (on the CPU, with a Nemotron-Labs-Diffusion port of width 32, 2 layers and vocabulary 64 whose weights were replaced by random values, mostly in float64). They are not evidence of agreement with the publisher:

- *Against a specification* (`tests/samplers/test_nemotron_diffusion_routine.py`): a reference of the routine written in the tests from the description above (not from the publisher's code), run on the port's backbone in the publisher's call shape (a transformers `DynamicCache` and the backbone's `is_causal` switch). With one row, the sampler gave the reference's tokens in these runs, and its `nfe` followed the table above, for prompts of 1, 3 and 6 tokens, blocks of 1, 2 and 4 positions, no threshold and thresholds 0.3 and 0.9, temperatures 0 and 0.8 (the same seed on both sides), and for each case of the table, with a bias added to the output layer to place EOS where a case needs it. The sampler computes each call in one pass and the reference with the cache, so they agree within rounding; the exact token agreement was checked only in this environment (the CPU, mostly float64, the torch and transformers of the lock file), not for every torch release or kernel. The kinds of calls (causal or not) are the reference's, without its last causal call. Two constructed cases with masks left in a block: a mask before an EOS keeps the row going to the end and is counted in `num_masked`; a mask after the EOS lets the row end and is not counted. A mask seed: with one position per block, the block takes one call and may keep the mask, and an EOS after it does not end the row; with longer blocks, the block calls reveal the seed's position.
- *The cached form against the specification* (the same file): with `use_cache=True` and one row, the sampler gave the reference's tokens in these runs, and its `nfe` followed the table above, for prompts of 1, 3 and 6 tokens, blocks of 1, 2 and 4 positions, no threshold and thresholds 0.3 and 0.9, temperatures 0 and 0.8, for an EOS revealed in a block and an EOS seed (blocks of 1 and 4 positions), and in the constructed cases of a mask before an EOS and of a mask seed. Every input of `model.predict` in a cached run (two rows, blocks of 1 and 3 positions, without and with a threshold) was checked against the description of the cached form above, written in the test: the state, one `DynamicCache` for the run, empty at the first call, `commit_until` of each kind of call, and the cache's length before and after each call.
- *Within DLMKit* (`tests/samplers/test_nemotron_diffusion_sampler.py`): with the rule, the tokens up to each row's end and `lengths` equal, bit for bit, those of the run without the rule cut afterwards with `eos_end`, with no more calls (EOS tokens placed by a bias or left to the network, without and with a threshold, temperatures 0 and 0.9, blocks of 1 and 3 positions); the rows of a batch at temperature 0 in float64; the refusals (padding, prompts of different lengths, a prompt that is not a prefix, no prompt, an empty prompt (`prompt_ids` of length 0, or a `prompt_mask` with no fixed position), blocks that do not divide, a parameterization without `logits`, a model whose network declares neither the structure nor the positions, a network that declares the structure but not the positions, an EOS or padding id that is the mask token, and at construction a missing `pad_token_id` and a threshold that is not finite), each before any random draw and any call; a parameterization that declares `logits` without returning them is refused by `predict` at the first call, before the first draw; every draw from the generator given; the configuration, saved with a model and read back.
- *The cached form within DLMKit* (`tests/samplers/test_nemotron_diffusion_cache.py`): each cached call's logits against the uncached logits of the same state, in runs of two rows and three blocks with a prompt length different from the block length (prompts of 3, 5 and 2 tokens with blocks of 4, 2 and 1 positions), without and with a threshold, at temperatures 0 and 0.8: within an absolute 1e-10 in float64 and `torch.testing.assert_close`'s defaults in float32 (the largest differences seen were 1.4e-14 and 7.6e-6, on logits of magnitude up to about 100 because of the test's bias); the cache's length before and after each call and the keywords of each kind of call; tokens placed by a bias at every generated position land there, with and without the cache (the reads are at the right coordinates); where the plan does not depend on the tokens (the mask token kept away), and where a placed EOS stops both runs, the cached and uncached runs make the same number of calls; between cached runs, the rule gives the run without it cut afterwards, bit for bit; a network without `"prefix_cache"` (the port under the `"dynamic"` rotary embedding) and a parameterization without `"positionwise"` are refused before any draw (from the generator given or the global one) and any call; a new cache for each run; `use_cache` kept in the configuration. As a regression observation, not a promise: in float64 with fixed seeds, the cached runs gave the uncached runs' tokens, lengths and `nfe` (with and without a threshold and the rule, at temperatures 0 and 0.8).

Not verified: any comparison with the publisher's code or outputs beyond the 16 runs of each of the two CPU sets, the 11 runs of the exploratory GPU set (no verdict), the 11 runs of the confirmation GPU set (fail) and the 14 runs of the second confirmation GPU set (pass in the cached form; the uncached form not judged) (other GPU types, in batches of more than one row, on other prompts, settings and checkpoints); for the confirmation GPU set's failure, anything beyond the replayed calls of its investigation, and the cause of the uncached form's differences (not isolated; for the replayed calls, the cached form's differences come from the attention kernel); the cause of the uncached form's differences in the second confirmation GPU set (4 of its 12 primary runs not classed as matching); the cause of the first CPU set's strict-criterion failure in the two runs with `block_length = 1`; whether the publisher's code draws the same random numbers from a generator of the same seed as the sampler does from the generator given, beyond the two runs at temperature 0.5 of the first CPU set, the one of the second and the two of the exploratory GPU set, whose tokens matched, the two of the confirmation GPU set, whose tokens matched in one and differed in the other (`translate-card_t05-128`), and the two of the second confirmation GPU set, whose tokens matched.

Among DLMKit's other samplers, those that run with the softmax parameterization (`MaskedAncestralSampler`, `LLaDASampler`) pass the whole canvas bidirectionally every time, and run on this network too (`test_masked_samplers_run_over_the_whole_canvas`). But that is not the publisher's procedure (the prompt is also attended to bidirectionally, and there is no seed from a causal prediction), and the output quality is not verified.
