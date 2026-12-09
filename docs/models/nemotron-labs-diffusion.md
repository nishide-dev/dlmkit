# Nemotron-Labs-Diffusion (network only)

This page covers the port of Nemotron-Labs-Diffusion's network in its diffusion and autoregressive modes, and how the port differs from the publisher's code.

Status: implemented (0.1.1): the network, the composed model, loading, loading in the autoregressive mode, and logits that match the publisher's network for 8B Instruct. There is no publisher generation routine (below).

Nemotron-Labs-Diffusion (NVIDIA, 2026; technical report "Nemotron-Labs-Diffusion: A Tri-Mode Language Model Unifying Autoregressive, Diffusion, and Self-Speculation Decoding") is a Ministral 3 network trained further with an autoregressive (AR) loss and a blockwise diffusion loss. The same weights run both as AR (causal attention) and as diffusion (bidirectional attention), only by changing the direction of attention. The publisher's code switches the direction with an attribute of each attention layer.

**Network correspondence.** The publisher's network (`modeling_ministral.py` and `modeling_nemotron_labs_diffusion.py`) is a copy of transformers' Ministral3 with the switch of attention direction and the output layer `diffusion_head` added. The port uses transformers' own `Ministral3Model` with `config.is_causal = False`. It masks padding keys and counts positions from the first valid token of each row, which the publisher's diffusion mode does not do (it discards `attention_mask`); agreement on padded inputs and on inputs longer than 16384 positions is not verified, and the table of the other differences, and why each does not affect the numbers, is in [Design notes](../concepts/internals.md#nemotron-labs-diffusion-network-correspondence).

The `attention_mask` of the port's call ([Calling a network](../concepts/model.md#calling-a-network)) is either a `[B, L]` padding mask or a `[B, 1, L, L]` structured mask (True where a query may attend to a key), with the same `B` and `L` as the input `[B, L]`. Other dimensions and shapes (including broadcasting across rows) are rejected. The values must be bool, or integers or floats that are only 0 and 1; other values, such as additive masks (negative values), are rejected (both with `ValueError`). The value check examines all the values of the mask on every call, but a bool mask skips this check, so a structured mask that is reused over many calls is better passed as bool.

A structured mask is passed to attention as an additive bias (0 where attention is allowed, the minimum of the activation dtype elsewhere), and the positions are `0 .. L - 1`. It is made a bias because transformers' eager attention only adds a 4-dimensional mask to the scores, and a bool mask would not exclude the forbidden keys (a test checks that SDPA and eager give the same result). With attention implementations other than SDPA and eager (FlexAttention, FlashAttention and others), a structured mask is rejected. The bias's dtype, like that of transformers' own masks, is the dtype of the parameters (the input embeddings), even under autocast.

Every query row of a structured mask must allow attention to at least one key (its own, for example). The output of a row that attends to no key is undefined, as with transformers' additive masks (all keys get the same minimum and are attended to uniformly, and in eager float16 it can be NaN); it is not rejected.

One call of the publisher's block decoding (the prefix is run with causal attention and stored in the cache, and the block attends bidirectionally to the cache and to itself) is mathematically the same as one pass over the whole sequence with a mask that is causal on the prefix and all True on the rows of the block. But the shapes of the matrices differ, so it does not match bit for bit (the agreement paragraph below records the difference). To reproduce the same call bit for bit, call the port's backbone `network.model` twice with transformers' cache (`DynamicCache`) and the forward argument `is_causal` (`is_causal=True` for the prefix, `is_causal=False` for the block). This is transformers' mechanism as it is.

**The cache of a clean prefix** (since 0.2.9). The port declares `"prefix_cache"` under the rotary embeddings `"default"` and `"yarn"` (the six published models use `"yarn"`, with the factor fixed by the configuration), so `model.predict(state, cache=..., commit_until=...)` and `BlockDiffusionSampler(use_cache=True)` take it ([The cache of a clean prefix](../concepts/attention-structure.md#the-cache-of-a-clean-prefix)). Its call takes `cache`, a `DynamicCache` holding `p` positions, with a `[B, 1, q, p + q]` boolean mask (made the same additive bias as a square one) or a `[B, p + q]` padding mask; the positions default to `p .. p + q − 1`. The port passes the cache to `Ministral3Model` under the keyword that its `forward` names (`cache` from transformers 5.24.0, `past_key_values` before). The query scaling of Ministral 3 depends only on each query's own position, so it does not change cached keys. Under another rotary embedding the port does not declare it and a call with a `cache` raises `ValueError`, as does a cache with `p > 0` whose number of layers is not `num_hidden_layers`. On small random networks on the CPU, the publisher's form (a causal prefix, then a block that attends to it and to itself) through `predict` agrees with the uncached prediction of the same state, and the port's two calls with the rectangular mask give the bits of the `is_causal` form above ([Validation](../validation.md#the-cache-of-a-clean-prefix)); the cached path has not been compared with the publisher's outputs on the published weights. DLMKit still has no sampler that reproduces the publisher's decoding (below).

**Autoregressive mode.** `load_published_causal_lm(name, weights=None, **options)` (a function of `dlmkit.models`) reads the same published files (the repository at the pinned revision, or `weights`, a local directory or another repository with the published layout), with the same renaming, into transformers' `Ministral3ForCausalLM` (the configuration is the `Ministral3Config` of the network, with causal attention). It is a transformers model itself, so `generate` and the cache can be used as they are; DLMKit does not treat AR models as components.

transformers remembers the renaming used at loading, and `save_pretrained` by default saves with the publisher's names; to save with the names of `Ministral3ForCausalLM`, pass `save_original_format=False`. A saved port `NemotronDiffusionModel` (`model.*`, `lm_head.*`) has the same names as `Ministral3ForCausalLM`, so it can also be read with that configuration.

```python downloads
import torch
from transformers import PreTrainedTokenizerFast

from dlmkit.models import load_published, load_published_causal_lm

name = "nemotron-labs-diffusion-8b-instruct"
model = load_published(name, dtype=torch.bfloat16).to("cuda")
tokenizer = PreTrainedTokenizerFast.from_pretrained(
    "nvidia/Nemotron-Labs-Diffusion-8B", revision=model.checkpoint_origin.commit
)
text = tokenizer.apply_chat_template(
    [{"role": "user", "content": "What is the capital of France?"}],
    add_generation_prompt=True,
    tokenize=False,
)
prompt = tokenizer(text, add_special_tokens=False, return_tensors="pt")["input_ids"]

# The diffusion mode: the network attends bidirectionally; the output at a
# position is the prediction for that position.
mask_id = model.network.config.mask_token_id
canvas = torch.cat([prompt, torch.full((1, 32), mask_id)], dim=1).to("cuda")
with torch.no_grad():
    logits = model.network(input_ids=canvas).logits

# A causal prefix and a block that attends to every position, as in the
# publishers' block decoding (computed in one pass).
length, prefix = canvas.shape[1], prompt.shape[1]
allowed = torch.ones(length, length, dtype=torch.bool, device="cuda").tril()
allowed[prefix:] = True
with torch.no_grad():
    block = model.network(input_ids=canvas, attention_mask=allowed[None, None])
del model

# The autoregressive mode of the same weights: transformers' own causal model.
causal = load_published_causal_lm(name, dtype=torch.bfloat16).to("cuda")
out = causal.generate(prompt.to("cuda"), max_new_tokens=32, do_sample=False)
print(tokenizer.decode(out[0, prompt.shape[1] :], skip_special_tokens=True))
```

**Configuration.** The format's conversion function (`dlmkit/models/nemotron_diffusion/published.py`) sorts every field of the published `config.json` into fields that are read, fields that are rejected unless they hold the publisher's value (`dlm_paradigm` other than `"bidirectional"`, `attention_bias`, `mlp_bias`, `tie_word_embeddings`, `sliding_window`), and fields that are ignored because they do not concern the network (the training loss weights, the training block length, `attn_implementation`, `use_cache`, `torch_dtype` and so on). `"block_diff"` of `dlm_paradigm` attends, in the publisher's code, with FlexAttention's two-stream training mask, so it is rejected. `pad_token_id` is set to None because the published configuration does not have it (the default 11 of `Ministral3Config` is Instruct's end-of-turn token, and it would become the embedding's `padding_idx` and receive no gradient).

**Names and sizes.** The names of `load_published` are the six `"nemotron-labs-diffusion-{3b,8b,14b}-{base,instruct}"`, and the Instruct repositories on the Hub have no suffix (`nvidia/Nemotron-Labs-Diffusion-8B`). Each is pinned to the revision that was read. The publisher's code in the six repositories has the same MD5, and the `config.json` files differ only in:

- shape (3B: width 3072, 26 layers; 8B: 4096, 34 layers; 14B: 5120, 40 layers, `rope_theta` 1e9);
- the Base lengths (3B-Base and 8B-Base have `max_position_embeddings` 4096 and a YaRN `factor` of 0.25; 14B-Base is the same as Instruct);
- `eos_token_id` (2 for Base, 11 for Instruct).

transformers warns about a `factor` below 1, but the table has the same values in 5.0.0 and 5.26.0. Agreement with the publisher's network was checked only for 8B Instruct; the other five are not verified (their weights were not downloaded). The tokenizer is read with `PreTrainedTokenizerFast` (there is no `auto_map`, and the publisher's code is not needed). The mask token 100 is registered as `<SPECIAL_100>`.

**Agreement.** For 8B Instruct on four short recorded inputs in float32 on the CPU, the diffusion and AR modes and the two-call form with the cache match the publisher's logits bit for bit, and the one-pass form with the structured mask matches in the argmax, with differences of at most 5.36e-6 on 32 fixed coordinates; there is no record of a comparison in bf16 on the GPU ([Validation](../validation.md#agreement-with-the-publishers-networks-and-routines)).

**Preset.** `nemotron_diffusion_config()` combines a network of the 8B Instruct shape with `MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), 100)`, `SoftmaxParameterization()` and `MDLMObjective(UniformTimeSampler(eps=1e-3, low_discrepancy=False))`. The objective expresses with existing components the training loss of `"bidirectional"` in the published code (LLaDA's form: masked fraction `p = (1 - 1e-3) t + 1e-3`, the cross-entropy at masked positions weighted by `1 / p`), and is the same as the LLaDA preset's. Not expressible, and not built:

- The technical report's training objective `L = L_AR + α L_diff` (`α = 0.3`, equation 3). `L_diff` is the blockwise diffusion loss (equation 2), computed in one forward pass over the concatenation of the noisy sequence and the clean sequence, with a mask that is bidirectional inside a noisy block, blockwise causal towards the clean prefix and causal inside the clean sequence, and added to the AR loss of the same forward pass. DLMKit has no two-stream input, no objective that builds its attention mask, and no AR loss.
- The normalisation of the loss. The publisher's code divides by the number of masked positions (global loss averaging, which divides over the whole batch; equation 5 of the report), and DLMKit divides by the number of scored positions.
- Two-stage training (AR only, then both), and masked fractions that differ per data-parallel rank.

**Generation.** The publisher's generation routine is not reproduced. The preset has no default sampler (`config.sampler` is None, and `default_sampler` fails, giving the reason). The publisher's diffusion decoding (`generate`):

1. runs the prompt with causal attention to build the KV cache;
2. makes the AR prediction at the last position the first token of the block;
3. reveals a block of 32 tokens with bidirectional calls that only read the cache, in confidence order and with a threshold;
4. runs the block with causal attention to write it to the cache, and moves to the next block;
5. stops at EOS.

DLMKit's cache of a clean prefix gives steps 1, 3 and 4 the same calls as states with a structure (causal over the prompt and the decided blocks, bidirectional within the current block), but no sampler runs them: DLMKit has no AR seed for a block, no sampler that reveals with the threshold (the reveal rule itself is the `threshold` keyword of `dlmkit.functional.remasking.llada_step`, unreleased; ["Generation" in "LLaDA and Dream"](llada-and-dream.md#generation)) and no variable-length stopping (to be handled in 0.3, as a block-diffusion mechanism). Self-speculation (`linear_spec_generate`) and its draft LoRA (`linear_spec_lora`) are absent too.

Among DLMKit's existing samplers, those that run with the softmax parameterization (`MaskedAncestralSampler`, `LLaDASampler`) pass the whole canvas bidirectionally every time, and run on this network too (`test_masked_samplers_run_over_the_whole_canvas`). But that is not the publisher's procedure (the prompt is also attended to bidirectionally, and there is no AR prediction as the block's seed), and the output quality is not verified.
