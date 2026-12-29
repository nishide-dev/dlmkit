# LLaDA and Dream

This page covers the LLaDA and Dream ports: the models, their methods and training objective, the agreement with the publishers' networks, PEFT and quantization, and how their samplers reproduce the publishers' generation routines. It is for anyone who fine-tunes or generates with these models.

Status: implemented (first released in 0.1.0; later additions are noted where they are described). For 0.5.0 the comparisons of the six checkpoints with recorded references of their publishers were repeated on the published weights and passed: the logits, the token ids of the chat template and the samplers' tokens. `generate` was compared for three of them ([the evidence](../validation/published-ports.md#the-known-checkpoints-status-and-evidence)). The other results on published weights on this page are from the code of 0.4.0 or earlier and were not repeated.

## The LLaDA model

`LLaDAConfig` (`model_type` `"llada"`) and `LLaDAModelLM`, both in `dlmkit.models`, are the LLaDA network with the configuration fields and parameter names of the published LLaDA-8B checkpoints, so the published `config.json` and safetensors are read with `from_pretrained` as they are, and `save_pretrained` writes the same names. Its method is `llada_method()` and its sampler `llada_sampler()`; [Train and sample a model](../guides/train-and-sample.md) is an example from the network to training.

- **The fields.** The configuration stores the publishers' fields under their names (`d_model`, `n_layers`, `n_heads`, `n_kv_heads`, `mlp_hidden_size`, `mlp_ratio`, `embedding_size`, `vocab_size`, `max_sequence_length`, `rms_norm_eps`, `rope_theta`, `rope_full_precision`, `mask_token_id`, `pad_token_id`, `eos_token_id`, `init_std`), DLMKit's `exact_attention_kernel`, and `tie_word_embeddings` (only `False`). transformers' standard names (`hidden_size`, `num_hidden_layers`, `num_attention_heads`, `num_key_value_heads`, `max_position_embeddings`, `initializer_range`) read and write the same fields. Built in code, the defaults are the published 8B values.
- **Refusals.** The publishers' fields fall in three groups: read; checked, and refused with `ValueError` unless at the value the network implements (for example `weight_tying=True` is refused); and ignored as irrelevant to the network (accepted at any value and kept). An argument that is none of these, nor one of transformers' configuration fields, nor DLMKit's own (`exact_attention_kernel`, `tie_word_embeddings`), is refused with `ValueError`. The arguments are checked when the configuration is built, and the fields `to_dict()` exposes are checked again when a network is built from it, so a configuration changed after it was built into a refused state builds no network. Fields that transformers removes from `to_dict()` (its transient fields) are outside that check, and nothing is checked for a configuration changed on a network already built. The configuration cannot tell a publisher's file from its own save, so a publisher's file that holds one of transformers' fields or of DLMKit's own fields (for example `exact_attention_kernel`, or `tie_word_embeddings: false`) is accepted without a message.
- **The model.** `LLaDAModelLM` declares an attention structure, position ids, a time per position and the cache of a clean prefix ([What a network declares](../concepts/model.md#what-a-network-declares)), does not read the time, and supports gradient checkpointing. Its class declares `llada_method()`, with the mask token of its configuration, and `llada_sampler()` as its [defaults](../concepts/samplers.md#the-defaults-of-a-class), so the samplers and the evaluation take the model without `method=`, and it generates with them through its own [`generate`](#lladas-generate).

## The Dream model

`DreamConfig` (`model_type` `"Dream"`) and `DreamModel`, both in `dlmkit.models`, read the published Dream-7B and DiffuCoder-7B files as they are. The parameter names are transformers' Qwen2 names, which the publishers use. The method is `dream_method()` for both, and the sampler `dream_sampler()` or, for DiffuCoder, `diffucoder_sampler()`. [The guide](../guides/train-and-sample.md#9-dream-and-diffucoder) has an example.

- **The configuration.** A `Qwen2Config` with `mask_token_id`, `shift_logits` (the default `True` moves each output to the position it predicts) and `is_causal` (only `False`). As for LLaDA, the publishers' fields are read, refused unless at the published value, or ignored, and an unknown argument is refused. The published `rope_scaling` (`null`) is read and not saved: transformers deprecates the field, and warns when its `Trainer` resumes from a checkpoint whose `config.json` has it. The saved file keeps `rope_theta`.
- **The precision.** `from_pretrained` loads in the dtype the file names, `bfloat16` for the published files but DiffuCoder-7B-Base's (`float16`), unless `dtype=` gives another.
- **The configuration object is changed.** Building a `DreamModel` sets `layer_types` and `rope_parameters` again on the configuration object it is given, and the model keeps that object as `model.config`. After `config.num_hidden_layers = 1`, for example, `DreamModel(config)` also shortens `config.layer_types`. Give each model its own configuration, or a `copy.deepcopy`, when the object is used elsewhere.
- **The defaults of the class.** `DreamModel` declares `dream_method()`, with the mask token of its configuration, as its [default method](../concepts/samplers.md#the-defaults-of-a-class), so the samplers and the evaluation take the model without `method=`. It does not choose between the two samplers: the evaluation needs `sampler=`, and [`generate`](#dreams-generate) needs `eps`.
- **What the network takes.** With the shift, padding but no attention structure, position ids or cache; without it, all of them.
- **The tokenizer.** Read it with `Qwen2Tokenizer.from_pretrained(...)`. The published files name a tokenizer class in the publisher's own code, so `AutoTokenizer.from_pretrained(...)` raises `ValueError` without `trust_remote_code=True`.

## Presets and the training objective

`llada_method()` and `dream_method()` return the method of the published models (`dlmkit.methods`). The process, the parameterization and the objective are the same for both; only the mask token differs.

- Process: `MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), mask_token_id)`. `alpha(t) = 1 - t`, so the masked fraction is `t` itself. The mask token is 126336 for LLaDA and 151666 for Dream.
- Parameterization: `SoftmaxParameterization()`. As in the publisher's cross-entropy, the mask token is included in the normalisation.
- Objective: `MDLMObjective(UniformTimeSampler(eps=1e-3, low_discrepancy=False))`. This is the loss of equation 3 of the LLaDA paper and of the publisher's training guide (`GUIDELINES.md` of GitHub's `ML-GSAI/LLaDA`): draw a ratio `p` uniformly and independently from `[1e-3, 1]`, mask each token with probability `p`, weight the cross-entropy of the masked tokens by `1 / p`, and divide the sum by the number of tokens. MDLM's weight `-alpha'(t) / (1 - alpha(t))` becomes `1 / t`. The weight computes `1 - alpha(t)` in float32, so it differs from the publisher's `1 / p` by about 1e-5 relative at small `t` (`test_the_fine_tuning_loss_is_llada_s`).
- Prompt–completion training is expressed with the context positions of [Prediction and loss](../concepts/model.md#prediction-and-loss) (`labels` `-100`). The context is attended to while clean, and is not scored. LLaDA's SFT pads after the completion with EOS and scores that EOS as part of the completion, so it is passed as valid target positions.
- Maximum length (of the models, not of the method): LLaDA has `max_sequence_length = 4096` (the length of the publisher's RoPE table; the port builds the table for longer inputs too, but agreement with the publisher is checked only up to this length). Dream has 131072 (the value of `Qwen2Config`).

**LLaDA's SFT normalisation (`MDLMObjective(normalization="sequence")`, since 0.1.2).** The option `normalization` of `MDLMObjective` selects it: LLaDA's SFT divides each sequence's loss by the length of its completion and then averages over the batch. In Nie et al. (2025), arXiv:2502.09992, Algorithm 2 of Appendix A.3 divides the estimator of equation 5, whose terms carry the weight `1 / t`, by `L'`, so that each masked token of a sequence is weighted by `1 / (t L')`; `L'` is the completion length, which includes the padding EOS, as in Appendix B.1. The SFT loss in the publisher's `GUIDELINES.md` is the same formula.

- `"token"` (default): the batch's sum of weighted NLL, divided by the number of scored tokens. The default loss is bit for bit this token-normalised sum (`test_the_default_loss_is_bitwise_the_token_normalised_sum`; the recorded reference outputs agree). A saved configuration without this option is read as `"token"`.
- `"sequence"`: for each sequence `b`, the sum of weighted NLL `(1 / t_b) Σ_i 1[x_t^i = M] (−log p(x_0^i))` (the sum over the scored positions) is divided by the sequence's number of scored positions `L'_b` (the number of valid positions that are not context), and the result is averaged over the sequences. A sequence with no scored position has no `L'_b`, so it enters neither the terms nor the count (LLaDA's guide does not define this case; this is DLMKit's choice). The metric `diffusion_loss` is this value.
- Agreement with hand computation: on a small example of three sequences with different completion lengths, with padding and context (`-100`), the loss is checked to be the hand-computed value (`tests/objectives/test_mdlm_normalization.py`). When the completion lengths are equal, the two normalisations give the same value.
- The presets' objective uses the default, `"token"`. To train in the form of LLaDA's SFT, use `llada_method(objective=MDLMObjective(UniformTimeSampler(eps=1e-3, low_discrepancy=False), normalization="sequence"))`.

**Dream's SFT loss (`MDLMObjective(cart_p=0.1, normalization="masked")`, since 0.3.0).** Two options of `MDLMObjective` give the loss of Dream's published supervised fine-tuning code. Neither changes the default: `cart_p` defaults to `None` and is left out of a saved configuration while it is `None`, and `normalization` defaults to `"token"`; the default loss stays bit for bit the token-normalised sum (`test_the_default_loss_is_bitwise_the_token_normalised_sum`), and the options draw no random numbers (`test_the_options_do_not_change_the_random_draws`).

- `cart_p=p`: context-adaptive token-level noise rescheduling (CART) of section 4.2 of Ye et al. (2025) (Dream 7B, arXiv:2508.15487). Each masked position `n` is weighted by `w(t, x_t, n) = ½ Σ_i 1[x_t^i ≠ MASK] Geo(p, |n − i| − 1)` (equation 5) with `Geo(p, k) = p (1 − p)^k` for `k ≥ 0`, in place of `1 / t` (equation 4): each clean token gives half of a geometric distribution to each side, starting at its neighbours. The pure function is `dlmkit.functional.masked.cart_weight`. The clean positions are the valid positions that are not masked in `x_t`, context (prompt) included and padding (`attention_mask` False) excluded. The time no longer enters the weight; it only sets how many tokens are masked. The loss is then no longer the estimate of the average of MDLM's bound integrand that the default gives. The weight is computed with an `[L, L]` matrix of weights by distance, built once per call: `O(L²)` memory (about 32 MB per float64 matrix at `L = 2048`, the length of Dream's SFT example, four times that at 4096) and `O(B L²)` time.
- `normalization="masked"`: the batch's sum of weighted NLL divided by the number of masked scored tokens of the batch (the tokens whose NLL enters the sum), per call of the objective. A batch in which no scored token is masked gives a loss of 0 with a zero gradient. The denominator is random (it depends on the corruption), so even with the `1 / t` weight the loss is not an unbiased estimate of that average. With the default `1 / t` weight, `normalization="masked"` gives the other weighting of the same code, `time_reweighting=original`.
- To train in the form of Dream's SFT: `dream_method(objective=MDLMObjective(cart_p=0.1, normalization="masked"))`. The presets keep the `1 / t` weight and the `"token"` normalisation.

What was established, by reading the paper and the publisher's training code (GitHub `DreamLM/Dream`, Apache-2.0, commit `31f94a6`: `src/trainer/fsdp_sft_trainer.py`, `src/trainer/config/sft_trainer.yaml`, `examples/run_sft_tulu3.sh`, `src/diffllm/gen_utils.py`), not by running it:

- `Geo(p, k)` starts at `k = 0`: the code's weight of a clean position `i` on a masked position `n ≠ i` is `½ p (1 − p)^(|n − i| − 1)`, and 0 at `n = i`.
- `p = 0.1`: the trainer's configuration sets `cart_p: 0.1`, and the SFT example script selects `time_reweighting=cart` without changing it.
- The CART weight replaces `1 / t`; it does not multiply it.
- The clean positions are every position not masked in `x_t`; only response positions are masked, so the prompt counts as context.
- The denominator is the number of masked tokens of the micro-batch on one process. The trainer divides each micro-batch's loss by the number of micro-batches and the data-parallel processes average their gradients. DLMKit's objective divides per call; `DiffusionTrainer` divides each micro-batch's loss by the number of accumulation steps, which is the same scaling.
- The time is drawn uniformly from `[0, 1)` per sequence and each response token is masked with probability `t`, with no `eps`. DLMKit's `UniformTimeSampler` needs `eps > 0` (default `1e-3`); under CART the time enters only the masking.

What differs, and what was not established:

- Padding: the SFT example script's per-batch cutoff (`random_with_input_pad`) left-pads prompts with positions that are not attended to, and the publisher's weight counts those as clean tokens. DLMKit does not count padding.
- A micro-batch with no masked token: the publisher divides 0 by 0 (`nan`); DLMKit gives 0.
- Precision: the publisher computes under bf16 autocast on the GPU; DLMKit computes the weight matrix in float64 and the weights in float32.
- The publisher's option `treat_eos_as_one` (masking all the EOS padding of a response together; off in the example script) is not expressed.
- Whether the published Dream-v0-Instruct-7B was trained with this code and `p = 0.1` is not established: the training code was published after the model, and the paper states neither `p` nor the normalisation.
- Verification: the formula was read against the publisher's code and checked against hand computations on small sequences (`tests/functional/test_cart.py`, `tests/objectives/test_mdlm_dream_loss.py`). The publisher's code was not run, no training run was made with these options, and nothing was checked on the published weights.

Not expressible with the existing components, and not built:

- LLaDA's pre-training cuts 1 % of the data to uniform lengths in `[1, 4096]`. This is handled on the data side, not by the objective.
- The time distribution of Dream's training code, uniform on `[0, 1)` without `eps` (above). `dream_method()` uses LLaDA's `[1e-3, 1]`.

A LLaDA network at a tiny size, with random weights, takes a training step like any other model:

```python
import torch

from dlmkit.methods import llada_method
from dlmkit.models import LLaDAConfig, LLaDAModelLM

# LLaDA's network and training loss, at a tiny size with random weights;
# nothing is downloaded.
config = LLaDAConfig(
    vocab_size=64,
    d_model=32,
    mlp_hidden_size=64,
    n_layers=2,
    n_heads=4,
    max_sequence_length=64,
    mask_token_id=63,
    pad_token_id=0,
    eos_token_id=0,
)
model = LLaDAModelLM(config)
method = llada_method(mask_token_id=63)
batch = {"input_ids": torch.randint(0, 63, (4, 16))}
loss = method.loss(model, batch, generator=torch.Generator().manual_seed(0)).loss
loss.backward()
```

## Agreement with the publishers' networks

`LLaDAModelLM` and `DreamModel` give the publishers' logits bit for bit on seven fixed inputs in bf16 on one GPU type, and on three of them in float32 on the CPU, for LLaDA-8B-Base, LLaDA-8B-Instruct, LLaDA 1.5, Dream-v0-Base-7B, Dream-v0-Instruct-7B and DiffuCoder-7B-cpGRPO ([The published weights](../validation/models-and-methods.md#the-published-weights)). The networks of the `DiffusionLanguageModel` of 0.3.0 had been compared with the same recorded references before, with the same result ([Validation](../validation/published-ports.md#the-references-and-tests-of-the-llada-and-dream-ports)). DiffuCoder-7B-Base and -Instruct are not verified (their weights were not downloaded). The comparisons need the downloaded weights and do not run in CI. These comparisons use neither a structured attention mask nor explicit position ids: the published weights were not trained with structured masks or explicit position ids, their behaviour and output quality under these inputs have not been validated, and training may be needed for a particular use.

## PEFT, quantization, `device_map`

Like the other networks, the ports call their layers as modules and have `get_input_embeddings`, and their `_no_split_modules` are `LLaDABlock` and `Qwen2DecoderLayer`. Both support gradient checkpointing: `model.activation_checkpointing_enable()` (transformers deprecates the older name `gradient_checkpointing_enable()`); `DiffusionTrainer` enables it with the training argument ([Calling a network](../concepts/model.md#calling-a-network)). The LLaDA network computes attention with `torch.nn.functional.scaled_dot_product_attention` and refuses any `attn_implementation` other than `"sdpa"` ([Calling a network](../concepts/model.md#calling-a-network)); Dream accepts what transformers' `Qwen2Model` accepts.

**LoRA on 4-bit weights: checked with the `DiffusionLanguageModel` of the time, not with these classes.** With the real weights, one training step of LoRA (`q_proj`, `v_proj`) on 4-bit quantization (bitsandbytes NF4) was made by hand on LLaDA-8B-Instruct and Dream-v0-Instruct-7B ([the results](../validation/training.md)). LLaDA-8B-Instruct was also trained at real size (4 × 4 Sudoku, 50 minutes on one GPU), and saving the adapter and reading it back onto a freshly loaded quantized base reproduced the logits and the generation bit for bit ([QLoRA fine-tuning of LLaDA-8B-Instruct](../validation/by-use.md#qlora-fine-tuning-of-llada-8b-instruct)). Neither was repeated with `LLaDAModelLM` or `DreamModel`; in `LLaDAModelLM` the output layer and the last layer of each feed-forward block share the name `ff_out`, so check which layers are quantized. transformers 5.26 fetches Hub kernels (`kernels`) for bitsandbytes quantization, so pass `use_kernels=False` offline.

One LoRA step on 4-bit weights with `LLaDAModelLM` (downloads LLaDA-8B-Instruct and needs a GPU with bitsandbytes; this block has not been run):

```python downloads
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModel, BitsAndBytesConfig

import dlmkit.models  # registers LLaDAModelLM with AutoModel
from dlmkit.methods import llada_method

model = AutoModel.from_pretrained(
    "GSAI-ML/LLaDA-8B-Instruct",
    revision="08b83a6feb34df1a6011b80c3c00c7563e963b07",
    dtype=torch.bfloat16,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    ),
    device_map={"": 0},
)
lora = get_peft_model(
    model, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"])
)
batch = torch.randint(0, 126336, (2, 64), device="cuda")  # below the mask id
llada_method().loss(lora, {"input_ids": batch}).loss.backward()
```

## The cache of a clean prefix

Status: implemented (since 0.2.9) for LLaDA and for Dream without `shift_logits`.

The Dream port declares `"prefix_cache"` when `config.shift_logits` is off and the rotary embedding is `"default"` (the published one) or `"yarn"`, so `method.bind(model).predict(state, cache=..., commit_until=...)` and `BlockDiffusionSampler(use_cache=True)` take it ([The cache of a clean prefix](../concepts/attention-structure.md#the-cache-of-a-clean-prefix)). Its call takes `cache`, a `DynamicCache` holding `p` positions, with a `[B, 1, q, p + q]` boolean mask (made the same additive bias as a square one; SDPA and eager attention only) or a `[B, p + q]` padding mask; the positions default to `p .. p + q − 1`. As in the Nemotron-Labs-Diffusion port (since 0.3.0), a structure that allows every key in every row (with or without a cache, for any number of query positions) is passed as no mask, and a causal one over more than one query position with consecutive positions as no mask with transformers' per-call `is_causal=True`; for one query position no mask is the call transformers' own decoding makes, since transformers (tested with 5.24.1 and 5.26.0) computes a one-position query with grouped key and value heads in another arrangement, which rounds differently, when a mask is given ([Structured attention](../concepts/attention-structure.md)). A batch whose rows differ from these keeps the bias, and so does a configuration with sliding-window layers (`use_sliding_window`), where no mask would let the backbone hide the keys outside the window. A configuration that is causal by itself (`config.is_causal` true; the ports define it as False, and their configurations refuse True when they are built; a value set afterwards, by assignment or by a loading keyword, is not checked) keeps the bias for every structure of more than one query position, since no mask would then attend causally; one query position attends to every key either way. `is_causal` sets the configuration's `is_causal` while the backbone runs, so the network must not be called again while such a call runs (from another thread, from inside the call, or through another network sharing the configuration object). The port passes the cache to `Qwen2Model` as `cache`. The published configuration shifts its output (`shift_logits`): the output at the first position after the cache would then be the network's output at the cached position before it, so the shifting port does not declare the cache, and a call with one raises `ValueError`; so does a call under another rotary embedding, or with a cache of `p > 0` whose number of layers is not `num_hidden_layers`. The published weights were not trained without the shift, so a model that uses the cache needs weights trained for it; the tests use small random networks ([Validation](../validation/mechanisms.md#the-cache-of-a-clean-prefix)).

The LLaDA port declares `"prefix_cache"` in every configuration: its attention is its own, and each layer appends the rotated keys and the values of the new positions to the cache with `cache.update` (with `num_key_value_heads` heads, before they are shared among the query heads) and attends to all of them. Its call takes `cache` with a `[B, 1, q, p + q]` boolean mask (made the same float32 additive bias as a square one) or a `[B, p + q]` padding mask; the positions default to `p .. p + q − 1`; a cache with `p > 0` whose number of layers is not `num_hidden_layers` raises `ValueError`. No option of `LLaDAConfig` makes the declaration depend on the configuration ([The cache of a clean prefix](../concepts/attention-structure.md#the-cache-of-a-clean-prefix) goes through them). The published weights were trained with bidirectional attention, and a bidirectional call (a state without a structure) on a non-empty cache is refused by the structural check of every cached call, since the cached positions would see later ones. Declaring the capability is a statement about exactness under a structure whose prefix does not look forward, not about the quality of what the published weights generate under such a structure: that has not been evaluated, and a model that uses the cache may need weights trained for it. The tests use small random networks ([Validation](../validation/mechanisms.md#the-cache-of-a-clean-prefix)).

## Generation

Two samplers reproduce the publishers' generation routines (`dlmkit.samplers.llada` and `dlmkit.samplers.dream`; the step formulas are in `dlmkit.functional.remasking`). Both have a loop form and a step form (`LLaDAScheduler`, `DreamScheduler`), and the results under the generic loop match bit for bit. Every random number is drawn from the generator passed in (the publishers' routines draw from torch's global generator, but drawing in the same order from a generator with the same seed gives the same random numbers).

`LLaDASampler` is `generate` of `generate.py` in LLaDA's GitHub.

- The positions to generate are split into blocks of `block_length` and filled from the front (one block by default; short blocks are LLaDA's semi-autoregressive remasking). The steps are divided equally among the blocks, and the number of masks at the start of each block is allocated over its steps, `n // steps` to each and one more to each of the first `n % steps` steps.
- Each step calls the model once, and the candidate is the argmax of the logits plus Gumbel noise of `temperature`, added in float64 (the argmax itself at temperature 0). The confidence is the candidate's probability under the softmax in the logits' dtype (bf16 for a bf16 network) (`"low_confidence"`), or a uniform random number (`"random"`); positions after the current block are not selected. In each row, the allocated number of positions are revealed in decreasing order of confidence (`torch.topk` per row).
- The step function `dlmkit.functional.remasking.llada_step` also takes `threshold` (default `None`, since 0.3.0), the reveal rule of the Nemotron-Labs-Diffusion routine (`generate` of `modeling_nemotron_labs_diffusion.py` in the publisher's weight repository); `LLaDASampler` does not use it, and LLaDA's routine has no threshold; `NemotronDiffusionSampler` (since 0.3.0; ["Generation" in "Nemotron-Labs-Diffusion"](nemotron-labs-diffusion.md#generation)) does. With a threshold, each row ranks its positions with the same per-row `torch.topk` of `k = counts[b]` (that routine passes the number of the row's masked positions in the block), always reveals the first of that order, and drops each later one whose confidence is below the threshold, `confidence < threshold`, compared in the logits' dtype (bf16 rounds the threshold too). A confidence equal to the threshold is revealed, and so is a NaN confidence, which is never below it (it is ranked wherever `torch.topk` ranks NaN). A smaller `k` may order equal confidences differently, so the first revealed position can depend on `k`. A row with no writable position or a count of 0 reveals nothing (a count above the sequence length makes `torch.topk` raise, with or without a threshold), and a first position whose candidate is the mask token stays masked (that reveal is spent). A threshold that is not finite (NaN or infinite), and a threshold with `"random"` (a uniform draw compared with a probability has no meaning), raise `ValueError` before any random number is drawn. The threshold draws no random number, so the Gumbel draws are those without it; with `threshold=None` the step runs the code it ran before. The tests compare, with records made before the keyword existed on small float32 models on the CPU, the tokens and number of calls exactly and the generator's next four draws after the run; the draws show that the run consumed the same amount of random numbers, not that the generator's state is identical or that the draws came in the same order (a reordering is seen only when it changes the tokens).
- If `cfg_scale` is positive, the batch and a copy with the prompt (padding included) masked are predicted in one call and combined as `u + (scale + 1)(c - u)`. The doubled batch is called once because splitting it into two calls changes the matrix-multiplication kernel, and the result no longer matches bit for bit. The number of model calls stays `num_steps`.
- The confidence of end-of-sequence tokens (`confidence_eos_token_id`, since 0.3.0; default `None`, the routine's default, which leaves the sampler unchanged). Appendix B.4 of the LLaDA paper (Nie et al., 2025, arXiv:2502.09992) sets the confidence of the EOS token to zero when sampling LLaDA 8B Instruct on HumanEval, MBPP, GSM8K, Math and GPQA, because the heavy EOS padding of the SFT data otherwise makes the answers very short. With ids given, the low-confidence softmax is taken with the logits of those tokens set to `−inf` in the logits' dtype, after the candidates are chosen: a position whose candidate is one of them gets confidence 0, so it is revealed (with that candidate) only after every eligible position of positive confidence; a tie with another position whose confidence is exactly 0 (a candidate whose probability underflows, as it can at a positive temperature in bf16) is broken as `torch.topk` breaks any tie, as in the routine. The other confidences are the candidates' probabilities under the softmax without those tokens. The option takes one id or a non-empty list of ids, in the sampler and in `llada_step` alike (as the samplers' `eos_token_id`); the ids must leave at least one token of the vocabulary, since with every token suppressed the softmax is NaN at every position. The candidates, the random draws and `"random"` remasking are not affected.
  - What the routine does, as read in `generate.py` of LLaDA's GitHub (commit `9182493`; the repository states no licence, so it was read and not copied): with `confidence_eos_eot_inf=True` it assigns `−inf` to the logit of EOS (126081) in the tensor the candidates are taken from and to the logit of EoT (126348) in the logits whose softmax gives the confidence, after the candidates are chosen. At temperature 0 the two tensors are the same object, so both tokens are suppressed in the confidence; at a positive temperature the first is a float64 copy with Gumbel noise that is not used again, so only EoT is. The routine's equivalent is therefore `confidence_eos_token_id=[126081, 126348]` at temperature 0 and `[126348]` at a positive temperature. The publisher's evaluation settings (`EVAL.md` and the OpenCompass configurations) use it at temperature 0. The default of `generate` is `False`, as DLMKit's default.
  - Checked: the rule against hand computations on small logits (`tests/samplers/test_llada_eos_confidence.py`). That the default is unchanged rests on two tests: the recorded outputs of `tests/samplers/test_llada_recorded.py` (tokens, number of calls and the generator's next draws), which pass without modification, and the equality of a step without the option and a step with `confidence_eos_token_id=None` (tokens and generator state). Not checked: the routine was not run with the option, and nothing was compared on the published weights.
- Not reproduced: the routine's other options that change the logits of particular tokens (`logits_eos_inf`, the boost after the end of thinking), and `var_generate`.
- The default (`LLaDASampler()`, which `llada_sampler()` returns) is the default of `generate`: 128 steps, one block, temperature 0, `"low_confidence"`, no guidance. The length to generate is set by `seq_len`, not by the sampler (the routine's default is 128 tokens). This default reproduces the routine's default; it is not a recommendation of the best generation settings.
- Difference from the routine (only in cases that do not occur in the reference runs): when a row has fewer writable positions (positions to generate that are masked) than the number allocated to the step, only those are revealed. The routine then also writes candidates to masked positions after the current block (this happens only when the mask token was chosen at an earlier step).

`DreamSampler` is `diffusion_generate` of `generation_utils.py` in Dream's weight repository.

- The time grid is `linspace(1, eps, num_steps + 1)` (float32), and step `i` goes from `t = times[i]` to `s = times[i + 1]`, calling the model once with the state at `t = times[i]`, the larger of its two times.
- `algorithm="origin"`: reveals each masked position with probability `1 - s/t` (1 at the end), and draws its token. This is the same algorithm as `MaskedAncestralSampler` with `alpha(t) = 1 - t`, this grid and `final_step="reveal"`, but the way the tokens are drawn (temperature, top-p, top-k, softmax in the logits' dtype, the validation of `Categorical`) is the routine's, so the tokens are not the same. It is therefore a separate sampler, not further options on the existing one.
- `"maskgit_plus"`, `"topk_margin"`, `"entropy"`: a token and a confidence (the probability, the difference between the top two probabilities, the negative entropy) are computed for each masked position, and in each row `int(m (1 - s/t))` positions (all of them at the last step; `m` is the average number of masks per row) are revealed in decreasing order of confidence (drawn from the softmax of the confidences if `algorithm_temperature` is positive).
- How the tokens are drawn: divide by the temperature, narrow by top-p and then top-k, and take the softmax in the logits' dtype. With a positive temperature, renormalise and validate as `torch.distributions.Categorical` does, and draw with `torch.multinomial`. When this validation (or the draw) fails, the publisher's routine switches to the most probable token in every row of that step. In bf16 this happens occasionally (once in about 560 steps at positive temperatures in the reference runs). The sampler does the same.
- The default (`DreamSampler()`, which `dream_sampler()` returns) is what the routine uses when no generation configuration is passed to `diffusion_generate`: 512 steps, `eps=1e-3`, `"origin"`, temperature 1.0, `top_k=50`, no top-p. The routine builds the configuration from the model's configuration (`DreamGenerationConfig.from_model_config`), and the old generation defaults that model configurations had in transformers 4.46.2 (`temperature=1.0`, `top_k=50`, `top_p=1.0`) go into it. The routine does not read `top_k: null` in the repository's `generation_config.json`. The routine's actual values were recorded in the reference runs to check this. This default reproduces the actual settings under the transformers the publisher pins; it is not a recommendation of the best generation settings.
- Difference from the routine (only in cases that do not occur in the reference runs): the confidence algorithms reveal the same number in every row (determined from the average number of masks per row). If every row has at least that many writable positions, the selection is the same as the routine's (one `topk` or `multinomial` over the whole batch). When some row has fewer writable positions than that (prompts of different lengths per row on a whole canvas, or the mask token chosen at an earlier step), the routine selects the same number in that row too, and writes the mask token to prompt or padding positions, or fails to draw. The sampler reveals all the writable positions of that row (with a per-row `topk` or `multinomial`), and leaves a row without writable positions unchanged. Fixed positions are never written in either form.
- DiffuCoder: the publisher's `generation_utils.py` is a copy of Dream's, and the only difference that changes generation is that `_sample` sets the end of the time grid to `1e-12` regardless of the configuration's `eps` (["Published models that share a network"](index.md#published-models-that-share-a-network)). `DreamSampler(eps=1e-12)` gives the same. `diffucoder_sampler()` returns this one, and its other values were decided by recording, in the reference runs, the values the routine actually used under the transformers that DiffuCoder's publisher pins (`routine_defaults` in `references/diffucoder-7b-cpgrpo.generation.json`).
- Shift: the Dream port shifts the output to align it with the positions (the first valid position of each row has its own output; [the table in "What a port is"](index.md#what-a-port-is)). The routine shifts every row by one physical position, but it reads outputs only at positions after the prompt, so the generation is the same.
- Padding with the shift: the padding the port is meant for is contiguous, left padding (a prefix of invalid positions) or right padding (a suffix). After at least one valid position, if an invalid position is followed by a valid position, that valid position takes its output from the invalid position's hidden state. In small random models, this output changed when only the invalid token changed under both SDPA and eager attention; it is not a meaningful prediction and may differ between the two implementations. The first valid position after left padding instead keeps its own output. Under eager attention the padding mask is given as an additive bias (eager attention adds a 4-dimensional mask to the scores); at the valid positions of rows padded at either end the outputs agree with SDPA's, tested on small random networks.

**Parameterization and the mask token.** Neither publisher routine excludes the mask token from the tokens it chooses (LLaDA takes the argmax over the whole vocabulary, Dream draws from the softmax over the whole vocabulary). A position where the mask token was chosen stays masked while being counted as revealed, and the numbers of later steps do not make up for it (a mask that remains can be chosen again at a later step). The probabilities are normalised over the whole vocabulary. This matches the `SoftmaxParameterization` of `llada_method()` and `dream_method()` (which puts probability on the mask token too).

The two samplers do not require the `zero_mask_probability` guarantee (the check of `ConfidenceUnmaskingSampler` is unchanged). Instead, they require the network's raw logits as the prediction field `logits` (`Prediction.logits`, in the network's dtype), because the routines' outputs depend bit for bit on computations on the bf16 logits (ties of the bf16 softmax and so on) and cannot be reproduced from float32 `log_probs`. A model whose parameterization does not produce `logits` (SUBS and others) is rejected by the two samplers with `IncompatibleComponentsError`.

`SoftmaxParameterization` produces `logits` in addition to `log_probs` (`logits` is the network's output tensor itself). `log_probs` (the float32 log-softmax) is computed when it is first read (`SoftmaxPrediction`). The two samplers read only `logits`, so they do not create the float32 `[B, L, V]` tensor: for LLaDA, whose vocabulary is 126,464, that tensor is 9 GiB for a batch of 32 rows of length about 600, which exceeded the memory of one GPU (48 GiB). Prediction types have `has(field)`, which answers whether a field is held without computing it, and the `provides` check of `predict` uses it.

Since the mask token can remain in the output, the output of the two samplers (`SamplerOutput`) holds, per row, the number of masks left at generated positions in `num_masked` (`[B]`) (`None` for the other samplers), so callers do not have to scan the tokens.

**Agreement.** The samplers on the ports give the tokens of the publishers' routines, in both the loop form and the step form, in bf16 on the GPU, in the recorded configurations, 8 each for LLaDA-8B-Instruct and Dream-v0-Instruct-7B and 33 more on LLaDA-8B-Base, LLaDA 1.5, Dream-v0-Base-7B and DiffuCoder-7B-cpGRPO; other option combinations and generation on the CPU are not verified ([Validation](../validation/published-ports.md#the-references-and-tests-of-the-llada-and-dream-ports)).

**Examples.** Both download published weights (about 16 GB in bf16 for LLaDA-8B, about 15 GB for DiffuCoder-7B-cpGRPO) and need a GPU. LLaDA-8B-Instruct answering two chat prompts of different lengths with `llada_sampler()`:

```python downloads
import torch
from transformers import AutoModel, PreTrainedTokenizerFast

import dlmkit.models  # registers LLaDAModelLM with AutoModel
from dlmkit.methods import llada_method, llada_sampler

repository = "GSAI-ML/LLaDA-8B-Instruct"
revision = "08b83a6feb34df1a6011b80c3c00c7563e963b07"
# DLMKit's port of the network (no remote code).
model = AutoModel.from_pretrained(repository, revision=revision, dtype=torch.bfloat16)
model = model.to("cuda").eval()
# The publisher's tokenizer, read without the publisher's code.
tokenizer = PreTrainedTokenizerFast.from_pretrained(
    repository, revision=revision, padding_side="left"
)

# The published chat template, applied by the transformers tokenizer.
questions = ["What is the capital of France?", "Write a haiku about the sea."]
texts = [
    tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        add_generation_prompt=True,
        tokenize=False,
    )
    for question in questions
]
prompt = tokenizer(texts, add_special_tokens=False, padding=True, return_tensors="pt")

# llada_sampler() has the defaults of LLaDA's own routine (128 steps); the
# padding of the shorter prompt is neither attended to nor generated.
out = llada_sampler().sample(
    model,
    method=llada_method(),
    prompt_ids=prompt["input_ids"].to("cuda"),
    attention_mask=prompt["attention_mask"].to("cuda"),
    seq_len=prompt["input_ids"].shape[1] + 128,
    generator=torch.Generator("cuda").manual_seed(0),
)
answers = tokenizer.batch_decode(
    out.tokens[:, prompt["input_ids"].shape[1] :], skip_special_tokens=True
)
print(answers)

# The same call with the model's own generate, from a new generator with the
# same seed: the one above has been drawn from.
ids = model.generate(
    prompt["input_ids"].to("cuda"),
    prompt["attention_mask"].to("cuda"),
    max_new_tokens=128,
    generator=torch.Generator("cuda").manual_seed(0),
)
```

`generate` is described [below](#lladas-generate). This example was not run with it; what `generate` was compared on is there.

DiffuCoder-7B-cpGRPO with the settings of its model card:

```python downloads
import torch
from transformers import AutoModel, Qwen2Tokenizer

import dlmkit.models  # registers DreamModel with AutoModel
from dlmkit.methods import dream_method
from dlmkit.samplers import DreamSampler

# DiffuCoder runs on Dream's port, with Dream's method.
repository = "apple/DiffuCoder-7B-cpGRPO"
revision = "98bc42bfd871eeec92fd0a8439ab34f75b405204"
model = AutoModel.from_pretrained(repository, revision=revision, dtype=torch.bfloat16)
model = model.to("cuda").eval()
tokenizer = Qwen2Tokenizer.from_pretrained(repository, revision=revision)
text = tokenizer.apply_chat_template(
    [{"role": "user", "content": "Write a function that reverses a list."}],
    add_generation_prompt=True,
    tokenize=False,
)
prompt = tokenizer(text, add_special_tokens=False, return_tensors="pt")
# The routine ends the time grid at 1e-12; the rest are the model card's
# settings (one token per step).
sampler = DreamSampler(
    256,
    eps=1e-12,
    algorithm="entropy",
    algorithm_temperature=0.0,
    temperature=0.4,
    top_p=0.95,
    top_k=None,
)
out = sampler.sample(
    model,
    method=dream_method(),
    prompt_ids=prompt["input_ids"].to("cuda"),
    seq_len=prompt["input_ids"].shape[1] + 256,
    generator=torch.Generator("cuda").manual_seed(0),
)
answer = tokenizer.decode(out.tokens[0, prompt["input_ids"].shape[1] :])
print(answer.split("<|dlm_pad|>")[0])

# The same call with the model's own generate, from a new generator with the
# same seed. eps has to be given, and top_k=0 is the sampler's None.
ids = model.generate(
    prompt["input_ids"].to("cuda"),
    max_new_tokens=256,
    eps=1e-12,
    steps=256,
    algorithm="entropy",
    algorithm_temperature=0.0,
    temperature=0.4,
    top_p=0.95,
    top_k=0,
    generator=torch.Generator("cuda").manual_seed(0),
)
```

`generate` is described [below](#dreams-generate). This example was not run with it; what `generate` was compared on is there.

DiffuCoder's weights are licensed for non-commercial research only ([Licensing](../licensing.md)).

### LLaDA's `generate`

`LLaDAModelLM.generate` runs `llada_sampler()` with `llada_method()`, the defaults that the class declares, and returns the tokens of `sampler.sample(model, ...)` with the same generator state:

```python
import torch

from dlmkit.models import LLaDAConfig, LLaDAModelLM
from dlmkit.samplers import LLaDASampler

torch.manual_seed(0)
model = LLaDAModelLM(
    LLaDAConfig(
        vocab_size=64,
        d_model=32,
        n_layers=2,
        n_heads=4,
        mlp_hidden_size=64,
        max_sequence_length=32,
        mask_token_id=63,
        pad_token_id=0,
        eos_token_id=0,
    )
).eval()
prompt = torch.tensor([[5, 6, 7], [0, 8, 9]])
attention_mask = torch.tensor([[1, 1, 1], [0, 1, 1]])  # padded on the left

ids = model.generate(prompt, attention_mask, max_new_tokens=8, steps=4)
assert ids.shape == (2, 3 + 8)
output = model.generate(
    prompt, attention_mask, max_new_tokens=8, steps=4, return_dict_in_generate=True
)
assert torch.equal(output.sequences, ids)
assert output.nfe == 4 and output.num_masked.shape == (2,)

# The same with the sampler, whose method can be left out too.
sampled = LLaDASampler(num_steps=4).sample(
    model, prompt_ids=prompt, attention_mask=attention_mask, seq_len=3 + 8
)
assert torch.equal(sampled.tokens, ids)
```

| `generate` | `LLaDASampler` and `sample` | The publisher's `generate` | Default |
|---|---|---|---|
| `input_ids` | `prompt_ids` | `prompt` | required |
| `attention_mask` | `attention_mask` | `attention_mask` | none |
| `max_new_tokens` | `seq_len` − prompt length | `gen_length` | 128, the publisher's |
| `steps` | `num_steps` | `steps` | 128 |
| `block_length` | `block_length` | `block_length` | one block |
| `temperature` | `temperature` | `temperature` | 0 |
| `remasking` | `remasking` | `remasking` | `"low_confidence"` |
| `cfg_scale` | `cfg_scale` | `cfg_scale` | 0 |
| `confidence_eos_token_id` | `confidence_eos_token_id` | `confidence_eos_eot_inf` (a switch; see above) | none |
| `generator` | `generator` | none (torch's global generator) | torch's default generator |

- **The length.** Without `max_new_tokens`, 128 positions are generated: the default `gen_length` of LLaDA's `generate.py`, and LLaDA's value only, not one for every model. A `block_length` that is given must divide it.
- **What it returns.** The prompts and the generated tokens. With `return_dict_in_generate=True`, a `dlmkit.models.DiffusionGenerateOutput` (a `ModelOutput`) with `sequences`, `nfe` (the number of model calls), `num_masked` (per row, the generated positions that still hold the mask token) and `lengths`, which is `None` for LLaDA.
- **No end-of-sequence rule.** Every row has `max_new_tokens` generated positions, and tokens after an end-of-sequence token are returned as they are. `confidence_eos_token_id` changes the order in which positions are revealed; it does not stop anything.
- **It is not transformers' `generate`.** The model does not derive from `GenerationMixin`: `can_generate()` is false, and no `generation_config` is read, attached or saved. Arguments of transformers' that are not in the table (`generation_config`, `max_length`, `eos_token_id`, `logits_processor`, `stopping_criteria`, `streamer`, `num_beams`, `num_return_sequences`, ...) raise `TypeError`. The `generation_config.json` of the three published checkpoints was read once, from local copies: it holds token ids and a version only, none of the settings above.
- **Another method or sampler.** `generate` takes neither: call `sampler.sample(model, method=method, ...)`. A setting that is left out, or `None`, has the value of `llada_sampler()`. Whether the weights were trained with the default method is not checked.
- **Subclasses.** A subclass that overrides `forward` does not generate until it declares `default_method` and `default_sampler` again (`TypeError`). The settings above are passed to `default_sampler` by name when they are given, so a `default_sampler` of your own that takes none works for a `generate` without settings.
- **Wrapped models.** A PEFT `PeftModel` with LoRA adapters, made without a `task_type`, hands `generate` to the model inside, which has the adapters in its layers. Only that form was tested: PEFT's wrapper for the task type `CAUSAL_LM` expects a `prepare_inputs_for_generation`, which this model does not have. Other kinds of adapters were not tested: with one that works in the `PeftModel`'s own `forward` (prompt tuning, for example), `generate` does not go through it, so use a sampler on the `PeftModel`. `DataParallel` and `DistributedDataParallel` have no `generate`: call `sampler.sample(wrapper, ...)`, which goes through the wrapper. `generate` of the model inside bypasses it: `DataParallel` does not distribute the calls, and the wrapper's hooks do not run.
- **Checked** on small random models on the CPU (`tests/models/test_llada_generate.py`): the tokens, `nfe`, `num_masked` and the generator's state are those of the sampler, bit for bit. The same tests, with those of the refused arguments, `can_generate()` and saving, also pass with transformers 5.24.0, the lower bound.
- **Compared with the publisher's routine** on the published LLaDA-8B-Instruct weights, in bfloat16 on one GPU: on the eight recorded runs the tokens and the number of mask tokens left are the routine's ([the evidence](../validation/published-ports.md#evidence-llada-8b-instruct)). Not verified: `generate` of LLaDA-8B-Base and LLaDA 1.5 on their published weights, on the CPU with published weights, and with other settings, among them `confidence_eos_token_id`.

### Dream's `generate`

`DreamModel.generate` runs `DreamSampler` with `dream_method()`, the method that the class declares, and returns the tokens of `sampler.sample(model, ...)` with the same generator state. It serves the Dream and the DiffuCoder checkpoints, and `eps` says which:

```python
import torch

from dlmkit.methods import diffucoder_sampler, dream_sampler
from dlmkit.models import DreamConfig, DreamModel
from dlmkit.samplers import DreamSampler

torch.manual_seed(0)
model = DreamModel(
    DreamConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        mask_token_id=63,
        pad_token_id=0,
        bos_token_id=0,
        eos_token_id=0,
    )
).eval()
prompt = torch.tensor([[5, 6, 7], [0, 8, 9]])
attention_mask = torch.tensor([[1, 1, 1], [0, 1, 1]])  # padded on the left

# eps=1e-3 for a Dream checkpoint, eps=1e-12 for a DiffuCoder one.
ids = model.generate(
    prompt,
    attention_mask,
    max_new_tokens=8,
    eps=1e-3,
    steps=4,
    generator=torch.Generator().manual_seed(1),
)
assert ids.shape == (2, 3 + 8)

# The same with the sampler, whose method can be left out too.
sampled = DreamSampler(num_steps=4, eps=1e-3).sample(
    model,
    prompt_ids=prompt,
    attention_mask=attention_mask,
    seq_len=3 + 8,
    generator=torch.Generator().manual_seed(1),
)
assert torch.equal(sampled.tokens, ids)

# Without eps nothing is chosen.
try:
    model.generate(prompt, attention_mask, max_new_tokens=8)
except TypeError as error:
    assert "eps=0.001 for Dream" in str(error)
    assert "eps=1e-12 for DiffuCoder" in str(error)
assert (dream_sampler().eps, diffucoder_sampler().eps) == (1e-3, 1e-12)
```

| `generate` | `DreamSampler` and `sample` | The publishers' `diffusion_generate` | Default |
|---|---|---|---|
| `input_ids` | `prompt_ids` | `inputs` | required |
| `attention_mask` | `attention_mask` | `attention_mask` | none |
| `max_new_tokens` | `seq_len` − prompt length | `max_new_tokens` | required |
| `eps` | `eps` | `eps` (Dream); fixed at `1e-12` (DiffuCoder) | required |
| `steps` | `num_steps` | `steps` | 512 |
| `algorithm` | `algorithm` | `alg` | `"origin"` |
| `temperature` | `temperature` | `temperature` | 1.0 |
| `top_p` | `top_p` | `top_p` | none; 1 is none too |
| `top_k` | `top_k` | `top_k` | 50; 0 is none |
| `algorithm_temperature` | `algorithm_temperature` | `alg_temp` | none; 0 is none too |
| `generator` | `generator` | none (torch's global generator) | torch's default generator |

- **`eps` is required.** The two publishers' routines are the same but for the end of the time grid: `1e-3` in Dream's, `1e-12` in DiffuCoder's. The class and the network's settings are the same, so the model cannot tell which one it is. The published `generation_config.json` does not tell either: the three DiffuCoder files hold `eps: 0.001`, which DiffuCoder's routine does not read. Without `eps`, `generate` raises `TypeError` with the two values before the model is called, and so does what else would need a sampler of the class: `evaluate` with a generation task and a `HarnessLM` that generates, without `sampler=`. A wrong `eps` is not noticed.
- **The length is required.** The publishers' routine has no length of its own: without one it falls back to transformers' generic 20 tokens and warns that `max_new_tokens` should be given. The examples of the publishers' README files use different values.
- **`None` is the default, also for `top_k`.** A setting that is left out, or `None`, has the value of `dream_sampler()`, which but for `eps` is that of `diffucoder_sampler()`. So `top_k=None` is 50 here, while `DreamSampler(top_k=None)` keeps all tokens; that is `top_k=0`, as in transformers' `generate`.
- **The settings of the published files are not used.** The `config.json` and the `generation_config.json` of the five checkpoints were read once, from local copies. But for Dream-v0-Base-7B's, which has no settings, the generation configurations hold `temperature: 0.0` and `top_k: null`; the defaults here are what the routine uses when it is called without a generation configuration ([above](#generation)). To generate with the values of those files, pass `temperature=0.0, top_k=0`.
- **As LLaDA's `generate`.** What is returned (`lengths` is `None`), the absence of an end-of-sequence rule, the arguments of transformers' that raise `TypeError`, another method or sampler, subclasses and wrapped models are as described [for LLaDA](#lladas-generate). A subclass for the models of one publisher can declare a `default_sampler` that needs no `eps`; the evaluation then needs no `sampler=`.
- **Checked** on small random models on the CPU (`tests/models/test_dream_generate.py`), with and without the shift of the output: the tokens, `nfe`, `num_masked` and the generator's state are those of the sampler, bit for bit.
- **Compared with the publishers' routines** on the published weights of Dream-v0-Instruct-7B (`eps=1e-3`) and DiffuCoder-7B-cpGRPO (`eps=1e-12`), in bfloat16 on one GPU: on the eight and nine recorded runs the tokens and the number of mask tokens left are the routine's ([the evidence](../validation/published-ports.md#evidence-dream-and-diffucoder-7b-cpgrpo)). Not verified: `generate` of Dream-v0-Base-7B and of the DiffuCoder Base and Instruct models on their published weights, on the CPU with published weights, and with other settings.
