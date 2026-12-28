# DiffusionGemma

This page covers DiffusionGemma (`google/diffusiongemma-26B-A4B-it`): DLMKit's class, which extends transformers' own, the form of state its call computes, saving and adapters, and what is not refused. Text only, and for inference only.

Status: implemented (since 0.4.0; the class that extends transformers' is on `main` and in no release yet).

## The class

transformers has its own DiffusionGemma. DLMKit's `DiffusionGemmaForBlockDiffusion` (in `dlmkit.models`) is a subclass of transformers' class of the same name, which adds the call and the declarations of DLMKit's methods and samplers. One object does both. In this outline each `...` is a placeholder for your own value; [the guide](../guides/train-and-sample.md#11-diffusiongemma) has a complete example that runs:

```text
from dlmkit.models import DiffusionGemmaForBlockDiffusion

model = DiffusionGemmaForBlockDiffusion.from_pretrained(checkpoint, dtype=...)
output = model.generate(input_ids, ...)                                         # transformers' generation
output = diffusion_gemma_sampler().sample(model, prompt_ids=..., seq_len=...)   # DLMKit's sampler
```

The configuration, the names of the tensors, `generate` and `save_pretrained` are transformers', and the class adds no weight. Use `generate` to generate; DLMKit's sampler is for its evaluation, for comparing samplers and for passing a random generator.

`forward` holds two calls. Without `timestep` it is transformers' own: the arguments go to transformers' `forward` as they were given, and its output comes back. With `timestep` it is DLMKit's [network call](../concepts/model.md#calling-a-network), for text and for inference: one form of state (a clean prefix read causally, then a canvas), and only the cache that its `new_cache()` builds ([below](#the-state-and-the-cache)). A call that mixes the two is refused: an argument that only transformers' call takes beside a `timestep` (`TypeError`), and `latents` or `self_condition` without one (`ValueError`).

**A forgotten `timestep` is not noticed.** The two calls share `input_ids`, `attention_mask`, `position_ids` and `cache`, so the arguments do not tell which one was meant, and there is no general guard: code that calls the model directly, such as a training loop of your own, and leaves the `timestep` out runs transformers' computation, which may succeed and return logits of another meaning. `timestep` is a keyword here, not the second positional argument. `predict` of a bound method always passes it, and so does `method.loss`, whose objectives predict through `predict` (`diffusion_gemma_method` itself is for inference and refuses the loss): use them rather than the direct call.

**Two classes with one name.** What tells them apart is where they are imported from. DLMKit's is not registered with the Auto classes, and importing DLMKit does not change what they give:

| Read with | Class | DLMKit's samplers |
|---|---|---|
| `dlmkit.models.DiffusionGemmaForBlockDiffusion.from_pretrained` | DLMKit's | take it |
| `AutoModelForImageTextToText` or `AutoModelForMultimodalLM` | transformers' `DiffusionGemmaForBlockDiffusion` | refuse it |
| `AutoModel` | transformers' `DiffusionGemmaModel`, without the output layer | refuse it |

This holds for a checkpoint that DLMKit's class saved too: `config.json` names the class by its name alone.

What else to know:

- **The method.** The class declares `diffusion_gemma_method(vocab_size=...)`, with its own vocabulary, as its [default method](../concepts/samplers.md#the-defaults-of-a-class), so the samplers and the evaluation take the model without `method=`. The sampler is not chosen for you.
- **Saving.** `save_pretrained` writes the files transformers' class writes, and each class reads the other's. A whole model pickled with `torch.save(model)` records DLMKit's class and its module; use `save_pretrained` for a file to keep.
- **An encoder that is not causal** (`use_bidirectional_attention="all"` or `is_causal=False` in the text configuration) is refused when the model is built (`ValueError`). transformers' class builds it.
- **Vision.** transformers' class always builds the vision tower, and DLMKit's call does not use it. At the published size the tower and its projection have 572,792,112 parameters, about 1.1 GB in bfloat16 (computed from the count, not measured). With `device_map` they can stay on the disk.
- **`layer_scalar`.** Each encoder and decoder layer has this buffer, stored separately for the two. When a checkpoint lacks the encoder's, transformers reports them as missing keys and leaves their values undefined. The class repairs nothing, so for a checkpoint of unknown origin check `missing_keys` with `from_pretrained(..., output_loading_info=True)`.
- **Hooks.** A prediction calls the model, so its own forward hooks run, once per call. DLMKit's call then runs the text encoder, the decoder and the output layer directly: hooks on those and on the modules inside them run. Hooks on the `forward` of the base model (`model.model`) and of its encoder with vision do not.
- **PEFT.** Adapt the model and pass the `PeftModel` as the model. Leave `task_type` out of the PEFT configuration: with one, PEFT's class for that task passes arguments of its own to the call. Name the text layers in `target_modules`: `"q_proj"` alone also matches the vision tower, and PEFT then raises. The adapters can be used, merged, saved and read again, but not trained through this method.
- **The cache is checked after writing.** After the encoder writes, each cache layer must report the clean prefix's length and hold the keys and values transformers keeps of it (the last `sliding_window - 1` positions in a sliding layer, all in a full one). Otherwise the call raises `ValueError`, with a note to discard the cache when it is the number held that is wrong. The check counts positions; it does not show that their contents are right.
- **Placement.** With `device_map`, keep the token embeddings and `lm_head` on the device the model runs on ([Known limitations](../concepts/methods.md#known-limitations)).

### A bare transformers model is not refused everywhere

`diffusion_gemma_method().bind(model)` with an object of transformers' own class does not raise: binding compares what the components require, and this method's objective requires nothing. The sampler then refuses the model when it starts, and `predict` refuses the network's one form of state, both with an `IncompatibleComponentsError` that names DLMKit's class, before the model runs. A state of tokens and one time alone is **not** refused: the `forward` of transformers' class runs, and its logits are not this method's prediction. DLMKit's class refuses that state. A `PeftModel` around an object of transformers' class behaves in the same way.

## The state and the cache

DiffusionGemma (arXiv:2608.00146) is an encoder and a decoder that share their weights: the encoder reads the clean tokens causally and leaves only their keys and values, in a cache, to the decoder, which reads that cache and the canvas bidirectionally. DLMKit's call runs transformers' own modules as transformers' generation does, on transformers' own cache and with the masks transformers' own builders make; it adds the routing and the checks of the state. It computes one form of state only, and raises `ValueError` before computing anything for any other:

1. one time per position, `timestep` `[B, L]`;
2. the positions with the time 0, the clean prefix `0 .. P − 1`, come first, the same in every row, with `P ≥ 1` counting cached positions;
3. at least one position after them has a positive time (the canvas);
4. each clean row `i < P` attends to exactly the keys `0 .. i`, and each canvas row to every key `0 .. L − 1`;
5. no padding (no mask, or a `[B, L]` mask that is all true), and the positions `0 .. L − 1` (`p .. L − 1` after `p` cached positions).

The checks enforce the form, not that the prefix is clean: the time 0 is the call's mark of a clean token, and keeping the prefix clean is the caller's duty. What they catch is a time and a structure that disagree (noise given the time 0, a clean position given a positive time). The clean positions go through the encoder and the canvas through the decoder; a call without a cache makes the same two calls on a cache of its own. Its output is float32 logits at every position after transformers' output path (the final norm, the output layer, float32 and the soft cap): at a canvas position transformers' logits, and at a clean position, which transformers' model does not output, the encoder's last hidden state through the same path. Parameterize it with `SoftmaxParameterization`.

- The window and the cache. The cache is transformers' own, `model.new_cache()`: the `DynamicCache` built from the text configuration, as transformers' generation builds it, with a `DynamicSlidingWindowLayer` per sliding-attention layer and a `DynamicLayer` per full-attention layer. A sliding layer keeps the keys and values of the last `W − 1` positions written (`W` is `sliding_window`) and reports every position written; a full layer keeps every position. A call without a cache makes the same two calls on a new one of its own. The call passes the cache to transformers' encoder and decoder unchanged, with the masks of transformers' own builders (`create_masks_for_generate` for the encoder, over an all-true padding mask; `create_diffusion_decoder_attention_mask` for the decoder, which gives the decoder no mask for a cache without padding) and the positions as int32 tensors, as transformers' generation does; it builds no mask of its own. So in the sliding layers every canvas row sees the last `W − 1` clean positions and the whole canvas, the keys the sliding layer keeps, and in the full layers every position: the canvas rows do not use every key the structure allows; the one accepted form makes this the only case.
- The cache of a clean prefix. The call takes only a cache of the form `new_cache()` builds, and checks it before computing anything (`ValueError` otherwise): the same number of layers, each of the same class in the same order, each sliding layer with the configuration's window, and no layer recording its past. A plain `DynamicCache()` (no layers until it is written, then plain ones) is refused: it would make transformers' classes compute along another path than its generation. The class declares the layer classes it accepts, `cache_layer_types = (DynamicLayer, DynamicSlidingWindowLayer)`; `predict` checks each layer's class against it and the call checks their order. The call appends only the new clean positions, through the encoder; the decoder appends nothing. So a `predict` that commits canvas positions raises `ValueError` (it checks that the positions it commits were written). After writing, the call checks what was written (above). It declares `prefix_cache` only when the rotary embedding of every layer type is `"default"` or `"proportional"` (the published ones); the configuration sets one rotary embedding per layer type, which the class checks itself, and under another a `cache` raises `ValueError`. Every check of the state and of the cache comes before the encoder writes; the check of what was written, the decoder and the output layer come after. Called directly, as the other networks that take the cache, the class does not restore the cache when the call fails; `predict` cuts it back, as far as transformers' layers allow (next).
- Cutting the cache back. A sliding layer cannot be cut back once it reports `W` positions or more: it has dropped the earlier keys, and transformers' `crop` raises `RuntimeError`. So `predict` cuts the cache back as for every network while every layer reports fewer than `W` positions after the call, and otherwise cannot: when a call fails after the encoder wrote that far, `predict` raises the call's error with the note that the cache could not be cut back and should be discarded; when a successful call wrote more clean positions than it commits (a `commit_until` below the clean prefix, or `None`, which commits nothing), `predict` raises transformers' `RuntimeError` with the same note. In both cases the cache is left partly cut back: a full-attention layer before the first sliding layer may already have been cut, so the layers can report different lengths (in the published configuration and the tested one the first layer is a sliding one, and the cache is left as the call wrote it). `DiffusionGemmaSampler` commits exactly the clean prefix it writes, on the first step of each canvas, and its other steps write nothing.
- Self-conditioning. `self_condition` holds logits `[B, L, V]`, the previous estimate as transformers' generation feeds it back to the decoder. A canvas position whose values are all `-inf` has no estimate; in each row, every canvas position has one or none (`ValueError` otherwise). The decoder gets what transformers' generation gives it: no logits and no mask when no row has an estimate, the logits and no mask when every row has one. A batch that mixes rows with and without an estimate, which generation never makes, is DLMKit's own form: the rows without one are set to 0 and get transformers' per-row `self_conditioning_mask` false (compared with transformers' model called with the same mask). The clean positions' values are not read.

What was compared with transformers' own class, on small models and on the published weights, and with which class of DLMKit's, is in [What the tests compare](../validation/models-and-methods.md).
