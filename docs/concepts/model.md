# Model structure

This page describes the composed model: its configuration, how it calls a network, prediction and loss, swapping, saving and loading, the presets, and what an objective requires of the model. It is for anyone who builds, trains or extends a model; [Swap one component](../guides/swap-a-component.md) is the step-by-step version of swapping.

Status: implemented (first released in 0.1.0; later additions are noted where they are described)

The whole assembly is one model, `DiffusionLanguageModel` (a `PreTrainedModel`). Its configuration is one `config.json` (`DiffusionLanguageModelConfig`), and the loss is computed inside `forward`.

## Configuration

The parts that hold weights (the network and the representation) hold nested configurations registered with `AutoConfig`. Weightless components are held by registered name and arguments (the registry of [Registry](registry.md)).

```json
{
  "model_type": "dlmkit_diffusion_language_model",
  "network": {"model_type": "dlmkit_ddit", "vocab_size": 50258, "hidden_size": 768, "...": "..."},
  "representation": null,
  "process": {"type": "masked", "mask_token_id": 50257, "schedule": {"type": "log_linear", "eps": 0.001}},
  "parameterization": {"type": "subs"},
  "objective": {"type": "mdlm", "time_sampler": {"type": "uniform", "eps": 0.001, "low_discrepancy": true, "independent_strata": true}},
  "sampler": {"type": "masked_ancestral", "time_grid": {"type": "linear_time_grid", "num_steps": 1000, "t_start": 1.0, "t_end": 1e-05}, "sampling_dtype": null, "final_step": "argmax"},
  "time_input": "t"
}
```

- `__init__` rebuilds everything from the configuration. The network and the representation are built with `AutoModel.from_config` and placed as the direct children `network` and `representation`. The components are built with `dlmkit.registry.from_config` and placed as the direct children `process`, `parameterization` and `objective`. A nested configuration is the same object in the composed model's configuration and in the network's (a change through either is saved).
- `sampler` is the registered configuration of the default sampler (or `None`), which `default_sampler` in [Registration and the default sampler](samplers.md#registration-and-the-default-sampler) builds and `model.generate` uses (["`model.generate`"](samplers.md#modelgenerate)). The model's computation does not use it.
- `time_input` is the time passed to the network: `"t"` (the time itself) or `"total_noise"` (the total noise `-log alpha_t` of the discrete family; SEDD's conditioning). The model computes the total noise from the process in float64 and passes it cast to float32.
- At assembly and on a swap, `check_assembly` checks the combination, in this order, and a mismatch raises `IncompatibleComponentsError`:
  1. `dlmkit.protocols.check_components` (the declarations of the objective and the parameterization);
  2. if `time_input = "total_noise"`, that the process satisfies `HasInterpolatingMarginal` and that the total noise at `t = 1` is finite in float64 and float32;
  3. that the network's `vocab_size` equals the process's `vocab_size` and contains `mask_token_id`;
  4. that the network's `embedding_dim` equals the representation's, and that the network's `vocab_size` equals the representation's (a network that reads continuous states and returns logits over the representation's tokens);
  5. that the state type the network reads (`state_type`) is the state type the objective produces;
  6. the capabilities the objective requires of the network and the process (`check_capabilities`, [Attention structure, position ids and a time per position](attention-structure.md)).

  What a parameterization reads from the network's raw output (logits or a continuous state) is not checked: a parameterization that expects a state, such as `X0Parameterization`, is assembled with a network that returns logits, and the converse is assembled too; the mismatch shows only later, as a shape error or, when the shapes broadcast, as a misleading loss.

- Weightless components have no weights, so they do not appear in the state dict.

## Calling a network

Each network is a `PreTrainedModel` that can be used on its own, registered with its configuration class in `AutoConfig` / `AutoModel` when `dlmkit.models` is imported (`auto_map` and `trust_remote_code` are not used). All are called the same way.

```text
network(input_ids=None, timestep=None, attention_mask=None, *, latents=None, ...) -> NetworkOutput
```

- Pass exactly one of `input_ids` (tokens `[B, L]`) and `latents` (continuous states `[B, L, D]`): the one the network reads. Passing the other raises `ValueError`.
- `timestep`: `[B]`. The network's time input (`t`, or the total noise the composed model chose). A network that declares `positionwise_time` also takes `[B, L]`.
- `attention_mask`: `[B, L]`, True (or 1) at valid positions. Integer masks in the transformers convention are also read.
  - A network that declares `attention_structure` also takes a structured `[B, 1, L, L]` mask (True or 1 where the query may attend to the key), applied as given. Every query must allow at least one key (in a direct call, the output of a row that allows none is unspecified and not refused; [Attention structure, position ids and a time per position](attention-structure.md)).
  - For DDiT, Transformer, Nemotron-Labs-Diffusion, DiffusionGemma and FLUNG 8B, other shapes and values raise `ValueError`.
  - LLaDA and Dream convert a 2-dimensional mask to booleans without checking its shape or values; a mask with another number of dimensions is checked as a structured one (other shapes and values raise `ValueError`).
- `position_ids` (keyword, networks that declare `position_ids`): `[B, L]` or `[1, L]` integers, the positions to encode.
- `cache` (keyword, networks that declare `prefix_cache`; since 0.2.9): a transformers `DynamicCache` holding the keys and values of `p` earlier positions in every attention layer. Each layer appends those of the `L` positions given and attends to all `p + L`; `attention_mask` is then `[B, p + L]` or `[B, 1, L, p + L]`, and the positions default to `p .. p + L − 1`. The cache keeps what was appended; `predict` cuts it back ([The cache of a clean prefix](attention-structure.md#the-cache-of-a-clean-prefix)).
- `self_condition` (keyword, networks that declare `self_condition`; since 0.3.0): the previous estimate of the clean data, one entry per position, `[B, L, ...]`; its trailing shape and meaning are the network's (ELF, and DDiT and Transformer with `self_condition=True`: the previous clean state, `[B, L, D]`). The network uses its own "none" (ELF, DDiT and Transformer: zeros) when it is omitted. DiffusionGemma reads logits `[B, L, V]` and marks a canvas position without an estimate by all `-inf` (below).
- `target_time` (keyword, networks that declare `target_time`): the target time of a network that takes two times (a flow map, which jumps from `timestep` to it), in the forms of `timestep` (a single time, `[B]`, or `[B, L]`). It has a meaning only at the positions whose time is positive, and nothing the network computes depends on it at the positions of time 0 ([The target time](attention-structure.md#the-target-time)).
- `clean_tokens` (keyword, networks that declare `clean_tokens`): the token ids of the clean positions, `[B, L]` integers in the dtype the state holds them in. It has a meaning only at the positions whose time is 0, and nothing the network computes depends on it at the positions of positive time, whatever id stands there ([The clean tokens and the log-SNR](attention-structure.md#the-clean-tokens-and-the-log-snr)).
- `log_snr` (keyword, networks that declare `log_snr`): the noise level as the log signal-to-noise ratio, in the forms of `timestep` (a single value, `[B]`, or `[B, L]`) and in the dtype the state holds it in (a float64 value stays float64). It has a meaning only at the positions whose time is positive, and nothing the network computes depends on it at the positions of time 0 (the same page).
- Inputs specific to a network are passed after these, by keyword (ELF: `guidance_scale`, `decode`).
- The return value is a `NetworkOutput`, whose `logits` is the raw output: logits over the vocabulary `[B, L, V]` for networks that read tokens, and for networks that read continuous states either `[B, L, D]` or, for DDiT and Transformer with `output="logits"` and for FLUNG 8B, logits `[B, L, V]`. The parameterization gives it its meaning.

| Network | Configuration | Reads | Notes |
|---|---|---|---|
| `DDiTModel` | `DDiTConfig` (`model_type` `dlmkit_ddit`) | Tokens given `vocab_size`, continuous states given `embedding_dim`; with continuous states, `output="logits"` returns logits over `vocab_size` instead of states, and `self_condition=True` also reads a previous estimate of the clean state | The DiT shape and names of the MDLM and SEDD reference implementations. `time_conditioning`. `rotary_frequencies` (since 0.2.0): the float32 expression of the rotary frequencies, `"negative_power"` (`10000^(-2j / d)`, the default, which the recorded reference outputs use) or `"reciprocal"` (`1 / 10000^(2j / d)`, that of the published BD3-LM network, which the `bd3lm` format selects); other values are refused when the configuration is built, and a configuration saved without the field reads the default. Structured masks and position ids; a time per position and the cache of a clean prefix without time conditioning |
| `TransformerModel` | `TransformerConfig` (`dlmkit_transformer`) | As above | DLMKit's own bidirectional Transformer conditioned on time. Structured masks and position ids |
| `ELFModel` | `ELFConfig` (`dlmkit_elf`) | Continuous states and the fields of `ELFState` | The maximum sentence length is `max_position_embeddings`, because transformers 5.26 refuses to save a model configuration that has an attribute named `max_length`, which it takes for a generation argument |
| `LLaDAModel` | `LLaDAConfig` (`dlmkit_llada`) | Tokens | The port of LLaDA ([Ports of published models](../models/index.md)). Does not read the time. Structured masks and position ids |
| `DreamModel` | `DreamConfig` (`dlmkit_dream`) | Tokens | The port of Dream ([Ports of published models](../models/index.md)). Uses transformers' `Qwen2Model` bidirectionally. Does not read the time. Without `shift_logits`, `attention_mask` also accepts a structured `[B, 1, L, L]` mask (SDPA and eager attention only), and position ids |
| `NemotronDiffusionModel` (since 0.1.1) | `NemotronDiffusionConfig` (`dlmkit_nemotron_diffusion`) | Tokens | The port of Nemotron-Labs-Diffusion ([Nemotron-Labs-Diffusion](../models/nemotron-labs-diffusion.md)). Uses transformers' `Ministral3Model` bidirectionally. Does not read the time. `attention_mask` also accepts a structured `[B, 1, L, L]` mask (SDPA and eager attention only); position ids |
| `DiffusionGemmaModel` | `DiffusionGemmaConfig` (`dlmkit_diffusion_gemma`) | Tokens | The network of DiffusionGemma, text only; the published checkpoint is read by `from_pretrained` (below). Holds transformers' own `DiffusionGemmaEncoderTextModel` (subclassed only to initialise its layers' `layer_scalar` buffer, which transformers' rule leaves out) and `DiffusionGemmaDecoderModel` and an output layer, tied as transformers ties them, and no vision tower. Reads the time, and takes one form of state only: a clean prefix (times 0, attending causally per token) followed by one canvas (positive times, attending to every position), without padding, with the positions `0 .. L − 1`; any other state raises `ValueError` before anything is computed (below). Returns float32 logits after the soft cap at every position |
| `FLUNGModel` | `FLUNGConfig` (`dlmkit_flung`) | Continuous states of width `hidden_size` (`embedding_dim`), with a self-conditioning input and a target time | The network of the published FLUNG 8B weights (`black-forest-labs/flung-8b`), written by DLMKit; the publisher's code is not used (below). Reads the time (a single time, `[B]` or `[B, L]`) and the target time; returns logits over `vocab_size`. Structured masks, position ids, a time per position, the cache of a clean prefix, self-conditioning and the target time |

**Self-conditioning in DDiT and Transformer**. With `self_condition=True` in `DDiTConfig` or `TransformerConfig` (only with `embedding_dim`; with tokens the configuration raises `ValueError`, and a value that is not a bool raises `TypeError`), the network declares the capability `"self_condition"` besides its others and reads `[latents, self_condition]` through `self_condition_proj` (a linear map from `2D` to `D`) before `in_proj`. Its weight starts at `[I | 0]` and its bias at zero, and the layer draws no random numbers, so at initialisation the network is the network without the flag: the same seed gives the same weights for the other layers, and the same output, bit for bit, whatever the self-conditioning input (this is the layout of FLUNG's network, whose self-conditioning is the previous clean-state estimate). Without the keyword the network reads zeros. `forward` applies the projection before it calls `run_ends`, so a subclass that overrides `run_ends` (also with its three-argument form) still reads the self-conditioned state. A network without the flag, or a `self_condition` of another shape than `latents`, raises `ValueError`. The flag adds the two parameters `self_condition_proj.weight` and `self_condition_proj.bias` and changes nothing else; a configuration saved without the field reads False. A checkpoint saved without the flag loads into a configuration with it: the projection's two keys are reported missing and start at `[I | 0]` and zero, and the other weights load unchanged. DDiT without time conditioning declares `"prefix_cache"` too, so a cached `predict` gives it `self_condition[:, p:]` ([The cache of a clean prefix](attention-structure.md#the-cache-of-a-clean-prefix)); the projection acts on each position alone, so a position's input enters only its own hidden state.

**The DiffusionGemma network**. `DiffusionGemmaModel` is the network of DiffusionGemma (text only; arXiv:2608.00146), an encoder and a decoder that share their weights: the encoder reads the clean tokens causally and leaves only their keys and values, in a cache, to the decoder, which reads that cache and the canvas bidirectionally. The network holds transformers' own classes and calls them as transformers' generation does, on transformers' own cache and with the masks transformers' own builders make; it adds the routing and the checks of the state. It computes one form of state only, and raises `ValueError` before computing anything for any other:

1. one time per position, `timestep` `[B, L]`;
2. the positions with the time 0, the clean prefix `0 .. P − 1`, come first, the same in every row, with `P ≥ 1` counting cached positions;
3. at least one position after them has a positive time (the canvas);
4. each clean row `i < P` attends to exactly the keys `0 .. i`, and each canvas row to every key `0 .. L − 1`;
5. no padding (no mask, or a `[B, L]` mask that is all true), and the positions `0 .. L − 1` (`p .. L − 1` after `p` cached positions).

The checks enforce the form, not that the prefix is clean: the time 0 is this network's mark of a clean token, and keeping the prefix clean is the caller's duty. What they catch is a time and a structure that disagree (noise given the time 0, a clean position given a positive time). The clean positions go through the encoder and the canvas through the decoder; a call without a cache makes the same two calls on a cache of its own. Its output is float32 logits at every position after transformers' output path (the final norm, the output layer, float32 and the soft cap): at a canvas position transformers' logits, and at a clean position, which transformers' model does not output, the encoder's last hidden state through the same path. Parameterize it with `SoftmaxParameterization`.

- The window and the cache. The network's cache is transformers' own, `network.new_cache()`: the `DynamicCache` built from the text configuration, as transformers' generation builds it, with a `DynamicSlidingWindowLayer` per sliding-attention layer and a `DynamicLayer` per full-attention layer. A sliding layer keeps the keys and values of the last `W − 1` positions written (`W` is `sliding_window`) and reports every position written; a full layer keeps every position. A call without a cache makes the same two calls on a new one of its own. The network passes the cache to transformers' encoder and decoder unchanged, with the masks of transformers' own builders (`create_masks_for_generate` for the encoder, over an all-true padding mask; `create_diffusion_decoder_attention_mask` for the decoder, which gives the decoder no mask for a cache without padding) and the positions as int32 tensors, as transformers' generation does; it builds no mask of its own. So in the sliding layers every canvas row sees the last `W − 1` clean positions and the whole canvas, the keys the sliding layer keeps, and in the full layers every position: the canvas rows do not use every key the structure allows; the one accepted form makes this the only case.
- The cache of a clean prefix. The network takes only a cache of the form `new_cache()` builds, and checks it before computing anything (`ValueError` otherwise): the same number of layers, each of the same class in the same order, each sliding layer with the configuration's window, and no layer recording its past. A plain `DynamicCache()` (no layers until it is written, then plain ones) is refused: it would make transformers' classes compute along another path than its generation. The network declares the layer classes the composed model accepts, `cache_layer_types = (DynamicLayer, DynamicSlidingWindowLayer)`; `predict` checks each layer's class against it and the network checks their order. The network appends only the new clean positions, through the encoder; the decoder appends nothing. So a `predict` that commits canvas positions raises `ValueError` (it checks that the positions it commits were written). After writing, the network checks that the cache has one layer per attention layer and that each reports the length of the clean prefix (`ValueError` otherwise). It declares `prefix_cache` only when the rotary embedding of every layer type is `"default"` or `"proportional"` (the published ones); the configuration sets one rotary embedding per layer type, which this network checks itself, and under another a `cache` raises `ValueError`. Every check of the state and of the cache comes before the encoder writes; the check of what was written, the decoder and the output layer come after. Called directly, as the other networks that take the cache, the network does not restore the cache when the call fails; `predict` cuts it back, as far as transformers' layers allow (next).
- Cutting the cache back. A sliding layer cannot be cut back once it reports `W` positions or more: it has dropped the earlier keys, and transformers' `crop` raises `RuntimeError`. So, with this network, `predict` cuts the cache back as for every network while every layer reports fewer than `W` positions after the call, and otherwise cannot: when a call fails after the encoder wrote that far, `predict` raises the call's error with the note that the cache could not be cut back and should be discarded; when a successful call wrote more clean positions than it commits (a `commit_until` below the clean prefix, or `None`, which commits nothing), `predict` raises transformers' `RuntimeError` with the same note. In both cases the cache is left partly cut back: a full-attention layer before the first sliding layer may already have been cut, so the layers can report different lengths (in the published configuration and the tested one the first layer is a sliding one, and the cache is left as the call wrote it). `DiffusionGemmaSampler` commits exactly the clean prefix it writes, on the first step of each canvas, and its other steps write nothing.
- Cached and uncached calls. The uncached call writes the whole clean prefix in one encoder call, the cached calls in chunks, as transformers' generation does. In float64 the logits were observed to be equal bit for bit on the tested configuration (asserted as a regression target); in float32 they differ by rounding, within `torch.testing.assert_close`'s defaults, which the tests assert; in bfloat16 they were observed to differ by rounding once the prefix is beyond the window (not asserted), as transformers' own calls would.
- A causal encoder. The configuration, when it is built, and the network, when it is built from it, refuse (`ValueError`) a text configuration that makes the encoder bidirectional, `use_bidirectional_attention="all"` (which transformers turns into `is_causal=False`) or `is_causal=False`: the accepted form reads the clean prefix causally, and its cached keys and values must not depend on later positions. The network's check catches a `text_config` given as a keyword of `from_pretrained` or `from_dict`, which transformers sets after the configuration is built; a value assigned after the network is built is not checked.
- Self-conditioning. `self_condition` holds logits `[B, L, V]`, the previous estimate as transformers' generation feeds it back to the decoder. A canvas position whose values are all `-inf` has no estimate; in each row, every canvas position has one or none (`ValueError` otherwise). The decoder gets what transformers' generation gives it: no logits and no mask when no row has an estimate, the logits and no mask when every row has one. A batch that mixes rows with and without an estimate, which generation never makes, is the network's own form: the rows without one are set to 0 and get transformers' per-row `self_conditioning_mask` false (compared with transformers' model called with the same mask). The clean positions' values are not read.
- Loading. `DiffusionLanguageModel.from_pretrained` reads the publisher's checkpoint (the published format `diffusion_gemma`, [Loading weights](../models/loading.md#known-checkpoints)): the decoder's tensors and the encoder's `layer_scalar` buffers are renamed into the network, and the tied tensors (the encoder's layers, the output layer) are stored once and tied again. The publisher's vision tensors (`model.encoder.vision_tower.*` and `model.encoder.embed_vision.*`) are dropped by the network class itself, with transformers' `_keys_to_ignore_on_load_unexpected`, not by the format's `ignored_keys`: transformers matches them after the format's renaming, which puts every `model.` name under the composed model's `network.`, while `ignored_keys` holds names as they are in the checkpoint. This applies to every load of `DiffusionGemmaModel`, through any format or none: the network is text only, so vision weights in a checkpoint are ignored, not loaded. Any other tensor the network does not hold is still reported among transformers' unexpected keys: the published-format path refuses it (`ValueError`), and an ordinary load (a DLMKit checkpoint, for instance) follows transformers' usual reporting. The tests write a small checkpoint with transformers' own `DiffusionGemmaForBlockDiffusion` (vision tower included), read it with no missing and no unexpected tensor and the ties intact, and get transformers' logits bit for bit in float64 and in bfloat16, inside and beyond the window; they also check the names and shapes of the published checkpoint's safetensors headers against the network when the local Hub cache holds them. On the published weights, in bfloat16 on two GPUs, the port's logits and `DiffusionGemmaSampler`'s generation were compared with transformers' model: bit for bit wherever the port makes transformers' computation, inside and beyond the window ([Validation](../validation/published-ports.md#diffusiongemma-against-transformers-diffusiongemmaforblockdiffusion-on-the-published-weights)).
- The preset `diffusion_gemma_config()` is for inference only: the network, `UniformDiffusion(LogLinearInterpolatingSchedule(eps=0.0), vocab_size)` and `SoftmaxParameterization()`, with `D3PMObjective()` only because the composed model needs an objective. It is not the publisher's training objective, and computing the loss with it raises `ValueError`: the objective draws its times and corrupts the input, and the network refuses the resulting state (one time per row) before its encoder or decoder runs. There is no default sampler: the publisher's generation routine is `DiffusionGemmaSampler`, passed to `model.generate(..., sampler=...)` or called directly ([Samplers](samplers.md#diffusiongemma)).
- The tests compare the network on small random configurations on the CPU with transformers' `DiffusionGemmaForBlockDiffusion` called as its generation calls it (its own cache, the masks of its own builders): bit-for-bit equality is asserted as a regression target for those configurations and fixed seeds, in float64 and in bfloat16 (with transformers' default experts implementation `"grouped_mm"` and with `"eager"`), for the first canvas, a canvas with a self-conditioning estimate and the second and third canvases, with the clean prefix inside the window, beyond it from the start and growing past it, canvases shorter than the window, as long and longer, and the rotary embeddings `"proportional"` and `"default"` on the full layers; through the direct call and through `predict` (with SDPA and with eager attention; the network sets no restriction of its own on the attention implementation, and no other has been tested). A network whose window is one shorter or one longer than transformers' gives other canvas logits in these comparisons. On a GPU, only the published weights were run, with SDPA attention and `"grouped_mm"` ([Validation](../validation/published-ports.md#diffusiongemma-against-transformers-diffusiongemmaforblockdiffusion-on-the-published-weights)); other attention and experts implementations have not been run on a GPU.

**The FLUNG 8B network**. `FLUNGModel` is the network of the published FLUNG 8B weights (`black-forest-labs/flung-8b`; Abdessaied et al., 2026), a DiT-like transformer over continuous states. The publisher's code is under a non-commercial licence: DLMKit does not run or contain it, and the network is written from a description of the computation, including the order and the precision of its operations ([Licensing](../licensing.md#reference-implementations)). Its module docstring gives that description. In short:

- Input: the state and the self-conditioning input (zeros when absent) joined and mapped back to the width `H` by `self_condition_proj` (a linear map with a bias); there is no other input projection. The state's width is the hidden width (`embedding_dim` is `hidden_size`).
- Condition: sinusoidal features of the time through a two-layer MLP (`time_embedding`), plus, at the positions whose time is positive, the same form applied to the target time (`target_time_embedding`). At a position whose time is 0 the condition is chosen per position to be the time's term alone, so nothing there depends on the target time (NaN and infinities included); a state whose times are all 0 is computed exactly as without a target time, whatever the forms of the time and the target time. A state with a positive time and no target time raises `ValueError` before anything is computed: the publisher's generation always gives the published network a target time at such a call. When a time is positive, the target time must also have the time's form (one per row or one per position; a single value counts as one per row), as the published network takes the two times in one shape; another form raises `ValueError`. When no time is positive, any form is taken and not read.
- Blocks: attention and a gated (SwiGLU) MLP, each modulated by (shift, scale, gate) from `SiLU(condition)` around a layer norm without weights; RMS norms of the queries and keys; a rotary embedding of adjacent pairs; `torch.nn.functional.scaled_dot_product_attention`, given no mask when every key is allowed to every query. Output: two layer norms without weights and a linear map with a bias to the vocabulary (`head`).
- Precision: with float32 weights and without autocast the network computes in float32 (the rotary angles in float64). The network does not enter autocast itself. It casts the time features and the joined state and self-conditioning input to the weights' dtype before their first linear layers, so that bf16 weights also run without autocast; under an autocast whose dtype is the weights' dtype (the publisher's generation runs bf16 weights under the bf16 autocast) those layers get the same inputs as autocast would give them. No agreement with the publisher is claimed for other combinations of autocast and weights' dtype. The velocity head of the published checkpoint is not part of the network: the publisher's generation never uses its output.
- Initialisation (a fresh network; the published weights replace it): the modulations, the output head and the output layer of the target time's embedding start at zero, `self_condition_proj` at `[I | 0]`, the other linear layers of the blocks from `N(0, 0.02²)` truncated at two standard deviations, the time embeddings' other layers with torch's default rule, the norms' weights at 1.
- The tests (`tests/models/ports/test_flung.py`) compare, on three small configurations with DLMKit's seeded weights on the CPU with one thread (one tiny; one with the published head dimension 64 and positions near the top of the published range, those of one block thousands apart; one with the published vocabulary of 151,936), every call of the publisher's generation routine on one row (a prompt written in chunks, denoising steps with the target time, the denoised block written, a step on a shorter block), made through `predict` with a cache, with outputs recorded from the publisher's code: the logits and the keys and values of every call are equal bit for bit, in float32 and with bf16 weights under the CPU autocast, and the queries, keys and values given to `scaled_dot_product_attention`, its output and the input of the output projection have the publisher's shapes, strides and dtypes. A call on a whole state of three rows without a cache, with one time and one target time per row (one row at time 0), is compared in the same way. The network gives the attention the publisher's memory layout: head-first views of position-major storage, and, at a call with nothing cached, the call's own keys and values rather than the cache's copy. This is a regression target for those configurations, not a bound for every input; the CUDA autocast is not compared. They also check the rule of the target time and, separately from the publisher, that cached and uncached predictions agree to `torch.testing.assert_close`'s float32 defaults.
- Loading. `DiffusionLanguageModel.from_pretrained` reads the publisher's checkpoint (the published format `flung`, [Loading weights](../models/loading.md#known-checkpoints)) with the preset `flung_8b_config`: the network's tensors are renamed into the network, the embedding table (`embed_table.weight`) into the representation (`representation.embedding.weight`), and the velocity head (`flow_velocity_head.*`) is left out (the format's `ignored_keys`), so a model saved with `save_pretrained` has none. The tests write small checkpoints in the publisher's layout (DLMKit's seeded weights under the published names, the embedding table and the velocity head included), read them with no missing and no unexpected tensor, and get, through the loaded model, the same logits, keys and values as the directly built network and as the recorded outputs of the publisher's network above, bit for bit. The published checkpoint is output-validated (below).
- The preset `flung_8b_config()` is for inference only: the network, `EmbeddingRepresentationConfig(vocab_size, hidden_size, row_norm=1.2)`, `GaussianDiffusion(LinearGaussianSchedule())` and `SoftmaxParameterization()`, with the objective of `flung_config` only because the composed model needs one. It is not the publisher's training (the published weights are distilled and trained with reinforcement learning), and computing the loss with it raises `ValueError`: the objective's noisy states carry no target time, and the network refuses them before it computes anything. Its default sampler is `FLUNGBlockSampler(eos_token_id=151645, pad_token_id=151643)`, the publisher's generation routine with its defaults ([FLUNG 8B](samplers.md#flung-8b)).
- On the published weights, in bf16 under the CUDA autocast on one GPU: the logits, every layer's keys and values and the attention's layouts of 155 calls in the routine's call forms, on seeded inputs, on four prompts of 19 to 16,100 tokens, equal the publisher's network bit for bit ([FLUNG 8B against the publisher's code on the published weights](../validation/published-ports.md#flung-8b-against-the-publishers-code-on-the-published-weights)).

**The Nemotron-Labs-Sigma network**. `NemotronSigmaModel` is the network of the published Nemotron-Labs-Sigma weights (`nvidia/Nemotron-Labs-Sigma-*`; NVIDIA, 2026), continuous diffusion in a 16-dimensional space of token embeddings. Its backbone is transformers' `Ministral3Model`, run bidirectionally; the layers around it are written from a description of the publisher's computation, including the order and precision of its operations, which its module docstring gives. The publisher's code is neither run nor contained ([Licensing](../licensing.md#reference-implementations)). In short:

- Capabilities: `"position_ids"`, `"positionwise_time"`, `"attention_structure"`, `"prefix_cache"`, `"self_condition"`, `"clean_tokens"` and `"log_snr"`. The network reads `latents` (`[B, L, 16]`; `reads_tokens` is false) and computes each position as a clean one (time 0: the token of `clean_tokens` through the backbone's token embedding) or a noisy one (positive time: the state, the noise level `gamma = -log_snr` and the self-conditioning estimate). The values of a field at positions where it has no meaning are replaced before anything is computed and the results are chosen per position, so the output does not depend on them. It refuses (`ValueError`) a time 0 without `clean_tokens`, a positive time without `log_snr`, an id out of range or a log-SNR that is not finite where it is read, and a position or a cache and call beyond YaRN's original context (`original_max_position_embeddings`, 16384 in the published networks), where Ministral 3's query scaling by position id and the publisher's by cache slot can differ; positions past `max_position_embeddings` are taken, as the publisher's last block can reach them.
- Self-conditioning: `self_condition` holds the previous estimate of the clean embedding (`[B, L, 16]`). A noisy position whose values are all `-inf` has no estimate; values that are partly `-inf` are refused. `None` is the same as no estimate anywhere.
- Generation settings: `NemotronSigmaConfig` keeps the distilled checkpoints' `native_family`, `native_nfe` and `sampling_gamma_bounds` (`None` by default). They do not change the network; `NemotronSigmaSampler` reads them ([Samplers](samplers.md#nemotron-labs-sigma)).
- Logits: the output layer's, plus, at a noisy position, the publisher's output prior from the state and the normalised embedding table (`normalized_embedding_matrix()`). `gamma_endpoints()` returns the learned ends of the noise level in float64.
- Attention: a function registered with transformers (`"dlmkit_nemotron_sigma"`, the only implementation the network takes) that repeats the key and value heads and calls SDPA with the mask; with a cache the network always passes a boolean mask, as the publisher's calls do, and without one it passes none when every key is allowed. The rotary embedding is YaRN with the factor `max_position_embeddings / 16384`, as the publisher computes it.
- The preset `nemotron_sigma_config()` is for inference only: the network, `GaussianDiffusion(CosineGaussianSchedule())` (nominal: the network reads the time only to tell clean from noisy positions) and `SoftmaxParameterization()`, with `InferenceOnlyObjective()` because the composed model needs an objective (its loss raises `ValueError`). It has no representation; its default sampler is `NemotronSigmaSampler()`, the publisher's generation with its defaults ([Samplers](samplers.md#nemotron-labs-sigma)). Loading, and what was compared with the publisher's code, are on [Nemotron-Labs-Sigma](../models/nemotron-labs-sigma.md).

A network exposes, as attributes, the settings the composed model checks against its call:

- `reads_tokens`.
- `reads_time`: whether the output depends on `timestep`. False for `LLaDAModel`, `DreamModel`, `NemotronDiffusionModel` and a `DDiTModel` without time conditioning, True for the others. A caller that passes no time (Diffusers' text pipelines, [The Diffusers bridge (extra `diffusers`)](integrations.md#the-diffusers-bridge-extra-diffusers)) can drive only a network for which it is False.
- `vocab_size` (networks that read tokens), `embedding_dim` (networks that read continuous states).
- `state_type`, and `state_inputs` (which fields of the state are passed under which keywords).
- `capabilities`: what the call takes beyond this ([Attention structure, position ids and a time per position](attention-structure.md)).
- `cache_layer_types` (networks that declare `prefix_cache`): the transformers cache layer classes `predict` accepts in a `cache` for the network, `(DynamicLayer,)` by default. Only `DiffusionGemmaModel` declares more (`DynamicSlidingWindowLayer` too), and it checks the order of the layers itself ([The cache of a clean prefix](attention-structure.md#the-cache-of-a-clean-prefix)).

| Capability (`dlmkit.protocols.NETWORK_CAPABILITIES`) | The call takes | Declared by |
|---|---|---|
| `attention_structure` | A structured `[B, 1, L, L]` boolean `attention_mask` | DDiT, Transformer, LLaDA, Dream without `shift_logits`, Nemotron-Labs-Diffusion, DiffusionGemma (one structure only, below), FLUNG 8B, Nemotron-Labs-Sigma |
| `position_ids` | `position_ids`, `[B, L]` | The same |
| `positionwise_time` | A `timestep` of `[B, L]` | DDiT without time conditioning, LLaDA, Dream, Nemotron-Labs-Diffusion, DiffusionGemma (which requires it), FLUNG 8B, Nemotron-Labs-Sigma |
| `prefix_cache` (since 0.2.9) | `cache`, a `DynamicCache`, with a `[B, 1, q, p + q]` mask; each position computed from itself alone outside the attention | DDiT without time conditioning; LLaDA; Nemotron-Labs-Diffusion, and Dream without `shift_logits`, under the rotary embeddings `"default"` and `"yarn"`; DiffusionGemma under the rotary embeddings `"default"` and `"proportional"` on every layer type, with its own cache, `new_cache()` (it appends only the clean positions, and its sliding layers keep the last `sliding_window − 1`, below); FLUNG 8B; Nemotron-Labs-Sigma (its rotary embedding is YaRN) |
| `self_condition` (since 0.3.0) | `self_condition`, `[B, L, ...]`, the state's field of that name; each position's use of it computed from that position's entry alone | ELF (required by `ELFObjective`, `ELFSampler` and `ELFScheduler`); DDiT and Transformer configured with `self_condition=True`; DiffusionGemma; FLUNG 8B |
| `target_time` | `target_time`, the state's field of that name (a single time, one per row or one per position); nothing computed depends on it at the positions of time 0 | FLUNG 8B |
| `clean_tokens` | `clean_tokens`, the state's field of that name (`[B, L]` integers); nothing computed depends on it at the positions of positive time | Nemotron-Labs-Sigma |
| `log_snr` | `log_snr`, the state's field of that name (a single value, one per row or one per position, in its own dtype); nothing computed depends on it at the positions of time 0 | Nemotron-Labs-Sigma |

The base class is `DiffusionNetwork`; DDiT and Transformer share `BackboneNetwork` (a backbone of width `H`, with the embeddings and heads before and after it). ELF, the ports, FLUNG 8B and Nemotron-Labs-Sigma subclass `DiffusionNetwork` directly, with input and output layers of their own. Module names such as `attn_qkv` and `attn_out` (DDiT) can be used in PEFT's `target_modules`. `_no_split_modules` are the classes of the blocks (`DDiTBlock`, `TransformerBlock`, `ELFBlock`, `T5Block`, `FLUNGBlock`).

What the networks declare to transformers:

- Attention implementation. DDiT, Transformer, ELF and LLaDA compute attention with `torch.nn.functional.scaled_dot_product_attention` in their own code, not through transformers' attention interface. They declare SDPA (`config._attn_implementation` is `"sdpa"`), accept `attn_implementation="sdpa"` or no value, and refuse any other value with `ValueError` when built or loaded, as transformers' own models refuse an implementation they cannot run. `set_attn_implementation` follows transformers' own check of whether a model can change its implementation: DDiT and Transformer raise the same `ValueError`; for LLaDA and ELF, whose attention classes do not use transformers' attention interface, transformers logs that the implementation cannot be set and changes nothing. In no case is another implementation recorded. The Dream and Nemotron-Labs-Diffusion ports run transformers' attention interface and accept what their transformers models accept. Nemotron-Labs-Sigma runs transformers' attention interface with one function of its own, registered with transformers as `"dlmkit_nemotron_sigma"`, which is its implementation when none is given; it refuses any other value with `ValueError` when built or loaded and in `set_attn_implementation`. A network written by a user that subclasses `DiffusionNetwork` declares nothing and keeps transformers' defaults.
- Experts implementation. `DiffusionGemmaModel`'s mixture-of-experts layers are transformers' own (`DiffusionGemmaTextExperts`), and when no implementation is given the network runs the one transformers' DiffusionGemma classes run by default, `"grouped_mm"` (in the tests, each starting from a process state in which transformers has checked no class). It takes the choice in transformers' ways: `set_experts_implementation(...)` and `from_pretrained(..., experts_implementation=...)` on the network, and `{"network": ...}` through the composed model. A plain string given to the composed model is checked against the composed model, which declares nothing, so transformers refuses `"grouped_mm"` there (the other names it registers pass that check). transformers lets a class use `"grouped_mm"` only when the source of the class's module holds its experts decorator, which a class defined in DLMKit does not hold, so the network and its encoder declare it themselves ([Dependence on transformers internals](internals.md#dependence-on-transformers-internals)). Without that, the network would fall back to `"eager"` when none was given (or run `"grouped_mm"`, depending on which classes transformers had checked before in the process) and refuse an explicit `"grouped_mm"`. The choice is not saved: transformers does not write it to the configuration, so a network saved with `"eager"` and read back without a choice runs `"grouped_mm"` again, directly and through the composed model, as transformers' own class does (a float64 network read back this way raises when called; give `"eager"` again). In the tests on the CPU, `"grouped_mm"` and `"eager"` give the same float32 logits bit for bit on a small random configuration; in bfloat16 they differ by rounding, since the router's weights stay float32 and the two round the weighted outputs of the experts at different points. `"grouped_mm"` does not take float64, so a float64 network needs `"eager"`. Their agreement on a GPU has not been tested.
- Saving. `save_pretrained` writes the network's own parameter names, also after loading with `key_mapping` (every network, both representations and the composed model; [Dependence on transformers internals](internals.md#dependence-on-transformers-internals)). A user network that subclasses `DiffusionNetwork` inherits this.
- Resizing the vocabulary. `resize_token_embeddings` of DDiT, Transformer and ELF (in either mode), of both representations and of the composed model raises `NotImplementedError` and changes nothing. Resize the network where it supports it (the ports resize as transformers' language models do), or build it from a configuration with the new vocabulary size and load the weights that carry over; then rebuild the composed model, since the process's vocabulary and mask token must change together with the network. A DDiT or Transformer that returns logits (one that reads tokens, or one that reads continuous states with `output="logits"`) names its output layer (`head`) with `get_output_embeddings`, so that transformers' quantizers and PEFT's `all-linear` targets treat it as a language model's output layer; replacing it with `set_output_embeddings` raises `NotImplementedError`.

The composed model declares to transformers what its nested models support, as transformers' composite models do (`EncoderDecoderModel` declares `supports_gradient_checkpointing`, `_supports_flash_attn` and `_supports_sdpa` and leaves the support to its encoder and decoder). What happens then is transformers' behaviour for a composite, over every nested model (the network and the representation); as of transformers 5.24 and 5.26, in the tests:

- Gradient checkpointing. `model.activation_checkpointing_enable()` (which transformers prefers to the deprecated `gradient_checkpointing_enable()`), and `Trainer` with the training argument enabled, turn on the checkpointed layers of every nested model: the network's (LLaDA, Dream, Nemotron-Labs-Diffusion) and the representation's (the T5 encoder of ELF's representation). transformers raises `ValueError` (the model is not compatible with gradient checkpointing), on enabling and on disabling, only when no nested model has such a layer: a DDiT or a Transformer network with no representation or with `EmbeddingRepresentation`. With ELF's representation, enabling succeeds and the model reports it as enabled, but only the encoder is checkpointed: the ELF network has no checkpointed layer. Enabling again keeps the layers on, and disabling turns them off. Enabling also makes the output of every nested input embedding require gradients (a forward hook, which each enabling adds again and disabling does not remove; `model.disable_input_require_grads()` removes them). For the tested configurations (LLaDA, and Dream with and without attention dropout), a training step on the CPU gives the same loss and gradients with and without checkpointing: torch's checkpointing restores the random state for the recomputation. While the network's own layers are checkpointed, the networks that have both checkpointed layers and a cache (LLaDA, Dream, Nemotron-Labs-Diffusion, Nemotron-Labs-Sigma, DiffusionGemma) refuse a call with a `cache` in training mode with gradients enabled; checkpointing in the representation alone does not matter ([The cache of a clean prefix](attention-structure.md#the-cache-of-a-clean-prefix)).
- Attention implementation. A plain string given as `attn_implementation` to the composed model's `from_pretrained` or to `AutoModel.from_config`, or set on the composed configuration, is set on every nested model, which accepts or refuses it as above. Without a representation, `"sdpa"` and, for Dream and Nemotron-Labs-Diffusion, `"eager"` reach the network (Nemotron-Labs-Sigma refuses both: leave its implementation unset). A representation has no attention and does not declare SDPA, so it refuses `"sdpa"`: with a representation, or to address the network alone, give `{"network": ...}`. A string the composed model does not declare (`"flex_attention"`, for example) is refused by transformers for the composed model; give it with `{"network": ...}`.
- The composed configuration's `_attn_implementation` is the composed model's own, tracked apart from the network's. It agrees with the network's when both come from one plain string or neither is given (with the built-in networks without a representation: `"sdpa"`, or the string). It differs when the network's alone is set, with `{"network": ...}` or on `config.network` before the model is built: with Dream's network set to `"eager"`, the composed configuration keeps `"sdpa"`. transformers refuses `output_attentions = True` on a configuration whose implementation is `"sdpa"`, so set it on the network's configuration (`model.network.config`) in that case, or load with the plain string `"eager"`. The implementation is not saved: a model read back after `save_pretrained` has the default again.
- Embeddings. `get_input_embeddings` and `get_output_embeddings` return the network's.

Initialisation follows the rules written in each module's `reset_parameters` (zero for the output heads and the adaLN-Zero regressions, `U(-1/sqrt(H), 1/sqrt(H))` for the token embeddings of DDiT and Transformer, a Xavier uniform distribution and `N(0, 0.02^2)` for ELF). A network's `_init_weights(module)` only calls it, and a network written by a user that subclasses `DiffusionNetwork` inherits exactly this (the representations and the composed model define the same `_init_weights`). The port networks `LLaDAModel`, `DreamModel` and `NemotronDiffusionModel` also subclass `DiffusionNetwork`, and set `_init_weights` back to that of their transformers family (`PreTrainedModel._init_weights` for LLaDA; `Qwen2PreTrainedModel` and `Ministral3PreTrainedModel`, which Dream and Nemotron-Labs-Diffusion also subclass, for the other two), so they keep the published models' initialisation. The inherited rule:

- For a module with a callable `reset_parameters` (torch's `nn.Linear`, `nn.Embedding` and `nn.LayerNorm`, for example, and any layer of your own that defines one), it calls that method. It does not check what the method writes: which parameters it writes, and how (which matters at loading, below), are up to whoever writes it.
- For a `PreTrainedModel` it does nothing. So its call for the network itself does not write the parameters registered on the network (`self.gate = nn.Parameter(...)` in the network's `__init__`); for a transformers model nested inside the network, transformers dispatches that model's own `_init_weights` instead.
- For any other module it does nothing.

As of transformers 5.26, for a network defined outside the transformers package, initialisation visits children before their parent. It skips a module already marked as initialised (`_is_hf_initialized`); otherwise, it skips the module when all parameters and buffers registered directly on it are marked as initialised. A module with no direct parameters or buffers is therefore skipped, including at construction. Non-persistent buffers count in this check, even though they are not read from the checkpoint. A rule may write another module's parameters.

At ordinary construction, `post_init` runs after the modules have been constructed. Modules not already marked as initialised are considered by the same check. At loading, checkpoint tensors are marked as initialised before the remaining rules run. In the tests, a missing direct parameter caused its unmarked module's rule to run; a parent with all its direct parameters loaded was skipped; and a module whose only direct tensor is a non-persistent buffer had its rule run at construction and on loading a complete checkpoint. In the tested fresh networks, parameters that no later initialisation rule writes retain their constructed values.

In the ordinary `from_pretrained` path that the tests use, transformers builds the network on the meta device and reads the checkpoint before the remaining rules run:

- In that path, a missing weight holds uninitialised memory when no rule called at loading writes it, since there is no constructed value to keep (transformers' loading report still lists it as missing and newly initialised). In the test network this is so for a parameter registered on the network itself (the call for a `PreTrainedModel` does nothing) and for one on a module without `reset_parameters` that no other rule writes. In another test, a parent's rule wrote its child's missing weight when a parameter registered on the parent itself was missing too; when only the child's weight was missing, the parent's rule was not called and the child's weight stayed unwritten.
- A weight read from the checkpoint is overwritten when a rule called at loading writes to it and the write is not skipped (see above for when rules run). Whether such a write is skipped is transformers' behaviour, as of the locked version (5.26): while it initialises, it replaces the initialisation functions of `torch.nn.init`, as attributes of `torch.nn.init` and of a fixed list of torch's own modules, with versions that skip a tensor marked as initialised, and the functions of `transformers.initialization` skip such a tensor too.
  - Kept, in the tests: a loaded weight when the rule calls `nn.init.constant_` on the parameter itself, `nn.Linear`'s own `reset_parameters`, and the DDiT's zero-initialised layers, whose rule calls `transformers.initialization.zeros_` (`tests/models/test_networks.py`).
  - Overwritten, in the tests: a loaded weight when the rule writes it in place directly (`self.weight.fill_(...)`), or calls `constant_` imported into the user's own module with `from torch.nn.init import constant_` (that name is not replaced).
  - Not checked: other ways of writing, such as an initialisation function applied to a view of the parameter.

So write a layer's rule in `reset_parameters` by calling the functions on the parameters themselves as `nn.init.<name>(self.weight, ...)` or `transformers.initialization.<name>(self.weight, ...)`.

For a parameter that no `reset_parameters` writes (one registered on the network itself, or on a module without that method), follow transformers' convention for model authors (the docstring of `PreTrainedModel._init_weights` and transformers' guide to adding a model): override `_init_weights`.

- Call `super()._init_weights(module)` first, so that the call of `reset_parameters` stays.
- Write the parameter with a function of `transformers.initialization`, in a branch keyed on the module that registers it: `isinstance(module, YourNetwork)` for a parameter registered on the network, `isinstance(module, YourLayer)` for one registered on a layer. Do not key a rule on a module without parameters or buffers of its own: such a module is skipped (above), so the rule is not called.
- Allocate the parameter in `__init__` (`torch.empty` is enough) and write its value in the rule: in the meta-device loading path, a value written only in `__init__` is not kept. Write a non-persistent buffer in `_init_weights` too.

```python
import torch
from torch import nn
from transformers import PreTrainedConfig
from transformers import initialization as init

from dlmkit.models import DiffusionNetwork, NetworkOutput


class GatedConfig(PreTrainedConfig):
    model_type = "gated_example"

    def __init__(self, vocab_size: int = 9, hidden_size: int = 8, **kwargs):
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        super().__init__(**kwargs)


class Scale(nn.Module):
    """A layer without reset_parameters."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(width))


class Gated(DiffusionNetwork):
    config_class = GatedConfig
    reads_time = False
    capabilities = ()

    def __init__(self, config: GatedConfig) -> None:
        super().__init__(config)
        self.vocab_size = config.vocab_size
        self.embed = nn.Embedding(config.vocab_size, config.hidden_size)
        self.scale = Scale(config.hidden_size)
        self.gate = nn.Parameter(torch.empty(config.hidden_size))
        self.head = nn.Linear(config.hidden_size, config.vocab_size)
        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        super()._init_weights(module)  # the layers' reset_parameters
        if isinstance(module, Gated):
            init.zeros_(module.gate)
        elif isinstance(module, Scale):
            init.ones_(module.weight)

    def forward(self, input_ids=None, timestep=None, attention_mask=None, **kwargs):
        h = self.embed(input_ids) * self.scale.weight + self.gate
        return NetworkOutput(logits=self.head(h))


# Both parameters missing from the weights read: the rule writes them.
weights = Gated(GatedConfig()).state_dict()
del weights["gate"], weights["scale.weight"]
loaded = Gated.from_pretrained(None, config=GatedConfig(), state_dict=weights)
assert not loaded.gate.any() and bool((loaded.scale.weight == 1).all())
```

In the tests, a user network written this way had both kinds of parameter written by its rule when built and, with both missing from a checkpoint, when read with `from_pretrained`, and the weights in the checkpoint were kept (`test_a_network_following_the_transformers_convention_initialises_its_own_parameters`). Registering such a parameter on a small module whose `reset_parameters` writes it also works in the tests; check that the module's rule runs for the loading arrangement you use. `tests/models/test_user_network.py` checks these cases on networks written with the public API only.

transformers checks its own models with two common tests, and `tests/models/test_initialisation.py` applies the same two kinds of comparison, with the attention and feed-forward values of ELF's encoder excluded from the weight comparison as described below, to every built-in network and representation, and to composed models built with every preset and with the combinations of the recorded tiny cases, all with tiny configurations. The same comparisons can be run on a network of your own:

- Weights: with torch reseeded before transformers initialises each module, a model read from an empty state dict (`from_pretrained(None, config=config, state_dict={})`, so that every weight is missing) has no tensor left on the meta device and equals the model built directly. All the built-in models pass, with the weights of the attention and feed-forward layers of ELF's nested T5 encoder (the query, key, value and output projections, the relative attention bias, and the two feed-forward projections) left out of the comparison (below); the encoder's other values, its shared embedding and layer norms, are compared.
- Buffers: a model built on the meta device, moved with `to_empty(device="cpu")` and initialised with `init_weights()` has the buffers of a model built with transformers' initialisation of each module replaced by a function that does nothing. All the built-in models pass.

These comparisons read an empty state dict only. They do not check a checkpoint that lacks only some weights, in which a module whose direct parameters were all loaded is skipped (above).

Representations are `PreTrainedModel`s too. `EmbeddingRepresentation` (`EmbeddingRepresentationConfig`) is the learnable embedding of Gaussian embedding diffusion. By default each row is normalised to norm `√D` when read; `row_norm=c` sets another fixed norm, as FLUNG's embedding does, and `unit_norm_init=True` starts the stored rows at norm 1 instead of `N(0, 1)` ([section 6.4 of the continuous mathematics](../continuous-diffusion.md#64-a-fixed-row-norm-and-the-decodability-boundary)). `ELFRepresentation` (`ELFRepresentationConfig`) has a frozen T5 encoder and a learnable unembedding.

The encoder is either included in the model's weights (`encoder_source` is `None`) or referenced by its source (`encoder_source` is a Hub repository or a local directory, `encoder_revision` a revision). `save_pretrained` does not write a referenced encoder; the `from_pretrained` of the composed model and of the representation read it from its source. They pass `token`, `cache_dir`, `local_files_only` and `proxies`, but not `revision`, which is the revision of the outer checkpoint: the encoder is read at the configuration's `encoder_revision`. Building from a configuration alone downloads nothing.

The representation remembers whether its encoder holds loaded weights (from the source, from a checkpoint, or by `load_state_dict`). While the weights are still random, it rejects `encode` (and so training) with a `RuntimeError` that gives the source and how to read it. To try a small random encoder, state it explicitly with `allow_random_encoder=True` in the configuration. When the source cannot be read, an `OSError` gives the source and the revision; when some of the encoder's weights are missing from the source, a `ValueError` is raised. This guard is meant to catch the mistake of using a model built from a configuration (a preset, for example) without reading the referenced encoder; it does not check the provenance of weights already in a checkpoint.

A random encoder is not initialised the same way when built and when read from a checkpoint that lacks it. In the tests, with a tiny T5 configuration, reading an ELF representation from an empty state dict left no NaN in any floating-point value of its state dict when uninitialised memory was filled with NaN, but the tested query projection of the encoder's attention followed T5's rule, `N(0, (d_model * d_kv)^-1)`, only when built; read from the empty state dict, its standard deviation was the generic spread of linear layers, the T5 configuration's `initializer_factor` (1.0), rather than T5's construction-time spread (`test_an_empty_checkpoint_gives_the_elf_encoder_another_spread`). As of transformers 5.26, T5's rules for its attention and feed-forward weights are written on parent modules without parameters of their own: the nested T5 model runs them when it initialises itself at construction, but at loading transformers initialises the whole model with the outer model's handling of code defined outside its package, which skips such modules (see "Calling a network"). The weight comparison in `tests/models/test_initialisation.py` therefore leaves out the weights of the encoder's attention and feed-forward layers, which those parent rules write at construction; the other encoder values are compared and equal. The spread of the other excluded weights was not checked.

## Prediction and loss

- `predict(state)` is the only path from a state to a prediction. With `cache=` (a transformers `DynamicCache`) and optionally `commit_until=` (since 0.2.9), it computes only the positions after those the cache holds, returns their prediction, and keeps the keys and values up to `commit_until`; in exact arithmetic it is the uncached prediction of those positions, under the checks and the caller's contract of [The cache of a clean prefix](attention-structure.md#the-cache-of-a-clean-prefix). It calls the network with the state (`input_ids` or `latents`), the time input, the mask and the fields of `state_inputs`, and applies the parameterization to the network's output. Objectives and samplers do not call the network directly. A state's attention structure, position ids and time per position reach only a network that declares them ([Attention structure, position ids and a time per position](attention-structure.md)). The state's time must be a `torch.Tensor` (a single time, one per row or one per position): a time that is not a tensor, a Python number included, is refused with `TypeError` when the state is built and again by `predict`, before the network is called; pass a Python number `t` as `torch.tensor(t)`.
- `forward` works in two ways.
  - Without `timestep` it trains, and returns the objective's loss as `loss` and `metrics`. A keyword that `forward` does not name itself is a model-specific input, as in transformers models: it is passed to the objective's `forward`, which must name it as a parameter that can be passed by keyword (the objective's first three positional parameters, `generator` and `target_mask` are filled by the model and do not count, nor does `**kwargs`). Any other keyword raises `TypeError` naming the objective, the keyword and the keywords the objective takes; `latents` is refused in training with `TypeError`. This is how a batch key such as a class label reaches the objective through `Trainer` and the Lightning module ([Train a conditional method](../guides/conditioning.md)).
  - With `timestep` (a tensor, as the state's time; a value other than `None` that is not a tensor raises `TypeError`, and `timestep=None` selects training as above) it predicts, and returns the prediction fields (`log_probs`, `x0`, `log_score`, `logits`) for the noisy state (`input_ids` or `latents`). Further keywords are fields of the state the network reads (its `state_type`). A further field of a subclass of `Prediction` is not returned here (the output has only these four); read it with `predict`. `logits` holds the network's raw logits, in their own dtype, only when the parameterization produces them (`SoftmaxParameterization` of the LLaDA and Dream presets, and `PlugInParameterization`), and is `None` otherwise; as with transformers models, it can be read as `out.logits`.
  - With `return_dict=False` (the configuration's `return_dict` when it is not passed), the fields that are not `None` are returned in order as a tuple, as transformers models do (`(loss, metrics)` in training).
  - Passing `labels` or `generator` to a prediction, or both `input_ids` and `latents` in either mode, is rejected with `ValueError`.

Training positions are of three kinds:

| Kind | Positions | Noised | Scored | Clean tokens from |
|---|---|---|---|---|
| Padding | `attention_mask` False | No | No | |
| Context | valid positions whose `labels` is `-100` (transformers' ignore marker) | No (stays clean) | No | `input_ids` |
| Targets | the other valid positions | Yes | Yes | `labels` (`input_ids` if there are none) |

Padding is not attended to; context is attended to.

This is the form of prompt–completion training (put the prompt in `input_ids` and set its labels to `-100`). The context is passed to the objective call as `target_mask` (True at targets). The objective corrupts with the process, then restores the context positions to the clean tokens (random numbers are drawn at every position, so the draws do not depend on `target_mask`), and restricts scoring to the target positions. The loss and the metrics are normalised per target token (the denominator is the number of valid targets; `MDLMObjective` can instead divide per sequence, `normalization="sequence"`, or by the number of masked targets, `normalization="masked"`).

Keeping the context clean is well defined for absorbing diffusion, so `target_mask` is implemented by the absorbing-process objectives `MDLMObjective`, `D3PMObjective` and `ScoreEntropyObjective`. The uniform-diffusion, Gaussian-diffusion and ELF objectives reject a training batch with context with `ValueError` (rather than silently training something else). A batch without `-100` at valid positions does not pass `target_mask`, so its loss is bit for bit that of a call without context positions. A user objective without the `target_mask` argument also works on batches without context.

Training randomness: the objective draws times and noise from `forward`'s `generator`; with `None`, from torch's default generator of the device. Dropout always draws from the default generator.

- `Trainer` calls `forward(**batch)` without a generator, so `Trainer`'s `seed` (or `transformers.set_seed`) seeds the default generator and the run reproduces. In a distributed run every process is seeded with the same seed, so they draw the same random numbers at the same step.
- To have different random numbers per process, or to use a generator made from `(seed, step, rank)`, pass `generator` explicitly. The Lightning module does so, and for `Trainer` there is a callback that seeds the default generator at each step ([Randomness](data-and-training.md#randomness)).
- The model holds no random state, because `forward`'s result would then depend on how many times it had been called and would not reproduce across saving and resuming.

## Swapping

`model.swap(objective=...)` swaps a component in one line. The keywords are `process`, `parameterization` and `objective`, each taking a component or its registered configuration (a dict). The new combination is checked as at assembly and written back to the configuration.

When the combination does not fit (`IncompatibleComponentsError`) or the component cannot be written to a configuration (an unregistered class, `ComponentConfigError`), nothing changes. An unregistered component is rejected at the swap rather than at saving so that the configuration always represents the model. An assignment such as `model.objective = ...` raises an `AttributeError` that points to `swap`. To change the network, change `network` in the configuration and build a new model.

```python
import tempfile

import torch
from dlmkit.models import DiffusionLanguageModel, mdlm_config
from dlmkit.objectives import MDLMObjective
from dlmkit.schedules import UniformTimeSampler

config = mdlm_config(vocab_size=64, hidden_size=32, num_layers=2, num_heads=2)
model = DiffusionLanguageModel(config)
batch = torch.randint(0, 63, (4, 16))
loss = model(input_ids=batch, generator=torch.Generator().manual_seed(0)).loss
loss.backward()

model.swap(objective=MDLMObjective(UniformTimeSampler(low_discrepancy=False)))
assert model.config.objective["time_sampler"]["low_discrepancy"] is False
with tempfile.TemporaryDirectory() as directory:
    model.save_pretrained(directory)
    reloaded = DiffusionLanguageModel.from_pretrained(directory)
assert reloaded.config.objective == model.config.objective
```

## Saving and loading

`save_pretrained` writes `config.json` and `model.safetensors`. After `dlmkit.models` has been imported, `AutoModel.from_pretrained` returns a `DiffusionLanguageModel` (or, if only a network was saved, that network). `from_pretrained(..., dtype=torch.bfloat16)` builds every part in bf16.

- Saving and reading back gives bit-for-bit identical weights, and bit-for-bit identical losses under a fixed generator. Swapping, saving and reading back gives the components after the swap.
- User components (and a user's network) are known to a loading process in one of two ways: their module is imported before loading, or the model is shared together with that module through transformers' custom-code mechanism and loaded with `AutoModel.from_pretrained(..., trust_remote_code=True)` ([Share a model that holds your components](../guides/new-method.md#5-share-a-model-that-holds-your-components)).
- What is saved is the configuration recorded when the model was assembled or when `swap` was last called. Changing an attribute of a live component afterwards is not tracked, so replace components with `swap`.
- Before writing, `save_pretrained` calls `to_config` on every component (which reaches the components nested in its arguments) and saves nothing if any component cannot be written to a configuration, for example because its class was redefined since ([Registry](registry.md)) or because an argument holds a value that is neither a JSON value nor a registered component. It does not compare the live components with the recorded configuration, builds no component and draws no random number.

## Presets

Seven functions of `dlmkit.models` return the configurations of the methods: `mdlm_config()`, `sedd_config()`, `bd3lm_config()`, `elf_config()`, `udlm_config()`, `duo_config()` and `flung_config()`. The model is built with `DiffusionLanguageModel(config)` (random weights, no download). The presets of the ports of published models, `llada_config()`, `dream_config()` and `nemotron_diffusion_config()`, are in ["Presets and the training objective"](../models/llada-and-dream.md#presets-and-the-training-objective) and [Nemotron-Labs-Diffusion](../models/nemotron-labs-diffusion.md); `diffusion_gemma_config()`, `flung_8b_config()` and `nemotron_sigma_config()` (all three inference only) are described with [the DiffusionGemma, FLUNG 8B and Nemotron-Labs-Sigma networks](#calling-a-network) above.

- `mdlm_config()`: `DDiTConfig(vocab_size=50258, hidden_size=768, num_layers=12, num_heads=12, cond_dim=128, dropout=0.1, time_conditioning=False)`, `MaskedDiffusion(LogLinearInterpolatingSchedule(eps=1e-3), 50257)`, SUBS, `MDLMObjective(UniformTimeSampler(eps=1e-3, independent_strata=True))`.
- `sedd_config(graph="absorbing")`: a DDiT of the same size with time conditioning, called with the total noise (`time_input="total_noise"`), `LogScoreParameterization(scale_by_noise=True)`, `ScoreEntropyObjective(UniformTimeSampler(eps=1e-3, low_discrepancy=False), score_from="log_score")`. `graph="uniform"` gives uniform diffusion (`eps=1e-3`) and a log-score that is not scaled by the noise.
- `bd3lm_config()` (since 0.2.0): the DDiT of `mdlm_config` (with the default `rotary_frequencies`; the `bd3lm` published format selects `"reciprocal"`, [BD3-LMs](../models/bd3lm.md)), `MaskedDiffusion(LogLinearInterpolatingSchedule(eps=0.0), 50257)`, SUBS and `BlockDiffusionObjective(4, UniformTimeSampler(eps=1e-3, independent_strata=True))`, with the default sampler `BlockDiffusionSampler(4)` (["Block diffusion (BD3-LMs)"](block-diffusion.md)).
- `udlm_config()` and `duo_config()` (since 0.3.0): the DDiT of `sedd_config` with `rotary_frequencies="reciprocal"` (`vocab_size` 30,522 and 50,258), called with the total noise, `UniformDiffusion(LogLinearInterpolatingSchedule(eps=1e-3), vocab_size)`, `PlugInParameterization()` and `ScoreEntropyObjective(UniformTimeSampler(eps=1e-3, low_discrepancy=True), score_from="log_score")`, with the default samplers `InterpolatingAncestralSampler(LinearTimeGrid(128, t_end=1e-5), final_step="stop")` and `InterpolatingAncestralSampler(LinearTimeGrid(1024, t_end=1e-5), sampling_dtype="float64", final_step="denoise")` (["UDLM and Duo"](../models/udlm-and-duo.md), which says where each value comes from).
- `elf_config()`: an `ELFRepresentationConfig` that references the T5-small encoder at `google-t5/t5-small` (revision `df1b051`), `ELFConfig()` (the size of ELF-B), `GaussianDiffusion(LinearGaussianSchedule(noise_scale=2.0))`, `X0Parameterization`, and an `ELFObjective` with the published training values (`mask_padding_in_denoiser=False`).
- `flung_config()`: FLUNG's method at the paper's small scale, which reads no published weights (the published FLUNG 8B checkpoint is read with `flung_8b_config`, above); nothing in its paper has been reproduced with it. With no arguments it has the shape of the paper's small-scale experiments: `EmbeddingRepresentationConfig(151936, 768, row_norm=1.2)`, a DDiT that reads continuous states and returns logits with a self-conditioning input (`output="logits"`, `self_condition=True`, otherwise the size of `mdlm_config`'s DDiT, with time conditioning), `GaussianDiffusion(LinearGaussianSchedule())`, `SoftmaxParameterization()`, `GaussianCrossEntropyObjective(0.5, LogitNormalMixtureTimeSampler(time_mean))` and the default sampler `FLUNGSampler(LinearTimeGrid(128, t_end=0.01))`. Which values come from the paper and which are DLMKit's choices is in [The mathematics of continuous diffusion](../continuous-diffusion.md#66-flungs-preset-flung_config).

Each takes the network's size by keyword, and can replace one of the network, the schedule, the objective and the default sampler as a whole. The default sampler is described in ["Registration and the default sampler"](samplers.md#registration-and-the-default-sampler).

### Preset keywords

Every keyword of every preset, with its default and what it selects. All are keyword-only. `**network_options` are arguments of the preset's network configuration that replace the preset's values (`hidden_size`, `num_layers`, ...); they cannot be combined with `network=`, which raises `ValueError`.

| Preset | Keyword | Default | Selects |
|---|---|---|---|
| `mdlm_config` | `vocab_size` | `None` | Number of token ids, the mask included; `None` takes the given network's `vocab_size`, else 50258 |
| `mdlm_config` | `mask_token_id` | `None` | The mask token of `MaskedDiffusion`; `None` is the last id |
| `mdlm_config` | `network` | `None` | A network configuration in place of the DDiT (a user network's included) |
| `mdlm_config` | `schedule` | `None` | The schedule of `MaskedDiffusion`; `None` is `LogLinearInterpolatingSchedule(eps=1e-3)` |
| `mdlm_config` | `objective` | `None` | The objective; `None` is `MDLMObjective(UniformTimeSampler(eps=1e-3, independent_strata=True))` |
| `mdlm_config` | `sampler` | `None` | The default sampler; `None` is `MaskedAncestralSampler(LinearTimeGrid(1000, t_end=1e-5), final_step="argmax")` |
| `mdlm_config` | `**network_options` | | Arguments of `DDiTConfig` |
| `sedd_config` | `graph` | `"absorbing"` | `"absorbing"`: `MaskedDiffusion` with the last id as mask and `LogScoreParameterization(scale_by_noise=True)`; `"uniform"`: `UniformDiffusion` over the whole vocabulary and `LogScoreParameterization()` |
| `sedd_config` | `vocab_size` | `None` | Number of token ids; `None` takes the given network's `vocab_size`, else 50258 |
| `sedd_config` | `network` | `None` | A network configuration in place of the DDiT with time conditioning |
| `sedd_config` | `schedule` | `None` | The schedule of the process; `None` is `LogLinearInterpolatingSchedule(eps=1e-3)` |
| `sedd_config` | `objective` | `None` | The objective; `None` is `ScoreEntropyObjective(UniformTimeSampler(eps=1e-3, low_discrepancy=False), score_from="log_score")` |
| `sedd_config` | `sampler` | `None` | The default sampler; `None` is `AnalyticScoreSampler(LinearTimeGrid(1024, t_end=1e-5), final_step="denoise")` |
| `sedd_config` | `**network_options` | | Arguments of `DDiTConfig` |
| `udlm_config` | `vocab_size` | `None` | Number of token ids; `None` takes the given network's `vocab_size`, else 30522 |
| `udlm_config` | `network` | `None` | A network configuration in place of the DDiT with time conditioning |
| `udlm_config` | `schedule` | `None` | The schedule of `UniformDiffusion`; `None` is `LogLinearInterpolatingSchedule(eps=1e-3)` |
| `udlm_config` | `objective` | `None` | The objective; `None` is `ScoreEntropyObjective(UniformTimeSampler(eps=1e-3, low_discrepancy=True), score_from="log_score")` |
| `udlm_config` | `sampler` | `None` | The default sampler; `None` is `InterpolatingAncestralSampler(LinearTimeGrid(128, t_end=1e-5), final_step="stop")` |
| `udlm_config` | `**network_options` | | Arguments of `DDiTConfig` |
| `duo_config` | `vocab_size` | `None` | Number of token ids; `None` takes the given network's `vocab_size`, else 50258 |
| `duo_config` | `network` | `None` | A network configuration in place of the DDiT with time conditioning |
| `duo_config` | `schedule` | `None` | The schedule of `UniformDiffusion`; `None` is `LogLinearInterpolatingSchedule(eps=1e-3)` |
| `duo_config` | `objective` | `None` | The objective; `None` is `ScoreEntropyObjective(UniformTimeSampler(eps=1e-3, low_discrepancy=True), score_from="log_score")` |
| `duo_config` | `sampler` | `None` | The default sampler; `None` is `InterpolatingAncestralSampler(LinearTimeGrid(1024, t_end=1e-5), sampling_dtype="float64", final_step="denoise")` |
| `duo_config` | `**network_options` | | Arguments of `DDiTConfig` |
| `bd3lm_config` | `block_size` | `4` | Positions per block. Without `objective`: those of the preset's `BlockDiffusionObjective` and of the default `BlockDiffusionSampler`. With `objective`, it does not configure that objective; the default `BlockDiffusionSampler` then takes the given objective's block size when it is a `BlockDiffusionObjective`, and this value otherwise (an explicit `sampler` replaces it) |
| `bd3lm_config` | `vocab_size` | `None` | Number of token ids, the mask included; `None` takes the given network's `vocab_size`, else 50258 |
| `bd3lm_config` | `mask_token_id` | `None` | The mask token of `MaskedDiffusion`; `None` is the last id |
| `bd3lm_config` | `network` | `None` | A network configuration in place of the DDiT; it must declare `attention_structure`, `position_ids` and `positionwise_time` |
| `bd3lm_config` | `time_sampler` | `None` | The time sampler of `BlockDiffusionObjective`; `None` is `UniformTimeSampler(eps=1e-3, independent_strata=True)`. Not used when `objective` is given |
| `bd3lm_config` | `objective` | `None` | The objective; `None` is `BlockDiffusionObjective(block_size, time_sampler)` |
| `bd3lm_config` | `sampler` | `None` | The default sampler; `None` is `BlockDiffusionSampler` with the objective's block size (`block_size` when the objective is not a `BlockDiffusionObjective`) |
| `bd3lm_config` | `**network_options` | | Arguments of `DDiTConfig` (`rotary_frequencies="reciprocal"` for the publisher's rotary frequencies) |
| `elf_config` | `encoder` | `None` | The T5 configuration of the encoder; `None` is T5-small's encoder |
| `elf_config` | `encoder_source` | `None` | The pretrained encoder to reference (Hub repository or local directory), read by `from_pretrained` and not saved; a given source stays referenced also when `encoder` is given. `None` becomes `google-t5/t5-small` when `encoder` is `None` too; with `encoder` given and no source, the source stays `None` and the encoder is part of the model's weights |
| `elf_config` | `encoder_revision` | `None` | Its revision; `None` is `df1b051` when `encoder` and `encoder_source` are both `None` |
| `elf_config` | `vocab_size` | `32100` | Number of tokens of the representation's unembedding |
| `elf_config` | `allow_random_encoder` | `False` | Let the representation encode with random encoder weights |
| `elf_config` | `network` | `None` | Another `ELFConfig`; its `embedding_dim` must be the encoder's width |
| `elf_config` | `objective` | `None` | The objective; `None` is `ELFObjective` with the published training values |
| `elf_config` | `sampler` | `None` | The default sampler; `None` is `ELFSampler(32, gamma=1.5, guidance_scale=3.0)` |
| `elf_config` | `**network_options` | | Arguments of `ELFConfig` (`embedding_dim` defaults to the encoder's width) |
| `flung_config` | `vocab_size` | `None` | Number of tokens of the embedding and of the network's head; `None` takes the given network's `vocab_size`, else 151936 (the Qwen3 tokenizer's) |
| `flung_config` | `embedding_dim` | `None` | The width of the embedding and of the state; `None` takes the given network's `embedding_dim`, else 768 |
| `flung_config` | `row_norm` | `1.2` | The norm `c` of every embedding row |
| `flung_config` | `unit_norm_init` | `False` | Start the stored rows of the embedding at norm 1, as the publisher's code does (`EmbeddingRepresentationConfig(unit_norm_init=...)`); the embeddings in use are rescaled to `row_norm` when read either way |
| `flung_config` | `time_mean` | `None` | The location of the time distribution's logit-normal body; `None` is `logit(t*)` with `t*` the decodability boundary for `row_norm`, `vocab_size` and `embedding_dim`, computed again for each (DLMKit's choice; the paper gives the mean only relative to an unstated reference). Not used when `objective` is given |
| `flung_config` | `network` | `None` | A network configuration in place of the DDiT; it must read continuous states, return logits and declare `self_condition` |
| `flung_config` | `objective` | `None` | The objective; `None` is `GaussianCrossEntropyObjective(0.5, LogitNormalMixtureTimeSampler(time_mean))` |
| `flung_config` | `sampler` | `None` | The default sampler; `None` is `FLUNGSampler(LinearTimeGrid(128, t_end=0.01))` |
| `flung_config` | `**network_options` | | Arguments of `DDiTConfig` |
| `llada_config` | `network` | `None` | Another `LLaDAConfig` |
| `llada_config` | `objective` | `None` | The objective; `None` is `MDLMObjective(UniformTimeSampler(eps=1e-3, low_discrepancy=False))` |
| `llada_config` | `sampler` | `None` | The default sampler; `None` is `LLaDASampler()` |
| `llada_config` | `**network_options` | | Arguments of `LLaDAConfig` |
| `dream_config` | `network` | `None` | Another `DreamConfig` |
| `dream_config` | `objective` | `None` | The objective; `None` is that of `llada_config` |
| `dream_config` | `sampler` | `None` | The default sampler; `None` is `DreamSampler()` |
| `dream_config` | `**network_options` | | Arguments of `DreamConfig` |
| `diffucoder_config` | `network` | `None` | Another `DreamConfig` |
| `diffucoder_config` | `objective` | `None` | The objective; `None` is that of `llada_config` |
| `diffucoder_config` | `sampler` | `None` | The default sampler; `None` is `DreamSampler(eps=1e-12)` |
| `diffucoder_config` | `**network_options` | | Arguments of `DreamConfig` |
| `nemotron_diffusion_config` | `network` | `None` | Another `NemotronDiffusionConfig` |
| `nemotron_diffusion_config` | `objective` | `None` | The objective; `None` is that of `llada_config` |
| `nemotron_diffusion_config` | `sampler` | `None` | The default sampler; `None` is no default sampler |
| `nemotron_diffusion_config` | `**network_options` | | Arguments of `NemotronDiffusionConfig` |
| `diffusion_gemma_config` | `network` | `None` | Another `DiffusionGemmaConfig`; `None` is the published text network (`google/diffusiongemma-26B-A4B-it`) |
| `diffusion_gemma_config` | `objective` | `None` | The objective; `None` is `D3PMObjective()`, which is there for construction only (the loss raises `ValueError` on this network) |
| `diffusion_gemma_config` | `sampler` | `None` | The default sampler; `None` is no default sampler |
| `diffusion_gemma_config` | `**network_options` | | Arguments of `DiffusionGemmaConfig` (`text_config` replaces the whole text configuration) |
| `flung_8b_config` | `network` | `None` | Another `FLUNGConfig`; `None` is the published network (`black-forest-labs/flung-8b`). The representation takes its `vocab_size` and `hidden_size` |
| `flung_8b_config` | `objective` | `None` | The objective; `None` is that of `flung_config` at the network's vocabulary and width, which is there for construction only (the loss raises `ValueError` on this network) |
| `flung_8b_config` | `sampler` | `None` | The default sampler; `None` is `FLUNGBlockSampler(eos_token_id=151645, pad_token_id=151643)` |
| `flung_8b_config` | `**network_options` | | Arguments of `FLUNGConfig` |
| `nemotron_sigma_config` | `network` | `None` | Another `NemotronSigmaConfig`; `None` is the structure of the published 8B Base network (`nvidia/Nemotron-Labs-Sigma-8B`) |
| `nemotron_sigma_config` | `objective` | `None` | The objective; `None` is `InferenceOnlyObjective()`, which is there for construction only (the loss raises `ValueError`) |
| `nemotron_sigma_config` | `sampler` | `None` | The default sampler; `None` is `NemotronSigmaSampler()` (the publisher's defaults; a distilled checkpoint read with `from_pretrained` passes its own) |
| `nemotron_sigma_config` | `**network_options` | | Arguments of `NemotronSigmaConfig` |

What no preset takes as a keyword is replaced another way:

- The parameterization: `model.swap(parameterization=...)` after building (each preset fixes it, and in `sedd_config` it follows `graph`).
- The process as a whole (beyond `schedule`, `vocab_size` and `mask_token_id`), and the schedule of `bd3lm_config`, `elf_config` and the ports' presets: `model.swap(process=...)`.
- The time sampler of a preset without `time_sampler` (all but `bd3lm_config`): pass the objective with that time sampler as `objective=`, or swap it in.
- The default sampler after building: `model.config.sampler = to_config(...)` (["Registration and the default sampler"](samplers.md#registration-and-the-default-sampler)).

Every swap is checked as at assembly ([Swapping](#swapping)). `tests/models/test_presets.py` checks that this table lists every keyword of every preset in `dlmkit.models` with the default the code has.

## What an objective requires of the model

An objective does not know the model's class. What it receives is anything that has just these three (`dlmkit.objectives.DenoisingModel`, a structural Protocol):

- `process`: the forward process.
- `representation`: the representation, or `None`.
- `predict(state)`: the prediction for a state: the parameterization applied to the network's output, which always fills the fields the parameterization lists in `provides`.

The objective declares the capabilities it requires of the representation in `requires_representation`. The ELF objective calls the encoder as `encode(input_ids, attention_mask)`, so it requires `dlmkit.protocols.HasEncodingWithMask` (an `encode` that takes the mask as its second positional argument); a representation that only has `encode(input_ids)` raises `IncompatibleComponentsError` at assembly.

The capability check verifies not only that the method exists but also that it can be called the way the capability calls it (the number of positional arguments in the declaration and the names of its keyword-only arguments), by binding placeholder values to the method's `inspect.signature` (`bind`). A method that requires an extra mandatory argument (positional or keyword-only) does not satisfy it; a method with extra optional arguments or `*args`, a `functools.partial` and a bound method do. A callable whose signature cannot be read (such as a built-in function) is accepted without the check.

An objective is called as `objective(model, input_ids, attention_mask, generator=...)`: it draws times, corrupts with the process, predicts with `model.predict` and returns the loss (`LossOutput`). The composed model ([Model structure](#model-structure)) makes this call inside `forward`. Some objectives, like ELF's, predict several times for one loss, so the interface does not receive a single prediction.

```python
import torch
from dlmkit.objectives import MDLMObjective
from dlmkit.parameterizations import SUBSParameterization
from dlmkit.processes import MaskedDiffusion
from dlmkit.protocols import check_components
from dlmkit.schedules import LogLinearInterpolatingSchedule
from dlmkit.types import DiffusionState


class TinyModel:
    """Anything with `process`, `representation` and `predict` can be trained."""

    def __init__(self) -> None:
        self.process = MaskedDiffusion(LogLinearInterpolatingSchedule(), 4)
        self.representation = None
        self.parameterization = SUBSParameterization()
        self.logits = torch.zeros(5, requires_grad=True)

    def predict(self, state: DiffusionState):
        raw = self.logits.expand(*state.x.shape, 5)
        return self.parameterization(raw, state, process=self.process)


model, objective = TinyModel(), MDLMObjective()
check_components(
    process=model.process,
    parameterization=model.parameterization,
    objective=objective,
)
out = objective(model, torch.tensor([[0, 1, 2, 3]]), generator=torch.Generator())
out.loss.backward()
```

The objective call also takes a keyword-only `target_mask=`, False at the context positions (["Prediction and loss"](#prediction-and-loss)). Four helpers for writing an objective are exported from `dlmkit.objectives` (and stay importable from `dlmkit.objectives.base`, where they are defined):

- `check_target_mask(target_mask, input_ids)` raises `TypeError` for a target mask that is not a `torch.bool` tensor and `ValueError` for one whose shape is not that of `input_ids` (`None` is accepted).
- `scored_positions(attention_mask, target_mask)` returns the positions the loss scores: `attention_mask & target_mask`, or the one that is not `None`, or `None` when both are (every position scored).
- `keep_context(state, x0, target_mask)` restores the clean tokens at the context positions of a state corrupted at every position, so the random numbers drawn do not depend on the target mask.
- `reject_target_mask(objective, target_mask, why)` raises `ValueError` for a target mask, for an objective whose corruption cannot keep a context clean.

`MDLMObjective`, `D3PMObjective`, `ScoreEntropyObjective`, `BlockDiffusionObjective` and the objective of `examples/set_diffusion.py` call `check_target_mask` and `scored_positions`. `MDLMObjective`, `BlockDiffusionObjective`, and `D3PMObjective` and `ScoreEntropyObjective` under an absorbing process call `keep_context`. `GaussianX0Objective`, `ELFObjective`, and `D3PMObjective` and `ScoreEntropyObjective` under a uniform process call `reject_target_mask`.
