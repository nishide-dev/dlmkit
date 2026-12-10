# Attention structure, position ids and a time per position

This page describes how a method sets which positions attend to which, the positions a network encodes and a time for each position, and the rules for the shape of a time. It is for authors of objectives, samplers, networks and processes for methods such as block diffusion.

Status: implemented (0.2.0). The core of the block-diffusion methods; the training of BD3-LMs is built on it (["Block diffusion (BD3-LMs)"](block-diffusion.md))

Some methods change which positions a position may attend to, which positions a network encodes, or corrupt each position at its own time (block diffusion trains on the concatenation of a noisy and a clean copy of the sequence, with a block-causal mask and both copies at the positions `0 .. L - 1`; Arriola et al., 2025). These are expressed with the state and with declared capabilities, not with a new kind of component.

`DiffusionState` has two optional fields after `total_noise`, and its time may be per position:

| Field | Shape and dtype | Meaning |
|---|---|---|
| `t` | A single time, one per row or one per position (["The shape of a time"](#the-shape-of-a-time) below) | The time of the state |
| `attention_structure` | `[B, 1, L, L]` or `[1, 1, L, L]` (the same for every row), `torch.bool` | True where query `i` may attend to key `j`. `None`: every valid key |
| `position_ids` | `[B, L]` or `[1, L]`, integers | The positions the network encodes (they may repeat, need not increase, and may differ per row). `None`: each network's own (`0 .. L - 1`, or counted from the first valid token under left padding where a port does so). Every DLMKit network encodes positions with RoPE, which takes any integer; there is no learned position table that would bound them. In DDiT and Transformer the attention depends only on differences of positions. The Nemotron-Labs-Diffusion port also scales its queries by a function of the absolute position (Ministral 3's query scaling, the identity below position 16384), and refuses negative ids (`ValueError`), whose log it cannot take |

What is checked, when the state is built (also through `dataclasses.replace`) and again by `predict`: `t` must follow the rule of ["The shape of a time"](#the-shape-of-a-time) below for the batch and length of `x` (`ValueError` otherwise; its dtype is not checked). The structure must be `torch.bool` (`TypeError`) of one of its two shapes (`ValueError`), and the position ids must have one of the ordinary integer dtypes `int8`, `int16`, `int32`, `int64` or `uint8` (`TypeError` for any other, quantised, wider unsigned, `bool`, floating and complex included) and one of their two shapes (`ValueError`). Only shapes and dtypes are read, never values.

The two fields are keyword-only, so the four positional arguments of the state and the positional fields of a subclass keep their places. A subclass that defines its own `__post_init__` calls `super().__post_init__()`; if it does not, the check is skipped when the state is built, and `predict` still makes it.

`model.predict(state)` passes them to the network only when the state has them, and only to a network that declares them:

- The structure becomes the network's `attention_mask`, a `[B, 1, L, L]` boolean mask: `structure & valid_key` (the keys of `state.attention_mask`, when there is one), in which every query may also attend to its own key. So a valid query never attends to a padded key, and a padded query keeps its own key (no row is empty; the output at a padded position stays unspecified). Without padding, and when the structure already allows the diagonal, it is a view of the structure (no copy). This is the convention of transformers' 4-dimensional masks, which the Nemotron-Labs-Diffusion port already took. Padding is combined here, once, rather than in every network.
- Every network that declares `attention_structure` (DDiT, Transformer, and the LLaDA, Dream and Nemotron-Labs-Diffusion ports) has the same precondition for a structured mask: every query must allow at least one key. `predict` guarantees it; in a direct network call, the output of a row that allows none is unspecified, and it is not refused. (What happens today, on the CPU with torch 2.15, not a promise: DDiT and Transformer pass a boolean mask to `scaled_dot_product_attention`, which gives such a row an attention output of zero, so it depends on no key; LLaDA, Dream and Nemotron-Labs-Diffusion pass an additive bias with the same finite minimum on every key of the row, so its attention spreads over the forbidden keys; none gives NaN there, in float32 or bfloat16.)
- `position_ids` are passed as `position_ids`, `[B, L]`.
- A time per position is passed as `timestep` (with `time_input = "total_noise"`, its total noise, of the same shape).
- A state without any of them gives the network exactly the call it has without these fields (the recorded reference outputs still agree bit for bit). A state with one that the network does not declare is refused with `IncompatibleComponentsError` before the network is called.
- The arguments `predict` fills itself (`input_ids`, `latents`, `timestep`, `attention_mask`, `position_ids`) are reserved: a network whose `state_inputs` maps a state field to one of them would replace the checked state, time, mask or positions, so it is refused with `IncompatibleComponentsError` at assembly (and by `predict`). No built-in network maps one.
- `BackboneNetwork.run_ends` calls the backbone as `backbone(h, time, mask)` without position ids, and adds `position_ids` as a fourth argument only when there are some; a backbone written for the three-argument call keeps working.

Capabilities are names, declared by the part that provides them and required by the component that needs them:

| Part | Attribute | Names |
|---|---|---|
| Network | `capabilities` | `"attention_structure"` (takes a `[B, 1, L, L]` boolean `attention_mask`, applied as given; every query must allow at least one key, which `predict` guarantees, and in a direct call the output of a row that allows none is unspecified and not refused; the list above on how `predict` passes the structure), `"position_ids"` (takes `position_ids`), `"positionwise_time"` (takes a `[B, L]` `timestep`; a network that does not read the time declares it when it accepts and ignores one), `"prefix_cache"` (takes a transformers `DynamicCache` as `cache` and computes each position from that position alone outside the attention; ["The cache of a clean prefix"](#the-cache-of-a-clean-prefix)) (`dlmkit.protocols.NETWORK_CAPABILITIES`) |
| Process | `capabilities` | `"positionwise_time"`: `corrupt` takes `t` of shape `[B, L]` and corrupts each position at its own time (`dlmkit.protocols.PROCESS_CAPABILITIES`) |
| Objective, sampler, step-form scheduler | `requires_network`, `requires_process` | The names it needs of each |

Capabilities are declared on the class, and the rule fails closed. A declaration is a class attribute or a property named `capabilities`, the first one found through the component's class's MRO; attributes set on an instance (in `__init__`, forwarded by `__getattr__`, carried by a wrapper) declare nothing. The declaration holds only if no class earlier in the MRO defines the implementing method (`corrupt` for a process, `forward` for a network): positions in the MRO are compared, so an overriding subclass, an unrelated mixin placed before the declaring class, or a diamond all void it, and the class then has no capabilities. A class that overrides the method opts in by declaring `capabilities` on its own class (an attribute, or a property when the set depends on the configuration, as DDiT's does).

A wrapper (a `torch.compile`d module, a proxy) has no class-level declaration and therefore no capability: a component that requires one refuses it, with a message that names the class looked at and says that capabilities are declared on the class (and, when relevant, that an instance attribute declares nothing or that an override voided the declaration). The model's own network is looked up as it is stored on the model; PEFT wraps the whole composed model and replaces layers inside the network, so the network keeps its class and its declaration.

A model whose current objective requires `"attention_structure"` reads the network's predictions under the structure that objective builds, so a consumer that predicts on states without one is refused, unless it declares `"attention_structure"` in its own `requires_network`: `dlmkit.protocols.check_required_structure(consumer, model)` (`consumer` is a component, or a string naming a consumer that declares nothing; `dlmkit.protocols.requires_structure(model)` tells whether the objective requires one), called by every sampler's `check`, the generic loop, the likelihood bound and the Diffusers bridge (["Block diffusion (BD3-LMs)"](block-diffusion.md)). It inspects the model's current objective, the declaration of how its predictions are to be read, not the history of its weights: after `model.swap(objective=...)`, or a `from_pretrained` whose configuration names another objective, the check follows that objective, whether or not it is the one the weights were trained with. The generic loop also refuses a scheduler that declares the structure but has no `model_state` (its default state has no structure), and a state from `model_state` without a structure, before predicting on it.

`dlmkit.protocols.check_capabilities(consumer, network=..., process=...)` checks them by this rule: `IncompatibleComponentsError` names the consumer, the part and what it lacks; a declaration that is not a tuple of strings raises `TypeError` and an unknown name `ValueError`. The composed model calls it for the objective at assembly and on every swap (after the other checks of `check_assembly`; a refused swap changes nothing), a sampler's `check` calls it when sampling starts, and the generic loop calls it for its scheduler. A model without a `network` attribute declares no network capability.

No base class defines these attributes (`GenerativeProcess` and `DiffusionNetwork` have no `capabilities`, `Objective` and `Sampler` no `requires_network` or `requires_process`): an absent attribute means no capability and no requirement, so a component written before 0.2.0 is unaffected, including one that registers a buffer, parameter or submodule under one of these names. The names are reserved from 0.2.0 on. A process's class-level `capabilities` declaration that holds is checked by the composed model at assembly and on every swap, whatever the objective requires: one that is not a tuple of strings raises `TypeError`, and an unknown name `ValueError` naming the process class and the accepted names (`dlmkit.protocols.PROCESS_CAPABILITIES`). So a process that declares a capability the library does not know (`"insertion"`, say) is refused even with an objective that requires nothing of it; what such a process can do is expressed with a protocol of your own in the objective's `requires` instead ([Components](index.md#components)). Outside the composed model, `check_capabilities` reads a process only when the consumer requires something of it. A network's `capabilities` is read only when a consumer requires something of it (so an attribute with another meaning is harmless otherwise, and is refused as a malformed declaration, `TypeError`, when something is required), and a consumer's `requires_network` and `requires_process`, when present, must be tuples of known names.

What the built-in parts declare:

| Part | Declares | Notes |
|---|---|---|
| `DDiTModel` | `attention_structure`, `position_ids`, and `positionwise_time` and `prefix_cache` without time conditioning | Without time conditioning the time is replaced by 0 per row, so a `[B, L]` time is accepted. With time conditioning a `[B, L]` timestep raises `ValueError`, and so does a `cache` (the row's time conditions every position and changes from call to call) |
| `TransformerModel` | `attention_structure`, `position_ids` | Time conditioned per row (adaLN); a `[B, L]` timestep raises `ValueError` |
| `NemotronDiffusionModel` | `attention_structure`, `position_ids`, `positionwise_time`, and `prefix_cache` under the rotary embeddings `"default"` and `"yarn"` (the published models use `"yarn"`) | Does not read the time. Explicit `position_ids` are used as given, also with padding. Under another rotary embedding a `cache` raises `ValueError` |
| `LLaDAModel` | `attention_structure`, `position_ids`, `positionwise_time`, `prefix_cache` (in every configuration) | Does not read the time, so a `[B, L]` time is accepted and ignored (the output equals that of the `[B]` time, bit for bit). A structured mask enters the attention as a float32 additive bias of the same form as its padding bias; explicit `position_ids` select the rows of its rotary table, also with padding (for positions beyond the table or below 0, a table computed the same way for that call only, not kept). The published weights were not trained with structured masks or explicit position ids. Their behaviour and output quality under these inputs have not been validated; training may be needed for a particular use. (`docs/validation.md`) |
| `DreamModel` | `attention_structure`, `position_ids`, `positionwise_time` without `shift_logits`, and then also `prefix_cache` under the rotary embeddings `"default"` (the published one) and `"yarn"`; `positionwise_time` with `shift_logits` (the published configuration) | Does not read the time (as LLaDA). With `config.shift_logits` the output at position `i` is the network's output at the position before it, which attends as row `i − 1` of a structure allows and encodes the position of `i − 1`, so a structure or positions given for position `i` would not describe what its output depends on; the declaration is a property of the configuration, a component that needs them is refused at assembly, and a direct call with a structured mask or `position_ids` raises `ValueError`. Without the shift, a structured mask is passed to the attention as an additive bias (SDPA and eager attention only, as the Nemotron-Labs-Diffusion port), and explicit `position_ids` are used as given, also with padding. A `cache` raises `ValueError` with the shift (the output at the first position after the cache would come from the cached position before it) and under another rotary embedding. The published weights were not trained with structured masks or explicit position ids. Their behaviour and output quality under these inputs have not been validated; training may be needed for a particular use. |
| `ELFModel` | nothing | Reads the time per row; not trained with structured masks or external positions |
| `MaskedDiffusion`, `UniformDiffusion`, `GaussianDiffusion` | `positionwise_time` | A `[B, L]` time that is constant along each row gives the same corruption, noise and generator state as the `[B]` time, bit for bit (the uniform draws are the same); another shape raises `ValueError` |

Dream with `shift_logits` (its published configuration) and the Dream and Nemotron-Labs-Diffusion ports under another rotary embedding than `"default"` and `"yarn"` do not declare `prefix_cache`: a cached call refuses them. Transformer and ELF condition every position on the row's time, and do not declare it.

## The cache of a clean prefix

Status: implemented (since 0.2.9): the call through `predict` with the DDiT network without time conditioning with the Nemotron-Labs-Diffusion and Dream ports (under the rotary embeddings `"default"` and `"yarn"`; Dream without `shift_logits`) and with the LLaDA port, and `BlockDiffusionSampler(use_cache=True)`. Implemented, unreleased: `NemotronDiffusionSampler(use_cache=True)` (["Generation" in "Nemotron-Labs-Diffusion"](../models/nemotron-labs-diffusion.md#generation)). The step form does not take it yet.

A sampler that predicts after a clean prefix (block diffusion) can keep the prefix's keys and values between calls instead of computing them again. DLMKit uses transformers' `DynamicCache` as it is, passed to `predict` by keyword; there is no DLMKit cache type, and the model holds no cache.

```python
import torch
from transformers import DynamicCache

from dlmkit.functional.block import block_causal_structure
from dlmkit.models import DiffusionLanguageModel, bd3lm_config
from dlmkit.types import DiffusionState

model = DiffusionLanguageModel(
    bd3lm_config(
        block_size=4,
        vocab_size=32,
        hidden_size=32,
        num_layers=2,
        num_heads=2,
        cond_dim=16,
        dropout=0.0,
    )
).eval()
x = torch.randint(0, 31, (2, 12))
t = torch.zeros(2, 12)
t[:, 8:] = 0.5
state = DiffusionState(
    x=x,
    t=t,
    attention_structure=block_causal_structure(12, 4),
    position_ids=torch.arange(12)[None],
)
cache = DynamicCache()
with torch.no_grad():
    first = model.predict(
        state, cache=cache, commit_until=8
    )  # computes 0 .. 11, keeps 0 .. 7
    again = model.predict(state, cache=cache)  # computes 8 .. 11 only, reads the cache
    full = model.predict(state)
assert first.log_probs.shape[1] == 12 and again.log_probs.shape[1] == 4
torch.testing.assert_close(again.log_probs, full.log_probs[:, 8:])
```

**The call.** `model.predict(state, cache=cache, commit_until=c)`. The state is the one an uncached call takes: all `L` positions, the square structure, the positions (`position_ids` are required), the time. The cache holds the keys and values of the positions `0 .. p − 1` in every attention layer, `p` being its length when the call starts (`DynamicCache()` for none). Only the positions `p .. L − 1` go through the network and the parameterization, and the prediction holds only those (each field `[B, L − p, ...]`). `commit_until = c` (`p ≤ c ≤ L`) keeps the keys and values of `p .. c − 1` in the cache as well; without it the call only reads. After the call every layer holds `c` positions (`p` without `commit_until`): the positions the network appended after them are removed with the layer's `crop`, called only with a negative count of at least 1 (never 0, and never a positive count, whose meaning changed between transformers releases).

The network receives the rows `p .. L − 1` of the mask an uncached call would get (the structure with the padded keys hidden and the diagonal allowed, or, without a structure, every valid key), `[B, 1, L − p, L]` booleans; `position_ids` `[B, L − p]`; and `cache`. The parameterization receives a `DiffusionState` of the positions `p .. L − 1`: `x`, the time (cut when it is per position) and the validity mask, without the structure or the position ids.

**What is promised.** When the conditions below hold, the cached prediction is, in exact arithmetic, the uncached prediction `predict(state)` of the positions `p .. L − 1`. In floating point the two are computed with matrices of other shapes (the queries are `L − p` rows, and part of the keys were computed in an earlier call), so they are not promised to agree bit for bit. The tests compare them on the same state with an absolute tolerance of `1e-10` for float64 tensors and `torch.testing.assert_close`'s defaults for float32 (["Validation"](../validation.md#the-cache-of-a-clean-prefix) gives the configurations and the measured differences); these are the tests' thresholds on those configurations, not bounds for every input. DDiT computes its norms and rotations in float32 even with float64 weights, and so does the LLaDA port (transformers' RMS normalisation, a float32 rotary table, and with `rope_full_precision`, the default, a float32 rotation). The promise covers states on which the uncached `predict(state)` is defined: `LogScoreParameterization(scale_by_noise=True)` refuses a time with `alpha_t` 0 or 1, such as a prefix at time 0, which the cached call does not pass to the parameterization. Tokens drawn by a sampler with and without the cache are not promised to be equal: a small numerical difference can change a discrete choice, after which the runs diverge.

**Checked on every cached call.**

| Refused | Exception |
|---|---|
| The network does not declare `"prefix_cache"`; the parameterization does not guarantee `"positionwise"` (below); the network has `state_inputs`; the state is a subclass of `DiffusionState` (nothing declares which further fields are per position) | `IncompatibleComponentsError` |
| `cache` is not a `DynamicCache` | `TypeError` |
| A layer that is not a plain `DynamicLayer` (a layer with a window or quantised keys and values crops differently or changes the values; `DynamicCache()` built without a configuration has plain layers); layers holding different numbers of positions (a layer that is not initialised holds none, so with `p > 0` such a layer is refused); a layer written for another number of rows | `ValueError` |
| No `position_ids` in the state; `p ≥ L`; `commit_until` outside `[p, L]`; `commit_until` without a cache | `ValueError` |
| In the mask the network would get, a row before `p` sees a column from `p` on (region A), or a row before `c` sees a column from `c` on (region B) | `ValueError` naming a row and a column |

Both regions are checked: with `p < c`, checking only region B would miss a row before `p` that sees a column between `p` and `c`. Without a structure every position sees every other, so `p` must be 0 and `c` 0 or `L`. Under a block-causal structure the boundaries are the starts of blocks; under a causal structure any position is one. The network checks what `predict` cannot know: DDiT and the ports refuse (`ValueError`) a cache with `p > 0` whose number of layers is not their number of attention layers (for the ports, `num_hidden_layers` of the configuration). A state without a structure is the bidirectional attention with which the published LLaDA and Dream weights were trained: with a non-empty cache it is refused by this check (row 0 sees the first column after the cache), not by a check of its own. A cache whose heads or head width do not match fails in `torch.cat`. A cache of the right shape written for another model is not detected.

**Failures and read-only calls.** `predict` notes each layer's length when it starts. If the call raises anywhere (in any layer, in the parameterization, while cutting the layers back to `c` after a successful computation, also part way through, or a `KeyboardInterrupt`), every layer is cut back to its length at the start, and the exception is raised again. `DynamicLayer` appends by concatenation and crops by slicing, so a layer that existed keeps its length, keys and values bit for bit; a layer that the call created stays initialised with no positions and with the batch size it was written with (a cache is then usable again with the same batch, and a new one is needed for another). If cutting back fails itself, a note on the exception says that the cache must be discarded. A call without `commit_until` leaves the layers that existed as they were, in the same way; repeated read-only calls do not change the cache.

**The caller's contract (not checked).**

- After writing the cache, do not change the prefix's tokens, positions, validity, the structure's `[0:p, 0:p]` part or (for a network that reads it) its time, and never rewrite a cached position. A change of structure or validity inside the prefix lies outside the two regions, so it is not detected.
- A cache is bound to the rows it was first written with; use a new one for another batch.
- While the cache lives, do not change the weights, buffers, adapters (enabling, disabling, switching, merging), hooks, the configuration, the training mode, the dtype or the autocast state, and do not take gradients. The built-in samplers run in evaluation mode without gradients, and create and drop their cache within one `sample` call.
- Do not write into the cache directly, and do not share one cache between calls that run at the same time.
- Declare `"prefix_cache"` and `"positionwise"` only when they hold (below); a wrong declaration is not detected.
- The Nemotron-Labs-Diffusion and Dream ports decide their declaration from the kind of rotary embedding alone (and, for Dream, `shift_logits`). Other options of the transformers backbone (sliding-window settings, layer types) have not been validated with the cache.
- The cache assumes evaluation mode (no dropout), as the built-in samplers run.

transformers does not check that a cache matches the inputs either; DLMKit checks what the state and the cache's shape show, and no more.

A subclass of the model or a wrapper that overrides `predict(state)` keeps working for uncached calls, which still pass only `state`. To take part in cached sampling (`BlockDiffusionSampler(use_cache=True)`, `NemotronDiffusionSampler(use_cache=True)`), its `predict` must also accept the keywords `cache` and `commit_until` and pass them on.

**The declarations.** A network declares `"prefix_cache"` when its `forward` takes `cache` (a `DynamicCache` holding `p` positions in every layer) with a `[B, 1, q, p + q]` mask and `[B, q]` positions, each attention layer appends its new keys and values with `cache.update(keys, values, layer_index)` and attends to all of them, and outside the attention it computes each position from that position's token, position, validity (and time, if it reads it) alone: no operation across positions, a position encoding whose frequencies do not depend on the call (transformers' `"dynamic"` and `"longrope"` RoPE do), no conditioning per row that changes from call to call, the output at position `i` from the hidden state at `i`. When `p > 0` it checks that the cache has one layer per attention layer. DDiT declares it without time conditioning only (its property follows the configuration, as for `positionwise_time`); with time conditioning the row's time conditions every position and the block sampler changes it at every call.

The LLaDA port has its own attention, like DDiT: each layer appends the rotated keys and the values of the new positions with `cache.update` (before they are shared among the query heads, so the cache holds `num_key_value_heads` heads) and attends to all of them. The `[B, 1, q, p + q]` mask becomes the same float32 additive bias as a square structure, a `[B, p + q]` padding mask the same key bias as without a cache, and the positions default to `p .. p + q − 1`. It declares `"prefix_cache"` in every configuration, since no option of `LLaDAConfig` makes a position's computation outside the attention depend on another position or on the call: the rotary frequencies depend on `rope_theta` alone; `max_position_embeddings` only sets the length of the precomputed table, and a call with positions beyond it (or below 0) computes the rows of those positions the same way; `rope_full_precision` chooses the dtype of the rotation of each position; `exact_attention_kernel` chooses among torch's attention backends; `num_key_value_heads` sets how many key and value heads the cache holds; `rms_norm_eps` belongs to a per-position normalisation; the other options are sizes, token ids and the initialisation. The published LLaDA weights were trained with bidirectional attention. The declaration says that the cached call is exact under a structure whose prefix does not look forward (causal or block-causal); it says nothing about the quality of what the published weights generate under such a structure, which has not been evaluated and may need training for the purpose.

The Nemotron-Labs-Diffusion and Dream ports run transformers' own backbones (`Ministral3Model`, `Qwen2Model`), whose attention appends to a cache it is given whatever `use_cache` says. The port passes the cache to the backbone as it is, under the keyword the backbone's `forward` names: `cache` from transformers 5.24.0 on (which warns about the old name), `past_key_values` before; the choice is made from the signature, not from a version number, so no supported release warns. The `[B, 1, q, p + q]` boolean mask becomes the same additive bias as a square structured mask (0 where the query may attend, the minimum of the activations' dtype elsewhere; SDPA and eager attention only), and a `[B, p + q]` padding mask is passed to the backbone as it is. They declare `"prefix_cache"` only under the rotary embeddings `"default"` and `"yarn"`, whose frequencies the configuration fixes: `"dynamic"` rewrites them from the largest position of a call and `"longrope"` switches them when a call passes the original length, so keys cached in one call would not be those of a call over the whole sequence (a test shows the difference on fresh networks with the same weights); `"linear"`, `"llama3"` and the other kinds are not declared until they are tested. Ministral 3's query scaling (`llama_4_scaling_beta`) depends only on the query's own position, so it leaves cached keys alone. Dream declares it only without `shift_logits`. In every other configuration the property leaves it out, and a direct call with a `cache` raises `ValueError`.

A parameterization guarantees `"positionwise"` when the prediction at each position is computed from the network's raw output at that position, the state's values there (`x`, the time, the validity) and values read from the process that are constants (the mask token, the vocabulary size) or functions applied to the time element by element (`alpha`, `sigma`, ...), without reading the structure or the position ids. The five built-in parameterizations declare it (SUBS, softmax, `X0Parameterization`, `LogScoreParameterization` with and without `scale_by_noise`, `VelocityParameterization`); the tests compare each with and without the cache on times that differ from position to position. For a user's process and schedule, the parameterization that declares it promises that the values it reads are of this kind.

`"positionwise"` is read with the rule of the capabilities above: the declaration counts only from the class (a class attribute or a property named `guarantees`), and a class earlier in the MRO than the declaring one that defines `forward` (a subclass that overrides it, a mixin placed first, one side of a diamond) voids it; such a class declares it again on itself to have it, and an instance attribute declares nothing. A subclass that overrides `forward` could compute across positions (a mean over the positions, say) and must not inherit the guarantee. `dlmkit.protocols.declared_guarantees` applies this to `"positionwise"` only; `"zero_mask_probability"` is still read as before, as a plain attribute, inherited by subclasses and readable from an instance.

**Not yet.** The step form has no cache: `BlockDiffusionSampler(use_cache=True).scheduler(model)` raises `ValueError` (`NemotronDiffusionSampler` has no step form at all). Nothing has been measured on a GPU, in bfloat16 or with published weights ([Validation](../validation.md#the-cache-of-a-clean-prefix)).

## The shape of a time

One rule decides how every time-like argument is read: a time, a keep or unmask probability, or a schedule coefficient that accompanies data with batch size `B` and sequence length `L`. It is implemented once (`dlmkit._time_shapes.classify_time`), and everything that interprets such a value goes through it: the functions of `dlmkit.functional`, the processes, the parameterizations, the state's check, `predict` and the capability check.

| Kind | Shapes | Read as |
|---|---|---|
| Single | Exactly one element, of any rank (`[]`, `[1]`, `[1, 1]`, ...) | The same value for every entry. Normalised to rank at most one (a 0-dimensional value stays 0-dimensional, any other becomes `[1]`), so it never adds a dimension to a result while torch's type promotion, which treats 0-dimensional tensors apart, gives the dtype it gave before |
| Per row | `[B]`, or `[B]` followed only by singleton dimensions (`[B, 1]`, `[B, 1, 1]`, ...) | One value for each row; normalised to `[B]` |
| Per position | Exactly `[B, L]` with `L > 1` | One value for each position; kept |
| Refused | Anything else: a first dimension that is neither `B` nor a single element (such as `[2, 1]` for `B = 3`), `[L]` for `L ≠ B`, `[B, L, 1]` for `L > 1`, ... | `ValueError` naming the argument, its shape, `B` and `L`, before anything is computed or drawn |

The kind is decided by rank and exact shape, never by whether a value would broadcast. With `L = 1`, `[B, 1]` is both one value per row and one per position; it is read per row, which gives the same result. With `B = 1`, a one-element value is single and `[1, L]` (`L > 1`) is per position. With `B = L > 1`, `[B]` is per row and `[B, L]` per position, and the two are never confused. A function whose time-like arguments come without data (`mdlm_weight`, `unmask_probability`, `velocity_loss_weight`) takes `B` from the first argument that is not single and `L` from a second dimension above 1, and classifies every argument against them.

Each function states which kinds it accepts; a function with several time-like arguments requires those that are not single to be of the same kind (both per row or both per position), in either order. After normalisation no result has a dimension more than the data (`ancestral_step` with an `unmask_prob` of `[1, 1]` gives `[B, L]`; `mdlm_weight` with `[1, 1]` next to `[3]` gives `[3]`).

| Function | Accepts | Several arguments |
|---|---|---|
| `mask_tokens`, `resample_tokens`; the `corrupt` of `MaskedDiffusion`, `UniformDiffusion`, `GaussianDiffusion` | Single, per row, per position | One argument |
| `gaussian_corrupt` | Single, per row, per position | `alpha` and `sigma` of one kind |
| `mdlm_weight`, `unmask_probability` | Single, per row, per position | Of one kind; the result has the normalised shape |
| `LogScoreParameterization` (with `scale_by_noise`), `VelocityParameterization` (they read `state.t`) | Single, per row, per position | One argument |
| `DiffusionState`, `predict` | Single, per row, per position (only a per-position time needs the network's `"positionwise_time"`; how each reaches the network is below) | One argument |
| `ancestral_step`, `gaussian_posterior`, `velocity_from_x0`, `x0_from_velocity`, `velocity_loss_weight`, `elf_velocity`, `elf_guided_velocity`, `elf_renoise`, `elf_flow_step`, the functions of `interpolating` that take schedule values (`marginal_log_probs`, `posterior_log_probs`, `reverse_log_probs`, `posterior_kl`, `prior_kl`, `log_score_from_x0`, `score_entropy`, `score_entropy_from_log_score`, `analytic_score_log_probs`) | Single, per row | Each single or per row, so any mix means per row |

`mdlm_weight` and `unmask_probability` also take Python numbers, as single values kept as they are: an all-number call returns a number, and a call that mixes numbers and tensors gives the dtype plain torch arithmetic gives. The other functions of the table take their time-like arguments as tensors only, a single value being a one-element tensor (such as `torch.tensor(0.5)`): a Python number is refused with `TypeError` naming the argument. The corruption functions (`mask_tokens`, `resample_tokens`, `gaussian_corrupt` and the `corrupt` of the three processes) and `ancestral_step` refuse it before drawing any random number. The time of `DiffusionState` must be a `torch.Tensor` as well: a time that is anything else (a Python number, `None`, a tuple, a NumPy scalar) raises `TypeError` when the state is built (also by `dataclasses.replace`), and `predict` checks it again before calling the network, for a time assigned after the state was built or a subclass that skips the base's `__post_init__`. The same holds for a `timestep` other than `None` given to the composed model's `forward`, which builds the state from it; `timestep=None`, like an omitted `timestep`, selects training. This holds whether the network reads the time or ignores it (`LLaDAModel`, `DreamModel`, `NemotronDiffusionModel`); a Python number `t` is passed as `torch.tensor(t)`. The dtype of a tensor time is not checked. Functions outside the rule, such as Dream's step functions, take what they document.

On the prediction path a 0-dimensional or `[1]` time and a time per position reach the network exactly as given; a single time of higher rank (`[1, 1]`) arrives as `[1]`, and one per row with singleton dimensions (`[B, 1]`) as `[B]`. A time that is not a tensor never reaches the network or the total-noise computation of `time_input = "total_noise"`: `predict` refuses it first (above). Each network does with a single tensor time what it always did: DDiT without time conditioning replaces any tensor time by zeros; DDiT with time conditioning and `TransformerModel` broadcast a `[1]` time over the batch and refuse a 0-dimensional one (they read `[B]`); `LLaDAModel`, `DreamModel` and `NemotronDiffusionModel` ignore the time; `ELFModel` requires `[B]`.

The rule governs the pure functions, the processes, the parameterizations, the state and `predict`. A network called directly takes what its `forward` documents: the time embeddings of DDiT and Transformer and ELF's checks of `timestep` and `guidance_scale` keep their own `[B]` requirement. Dream's step functions `dream_origin_step` and `dream_transfer_count` take the transfer probability and the step times as the publisher's routine does (a single value in practice) and are not covered by the rule.

Elementwise maps of time that do not interpret a shape keep the shape they are given: the schedules' `alpha`, `alpha_prime`, `one_minus_alpha`, `time_at_masked_fraction`, `sigma`, `sigma_prime`, and `total_noise`, `elf_guidance_scale`; `elf_renoise_time` keeps its own stricter rule (`t` and `t_next` of exactly one shape). The functions without a time argument (`subs_log_probs`, `masked_nll`, `argmax_unmask`, `confidence_unmask_step`, the categorical draws, the rest of `remasking`) are unaffected; the processes' other methods (`sample_prior`, `prior_log_probs`) take no time; the likelihood bound draws its own times, one per row. The tests run every function over one matrix of shapes and sizes against an explicit reference (`tests/functional/test_time_shapes.py`).

Parameterizations receive the state as it is and need no declaration: `SUBSParameterization`, `SoftmaxParameterization` and `X0Parameterization` do not read the time, and `LogScoreParameterization` (its noise scale) and `VelocityParameterization` compute their time-dependent factors per row or per position (a constant-per-row `[B, L]` time gives the `[B]` result bit for bit). The built-in samplers other than `BlockDiffusionSampler` and the objectives other than `BlockDiffusionObjective` draw their own times, one per row; none of them builds states with a structure, position ids or a time per position, so none requires a capability. `BlockDiffusionObjective` and `BlockDiffusionSampler` (and its step form) build all three and require them (["Block diffusion (BD3-LMs)"](block-diffusion.md)).

A new method declares what it needs, builds its states with these fields, and predicts through `model.predict` as every method does:

```python
import torch
from dlmkit.models import DiffusionLanguageModel, mdlm_config
from dlmkit.objectives import MDLMObjective
from dlmkit.protocols import check_capabilities
from dlmkit.types import DiffusionState


class TwoStreamObjective(MDLMObjective):
    """A sketch: it builds states with a structure, position ids and a time
    per position, so it declares them (register it to save it in a model)."""

    requires_network = ("attention_structure", "position_ids", "positionwise_time")
    requires_process = ("positionwise_time",)


model = DiffusionLanguageModel(
    mdlm_config(vocab_size=32, hidden_size=32, num_layers=2, num_heads=2)
)
check_capabilities(TwoStreamObjective(), network=model.network, process=model.process)

# A block-causal structure over 8 positions, blocks of 4.
x0 = torch.randint(0, 31, (2, 8))
block = torch.arange(8) // 4
structure = (block[None, :] <= block[:, None])[None, None]
t = torch.tensor([0.25, 0.75]).repeat_interleave(4)[None].expand(2, 8)  # per block
xt = model.process.corrupt(x0, t, generator=torch.Generator().manual_seed(0)).state.x
state = DiffusionState(
    x=xt, t=t, attention_structure=structure, position_ids=torch.arange(8)[None]
)
log_probs = model.predict(state).log_probs  # the first block does not see the second
```

In tests on small randomly initialised networks on the CPU, for every network that declares the structure, explicit positions `0 .. L - 1` and a structure that allows everything give the output without them bit for bit (both tested in float32 and bfloat16), and under a block-causal structure changing later blocks leaves the outputs of earlier blocks unchanged bit for bit ([Validation](../validation.md#structured-attention-and-positions)). None of this validates the published LLaDA or Dream weights under these inputs: the published weights were not trained with structured masks or explicit position ids, their behaviour and output quality under these inputs have not been validated, and training may be needed for a particular use (`docs/validation.md`).

Attention backends: DDiT and Transformer apply the mask with `torch.nn.functional.scaled_dot_product_attention` as a boolean mask (on CUDA a mask excludes the flash kernel); the LLaDA port as a float32 additive bias, cast and clamped by each layer as its padding bias is; the Dream (without `shift_logits`) and Nemotron-Labs-Diffusion ports need the SDPA or eager attention for a structured mask, which they pass as an additive bias ([Ports of published models](../models/index.md)). One case passes no mask instead: a query of one position (`q = 1`, with or without cached positions) whose structure allows every key in every row of the batch, where the bias would be all zeros, in a configuration without a sliding window or chunked attention. That is the call transformers' own decoding makes for one new position; in the transformers releases tested, 5.24.1 and 5.26.0 compute a one-position query with grouped key and value heads in another arrangement when a mask is given (5.18.0 and 5.19.0 do not), which changes the rounding but not the keys attended. A batch in which any row disallows a key keeps the bias for every row, and so does a configuration with a sliding window (Ministral 3's `sliding_window`, Qwen2's sliding layers), since the backbone given no mask would build its own window mask and hide the keys outside it. Whether a structure leaves the output without one unchanged on CUDA is not tested. The memory of a `[1, 1, L, L]` structure shared by the batch is `L²` bytes; with padding it becomes `[B, 1, L, L]`.

A method that was not designed into the core: `examples/set_diffusion.py` writes set diffusion (Arriola and Kuleshov, 2026, "Set Diffusion: Interpolating Token Orderings Between Autoregression and Diffusion for Fast and Flexible Decoding", arXiv:2607.01775; its trained variant, SW-SetDLM) outside the library with public names only, and changes nothing under `src/`. Its objective, a subclass of `Objective` registered as `set_diffusion`, draws a generation order per row from the paper's position-offset schedule and predicts every token set in one `predict` call on the noisy and the clean copy of the sequence, under a set-causal `attention_structure` that differs per row (`[B, 1, 2L, 2L]`) and with both copies at the positions `0 .. L - 1`; every set is fully masked, so it draws no time and requires only `"attention_structure"` and `"position_ids"`. Its sampler calls the model on the committed tokens in commit order followed by the next set, with per-row, non-contiguous `position_ids`. Its sampler refuses a model whose current objective requires no attention structure (`dlmkit.protocols.requires_structure`), a rule on the objective's declaration, not on how the weights were trained. Because the objective declares the structure, the built-in samplers and the likelihood bound refuse such a model (`check_required_structure`), as they refuse a block-diffusion model.

The example is validated against exact computations on tiny cases (`tests/test_set_diffusion_example.py`: exact conditionals of a small joint distribution, the order distribution's exact probabilities, and the reduction of contiguous left-to-right sets to `BlockDiffusionObjective` at `t = 1`, whose predictions it gives bit for bit for a network that does not read the time, under the linear schedule of `bd3lm_config` (every scored position masked, weight 1) and without context positions; `examples/README.md` states the claim). The example is not a port validated against the publisher's network or weights, which it does not read (`examples/README.md`).
