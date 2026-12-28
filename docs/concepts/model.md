# The networks

This page describes how DLMKit calls a network: the common call, what each network declares, initialisation, the prediction and the training loss, and what an objective requires of the model. It is for anyone who writes a network, an objective or a training loop of their own. [Models and methods](methods.md) describes how a network and a diffusion method are put together, and the pages under [Models](../models/index.md) each published family.

Status: implemented (the call was first released in 0.1.0; later additions are noted where they are described)

## Calling a network

Each network is a `PreTrainedModel` that can be used on its own, read back with `from_pretrained` of its own class; `import dlmkit.models` registers the classes of the published families in `AutoConfig` / `AutoModel` ([which ones](methods.md#registration-with-transformers-auto-classes); `auto_map` and `trust_remote_code` are not used). All are called the same way, but for one exception in the positional arguments (below the signature). `DiffusionGemmaForBlockDiffusion` extends transformers' class of the same name and is not registered.

```text
network(input_ids=None, timestep=None, attention_mask=None, *, latents=None, ...) -> DiffusionModelOutput
```

**The exception: `DiffusionGemmaForBlockDiffusion`.** Its positional arguments are those of transformers' `forward`, so the second one is `attention_mask`, and `timestep` is taken by keyword only: `network(input_ids, timestep=..., attention_mask=...)`. Without `timestep=` the call is transformers' own, and a time given in the second place is read as a mask ([DiffusionGemma](../models/diffusiongemma.md#the-class)). Passing `timestep` and `attention_mask` by keyword works for every network.

- Pass exactly one of `input_ids` (tokens `[B, L]`) and `latents` (continuous states `[B, L, D]`): the one the network reads. Passing the other raises `ValueError`.
- `timestep`: `[B]`. The network's time input (`t`, or the total noise, as the method's `time_input` says). A network that declares `positionwise_time` also takes `[B, L]`.
- `attention_mask`: `[B, L]`, True (or 1) at valid positions. Integer masks in the transformers convention are also read.
  - A network that declares `attention_structure` also takes a structured `[B, 1, L, L]` mask (True or 1 where the query may attend to the key), applied as given. Every query must allow at least one key (in a direct call, the output of a row that allows none is unspecified and not refused; [Attention structure, position ids and a time per position](attention-structure.md)).
  - For DDiT, Transformer, Nemotron-Labs-Diffusion, DiffusionGemma and FLUNG, other shapes and values raise `ValueError`.
  - LLaDA and Dream convert a 2-dimensional mask to booleans without checking its shape or values; a mask with another number of dimensions is checked as a structured one (other shapes and values raise `ValueError`).
- `position_ids` (keyword, networks that declare `position_ids`): `[B, L]` or `[1, L]` integers, the positions to encode.
- `cache` (keyword, networks that declare `prefix_cache`; since 0.2.9): a transformers `DynamicCache` holding the keys and values of `p` earlier positions in every attention layer. Each layer appends those of the `L` positions given and attends to all `p + L`; `attention_mask` is then `[B, p + L]` or `[B, 1, L, p + L]`, and the positions default to `p .. p + L − 1`. The cache keeps what was appended; `predict` cuts it back ([The cache of a clean prefix](attention-structure.md#the-cache-of-a-clean-prefix)).
- `self_condition` (keyword, networks that declare `self_condition`; since 0.3.0): the previous estimate of the clean data, one entry per position, `[B, L, ...]`; its trailing shape and meaning are the network's (ELF, and DDiT and Transformer with `self_condition=True`: the previous clean state, `[B, L, D]`). The network uses its own "none" (ELF, DDiT and Transformer: zeros) when it is omitted. DiffusionGemma reads logits `[B, L, V]` and marks a canvas position without an estimate by all `-inf` ([DiffusionGemma](../models/diffusiongemma.md)).
- `target_time` (keyword, networks that declare `target_time`): the target time of a network that takes two times (a flow map, which jumps from `timestep` to it), in the forms of `timestep` (a single time, `[B]`, or `[B, L]`). It has a meaning only at the positions whose time is positive, and nothing the network computes depends on it at the positions of time 0 ([The target time](attention-structure.md#the-target-time)).
- `clean_tokens` (keyword, networks that declare `clean_tokens`): the token ids of the clean positions, `[B, L]` integers in the dtype the state holds them in. It has a meaning only at the positions whose time is 0, and nothing the network computes depends on it at the positions of positive time, whatever id stands there ([The clean tokens and the log-SNR](attention-structure.md#the-clean-tokens-and-the-log-snr)).
- `log_snr` (keyword, networks that declare `log_snr`): the noise level as the log signal-to-noise ratio, in the forms of `timestep` (a single value, `[B]`, or `[B, L]`) and in the dtype the state holds it in (a float64 value stays float64). It has a meaning only at the positions whose time is positive, and nothing the network computes depends on it at the positions of time 0 (the same page).
- Inputs specific to a network are passed after these, by keyword (ELF: `guidance_scale`, `decode`).
- The return value is a `DiffusionModelOutput`, whose `logits` is the raw output: logits over the vocabulary `[B, L, V]` for networks that read tokens, and for networks that read continuous states either `[B, L, D]` or, for DDiT and Transformer with `output="logits"` and for FLUNG, logits `[B, L, V]`. The parameterization gives it its meaning.

| Network | `model_type` | Reads | Notes |
|---|---|---|---|
| `LLaDAModelLM` | `llada` | Tokens | Does not read the time ([LLaDA](../models/llada-and-dream.md#the-llada-model)) |
| `DreamModel` | `Dream` | Tokens | transformers' `Qwen2Model`, run bidirectionally. Does not read the time. Structures (SDPA and eager attention only), position ids and the cache without `shift_logits` only ([Dream](../models/llada-and-dream.md#the-dream-model)) |
| `NemotronLabsDiffusionModel` | `nemotron_labs_diffusion` | Tokens | transformers' `Ministral3Model`, run bidirectionally, or causally under a causal structure. Does not read the time. Structures with SDPA and eager attention only ([Nemotron-Labs-Diffusion](../models/nemotron-labs-diffusion.md)) |
| `MDLM` | `mdlm` | Tokens | A DDiT that does not read the time ([MDLM and SEDD](../models/mdlm-and-sedd.md)) |
| `BD3LM` | `bd3lm` | Tokens | The same network; with `time_conditioning=True` (the layout of `sedd-noeos-owt`) it reads the time ([BD3-LMs](../models/bd3lm.md)) |
| `SEDD` | `sedd` | Tokens | A DDiT that reads the total noise ([MDLM and SEDD](../models/mdlm-and-sedd.md#sedd)) |
| `UDLM`, `DUO` | `udlm`, `DUO` | Tokens | A DDiT that reads the total noise ([UDLM and Duo](../models/udlm-and-duo.md)) |
| `ELF` | `elf` | Continuous states and the fields of `ELFState` | Also holds the frozen T5 encoder and the unembedding ([ELF](../models/elf.md)) |
| `FlungModel` | `flung` | Continuous states of the width of the network, a self-conditioning input and a target time | Also holds the embedding table; returns logits ([FLUNG](../models/flung.md)) |
| `NemotronLabsSigmaModel` | `nemotron_labs_sigma` | Continuous states, clean tokens, the log-SNR and a self-conditioning estimate | Also holds the embedding table; returns logits ([Nemotron-Labs-Sigma](../models/nemotron-labs-sigma.md)) |
| `EmbeddingDiffusionModel` | `dlmkit_embedding_diffusion` | Continuous states | An embedding table and one of the next two networks ([Diffusion over an embedding table](../models/embedding-diffusion.md)) |
| `DDiTModel` | `dlmkit_ddit` | Tokens given `vocab_size`, continuous states given `embedding_dim`; with continuous states, `output="logits"` returns logits over `vocab_size` instead of states, and `self_condition=True` also reads a previous estimate of the clean state | DLMKit's own: the DiT shape and names of the MDLM and SEDD reference implementations, to build in code. `time_conditioning`. `rotary_frequencies`: the float32 expression of the rotary frequencies, `"negative_power"` (`10000^(-2j / d)`, the default, which the recorded reference outputs use) or `"reciprocal"` (`1 / 10000^(2j / d)`, which the publisher-named classes with a DDiT compute); other values are refused when the configuration is built, and a configuration saved without the field reads the default |
| `TransformerModel` | `dlmkit_transformer` | As `DDiTModel` | DLMKit's own bidirectional Transformer conditioned on time, to build in code |
| `DiffusionGemmaForBlockDiffusion` | transformers' `DiffusionGemmaConfig` | Tokens | A subclass of transformers' class of the same name, whose own call it keeps when no `timestep` is given. Reads the time, and takes one form of state only: a clean prefix read causally, then a canvas ([DiffusionGemma](../models/diffusiongemma.md)) |

### Self-conditioning in DDiT and Transformer

With `self_condition=True` in `DDiTConfig` or `TransformerConfig` (only with `embedding_dim`; with tokens the configuration raises `ValueError`, and a value that is not a bool raises `TypeError`), the network declares the capability `"self_condition"` besides its others and reads `[latents, self_condition]` through `self_condition_proj` (a linear map from `2D` to `D`) before `in_proj`. Its weight starts at `[I | 0]` and its bias at zero, and the layer draws no random numbers, so at initialisation the network is the network without the flag: the same seed gives the same weights for the other layers, and the same output, bit for bit, whatever the self-conditioning input (this is the layout of FLUNG's network, whose self-conditioning is the previous clean-state estimate). Without the keyword the network reads zeros. `forward` applies the projection before it calls `run_ends`, so a subclass that overrides `run_ends` (also with its three-argument form) still reads the self-conditioned state. A network without the flag, or a `self_condition` of another shape than `latents`, raises `ValueError`. The flag adds the two parameters `self_condition_proj.weight` and `self_condition_proj.bias` and changes nothing else; a configuration saved without the field reads False. A checkpoint saved without the flag loads into a configuration with it: the projection's two keys are reported missing and start at `[I | 0]` and zero, and the other weights load unchanged. DDiT without time conditioning declares `"prefix_cache"` too, so a cached `predict` gives it `self_condition[:, p:]` ([The cache of a clean prefix](attention-structure.md#the-cache-of-a-clean-prefix)); the projection acts on each position alone, so a position's input enters only its own hidden state.

### What a network declares

A network exposes, as attributes, the settings that `bind` and the samplers check:

- `reads_tokens`.
- `reads_time`: whether the output depends on `timestep`. False for LLaDA, Dream, Nemotron-Labs-Diffusion and the DDiT networks without time conditioning, True for the others. A caller that passes no time can drive only a network for which it is False.
- `vocab_size` (networks that return logits), `embedding_dim` (networks that read continuous states).
- `token_representation` (a model that holds an embedding table or an encoder): how it is read, which `bind` checks and the bound object gives as `representation`.
- `state_type`, and `state_inputs` (which fields of the state are passed under which keywords).
- `capabilities`: what the call takes beyond this ([Attention structure, position ids and a time per position](attention-structure.md)).
- `cache_layer_types` (networks that declare `prefix_cache`): the transformers cache layer classes `predict` accepts in a `cache` for the network, `(DynamicLayer,)` by default. Only `DiffusionGemmaForBlockDiffusion` declares more (`DynamicSlidingWindowLayer` too), and it checks the order of the layers itself ([The cache of a clean prefix](attention-structure.md#the-cache-of-a-clean-prefix)).

| Capability (`dlmkit.protocols.NETWORK_CAPABILITIES`) | The call takes | Declared by |
|---|---|---|
| `attention_structure` | A structured `[B, 1, L, L]` boolean `attention_mask` | The DDiT networks (`MDLM`, `BD3LM`, `SEDD`, `UDLM`, `DUO`, `DDiTModel`), Transformer, `EmbeddingDiffusionModel`, LLaDA, Dream without `shift_logits`, Nemotron-Labs-Diffusion, DiffusionGemma (one structure only), FLUNG, Nemotron-Labs-Sigma |
| `position_ids` | `position_ids`, `[B, L]` | The same |
| `positionwise_time` | A `timestep` of `[B, L]` | The DDiT networks without time conditioning (`MDLM`, `BD3LM` and `DDiTModel` so configured), LLaDA, Dream, Nemotron-Labs-Diffusion, DiffusionGemma (which requires it), FLUNG, Nemotron-Labs-Sigma |
| `prefix_cache` (since 0.2.9) | `cache`, a `DynamicCache`, with a `[B, 1, q, p + q]` mask; each position computed from itself alone outside the attention | The DDiT networks without time conditioning; LLaDA; Nemotron-Labs-Diffusion, and Dream without `shift_logits`, under the rotary embeddings `"default"` and `"yarn"`; DiffusionGemma under the rotary embeddings `"default"` and `"proportional"` on every layer type, with its own cache, `new_cache()` ([its page](../models/diffusiongemma.md)); FLUNG; Nemotron-Labs-Sigma (its rotary embedding is YaRN) |
| `self_condition` (since 0.3.0) | `self_condition`, `[B, L, ...]`, the state's field of that name; each position's use of it computed from that position's entry alone | ELF (required by `ELFObjective`, `ELFSampler` and `ELFScheduler`); DDiT and Transformer configured with `self_condition=True`; DiffusionGemma; FLUNG; Nemotron-Labs-Sigma |
| `target_time` | `target_time`, the state's field of that name (a single time, one per row or one per position); nothing computed depends on it at the positions of time 0 | FLUNG |
| `clean_tokens` | `clean_tokens`, the state's field of that name (`[B, L]` integers); nothing computed depends on it at the positions of positive time | Nemotron-Labs-Sigma |
| `log_snr` | `log_snr`, the state's field of that name (a single value, one per row or one per position, in its own dtype); nothing computed depends on it at the positions of time 0 | Nemotron-Labs-Sigma |

`EmbeddingDiffusionModel` declares the capabilities of the network inside it.

The base class of the models is `DiffusionPreTrainedModel`: every model in the table of networks above but `DiffusionGemmaForBlockDiffusion`, which extends transformers' class, subclasses it, and so does a model of your own ([New networks](../guides/new-method.md)). Module names such as `attn_qkv` and `attn_out` (the DDiT networks) can be used in PEFT's `target_modules`. `_no_split_modules` are the classes of the blocks.

What the networks declare to transformers:

- Attention implementation. LLaDA, the DDiT networks, Transformer, ELF, `EmbeddingDiffusionModel` and FLUNG compute attention with `torch.nn.functional.scaled_dot_product_attention` in their own code, not through transformers' attention interface. They declare SDPA (`config._attn_implementation` is `"sdpa"`), accept `attn_implementation="sdpa"` or no value, and refuse any other value with `ValueError` when built or loaded. `set_attn_implementation` with another value raises the same `ValueError`, or, for FLUNG, changes nothing; in no case is another implementation recorded. Dream and Nemotron-Labs-Diffusion run transformers' attention interface and accept what their transformers models accept. Nemotron-Labs-Sigma runs transformers' attention interface with one function of its own, registered with transformers as `"dlmkit_nemotron_sigma"`, which is its implementation when none is given; it refuses any other value with `ValueError` when built or loaded and in `set_attn_implementation`. A network written by a user that subclasses `DiffusionPreTrainedModel` declares nothing and keeps transformers' defaults. The implementation is not saved: a model read back after `save_pretrained` has the default again.
- Gradient checkpointing. LLaDA, Dream and Nemotron-Labs-Diffusion have checkpointed layers, turned on by `model.activation_checkpointing_enable()` (which transformers prefers to the deprecated `gradient_checkpointing_enable()`) or by `Trainer` with the training argument enabled. Which classes refuse it, and what a checkpointed network refuses, is in [Known limitations](methods.md#known-limitations).
- Saving. `save_pretrained` is transformers', and writes the network's own parameter names. The exception is a model read with `from_pretrained(..., key_mapping=...)`: by default the tensors that the mapping renamed are saved under their source names, and reading them back needs the same `key_mapping`. Pass `save_original_format=False` to save the network's own names ([Before training: save the converted model once](../guides/from-causal-lm.md#before-training-save-the-converted-model-once)).
- Resizing the vocabulary. LLaDA, Dream and Nemotron-Labs-Diffusion resize as transformers' language models do (`resize_token_embeddings`); then rebuild the method when the mask token moves. The other networks raise `NotImplementedError` and change nothing: build the network from a configuration with the new vocabulary size and load the weights that carry over. A network that returns logits names its output layer with `get_output_embeddings`, so that transformers' quantizers and PEFT's `all-linear` targets treat it as a language model's output layer; the networks that do not resize refuse `set_output_embeddings` too.

### Initialisation

Initialisation follows the rules written in each module's `reset_parameters` (zero for the output heads and the adaLN-Zero regressions, `U(-1/sqrt(H), 1/sqrt(H))` for the token embeddings of the DDiT networks and Transformer, a Xavier uniform distribution and `N(0, 0.02^2)` for ELF). A network's `_init_weights(module)` only calls it, and a network written by a user that subclasses `DiffusionPreTrainedModel` inherits exactly this. `LLaDAModelLM`, `DreamModel` and `NemotronLabsDiffusionModel` also subclass `DiffusionPreTrainedModel`, and set `_init_weights` back to that of their transformers family (`PreTrainedModel._init_weights` for LLaDA; `Qwen2PreTrainedModel` and `Ministral3PreTrainedModel`, which Dream and Nemotron-Labs-Diffusion also subclass, for the other two), so they keep the published models' initialisation. The inherited rule:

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

from dlmkit.models import DiffusionModelOutput, DiffusionPreTrainedModel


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


class Gated(DiffusionPreTrainedModel):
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
        return DiffusionModelOutput(logits=self.head(h))


# Both parameters missing from the weights read: the rule writes them.
weights = Gated(GatedConfig()).state_dict()
del weights["gate"], weights["scale.weight"]
loaded = Gated.from_pretrained(None, config=GatedConfig(), state_dict=weights)
assert not loaded.gate.any() and bool((loaded.scale.weight == 1).all())
```

In the tests, a user network written this way had both kinds of parameter written by its rule when built and, with both missing from a checkpoint, when read with `from_pretrained`, and the weights in the checkpoint were kept (`test_a_network_following_the_transformers_convention_initialises_its_own_parameters`). Registering such a parameter on a small module whose `reset_parameters` writes it also works in the tests; check that the module's rule runs for the loading arrangement you use. `tests/models/test_user_network.py` checks these cases on networks written with the public API only.

transformers checks its own models with two common tests, and `tests/models/test_initialisation.py` applies the same two kinds of comparison, with the attention and feed-forward values of ELF's encoder excluded from the weight comparison as [ELF's page](../models/elf.md#the-frozen-encoder) describes, to DLMKit's networks, its embedding table and the publisher-named models, all with tiny configurations. The same comparisons can be run on a network of your own:

- Weights: with torch reseeded before transformers initialises each module, a model read from an empty state dict (`from_pretrained(None, config=config, state_dict={})`, so that every weight is missing) has no tensor left on the meta device and equals the model built directly. All the built-in models pass, with the weights of the attention and feed-forward layers of ELF's nested T5 encoder (the query, key, value and output projections, the relative attention bias, and the two feed-forward projections) left out of the comparison; the encoder's other values, its shared embedding and layer norms, are compared.
- Buffers: a model built on the meta device, moved with `to_empty(device="cpu")` and initialised with `init_weights()` has the buffers of a model built with transformers' initialisation of each module replaced by a function that does nothing. All the built-in models pass.

These comparisons read an empty state dict only. They do not check a checkpoint that lacks only some weights, in which a module whose direct parameters were all loaded is skipped (above).

### Embedding tables and encoders

A model of continuous diffusion also holds what maps between tokens and the continuous space, and declares it as its `token_representation`: `FlungModel` holds its published table, `ELF` a frozen T5 encoder and an unembedding ([ELF](../models/elf.md)), and `EmbeddingDiffusionModel` an `EmbeddingRepresentation` (`EmbeddingRepresentationConfig`), the learnable embedding of Gaussian embedding diffusion. By default each of its rows is normalised to norm `√D` when read; `row_norm=c` sets another fixed norm, as FLUNG's embedding does, and `unit_norm_init=True` starts the stored rows at norm 1 instead of `N(0, 1)` ([section 6.4 of the continuous mathematics](../continuous-diffusion.md#64-a-fixed-row-norm-and-the-decodability-boundary)).

## Prediction and loss

`method.bind(model)` returns the object that predicts and computes the loss ([Binding](methods.md#binding)). Objectives and samplers do not call the network directly.

- `bound.predict(state)` is the only path from a state to a prediction. With `cache=` (a transformers `DynamicCache`) and optionally `commit_until=` (since 0.2.9), it computes only the positions after those the cache holds, returns their prediction, and keeps the keys and values up to `commit_until`; in exact arithmetic it is the uncached prediction of those positions, under the checks and the caller's contract of [The cache of a clean prefix](attention-structure.md#the-cache-of-a-clean-prefix). It calls the network with the state (`input_ids` or `latents`), the time input, the mask and the fields of `state_inputs`, and applies the parameterization to the network's output. Objectives and samplers do not call the network directly. A state's attention structure, position ids and time per position reach only a network that declares them ([Attention structure, position ids and a time per position](attention-structure.md)). The state's time must be a `torch.Tensor` (a single time, one per row or one per position): a time that is not a tensor, a Python number included, is refused with `TypeError` when the state is built and again by `predict`, before the network is called; pass a Python number `t` as `torch.tensor(t)`.
- `bound(input_ids, attention_mask, labels=..., generator=...)`, which `method.loss(model, batch, generator=...)` calls, computes the training loss and returns the objective's output (a `LossOutput` with `loss` and `metrics`). A keyword that it does not name itself is a model-specific input: it is passed to the objective's `forward`, which must name it as a parameter that can be passed by keyword (the objective's first three positional parameters, `generator` and `target_mask` are filled by the bound object and do not count, nor does `**kwargs`). Any other keyword raises `TypeError` naming the objective, the keyword and the keywords the objective takes. This is how a batch key such as a class label reaches the objective through `DiffusionTrainer` and the Lightning module ([Train a conditional method](../guides/conditioning.md)). `timestep` and `latents` belong to a prediction and are refused with `TypeError`.

Training positions are of three kinds:

| Kind | Positions | Noised | Scored | Clean tokens from |
|---|---|---|---|---|
| Padding | `attention_mask` False | No | No | |
| Context | valid positions whose `labels` is `-100` (transformers' ignore marker) | No (stays clean) | No | `input_ids` |
| Targets | the other valid positions | Yes | Yes | `labels` (`input_ids` if there are none) |

Padding is not attended to; context is attended to.

This is the form of prompt–completion training (put the prompt in `input_ids` and set its labels to `-100`). The context is passed to the objective call as `target_mask` (True at targets). The objective corrupts with the process, then restores the context positions to the clean tokens (random numbers are drawn at every position, so the draws do not depend on `target_mask`), and restricts scoring to the target positions. The loss and the metrics are normalised per target token (the denominator is the number of valid targets; `MDLMObjective` can instead divide per sequence, `normalization="sequence"`, or by the number of masked targets, `normalization="masked"`).

Keeping the context clean is well defined for absorbing diffusion, so `target_mask` is implemented by the absorbing-process objectives `MDLMObjective`, `D3PMObjective` and `ScoreEntropyObjective`. The uniform-diffusion, Gaussian-diffusion and ELF objectives reject a training batch with context with `ValueError` (rather than silently training something else). A batch without `-100` at valid positions does not pass `target_mask`, so its loss is bit for bit that of a call without context positions. A user objective without the `target_mask` argument also works on batches without context.

Training randomness: the objective draws times and noise from the `generator` given; with `None`, from torch's default generator of the device. Dropout always draws from the default generator.

- `DiffusionTrainer` computes the loss without a generator, so `Trainer`'s `seed` (or `transformers.set_seed`) seeds the default generator and the run reproduces. In a distributed run every process is seeded with the same seed, so they draw the same random numbers at the same step.
- To have different random numbers per process, or to use a generator made from `(seed, step, rank)`, pass `generator` explicitly. The Lightning module does so, and for `DiffusionTrainer` there is a callback that seeds the default generator at each step ([Randomness](data-and-training.md#randomness)).
- Neither the model nor the method holds a random state, because the loss would then depend on how many times it had been computed and would not reproduce across saving and resuming.

## What an objective requires of the model

An objective does not know the model's class. What it receives is anything that has just these three (`dlmkit.objectives.DenoisingModel`, a structural Protocol):

- `process`: the forward process.
- `representation`: the representation, or `None`.
- `predict(state)`: the prediction for a state: the parameterization applied to the network's output, which always fills the fields the parameterization lists in `provides`.

The objective declares the capabilities it requires of the representation in `requires_representation`. The ELF objective calls the encoder as `encode(input_ids, attention_mask)`, so it requires `dlmkit.protocols.HasEncodingWithMask` (an `encode` that takes the mask as its second positional argument); a representation that only has `encode(input_ids)` is refused with `IncompatibleComponentsError` when the method is bound.

The capability check verifies not only that the method exists but also that it can be called the way the capability calls it (the number of positional arguments in the declaration and the names of its keyword-only arguments), by binding placeholder values to the method's `inspect.signature` (`bind`). A method that requires an extra mandatory argument (positional or keyword-only) does not satisfy it; a method with extra optional arguments or `*args`, a `functools.partial` and a bound method do. A callable whose signature cannot be read (such as a built-in function) is accepted without the check.

An objective is called as `objective(model, input_ids, attention_mask, generator=...)`: it draws times, corrupts with the process, predicts with `model.predict` and returns the loss (`LossOutput`). A bound method makes this call in its `forward`. Some objectives, like ELF's, predict several times for one loss, so the interface does not receive a single prediction.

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
