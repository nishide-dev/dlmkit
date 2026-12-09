# Design notes

These notes are for maintainers and contributors: the places where DLMKit relies on undocumented behaviour of transformers, how transformers treats `model.generate`, how the LLaDA and Dream step functions were written, how the publishers' files compare for the models that share a network and for Nemotron-Labs-Diffusion, how its outputs are checked against recorded reference outputs, and the layout of `dlmkit.evaluation`.

## Dependence on transformers internals

The table lists the places that rely on internal behaviour of transformers that its documentation does not describe, and their workarounds. Each has a test that fails if the workaround is removed (`tests/models/`, `tests/extras/accelerate/`).

| Behaviour | Workaround | Test |
|---|---|---|
| `from_pretrained` calls `__init__` inside `torch.device("meta")`. The component check reads numbers from the schedule (SEDD's total noise) | The components are built and checked inside `torch.device("cpu")` (components hold no weights) | `test_construction_on_the_meta_device_builds_the_components_on_the_cpu` |
| Quantizers (torchao and others) call `get_input_embeddings` of the model they convert | The composed model returns the network's `get_input_embeddings` | `test_input_embeddings_are_the_networks` |
| `post_init` collects `_no_split_modules`, `_keys_to_ignore_on_save` and the like only from the direct children | The network and the representation are direct children | `test_properties_of_the_parts_reach_the_composed_model` |
| A nested `PreTrainedModel` is built in `__init__`, and its `from_pretrained` override is not called | The composed model's `from_pretrained` calls each part's `load_referenced_weights` | `test_a_referenced_encoder_is_read_on_loading_and_not_saved` |
| Loading restores `requires_grad` of the parameters it read | The same `load_referenced_weights` freezes the encoder again | `test_the_encoder_stays_frozen_after_loading` |
| `from_pretrained(..., output_loading_info=True)` returns `(model, info)` | The two overrides always receive the loading information internally (the missing keys decide whether an encoder included in the weights was loaded), and return `(model, info)` only when the caller asks for it | `test_loading_info_is_returned_as_transformers_returns_it` |
| The default `_init_weights` overwrites linear layers and embeddings with `N(0, 0.02^2)`, and an `_init_weights` that does nothing leaves missing weights uninitialised | The rules are written in each module's `reset_parameters`, and `_init_weights` calls it (the functions of `transformers.initialization`, and the `torch.nn.init` functions that transformers replaces while it initialises, skip tensors marked as initialised; a direct in-place write, or an init function imported by name into a user's own module, is not skipped) | `test_fresh_networks_follow_the_initialisation_rule`, `test_weights_missing_from_a_checkpoint_follow_the_rule`, `test_weights_missing_at_loading_follow_the_rule_and_loaded_ones_are_kept` and `test_how_a_reset_rule_writes_decides_whether_a_loaded_weight_is_kept`, `test_a_parent_rule_writes_a_missing_child_weight_only_when_it_is_called`, `test_the_rule_of_a_module_without_parameters_of_its_own_is_not_called`, `test_a_module_with_only_a_non_persistent_buffer_has_its_rule_called` (user networks) |
| transformers 5.26 refuses to save a model configuration that has `max_length` | ELF's bound is `max_position_embeddings` | `test_elf_bound_has_a_name_transformers_saves` |
| A model read with `from_pretrained(..., key_mapping=...)` applies the renaming in reverse under the default of `save_pretrained` (`save_original_format=True`), and saves with the checkpoint's names. Reading that back without the renaming initialises the weights randomly as missing, with only a warning | The composed model and the port networks make False the default of `save_original_format` (`dlmkit.models._saving.OwnNamesOnSave`). Passing it explicitly restores transformers' behaviour | `test_a_saved_port_holds_dlmkit_names_and_reads_back_bitwise`, `test_a_network_loaded_with_the_mapping_saves_its_own_names` |
| transformers' attention mask is bidirectional when the configuration's `is_causal` is False | Dream's configuration has `is_causal = False` | `test_attention_is_bidirectional`, `test_the_dream_check_detects_causal_attention` |
| `from_pretrained` builds the model on the meta device and does not initialise non-persistent buffers. The RoPE buffers of transformers' own models are initialised by the nested `PreTrainedModel`'s `_init_weights` | LLaDA's RoPE table is not a buffer; it is built on the CPU at first use. Dream's `Qwen2Model` stays a nested `PreTrainedModel` | `test_a_saved_port_holds_dlmkit_names_and_reads_back_bitwise` (the logits after loading match bit for bit) |
| A 4-dimensional attention mask is passed to the attention function as it is | The Dream port passes batches with padding the same 4-dimensional bool mask as the publisher's generation. The Nemotron-Labs-Diffusion port, and the Dream port without `shift_logits`, turn a structured mask from the caller into an additive bias (0 where attention is allowed, the minimum of the activation dtype elsewhere) before passing it, because eager attention only adds a 4-dimensional mask to the scores, so passing a bool mask would not exclude the forbidden keys. With attention implementations other than SDPA and eager, a structured mask is rejected with `ValueError` | `test_padded_positions_do_not_reach_the_valid_ones`, `test_a_structured_mask_is_applied_as_given`, `test_a_forbidden_key_does_not_reach_its_query`, `test_dream_under_eager_attention_agrees_with_sdpa_through_predict`, the tests marked `published_ports` |
| With no mask, SDPA attention reads the forward argument `is_causal`, not the attention layer's attribute `is_causal` (always True in Ministral3). `merge_with_config_defaults` fills that argument from the configuration's `is_causal` | Nemotron-Labs-Diffusion's configuration has `is_causal = False`. To run the same weights with causal attention, they are read with transformers' `Ministral3ForCausalLM` (whose configuration has no `is_causal`, so it is causal by default) | `test_attention_is_bidirectional`, `test_the_same_weights_run_causally_with_transformers_causal_class` |
| `Trainer` passes `num_items_in_batch` to a `forward` that accepts `**kwargs`, on batches with labels (the composed model's extra keywords are state fields for prediction, and are rejected in training) | `accepts_loss_kwargs = False` (an attribute `Trainer` reads). The loss is per target token of the batch, so `Trainer` adjusts the scale for gradient accumulation | `test_prompt_completion_fine_tuning` (`tests/extras/accelerate/`) |
| When loading with `device_map`, accelerate attaches hooks to every child module, and a hook moves the module's inputs to its device. Weightless components receive the model itself as an input, and a partly offloaded model cannot be moved | The composed model's `from_pretrained` removes the hooks of the components that hold neither parameters nor buffers (at any depth) (`process`, `parameterization`, `objective`; every built-in one is such). A user component that holds tensors keeps the hook that places its tensors (such an objective does not run while part of the model is offloaded) | `test_offloading_to_the_cpu_and_the_disk_keeps_the_outputs` |
| When the shared embedding of a referenced encoder is missing from the file, loading records a "broken checkpoint" | When the encoder is referenced, the representation's table of shared tensors is emptied, and `load_encoder` restores the sharing | `test_a_referenced_encoder_is_read_on_loading_and_not_saved` |
| `from_pretrained` reads a directory or repository with an `adapter_config.json` as a PEFT adapter (`transformers.utils.peft_utils.find_adapter_config_file`, only when peft is installed) and loads its base model | The composed model's `from_pretrained` asks the same function first and leaves an adapter to transformers unchanged | `test_an_adapter_directory_is_left_to_transformers`, `test_a_preset_for_an_adapter_directory_is_refused` |

These were checked with transformers 5.18.0 (torch 2.7.0) and 5.26.0 (torch 2.15.0); the tests of the ports' small models also pass on both.

Keeping the network a standalone `PreTrainedModel` is also the fallback for when the composed form becomes untenable: one can move to a form that saves only the network and holds the components separately.

## `model.generate` and transformers

These notes concern [`model.generate`](samplers.md#modelgenerate).

`dlmkit.samplers` is imported inside `generate`, so that the model module has no import-time dependency on the samplers (the samplers depend on the model's parts, the processes and parameterizations). This is about the module structure only: `dlmkit.models` loads the samplers anyway, since the presets build their default samplers.

How transformers treats the method (checked on the locked transformers 5.26.0 and in the source of the lower bound 5.18.0): `PreTrainedModel` defines no `generate` and no longer inherits `GenerationMixin`, and `PreTrainedModel.can_generate()` looks only at `GenerationMixin` among the bases and at `prepare_inputs_for_generation`, not at `generate`. So the model stays non-generative for transformers: `can_generate()` is False, no warning is logged, the model has no `generation_config`, and `save_pretrained` still writes only `config.json` and `model.safetensors`. The one place found (in both versions) that looks for the name is `Trainer` with FSDP, which registers `model.generate` as an FSDP forward method (so that the sharded parameters are gathered when it is called); it has no other effect.

## How the LLaDA and Dream step functions were written

This concerns the samplers of [Generation](../models/llada-and-dream.md#generation).

**How they were written.** The step functions (`dlmkit.functional.remasking`) were implemented in DLMKit's own way after reading the routines, writing out their behaviour, and writing that specification (what is computed, and the tie and edge rules that decide the tokens) in each function's docstring. For example, the nucleus filtering maps a keep-mask, built in DLMKit's own form from the sorted cumulative probabilities, back with the inverse permutation, and the selection of positions is expressed with masks of the writable positions and torch functions. Only the numerical operations that decide the output's bits, and their order, were made the same as the routines' (softmax in the logits' dtype, the float64 Gumbel formula, the order of temperature, top-p, top-k and softmax, how the cumulative sum is taken, per-row `topk`, the normalisation and validation of `Categorical`, the order of the random draws), and comments say so at those places.

## Published models that share a network: the file comparison

LLaDA 1.5 and DiffuCoder use the network of an existing port as it is ([Published models that share a network](../models/index.md#published-models-that-share-a-network)). The following was checked on 4 December 2026, at the fixed revision of each repository, with the Hub API (the git blob id of each file) and a comparison of the downloaded files.

| Published model | Network code | `config.json` | Generation routine | Tokenizer |
|---|---|---|---|---|
| `GSAI-ML/LLaDA-1.5` | `modeling_llada.py` is the same blob as LLaDA-8B-Instruct's. `configuration_llada.py` differs only in the final newline | The same blob as Instruct's | Not in the repository. The model card says to use LLaDA-8B-Instruct's `generate.py` (GitHub's `ML-GSAI/LLaDA-1.5` has only a README and images) | `tokenizer_config.json` and `special_tokens_map.json` are the same blobs as Instruct's. `tokenizer.json` has the same content as JSON (only 1 byte of formatting differs) |
| `apple/DiffuCoder-7B-Base`, `-Instruct`, `-cpGRPO` | `modeling_dream.py` and `configuration_dream.py` are the same blobs as Dream's | Differs from Dream-v0-Instruct-7B only in fields the conversion ignores (no `_name_or_path`, `transformers_version`, `torch_dtype: float16` for Base, `use_cache: false` for Instruct) | `generation_utils.py` differs from Dream's in three places (below) | The same `DreamTokenizer` as Dream (readable with `Qwen2Tokenizer`). The template moved to `chat_template.jinja`, and its content is the same as Dream's template. Instruct and cpGRPO add the padding token `<|dlm_pad|>` (151667), and made `<|im_end|>` a special token |

DiffuCoder's `generation_utils.py` differs from Dream's in three places:

- `DreamGenerationConfig.validate` takes an argument `strict` (to follow the calling convention of newer transformers; it does not change generation);
- one blank line;
- `_sample` fixes the end of the time grid at `1e-12` without reading `eps` from the configuration. This changes the probability of revealing (`"origin"`) and the number revealed (the confidence algorithms) at every step.

## Nemotron-Labs-Diffusion: network correspondence

The port of [Nemotron-Labs-Diffusion (network only)](../models/nemotron-labs-diffusion.md) against the publisher's network. The differences, and why each of them does not affect the numbers:

| Item | Publisher | Port (the core `Ministral3Model`) |
|---|---|---|
| Names | `encoder.*`, `diffusion_head.weight` | `model.*`, `lm_head.weight` (the two regular expressions of `NEMOTRON_DIFFUSION_KEY_MAPPING`; the inner names are the same) |
| Attention in the diffusion mode | Passes `attn_mask=None, is_causal=False` to SDPA | Without a mask, transformers' bidirectional mask is `None`, and SDPA's `is_causal` comes from the configuration's `is_causal` (False) (the table in [Dependence on transformers internals](#dependence-on-transformers-internals)). The call is the same |
| Attention in the AR mode | transformers' causal mask (`None` without padding, with SDPA's `is_causal=True`) | The same as the default of the core `Ministral3ForCausalLM` |
| RoPE (YaRN) | transformers' `ROPE_INIT_FUNCTIONS["yarn"]`. sin/cos come from a matrix product of `inv_freq` and the positions (inner dimension 1) | The same table (with transformers 5.0.0 and 5.26.0, `inv_freq` was checked to have the same values for the six published configurations). sin/cos come from an elementwise product, which gives the same values as a matrix product with inner dimension 1 (checked by the agreement) |
| Query scaling (Llama 4) | Computed from `cache_position` | Computed from `position_ids`. Below position 16384 both only multiply by 1. Agreement on longer inputs is not verified |
| Padding | The diffusion mode discards `attention_mask` | Padding keys are masked, and positions are counted from the first valid token of each row (the same idea as Dream). The publisher has no counterpart, and there is no reference |

## Agreement with the recorded reference outputs

Status: agreement checked for the networks, the representations and the composed models (since 0.1.0). Agreement checked for the samplers too (since 0.1.0). Agreement checked for the evaluation metrics, the scorer, the comparison rules and the packing rules too (since 0.1.0; [Evaluation](evaluation/index.md)). The ports of published models and agreement with the publishers' networks are in [Ports of published models](../models/index.md) and the model pages under it (["Agreement with the publishers' networks"](../models/llada-and-dream.md#agreement-with-the-publishers-networks) for LLaDA and Dream)

For MDLM, SEDD, uniform diffusion, Gaussian embedding diffusion and ELF, [recorded reference outputs](../validation.md#agreement-with-recorded-reference-outputs) (network outputs, predictions and losses for fixed inputs, and samples under fixed generators) are stored with hashes as test data (`tests/golden/`). A CPU test checks that DLMKit's implementation matches them bit for bit. Where they do not match, the reason is investigated and recorded. The criteria for agreement and a summary of what was checked are in `docs/validation.md`, and the contents of the goldens in `tests/golden/README.md`.

- For 0.1.0, for all 12 configurations of small models, the networks' raw outputs, the predictions, the representations, and the losses and metrics matched bit for bit. For the four published weights (mdlm-owt, sedd-small, sedd-noeos-owt, ELF-B), the network outputs and the predictions also matched bit for bit.
- For every sampler recorded on the 12 configurations of small models (41 combinations), the tokens, the NFE, the call times, the final states of continuous methods and the generator afterwards matched bit for bit in both the loop form and the step form. The 41 combinations the reference rejected were rejected at the start of sampling.
- Short samples from the published weights also matched bit for bit locally.

## Layout of `dlmkit.evaluation`

The layout of `dlmkit.evaluation` ([Evaluation](evaluation/index.md)) is as follows.

- Directly under the package: the running machinery (the task type and registry `_tasks.py`, the runner `_runner.py`, `_records.py`, which turns records into JSON values, and the sweep `_sweep.py`), and the comparison rules (`_comparison.py`, and `_student_t.py`, the quantiles of the t distribution, which only it uses).
- `tasks/`: the built-in tasks, one per file (`sudoku.py`, `sudoku_4x4.py`, `countdown.py`, `humaneval.py`, `unconditional.py`, `masked_likelihood.py`, `discrete_time_likelihood.py`, `score_entropy_likelihood.py`, `held_out_loss.py`). The common base of the two tasks solved from prompts (`prompted.py`) is also here, because it depends on the task type, only tasks use it, and the running machinery does not know it.
- `metrics/`: metrics and scorers (`perplexity.py`, `entropy.py`, `words.py`, the likelihood bounds `likelihood.py` (continuous time, masked diffusion) `discrete_time.py` (the chain of `InterpolatingAncestralSampler`) and `score_entropy.py` (the continuous-time chain of a score), the scorer pins `pins.py`, loading `scorer.py`, text scoring `scoring.py`).

The direction of dependence is `tasks/` → `metrics/` and the machinery, and within the machinery `_sweep.py` → `_runner.py` → `_tasks.py` → `_records.py`; `metrics/` imports neither the tasks nor the machinery. The `__init__.py` of `tasks/` and of `metrics/` imports nothing. When the registered name of a built-in task is first looked up (`task_class`, `make_task`), or its class or function is first accessed from `dlmkit.evaluation`, only that task's module is imported and the task is registered (the modules of the other tasks are not imported).

To add a third kind of task ([Tasks](evaluation/index.md#tasks)), put a base class derived from `Task` (with its own `kind` and the abstract methods that kind implements) in `src/dlmkit/evaluation/_tasks.py`, and add one branch for that kind to `evaluate`. Widen the registry (`register_task`) to accept that base class too. The contracts of the two existing kinds do not change.
