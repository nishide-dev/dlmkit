# Adding a port

These are the steps for adding the port of a published model, for contributors. A port is a `PreTrainedModel` with the publisher's configuration fields and parameter names, and a pair of functions that return its method and its sampler ([What a port is](index.md#what-a-port-is)).

1. Read the publisher's network code and configuration (whether code may be adapted depends on the policy in `docs/licensing.md`), and write out the layer structure, the numerical precision (normalisation, RoPE, attention mask, compute kernels), the names and the convention for output positions. Record what was read (revision and licence) in the maintainers' records (the policy for this is in `docs/licensing.md`).

2. Write the configuration, a `PreTrainedConfig` with the publisher's `model_type` and field names, in the model's subpackage of `dlmkit/models/`. Sort every field of the published `config.json` into three groups: read; refused with `ValueError` unless at the value the network implements; ignored because it does not concern the network. Refuse a field that is in none of them. A numerical convention that DLMKit lets the user choose is a field of its own (`exact_attention_kernel` of LLaDA).

3. Write the network. If a core transformers class gives the same numbers, use it (Dream). If not, write a small network, using core components as far as they fit (LLaDA). Name the modules as in the published checkpoint, so that the file is read and written without a renaming. Give it the network call ([Calling a network](../concepts/model.md#calling-a-network)). Like every network, it subclasses `DiffusionNetwork`, which gives the call's defaults and makes `save_pretrained` write its own names. The port declares its `config_class` and only the contract attributes that differ from the defaults (such as `reads_time = False` and `capabilities`), and sets `_init_weights` to its family's, to keep the published model's initialisation:

   - a network written from transformers' components, whose attention calls `torch.nn.functional.scaled_dot_product_attention` itself, takes `SDPAAttention` before `DiffusionNetwork` in its bases, which declares that and refuses other implementations, and `_init_weights = PreTrainedModel._init_weights` (`LLaDAModelLM`);
   - a network built on a transformers family has `DiffusionNetwork` before the family's class in its bases, and the family's `_init_weights` (`DreamModel`, with `Qwen2PreTrainedModel`). The family's other class attributes, such as `base_model_prefix` and `_no_split_modules`, come from the family.

   Check which `_init_weights` the family defines (another family may define a specialised rule), and test the initialisation numerically: build the port and the family's model under the same seed and compare the weights, or, when no family model has the same modules in the same order, compare the weights with the family's rule (`tests/models/test_initialisation.py`). Leave to transformers what it already provides (`main_input_name`, and `get_input_embeddings` and `get_output_embeddings` for the names `model.embed_tokens` and `lm_head`); under other names, write these methods.

   A model that also holds an embedding table or an encoder that its method needs declares it as `token_representation` ([What a network declares](../concepts/model.md#what-a-network-declares)).

4. Add the configuration and the model to `_MODELS` in `dlmkit/models/__init__.py`, which registers them with `AutoConfig` and `AutoModel`, and to `__all__`. A family whose published `config.json` is another family's (DiffuCoder and Dream) needs no new class.

5. Add the method and the sampler to `dlmkit/methods/presets.py`, as functions that return the components and look at no model. A value that the checkpoint holds for its method (a block length, a range of training times) stays readable on the model, and is an argument of the function that the caller passes. Add both to the tables of [the presets](../concepts/methods.md#the-presets), which a test compares with the code, and a row for the family to [the families](../concepts/methods.md#the-families).

6. Add tests on a small file in the publisher's layout: `AutoModel` gives the class, the loading reports nothing missing, unexpected or mismatched, a save has the same names and values and reads back, and the refused options are refused.

7. Pin each checkpoint at a full commit in `tests/models/published_checkpoints.json`, with its class, method and sampler, and in the table of [known checkpoints](loading.md#known-checkpoints), which a test compares with that file. Give the licence of the weights in [Licensing](../licensing.md#weights-dlmkit-can-load).

8. Make the references of the publisher's logits with `generate_references.py` (in the publisher's pinned environment, offline, without credentials), and add tests marked `published_ports` and CI tests on small random configurations. Say in [the validation pages](../validation/models-and-methods.md#the-published-weights) what was compared, and with which files.

9. Read the publisher's generation routine and check whether an existing sampler gives the same tokens. If not, make the step formula a pure function in `dlmkit.functional`, and write a sampler with a loop form and, when the number of calls does not depend on the data, a step form. Record the tokens the routine produced with `generate_generation_references.py`, and make the agreement a test. Give the sampler function the routine's defaults.

A published file that transformers cannot read as it is (no `config.json`, a pickled file, other shapes) is converted once instead: `convert_checkpoint` checks every tensor and setting and returns the model, whose save is then read with `from_pretrained` ([Loading published weights that need conversion](loading.md#loading-published-weights-that-need-conversion)).
