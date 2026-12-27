# Dtypes and dependencies

This page states two sets of rules: where dtypes change between components and networks, and what DLMKit depends on and when its optional libraries are imported. It is for authors of components and networks, and for readers who run models in reduced precision or install DLMKit with extras.

## Dtypes

Components hold no constants that assume float32. The dtype boundaries between components and networks:

- Components compute in float32 or wider. What is passed to modules that hold weights (networks, and the representation's `decode_logits` and `unembed_logits`) is cast to bf16 or fp16 when the clean state is in that dtype. In float32 and float64 states nothing is cast, and the values agree bit for bit with the [recorded reference outputs](../validation/reference-outputs.md).
- The Gaussian process computes the product with its coefficients (obtained from the float32 times the time distribution produces) with the usual type promotion. Only when the clean state is bf16 or fp16 is the result cast to that dtype, once (the noise is drawn in the clean state's dtype). A float32 state multiplied by float64 coefficients gives float64.
- A network computes in the dtype of its own parameters; autocast is not needed. A continuous input state is cast to the parameters' dtype before it is read, and time features, DDiT's norms and RoPE rotations are computed in float32 and cast back to the parameters' dtype.

ELF's input projection, prefix positions (time and guidance embeddings) and two heads are computed with autocast disabled, and their results are made float32 (the places the reference computation keeps in float32). Layers are always called as modules (never bypassed with `F.linear` or by reading the weights directly), so hooks fire, and they take effect when PEFT adapters or offloading mechanisms wrap a layer. Therefore, with bf16 parameters these products are also computed in bf16, and their results are made float32. The representation's embedding and ELF's unembedding are also called as modules (when the whole table is needed, as for the rounding logits, the embedding is called with the ids of all tokens). With float32 parameters, the computation agrees bit for bit with the recorded reference outputs.

Within a measurement on the decoding path with ELF-B (115 positions) and a small random ELF (256 positions), computing the projections and heads in bf16 showed no difference beyond the 1–3% disagreement caused by bf16 itself ([Validation](../validation/training.md#elfs-projections-and-heads-in-bfloat16)).

On the CPU, tests check, on small random models, the forward pass of the DDiT, Transformer and ELF networks with bf16 parameters, and the loss and the gradients of one batch without autocast (both finite) of every family bound to its method but DiffusionGemma, FLUNG and Nemotron-Labs-Sigma, whose published settings are for inference only.

- The normalisation of probabilities and scores, and the losses, are computed in float32.
  - `SUBSParameterization`, `SoftmaxParameterization`, `LogScoreParameterization` and `PlugInParameterization` cast the output to float32 before computing (even under autocast). `VelocityParameterization` evaluates the schedule's values in float64, casts them to float32 and computes `x_0` in float32. `X0Parameterization` passes the output on in its own dtype.
  - The Gaussian objective computes the squared error in float32, and passes the float32 `x_0` of `VelocityParameterization` to the representation's `decode_logits` in the clean state's dtype. The rounding cross-entropy is computed in float32 when the logits have lower precision than float32 (float64 logits stay float64).
  - The ELF objective passes values in the encoder's dtype (when it is bf16 or fp16) to the network and to `unembed_logits`, and computes the velocity and the loss in float32 (float32 and float64 states stay in their dtype).
- The places that need the precision of schedule values (D3PM's differences between adjacent times, the velocity's weights, the score's scale, the logarithms of `alpha_t` and `1 - alpha_t` in `PlugInParameterization`'s reweighting) are computed in float64. The devices tested are the CPU and CUDA. Behaviour on devices without float64 is not verified and not promised.

The functions and components were checked to agree bit for bit, in values and gradients, with the implementation the [recorded reference outputs](../validation/reference-outputs.md) come from, on the same inputs on the CPU (the comparison scripts are not in the repository; the main formulas are guarded by the recorded-value tests).

## Dependency rules

Status: implemented (within the scope of `import dlmkit`)

- One distribution (`dlmkit`), with one version.
- The required dependencies are torch, transformers, safetensors, huggingface_hub and PyYAML. PyYAML (6.0.1 or later) reads the settings file of ELF's published checkpoint; transformers and huggingface_hub install it too.
- Optional dependencies are declared as extras: `accelerate`, `lightning`, `diffusers`, `peft`, `datasets`, `lm-eval`, `mauve`. An optional library is imported only when it is used, with `dlmkit._optional.import_optional`. If it is missing, an `ImportError` names the extra to install.
- `accelerate` is needed by transformers' `Trainer` and by loading with `device_map` (DLMKit itself imports it only to remove hooks from the components of a model loaded with `device_map`). The lower bound is 1.15.0 (transformers itself declares 1.1.0): with the earlier releases checked for it (1.7.0, 1.8.0, 1.10.0, 1.13.0 and 1.14.0), layers that share weights and that `device_map` puts on the disk are mixed up, so that a layer receives the weight of another (seen on a tiny DiffusionGemma, whose encoder and decoder share their layers' weights: the calls fail with an error); 1.15.0 and 1.16.0 give the same outputs bit for bit as the model loaded whole, and other releases were not run. With 1.3.0, 1.4.0, 1.5.2 and 1.6.0, `Trainer` resumed in the middle of a later epoch also reads other batches than the uninterrupted run. 1.3.0 is also the first release that accepts the `unwrap_model(keep_torch_compile=...)` that the `Trainer` of transformers 5.24.0 calls.
- `lm-eval` installs only `lm-eval` (lm-evaluation-harness), for the exit of [The lm-evaluation-harness exit (extra `lm-eval`)](integrations.md#the-lm-evaluation-harness-exit-extra-lm-eval). The extra's name in DLMKit 0.1.0, `eval`, is kept as an alias that only installs `lm-eval` (`dlmkit._optional.EXTRA_ALIASES`); it was renamed because its content is only the harness, and `dlmkit.evaluation` needs no extra except for MAUVE. The pinned scorer ([Scorer](evaluation/index.md#scorer)) needs no extra either and runs with the required dependencies alone: transformers' `GPT2LMHeadModel`, safetensors, huggingface_hub, and tokenizers, which transformers installs as a required dependency (to read `tokenizer.json`).
- `mauve` installs only `mauve-text` (licensed GPL-3.0; [Licensing](../licensing.md#optional-dependencies)), which `mauve_score` and `mauve_over_seeds` call on features that DLMKit computes ([MAUVE (extra `mauve`)](evaluation/index.md#mauve-extra-mauve)). Its lower bound 0.4.0 is the current release, the first with the smoothed value, and the one the tests use.
- The modules that load an optional library at import time (`dlmkit.training._lightning`, `dlmkit.training._plain_trainer`, `dlmkit.integrations.diffusers._scheduler`, `dlmkit.integrations.lm_eval._harness`) are listed in `dlmkit._optional.MODULES_WITH_EXTRAS`, and the package imports them when a name is used.
- `import dlmkit` imports none of torch, transformers and the optional libraries; subpackages are imported on first attribute access. Importing transformers' model classes takes several seconds, so `import dlmkit` is kept light (`tests/test_import_boundary.py` checks this).
- Registering types with `AutoConfig` / `AutoModel` happens when the subpackage that needs it is imported.
- The mechanisms of the upstream libraries (transformers, huggingface_hub) are used as they are. No checks stricter than upstream's are added.

```python
import dlmkit

# Subpackages are imported on first access; `import dlmkit` alone is cheap.
assert dlmkit.samplers.__name__ == "dlmkit.samplers"
```
