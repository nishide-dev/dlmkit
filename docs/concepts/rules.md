# Dtypes and dependencies

This page states two sets of rules: where dtypes change between components and networks, and what DLMKit depends on and when its optional libraries are imported. It is for authors of components and networks, and for readers who run models in reduced precision or install DLMKit with extras.

## Dtypes

Components hold no constants that assume float32. The dtype boundaries between components and networks:

- Components compute in float32 or wider. What is passed to modules that hold weights (networks, and the representation's `decode_logits` and `unembed_logits`) is cast to bf16 or fp16 when the clean state is in that dtype. In float32 and float64 states nothing is cast, and the values agree bit for bit with the [recorded reference outputs](../validation.md#agreement-with-recorded-reference-outputs).
- The Gaussian process computes the product with its coefficients (obtained from the float32 times the time distribution produces) with the usual type promotion. Only when the clean state is bf16 or fp16 is the result cast to that dtype, once (the noise is drawn in the clean state's dtype). A float32 state multiplied by float64 coefficients gives float64.
- A network computes in the dtype of its own parameters; autocast is not needed. A continuous input state is cast to the parameters' dtype before it is read, and time features, DDiT's norms and RoPE rotations are computed in float32 and cast back to the parameters' dtype.

ELF's input projection, prefix positions (time and guidance embeddings) and two heads are computed with autocast disabled, and their results are made float32 (the places the reference computation keeps in float32). Layers are always called as modules (never bypassed with `F.linear` or by reading the weights directly), so hooks fire, and they take effect when PEFT adapters or offloading mechanisms wrap a layer. Therefore, with bf16 parameters these products are also computed in bf16, and their results are made float32. The representation's embedding and ELF's unembedding are also called as modules (when the whole table is needed, as for the rounding logits, the embedding is called with the ids of all tokens). With float32 parameters, the computation agrees bit for bit with the recorded reference outputs.

The effect that computing ELF's projections and heads in bf16 with bf16 parameters has on the tokens the unembedding selects was measured on the decoding path (`decode=True` at time 0; the clean `x_0`, and inputs shaped like the objective's decoding rows) (`experiments/elf_bf16_unembedding.py`; the record is [the file as of v0.1.2](https://github.com/nishide-dev/dlmkit/blob/v0.1.2/docs/results/elf-bf16-unembedding.json)). The share of positions where each model chose the same token as the float32 model:

| Model | ELF-B (published weights, 4 sentences, 115 positions) | Small random ELF (256 positions) |
|---|---|---|
| All bf16 (DLMKit's computation) | 99.1% (both inputs) | 98.4% (both inputs) |
| bf16 with only the projection, the prefix positions and the heads kept in float32 (the reference computation) | 98.3% and 97.4% | 98.8% and 99.2% |

Within this measurement, computing the projections and heads in bf16 showed no difference beyond the 1–3% disagreement caused by bf16 itself.

For the DDiT, Transformer and ELF networks, and for the composed MDLM, SEDD (absorbing and uniform), Gaussian embedding and ELF models, the forward pass with bf16 parameters and one training step without autocast (finite loss and gradients) are checked on the CPU.

- The normalisation of probabilities and scores, and the losses, are computed in float32.
  - `SUBSParameterization`, `SoftmaxParameterization` and `LogScoreParameterization` cast the output to float32 before computing (even under autocast). `VelocityParameterization` evaluates the schedule's values in float64, casts them to float32 and computes `x_0` in float32. `X0Parameterization` passes the output on in its own dtype.
  - The Gaussian objective computes the squared error in float32, and passes the float32 `x_0` of `VelocityParameterization` to the representation's `decode_logits` in the clean state's dtype. The rounding cross-entropy is computed in float32 when the logits have lower precision than float32 (float64 logits stay float64).
  - The ELF objective passes values in the encoder's dtype (when it is bf16 or fp16) to the network and to `unembed_logits`, and computes the velocity and the loss in float32 (float32 and float64 states stay in their dtype).
- The places that need the precision of schedule values (D3PM's differences between adjacent times, the velocity's weights, the score's scale) are computed in float64. The devices tested are the CPU and CUDA. Behaviour on devices without float64 is not verified and not promised.

The functions and components were checked to agree bit for bit, in values and gradients, with the implementation the [recorded reference outputs](../validation.md#agreement-with-recorded-reference-outputs) come from, on the same inputs on the CPU (the comparison scripts are not in the repository; the main formulas are guarded by the recorded-value tests).

## Dependency rules

Status: implemented (within the scope of `import dlmkit`)

- One distribution (`dlmkit`), with one version.
- The required dependencies are torch, transformers, safetensors and huggingface_hub.
- Optional dependencies are declared as extras: `accelerate`, `lightning`, `diffusers`, `peft`, `datasets`, `lm-eval`. An optional library is imported only when it is used, with `dlmkit._optional.import_optional`. If it is missing, an `ImportError` names the extra to install.
- `accelerate` is needed by transformers' `Trainer` and by loading with `device_map` (DLMKit itself imports it only to remove hooks from the components of a model loaded with `device_map`). The lower bound 1.3.0 is the first version that accepts the `unwrap_model(keep_torch_compile=...)` that the `Trainer` of transformers 5.18.0 calls (transformers itself declares 1.1.0).
- `lm-eval` installs only `lm-eval` (lm-evaluation-harness), for the exit of [The lm-evaluation-harness exit (extra `lm-eval`)](integrations.md#the-lm-evaluation-harness-exit-extra-lm-eval). The extra's name in DLMKit 0.1.0, `eval`, is kept as an alias that only installs `lm-eval` (`dlmkit._optional.EXTRA_ALIASES`); it was renamed because its content is only the harness, and `dlmkit.evaluation` needs no extra. The pinned scorer ([Scorer](evaluation/index.md#scorer)) needs no extra either and runs with the required dependencies alone: transformers' `GPT2LMHeadModel`, safetensors, huggingface_hub, and tokenizers, which transformers installs as a required dependency (to read `tokenizer.json`).
- The modules that load an optional library at import time (`dlmkit.training._lightning`, `dlmkit.integrations.diffusers._scheduler`, `dlmkit.integrations.lm_eval._harness`) are listed in `dlmkit._optional.MODULES_WITH_EXTRAS`, and the package imports them when a name is used.
- `import dlmkit` imports none of torch, transformers and the optional libraries; subpackages are imported on first attribute access. Importing transformers' model classes takes several seconds, so `import dlmkit` is kept light (`tests/test_import_boundary.py` checks this).
- Registering types with `AutoConfig` / `AutoModel` happens when the subpackage that needs it is imported.
- The mechanisms of the upstream libraries (transformers, huggingface_hub) are used as they are. No checks stricter than upstream's are added.

```python
import dlmkit

# Subpackages are imported on first access; `import dlmkit` alone is cheap.
assert dlmkit.samplers.__name__ == "dlmkit.samplers"
```
