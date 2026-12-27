# FLUNG 8B

This page covers reading the published FLUNG 8B weights (`black-forest-labs/flung-8b`; Abdessaied et al., 2026), generating with the publisher's generation routine, the licence of the weights, and the limits of the port.

Status: implemented (unreleased): the network `FLUNGModel`, the inference-only preset `flung_8b_config`, the published format `flung` and the sampler `FLUNGBlockSampler`. The network and the sampler were compared with the publisher's code on small configurations with DLMKit's seeded weights on the CPU ([The FLUNG 8B network](../concepts/model.md#calling-a-network), [FLUNG 8B](../concepts/samplers.md#flung-8b)). The known checkpoint `flung-8b` is output-validated: on the published weights in bfloat16 on one GPU, a registered comparison with the publisher's code passed, bit for bit in every registered network call and generation run ([FLUNG 8B against the publisher's code on the published weights](../validation/published-ports.md#flung-8b-against-the-publishers-code-on-the-published-weights)).

FLUNG is continuous diffusion over the rows of a learned embedding: a state of width 3584 is denoised along a straight path from Gaussian noise to the clean state, and a flow map jumps from a time to a target time. The published model is distilled for generation in 64 or 32 steps per block of 128 tokens. The publisher's code, under a non-commercial licence, is neither run nor contained by DLMKit; the network is written from a description of the computation ([Licensing](../licensing.md#reference-implementations)).

## The model

`FlungConfig` (`model_type` `"flung"`) and `FlungModel`, in `dlmkit.models`, read a file in the layout of the published FLUNG 8B checkpoint as it is. The method is `flung_8b_method()` and the sampler `flung_8b_sampler()`, the publisher's generation routine. [The guide](../guides/train-and-sample.md#14-flung-8b) has an example.

- **Inference only.** `flung_8b_method()` refuses the loss with `ValueError` before anything is computed. The publisher's distillation and reinforcement learning are not implemented. The configuration accepts `gradient_checkpointing: true`, as the published format allows, and ignores it.
- **The embedding table.** The network reads a continuous state, whose clean values are rows of a table that the model also holds (`embed_table`). A method holds no representation, so the model declares how its table is read, in the property `token_representation`, and `BoundMethod.representation` returns that declaration: a view of the table with the rows rescaled to the published norm 1.2, not a copy. `FLUNGBlockSampler` reads the table there, and refuses a model without the declaration. An objective that needs a representation is checked against this declaration when the method is bound: `GaussianCrossEntropyObjective` is refused, because the declaration does not round (it has no `decode_logits`).
- **The velocity head.** The published layout's `flow_velocity_head.{weight, bias}` are not part of the model. Loading ignores the two without looking at their values, and a save has neither.
- **LoRA.** Adapters on the linear layers work for inference. An adapter on `embed_table` itself is refused by the sampler with `IncompatibleComponentsError`.

## Loading

`DiffusionLanguageModel.from_pretrained` reads the checkpoint at its pinned revision with the preset `flung_8b_config` ([Known checkpoints](loading.md#known-checkpoints)). The weights are saved in bf16 (16.8 GiB) and the publisher's routine runs them in bf16 under the bf16 autocast on CUDA; `dtype=torch.bfloat16` reads them as saved.

- The network's tensors are renamed into `FLUNGModel`, and the embedding table (`embed_table.weight`) into the representation (`representation.embedding.weight`, rows of norm 1.2 when used).
- The velocity head (`flow_velocity_head.*`) is not loaded: the publisher's routine computes it but uses its output only in an update that its fixed time grid never reaches. transformers' load report lists its two tensors as `UNEXPECTED` when the checkpoint is read; that is expected. They are the format's `ignored_keys`, which DLMKit removes from the loading information after transformers has reported it, and any other unexpected, missing or misshapen tensor makes `from_pretrained` raise `ValueError`. The BD3-LM checkpoints' ignored tensors are reported in the same way.
- `config.json` is converted field by field; fixed generation settings (`sampler_fixed`) and default generation settings (`generation_defaults`) other than the published ones are refused. The repository's `generation_config.json` is not read: the defaults of `FLUNGBlockSampler` are its values (64 steps, an early stop after 4 unchanged steps, temperature 0.3, top-p 0.9, 2048 new tokens), and the seed is the caller's generator.
- The preset is for inference only. Computing the loss with it raises `ValueError` (the published weights are distilled and trained with reinforcement learning, and the objective's states carry no target time).

## Generation with the publisher's chat formatting

The tokenizer is transformers' `Qwen2Tokenizer` (the format's `tokenizer_class`), read from the same revision. The publisher's chat formatting is the tokenizer's chat template with the generation prompt, with any empty thinking block (`<think>\n\n</think>\n\n`) removed; for a conversation that ends with a user message, the template adds none, so `apply_chat_template` gives the publisher's prompt. The reply ends with `<|im_end|>` (151645), the default sampler's `eos_token_id`; the positions after it hold the padding token 151643.

```python downloads
import torch
from transformers import Qwen2Tokenizer

from dlmkit.models import DiffusionLanguageModel

repository = "black-forest-labs/flung-8b"
revision = "38e2406e4850e04e78f2032a7ad4c07e57ce81fe"
model = DiffusionLanguageModel.from_pretrained(
    repository, revision=revision, dtype=torch.bfloat16, device_map={"": "cuda"}
)
tokenizer = Qwen2Tokenizer.from_pretrained(repository, revision=revision)

messages = [
    {"role": "user", "content": "Why is the sky blue? Answer in two sentences."}
]
prompt = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, tokenize=True, return_dict=True
)["input_ids"]
prompt_ids = torch.tensor([prompt], device="cuda")

# The default sampler is the publisher's routine with its defaults. The
# length is the prompt and the budget, min(2048, 16384 - P).
budget = min(2048, 16384 - prompt_ids.shape[1])
out = model.generate(
    prompt_ids=prompt_ids,
    seq_len=prompt_ids.shape[1] + budget,
    generator=torch.Generator("cuda").manual_seed(1973),
)
reply = out.tokens[0, prompt_ids.shape[1] : int(out.lengths[0])].tolist()
print(tokenizer.decode(reply, skip_special_tokens=True).strip())
```

`out.lengths` is one past the end token when the reply ends with one, and the whole length when the budget ends the run first; decoding with `skip_special_tokens=True` drops the end token, as the publisher's `generate_chat` does. `out.nfe` counts every call of the network. Other settings are given by building the sampler, for example `FLUNGBlockSampler(32, stable_stop=0, eos_token_id=151645, pad_token_id=151643)` for 32 steps per block without the early stop ([FLUNG 8B](../concepts/samplers.md#flung-8b)).

## Licence

The weights are licensed under CC BY-NC 4.0: **non-commercial use only**, with attribution and an indication of changes when sharing; the model card releases them as a research artifact and puts commercial use and production deployment out of scope. The tokenizer files are the Qwen3 tokenizer under Apache-2.0. DLMKit neither ships the weights nor runs the publisher's code (also CC BY-NC 4.0); the user reads the weights from the Hub ([Licensing](../licensing.md#weights-dlmkit-can-load)).

## Limits

- One row per run, with a prompt that is a prefix (no padding); the sampler refuses several rows.
- The CPU and CUDA only. On CUDA the run is under the bf16 autocast, as the publisher's routine; on the CPU, under the autocast of the embedding table's dtype when it is bf16 or fp16, and without autocast for float32 weights.
- The publisher's fixed settings only: blocks of 128 positions on a grid shifted by the prompt's length, the backtrack rate `γ = 5`, a linear time grid from 1 to 0.01, no self-conditioning guidance, a context of 16,384 positions. The overridable settings are those of the publisher's routine (steps, early stop, temperature, top-p, budget); the seed is the generator's.
- Memory beyond the publisher's routine: `predict` takes the attention structure as a square boolean tensor of the call's length, and makes a boolean identity of the same size, so a call near the end of the context needs about 2 × 256 MiB more than the routine, which makes no mask ([FLUNG 8B](../concepts/samplers.md#flung-8b)).
- No step form (`scheduler` raises `ValueError`), and no training.
- Agreement with the publisher's code on the published weights is shown for the registered calls and runs, on one GPU model and one set of releases; what it does not cover is listed in [the comparison](../validation/published-ports.md#flung-8b-against-the-publishers-code-on-the-published-weights).
