# FLUNG

This page covers FLUNG (Abdessaied et al., 2026) with its published weights: reading them (`black-forest-labs/flung-8b`, the one published checkpoint that DLMKit reads), generating with the publisher's generation routine, the licence of the weights, and the limits of the port.

Status: implemented (since 0.4.0): the network `FlungModel`, the method `flung_method()`, for inference only unless it is given an objective, and the sampler `FLUNGBlockSampler`, the publisher's generation routine. Since 0.5.0 the model has a [`generate`](#generate) that runs this sampler. On the published weights in bfloat16 on one GPU, `FlungModel` with its method passed the comparison with the publisher's code: the items of the registered comparison of the earlier model, bit for bit in every network call and generation run ([The published weights](../validation/models-and-methods.md#the-published-weights)). The comparison was repeated for 0.5.0 against the same recorded outputs of the publisher's code and passed, and `generate` gave the publisher's tokens in its eight generation runs ([the evidence](../validation/published-ports.md#evidence-flung-8b-and-two-nemotron-labs-sigma-8b-checkpoints)). The same computation was compared before with the publisher's code on small configurations with DLMKit's seeded weights on the CPU ([Calling a network](../concepts/model.md#calling-a-network), [the sampler](../concepts/samplers.md#flung)).

FLUNG is continuous diffusion over the rows of a learned embedding: a state of the table's width (3584 in the published checkpoint) is denoised along a straight path from Gaussian noise to the clean state, and a flow map jumps from a time to a target time. The published model is distilled for generation in 64 or 32 steps per block of 128 tokens. The publisher's code, under a non-commercial licence, is neither run nor contained by DLMKit; the network is written from a description of the computation ([Licensing](../licensing.md#reference-implementations)).

## The model

`FlungConfig` (`model_type` `"flung"`) and `FlungModel`, in `dlmkit.models`, read a file in the layout of the published checkpoint as it is. The method is `flung_method()` and the sampler `flung_sampler()`, the publisher's generation routine. [The guide](../guides/train-and-sample.md#14-flung) has an example.

- **Inference only.** `flung_method()` refuses the loss with `ValueError` before anything is computed. To train the method, use a network of your own, `EmbeddingDiffusionModel`, with `flung_method(objective=flung_objective(...))` ([FLUNG's flow over a learned embedding](embedding-diffusion.md#flungs-flow-over-a-learned-embedding)); the loss refuses this objective with `FlungModel`. The publisher's distillation and reinforcement learning are not implemented. The configuration accepts `gradient_checkpointing: true`, as the published format allows, and ignores it.
- **The embedding table.** The network reads a continuous state, whose clean values are rows of a table that the model also holds (`embed_table`). A method holds no representation, so the model declares how its table is read, in the property `token_representation`, and `BoundMethod.representation` returns that declaration: a view of the table with the rows rescaled to the published norm 1.2, not a copy. `FLUNGBlockSampler` reads the table there, and refuses a model without the declaration. An objective that needs a representation is checked against this declaration when the method is bound: `GaussianCrossEntropyObjective` is refused, because the declaration does not round (it has no `decode_logits`).
- **The velocity head.** The published layout's `flow_velocity_head.{weight, bias}` are not part of the model. Loading ignores the two without looking at their values, and a save has neither.
- **LoRA.** Adapters on the linear layers work for inference. An adapter on `embed_table` itself is refused by the sampler with `IncompatibleComponentsError`.

## Loading

`AutoModel.from_pretrained` reads the checkpoint after `import dlmkit.models`; pass the pinned revision ([Known checkpoints](loading.md#known-checkpoints)). The weights are saved in bf16 (16.8 GiB), and the publisher's routine runs them in bf16 under the bf16 autocast on CUDA. Without `dtype=` they are read as saved.

- `config.json` is checked field by field; fixed generation settings (`sampler_fixed`) and default generation settings (`generation_defaults`) other than the published ones are refused. The repository's `generation_config.json` is not read: `flung_sampler()` has its values (64 steps, an early stop after 4 unchanged steps, temperature 0.3, top-p 0.9, 2048 new tokens), and the seed is the caller's generator. The `eos_token_id` of `config.json` (151643) is not the token that ends a reply, and nothing in DLMKit's generation reads it.
- The velocity head is left out ([The model](#the-model)): the publisher's routine computes it but uses its output only in an update that its fixed time grid never reaches.
- The model is for inference only: the published weights are distilled and trained with reinforcement learning, and the objective's states carry no target time.

## `generate`

`FlungModel.generate` runs `flung_sampler()` with `flung_method()`, the defaults that the class declares, on one prompt, for 2048 new tokens unless `max_new_tokens` says otherwise. It returns the tokens of `sampler.sample(model, ...)` with the same generator state, cut where the row ends:

```python
import torch

from dlmkit.models import FlungConfig, FlungModel
from dlmkit.samplers import FLUNGBlockSampler

torch.manual_seed(0)
model = FlungModel(FlungConfig(vocab_size=64, d_model=32, depth=2, n_heads=4)).eval()
prompt = torch.tensor([[5, 6, 7]])  # one row

output = model.generate(
    prompt,
    max_new_tokens=8,
    steps=4,
    eos_token_id=2,
    generator=torch.Generator().manual_seed(1),
    return_dict_in_generate=True,
)
assert output.sequences.shape == (1, output.lengths[0])
reply = output.sequences[0, 3:]

# The same with the sampler, whose method can be left out too.
sampler = FLUNGBlockSampler(4, max_new_tokens=8, eos_token_id=2, pad_token_id=0)
sampled = sampler.sample(
    model,
    prompt_ids=prompt,
    seq_len=3 + 8,
    generator=torch.Generator().manual_seed(1),
)
assert torch.equal(sampled.tokens[:, : output.lengths[0]], output.sequences)
assert sampled.nfe == output.nfe
```

Without `return_dict_in_generate`, the tokens alone are returned.

| `generate` | `FLUNGBlockSampler` and `sample` | The publisher's `generate` | Default (the publisher's) |
|---|---|---|---|
| `input_ids`, `[1, P]` | `prompt_ids` | `input_ids`, one row without a batch dimension | required |
| `attention_mask` | `attention_mask` | none | none; one that marks padding is refused |
| `max_new_tokens` | `max_new_tokens`, and `seq_len` − prompt length | `max_new_tokens` | 2048 (2048) |
| `steps` | `steps` | `steps` | 64 (64) |
| `stable_stop` | `stable_stop` | `stable_stop` | 4 (4) |
| `temperature` | `temperature` | `temperature` | 0.3 (0.3) |
| `top_p` | `top_p` | `top_p` | 0.9 (0.9) |
| `eos_token_id` | `eos_token_id` | `end_id` | 151645, `<\|im_end\|>` (151645) |
| `pad_token_id` | `pad_token_id` | none | 151643; the padding that the sampler adds after the end of the row is cut off |
| `generator` | `generator` | `seed` | torch's default generator (the seed 1973) |

- **Defaults.** They are those of the publisher's routine. They were read once, from a local copy of the files at the pinned revision `38e2406e4850e04e78f2032a7ad4c07e57ce81fe`: `generation_flung.py` (the defaults of its settings, 2048 new tokens among them, and of `end_id`), and `generation_config.json` and the `generation_defaults` of `config.json`, which hold the same settings. The example on the model card passes other values: 32 steps, no early stop (`stable_stop=0`) and 512 new tokens. `None` means the default for every setting. The early stop needs `steps` of at least `stable_stop`, so fewer than 4 steps need `stable_stop` too.
- **The length.** `max_new_tokens` is the publisher's reply budget: at most that many tokens, and no more than the context of 16,384 positions leaves after the prompt. A prompt that fills the context is refused.
- **The end of the row.** The row ends one past its first generated `<|im_end|>`, and no block follows the one that holds it; one in the prompt does not count. The rule is always on, as in the publisher's routine. The configuration is not read for it: its `eos_token_id` is 151643, `<|endoftext|>`, which ends nothing here. For a model with another vocabulary, pass `eos_token_id`.
- **What it returns.** The prompt and the generated tokens, the end token included. The padding after the end of the row is cut off; the id itself, which is not the end token's, can still be in the prompt or among the generated tokens. With `return_dict_in_generate=True`, a `dlmkit.models.DiffusionGenerateOutput` (a `ModelOutput`) with `sequences`, `lengths` (where the row ends, the prompt included) and `nfe`; the method has no mask token, so `num_masked` is `None`. The publisher's method returns a dictionary, whose `nfe_per_block` counts the denoising calls alone, as a mean over the blocks; `nfe` is the number of all calls that the model received, those that write the prompt and the finished blocks into the cache included.
- **The random numbers** come from `generator`, or from torch's default generator. The publisher's method starts from the seed 1973 unless another is given, so two of its calls give the same reply; for that here, pass `generator=torch.Generator(model.device).manual_seed(1973)`.
- **Chat.** `input_ids` are used as they are. The publisher's `generate_chat`, which formats messages and decodes the reply, has no counterpart: the tokenizer does both ([below](#generation-with-the-publishers-chat-formatting)).
- **It is not transformers' `generate`.** The model does not derive from `GenerationMixin`: `can_generate()` is false, and no `generation_config` is read, attached or saved. Arguments that are not in the table (`end_id` and `seed` of the publisher's; `generation_config`, `max_length`, `do_sample`, `logits_processor`, `streamer` and others of transformers') raise `TypeError`.
- **Another method or sampler.** `generate` takes neither: call `sampler.sample(model, method=method, ...)`.
- **Evaluation.** `evaluate` with a generation task and `HarnessLM` ask for a sampler: the sampler of this model generates one number of tokens, which these entries do not tell the class. Pass `sampler=model.default_sampler(max_new_tokens=N)`, with `N` the number of tokens that the task or the request generates (`max_gen_toks` of `HarnessLM`, 256 when neither it nor the request says). Without it, `TypeError` says so before the model is called; `default_sampler()` itself raises the same. The method can be left out. The sampler takes one row, so pass `batch_size=1` to `evaluate`. A length other than `N` is refused before the model is called. Where the context leaves fewer than `N` positions after a prompt, the sampler generates those that are left: `seq_len` is then 16,384, and a task that asks for `N` tokens after that prompt is refused.
- **Subclasses.** A subclass that overrides `forward` does not generate until it declares `default_method` and `default_sampler` again (`TypeError`). `generate` always passes `max_new_tokens` to `default_sampler`, so one of your own must take it.
- **Wrapped models.** A PEFT `PeftModel` with LoRA adapters, made without a `task_type`, hands `generate` to the model inside, which has the adapters in its layers. `DataParallel` and `DistributedDataParallel` have no `generate`: call `sampler.sample(wrapper, ...)`, which goes through the wrapper; `generate` of the model inside bypasses it.
- **Checked** on small random models on the CPU (`tests/models/test_flung_generate.py`), in float32 and bfloat16: the tokens up to the cut, `nfe`, `lengths` and the generator's state are those of the sampler, bit for bit, with rows that end at the end token, at the budget and at the end of a context made small for the test. The tokens and the number of calls are also those recorded from the publisher's routine in the runs described with [the sampler](../concepts/samplers.md#flung).
- **Compared with the publisher's routine** on the published weights, in bfloat16 on one GPU: in the eight recorded runs (four prompts, each with the defaults and with `steps=32, stable_stop=0`) the tokens, the length and `nfe` are the routine's ([the evidence](../validation/published-ports.md#evidence-flung-8b-and-two-nemotron-labs-sigma-8b-checkpoints)). Not verified: other prompts and settings, and the CPU with the published weights.

## Generation with the publisher's chat formatting

The tokenizer is transformers' `Qwen2Tokenizer`, read from the same revision. The publisher's chat formatting is the tokenizer's chat template with the generation prompt, with any empty thinking block (`<think>\n\n</think>\n\n`) removed; for a conversation that ends with a user message, the template adds none, so `apply_chat_template` gives the publisher's prompt. The reply ends with `<|im_end|>` (151645), the `eos_token_id` of `flung_sampler()`; the positions after it hold the padding token 151643.

```python downloads
import torch
from transformers import AutoModel, Qwen2Tokenizer

import dlmkit.models  # registers FlungModel with AutoModel
from dlmkit.methods import flung_method, flung_sampler

repository = "black-forest-labs/flung-8b"
revision = "38e2406e4850e04e78f2032a7ad4c07e57ce81fe"
model = AutoModel.from_pretrained(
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

# The sampler is the publisher's routine with its defaults; model.generate runs
# the same one. The length is the prompt and the budget, min(2048, 16384 - P).
budget = min(2048, 16384 - prompt_ids.shape[1])
out = flung_sampler().sample(
    model.eval(),
    method=flung_method(),
    prompt_ids=prompt_ids,
    seq_len=prompt_ids.shape[1] + budget,
    generator=torch.Generator("cuda").manual_seed(1973),
)
reply = out.tokens[0, prompt_ids.shape[1] : int(out.lengths[0])].tolist()
print(tokenizer.decode(reply, skip_special_tokens=True).strip())
```

`out.lengths` is one past the end token when the reply ends with one, and the whole length when the budget ends the run first; decoding with `skip_special_tokens=True` drops the end token, as the publisher's `generate_chat` does. `out.nfe` counts every call of the network. Other settings are given by building the sampler, for example `FLUNGBlockSampler(32, stable_stop=0, eos_token_id=151645, pad_token_id=151643)` for 32 steps per block without the early stop ([the sampler](../concepts/samplers.md#flung)).

## Licence

The weights are licensed under CC BY-NC 4.0: **non-commercial use only**, with attribution and an indication of changes when sharing; the model card releases them as a research artifact and puts commercial use and production deployment out of scope. The tokenizer files are the Qwen3 tokenizer under Apache-2.0. DLMKit neither ships the weights nor runs the publisher's code (also CC BY-NC 4.0); the user reads the weights from the Hub ([Licensing](../licensing.md#weights-dlmkit-can-load)).

## Limits

- One row per run, with a prompt that is a prefix (no padding); the sampler refuses several rows.
- The CPU and CUDA only. On CUDA the run is under the bf16 autocast, as the publisher's routine; on the CPU, under the autocast of the embedding table's dtype when it is bf16 or fp16, and without autocast for float32 weights.
- The publisher's fixed settings only: blocks of 128 positions on a grid shifted by the prompt's length, the backtrack rate `γ = 5`, a linear time grid from 1 to 0.01, no self-conditioning guidance, a context of 16,384 positions. The overridable settings are those of the publisher's routine (steps, early stop, temperature, top-p, budget); the seed is the generator's.
- Memory beyond the publisher's routine: `predict` takes the attention structure as a square boolean tensor of the call's length, and makes a boolean identity of the same size, so a call near the end of the context needs about 2 × 256 MiB more than the routine, which makes no mask ([the sampler](../concepts/samplers.md#flung)).
- No step form (`scheduler` raises `ValueError`), and no training of the published model.
- Agreement with the publisher's code on the published weights is shown for the registered calls and runs, on one GPU model and one set of releases; what it does not cover is listed in [the comparison](../validation/published-ports.md#flung-8b-against-the-publishers-code-on-the-published-weights).
