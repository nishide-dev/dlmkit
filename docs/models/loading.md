# Loading weights

This page describes how weights are read: publishers' checkpoints and models saved with `save_pretrained`, with transformers' `from_pretrained`, and the two checkpoints that need a conversion. It lists the published checkpoints with the method, the sampler and the call of `generate` that go with each. It is for anyone who loads a published model.

## Loading

```python downloads
import torch
from transformers import AutoModel, PreTrainedTokenizerFast

import dlmkit.models  # registers the publisher-named classes with AutoModel

# LLaDA-8B-Instruct at its pinned revision (the table below).
repository = "GSAI-ML/LLaDA-8B-Instruct"
revision = "08b83a6feb34df1a6011b80c3c00c7563e963b07"
model, info = AutoModel.from_pretrained(
    repository, revision=revision, dtype=torch.bfloat16, output_loading_info=True
)
# transformers initialises a missing weight at random with only a warning.
assert not info["missing_keys"] and not info["unexpected_keys"]
model.to("cuda").eval()

tokenizer = PreTrainedTokenizerFast.from_pretrained(repository, revision=revision)
messages = [{"role": "user", "content": "What is the capital of France?"}]
prompt = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, return_tensors="pt", return_dict=False
).to(model.device)

# LLaDA's published sampler, with the method that the class declares.
tokens = model.generate(prompt, max_new_tokens=128)
print(tokenizer.decode(tokens[0, prompt.shape[1] :], skip_special_tokens=True))
```

This example was not run in this form. `generate` of this model was compared on the publisher's recorded runs, one of them with the default settings and a prompt close to this one ([the evidence](../validation/published-ports.md#evidence-llada-8b-instruct)); for the other checkpoints see the [status](#known-checkpoints) of each.

There are three entry points for weights:

- transformers' `AutoModel.from_pretrained(source, ...)`, after `import dlmkit.models`, reads the publishers' checkpoints and the saved models of [the families](../concepts/methods.md#the-families), from the Hub or a local directory. `from_pretrained` of a model class (`LLaDAModelLM.from_pretrained(...)`) does the same without the registration.
- `DiffusionGemmaForBlockDiffusion.from_pretrained` of `dlmkit.models` reads DiffusionGemma, which the Auto classes read into transformers' class of the same name ([DiffusionGemma](diffusiongemma.md)).
- `convert_checkpoint` converts the two published checkpoints that transformers cannot read as they are, `sedd-small` and `elf-b` ([below](#loading-published-weights-that-need-conversion)).

### Known checkpoints

The table lists the 39 published checkpoints that DLMKit reads, each pinned to a full commit, with the class of the model and the method, the sampler and the arguments of `generate` that go with it.

What `from_pretrained` returns holds the network (`ELF` also its frozen encoder and its unembedding, and `FlungModel` and `NemotronLabsSigmaModel` the embedding table) and no method or sampler. Neither is read from the checkpoint. They come from one of two places:

- **The class of the model.** Six classes declare a [default method and a default sampler](../concepts/samplers.md#the-defaults-of-a-class), and have a `generate`: `LLaDAModelLM`, `DreamModel`, `NemotronLabsDiffusionModel`, `NemotronLabsSigmaModel`, `FlungModel` and `DiffusionGemmaForBlockDiffusion` (whose `generate` is transformers' own and does not use the defaults). For the rows of these classes the default method is the row's. The default sampler has the row's settings too, given what the class cannot know: `DreamModel`'s needs the `eps` of the row's `generate`, and those of `NemotronLabsSigmaModel` and `FlungModel` need `max_new_tokens`. So `evaluate` with a generation task is given the row's sampler for a Dream or DiffuCoder row, and `model.default_sampler(max_new_tokens=N)` for a FLUNG or Nemotron-Labs-Sigma row.
- **The caller.** For the other classes, build both from the row with `dlmkit.methods` and pass them, as in the example below. Weights of any class that were trained with another method need theirs passed too.

A wrong choice is often not refused: a method of another model can fit the network, and sampling then returns plausible tokens ([Binding](../concepts/methods.md#binding) says what is checked).

```python downloads
import torch
from transformers import AutoModel

import dlmkit.models  # registers the publisher-named classes with AutoModel
from dlmkit.methods import bd3lm_method, bd3lm_sampler

model = AutoModel.from_pretrained(
    "kuleshov-group/bd3lm-owt-block_size4",
    revision="6c644588fb54b81052e5bb9f059408a16d6d63ec",
)
method = bd3lm_method(mask_token_id=50257, block_size=4, time_range=model.time_range())
sampler = bd3lm_sampler(block_size=4)
output = sampler.sample(
    model.eval(),
    method=method,
    batch_size=1,
    seq_len=1024,
    generator=torch.Generator().manual_seed(0),
)
```

| Name | Repository | Pinned revision | Loaded with | Model | Method | Sampler | `generate` | Status |
|---|---|---|---|---|---|---|---|---|
| `llada-8b-base` | `GSAI-ML/LLaDA-8B-Base` | `0f2787f2d87eac5eed8a087d5ecd24277e6255b2` | `AutoModel` | `LLaDAModelLM` | `llada_method()` | `llada_sampler()` | `generate(input_ids)` | [validated](../validation/published-ports.md#evidence-llada-8b-base-and-llada-15) |
| `llada-8b-instruct` | `GSAI-ML/LLaDA-8B-Instruct` | `08b83a6feb34df1a6011b80c3c00c7563e963b07` | `AutoModel` | `LLaDAModelLM` | `llada_method()` | `llada_sampler()` | `generate(input_ids)` | [validated](../validation/published-ports.md#evidence-llada-8b-instruct) |
| `llada-1.5` | `GSAI-ML/LLaDA-1.5` | `84346fd91ba60252d260022201ad6fc5a3468fb2` | `AutoModel` | `LLaDAModelLM` | `llada_method()` | `llada_sampler()` | `generate(input_ids)` | [validated](../validation/published-ports.md#evidence-llada-8b-base-and-llada-15) |
| `dream-v0-base-7b` | `Dream-org/Dream-v0-Base-7B` | `6572adb5535263e4d1a337b56942ba48b6dee2a9` | `AutoModel` | `DreamModel` | `dream_method()` | `dream_sampler()` | `generate(input_ids, max_new_tokens=N, eps=0.001)` | [validated](../validation/published-ports.md#evidence-dream-and-diffucoder-7b-cpgrpo) |
| `dream-v0-instruct-7b` | `Dream-org/Dream-v0-Instruct-7B` | `05334cb9faaf763692dcf9d8737c642be2b2a6ae` | `AutoModel` | `DreamModel` | `dream_method()` | `dream_sampler()` | `generate(input_ids, max_new_tokens=N, eps=0.001)` | [validated](../validation/published-ports.md#evidence-dream-and-diffucoder-7b-cpgrpo) |
| `diffucoder-7b-base` | `apple/DiffuCoder-7B-Base` | `a2c33054cbe99b9ab7af074f09b1d13943157ff1` | `AutoModel` | `DreamModel` | `dream_method()` | `diffucoder_sampler()` | `generate(input_ids, max_new_tokens=N, eps=1e-12)` | [not verified](../validation/published-ports.md#evidence-checkpoints-without-a-run) |
| `diffucoder-7b-instruct` | `apple/DiffuCoder-7B-Instruct` | `4fdd4580064ca5d11808069ce78f88d068753c96` | `AutoModel` | `DreamModel` | `dream_method()` | `diffucoder_sampler()` | `generate(input_ids, max_new_tokens=N, eps=1e-12)` | [not verified](../validation/published-ports.md#evidence-checkpoints-without-a-run) |
| `diffucoder-7b-cpgrpo` | `apple/DiffuCoder-7B-cpGRPO` | `98bc42bfd871eeec92fd0a8439ab34f75b405204` | `AutoModel` | `DreamModel` | `dream_method()` | `diffucoder_sampler()` | `generate(input_ids, max_new_tokens=N, eps=1e-12)` | [validated](../validation/published-ports.md#evidence-dream-and-diffucoder-7b-cpgrpo) |
| `nemotron-labs-diffusion-3b-base` | `nvidia/Nemotron-Labs-Diffusion-3B-Base` | `4bd78816ba988ca8b71b8f432b00b682572b236c` | `AutoModel` | `NemotronLabsDiffusionModel` | `nemotron_diffusion_method()` | `nemotron_diffusion_sampler(eos_token_id=2, pad_token_id=2)` | `generate(input_ids, max_new_tokens=N)` | [not verified](../validation/published-ports.md#evidence-checkpoints-without-a-run) |
| `nemotron-labs-diffusion-3b-instruct` | `nvidia/Nemotron-Labs-Diffusion-3B` | `0d51902da1f8869f83413ce642fab402fa5641e0` | `AutoModel` | `NemotronLabsDiffusionModel` | `nemotron_diffusion_method()` | `nemotron_diffusion_sampler()` | `generate(input_ids, max_new_tokens=N)` | [not verified](../validation/published-ports.md#evidence-checkpoints-without-a-run) |
| `nemotron-labs-diffusion-8b-base` | `nvidia/Nemotron-Labs-Diffusion-8B-Base` | `59ff0ffee284112fc6ccf37493ced41a11031434` | `AutoModel` | `NemotronLabsDiffusionModel` | `nemotron_diffusion_method()` | `nemotron_diffusion_sampler(eos_token_id=2, pad_token_id=2)` | `generate(input_ids, max_new_tokens=N)` | [not verified](../validation/published-ports.md#evidence-checkpoints-without-a-run) |
| `nemotron-labs-diffusion-8b-instruct` | `nvidia/Nemotron-Labs-Diffusion-8B` | `16c67f0560b912e93e0cabb6e0c4f5c3086d95fc` | `AutoModel` | `NemotronLabsDiffusionModel` | `nemotron_diffusion_method()` | `nemotron_diffusion_sampler()` | `generate(input_ids, max_new_tokens=N)` | [loading checked](../validation/published-ports.md#evidence-nemotron-labs-diffusion-8b-instruct) |
| `nemotron-labs-diffusion-14b-base` | `nvidia/Nemotron-Labs-Diffusion-14B-Base` | `ca30a6db6274c0b01d4eb21e6f1cb28222ea0c63` | `AutoModel` | `NemotronLabsDiffusionModel` | `nemotron_diffusion_method()` | `nemotron_diffusion_sampler(eos_token_id=2, pad_token_id=2)` | `generate(input_ids, max_new_tokens=N)` | [not verified](../validation/published-ports.md#evidence-checkpoints-without-a-run) |
| `nemotron-labs-diffusion-14b-instruct` | `nvidia/Nemotron-Labs-Diffusion-14B` | `f8c3e2c078e193599b8882d965b1001c456ba738` | `AutoModel` | `NemotronLabsDiffusionModel` | `nemotron_diffusion_method()` | `nemotron_diffusion_sampler()` | `generate(input_ids, max_new_tokens=N)` | [not verified](../validation/published-ports.md#evidence-checkpoints-without-a-run) |
| `mdlm-owt` | `kuleshov-group/mdlm-owt` | `d0958fa851335ece6c15260ce0025f030673c0fb` | `AutoModel` | `MDLM` | `mdlm_method(mask_token_id=50257)` | `mdlm_sampler()` | none | [loading checked](../validation/published-ports.md#evidence-mdlm) |
| `bd3lm-owt-block-size4` | `kuleshov-group/bd3lm-owt-block_size4` | `6c644588fb54b81052e5bb9f059408a16d6d63ec` | `AutoModel` | `BD3LM` | `bd3lm_method(mask_token_id=50257, block_size=4, time_range=model.time_range())` | `bd3lm_sampler(block_size=4)` | none | [validated](../validation/published-ports.md#evidence-bd3-lm) |
| `bd3lm-owt-block-size8` | `kuleshov-group/bd3lm-owt-block_size8` | `a3a72f0c67993b60a53fd09e85374b777b409f98` | `AutoModel` | `BD3LM` | `bd3lm_method(mask_token_id=50257, block_size=8, time_range=model.time_range())` | `bd3lm_sampler(block_size=8)` | none | [validated](../validation/published-ports.md#evidence-bd3-lm) |
| `bd3lm-owt-block-size16` | `kuleshov-group/bd3lm-owt-block_size16` | `70129eacd09fe73158c81e46e9f4041d1c521ef6` | `AutoModel` | `BD3LM` | `bd3lm_method(mask_token_id=50257, block_size=16, time_range=model.time_range())` | `bd3lm_sampler(block_size=16)` | none | [validated](../validation/published-ports.md#evidence-bd3-lm) |
| `bd3lm-owt-block-size1024-pretrain` | `kuleshov-group/bd3lm-owt-block_size1024-pretrain` | `745abdce30b29e338dc50467422cf70a4e69cfd0` | `AutoModel` | `BD3LM` | `bd3lm_method(mask_token_id=50257, block_size=1024, time_range=model.time_range())` | `bd3lm_sampler(block_size=1024)` | none | [validated](../validation/published-ports.md#evidence-bd3-lm) |
| `sedd-small` | `louaaron/sedd-small` | `bf0d9f70a1617e52b452d181f6734cd7ecffc20b` | `convert_checkpoint` | `SEDD` | `sedd_method(mask_token_id=50257, time_range=None)` | `sedd_sampler()` | none | [validated](../validation/published-ports.md#evidence-elf-b-and-sedd) |
| `sedd-noeos-owt` | `kuleshov-group/sedd-noeos-owt` | `96e01180f8b5eb37515bc052911f0c05dd7e54f4` | `AutoModel` | `BD3LM` | `sedd_method(mask_token_id=50257, time_range=model.time_range())` | `sedd_sampler()` | none | [validated](../validation/published-ports.md#evidence-elf-b-and-sedd) |
| `udlm-lm1b` | `kuleshov-group/udlm-lm1b` | `00dfee2a0578719ea93739884173d4393906a8fd` | `AutoModel` | `UDLM` | `udlm_method(vocab_size=30522)` | `udlm_sampler()` | none | [validated](../validation/published-ports.md#evidence-udlm-and-duo) |
| `duo` | `s-sahoo/duo` | `ef8ad7a25a4bf9624306230913dd7ae5cb2a00bd` | `AutoModel` | `DUO` | `duo_method(vocab_size=50258)` | `duo_sampler()` | none | [validated](../validation/published-ports.md#evidence-udlm-and-duo) |
| `duo-distilled` | `s-sahoo/duo-distilled` | `08ee71faabfc0e2eaaa6cb1833ed3a486931ef2b` | `AutoModel` | `DUO` | `duo_method(vocab_size=50258)` | `duo_distilled_sampler()` | none | [validated](../validation/published-ports.md#evidence-udlm-and-duo) |
| `elf-b` | `embedded-language-flows/ELF-B-owt-torch` | `146f84133c1389bfd4ef47f14ec7a955da22faa7` | `convert_checkpoint` | `ELF` | `elf_method()` | `elf_sampler()` | none | [validated](../validation/published-ports.md#evidence-elf-b-and-sedd) |
| `diffusiongemma-26b-a4b-it` | `google/diffusiongemma-26B-A4B-it` | `f7f5b7f5fa82ffc52addd066915886d497f5517b` | `DiffusionGemmaForBlockDiffusion` | `DiffusionGemmaForBlockDiffusion` | `diffusion_gemma_method()` | `diffusion_gemma_sampler()` | `generate(input_ids)` | [loading checked](../validation/published-ports.md#evidence-diffusiongemma) |
| `flung-8b` | `black-forest-labs/flung-8b` | `38e2406e4850e04e78f2032a7ad4c07e57ce81fe` | `AutoModel` | `FlungModel` | `flung_method()` | `flung_sampler()` | `generate(input_ids)` | [validated](../validation/published-ports.md#evidence-flung-8b-and-two-nemotron-labs-sigma-8b-checkpoints) |
| `nemotron-labs-sigma-8b` | `nvidia/Nemotron-Labs-Sigma-8B` | `1ce07d33fb6af06b6d2bf8a60decd360f114caa8` | `AutoModel` | `NemotronLabsSigmaModel` | `nemotron_sigma_method()` | `nemotron_sigma_sampler()` | `generate(input_ids)` | [not verified](../validation/published-ports.md#evidence-checkpoints-without-a-run) |
| `nemotron-labs-sigma-8b-instruct` | `nvidia/Nemotron-Labs-Sigma-8B-instruct` | `cd032e1bb5e3890d285b0e30ea189ebd1f889f12` | `AutoModel` | `NemotronLabsSigmaModel` | `nemotron_sigma_method()` | `nemotron_sigma_sampler()` | `generate(input_ids)` | [validated](../validation/published-ports.md#evidence-flung-8b-and-two-nemotron-labs-sigma-8b-checkpoints) |
| `nemotron-labs-sigma-3b` | `nvidia/Nemotron-Labs-Sigma-3B` | `a1ce62ecb9fcc25e5cfba7eff81e3e6ee5173ebd` | `AutoModel` | `NemotronLabsSigmaModel` | `nemotron_sigma_method()` | `nemotron_sigma_sampler()` | `generate(input_ids)` | [not verified](../validation/published-ports.md#evidence-checkpoints-without-a-run) |
| `nemotron-labs-sigma-3b-instruct` | `nvidia/Nemotron-Labs-Sigma-3B-instruct` | `82ec3a7ae90ae4b9d50311ae9cc055202b7d0f30` | `AutoModel` | `NemotronLabsSigmaModel` | `nemotron_sigma_method()` | `nemotron_sigma_sampler()` | `generate(input_ids)` | [not verified](../validation/published-ports.md#evidence-checkpoints-without-a-run) |
| `nemotron-labs-sigma-distill-8b-nfe2` | `nvidia/Nemotron-Labs-Sigma-distill-8B-nfe2` | `22b79cc558b90af79c259b811a56f28ee52addb3` | `AutoModel` | `NemotronLabsSigmaModel` | `nemotron_sigma_method()` | `nemotron_sigma_distilled_sampler(steps=2)` | `generate(input_ids)` | [not verified](../validation/published-ports.md#evidence-checkpoints-without-a-run) |
| `nemotron-labs-sigma-distill-8b-nfe4` | `nvidia/Nemotron-Labs-Sigma-distill-8B-nfe4` | `a0d7c889d6087e293857748b5a18c7ce37ed2f10` | `AutoModel` | `NemotronLabsSigmaModel` | `nemotron_sigma_method()` | `nemotron_sigma_distilled_sampler(steps=4)` | `generate(input_ids)` | [validated](../validation/published-ports.md#evidence-flung-8b-and-two-nemotron-labs-sigma-8b-checkpoints) |
| `nemotron-labs-sigma-distill-8b-nfe8` | `nvidia/Nemotron-Labs-Sigma-distill-8B-nfe8` | `f97bbf6d2d333296241a5587cb03568f6a0e944a` | `AutoModel` | `NemotronLabsSigmaModel` | `nemotron_sigma_method()` | `nemotron_sigma_distilled_sampler(steps=8)` | `generate(input_ids)` | [not verified](../validation/published-ports.md#evidence-checkpoints-without-a-run) |
| `nemotron-labs-sigma-distill-8b-nfe16` | `nvidia/Nemotron-Labs-Sigma-distill-8B-nfe16` | `46fc66b26da987151c54697630c33d3ff4b8b4f9` | `AutoModel` | `NemotronLabsSigmaModel` | `nemotron_sigma_method()` | `nemotron_sigma_distilled_sampler(steps=16)` | `generate(input_ids)` | [not verified](../validation/published-ports.md#evidence-checkpoints-without-a-run) |
| `nemotron-labs-sigma-distill-3b-nfe2` | `nvidia/Nemotron-Labs-Sigma-distill-3B-nfe2` | `851fe8c57132f57efd2c90e9f0c787558cb47eeb` | `AutoModel` | `NemotronLabsSigmaModel` | `nemotron_sigma_method()` | `nemotron_sigma_distilled_sampler(steps=2)` | `generate(input_ids)` | [not verified](../validation/published-ports.md#evidence-checkpoints-without-a-run) |
| `nemotron-labs-sigma-distill-3b-nfe4` | `nvidia/Nemotron-Labs-Sigma-distill-3B-nfe4` | `c57bed9b80e3630c8f11f7c6e0df80884e9279b3` | `AutoModel` | `NemotronLabsSigmaModel` | `nemotron_sigma_method()` | `nemotron_sigma_distilled_sampler(steps=4)` | `generate(input_ids)` | [not verified](../validation/published-ports.md#evidence-checkpoints-without-a-run) |
| `nemotron-labs-sigma-distill-3b-nfe8` | `nvidia/Nemotron-Labs-Sigma-distill-3B-nfe8` | `7aba5fd3190b026e21ac7864d27010ac2b4590cd` | `AutoModel` | `NemotronLabsSigmaModel` | `nemotron_sigma_method()` | `nemotron_sigma_distilled_sampler(steps=8)` | `generate(input_ids)` | [not verified](../validation/published-ports.md#evidence-checkpoints-without-a-run) |
| `nemotron-labs-sigma-distill-3b-nfe16` | `nvidia/Nemotron-Labs-Sigma-distill-3B-nfe16` | `82add3b03306c79a5c339a51a8534abd3c96ab37` | `AutoModel` | `NemotronLabsSigmaModel` | `nemotron_sigma_method()` | `nemotron_sigma_distilled_sampler(steps=16)` | `generate(input_ids)` | [not verified](../validation/published-ports.md#evidence-checkpoints-without-a-run) |

- **Loaded with.** `AutoModel`: `AutoModel.from_pretrained(repository, revision=...)` after `import dlmkit.models`. `DiffusionGemmaForBlockDiffusion`: `from_pretrained(repository, revision=...)` of the class in `dlmkit.models`; `AutoModel` would give transformers' model without the output layer. `convert_checkpoint`: `convert_checkpoint(name, directory)` on a local copy of the files, once ([below](#loading-published-weights-that-need-conversion)). Without `revision`, transformers reads the latest files.
- **Model.** The publisher-named class.
- **Method and sampler.** The presets of `dlmkit.methods`; [their table](../concepts/methods.md#the-presets) gives the components and the settings of each. `model.time_range()` is read from the loaded model, before it is cast to another dtype. What the configurations of the files do not say, so that a wrong choice is not detected:
  - the mask token 50257 of MDLM, BD3-LM and SEDD (only an id outside the vocabulary is refused);
  - that a checkpoint is a DiffuCoder one: its class and the network's settings are Dream's, and only the sampler differs;
  - that `duo-distilled` is the distilled model: its class, settings and method are those of `duo`, and only the sampler differs.
- **`generate`.** The call for a prompt `input_ids`, with every argument that has to be given; `N` is the number of new tokens, and "none" marks a class without a `generate`, for which the sampler is called. Where the call has no `max_new_tokens`, the default is the publisher's: 128 for LLaDA and Nemotron-Labs-Sigma, 2048 for FLUNG, and for DiffusionGemma the 256 of its published `generation_config.json`. For Nemotron-Labs-Diffusion, `N` is a multiple of 32, the default block length. The class's own page has the other arguments.
- **The end-of-sequence id** of the Nemotron-Labs-Diffusion Base models is 2, and the preset's default, 11, is that of the Instruct models ([why it matters](nemotron-labs-diffusion.md#the-end-of-sequence-id-of-the-base-models)).
- **Generation configuration not read.** The published `generation_config.json` of four rows was not read, because there was no local copy: `nemotron-labs-sigma-distill-8b-nfe2`, `nemotron-labs-sigma-distill-8b-nfe16`, `nemotron-labs-sigma-distill-3b-nfe2` and `nemotron-labs-sigma-distill-3b-nfe16`. Their sampler follows from their `config.json` and the publisher's routine ([`generate`](nemotron-labs-sigma.md#generate)); whether that file agrees is not known. This is apart from the status, which is about the weights.
- **Status.** What is known of the row's published weights in the row's class. Each status links to its evidence: what was compared, by which test or script, at which commit, and what was not.
  - **validated**: the class met every comparison with the publisher's outputs that is registered for the checkpoint, on the recorded inputs, devices, dtypes and releases.
  - **loading checked**: the files were read into the class with nothing missing, unexpected or mismatched, or converted with every tensor kept. The status says nothing about the outputs.
  - **not verified**: DLMKit claims nothing about the checkpoint with this class.

  The statuses are results of 0.5.0, except those of `elf-b`, `sedd-small`, `sedd-noeos-owt`, `udlm-lm1b`, `duo` and `duo-distilled` (next two paragraphs): the comparisons [registered for it](../validation/registration-0.5.0.md) were run on the published weights and all passed: of the outputs for the other 13 validated checkpoints and, on the CPU only, for `nemotron-labs-diffusion-8b-instruct` and `diffusiongemma-26b-a4b-it`; of the loading alone for `mdlm-owt` and for these six ([the evidence](../validation/published-ports.md#the-known-checkpoints-status-and-evidence)). The status is not about the column `generate`. `generate` was compared with the publisher's routine for `llada-8b-instruct`, `dream-v0-instruct-7b`, `diffucoder-7b-cpgrpo`, `flung-8b`, `nemotron-labs-sigma-8b-instruct` and `nemotron-labs-sigma-distill-8b-nfe4` on a GPU, and for `nemotron-labs-diffusion-8b-instruct` and `diffusiongemma-26b-a4b-it` on the CPU, on recorded or registered runs. For the other rows it was not.

  `elf-b`, `sedd-small` and `sedd-noeos-owt` were loading checked in 0.5.0 and were raised to validated later, by one comparison: the outputs of the networks on the recorded inputs, in float32 on the CPU, against outputs recorded from the publishers' networks. It says nothing about sampling, training, a GPU or bfloat16. The value of the noise schedule is outside the verdict on `sedd-small`, and at `t = 1` it is still inconclusive under the earlier limit (1.9e-6 against 9.5e-7) ([the evidence](../validation/published-ports.md#evidence-elf-b-and-sedd)).

  `udlm-lm1b`, `duo` and `duo-distilled` were loading checked in 0.5.0 as well and were raised to validated later, by another comparison: the outputs of the networks on four or five fixed inputs, in float32 on the CPU, against those of the publishers' network code. It says nothing about sampling with these weights, the losses, a GPU or bfloat16. For `udlm-lm1b` the attention in the reference is a stand-in for flash-attn's, so it is not an independent reference for the attention, and the publishers' noise schedules were not compared ([the evidence](../validation/published-ports.md#evidence-udlm-and-duo)).

  Results obtained with the `DiffusionLanguageModel` of 0.3.0 do not count. CI does not run the comparisons on published weights.

The table is the data of `tests/models/published_checkpoints.json`, and a test compares the two row by row, and the statuses with the sections they link to. Other tests build the method and the sampler of every row and check that they accept a small random model of the class, and that `generate` takes exactly the arguments of the row; they read no published file.

The licences of the weights are in [Licensing](../licensing.md#weights-dlmkit-can-load): the DiffuCoder checkpoints are for non-commercial research only, `flung-8b` for non-commercial use only (CC BY-NC 4.0), and the Nemotron-Labs-Sigma checkpoints under NVIDIA's open model licence. The self-speculative distilled checkpoints of Nemotron-Labs-Sigma (`distill-spec-*`) are not supported.

## Reading a publisher's checkpoint with `from_pretrained`

`from_pretrained` is transformers' own: the Hub cache, `revision`, `token`, `dtype`, `device_map`, quantization and sharded files work as for any transformers model. DLMKit adds the classes and the checks of their configurations.

- **No publisher's code is run.** The files' `auto_map` names the publisher's code. After `import dlmkit.models`, `AutoConfig` and `AutoModel` use DLMKit's classes, without `trust_remote_code`.
- **The configuration is checked field by field.** A field that the network implements at one value only is refused at another with `ValueError`, and so is a field the class does not know; fields that do not concern the network are accepted and not read. Each family's page has its rules.
- **Missing and unexpected tensors are reported, not refused.** As for any transformers model, a missing weight is initialised at random and an unexpected tensor left out, with a warning. Pass `output_loading_info=True` and check `missing_keys`, `unexpected_keys` and `mismatched_keys` for a file you do not know. A tensor of another shape is refused by transformers itself.
- **Some tensors are left out without a report**, because the network of these classes has no use for them: `flow_velocity_head.*` of FLUNG, and `noise_schedule.increment_values` and `ar_head.weight` of Nemotron-Labs-Sigma ([FLUNG](flung.md#the-model), [Nemotron-Labs-Sigma](nemotron-labs-sigma.md#the-model)).
- **The precision.** Without `dtype`, transformers' default `"auto"` applies (in 5.24.0 and 5.26.0 alike) and gives the model the precision the files name: bf16 for the LLaDA, Dream, Nemotron and FLUNG checkpoints and for DiffuCoder but DiffuCoder-7B-Base (saved in float16), float32 for the BD3-LM ones. A file that mixes precisions is read in one ([Nemotron-Labs-Sigma](nemotron-labs-sigma.md#the-model)). Pass `dtype=` for another.
- **What was read is not recorded.** The model does not say from which commit its files came, nor whether they are the pinned ones: pass `revision=`, and keep it with your results.
- **A save reads back.** `save_pretrained` writes the publisher's names, so `AutoModel.from_pretrained` reads a save, or a fine-tune in the publisher's layout, as it reads the published files. Its method is the one you trained it with.
- **A model shared with its own code** (a network or components of yours) is read with transformers' custom-code mechanism, `AutoModel.from_pretrained(..., trust_remote_code=True)` ([Share a model that holds your components](../guides/new-method.md#5-share-a-model-that-holds-your-components)).

### Tokenizers

Tokenizers and chat templates are transformers' own, used as they are; DLMKit adds no text layer.

| Checkpoints | Read the tokenizer with |
|---|---|
| LLaDA | `PreTrainedTokenizerFast` (`AutoTokenizer` asks whether to run the publisher's code, because of `trust_remote_code: true` in its `tokenizer_config.json`) |
| Dream, DiffuCoder | `Qwen2Tokenizer` (the files name a class in the publisher's own code, so `AutoTokenizer` raises `ValueError` without `trust_remote_code=True`) |
| Nemotron-Labs-Diffusion | `AutoTokenizer` or `PreTrainedTokenizerFast` |
| FLUNG | `Qwen2Tokenizer`, the class its `tokenizer_config.json` names |
| DiffusionGemma | `GemmaTokenizer`, the class its `tokenizer_config.json` names; whether it gives the publisher's token sequences has not been checked |
| Nemotron-Labs-Sigma | `PreTrainedTokenizerFast`; for the two compared checkpoints it gave the publisher's token ids for the prompts of the comparison on the published weights, and has not been checked on other texts |
| MDLM, BD3-LM, SEDD, Duo | GPT-2's (`GPT2TokenizerFast`, `openai-community/gpt2`); the repositories of BD3-LM and Duo ship none |
| UDLM | `google-bert/bert-base-uncased` ([The tokenizers](udlm-and-duo.md#the-tokenizers)) |

For LLaDA, Dream, DiffuCoder and Nemotron-Labs-Diffusion, `apply_chat_template` applies the publisher's template. It gave the token ids of the publisher's tokenizer for two one-message questions in English, on LLaDA-8B-Base, LLaDA-8B-Instruct, LLaDA 1.5, Dream-v0-Base-7B, Dream-v0-Instruct-7B, DiffuCoder-7B-cpGRPO and Nemotron-Labs-Diffusion 8B Instruct (tests marked `published_ports`, which need the files). Other texts, conversations of several messages and the other checkpoints have not been checked, among them DiffuCoder-7B-Base and -Instruct, whose weights were not downloaded. For FLUNG it gave the publisher's token ids for the six prompts and four passages of the comparison on the published weights, and has not been checked on other texts.

- LLaDA's mask token (126336) is in the vocabulary as `<|mdm_mask|>`, but it is not the tokenizer's `mask_token`; it is referred to by `mask_token_id` in the configuration.
- The mask token of Dream and DiffuCoder is `<|mask|>` (151666), which is the tokenizer's `mask_token`.
- The `pad_token` of the DiffuCoder Instruct and cpGRPO tokenizers is `<|dlm_pad|>` (151667), and left-padded batches are padded with it (the attention mask is passed, so the value of the padding token does not affect the output). These two tokenizers also make `<|im_end|>` a special token.
- LLaDA-8B-Base's tokenizer has the Instruct template, but does not register `<|start_header_id|>`, `<|end_header_id|>` and `<|eot_id|>`, which the template uses, as special tokens (Base is not trained to follow instructions, so it is usually given text as it is).

## Loading published weights that need conversion

`convert_checkpoint(name, path, *, encoder=None, **encoder_options)` converts a published checkpoint that transformers cannot read as it is into the publisher-named model, and returns it in eval mode on the CPU in float32. `path` is the directory that holds the publisher's settings and weights under their published names (a Hub snapshot, for instance). It converts two checkpoints:

- `"sedd-small"` (`louaaron/sedd-small`: `config.json` and `pytorch_model.bin`) into `SEDD`. Every tensor keeps its name and its bits. It takes no options ([what is read and checked](mdlm-and-sedd.md#sedd)).
- `"elf-b"` (`embedded-language-flows/ELF-B-owt-torch`: `config.yml` and `checkpoint_95085`) into `ELF`. The moving average `ema_params1` is read, and two matrices saved as `(in, out)` are transposed; the T5-small encoder is read from `encoder` (a local copy) or from its source at the pinned revision, with `encoder_options` such as `local_files_only` ([what is read and checked](elf.md)).

Another name raises `ValueError`, which says that the checkpoint is read with `from_pretrained`. MDLM's (`kuleshov-group/mdlm-owt`), UDLM's and Duo's checkpoints and `kuleshov-group/sedd-noeos-owt` are read as they are, with `AutoModel.from_pretrained` after `import dlmkit.models` ([MDLM and SEDD](mdlm-and-sedd.md), [UDLM and Duo](udlm-and-duo.md)). Up to 0.3.0 `convert_checkpoint` read these five and the two above into the `DiffusionLanguageModel` of that release; the results that name it, on the benchmark and validation pages, were made with that function.

Nothing runs code from the checkpoint; the pickle containers (`pytorch_model.bin`, `checkpoint_95085`) are read with `torch.load(weights_only=True)`. The settings are checked field by field, and every tensor of the model must be in the file with its shape and in float32, and no other (missing, unexpected and misshapen tensors raise `ValueError`). SEDD's stored RoPE frequencies are compared with the formula. `save_pretrained` of a converted model writes a directory that `AutoModel.from_pretrained` reads.

```python downloads
from transformers import AutoModel

from dlmkit.models import convert_checkpoint

# Converted once, on the CPU in float32, from the directory of its
# config.json and pytorch_model.bin.
sedd = convert_checkpoint("sedd-small", "path/to/sedd-small")
sedd.save_pretrained("sedd-small-converted")
again = AutoModel.from_pretrained("sedd-small-converted")
```
