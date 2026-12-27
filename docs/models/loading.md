# Loading weights

This page describes the entry points that read weights (DLMKit's own saved models and publishers' checkpoints) and how a publisher's checkpoint is recognised and read. It is for anyone who loads a published model.

## Loading

```python downloads
import torch
from transformers import PreTrainedTokenizerFast

from dlmkit.models import DiffusionLanguageModel

# A publisher's repository, recognised from its config.json; the latest files.
model = DiffusionLanguageModel.from_pretrained(
    "GSAI-ML/LLaDA-8B-Instruct", dtype=torch.bfloat16
)
# The same repository at its pinned revision (the table below): the files whose
# outputs were compared with the publisher's.
pinned = DiffusionLanguageModel.from_pretrained(
    "GSAI-ML/LLaDA-8B-Instruct",
    revision="08b83a6feb34df1a6011b80c3c00c7563e963b07",
    dtype=torch.bfloat16,
)
assert pinned.checkpoint_origin.verified
tokenizer = PreTrainedTokenizerFast.from_pretrained(
    "GSAI-ML/LLaDA-8B-Instruct", revision=pinned.checkpoint_origin.commit
)
messages = [{"role": "user", "content": "What is the capital of France?"}]
prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
```

There are three entry points for weights:

- `DiffusionLanguageModel.from_pretrained(source, ...)` reads DLMKit's own saved models and any publisher's checkpoint of a ported family, from the Hub or a local directory (the next subsection). As in transformers, a repository id is the name of the weights; no function takes a shorter name.
- transformers' `AutoModel.from_pretrained(source, ...)`, after `import dlmkit.models`, reads the publishers' checkpoints and the saved models of [the families with the publishers' names](../concepts/plain-models.md#the-families) into those classes, which hold the network alone. This is also how MDLM's, UDLM's and Duo's checkpoints and `sedd-noeos-owt` are read, which `DiffusionLanguageModel.from_pretrained` does not read. DiffusionGemma is transformers' own class ([its section](../concepts/plain-models.md#diffusiongemma-transformers-model-in-a-wrapper)).
- `convert_checkpoint` converts the two published checkpoints that transformers cannot read as they are, `sedd-small` and `elf-b`, into the publisher-named classes ([Loading published weights that need conversion](#loading-published-weights-that-need-conversion)).

### Known checkpoints

The table lists the 39 published checkpoints that DLMKit reads, each pinned to a full commit, with the class that holds the network and the method and the sampler that go with it. DLMKit does not choose them: the model that is loaded holds the network alone, and the caller builds the method and the sampler from `dlmkit.methods`. Take both from the row. A wrong choice is often not refused: another method can bind, and sampling then returns plausible tokens ([Binding](../concepts/plain-models.md#binding) says what is checked).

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
    method.bind(model.eval()),
    batch_size=1,
    seq_len=1024,
    generator=torch.Generator().manual_seed(0),
)
```

| Name | Repository | Pinned revision | Loaded with | Model | Method | Sampler | Composed model output-validated |
|---|---|---|---|---|---|---|---|
| `llada-8b-base` | `GSAI-ML/LLaDA-8B-Base` | `0f2787f2d87eac5eed8a087d5ecd24277e6255b2` | `AutoModel` | `LLaDAModelLM` | `llada_method()` | `llada_sampler()` | yes |
| `llada-8b-instruct` | `GSAI-ML/LLaDA-8B-Instruct` | `08b83a6feb34df1a6011b80c3c00c7563e963b07` | `AutoModel` | `LLaDAModelLM` | `llada_method()` | `llada_sampler()` | yes |
| `llada-1.5` | `GSAI-ML/LLaDA-1.5` | `84346fd91ba60252d260022201ad6fc5a3468fb2` | `AutoModel` | `LLaDAModelLM` | `llada_method()` | `llada_sampler()` | yes |
| `dream-v0-base-7b` | `Dream-org/Dream-v0-Base-7B` | `6572adb5535263e4d1a337b56942ba48b6dee2a9` | `AutoModel` | `DreamModel` | `dream_method()` | `dream_sampler()` | yes |
| `dream-v0-instruct-7b` | `Dream-org/Dream-v0-Instruct-7B` | `05334cb9faaf763692dcf9d8737c642be2b2a6ae` | `AutoModel` | `DreamModel` | `dream_method()` | `dream_sampler()` | yes |
| `diffucoder-7b-base` | `apple/DiffuCoder-7B-Base` | `a2c33054cbe99b9ab7af074f09b1d13943157ff1` | `AutoModel` | `DreamModel` | `dream_method()` | `diffucoder_sampler()` | no |
| `diffucoder-7b-instruct` | `apple/DiffuCoder-7B-Instruct` | `4fdd4580064ca5d11808069ce78f88d068753c96` | `AutoModel` | `DreamModel` | `dream_method()` | `diffucoder_sampler()` | no |
| `diffucoder-7b-cpgrpo` | `apple/DiffuCoder-7B-cpGRPO` | `98bc42bfd871eeec92fd0a8439ab34f75b405204` | `AutoModel` | `DreamModel` | `dream_method()` | `diffucoder_sampler()` | yes |
| `nemotron-labs-diffusion-3b-base` | `nvidia/Nemotron-Labs-Diffusion-3B-Base` | `4bd78816ba988ca8b71b8f432b00b682572b236c` | `AutoModel` | `NemotronLabsDiffusionModel` | `nemotron_diffusion_method()` | `nemotron_diffusion_sampler(eos_token_id=2, pad_token_id=2)` | no |
| `nemotron-labs-diffusion-3b-instruct` | `nvidia/Nemotron-Labs-Diffusion-3B` | `0d51902da1f8869f83413ce642fab402fa5641e0` | `AutoModel` | `NemotronLabsDiffusionModel` | `nemotron_diffusion_method()` | `nemotron_diffusion_sampler()` | no |
| `nemotron-labs-diffusion-8b-base` | `nvidia/Nemotron-Labs-Diffusion-8B-Base` | `59ff0ffee284112fc6ccf37493ced41a11031434` | `AutoModel` | `NemotronLabsDiffusionModel` | `nemotron_diffusion_method()` | `nemotron_diffusion_sampler(eos_token_id=2, pad_token_id=2)` | no |
| `nemotron-labs-diffusion-8b-instruct` | `nvidia/Nemotron-Labs-Diffusion-8B` | `16c67f0560b912e93e0cabb6e0c4f5c3086d95fc` | `AutoModel` | `NemotronLabsDiffusionModel` | `nemotron_diffusion_method()` | `nemotron_diffusion_sampler()` | yes |
| `nemotron-labs-diffusion-14b-base` | `nvidia/Nemotron-Labs-Diffusion-14B-Base` | `ca30a6db6274c0b01d4eb21e6f1cb28222ea0c63` | `AutoModel` | `NemotronLabsDiffusionModel` | `nemotron_diffusion_method()` | `nemotron_diffusion_sampler(eos_token_id=2, pad_token_id=2)` | no |
| `nemotron-labs-diffusion-14b-instruct` | `nvidia/Nemotron-Labs-Diffusion-14B` | `f8c3e2c078e193599b8882d965b1001c456ba738` | `AutoModel` | `NemotronLabsDiffusionModel` | `nemotron_diffusion_method()` | `nemotron_diffusion_sampler()` | no |
| `mdlm-owt` | `kuleshov-group/mdlm-owt` | `d0958fa851335ece6c15260ce0025f030673c0fb` | `AutoModel` | `MDLM` | `mdlm_method(mask_token_id=50257)` | `mdlm_sampler()` | - |
| `bd3lm-owt-block-size4` | `kuleshov-group/bd3lm-owt-block_size4` | `6c644588fb54b81052e5bb9f059408a16d6d63ec` | `AutoModel` | `BD3LM` | `bd3lm_method(mask_token_id=50257, block_size=4, time_range=model.time_range())` | `bd3lm_sampler(block_size=4)` | yes |
| `bd3lm-owt-block-size8` | `kuleshov-group/bd3lm-owt-block_size8` | `a3a72f0c67993b60a53fd09e85374b777b409f98` | `AutoModel` | `BD3LM` | `bd3lm_method(mask_token_id=50257, block_size=8, time_range=model.time_range())` | `bd3lm_sampler(block_size=8)` | yes |
| `bd3lm-owt-block-size16` | `kuleshov-group/bd3lm-owt-block_size16` | `70129eacd09fe73158c81e46e9f4041d1c521ef6` | `AutoModel` | `BD3LM` | `bd3lm_method(mask_token_id=50257, block_size=16, time_range=model.time_range())` | `bd3lm_sampler(block_size=16)` | yes |
| `bd3lm-owt-block-size1024-pretrain` | `kuleshov-group/bd3lm-owt-block_size1024-pretrain` | `745abdce30b29e338dc50467422cf70a4e69cfd0` | `AutoModel` | `BD3LM` | `bd3lm_method(mask_token_id=50257, block_size=1024, time_range=model.time_range())` | `bd3lm_sampler(block_size=1024)` | yes |
| `sedd-small` | `louaaron/sedd-small` | `bf0d9f70a1617e52b452d181f6734cd7ecffc20b` | `convert_checkpoint` | `SEDD` | `sedd_method(mask_token_id=50257, time_range=None)` | `sedd_sampler()` | - |
| `sedd-noeos-owt` | `kuleshov-group/sedd-noeos-owt` | `96e01180f8b5eb37515bc052911f0c05dd7e54f4` | `AutoModel` | `BD3LM` | `sedd_method(mask_token_id=50257, time_range=model.time_range())` | `sedd_sampler()` | - |
| `udlm-lm1b` | `kuleshov-group/udlm-lm1b` | `00dfee2a0578719ea93739884173d4393906a8fd` | `AutoModel` | `UDLM` | `udlm_method(vocab_size=30522)` | `udlm_sampler()` | - |
| `duo` | `s-sahoo/duo` | `ef8ad7a25a4bf9624306230913dd7ae5cb2a00bd` | `AutoModel` | `DUO` | `duo_method(vocab_size=50258)` | `duo_sampler()` | - |
| `duo-distilled` | `s-sahoo/duo-distilled` | `08ee71faabfc0e2eaaa6cb1833ed3a486931ef2b` | `AutoModel` | `DUO` | `duo_method(vocab_size=50258)` | `duo_distilled_sampler()` | - |
| `elf-b` | `embedded-language-flows/ELF-B-owt-torch` | `146f84133c1389bfd4ef47f14ec7a955da22faa7` | `convert_checkpoint` | `ELF` | `elf_method()` | `elf_sampler()` | - |
| `diffusiongemma-26b-a4b-it` | `google/diffusiongemma-26B-A4B-it` | `f7f5b7f5fa82ffc52addd066915886d497f5517b` | `DiffusionGemmaWrapper` | `DiffusionGemmaForBlockDiffusion` | `diffusion_gemma_method()` | `diffusion_gemma_sampler()` | yes |
| `flung-8b` | `black-forest-labs/flung-8b` | `38e2406e4850e04e78f2032a7ad4c07e57ce81fe` | `AutoModel` | `FlungModel` | `flung_8b_method()` | `flung_8b_sampler()` | yes |
| `nemotron-labs-sigma-8b` | `nvidia/Nemotron-Labs-Sigma-8B` | `1ce07d33fb6af06b6d2bf8a60decd360f114caa8` | `AutoModel` | `NemotronLabsSigmaModel` | `nemotron_sigma_method()` | `nemotron_sigma_sampler()` | no |
| `nemotron-labs-sigma-8b-instruct` | `nvidia/Nemotron-Labs-Sigma-8B-instruct` | `cd032e1bb5e3890d285b0e30ea189ebd1f889f12` | `AutoModel` | `NemotronLabsSigmaModel` | `nemotron_sigma_method()` | `nemotron_sigma_sampler()` | yes |
| `nemotron-labs-sigma-3b` | `nvidia/Nemotron-Labs-Sigma-3B` | `a1ce62ecb9fcc25e5cfba7eff81e3e6ee5173ebd` | `AutoModel` | `NemotronLabsSigmaModel` | `nemotron_sigma_method()` | `nemotron_sigma_sampler()` | no |
| `nemotron-labs-sigma-3b-instruct` | `nvidia/Nemotron-Labs-Sigma-3B-instruct` | `82ec3a7ae90ae4b9d50311ae9cc055202b7d0f30` | `AutoModel` | `NemotronLabsSigmaModel` | `nemotron_sigma_method()` | `nemotron_sigma_sampler()` | no |
| `nemotron-labs-sigma-distill-8b-nfe2` | `nvidia/Nemotron-Labs-Sigma-distill-8B-nfe2` | `22b79cc558b90af79c259b811a56f28ee52addb3` | `AutoModel` | `NemotronLabsSigmaModel` | `nemotron_sigma_method()` | `nemotron_sigma_distilled_sampler(steps=2)` | no |
| `nemotron-labs-sigma-distill-8b-nfe4` | `nvidia/Nemotron-Labs-Sigma-distill-8B-nfe4` | `a0d7c889d6087e293857748b5a18c7ce37ed2f10` | `AutoModel` | `NemotronLabsSigmaModel` | `nemotron_sigma_method()` | `nemotron_sigma_distilled_sampler(steps=4)` | yes |
| `nemotron-labs-sigma-distill-8b-nfe8` | `nvidia/Nemotron-Labs-Sigma-distill-8B-nfe8` | `f97bbf6d2d333296241a5587cb03568f6a0e944a` | `AutoModel` | `NemotronLabsSigmaModel` | `nemotron_sigma_method()` | `nemotron_sigma_distilled_sampler(steps=8)` | no |
| `nemotron-labs-sigma-distill-8b-nfe16` | `nvidia/Nemotron-Labs-Sigma-distill-8B-nfe16` | `46fc66b26da987151c54697630c33d3ff4b8b4f9` | `AutoModel` | `NemotronLabsSigmaModel` | `nemotron_sigma_method()` | `nemotron_sigma_distilled_sampler(steps=16)` | no |
| `nemotron-labs-sigma-distill-3b-nfe2` | `nvidia/Nemotron-Labs-Sigma-distill-3B-nfe2` | `851fe8c57132f57efd2c90e9f0c787558cb47eeb` | `AutoModel` | `NemotronLabsSigmaModel` | `nemotron_sigma_method()` | `nemotron_sigma_distilled_sampler(steps=2)` | no |
| `nemotron-labs-sigma-distill-3b-nfe4` | `nvidia/Nemotron-Labs-Sigma-distill-3B-nfe4` | `c57bed9b80e3630c8f11f7c6e0df80884e9279b3` | `AutoModel` | `NemotronLabsSigmaModel` | `nemotron_sigma_method()` | `nemotron_sigma_distilled_sampler(steps=4)` | no |
| `nemotron-labs-sigma-distill-3b-nfe8` | `nvidia/Nemotron-Labs-Sigma-distill-3B-nfe8` | `7aba5fd3190b026e21ac7864d27010ac2b4590cd` | `AutoModel` | `NemotronLabsSigmaModel` | `nemotron_sigma_method()` | `nemotron_sigma_distilled_sampler(steps=8)` | no |
| `nemotron-labs-sigma-distill-3b-nfe16` | `nvidia/Nemotron-Labs-Sigma-distill-3B-nfe16` | `82add3b03306c79a5c339a51a8534abd3c96ab37` | `AutoModel` | `NemotronLabsSigmaModel` | `nemotron_sigma_method()` | `nemotron_sigma_distilled_sampler(steps=16)` | no |

- **Loaded with.** `AutoModel`: `AutoModel.from_pretrained(repository, revision=...)` after `import dlmkit.models`. `DiffusionGemmaWrapper`: transformers' own `DiffusionGemmaForBlockDiffusion.from_pretrained(repository, revision=...)`, then `DiffusionGemmaWrapper(upstream)`; `AutoModel` would leave out the output layer. `convert_checkpoint`: `convert_checkpoint(name, directory)` on a local copy of the files, once ([below](#loading-published-weights-that-need-conversion)). Without `revision`, transformers reads the latest files.
- **Model.** The publisher-named class. `DreamModel` is the one that `AutoModel` returns for these files; the `DreamModel` of `dlmkit.models` is still the composed model's network ([Dream and DiffuCoder](../concepts/plain-models.md#dream-and-diffucoder-under-the-publishers-names)).
- **Method and sampler.** The presets of `dlmkit.methods`; [their table](../concepts/plain-models.md#the-method) gives the components and the settings of each. `model.time_range()` is read from the loaded model, before it is cast to another dtype. What the configurations of the files do not say, so that a wrong choice is not detected:
  - the mask token 50257 of MDLM, BD3-LM and SEDD (`bind` refuses only an id outside the vocabulary);
  - that a checkpoint is a DiffuCoder one: its class and the network's settings are Dream's, and only the sampler differs;
  - that `duo-distilled` is the distilled model: its class, settings and method are those of `duo`, and only the sampler differs.
- **The end-of-sequence id** of the Nemotron-Labs-Diffusion Base models is 2, and the preset's default, 11, is that of the Instruct models ([why it matters](../concepts/plain-models.md#the-end-of-sequence-id-of-the-base-models)).
- **The last column** is about the composed model that `DiffusionLanguageModel.from_pretrained` reads, not about the class of the row. "yes": the outputs of exactly these files were compared with the publisher's and met the comparison's criterion ([Validation](../validation/overview.md)). "no": the checkpoint is read with the same port, but its outputs were not compared. "-": `DiffusionLanguageModel.from_pretrained` does not read it. Which files were read into the publisher-named classes, and what was compared, is in [The published weights](../concepts/plain-models.md#the-published-weights); for a row that is not named there, no run with its class is recorded.

The table is the data of `tests/models/published_checkpoints.json`, and a test compares the two row by row. Other tests build the method and the sampler of every row and check that they accept a small random model of the class; they read no published file.

**With `DiffusionLanguageModel.from_pretrained`.** It knows the 32 rows whose last column is "yes" or "no". Without `revision`, it reads the latest files, as transformers does; pass the pinned revision to read the files listed here. When the repository is read at its pinned revision (from its root safetensors, without `subfolder` or `variant`), `checkpoint_origin.checkpoint` holds the name in the first column, and `checkpoint_origin.verified` is true when the last column says yes. Unless `config=` or `preset=` is given, a known repository read at any revision gets its own preset when that revision's `config.json` is recognised as the corresponding published format (`checkpoint_origin.method` is then `"repository"`): `llada`, `dream`, `diffucoder` (the three DiffuCoder checkpoints), `nemotron_diffusion`, `bd3lm`, `diffusion_gemma`, `flung_8b` or `nemotron_sigma`. A test compares these rows with the data that `from_pretrained` reads (`PublishedFormat.checkpoints`).

The weights of the DiffuCoder checkpoints are licensed for non-commercial research only, and those of FLUNG 8B for non-commercial use only (CC BY-NC 4.0); the Nemotron-Labs-Sigma checkpoints are under NVIDIA's open model licence ([Licensing](../licensing.md#weights-dlmkit-can-load)). The BD3-LM checkpoints ship no tokenizer: read GPT-2's (`GPT2TokenizerFast`, `openai-community/gpt2`) (["BD3-LMs"](bd3lm.md)).

DiffusionGemma is read text only, into `DiffusionGemmaModel` ([the DiffusionGemma network](../concepts/model.md#calling-a-network)), with the preset `diffusion_gemma_config`, which is for inference only (its loss raises `ValueError`) and has no default sampler (the publisher's generation routine is `DiffusionGemmaSampler`, [Samplers](../concepts/samplers.md#diffusiongemma)). The checkpoint's vision tensors (`model.encoder.vision_tower.*`, `model.encoder.embed_vision.*`) are not loaded: the network class drops them on every load (transformers' `_keys_to_ignore_on_load_unexpected`), and the format's `ignored_keys` is empty. Its outputs were compared with transformers' `DiffusionGemmaForBlockDiffusion` on the published weights in bfloat16 on two GPUs and met the comparison's rule, so the checkpoint is output-validated ([Validation](../validation/published-ports.md#diffusiongemma-against-transformers-diffusiongemmaforblockdiffusion-on-the-published-weights)).

FLUNG 8B is read into `FLUNGModel` ([the FLUNG 8B network](../concepts/model.md#calling-a-network)) and the embedding representation, with the preset `flung_8b_config`, which is for inference only (its loss raises `ValueError`) and whose default sampler is `FLUNGBlockSampler`, the publisher's generation routine ([FLUNG 8B](../concepts/samplers.md#flung-8b)). The checkpoint is output-validated: on the published weights in bfloat16 on one GPU, the network's calls and the generation runs of a registered comparison equal those of the publisher's code bit for bit ([Validation](../validation/published-ports.md#flung-8b-against-the-publishers-code-on-the-published-weights)). Loading and chat generation are on [FLUNG 8B](flung-8b.md). `FLUNGSampler` is not the publisher's routine (it calls the network without the target time, which this network refuses). The format renames the network's tensors into the network and the embedding table (`embed_table.weight`) into the representation (`representation.embedding.weight`); the velocity head (`flow_velocity_head.weight`, `flow_velocity_head.bias`), whose output the publisher's generation never uses with its fixed settings, is the format's `ignored_keys`, so it is not loaded and a model saved with `save_pretrained` has none. The conversion of `config.json` refuses, besides options the network does not implement, fixed generation settings (`sampler_fixed`) and default generation settings (`generation_defaults`) other than the published ones; the repository's `generation_config.json` is not read.

Nemotron-Labs-Sigma (unreleased) is read into `NemotronSigmaModel` with the preset `nemotron_sigma_config`, which is for inference only (its objective, `InferenceOnlyObjective`, raises `ValueError` when the loss is computed) and whose default sampler is `NemotronSigmaSampler`, the publisher's generation (a distilled checkpoint's `config.json` sets its own settings on it; [Nemotron-Labs-Sigma](nemotron-labs-sigma.md#generation)). The four Base and Instruct checkpoints and the eight distilled ones (`distill-*-nfe*`) are known; the self-speculative distilled checkpoints (`distill-spec-*`) are not. Two are output-validated, `nemotron-labs-sigma-8b-instruct` and `nemotron-labs-sigma-distill-8b-nfe4`: on their published weights in bfloat16 on one GPU, the network's calls and the generation runs of a registered comparison equal those of the publisher's code bit for bit ([Validation](../validation/published-ports.md#nemotron-labs-sigma-8b-against-the-publishers-code-on-the-published-weights)). The other ten are read by the same code, but their outputs were not compared; for them the network and the generation were compared with the publisher's code on small configurations with DLMKit's seeded weights on the CPU only. The format renames `encoder.*` to the backbone (`model.*`) and `diffusion_head.*` to `lm_head.*`, and keeps the other tensors' names in the network; the increments of the learned noise schedule (`noise_schedule.increment_values`) and the distilled checkpoints' autoregressive head (`ar_head.weight`), which the publisher's generation does not read (the head serves only its self-speculative decoding), are the format's `ignored_keys`. The checkpoints are sharded behind an index, which transformers reads as usual.

A publisher's checkpoint is read in this order (the details are in the next subsection):

1. The `config.json` of the source is read as JSON at the resolved commit (`PreTrainedConfig.get_config_dict`; `auto_map` is not followed).
2. It is mapped to the configuration of the port's network by the format's conversion function (defined in or imported by each model's `published.py`). Every field of the configuration is sorted into fields that are read, fields that are rejected unless they hold a value the port implements (ALiBi, biases, tied embeddings, sliding windows, LLaDA's dropout rates and so on), and fields that are ignored because they do not concern the network (versions, `auto_map`, training precision, the initialisation of new weights and so on); a field in none of these is also rejected with `ValueError`. The sorting is given in each function's docstring.
3. The model's configuration is built with the preset (below), and the safetensors are read by transformers' `from_pretrained` with the format's `key_mapping` and `use_safetensors=True`. transformers' loading is used as it is: construction on the meta device, `dtype`, `device_map`, quantization, sharded files, the Hub cache, `revision`, `token`. Pickle files are not opened.
4. Any missing or unexpected key raises `ValueError` (transformers initialises missing weights randomly, with only a warning); transformers itself refuses a mismatched shape. The exceptions are the format's `ignored_keys` and the keys a network class tells transformers to ignore (`DiffusionGemmaModel`'s vision tensors, above).
5. With `output_loading_info=True`, `(model, info)` is returned, as transformers' `from_pretrained` does (`info` holds `missing_keys`, `unexpected_keys`, `mismatched_keys`, `error_msgs`, and `checkpoint_origin`).

Without `dtype`, transformers' default `"auto"` applies (in 5.24.0 and 5.26.0 alike): like `dtype="auto"`, it reads each checkpoint in its saved precision. The distributed precision is bf16, except for DiffuCoder-7B-Base (saved in float16). `dtype=torch.bfloat16` reads a checkpoint converted to bf16 (the precision the publisher's network runs in; for DiffuCoder-7B-Base, a conversion from float16).

`save_pretrained` of a loaded model writes DLMKit's names, and it can be read back with `DiffusionLanguageModel.from_pretrained` alone (the table of dependence on transformers internals in [Dependence on transformers internals](../concepts/internals.md#dependence-on-transformers-internals)).

Tokenizers and chat templates are transformers' own, used as they are; DLMKit adds no text layer. The tokenizers are read with the class in the format's `tokenizer_class`: `PreTrainedTokenizerFast` for LLaDA and Nemotron-Labs-Diffusion, `Qwen2Tokenizer` for Dream, DiffuCoder and FLUNG 8B, `GemmaTokenizer` for DiffusionGemma. For DiffusionGemma and FLUNG 8B, the class is the one their `tokenizer_config.json` names; for DiffusionGemma, whether it gives the publisher's token sequences has not been checked; for FLUNG 8B, `Qwen2Tokenizer` with `apply_chat_template` gave the publisher's token ids (its chat formatting with its tokenizer) for the six prompts and four passages of the comparison on the published weights, and has not been checked on other texts. (`AutoTokenizer` asks whether to run the publisher's code, because of the publishers' `tokenizer_config.json`: LLaDA's `trust_remote_code: true`, Dream's own class `DreamTokenizer` and `auto_map`.) The first two classes, for the checkpoints other than FLUNG 8B, apply the publisher's template with `apply_chat_template` and give the same token sequence as the publisher's tokenizer (the tests marked `published_ports`).

- LLaDA's mask token (126336) is in the vocabulary as `<|mdm_mask|>`, but it is not the tokenizer's `mask_token`; it is referred to by `mask_token_id` in the configuration.
- The mask token of Dream and DiffuCoder is `<|mask|>` (151666), which is the tokenizer's `mask_token`.
- The `pad_token` of the DiffuCoder Instruct and cpGRPO tokenizers is `<|dlm_pad|>` (151667), and left-padded batches are padded with it (the attention mask is passed, so the value of the padding token does not affect the output). These two tokenizers also make `<|im_end|>` a special token.
- LLaDA-8B-Base's tokenizer has the Instruct template, but does not register `<|start_header_id|>`, `<|end_header_id|>` and `<|eot_id|>`, which the template uses, as special tokens (Base is not trained to follow instructions, so it is usually given text as it is).

The entry points side by side (the first downloads LLaDA-8B-Base, about 16 GB in bf16; the others read local files):

```python downloads
import torch
from transformers import AutoModel

from dlmkit.models import DiffusionLanguageModel, convert_checkpoint

# A known repository at its pinned revision, read with its preset.
# LLaDA-8B-Base's outputs at that revision were compared with the publisher's,
# so the files read are verified.
base = DiffusionLanguageModel.from_pretrained(
    "GSAI-ML/LLaDA-8B-Base",
    revision="0f2787f2d87eac5eed8a087d5ecd24277e6255b2",
    dtype=torch.bfloat16,
)
assert base.checkpoint_origin.verified

# A local copy of a publisher's files, or a fine-tune saved in a publisher's
# format: the files describe only the network, so name the method's preset
# (without it, the format's default preset is used and recorded as a guess).
coder = DiffusionLanguageModel.from_pretrained(
    "path/to/diffucoder", preset="diffucoder"
)
print(coder.checkpoint_origin.method)  # "preset"

# A checkpoint under the publisher's names, read as it is into MDLM (importing
# dlmkit.models registered the class).
mdlm = AutoModel.from_pretrained("path/to/mdlm-owt")

# A checkpoint that transformers cannot read: converted once, on the CPU in
# float32, from the directory of its config.json and pytorch_model.bin.
sedd = convert_checkpoint("sedd-small", "path/to/sedd-small")

# One's own model saved with save_pretrained reads back as it is.
sedd.save_pretrained("sedd-small-converted")
again = AutoModel.from_pretrained("sedd-small-converted")
```

## Reading a publisher's checkpoint with `from_pretrained`

Status: implemented (since 0.1.4: the formats, their recognition, the method's precedence and the recorded origin).

```python downloads
import torch
from dlmkit.models import DiffusionLanguageModel

# A Hub repository of a ported family, recognised from its config.json.
model = DiffusionLanguageModel.from_pretrained(
    "GSAI-ML/LLaDA-8B-Instruct", dtype=torch.bfloat16
)
model.checkpoint_origin  # format, source, commit, verified, method, preset

# A DiffuCoder checkpoint in a local directory: Dream's configuration, so the
# method is stated (otherwise the format's default, Dream's, is used).
coder = DiffusionLanguageModel.from_pretrained(
    "path/to/diffucoder", preset="diffucoder"
)
```

`DiffusionLanguageModel.from_pretrained` reads the checkpoint's `config.json` as JSON (`PreTrainedConfig.get_config_dict`; `auto_map` is never followed and no publisher code runs) and decides from its content how to read it. Anything that is not a publisher's checkpoint is read exactly as transformers reads it.

`auto_map` is never followed by `DiffusionLanguageModel.from_pretrained`, whatever the checkpoint (a publisher's or a DLMKit one). A model that a user shares together with the code of their components uses transformers' custom-code mechanism instead ([Share a model that holds your components](../guides/new-method.md#5-share-a-model-that-holds-your-components)): it is loaded with transformers' `AutoModel.from_pretrained(..., trust_remote_code=True)`, which follows that checkpoint's `auto_map` and runs the code copied into it under transformers' trust rules (when the caller passes `trust_remote_code=True`, or leaves it unset and approves transformers' interactive prompt). Its `model_type` is the user's own, so `DiffusionLanguageModel.from_pretrained` refuses it (the last case below), and the user's subclass reads it after the user's module has been imported.

For a Hub repository the revision is first resolved to its commit (`huggingface_hub.resolve_revision`, the Hub or the local cache); `config.json` is read at that commit and the commit is passed on to transformers, so the configuration and the weights come from one commit. When the revision cannot be resolved, nothing is read here, and transformers reads the checkpoint as it would without DLMKit: an ordinary DLMKit checkpoint loads. If transformers' loading fails, its error (of transformers' type) carries a note saying that DLMKit could not resolve the revision of the source and so could not inspect whether it is a publisher's checkpoint, naming the resolution error (its type and message); the resolution error is also set as the cause when transformers' exception has none (transformers' own chain is kept). With `preset=`, the resolution error is raised.

The content of `config.json` decides as follows:

- transformers' own loading, unchanged, for `model_type` `"dlmkit_diffusion_language_model"` (saved with `save_pretrained`) or, when `from_pretrained` is called on a subclass, the `model_type` of the subclass's `config_class` (transformers reads the configuration with that class), a `config.json` without `model_type` (or none), a PEFT adapter directory (detected as transformers detects it, with `adapter_config.json`, when peft is installed), an explicit adapter selection (a non-empty `adapter_kwargs`, including `_adapter_model_path`: nothing is inspected; an empty one, transformers' default, selects nothing and is the same as none), or a `config=` given for a checkpoint of no published format. Reading a publisher's checkpoint as the base model of an adapter is not supported: load the base with `from_pretrained(..., preset=...)` and apply the adapter with peft (`preset=` with an adapter directory or a non-empty `adapter_kwargs` raises `TypeError`).
- A publisher's checkpoint: of the format a `preset=` name belongs to, whatever the checkpoint's `model_type` and `architectures`, or else of the format whose `model_type` and `architectures` it has. An explicit choice wins over recognition, with one exception: a checkpoint whose `model_type` is DLMKit's own already holds its method, and `preset=` raises `TypeError` for it. The publisher's configuration becomes the port's network configuration (the sorting of its fields is in each conversion function's docstring; options the port does not implement raise `ValueError`), a preset builds the composed model around it, and the safetensors are read with the format's `key_mapping` followed by the prefix of the composed model's network. A missing or unexpected tensor raises `ValueError` (transformers alone initialises missing weights at random with only a warning); a tensor of another shape is refused by transformers itself (`RuntimeError`).
- Any other `model_type`, with no `config=`: `ValueError`, naming the `model_type` and `architectures` found and every format that can be read.

A publisher's files describe the network only; the process, the parameterization, the objective and the default sampler are knowledge DLMKit holds. The method is chosen in this order:

1. `config=`: a `DiffusionLanguageModelConfig`, or a path or identifier read as one, as transformers takes `config`; the format's renaming still applies.
2. `preset=`: the name of one of the presets, such as `"diffucoder"`, or a function called with a copy of the converted network configuration as `network=`, which must return a `DiffusionLanguageModelConfig` whose network configuration is the converted one: a preset decides the method, never the network; otherwise `TypeError` or `ValueError` naming the changed fields.
3. The preset of a known repository (the repository passed is one of the format's known checkpoints, at any revision).
4. The format's default preset (its first).

For a publisher's checkpoint without `config=`, or with a configuration object, DLMKit passes a configuration object to transformers (the one built from the preset, or the caller's), so the remaining keyword arguments are treated as transformers treats them alongside a configuration object: they go to the model's constructor, which refuses unknown ones (`output_attentions=True` raises `TypeError`). A `config=` path is passed to transformers as it is, which reads it and treats the keyword arguments as it does for any configuration path. To change configuration attributes of a publisher's checkpoint, pass `config=` (an object or a path) or set them after loading.

`config=` together with `preset=`, `preset=` for a DLMKit checkpoint (whose configuration holds its method: load it and use `model.swap(...)`), and `key_mapping=` for a publisher's checkpoint raise `TypeError`. Preset names are unique across the formats, so a preset name also settles a configuration that two formats claim (which otherwise raises `ValueError`). A fine-tune saved in a publisher's format is recognised when its `model_type` and `architectures` are the publisher's, and then gets the format's default, with the guess recorded; when they were changed or removed, state the preset (`preset="llada"`).

`model.checkpoint_origin` (also `loading_info["checkpoint_origin"]`) is a `CheckpointOrigin`, or None for a DLMKit checkpoint and for a model that was built rather than read:

| Field | Content |
|---|---|
| `format` | The published format's name (`"llada"`, `"dream"`, `"nemotron_diffusion"`, `"bd3lm"`, `"diffusion_gemma"`, `"flung"`) |
| `source` | What was passed to `from_pretrained`, as a string |
| `revision` | The revision passed; None when none was (the latest files are read, as transformers does) |
| `commit` | The commit read, for a Hub repository (the resolved revision); None for a local directory |
| `verified` | True only when `checkpoint` is set and that known checkpoint is output-validated (`KnownCheckpoint.validated`): the outputs of exactly these files were compared with the publisher's and met the comparison's criterion. It is about the files, not the method. A local directory is never verified, even a copy of a checked snapshot; `local_files_only=True` with the repository's name reads the Hub cache and can be verified. A known checkpoint that is not output-validated gets its name in `checkpoint`, its pinned revision and its preset, with `verified` false |
| `subfolder`, `variant` | The `subfolder` and `variant` passed (`""` and None by default) |
| `checkpoint` | The name of the known checkpoint whose files were read ([Known checkpoints](#known-checkpoints)): the source is its Hub repository, the commit read is its pinned revision, and the files are the repository's root safetensors without a variant; None otherwise |
| `method` | `"config"`, `"preset"`, `"repository"` or `"format_default"` |
| `preset` | The preset's name; None for `"config"` and for a preset function that is none of the format's presets |

It is an attribute of the instance and is not written by `save_pretrained`: a saved model may have been fine-tuned, and transformers does not save where a model was read from either (`_name_or_path` is not in the saved `config.json`).

One line is logged at INFO level (logger `"dlmkit.models"`) when the files are not verified or the method is the format's default; nothing is logged when the files are verified (an output-validated known checkpoint) and read with its own preset. No warning is raised.

The formats live in the model subpackages and are listed in `dlmkit/models/__init__.py` (`_PUBLISHED_FORMATS`, module names next to the list of model classes). They are imported the first time a checkpoint that is not DLMKit's is read, so `import dlmkit.models` does not import them (`test_importing_the_models_does_not_import_the_published_formats`). Each `published.py` defines a `FORMAT`, a `PublishedFormat`:

| Field | Content |
|---|---|
| `name` | The format's name |
| `model_types`, `architectures` | The `config.json` is of this format when its `model_type` is one of `model_types` and its `architectures` contain one of these |
| `network_config` | The port's network configuration of a publisher's `config.json` (a dict) |
| `key_mapping` | The publisher's tensor names (regular expressions) and their names in the composed model (a name the port's network gives under `model.` or `lm_head.` is then moved under the composed model's `network.`); a tensor may be renamed into the representation too (FLUNG 8B's embedding table) |
| `presets` | The presets by name; the first is the default |
| `tokenizer_class` | The transformers tokenizer class that reads the publisher's tokenizer without its code |
| `checkpoints` | `KnownCheckpoint(name, repository, revision, preset, validated)`: the known repositories pinned to full commits, each one's preset, and whether its outputs at that commit were compared with the publisher's and met the comparison's criterion (`validated`; a test ties the flag to the presence of reference files in `tests/models/ports/references/`, except for the checkpoints whose recorded comparison did not meet its criterion) |
| `ignored_keys` | Optional, empty by default: the publisher's tensors that are not part of the network, by their exact names in the checkpoint (untouched by `key_mapping`); they are removed from the unexpected tensors before the strict check, and any other unexpected tensor is still refused |
| `checkpoint_tensors`, `check_checkpoint`, `method_options` | Optional, empty and None by default. `checkpoint_tensors`: tensors of the checkpoint that are not weights, read from `model.safetensors` before loading (only those tensors; a load with a `variant`, `use_safetensors=False` or `gguf_file`, or of a checkpoint without `model.safetensors`, is then refused before anything is loaded, so that the file read is the file transformers loads). `check_checkpoint`: refuses a checkpoint whose such tensors the network does not reproduce; it runs on every load of the format, whatever chooses the method (`config=`, a preset's name or function, the repository, the default). `method_options`: turns them and the `config.json` into keyword arguments of the format's presets (by name, by repository or as the default; not a preset function of the caller's, and not when `config=` is given). With the defaults nothing is read or checked and the presets are called without extra arguments |

LLaDA's format has one preset (`llada`) and three checkpoints. The BD3-LM format has one preset (`bd3lm`) and four checkpoints (["BD3-LMs"](bd3lm.md)). Dream and DiffuCoder are one format, because their `config.json` differ only in fields that do not concern the network: its presets are `dream` (the default) and `diffucoder`, and its five checkpoints name theirs. Nemotron-Labs-Diffusion's format has one preset and six checkpoints; its autoregressive mode is the port under a causal attention structure (["Nemotron-Labs-Diffusion (network only)"](nemotron-labs-diffusion.md)). DiffusionGemma's format has one preset (`diffusion_gemma`, inference only) and one checkpoint, output-validated; its conversion reads the text configuration in both forms of the full-attention layers' sizes (`global_head_dim` and `num_global_key_value_heads` as in the published file, or `per_layer_config` as transformers' `save_pretrained` writes it) and ignores the vision settings. FLUNG 8B's format has one preset (`flung_8b`, inference only) and one checkpoint, output-validated. The tables and conversion functions inside the `published.py` modules are not public names; `PublishedFormat`, `KnownCheckpoint` and `CheckpointOrigin` are (`dlmkit.models`).

## Loading published weights that need conversion

`convert_checkpoint(name, path, *, encoder=None, **encoder_options)` converts a published checkpoint that transformers cannot read as it is into the publisher-named model, and returns it in eval mode on the CPU in float32. `path` is the directory that holds the publisher's settings and weights under their published names (a Hub snapshot, for instance). It converts two checkpoints:

- `"sedd-small"` (`louaaron/sedd-small`: `config.json` and `pytorch_model.bin`) into `SEDD`. Every tensor keeps its name and its bits. It takes no options ([what is read and checked](../concepts/plain-models.md#sedd)).
- `"elf-b"` (`embedded-language-flows/ELF-B-owt-torch`: `config.yml` and `checkpoint_95085`) into `ELF`. The moving average `ema_params1` is read, and two matrices saved as `(in, out)` are transposed; the T5-small encoder is read from `encoder` (a local copy) or from its source at the pinned revision, with `encoder_options` such as `local_files_only` ([what is read and checked](../concepts/plain-models.md#elf-under-the-publishers-names)).

Another name raises `ValueError`, which says that the checkpoint is read with `from_pretrained`. MDLM's (`kuleshov-group/mdlm-owt`), UDLM's and Duo's checkpoints and `kuleshov-group/sedd-noeos-owt` are read as they are, with `AutoModel.from_pretrained` after `import dlmkit.models` ([their section](../concepts/plain-models.md#mdlm-bd3-lm-sedd-udlm-and-duo-under-the-publishers-names)). Up to 0.3.0 `convert_checkpoint` read these five and the two above into the composed model; the results that name it, on the benchmark and validation pages, were made with that function.

Nothing runs code from the checkpoint; the pickle containers (`pytorch_model.bin`, `checkpoint_95085`) are read with `torch.load(weights_only=True)`. The settings are checked field by field, and every tensor of the model must be in the file with its shape and in float32, and no other (missing, unexpected and misshapen tensors raise `ValueError`). SEDD's stored RoPE frequencies are compared with the formula. `save_pretrained` of a converted model writes a directory that `AutoModel.from_pretrained` reads.
