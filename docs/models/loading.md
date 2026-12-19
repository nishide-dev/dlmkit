# Loading weights

This page describes the entry points that read weights (DLMKit's own saved models and publishers' checkpoints) and how a publisher's checkpoint is recognised and read. It is for anyone who loads a published model.

## Loading

```python downloads
import torch
from transformers import PreTrainedTokenizerFast

from dlmkit.models import DiffusionLanguageModel, load_published

# A publisher's repository, recognised from its config.json; the latest files.
model = DiffusionLanguageModel.from_pretrained(
    "GSAI-ML/LLaDA-8B-Instruct", dtype=torch.bfloat16
)
# The same checkpoint by name, at its pinned revision (output-validated).
pinned = load_published("llada-8b-instruct", dtype=torch.bfloat16)
tokenizer = PreTrainedTokenizerFast.from_pretrained(
    "GSAI-ML/LLaDA-8B-Instruct", revision=pinned.checkpoint_origin.commit
)
messages = [{"role": "user", "content": "What is the capital of France?"}]
prompt = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
```

There are three entry points for weights:

- `DiffusionLanguageModel.from_pretrained(source, ...)` reads DLMKit's own saved models and any publisher's checkpoint of a ported family, from the Hub or a local directory (the next subsection).
- `load_published(name, **options)` is a table of known checkpoints at pinned revisions: it looks up the repository and the pinned revision and calls `DiffusionLanguageModel.from_pretrained(repository, revision=<pinned revision>, preset=<the checkpoint's preset>, **options)`.
- `convert_checkpoint` reads the seven published checkpoints that are not in transformers' layout ([Loading published weights that need conversion](#loading-published-weights-that-need-conversion)).

`revision` in the `options` of `load_published` replaces the pinned one (the origin is then verified only if the commit read is still the pinned one of an output-validated checkpoint); `preset` in `options` raises `TypeError` (another method is read with `from_pretrained(repository, preset=...)`). Its names are `"llada-8b-base"`, `"llada-8b-instruct"`, `"llada-1.5"`, `"dream-v0-base-7b"`, `"dream-v0-instruct-7b"`, `"diffucoder-7b-base"`, `"diffucoder-7b-instruct"`, `"diffucoder-7b-cpgrpo"` (the repository names in lower case), the six of Nemotron-Labs-Diffusion (`"nemotron-labs-diffusion-{3b,8b,14b}-{base,instruct}"`, ["Nemotron-Labs-Diffusion (network only)"](nemotron-labs-diffusion.md)) and the four of BD3-LMs (`"bd3lm-owt-block-size{4,8,16,1024-pretrain}"`, ["BD3-LMs"](bd3lm.md)). The outputs of eleven of them were compared with the publishers' (`KnownCheckpoint.validated`; LLaDA-8B-Base, LLaDA-8B-Instruct, LLaDA 1.5, Dream-v0-Base-7B, Dream-v0-Instruct-7B, DiffuCoder-7B-cpGRPO, Nemotron-Labs-Diffusion 8B Instruct and the four BD3-LM checkpoints, `docs/validation.md`); the others are known and pinned, read with the same ports, but not output-validated.

`load_published` takes no local files: a positional argument after the name, `weights=` or `encoder=` raises `TypeError` naming `from_pretrained(path, preset=...)` and `convert_checkpoint`, and the seven names of the checkpoints `convert_checkpoint` reads, given alone, raise `ValueError` naming `convert_checkpoint`.

A publisher's checkpoint is read in this order (the details are in the next subsection):

1. The `config.json` of the source is read as JSON at the resolved commit (`PreTrainedConfig.get_config_dict`; `auto_map` is not followed).
2. It is mapped to the configuration of the port's network by the format's conversion function (in each model's `published.py`). Every field of the configuration is sorted into fields that are read, fields that are rejected unless they hold a value the port implements (ALiBi, biases, tied embeddings, sliding windows, LLaDA's dropout rates and so on), and fields that are ignored because they do not concern the network (versions, `auto_map`, training precision, the initialisation of new weights and so on); a field in none of these is also rejected with `ValueError`. The sorting is given in each function's docstring.
3. The model's configuration is built with the preset (below), and the safetensors are read by transformers' `from_pretrained` with the format's `key_mapping` and `use_safetensors=True`. transformers' loading is used as it is: construction on the meta device, `dtype`, `device_map`, quantization, sharded files, the Hub cache, `revision`, `token`. Pickle files are not opened.
4. Any missing or unexpected key raises `ValueError` (transformers initialises missing weights randomly, with only a warning); transformers itself refuses a mismatched shape.
5. With `output_loading_info=True`, `(model, info)` is returned, as transformers' `from_pretrained` does (`info` holds `missing_keys`, `unexpected_keys`, `mismatched_keys`, `error_msgs`, and `checkpoint_origin`).

Without `dtype`, transformers' default `"auto"` applies (in 5.24.0 and 5.26.0 alike): like `dtype="auto"`, it reads each checkpoint in its saved precision. The distributed precision is bf16, except for DiffuCoder-7B-Base (saved in float16). `dtype=torch.bfloat16` reads a checkpoint converted to bf16 (the precision the publisher's network runs in; for DiffuCoder-7B-Base, a conversion from float16).

`save_pretrained` of a loaded model writes DLMKit's names, and it can be read back with `DiffusionLanguageModel.from_pretrained` alone (the table of dependence on transformers internals in [Dependence on transformers internals](../concepts/internals.md#dependence-on-transformers-internals)).

Tokenizers and chat templates are transformers' own, used as they are; DLMKit adds no text layer. The tokenizers are read with the class in the format's `tokenizer_class`: `PreTrainedTokenizerFast` for LLaDA and Nemotron-Labs-Diffusion, `Qwen2Tokenizer` for Dream and DiffuCoder. (`AutoTokenizer` asks whether to run the publisher's code, because of the publishers' `tokenizer_config.json`: LLaDA's `trust_remote_code: true`, Dream's own class `DreamTokenizer` and `auto_map`.) Both classes apply the publisher's template with `apply_chat_template` and give the same token sequence as the publisher's tokenizer (the tests marked `published_ports`).

- LLaDA's mask token (126336) is in the vocabulary as `<|mdm_mask|>`, but it is not the tokenizer's `mask_token`; it is referred to by `mask_token_id` in the configuration.
- The mask token of Dream and DiffuCoder is `<|mask|>` (151666), which is the tokenizer's `mask_token`.
- The `pad_token` of the DiffuCoder Instruct and cpGRPO tokenizers is `<|dlm_pad|>` (151667), and left-padded batches are padded with it (the attention mask is passed, so the value of the padding token does not affect the output). These two tokenizers also make `<|im_end|>` a special token.
- LLaDA-8B-Base's tokenizer has the Instruct template, but does not register `<|start_header_id|>`, `<|end_header_id|>` and `<|eot_id|>`, which the template uses, as special tokens (Base is not trained to follow instructions, so it is usually given text as it is).

The three entry points side by side (the first downloads LLaDA-8B-Base, about 16 GB in bf16; the others read local files):

```python downloads
import torch

from dlmkit.models import DiffusionLanguageModel, convert_checkpoint, load_published

# A known checkpoint by name: its repository at its pinned revision, with its
# preset. LLaDA-8B-Base's outputs at that revision were compared with the
# publisher's, so the files read are verified.
base = load_published("llada-8b-base", dtype=torch.bfloat16)
assert base.checkpoint_origin.verified

# A local copy of a publisher's files, or a fine-tune saved in a publisher's
# format: the files describe only the network, so name the method's preset
# (without it, the format's default preset is used and recorded as a guess).
coder = DiffusionLanguageModel.from_pretrained(
    "path/to/diffucoder", preset="diffucoder"
)
print(coder.checkpoint_origin.method)  # "preset"

# The published research checkpoints of MDLM, SEDD and ELF, which are not in
# transformers' layout: converted on the CPU in float32.
mdlm = convert_checkpoint("mdlm-owt", "path/to/mdlm-owt/model.safetensors")

# One's own model saved with save_pretrained reads back as it is.
mdlm.save_pretrained("mdlm-owt-dlmkit")
again = DiffusionLanguageModel.from_pretrained("mdlm-owt-dlmkit")
```

## Reading a publisher's checkpoint with `from_pretrained`

Status: implemented (since 0.1.4: the formats, their recognition, the method's precedence and the recorded origin). `load_published` reads its names through this path.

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
| `format` | The published format's name (`"llada"`, `"dream"`, `"nemotron_diffusion"`, `"bd3lm"`) |
| `source` | What was passed to `from_pretrained`, as a string |
| `revision` | The revision passed; None when none was (the latest files are read, as transformers does) |
| `commit` | The commit read, for a Hub repository (the resolved revision); None for a local directory |
| `verified` | True only when `checkpoint` is set and that known checkpoint is output-validated (`KnownCheckpoint.validated`): the outputs of exactly these files were compared with the publisher's and met the comparison's criterion. It is about the files, not the method. A local directory is never verified, even a copy of a checked snapshot; `local_files_only=True` with the repository's name reads the Hub cache and can be verified. A known checkpoint that is not output-validated gets its name in `checkpoint`, its pinned revision and its preset, with `verified` false |
| `subfolder`, `variant` | The `subfolder` and `variant` passed (`""` and None by default) |
| `checkpoint` | The name of the known checkpoint whose files were read (the name `load_published` takes): the source is its Hub repository, the commit read is its pinned revision, and the files are the repository's root safetensors without a variant; None otherwise |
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
| `key_mapping` | The publisher's tensor names (regular expressions) and the network's |
| `presets` | The presets by name; the first is the default |
| `tokenizer_class` | The transformers tokenizer class that reads the publisher's tokenizer without its code |
| `checkpoints` | `KnownCheckpoint(name, repository, revision, preset, validated)`: the known repositories pinned to full commits, each one's preset, and whether its outputs at that commit were compared with the publisher's and met the comparison's criterion (`validated`; a test ties the flag to the presence of reference files in `tests/models/ports/references/`, except for the checkpoints whose recorded comparison did not meet its criterion) |
| `ignored_keys` | Optional, empty by default: the publisher's tensors that are not part of the network, by their exact names in the checkpoint (untouched by `key_mapping`); they are removed from the unexpected tensors before the strict check, and any other unexpected tensor is still refused |
| `checkpoint_tensors`, `check_checkpoint`, `method_options` | Optional, empty and None by default. `checkpoint_tensors`: tensors of the checkpoint that are not weights, read from `model.safetensors` before loading (only those tensors; a load with a `variant`, `use_safetensors=False` or `gguf_file`, or of a checkpoint without `model.safetensors`, is then refused before anything is loaded, so that the file read is the file transformers loads). `check_checkpoint`: refuses a checkpoint whose such tensors the network does not reproduce; it runs on every load of the format, whatever chooses the method (`config=`, a preset's name or function, the repository, the default). `method_options`: turns them and the `config.json` into keyword arguments of the format's presets (by name, by repository or as the default; not a preset function of the caller's, and not when `config=` is given). With the defaults nothing is read or checked and the presets are called without extra arguments |

LLaDA's format has one preset (`llada`) and three checkpoints. The BD3-LM format has one preset (`bd3lm`) and four checkpoints (["BD3-LMs"](bd3lm.md)). Dream and DiffuCoder are one format, because their `config.json` differ only in fields that do not concern the network: its presets are `dream` (the default) and `diffucoder`, and its five checkpoints name theirs. Nemotron-Labs-Diffusion's format has one preset and six checkpoints; its causal mode stays `load_published_causal_lm`. The tables and conversion functions inside the `published.py` modules are not public names; `PublishedFormat`, `KnownCheckpoint` and `CheckpointOrigin` are (`dlmkit.models`).

## Loading published weights that need conversion

`convert_checkpoint(name, path, *, encoder=None, **encoder_options)` reads a published checkpoint that is not in transformers' layout into the preset's model, renaming it, and returns it in eval mode on the CPU in float32 (the publishers' checkpoints of the ported families are read with `from_pretrained` and `load_published`, ["Loading"](#loading)). Its names:

- `"mdlm-owt"`: `model.safetensors`.
- `"sedd-small"`: `pytorch_model.bin`.
- `"sedd-noeos-owt"`: two scalars that nothing reads are dropped.
- `"elf-b"`: the moving average `ema_params1` of `checkpoint_95085`; two matrices saved as `(in, out)` are transposed on reading; the T5-small encoder is read from `encoder` (a local copy) or from the source in the configuration, with `encoder_options` such as `local_files_only`.
- `"udlm-lm1b"` (`udlm_config()`), `"duo"` and `"duo-distilled"` (`duo_config()`): `model.safetensors`, renamed as `"mdlm-owt"` (unreleased; `"udlm-lm1b"` and `"duo"` were compared with the publishers' networks on the CPU in float32, with flash-attn's GPU kernels replaced, and `"duo-distilled"` was not; ["UDLM and Duo"](udlm-and-duo.md#agreement-with-the-publishers-code)).

The other names take no options.

Nothing runs code from the checkpoint; the pickle containers (`pytorch_model.bin`, `checkpoint_95085`) are read with `torch.load(weights_only=True)`. The RoPE frequencies the DDiT files hold are required (a DDiT checkpoint without them raises `ValueError`), compared with the formula and then dropped (the network computes them every time). `convert_checkpoint` checks that every parameter of the model receives exactly one tensor of matching shape (missing, unexpected and misshapen tensors raise `ValueError`). `save_pretrained` of a converted model writes DLMKit's names, so it is read back with `from_pretrained` alone, with its loading options.
