<div align="center">

<h1 align="center"><img src="docs/assets/logo/wordmark.svg" alt="DLMKit" width="495"></h1>

**A PyTorch library for diffusion language models, built on the Hugging Face ecosystem.**

[Documentation](https://nishide-dev.github.io/dlmkit/)
· [Get started](docs/index.md)
· [Models](docs/models/index.md)
· [Validation](docs/validation/overview.md)
· [日本語](docs/README-ja.md)

[<img src="docs/assets/readme/python.svg" alt="Python: 3.11+" width="134" height="22">](#supported-versions)
[<img src="docs/assets/readme/built-on.svg" alt="Built on: PyTorch + transformers" width="324" height="22">](#supported-versions)
[<img src="docs/assets/readme/license.svg" alt="License: Apache-2.0" width="188" height="22">](LICENSE)
[<img src="docs/assets/readme/status.svg" alt="Status: alpha" width="144" height="22">](docs/releases/README.md)

<p><img src="docs/assets/readme/band.svg" alt="" width="100%"></p>

</div>

DLMKit covers discrete (masked, uniform) and continuous (Gaussian,
embedding-space) diffusion language models. The network is a transformers
`PreTrainedModel`, and the diffusion method is an object outside it, composed
of a forward process, a parameterization and an objective. The model uses
transformers' saving and loading APIs and integrations, including PEFT,
quantization and `device_map` where supported. See
[Validation](docs/validation/overview.md) for what has been tested.

DLMKit is for researchers who want to try a new method from training, and
for anyone who wants to run, fine-tune or evaluate a published diffusion
language model with reproducible sampling.

## Highlights

- **A model and a method.** The network is a transformers model. The method,
  held outside it, consists of a process, a parameterization and an objective:
  functions such as `mdlm_method` return the method of a model family, and
  `DiffusionMethod` takes the three components you give it.
  [Models and methods](docs/concepts/methods.md)
- **Published models without remote code.** LLaDA, Dream, DiffuCoder,
  Nemotron-Labs-Diffusion, DiffusionGemma (text only), FLUNG, BD3-LMs,
  Nemotron-Labs-Sigma, MDLM, SEDD, ELF, UDLM and Duo weights are read without
  running the publisher's remote code, most of them with transformers'
  `AutoModel.from_pretrained` as they are published.
  [Ports of published models](docs/models/index.md)
- **Samplers outside the model.** Each sampler owns its loop and draws every
  random number from the generator it is given. LLaDA, Dream,
  Nemotron-Labs-Diffusion, Nemotron-Labs-Sigma and FLUNG models also have a
  `generate` that runs their publisher's sampler, and DiffusionGemma has
  transformers' own.
  [Samplers](docs/concepts/samplers.md)
- **Training with the tools you already use.** `method.loss(model, batch)`
  is the loss of a plain loop, and transformers' `Trainer` and Lightning train
  the same model and method through `DiffusionTrainer` and `DiffusionModule`.
  [Data and training](docs/concepts/data-and-training.md)
- **Evaluation that records how each number was produced.** Each result
  keeps the conditions that produced it, such as the sampler, the seed and
  the library versions, and the tasks include likelihood bounds.
  [Evaluation](docs/concepts/evaluation/index.md)
- **A bridge to lm-evaluation-harness.** lm-evaluation-harness can evaluate a
  DLMKit model. [Integrations](docs/concepts/integrations.md)
- **Your own components.** A new process, objective, sampler or network is
  an ordinary class.
  [Try a new method from training](docs/guides/new-method.md)

## Installation

DLMKit needs Python 3.11 or later. Install it from the Git repository at a
release tag:

```bash
pip install "dlmkit-torch @ git+https://github.com/nishide-dev/dlmkit.git@v0.5.1"
pip install "dlmkit-torch[accelerate,peft] @ git+https://github.com/nishide-dev/dlmkit.git@v0.5.1"
```

The distribution is named `dlmkit-torch`; the package to import is `dlmkit`.

The release workflow of 0.5.1 also attempts to upload DLMKit to PyPI. Once the
[project page](https://pypi.org/project/dlmkit-torch/) lists it, these commands work too:

```bash
uv add dlmkit-torch                          # in a uv project
pip install dlmkit-torch                     # or with pip
pip install "dlmkit-torch[accelerate,peft]"  # with extras
```

On Linux, PyPI's torch is a CUDA build of several gigabytes with its libraries. For
another build, such as CPU only, install torch from
[PyTorch's index](https://pytorch.org/get-started/locally/) first, or in a uv
project set [the index of torch](https://docs.astral.sh/uv/guides/integration/pytorch/).

Optional features are extras: `accelerate`, `lightning`, `peft`, `datasets`,
`lm-eval` and `mauve`. [Installation](docs/index.md#installation)
says what each one enables. The extra `mauve` installs `mauve-text`, which is
licensed GPL-3.0 ([Licensing](docs/licensing.md#optional-dependencies)).

## Quick start

A tiny MDLM model and its method: one training step and one sampling run. It
runs on the CPU in seconds and downloads nothing.

```python
import torch

from dlmkit.methods import mdlm_method
from dlmkit.models import MDLM, MDLMConfig
from dlmkit.objectives import MDLMObjective
from dlmkit.samplers import ConfidenceUnmaskingSampler
from dlmkit.schedules import UniformTimeSampler

# The network of MDLM at a tiny size: a transformers model.
config = MDLMConfig(
    vocab_size=64, hidden_dim=32, n_blocks=2, n_heads=2, cond_dim=16, model_length=16
)
model = MDLM(config)

# The method, outside the model: masked diffusion, the SUBS parameterization
# and the MDLM objective, here with a time sampler of our own choice. Without
# objective=, mdlm_method uses MDLM's own settings.
time_sampler = UniformTimeSampler(low_discrepancy=False)
objective = MDLMObjective(time_sampler)
method = mdlm_method(mask_token_id=63, objective=objective)

# One training step.
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
batch = {"input_ids": torch.randint(0, 63, (4, 16))}
generator = torch.Generator().manual_seed(0)
output = method.loss(model, batch, generator=generator)
loss = output.loss
loss.backward()
optimizer.step()

# Sample with an explicit generator; the prompt stays fixed.
model.eval()
sampler = ConfidenceUnmaskingSampler(num_steps=8)
prompt = batch["input_ids"][:2, :4]
generator = torch.Generator().manual_seed(0)
out = sampler.sample(
    model, method=method, prompt_ids=prompt, seq_len=16, generator=generator
)
print(out.tokens.shape, out.nfe)  # torch.Size([2, 16]) 8
```

A published model is read from its Hub repository, here at the revision whose
outputs were compared with the publisher's; this downloads about 16 GB of
weights for LLaDA-8B-Instruct in bfloat16:

```python downloads
import torch
from transformers import AutoModel, PreTrainedTokenizerFast

import dlmkit.models  # registers DLMKit's classes with AutoModel

# DLMKit's own LLaDAModelLM reads the published safetensors; the publisher's
# code is not run.
repository = "GSAI-ML/LLaDA-8B-Instruct"
revision = "08b83a6feb34df1a6011b80c3c00c7563e963b07"
model = AutoModel.from_pretrained(repository, revision=revision, dtype=torch.bfloat16)
model.to("cuda").eval()

tokenizer = PreTrainedTokenizerFast.from_pretrained(repository, revision=revision)
messages = [{"role": "user", "content": "What is the capital of France?"}]
prompt = tokenizer.apply_chat_template(
    messages, add_generation_prompt=True, return_tensors="pt", return_dict=False
).to(model.device)

# The publisher's sampler, with its default settings.
tokens = model.generate(prompt, max_new_tokens=128)
print(tokenizer.decode(tokens[0, prompt.shape[1] :], skip_special_tokens=True))
```

This example needs a GPU and was not run in this form. On LLaDA's recorded
runs, one of them with the default settings and a similar prompt, `generate`
gave the tokens of the publisher's routine
([evidence](docs/validation/published-ports.md#evidence-llada-8b-instruct)).
[Loading weights](docs/models/loading.md#known-checkpoints) lists the
published checkpoints, each with its method, its sampler and its call of
`generate`; models without a `generate` are sampled with a sampler.

## Documentation

The documentation is published at https://nishide-dev.github.io/dlmkit/,
and the same pages are under [docs/](docs/index.md).

| Topic | Where |
|---|---|
| Installation, supported versions and a first example | [Get started](docs/index.md) |
| Guides: a new method from training, conditioning, swapping one component | [New method](docs/guides/new-method.md), [Conditioning](docs/guides/conditioning.md), [Swap one component](docs/guides/swap-a-component.md) |
| A guide through training, saving, sampling and evaluation, family by family | [Train and sample a model](docs/guides/train-and-sample.md) |
| The design and its reasons | [Concepts](docs/concepts/index.md), [Models and methods](docs/concepts/methods.md) |
| Published models and loading their weights | [Models](docs/models/index.md), [Loading weights](docs/models/loading.md) |
| Tasks, likelihood bounds and records | [Evaluation](docs/concepts/evaluation/index.md) |
| What was compared with what, and what is not verified | [Validation](docs/validation/overview.md) |
| Licences of DLMKit and of the weights and data it reads | [Licensing](docs/licensing.md) |
| What each version contains | [Release notes](docs/releases/README.md) |

## Supported versions

Python 3.11+, torch 2.7+ and transformers 5.24.0+. The extras' lower bounds
and what CI checks are in [Supported versions](docs/index.md#supported-versions).

## Development

[Development](docs/development.md) covers the setup with uv, the checks
before each commit, the tests and building the documentation site.

## License

Apache-2.0 ([LICENSE](LICENSE)). The weights DLMKit can read have their own
licences, and DiffuCoder's are for non-commercial research only; see
[Licensing](docs/licensing.md).
