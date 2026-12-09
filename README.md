# DLMKit

[日本語](docs/README-ja.md) · [Documentation](https://nishide-dev.github.io/dlmkit/)

**Diffusion language models from swappable components, on the Hugging Face
ecosystem.**

DLMKit is a PyTorch library for discrete (masked, uniform) and continuous
(Gaussian, embedding-space) diffusion language models. A method is a
composition of components (a forward process, a network, a parameterization
and an objective) held in one transformers `PreTrainedModel`, so one
component can be swapped in one line while the rest stays fixed, and saving,
loading, the Hub, PEFT, quantization and `device_map` work as they do for any
transformers model. It is for researchers who want to try a new method from
training, and for anyone who wants to run, fine-tune or evaluate a published
diffusion language model with explicit, reproducible sampling.

## Highlights

- **One model, swappable components.** `DiffusionLanguageModel` holds the
  components with one `config.json` and computes the loss inside `forward`;
  `model.swap(...)` replaces one of them and the saved configuration follows.
  Presets build MDLM, SEDD, ELF and block diffusion (BD3-LMs).
  [Model structure](docs/concepts/model.md)
- **Published models without remote code.** `from_pretrained` and
  `load_published` read the publishers' safetensors into DLMKit's own ports
  of their networks: LLaDA, Dream, DiffuCoder, Nemotron-Labs-Diffusion
  (network only) and the BD3-LM checkpoints. `convert_checkpoint` reads the
  published MDLM, SEDD and ELF weights.
  [Ports of published models](docs/models/index.md)
- **Samplers outside the model.** Masked and interpolating ancestral
  sampling, confidence unmasking, block diffusion, SEDD's analytic sampler,
  Gaussian ancestral and probability-flow ODE sampling, ELF's, and the LLaDA
  and Dream routines. Each takes an explicit `torch.Generator`;
  `model.generate` hands the call to the preset's default, and a step form
  shaped like a Diffusers scheduler gives the same tokens under a generic
  loop. [Samplers](docs/concepts/samplers.md)
- **Training with the tools you already use.** A plain PyTorch loop,
  transformers' `Trainer` (no subclass) or the Lightning module
  `DiffusionLanguageModule`, with per-step seeds, a moving average of the
  weights, resumable training and evaluation on a schedule; LoRA through
  PEFT. [Data and training](docs/concepts/data-and-training.md)
- **Evaluation that records how each number was produced.** `evaluate`
  stores the metrics with the sampler, the number of model calls, the seed,
  the model and the library versions. Likelihood bounds for masked and block
  diffusion, for a sampler's finite-step chain and for models that output a
  score; generative perplexity with a pinned GPT-2 Large scorer; tasks such
  as Sudoku, Countdown and HumanEval infilling.
  [Evaluation](docs/concepts/evaluation/index.md)
- **Bridges to the ecosystem.** A DLMKit sampler as the scheduler of
  Diffusers' `LLaDA2Pipeline`, Diffusers' text schedulers driving a DLMKit
  model, and a model class for lm-evaluation-harness.
  [Integrations](docs/concepts/integrations.md)
- **Your own components.** Write a process, parameterization, objective or
  sampler as a registered component, or a network as a transformers model,
  and share a model that holds them, with their code, through transformers'
  custom-code mechanism. [Try a new method from training](docs/guides/new-method.md)

## Installation

DLMKit needs Python 3.11 or later. It is not on a package index: install it
from the Git repository at a release tag.

```bash
pip install "dlmkit @ git+https://github.com/nishide-dev/dlmkit.git@v0.2.7"
pip install "dlmkit[accelerate,peft] @ git+https://github.com/nishide-dev/dlmkit.git@v0.2.7"
```

The required dependencies are torch, transformers, safetensors and
huggingface_hub. Optional features are extras, imported only when used:
`accelerate` (transformers' `Trainer`, `device_map`), `lightning`, `peft`,
`datasets`, `diffusers` and `lm-eval`. See
[Installation](docs/index.md#installation) for what each one enables.

## Quick start

A tiny MDLM model, built from a preset with one component swapped, trained
for one step and sampled from. It runs on the CPU in seconds and downloads
nothing.

```python
import torch

from dlmkit.models import DiffusionLanguageModel, mdlm_config
from dlmkit.objectives import MDLMObjective
from dlmkit.samplers import ConfidenceUnmaskingSampler
from dlmkit.schedules import UniformTimeSampler

# MDLM at a tiny size: a DDiT network, masked diffusion, the SUBS
# parameterization and the MDLM objective, in one transformers model.
model = DiffusionLanguageModel(
    mdlm_config(vocab_size=64, hidden_size=32, num_layers=2, num_heads=2)
)

# A variant: swap exactly one component (here the objective's time sampler);
# the configuration that save_pretrained writes follows.
model.swap(objective=MDLMObjective(UniformTimeSampler(low_discrepancy=False)))

# One training step: the loss is computed inside forward.
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
batch = torch.randint(0, 63, (4, 16))
model(input_ids=batch, generator=torch.Generator().manual_seed(0)).loss.backward()
optimizer.step()

# Sample outside the model, with an explicit generator; the prompt stays fixed.
out = model.generate(
    sampler=ConfidenceUnmaskingSampler(num_steps=8),
    prompt_ids=batch[:2, :4],
    seq_len=16,
    generator=torch.Generator().manual_seed(0),
)
print(out.tokens.shape, out.nfe)  # torch.Size([2, 16]) 8
```

A published model is read by name at a pinned revision. This downloads the
weights (about 16 GB for LLaDA-8B-Instruct in bfloat16):

```python downloads
import torch

from dlmkit.models import load_published

# DLMKit's port of LLaDA's network reads the published safetensors; the
# publisher's code is not run.
model = load_published("llada-8b-instruct", dtype=torch.bfloat16)
print(model.checkpoint_origin)  # the commit read, and whether it is verified
```

[LLaDA and Dream](docs/models/llada-and-dream.md#generation) continues this
example with the tokenizer, the chat template and generation.

## Documentation

The documentation is published at https://nishide-dev.github.io/dlmkit/;
the same pages are under [docs/](docs/index.md).

| Topic | Where |
|---|---|
| Installation, supported versions and a first example | [Get started](docs/index.md) |
| Trying a new method: write a component, train, evaluate, share | [Try a new method from training](docs/guides/new-method.md) |
| Conditioning on an input besides the tokens | [Train a conditional method](docs/guides/conditioning.md) |
| Changing one component and comparing variants fairly | [Swap one component](docs/guides/swap-a-component.md) |
| The design and its reasons | [Concepts](docs/concepts/index.md) |
| Published models and loading their weights | [Models](docs/models/index.md), [Loading weights](docs/models/loading.md) |
| Tasks, likelihood bounds and records | [Evaluation](docs/concepts/evaluation/index.md) |
| What was compared with what, and what is not verified | [Validation](docs/validation.md) |
| Licences of DLMKit and of the weights and data it reads | [Licensing](docs/licensing.md) |
| What each version contains | [Release notes](docs/releases/README.md) |

## Status and roadmap

DLMKit is alpha software. The current release is 0.2.7
([release notes](docs/releases/v0.2.7.md)), and the API may still change in
later 0.x releases. "Validated" in these documents means compared with a
recorded reference or with a publisher's network or routine under stated
conditions. CI checks on the CPU that the components, networks and samplers
reproduce recorded reference outputs on tiny models; for most of the
published checkpoints, the ports were compared with the publishers' networks
(and, for LLaDA and Dream, their generation routines) in local runs with the
published weights. [Validation](docs/validation.md) lists each comparison,
which checkpoints it covers, and what is not verified.

Planned directions:

- Block decoding with a cached clean prefix, which the
  Nemotron-Labs-Diffusion generation routine needs.
- Public building blocks for structured methods written by users, such as
  two-stream states and methods without a diffusion time.
- An option to weight the training loss by tokens across batches, under
  consideration.
- Opening the repository to the public.

## Supported versions

Python 3.11 or later, torch 2.7 or later and transformers 5.18.0 or later;
the extras' lower bounds and what CI checks are in
[Supported versions](docs/index.md#supported-versions).

## Development

Contributions start from [Development](docs/development.md): setting up the
repository with uv, the checks run before each commit, the tests (including
the documentation's examples) and building the documentation site.

## License

Apache-2.0. See [LICENSE](LICENSE). The weights DLMKit can read have their
own licences (DiffuCoder's are for non-commercial research only); see
[Licensing](docs/licensing.md).
