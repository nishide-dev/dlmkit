# DLMKit

[日本語](docs/README-ja.md) · [Documentation](https://nishide-dev.github.io/dlmkit/)

**Diffusion language models from swappable components, on the Hugging Face ecosystem.**

DLMKit is a PyTorch library for discrete (masked, uniform) and continuous
(Gaussian, embedding-space) diffusion language models. The network is a
transformers `PreTrainedModel`, and the diffusion method is an object outside
it, composed of a forward process, a parameterization and an objective, so
that one component can be swapped in one line while the rest stays fixed. The
model uses transformers' saving and loading APIs and integrations, including
PEFT, quantization and `device_map` where supported. See [Validation](docs/validation/overview.md) for what
has been tested.
DLMKit is for researchers who want to try a new method from training, and
for anyone who wants to run, fine-tune or evaluate a published diffusion
language model with reproducible sampling.

## Highlights

- **A model and a method, with swappable components.** The method is held
  outside the model, `method.swap(...)` replaces one component, and
  `method.bind(model)` checks that the two fit.
  [Models and methods](docs/concepts/methods.md)
- **Published models without remote code.** LLaDA, Dream, DiffuCoder,
  Nemotron-Labs-Diffusion, DiffusionGemma (text only), FLUNG 8B, BD3-LMs,
  Nemotron-Labs-Sigma, MDLM, SEDD, ELF, UDLM and Duo weights are read without
  running the publisher's remote code, most of them with transformers'
  `AutoModel.from_pretrained` as they are published.
  [Ports of published models](docs/models/index.md)
- **Samplers outside the model.** Each sampler owns its loop and draws every
  random number from the generator it is given.
  [Samplers](docs/concepts/samplers.md)
- **Training with the tools you already use.** `method.loss(model, batch)`
  is the loss of a plain loop, and transformers' `Trainer` and Lightning train
  the same model and method through `DiffusionTrainer` and `DiffusionModule`. [Data and training](docs/concepts/data-and-training.md)
- **Evaluation that records how each number was produced.** Each result
  keeps the conditions that produced it, such as the sampler, the seed and
  the library versions, and the tasks include likelihood bounds.
  [Evaluation](docs/concepts/evaluation/index.md)
- **Bridges to the ecosystem.** A DLMKit sampler can act as the scheduler of
  Diffusers' `LLaDA2Pipeline`, and lm-evaluation-harness can evaluate a
  DLMKit model. [Integrations](docs/concepts/integrations.md)
- **Your own components.** A new process, objective, sampler or network is
  an ordinary class.
  [Try a new method from training](docs/guides/new-method.md)

## Installation

DLMKit needs Python 3.11 or later. It is not on a package index: install it
from the Git repository at a release tag.

```bash
pip install "dlmkit @ git+https://github.com/nishide-dev/dlmkit.git@v0.3.0"
pip install "dlmkit[accelerate,peft] @ git+https://github.com/nishide-dev/dlmkit.git@v0.3.0"
```

The examples on this page and in the documentation describe the development
version, which is not released yet. They do not run with `v0.3.0`, which has no
`dlmkit.methods`. To run them, install the development version, the
repository's default branch:

```bash
pip install "dlmkit @ git+https://github.com/nishide-dev/dlmkit.git"
```

Optional features are extras: `accelerate`, `lightning`, `peft`, `datasets`,
`diffusers`, `lm-eval` and `mauve`. [Installation](docs/index.md#installation)
says what each one enables. The extra `mauve` installs `mauve-text`, which is
licensed GPL-3.0 ([Licensing](docs/licensing.md#optional-dependencies)).

## Quick start

A tiny MDLM model and its method: one component swapped, one training step,
one sample. It runs on the CPU in seconds and downloads nothing.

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
# and the MDLM objective.
method = mdlm_method(mask_token_id=63)

# A variant: a new method with exactly one component changed (here the
# objective's time sampler).
method = method.swap(objective=MDLMObjective(UniformTimeSampler(low_discrepancy=False)))

# One training step.
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
batch = {"input_ids": torch.randint(0, 63, (4, 16))}
method.loss(model, batch, generator=torch.Generator().manual_seed(0)).loss.backward()
optimizer.step()

# Sample with an explicit generator; the prompt stays fixed.
prompt = batch["input_ids"][:2, :4]
out = ConfidenceUnmaskingSampler(num_steps=8).sample(
    method.bind(model.eval()),
    prompt_ids=prompt,
    seq_len=16,
    generator=torch.Generator().manual_seed(0),
)
print(out.tokens.shape, out.nfe)  # torch.Size([2, 16]) 8
```

A published model is read from its Hub repository, here at the revision whose
outputs were compared with the publisher's; this downloads about 16 GB of
weights for LLaDA-8B-Instruct in bfloat16:

```python downloads
import torch
from transformers import AutoModel

import dlmkit.models  # registers DLMKit's classes with AutoModel
from dlmkit.methods import llada_method

# DLMKit's own LLaDAModelLM reads the published safetensors; the publisher's
# code is not run.
model = AutoModel.from_pretrained(
    "GSAI-ML/LLaDA-8B-Instruct",
    revision="08b83a6feb34df1a6011b80c3c00c7563e963b07",
    dtype=torch.bfloat16,
)
bound = llada_method().bind(model)  # what a sampler and the evaluation take
```

[Loading weights](docs/models/loading.md#loading) continues it up to generation.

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

## Status and roadmap

DLMKit is alpha software: the current release is 0.3.0
([release notes](docs/releases/v0.3.0.md)), and the API may still change in
later 0.x releases. [Validation](docs/validation/overview.md) states what was compared
with what and what is not verified.

Planned directions:

- Verifying the Nemotron-Labs-Diffusion generation routine: since 0.3.0, the
  routine exists as a sampler (`NemotronDiffusionSampler`, with an optional
  cache of the clean prefix). GPU, confirmation set: fail. Under the GPU
  criterion fixed after the exploratory set, 3 of the 18 forms of its 9
  primary runs (11 single-row runs of 8B Instruct in bfloat16 on one GPU
  model) were not accepted: `countdown-card-256` in both forms and
  `countdown-count-256` uncached, each with a decision that differs under
  teacher forcing at a top-k order respect outside the near-tie bounds. An
  investigation after the verdict, which leaves it unchanged, showed for the
  replayed calls that the cached form's differences come from the attention
  kernel, a bfloat16 rounding of equivalent computations; in the uncached
  form the cause was not isolated, and the differences are consistent with
  bfloat16 rounding
  ([Validation](docs/validation/published-ports.md)).
  Tokens were equal in 10 cached and 9
  uncached of its 11 runs, and no teacher-forced or paired call's logits were
  bit for bit equal. GPU, second confirmation set (fixed after the port was
  changed to pass its attention structure through transformers' own
  mechanisms): pass in the cached form. In its 12 fixed primary runs
  (single-row runs of 8B Instruct in bfloat16 on one GPU model, on three
  prompts not run before), every paired call of the cached form was bit for
  bit equal to the routine's, and the tokens and corrected call counts were
  equal. The uncached form was not judged: its tokens were equal, but 4 of
  its 12 primary runs are not classed as matching, and the earlier two-sided
  GPU criterion, applied to this set, does not accept the uncached form of
  one run
  ([Validation](docs/validation/published-ports.md)).
  Two fixed CPU sets, each of 16 single-row runs of the 8B
  Instruct checkpoint on CPU in float32. First set: fail. Tokens and corrected
  call counts matched the publisher's outputs in both sampler forms, but the
  strict bitwise criterion set before the runs failed in two runs; the failure
  was traced afterwards to a rounding difference between the two transformers
  releases used, and the recorded result is unchanged. Second set, fixed after
  the port was changed to pass a cached call of one position that may attend
  to every key without a mask: pass. Every paired call of the cached form was
  bit for bit equal to the routine's, and tokens and corrected call counts
  matched in both sampler forms. Two of the 16 runs had been replayed in
  development before the set was fixed and are not independent evidence; the
  other 14 runs use four prompts not previously run
  ([Validation](docs/validation/published-ports.md)).
  GPU, exploratory set (run before the criterion, no verdict): in 11
  single-row runs, behaviour matched in 7 cached and 9 uncached runs; one
  cached run was numerically explained, 3 cached and 2 uncached runs were
  unexplained, tokens differed in one run, and no teacher-forced or paired
  call's logits were bit for bit equal.
- Exploring further public building blocks for user-written structured
  methods, such as methods without a diffusion time (the general two-stream
  structure and state are public since 0.3.0).
- An option to weight the training loss by tokens across batches, under
  consideration.
- Opening the repository to the public.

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
