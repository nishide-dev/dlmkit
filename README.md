# DLMKit

[日本語](docs/README-ja.md) · [Documentation](https://nishide-dev.github.io/dlmkit/)

**Diffusion language models from swappable components, on the Hugging Face ecosystem.**

DLMKit is a PyTorch library for discrete (masked, uniform) and continuous
(Gaussian, embedding-space) diffusion language models. A method is a
composition of components, such as a forward process, a network and an
objective, and one component can be swapped in one line while the rest stays
fixed. The composed model is a transformers `PreTrainedModel` and uses its
saving and loading APIs and integrations, including PEFT, quantization and
`device_map` where supported. See [Validation](docs/validation/overview.md) for what
has been tested.
DLMKit is for researchers who want to try a new method from training, and
for anyone who wants to run, fine-tune or evaluate a published diffusion
language model with reproducible sampling.

## Highlights

- **One model, swappable components.** One `config.json` describes the whole
  method, and `model.swap(...)` replaces one component while the saved
  configuration follows. [Model structure](docs/concepts/model.md)
- **Published models without remote code.** LLaDA, Dream, DiffuCoder,
  Nemotron-Labs-Diffusion, DiffusionGemma (text only), FLUNG 8B, BD3-LMs,
  MDLM, SEDD, ELF, UDLM and Duo weights are read into DLMKit's own networks,
  without running the publisher's remote code. Nemotron-Labs-Sigma is read
  too, with its generation as the default sampler.
  [Ports of published models](docs/models/index.md)
- **Samplers outside the model.** Each sampler owns its loop and draws every
  random number from the generator it is given.
  [Samplers](docs/concepts/samplers.md)
- **Training with the tools you already use.** The loss is computed inside
  `forward`, so a plain loop, transformers' `Trainer` or the Lightning module
  trains the same model. [Data and training](docs/concepts/data-and-training.md)
- **Evaluation that records how each number was produced.** Each result
  keeps the conditions that produced it, such as the sampler, the seed and
  the library versions, and the tasks include likelihood bounds.
  [Evaluation](docs/concepts/evaluation/index.md)
- **Bridges to the ecosystem.** A DLMKit sampler can act as the scheduler of
  Diffusers' `LLaDA2Pipeline`, and lm-evaluation-harness can evaluate a
  DLMKit model. [Integrations](docs/concepts/integrations.md)
- **Your own components.** A new process, objective, sampler or network is
  an ordinary class, and a model that holds it can be shared with its code.
  [Try a new method from training](docs/guides/new-method.md)

## Installation

DLMKit needs Python 3.11 or later. It is not on a package index: install it
from the Git repository at a release tag.

```bash
pip install "dlmkit @ git+https://github.com/nishide-dev/dlmkit.git@v0.3.0"
pip install "dlmkit[accelerate,peft] @ git+https://github.com/nishide-dev/dlmkit.git@v0.3.0"
```

Optional features are extras: `accelerate`, `lightning`, `peft`, `datasets`,
`diffusers`, `lm-eval` and `mauve`. [Installation](docs/index.md#installation)
says what each one enables. The extra `mauve` installs `mauve-text`, which is
licensed GPL-3.0 ([Licensing](docs/licensing.md#optional-dependencies)).

## Quick start

A tiny MDLM model: built from a preset, one component swapped, one training
step, one sample. It runs on the CPU in seconds and downloads nothing.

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

A published model is read from its Hub repository, here at the revision whose
outputs were compared with the publisher's; this downloads about 16 GB of
weights for LLaDA-8B-Instruct in bfloat16:

```python downloads
import torch

from dlmkit.models import DiffusionLanguageModel

# DLMKit's port of LLaDA's network reads the published safetensors; the
# publisher's code is not run.
model = DiffusionLanguageModel.from_pretrained(
    "GSAI-ML/LLaDA-8B-Instruct",
    revision="08b83a6feb34df1a6011b80c3c00c7563e963b07",
    dtype=torch.bfloat16,
)
print(model.checkpoint_origin)  # the commit read, and whether it is verified
```

[LLaDA and Dream](docs/models/llada-and-dream.md#generation) continues it up to generation.

## Documentation

The documentation is published at https://nishide-dev.github.io/dlmkit/,
and the same pages are under [docs/](docs/index.md).

| Topic | Where |
|---|---|
| Installation, supported versions and a first example | [Get started](docs/index.md) |
| Guides: a new method from training, conditioning, swapping one component | [New method](docs/guides/new-method.md), [Conditioning](docs/guides/conditioning.md), [Swap one component](docs/guides/swap-a-component.md) |
| The design and its reasons | [Concepts](docs/concepts/index.md) |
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
- Verifying the Nemotron-Labs-Sigma port on its published weights: the
  network and its generation (`NemotronSigmaSampler`) were compared with the
  publisher's code on small configurations on the CPU only. The comparison
  of 8B Instruct and the distilled 8B `nfe4` on the published weights on one
  GPU is registered, with its cases and its rule, and has not been run; the
  checkpoints are not output-validated
  ([Validation](docs/validation/published-ports.md#nemotron-labs-sigma-8b-against-the-publishers-code-on-the-published-weights)).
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
