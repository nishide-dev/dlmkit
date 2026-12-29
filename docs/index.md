# DLMKit

DLMKit is a PyTorch library for research on diffusion language models,
discrete (masked, uniform) and continuous (Gaussian, embedding-space) alike.
The network is a transformers `PreTrainedModel`, and the diffusion method is an
object outside it, composed of a forward process, a parameterization and an
objective ([Models and methods](concepts/methods.md)). The library is built
on the Hugging Face ecosystem: most published diffusion language models that it
supports load with transformers' `AutoModel.from_pretrained`, and the models use
transformers' saving and loading APIs and integrations, including PEFT,
quantization and `device_map` where supported. See [Validation](validation/overview.md) for what has
been tested. DLMKit is in alpha: the API may still change in later 0.x
releases.

## Installation

DLMKit needs Python 3.11 or later. Install it from the Git repository, at a
release tag such as `v0.5.1`:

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

To use changes that no release contains yet, name `main` or a commit after `@`:

```bash
pip install "dlmkit-torch @ git+https://github.com/nishide-dev/dlmkit.git@main"
```

The required dependencies are torch, transformers, safetensors,
huggingface_hub and PyYAML. Optional features are extras, imported only when
used; a missing one is reported with the extra to install:

- `accelerate`: transformers' `Trainer` and loading with `device_map`.
- `lightning`: the Lightning training module.
- `peft`: LoRA and other adapters (the PEFT API, unchanged).
- `datasets`: reading datasets from the Hub (`dlmkit.data`, Sudoku).
- `lm-eval`: the lm-evaluation-harness exit (`eval` is an alias of it, kept
  from DLMKit 0.1.0).
- `mauve`: the MAUVE metric (`dlmkit.evaluation.mauve_score`), computed by
  `mauve-text`, which is licensed GPL-3.0 ([Licensing](licensing.md#optional-dependencies)).

Quantized loading uses transformers' own integrations; install bitsandbytes
or torchao separately.

```python
import dlmkit

print(dlmkit.__version__)
```

### Supported versions

- **Python**: 3.11 or later. CI runs the tests on Python 3.11 and installs
  and imports the wheel on Python 3.11 and 3.15.
- **Required dependencies**: torch 2.7 or later, transformers 5.24.0 or
  later, safetensors 0.8.0 or later, huggingface_hub 1.31.0 or later, PyYAML
  6.0.1 or later. The tests run with the versions in `uv.lock` (torch 2.15.0,
  transformers 5.26.0). At the lower bounds (torch 2.7.0, transformers 5.24.0), CI
  imports the wheel and runs a chosen list of tests, not the whole suite;
  [Development](development.md#the-wheel) describes the list and what is left
  out. The whole test suite was
  run by hand at the lower bounds declared for 0.3.0 (accelerate 1.7.0), with
  every extra: 9,831 passed, 206 were skipped and 8 failed
  ([Validation](validation/training.md)).
- **Extras**: accelerate 1.15.0, lightning 2.5, peft 0.22.0, datasets 5.1.0,
  lm-eval 0.4.13 and mauve-text 0.4.0 or later. lm-eval and mauve-text are
  tested with these releases only.
- **CI** (CPU only, no published weights): the test suite with every extra,
  including the documentation's examples and the comparisons with the recorded
  reference outputs on tiny models, within a tolerance; and the wheel checks
  above. The comparisons that hold bit for bit on one kind of CPU only are run by
  the maintainers before a release
  ([Development](development.md#continuous-integration)).
- **Opt-in local runs for 0.5.0** (published weights, not in CI; registered
  before they were run, and all passed;
  [the results](validation/registration-0.5.0.md#the-results)): LLaDA-8B Base
  and Instruct, LLaDA 1.5, Dream-v0 Base and Instruct and DiffuCoder-7B-cpGRPO
  against the publishers' networks and generation routines, on a GPU, and their
  networks on the CPU; the four BD3-LM checkpoints against the publishers'
  network, on the CPU; FLUNG 8B, Nemotron-Labs-Sigma 8B Instruct and its
  distilled 8B `nfe4` against recorded outputs of the publishers' code, on a
  GPU; Nemotron-Labs-Diffusion 8B Instruct, on the CPU in float32;
  DiffusionGemma against transformers' own class, on the CPU in bfloat16; the
  loading of the MDLM, SEDD, UDLM, Duo and ELF-B files; and `generate` for eight
  of these checkpoints.
- **Earlier opt-in local runs** (published weights, not in CI; made with the
  code of 0.4.0 or earlier; those not named above were not repeated for
  0.5.0): the comparisons with
  the recorded reference outputs on the mdlm-owt, sedd-small, sedd-noeos-owt and
  ELF-B weights; the ports against the publishers' networks and generation
  routines (LLaDA-8B Base and Instruct, LLaDA 1.5, Dream-v0 Base and
  Instruct, DiffuCoder-7B-cpGRPO, on a GPU), and the Nemotron-Labs-Diffusion
  port's two attention modes (8B Instruct; compared in float32 on the CPU
  only, the bfloat16 comparison on a GPU has not been run); the DiffusionGemma
  port against transformers' `DiffusionGemmaForBlockDiffusion` (26B A4B, text
  only, in bfloat16 on two GPUs); the FLUNG port and its generation
  routine against the publisher's code on the published weights (in
  bfloat16 on one GPU, bit for bit; [Validation](validation/published-ports.md#flung-8b-against-the-publishers-code-on-the-published-weights));
  the Nemotron-Labs-Sigma port and its generation against the publisher's
  code on the published weights of 8B Instruct and the distilled 8B `nfe4`
  (in bfloat16 on one GPU, bit for bit; [Validation](validation/published-ports.md#nemotron-labs-sigma-8b-against-the-publishers-code-on-the-published-weights));
  the pinned GPT-2 Large scorer; and
  manual GPU checks of bitsandbytes loading and of a 4-bit LoRA step on both
  Instruct ports, and QLoRA training and adapter reloading of
  LLaDA-8B-Instruct.

[Validation](validation/overview.md) summarises each comparison (what was compared
with what, hardware, precision and agreement), the results of the training
and fine-tuning runs, and what is not verified.

## A first example

MDLM at a small size: the network is a transformers model, and the method
(masked diffusion, SUBS and the MDLM objective) an object outside it. The loss
comes from the method, and a sampler generates from the two, with
the random numbers of both drawn from the generator given. Several published
models also have a `generate` ([Loading weights](models/loading.md)). It runs on the CPU in
a few seconds, without downloads.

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
assert torch.equal(out.tokens[:, :4], prompt) and out.nfe == 8
```

More examples, each on the page that describes it:

- [Train and sample a model](guides/train-and-sample.md): training with
  Lightning, `Trainer` and a plain loop, saving, sampling and evaluation, and a
  short example of each family.
- [Loading weights](models/loading.md): published models from their
  repository, the known checkpoints at pinned revisions, local copies, and the converted SEDD and ELF checkpoints;
  [LLaDA and Dream](models/llada-and-dream.md): chat generation with
  `generate` and with the publishers' routines as samplers, and LoRA on 4-bit
  weights; [FLUNG](models/flung.md): the same for one prompt.
- [Samplers](concepts/samplers.md#prompts): prompts, the step form under
  the generic loop; [Block diffusion](concepts/block-diffusion.md):
  training and sampling block by block.
- [Data and training](concepts/data-and-training.md): `DiffusionTrainer`
  on prompt–completion pairs, the Lightning module, the moving average of the
  weights, resumable training and LoRA.
- [Evaluation](concepts/evaluation/index.md#running-and-records): a
  generation task and a likelihood bound with their records, and evaluation
  during training.
- [Integrations](concepts/integrations.md): evaluating a DLMKit
  model with lm-evaluation-harness.
- [Registry](concepts/registry.md): writing a component to its configuration
  and rebuilding it.

## Where to go next

- [Try a new method from training](guides/new-method.md): write the
  component your idea changes, train a small model, save it, generate and
  estimate the NELBO.
- [Train a conditional method](guides/conditioning.md): pass an input besides
  the tokens, such as a class label, through training with a plain loop,
  `Trainer` and Lightning, and use it to predict and sample.
- [Fine-tune on chat data](guides/sft.md): supervised fine-tuning with a
  chat template, the prompt kept clean and the response noised, with
  transformers' `Trainer` and LoRA through PEFT.
- [Start from an autoregressive checkpoint](guides/from-causal-lm.md): read
  the weights of a Qwen2, Ministral 3 or Llama causal language model into the
  Dream, Nemotron-Labs-Diffusion or LLaDA port, and check the result.
- [Swap one component](guides/swap-a-component.md): change the process, the
  parameterization or the objective of a model, and compare two variants
  fairly.
- [Concepts](concepts/index.md): the design and its reasons, with the
  implementation status of each section.
- [Models](models/index.md): the published models, loading their
  weights and generating as their publishers do.
- [API reference](api/index.md): the models, the methods, the samplers, the
  objectives and the training classes, generated from the docstrings.
- Mathematics: the formulas the [discrete-diffusion](discrete-diffusion.md)
  and [continuous-diffusion](continuous-diffusion.md) components follow,
  checked against the papers.
- [Validation](validation/overview.md): what was compared with what, how closely it
  agreed, and what is not verified.
- [Licensing](licensing.md): the licence, the licences of the weights and
  datasets DLMKit can load, and the handling of reference implementations.
- [Development](development.md): setting up the repository, the checks and
  tests, and building this site.
- [Release notes](https://github.com/nishide-dev/dlmkit/releases): what each
  version contains, on GitHub.

The source code is on [GitHub](https://github.com/nishide-dev/dlmkit), under
the Apache-2.0 licence.
