# DLMKit

DLMKit is a PyTorch library for research on diffusion language models,
discrete (masked, uniform) and continuous (Gaussian, embedding-space) alike.
A model is assembled from components (a forward process, a network, a
parameterization, an objective), so that one component can be swapped in one
line while the rest stays fixed. The library is built on the Hugging Face
ecosystem: every part that holds weights is a transformers `PreTrainedModel`,
so that saving, loading, the Hub, PEFT, quantization and `device_map` work as
they do for any transformers model, and published diffusion language models
load through the same entry point. DLMKit is in alpha: the API may still
change in later 0.x releases.

## Installation

DLMKit needs Python 3.11 or later. It is not on a package index: install it
from the Git repository, at a release tag such as `v0.2.7` (or another tag or
commit after `@`).

```bash
pip install "dlmkit @ git+https://github.com/nishide-dev/dlmkit.git@v0.2.7"
pip install "dlmkit[accelerate,peft] @ git+https://github.com/nishide-dev/dlmkit.git@v0.2.7"
```

The required dependencies are torch, transformers, safetensors and
huggingface_hub. Optional features (transformers' `Trainer`, Lightning, PEFT,
datasets, Diffusers, lm-evaluation-harness) are extras, imported only when
used; the [README](https://github.com/nishide-dev/dlmkit#installation) lists
them.

## A first example

MDLM at a small size: a DDiT network, masked diffusion, SUBS and the MDLM
objective, as one transformers model with one `config.json`. The loss is
computed inside `forward`, one component is swapped in one line, and sampling
stays outside the model, with every random number drawn from the generator
given. It runs on the CPU in a few seconds, without downloads.

```python
import torch

from dlmkit.models import DiffusionLanguageModel, mdlm_config
from dlmkit.objectives import MDLMObjective
from dlmkit.samplers import ConfidenceUnmaskingSampler
from dlmkit.schedules import UniformTimeSampler

config = mdlm_config(vocab_size=64, hidden_size=32, num_layers=2, num_heads=2)
model = DiffusionLanguageModel(config)

# Train: the loss is computed inside forward.
batch = torch.randint(0, 63, (4, 16))
loss = model(input_ids=batch, generator=torch.Generator().manual_seed(0)).loss
loss.backward()

# Swap exactly one component; the saved configuration follows.
model.swap(objective=MDLMObjective(UniformTimeSampler(low_discrepancy=False)))

# Sample outside the model; the prompt's tokens stay fixed.
out = model.generate(
    sampler=ConfidenceUnmaskingSampler(num_steps=8),
    prompt_ids=batch[:2, :4],
    seq_len=16,
    generator=torch.Generator().manual_seed(0),
)
assert torch.equal(out.tokens[:, :4], batch[:2, :4]) and out.nfe == 8
```

The [README](https://github.com/nishide-dev/dlmkit#quick-start) has more
examples: published models, block diffusion, training with transformers'
`Trainer` and Lightning, LoRA, the Diffusers bridge and evaluation.

## Where to go next

- [Try a new method from training](guides/new-method.md): write the
  component your idea changes, train a small model, save it, generate and
  estimate the NELBO.
- [Train a conditional method](guides/conditioning.md): pass an input besides
  the tokens, such as a class label, through training with a plain loop,
  `Trainer` and Lightning, and use it to predict and sample.
- [Swap one component](guides/swap-a-component.md): change the process, the
  parameterization or the objective of a model, and compare two variants
  fairly.
- [Concepts](concepts/index.md): the design and its reasons, with the
  implementation status of each section.
- [Models](models/index.md): the ports of published models, loading their
  weights and generating as their publishers do.
- [API reference](api/index.md): the composed model, the samplers and the
  objectives, generated from the docstrings.
- [Mathematics](discrete-diffusion.md): the formulas the discrete-diffusion
  components follow, checked against the papers.
- [Validation](validation.md): what was compared with what, how closely it
  agreed, and what is not verified.
- [Licensing](licensing.md): the licence, the licences of the weights and
  datasets DLMKit can load, and the handling of reference implementations.
- [Release notes](https://github.com/nishide-dev/dlmkit/releases): what each
  version contains, on GitHub.

The source code is on [GitHub](https://github.com/nishide-dev/dlmkit), under
the Apache-2.0 licence.
