# DLMKit

[日本語](docs/README-ja.md)

DLMKit is being built as a PyTorch library for research on diffusion language
models, discrete (masked, uniform) and continuous (Gaussian, embedding-space)
alike. In the intended design, a model is assembled from components (a forward
process, a network, a parameterization, an objective), so that one component can
be swapped in one line while the rest stays fixed. The library is designed for the
Hugging Face ecosystem: every part that holds weights is to be a transformers
`PreTrainedModel`, so that saving, loading, the Hub, PEFT, quantization and
`device_map` work as they do for any transformers model, and published diffusion
language models are to load through the same entry point. The composed model,
its networks and the ports of LLaDA and Dream are implemented; samplers are not
yet (see [Status](#status)).

## Status

Pre-alpha, being rebuilt on the Hugging Face ecosystem. The mathematics
(`dlmkit.functional`) and the components without weights are in place: forward
processes (`dlmkit.processes`), noise schedules and time distributions
(`dlmkit.schedules`), parameterizations (`dlmkit.parameterizations`) and
objectives (`dlmkit.objectives`), each reconstructible from a plain configuration
(`dlmkit.registry`). The networks (DDiT, Transformer, ELF) and the
representations are transformers `PreTrainedModel`s, registered with
`AutoConfig` and `AutoModel` when `dlmkit.models` is imported, and the composed
model `dlmkit.models.DiffusionLMModel` is one `PreTrainedModel` with one
configuration and the loss inside `forward`. Presets build MDLM, SEDD and ELF,
and `load_published` reads the published mdlm-owt, sedd-small, sedd-noeos-owt
and ELF-B weights; all reproduce the earlier implementation's outputs bit for bit
on the CPU. The published LLaDA-8B and Dream-7B models load through DLMKit's
ports of their networks (`load_published("llada-8b-instruct")`, no remote
code), whose logits match the publishers' networks bit for bit on fixed inputs
(bfloat16 on a GPU, float32 on the CPU), with presets for fine-tuning them
(`llada_config`, `dream_config`). Samplers are not there yet.
The [roadmap](docs/roadmap.md) lists the stages and their completion conditions,
and [docs/architecture.md](docs/architecture.md) describes the intended design.
Nothing has been released; the first release will be 0.1.0.

```python
import torch
from dlmkit import processes, registry, schedules

process = processes.MaskedDiffusion(
    schedules.LogLinearInterpolatingSchedule(eps=1e-3), mask_token_id=3
)

# Every component is written to a configuration by its registered name and
# arguments, and rebuilt from it.
config = process.to_config()
assert config["type"] == "masked" and config["schedule"]["type"] == "log_linear"
assert registry.from_config(config).to_config() == config

# Random functions take an explicit generator; t = 0 is data, t = 1 is noise.
x0 = torch.tensor([[0, 1, 2, 1]])
noisy = process.corrupt(
    x0, torch.tensor([0.5]), generator=torch.Generator().manual_seed(0)
)
print(noisy.state.x)
```

```python
import tempfile

from dlmkit.models import DiffusionLMModel, mdlm_config
from dlmkit.objectives import MDLMObjective
from dlmkit.schedules import UniformTimeSampler

# MDLM at a small size: a DDiT network, masked diffusion, SUBS and the MDLM
# objective, as one transformers model with one config.json.
config = mdlm_config(vocab_size=64, hidden_size=32, num_layers=2, num_heads=2)
model = DiffusionLMModel(config)

# Train: the loss is computed inside forward.
batch = torch.randint(0, 63, (4, 16))
loss = model(input_ids=batch, generator=torch.Generator().manual_seed(0)).loss
loss.backward()

# Swap exactly one component; the saved configuration follows.
model.swap(objective=MDLMObjective(UniformTimeSampler(low_discrepancy=False)))
with tempfile.TemporaryDirectory() as directory:
    model.save_pretrained(directory)
    reloaded = DiffusionLMModel.from_pretrained(directory)
assert reloaded.config.objective == model.config.objective
```

```python
from dlmkit.models import llada_config

# A port of a published network (LLaDA) with LLaDA's training loss, at a tiny
# size with random weights; nothing is downloaded.
tiny = llada_config(
    vocab_size=64,
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=4,
    max_position_embeddings=64,
    mask_token_id=63,
)
model = DiffusionLMModel(tiny)
loss = model(input_ids=batch, generator=torch.Generator().manual_seed(0)).loss
loss.backward()
```

```python downloads
from dlmkit.models import load_published

# The published LLaDA-8B-Instruct weights, read by DLMKit's port of the
# network (no remote code), at the revision the port was checked against.
model = load_published("llada-8b-instruct", dtype=torch.bfloat16)
```

## Installation for development

DLMKit needs Python 3.11 or later and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/nishide-dev/dlmkit.git
cd dlmkit
uv sync
```

The required dependencies are torch, transformers, safetensors and
huggingface_hub. Optional integrations are extras, imported only when used:
`lightning`, `diffusers`, `peft`, `datasets` and `eval`.

```python
import dlmkit

print(dlmkit.__version__)
```

## Planned usage

The example below shows the intended shape of the parts of the API that are not
implemented yet (samplers, generation with the published models, the checked use
of PEFT); names and arguments may change.

```python planned
import torch
from dlmkit import samplers
from dlmkit.models import load_published

# Load a published model: a DLMKit port of its network reads the published weights.
model = load_published("llada-8b-instruct", dtype=torch.bfloat16)

# The sampler lives outside the model and takes an explicit generator.
sampler = samplers.ConfidenceUnmasking(num_steps=64)
generator = torch.Generator().manual_seed(0)
out = sampler.sample(model, prompt_ids, length=128, generator=generator)

# LoRA through PEFT, unchanged.
from peft import LoraConfig, get_peft_model

model = get_peft_model(model, LoraConfig(target_modules=["q_proj", "v_proj"]))

model.save_pretrained("out/my-model")
```

## Documentation

The documents under `docs/` are in Japanese.

- [docs/architecture.md](docs/architecture.md): the design (components, the model,
  samplers, ports of published models, data, evaluation, dependency rules)
- [docs/roadmap.md](docs/roadmap.md): the stages and their completion conditions
- [docs/licensing.md](docs/licensing.md): the licence and the handling of reference
  implementations
- [docs/releases/](docs/releases/README.md): release notes and the release procedure

## Development

```bash
uv run ruff check . && uv run ruff format --check . && uv run ty check && uv run pytest -n 24
```

`bash scripts/check_wheel.sh` builds the wheel, installs it without extras into a
fresh environment and imports it (`--python 3.15` for another Python, `--lowest`
for the lower bounds of the required dependencies).

## License

Apache-2.0. See [LICENSE](LICENSE).
