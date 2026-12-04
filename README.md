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
language models are to load through the same entry point. None of this is
implemented yet (see [Status](#status)).

## Status

Pre-alpha, being rebuilt on the Hugging Face ecosystem. The mathematics
(`dlmkit.functional`) and the components without weights are in place: forward
processes (`dlmkit.processes`), noise schedules and time distributions
(`dlmkit.schedules`), parameterizations (`dlmkit.parameterizations`) and
objectives (`dlmkit.objectives`), each reconstructible from a plain configuration
(`dlmkit.registry`). Networks, the composed model and samplers are not there yet.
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

The example below shows the intended shape of the API. It is not implemented
yet, and names and arguments may change.

```python planned
import torch
from dlmkit import DiffusionLMModel, objectives, samplers

# Load a published model: a DLMKit port of its network reads the published weights.
model = DiffusionLMModel.from_pretrained(
    "GSAI-ML/LLaDA-8B-Instruct", dtype=torch.bfloat16
)

# The sampler lives outside the model and takes an explicit generator.
sampler = samplers.ConfidenceUnmasking(num_steps=64)
generator = torch.Generator().manual_seed(0)
out = sampler.sample(model, prompt_ids, length=128, generator=generator)

# Swap exactly one component; the saved configuration follows.
model.swap(objective=objectives.MaskedNELBO(weighting="simple"))

# Train: the loss is computed inside forward.
loss = model(input_ids=batch["input_ids"], labels=batch["input_ids"]).loss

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
