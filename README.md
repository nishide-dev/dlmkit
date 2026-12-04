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
its networks, the samplers, training (transformers' `Trainer`, Lightning, PEFT)
and the ports of LLaDA and Dream are implemented (see [Status](#status)).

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
and ELF-B weights. The samplers (`dlmkit.samplers`: masked ancestral, confidence
unmasking, interpolating ancestral, SEDD's analytic sampler, Gaussian ancestral,
the probability-flow ODE and ELF's) stay outside the model, share one call,
take an explicit generator and keep a prompt fixed under absorbing diffusion;
each also has a step form in the shape of a Diffusers scheduler, which a generic
loop drives to the same result. All of this reproduces the earlier
implementation's outputs and samples bit for bit on the CPU. The published
LLaDA-8B and Dream-7B models load through DLMKit's ports of their networks
(`load_published("llada-8b-instruct")`, no remote code), whose logits match the
publishers' networks bit for bit on fixed inputs (bfloat16 on a GPU, float32 on
the CPU), with presets for fine-tuning them (`llada_config`, `dream_config`). Training
works with transformers' `Trainer` (no subclass) and with the Lightning module
`dlmkit.training.DiffusionLMModule` (extra `lightning`), whose steps draw from
seeds derived from the run's seed, the step and the process; LoRA works through
the PEFT API, `device_map` offloading and quantized loading (torchao,
bitsandbytes) through transformers.
Their default samplers reproduce the publishers' generation routines token for
token, with the routines' defaults (for Dream, its effective configuration under
the publisher's pinned transformers), which are not a recommendation of
best-quality settings; a batch of prompts of different lengths is sampled with
the tokenizer's padding mask (`attention_mask`).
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
from dlmkit.samplers import ConfidenceUnmaskingSampler, StepSampler, default_sampler

# Sample outside the model, every random number from the generator given; the
# prompt's tokens stay fixed and the model sees them as clean context.
sampler = ConfidenceUnmaskingSampler(num_steps=8)
prompt = batch[:2, :4]
out = sampler.sample(
    model, prompt_ids=prompt, seq_len=16, generator=torch.Generator().manual_seed(0)
)
assert torch.equal(out.tokens[:, :4], prompt) and out.nfe == 8

# The same sampler as one step in the shape of a Diffusers scheduler, driven
# by the generic loop: the same tokens, bit for bit.
loop = StepSampler(sampler.scheduler(model))
again = loop.sample(
    model, prompt_ids=prompt, seq_len=16, generator=torch.Generator().manual_seed(0)
)
assert torch.equal(again.tokens, out.tokens)

# The preset names its default sampler in the configuration.
print(default_sampler(model).to_config()["type"])  # masked_ancestral
```

```python
from transformers import Trainer, TrainingArguments

from dlmkit.training import DiffusionLMCollator, StepSeedCallback

# Fine-tune on prompt-completion pairs with transformers' Trainer, unchanged:
# the prompt is context (kept clean, not scored), the completion is noised.
examples = [{"prompt_ids": [1, 2, 3], "completion_ids": [4, 5, 6, 7]}] * 8
with tempfile.TemporaryDirectory() as directory:
    arguments = TrainingArguments(
        directory,
        max_steps=2,
        per_device_train_batch_size=4,
        use_cpu=True,
        report_to=[],
        disable_tqdm=True,
        # Keep prompt_ids and completion_ids for the collator.
        remove_unused_columns=False,
    )
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=examples,
        data_collator=DiffusionLMCollator(pad_token_id=0),
        # Seeds each step from (seed, step, process).
        callbacks=[StepSeedCallback()],
    )
    trainer.train()
    trainer.save_model(directory)
    reloaded = DiffusionLMModel.from_pretrained(directory)
```

```python extra=lightning
import tempfile

import lightning as L

from dlmkit.models import DiffusionLMModel, mdlm_config
from dlmkit.training import DiffusionLMCollator, DiffusionLMModule, EMACallback

# Lightning: each step draws from seeds derived from (seed, step, rank), so two
# runs give the same weights and the processes of a DDP run draw differently.
model = DiffusionLMModel(
    mdlm_config(vocab_size=64, hidden_size=32, num_layers=2, num_heads=2)
)
collate = DiffusionLMCollator(pad_token_id=0)
batch = collate([{"input_ids": [5, 6, 7, 8, 9]}, {"input_ids": [1, 2, 3]}] * 2)
module = DiffusionLMModule(model, seed=0, learning_rate=3e-4, warmup_steps=10)
ema = EMACallback(decay=0.999)
with tempfile.TemporaryDirectory() as directory:
    trainer = L.Trainer(
        max_steps=2,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        callbacks=[ema],
        default_root_dir=directory,
    )
    # Any iterable of batches, such as a DataLoader with collate_fn=collate.
    trainer.fit(module, iter([batch] * 2), iter([batch]))
    # Save the moving average as a transformers model.
    with ema.ema_weights(module):
        model.save_pretrained(directory)
```

```python extra=peft
import tempfile

import torch
from peft import LoraConfig, PeftModel, get_peft_model

from dlmkit.models import DiffusionLMModel, mdlm_config

# LoRA through the PEFT API, with the network's layer names as targets.
base = DiffusionLMModel(
    mdlm_config(vocab_size=64, hidden_size=32, num_layers=2, num_heads=2)
)
batch = torch.randint(0, 63, (4, 16))
with tempfile.TemporaryDirectory() as directory:
    base.save_pretrained(f"{directory}/base")
    lora = get_peft_model(
        base, LoraConfig(r=8, target_modules=["attn_qkv", "attn_out"])
    )
    lora(input_ids=batch, generator=torch.Generator().manual_seed(0)).loss.backward()
    lora.save_pretrained(f"{directory}/adapter")  # the adapter alone
    reloaded = PeftModel.from_pretrained(
        DiffusionLMModel.from_pretrained(f"{directory}/base"), f"{directory}/adapter"
    )
    merged = reloaded.merge_and_unload()  # a DiffusionLMModel again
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
    pad_token_id=0,
    eos_token_id=0,
)
model = DiffusionLMModel(tiny)
loss = model(input_ids=batch, generator=torch.Generator().manual_seed(0)).loss
loss.backward()
```

```python downloads
import torch
from transformers import PreTrainedTokenizerFast

from dlmkit.models import load_published
from dlmkit.models.conversion import PORTS
from dlmkit.samplers import default_sampler

# LLaDA-8B-Instruct, read by DLMKit's port of the network (no remote code).
port = PORTS["llada-8b-instruct"]
model = load_published("llada-8b-instruct", dtype=torch.bfloat16).to("cuda")
tokenizer = PreTrainedTokenizerFast.from_pretrained(
    port.repository, revision=port.revision, padding_side="left"
)

# The published chat template, applied by the transformers tokenizer.
questions = ["What is the capital of France?", "Write a haiku about the sea."]
texts = [
    tokenizer.apply_chat_template(
        [{"role": "user", "content": question}],
        add_generation_prompt=True,
        tokenize=False,
    )
    for question in questions
]
prompt = tokenizer(texts, add_special_tokens=False, padding=True, return_tensors="pt")

# The default sampler reproduces LLaDA's own routine (128 steps, 128 tokens);
# the padding of the shorter prompt is neither attended to nor generated.
out = default_sampler(model).sample(
    model,
    prompt_ids=prompt["input_ids"],
    attention_mask=prompt["attention_mask"],
    seq_len=prompt["input_ids"].shape[1] + 128,
    generator=torch.Generator("cuda").manual_seed(0),
)
answers = tokenizer.batch_decode(
    out.tokens[:, prompt["input_ids"].shape[1] :], skip_special_tokens=True
)
print(answers)
```

## Installation for development

DLMKit needs Python 3.11 or later and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/nishide-dev/dlmkit.git
cd dlmkit
uv sync --all-extras
```

The required dependencies are torch, transformers, safetensors and
huggingface_hub. Optional integrations are extras, imported only when used:
`lightning`, `diffusers`, `peft`, `datasets` and `eval` (`uv sync` without
`--all-extras` leaves them out, and their tests are then skipped).

```python
import dlmkit

print(dlmkit.__version__)
```

## Planned usage

The example below shows the intended shape of the parts of the API that are not
implemented yet (LoRA on the published ports); names and arguments may change.

```python planned
import torch
from dlmkit.models import load_published

model = load_published("llada-8b-instruct", dtype=torch.bfloat16)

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

The tests that need an extra live in `tests/extras/<name>` and are skipped when
its libraries are missing; with `DLMKIT_TEST_EXTRAS=lightning,peft` (as in CI)
such a skip fails the run. The torchao tests run with
`DLMKIT_TEST_EXTRAS=torchao uv run --group torchao pytest tests/extras/torchao`.
The DDP test starts two processes; `-m "not ddp"` deselects it.

`bash scripts/check_wheel.sh` builds the wheel, installs it without extras into a
fresh environment and imports it (`--python 3.15` for another Python, `--lowest`
for the lower bounds of the required dependencies).

## License

Apache-2.0. See [LICENSE](LICENSE).
