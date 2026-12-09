# DLMKit

[日本語](docs/README-ja.md)

DLMKit is a PyTorch library for research on diffusion language models,
discrete (masked, uniform) and continuous (Gaussian, embedding-space) alike.
A model is assembled from components (a forward process, a network, a
parameterization, an objective), so that one component can be swapped in one
line while the rest stays fixed. The library is built on the Hugging Face
ecosystem: every part that holds weights is a transformers `PreTrainedModel`,
so that saving, loading, the Hub, PEFT, quantization and `device_map` work as
they do for any transformers model, and published diffusion language models
load through the same entry point.

## Status

Alpha. The current release is 0.2.8
([release notes](docs/releases/v0.2.8.md)), which passes extra training
inputs of the composed model (such as a class label) to the objective, with a
guide to training a conditional method, documents sharing a model that holds
your own components with transformers' custom-code mechanism, and refuses at
assembly a process that declares an unknown capability; 0.2.7
([release notes](docs/releases/v0.2.7.md)) added a training batch
loader whose position is saved and restored (`dlmkit.data.ShuffledBatches`,
for exactly resumed Lightning runs), and refused a diffusion time that is not
a tensor with a `TypeError`; 0.2.6
([release notes](docs/releases/v0.2.6.md)) added a likelihood bound of
the continuous-time chain of a model that outputs a score
(`ScoreEntropyLikelihoodBound`, `score_entropy_nelbo`), and made
`UnconditionalGeneration` report a non-finite sample-mean generative
perplexity instead of raising; 0.2.5
([release notes](docs/releases/v0.2.5.md)) added evaluation on a
schedule during training (`EvaluationCallback` for Lightning,
`EvaluationTrainerCallback` for transformers' `Trainer`), a likelihood bound
of the finite-step chain of a sampler for masked and uniform diffusion
(`DiscreteTimeLikelihoodBound`), and an opt-in random assignment of the time
strata to the rows of a batch (`permute_strata`), and made the masked
perplexity bound `inf` instead of raising `OverflowError` for very large
estimates; 0.2.4
([release notes](docs/releases/v0.2.4.md)) added the evaluation task
`HeldOutBatchOneLoss` (a model's own objective on held-out sequences, each
passed alone; not a likelihood) and wrote the model's process,
parameterization and objective in clear into every evaluation record; 0.2.3
([release notes](docs/releases/v0.2.3.md)) let the masked-diffusion
likelihood bound evaluate schedules with `alpha(1) > 0` (the MDLM preset as
trained) and refused a Python number given where a time-like tensor is
expected with a `TypeError`; 0.2.2
([release notes](docs/releases/v0.2.2.md)) added the documentation site, let
a redefined component class (a re-run notebook cell, a reloaded module)
replace its registration, made three helpers for component authors public
and removed `convert_legacy_state_dict`; 0.2.1
([release notes](docs/releases/v0.2.1.md)) added `model.generate` and let the
LLaDA and Dream ports take a structured attention mask and position ids; 0.2.0 ([release notes](docs/releases/v0.2.0.md)) added the state fields
and capabilities that structured methods need, and block diffusion (BD3-LMs);
0.1.4 ([release notes](docs/releases/v0.1.4.md)) changed how published
models are loaded and removed names of 0.1.3 (its notes list each change);
0.1.2 ([release notes](docs/releases/v0.1.2.md)) renamed public names of
0.1.1; the first was 0.1.0
([release notes](docs/releases/v0.1.0.md)). The API may still change in later
0.x releases. What it contains:

- The mathematics as pure functions (`dlmkit.functional`) and the components
  without weights: forward processes (`dlmkit.processes`), noise schedules and
  time distributions (`dlmkit.schedules`), parameterizations
  (`dlmkit.parameterizations`) and objectives (`dlmkit.objectives`), each
  reconstructible from a plain configuration (`dlmkit.registry`).
- The networks (DDiT, Transformer, ELF) and representations as transformers
  models, and the composed model `dlmkit.models.DiffusionLanguageModel`: one
  `PreTrainedModel` with one configuration and the loss inside `forward`.
  Presets build MDLM, SEDD and ELF, and `convert_checkpoint` reads the
  published mdlm-owt, sedd-small, sedd-noeos-owt and ELF-B weights. Block
  diffusion (BD3-LMs) can be trained and sampled block by block
  (`bd3lm_config`, `BlockDiffusionObjective`, `BlockDiffusionSampler`,
  without a key-value cache). The four published OWT checkpoints
  (`kuleshov-group/bd3lm-owt-block_size4`, `8`, `16` and `1024-pretrain`)
  are read with `from_pretrained` or `load_published("bd3lm-owt-block-size4")`
  at pinned revisions, with the block size and time range they store. Their
  logits first missed the pre-registered criterion against the publishers'
  network (float32 on the CPU, differences up to 7e-4 against 1e-4), traced
  to the float32 expression of the rotary frequencies; read with the
  publishers' expression (`DDiTConfig(rotary_frequencies="reciprocal")`),
  they were equal to the publishers' bit for bit on the twelve recorded
  inputs, and are marked output-validated
  ([docs/validation.md](docs/validation.md)).
- Samplers outside the model (`dlmkit.samplers`: masked ancestral, confidence
  unmasking, interpolating ancestral, SEDD's analytic sampler, Gaussian
  ancestral, the probability-flow ODE and ELF's), with one call, an explicit
  generator, prompts kept fixed under absorbing diffusion, and a step form in
  the shape of a Diffusers scheduler that a generic loop drives to the same
  result. The components, networks and samplers reproduce the
  [recorded reference outputs](docs/validation.md#agreement-with-recorded-reference-outputs) and samples bit for bit on
  the CPU for the recorded configurations (tiny models, and the four
  published weights above).
- Ports of the published LLaDA and Dream networks, read from the publishers'
  repositories with `DiffusionLanguageModel.from_pretrained` (or by name at
  its pinned revision with `load_published("llada-8b-instruct")`; the
  publishers' code is never run),
  with presets for fine-tuning them (`llada_config`, `dream_config`,
  `diffucoder_config`). Eight published models load into the two ports:
  LLaDA-8B-Base, LLaDA-8B-Instruct and LLaDA 1.5 (LLaDA's network), and
  Dream-v0-Base-7B, Dream-v0-Instruct-7B and DiffuCoder-7B Base, Instruct and
  cpGRPO (Dream's network). For six of them (both LLaDA-8B, LLaDA 1.5, both
  Dream-v0 and DiffuCoder-7B-cpGRPO), the ports' logits match the
  publishers' networks bit for bit on seven fixed inputs (bfloat16 on one GPU
  model, and three of the inputs in float32 on the CPU), and the default
  samplers reproduce the publishers' generation routines token for token in
  the recorded configurations (bfloat16 on a GPU), with the versions given
  in [docs/validation.md](docs/validation.md). DiffuCoder-7B-Base and
  DiffuCoder-7B-Instruct were not downloaded: only their files were compared
  with the checked cpGRPO ones (the same network code; their configurations
  differ only in fields that do not change the network). Other option
  combinations are not verified, and the routines' defaults are not a
  recommendation of best-quality settings. DiffuCoder's weights are licensed
  for non-commercial research only ([docs/licensing.md](docs/licensing.md)). By default, LLaDA's port limits
  torch's process-wide attention backends during each attention call to
  match the publisher bit for bit: do not run it alongside other attention
  computations in the same process, or set `exact_attention_kernel=False`
  (["What a port is"](docs/models/index.md#what-a-port-is)).
- A port of the published Nemotron-Labs-Diffusion networks, **network
  only** (`load_published("nemotron-labs-diffusion-8b-instruct")` or
  `from_pretrained` of the publisher's repository; 3B, 8B and
  14B, Base and Instruct): transformers' own `Ministral3Model` with
  bidirectional attention (the diffusion mode), and the same weights in
  transformers' `Ministral3ForCausalLM` (the autoregressive mode,
  `load_published_causal_lm`). For the **8B Instruct** weights, both modes'
  logits match the publisher's network bit for bit (float32 on the CPU on
  short inputs; the bfloat16 comparison on a GPU is not yet run);
  the other five models are unverified. **Generation with the publisher's
  routine is not available** (block decoding with a causal prefix cache):
  the preset `nemotron_diffusion_config` names no default sampler, and
  DLMKit's masked samplers, which run on this network over the whole canvas,
  are not the publisher's routine and their output quality is unverified.
- Training with transformers' `Trainer` (no subclass; extra `accelerate`) and
  the Lightning module `dlmkit.training.DiffusionLanguageModule` (extra
  `lightning`), whose steps draw from seeds derived from the run's seed, the
  step and the process; evaluation tasks on a schedule of optimizer steps
  during training with either (`EvaluationCallback` for the Lightning module,
  `EvaluationTrainerCallback` for `Trainer`), with a record per evaluation;
  LoRA through
  the PEFT API; `device_map` offloading and quantized loading (torchao,
  bitsandbytes) through transformers.
- Evaluation (`dlmkit.evaluation`): DLMKit's own tasks (registered by name),
  a runner that records the metrics with their conditions (sampler, number
  of model calls, seed, model, versions), the pinned GPT-2 Large scorer for
  generative perplexity, entropy, a likelihood bound for masked diffusion
  (and, with a block size, for block diffusion), a likelihood bound of the
  finite-step chain of a sampler for masked and uniform diffusion
  (`DiscreteTimeLikelihoodBound`), a likelihood bound of the continuous-time
  chain of a model that outputs a score (`ScoreEntropyLikelihoodBound`; since
  0.2.6), the model's own objective
  on held-out sequences, each passed alone (`HeldOutBatchOneLoss`, for any
  objective; not a likelihood), the rules for comparing with a published value, sweeps over sampler
  settings with the generation budget (NFE) of each, and tasks tied to
  named conventions: 9 x 9 Sudoku as fixed-position infilling, 4 x 4 Sudoku
  and Countdown as zero-shot prompt completion (the d1 convention), and
  HumanEval single-line infilling on a fixed canvas.
- `dlmkit.data`: the packing conventions of MDLM, SEDD and ELF as pure
  functions; datasets are referenced by Hub id and revision, not distributed.
- Two optional bridges: `dlmkit.integrations.diffusers` (extra `diffusers`)
  wraps a DLMKit step form as a Diffusers scheduler that an unmodified
  `LLaDA2Pipeline` accepts (absorbing diffusion, networks that do not read
  the time; what the pipeline cannot reproduce is refused with an error) and
  drives Diffusers' text schedulers, absorbing and uniform, with a DLMKit
  model; `dlmkit.integrations.lm_eval` (extra `lm-eval`) lets
  lm-evaluation-harness evaluate a DLMKit model, with log-likelihoods as
  estimates of the masked-diffusion bound, which are not comparable with an
  autoregressive model's exact log-likelihoods.

The [release notes](docs/releases/) list what each version contains;
the design is described in [docs/concepts/](docs/concepts/index.md) and the
ports of published models in [docs/models/](docs/models/index.md).

## Installation

DLMKit needs Python 3.11 or later. It is not on a package index: install it
from the Git repository, at a release tag such as `v0.2.8` (or another tag or
commit after `@`).

```bash
pip install "dlmkit @ git+https://github.com/nishide-dev/dlmkit.git@v0.2.8"
pip install "dlmkit[accelerate,peft] @ git+https://github.com/nishide-dev/dlmkit.git@v0.2.8"
```

The required dependencies are torch, transformers, safetensors and
huggingface_hub. Optional features are extras, imported only when used; a
missing one is reported with the extra to install:

- `accelerate`: transformers' `Trainer` and loading with `device_map`.
- `lightning`: the Lightning training module.
- `peft`: LoRA and other adapters (the PEFT API, unchanged).
- `datasets`: reading datasets from the Hub (`dlmkit.data`, Sudoku).
- `diffusers`: the Diffusers bridge.
- `lm-eval`: the lm-evaluation-harness exit (`eval` is an alias of it, kept
  from DLMKit 0.1.0).

Quantized loading uses transformers' own integrations; install bitsandbytes
or torchao separately.

```python
import dlmkit

print(dlmkit.__version__)
```

## Quick start

The plain blocks (fenced `python` with no extra) form one script: run them in
order, since later blocks use names defined in earlier ones (such as `torch`,
`model`, `batch` and the imports). The blocks that need an extra (they import
Lightning, PEFT, transformers' `Trainer` or Diffusers) or the published
weights are separate scripts, each complete in itself: run each in its own
namespace, not between the plain blocks, whose names they reuse. The
documentation tests run them that way.

```python downloads
import torch

from dlmkit.models import DiffusionLanguageModel

# A publisher's repository of a ported family, recognised from its config.json
# and read by DLMKit's port of the network (no remote code is run).
model = DiffusionLanguageModel.from_pretrained(
    "GSAI-ML/LLaDA-8B-Instruct", dtype=torch.bfloat16
)
# The format, the commit read, the known checkpoint those files belong to (if
# any), whether it is output-validated (compared with the publisher's and
# meeting the comparison's criterion), and how the method (the preset) was
# chosen.
print(model.checkpoint_origin)
```

```python
import torch
from dlmkit import processes, registry, schedules

process = processes.MaskedDiffusion(
    schedules.LogLinearInterpolatingSchedule(eps=1e-3), mask_token_id=3
)

# Every component is written to a configuration by its registered name and
# arguments, and rebuilt from it. Names are unique within a kind of component
# (the objective "elf" and the sampler "elf" are two components), so the
# configuration is read with its kind.
config = process.to_config()
assert config["type"] == "masked" and config["schedule"]["type"] == "log_linear"
rebuilt = registry.from_config(config, kind=processes.GenerativeProcess)
assert rebuilt.to_config() == config
assert processes.GenerativeProcess.from_config(config).to_config() == config

# Random functions take an explicit generator; t = 0 is data, t = 1 is noise.
x0 = torch.tensor([[0, 1, 2, 1]])
noisy = process.corrupt(
    x0, torch.tensor([0.5]), generator=torch.Generator().manual_seed(0)
)
print(noisy.state.x)
```

```python
import tempfile

from dlmkit.models import DiffusionLanguageModel, mdlm_config
from dlmkit.objectives import MDLMObjective
from dlmkit.schedules import UniformTimeSampler

# MDLM at a small size: a DDiT network, masked diffusion, SUBS and the MDLM
# objective, as one transformers model with one config.json.
config = mdlm_config(vocab_size=64, hidden_size=32, num_layers=2, num_heads=2)
model = DiffusionLanguageModel(config)

# Train: the loss is computed inside forward.
batch = torch.randint(0, 63, (4, 16))
loss = model(input_ids=batch, generator=torch.Generator().manual_seed(0)).loss
loss.backward()

# Swap exactly one component; the saved configuration follows.
model.swap(objective=MDLMObjective(UniformTimeSampler(low_discrepancy=False)))
with tempfile.TemporaryDirectory() as directory:
    model.save_pretrained(directory)
    reloaded = DiffusionLanguageModel.from_pretrained(directory)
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

# model.generate hands the call to that sampler, or to the one given, and
# returns its output unchanged; the sampling stays outside the model.
same = model.generate(
    sampler=sampler,
    prompt_ids=prompt,
    seq_len=16,
    generator=torch.Generator().manual_seed(0),
)
assert torch.equal(same.tokens, out.tokens)
```

```python
from dlmkit.models import bd3lm_config

# Block diffusion (BD3-LMs) at a small size: train on blocks of 4 tokens,
# then sample block by block with the preset's default sampler, each call on
# the clean prefix and the current block (no key-value cache).
block_model = DiffusionLanguageModel(
    bd3lm_config(block_size=4, vocab_size=64, hidden_size=32, num_layers=2, num_heads=2)
)
block_model(input_ids=batch, generator=torch.Generator().manual_seed(0)).loss.backward()
out = block_model.generate(
    prompt_ids=prompt,
    seq_len=16,
    generator=torch.Generator().manual_seed(0),
)
assert torch.equal(out.tokens[:, :4], prompt) and out.nfe == 12
```

```python extra=accelerate
import tempfile

from transformers import Trainer, TrainingArguments

from dlmkit.models import DiffusionLanguageModel, mdlm_config
from dlmkit.training import (
    DiffusionLanguageModelCollator,
    EMATrainerCallback,
    StepSeedCallback,
)

# Fine-tune on prompt-completion pairs with transformers' Trainer, unchanged:
# the prompt is context (kept clean, not scored), the completion is noised.
model = DiffusionLanguageModel(
    mdlm_config(vocab_size=64, hidden_size=32, num_layers=2, num_heads=2)
)
examples = [{"prompt_ids": [1, 2, 3], "completion_ids": [4, 5, 6, 7]}] * 8
ema = EMATrainerCallback(decay=0.999)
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
        # Always gives labels (-100 at padding and over the prompt), which
        # Trainer needs to report eval_loss; a custom collator should too.
        data_collator=DiffusionLanguageModelCollator(pad_token_id=0),
        # Seeds each step from (seed, step, process); keeps a moving average.
        callbacks=[StepSeedCallback(), ema],
    )
    trainer.train()
    # Save the moving average of the weights.
    with ema.ema_weights(model):
        trainer.save_model(directory)
    reloaded = DiffusionLanguageModel.from_pretrained(directory)
```

```python extra=lightning
import tempfile

import lightning as L

from dlmkit.models import DiffusionLanguageModel, mdlm_config
from dlmkit.training import (
    DiffusionLanguageModelCollator,
    DiffusionLanguageModule,
    EMACallback,
)

# Lightning: each step draws from seeds derived from (seed, step, rank), so two
# runs give the same weights and the processes of a DDP run draw differently.
model = DiffusionLanguageModel(
    mdlm_config(vocab_size=64, hidden_size=32, num_layers=2, num_heads=2)
)
collate = DiffusionLanguageModelCollator(pad_token_id=0)
batch = collate([{"input_ids": [5, 6, 7, 8, 9]}, {"input_ids": [1, 2, 3]}] * 2)
module = DiffusionLanguageModule(model, seed=0, learning_rate=3e-4, warmup_steps=10)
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
    # Here one fixed batch twice, to show the API; real training batches
    # should come shuffled (the preset's time strata follow the row order).
    trainer.fit(module, iter([batch] * 2), iter([batch]))
    # Save the moving average as a transformers model.
    with ema.ema_weights(module):
        model.save_pretrained(directory)
```

```python extra=peft
import tempfile

import torch
from peft import LoraConfig, PeftModel, get_peft_model

from dlmkit.models import DiffusionLanguageModel, mdlm_config

# LoRA through the PEFT API, with the network's layer names as targets.
base = DiffusionLanguageModel(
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
        DiffusionLanguageModel.from_pretrained(f"{directory}/base"),
        f"{directory}/adapter",
    )
    merged = reloaded.merge_and_unload()  # a DiffusionLanguageModel again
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
model = DiffusionLanguageModel(tiny)
loss = model(input_ids=batch, generator=torch.Generator().manual_seed(0)).loss
loss.backward()
```

```python
from dlmkit.evaluation import (
    MaskedLikelihoodBound,
    SudokuInfilling,
    evaluate,
    generate_sudoku,
)
from dlmkit.samplers import MaskedAncestralSampler
from dlmkit.schedules import LinearTimeGrid

# A generation task: Sudoku as fixed-position infilling (the givens are fixed,
# the empty cells generated). The record holds the metrics with what produced
# them: the data's hash, the sampler's configuration, the number of model
# calls, the generator's seed and state, the model and the versions.
puzzles, solutions = generate_sudoku(
    4, blanks=30, generator=torch.Generator().manual_seed(0)
)
digits = DiffusionLanguageModel(
    mdlm_config(vocab_size=11, hidden_size=32, num_layers=2, num_heads=2)
)
result = evaluate(
    digits,
    SudokuInfilling(puzzles, solutions),
    sampler=MaskedAncestralSampler(LinearTimeGrid(8), final_step="argmax"),
    generator=torch.Generator().manual_seed(0),
)
print(result.metrics["solved"], result.conditions["nfe"])
record = result.to_json()

# A model-scoring task, without a sampler: an estimate of an upper bound on
# the negative log-likelihood of held-out sequences under masked diffusion (of
# the model that starts from all masks; the preset's schedule, with
# alpha(1) = 1e-3, is evaluated as trained), in nats per token, with the
# spread of independent replicates.
bound_model = DiffusionLanguageModel(
    mdlm_config(vocab_size=64, hidden_size=32, num_layers=2, num_heads=2)
)
bound = evaluate(
    bound_model,
    MaskedLikelihoodBound(batch.tolist(), num_time_samples=8, num_replicates=4),
    generator=torch.Generator().manual_seed(0),
)
print(bound.metrics["nelbo"], bound.metrics["nelbo_standard_error"])
```

`DiffusionLanguageModel.from_pretrained` reads DLMKit's own saved models and
the publishers' checkpoints of the ported families (LLaDA, Dream and
DiffuCoder, Nemotron-Labs-Diffusion, BD3-LMs), recognised from their `config.json`, with
transformers' loading options (`dtype`, `device_map`, `quantization_config`,
`revision`, ...). Without `revision`, the latest files are read, as
transformers does. A publisher's files describe the network only, so the
method around it comes from `preset=`, else from the known repository, else
from the format's default preset; `model.checkpoint_origin` records the format,
the commit read, the known checkpoint the files belong to, whether its
outputs were compared with the publisher's (`verified`), and how the method was
chosen. `load_published(name)` reads a known checkpoint at its pinned revision
(`"llada-8b-base"`, `"llada-8b-instruct"`, `"llada-1.5"`, `"dream-v0-base-7b"`,
`"dream-v0-instruct-7b"`, `"diffucoder-7b-base"`, `"diffucoder-7b-instruct"`,
`"diffucoder-7b-cpgrpo"`, `"nemotron-labs-diffusion-{3b,8b,14b}-{base,instruct}"`,
`"bd3lm-owt-block-size{4,8,16,1024-pretrain}"`).
The outputs of LLaDA-8B-Base and -Instruct, LLaDA 1.5, Dream-v0-Base and
-Instruct-7B, DiffuCoder-7B-cpGRPO, Nemotron-Labs-Diffusion 8B Instruct and the
four BD3-LM checkpoints at those revisions were compared with the publishers' (see
[docs/validation.md](docs/validation.md)); the others are known and pinned but
not output-validated.
`convert_checkpoint(name, path)` reads the published MDLM, SEDD and ELF
checkpoints (`"mdlm-owt"`, `"sedd-small"`, `"sedd-noeos-owt"`, `"elf-b"`), which
are not in transformers' layout, from a local file or directory into a float32
model on the CPU. The blocks below download published weights (about 16 GB in
bfloat16 for LLaDA-8B, about 15 GB for DiffuCoder-7B-cpGRPO); those that
generate need a GPU.

```python downloads
import torch
from transformers import PreTrainedTokenizerFast

from dlmkit.models import DiffusionLanguageModel

# LLaDA-8B-Instruct, read by DLMKit's port of the network (no remote code).
model = DiffusionLanguageModel.from_pretrained(
    "GSAI-ML/LLaDA-8B-Instruct", dtype=torch.bfloat16
).to("cuda")
# The publisher's tokenizer, read without the publisher's code, at the commit
# the weights came from.
tokenizer = PreTrainedTokenizerFast.from_pretrained(
    "GSAI-ML/LLaDA-8B-Instruct",
    revision=model.checkpoint_origin.commit,
    padding_side="left",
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
out = model.generate(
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

```python downloads
import torch
from peft import LoraConfig, get_peft_model
from transformers import BitsAndBytesConfig

from dlmkit.models import DiffusionLanguageModel

# LoRA through PEFT on a port over 4-bit weights (bitsandbytes, on a GPU), as
# checked by hand on both Instruct ports. Offline, pass use_kernels=False:
# transformers otherwise fetches kernels from the Hub.
model = DiffusionLanguageModel.from_pretrained(
    "GSAI-ML/LLaDA-8B-Instruct",
    dtype=torch.bfloat16,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    ),
    device_map={"": 0},
)
lora = get_peft_model(
    model, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"])
)
batch = torch.randint(0, 126336, (2, 64), device="cuda")  # below the mask id
lora(input_ids=batch).loss.backward()
```

```python downloads
import torch
from transformers import Qwen2Tokenizer

from dlmkit.models import DiffusionLanguageModel
from dlmkit.samplers import DreamSampler

# DiffuCoder runs on Dream's port; its known repository gives it DiffuCoder's
# preset. Its routine ends the time grid at 1e-12; these are the model card's
# settings (one token per step).
model = DiffusionLanguageModel.from_pretrained(
    "apple/DiffuCoder-7B-cpGRPO", dtype=torch.bfloat16
).to("cuda")
tokenizer = Qwen2Tokenizer.from_pretrained(
    "apple/DiffuCoder-7B-cpGRPO", revision=model.checkpoint_origin.commit
)
text = tokenizer.apply_chat_template(
    [{"role": "user", "content": "Write a function that reverses a list."}],
    add_generation_prompt=True,
    tokenize=False,
)
prompt = tokenizer(text, add_special_tokens=False, return_tensors="pt")
sampler = DreamSampler(
    256,
    eps=1e-12,
    algorithm="entropy",
    algorithm_temperature=0.0,
    temperature=0.4,
    top_p=0.95,
    top_k=None,
)
out = sampler.sample(
    model,
    prompt_ids=prompt["input_ids"].to("cuda"),
    seq_len=prompt["input_ids"].shape[1] + 256,
    generator=torch.Generator("cuda").manual_seed(0),
)
answer = tokenizer.decode(out.tokens[0, prompt["input_ids"].shape[1] :])
print(answer.split("<|dlm_pad|>")[0])
```

```python extra=diffusers
import torch
from diffusers.pipelines.llada2.pipeline_llada2 import LLaDA2Pipeline

from dlmkit.integrations.diffusers import DLMKitScheduler, PipelineModel
from dlmkit.models import DiffusionLanguageModel, mdlm_config
from dlmkit.samplers import MaskedAncestralSampler
from dlmkit.schedules import LinearTimeGrid

# MDLM's network ignores the time, which Diffusers' text pipelines never pass.
model = DiffusionLanguageModel(
    mdlm_config(vocab_size=64, hidden_size=32, num_layers=2, num_heads=2)
).eval()
sampler = MaskedAncestralSampler(LinearTimeGrid(8))

# DLMKit's step form as the scheduler of an unmodified LLaDA2Pipeline, and the
# model in the call the pipeline makes of its network.
pipe = LLaDA2Pipeline(
    model=PipelineModel(model), scheduler=DLMKitScheduler(sampler.scheduler(model))
)
pipe.set_progress_bar_config(disable=True)
prompt = torch.tensor([[1, 2, 3, 4]])
out = pipe(
    input_ids=prompt,
    gen_length=12,
    block_length=16,  # one block over the prompt and the generated positions
    num_inference_steps=8,
    mask_token_id=63,
    output_type="seq",
    generator=torch.Generator().manual_seed(0),
)

# With one block, the pipeline gives the tokens of DLMKit's own sampler.
own = sampler.sample(
    model, prompt_ids=prompt, seq_len=16, generator=torch.Generator().manual_seed(0)
)
assert torch.equal(out.sequences, own.tokens[:, 4:])
```

```python downloads
import lm_eval
import torch
from transformers import PreTrainedTokenizerFast

from dlmkit.integrations.lm_eval import HarnessLM
from dlmkit.models import load_published
from dlmkit.samplers import LLaDASampler

# LLaDA-8B-Base at its pinned revision, whose outputs were validated.
model = load_published("llada-8b-base", dtype=torch.bfloat16).to("cuda")
tokenizer = PreTrainedTokenizerFast.from_pretrained(
    "GSAI-ML/LLaDA-8B-Base", revision=model.checkpoint_origin.commit
)

# An exit to lm-evaluation-harness's benchmarks: generation with an explicit
# sampler and seed; log-likelihoods are Monte Carlo estimates of a lower bound
# (the masked-diffusion ELBO), not exact. The settings are recorded in
# results["config"]["dlmkit"].
lm = HarnessLM(
    model,
    tokenizer,
    sampler=LLaDASampler(num_steps=64),
    seed=0,
    max_gen_toks=64,
    likelihood_time_samples=128,
)
results = lm_eval.simple_evaluate(model=lm, tasks=["arc_easy"])
print(results["results"]["arc_easy"], results["config"]["dlmkit"]["likelihood"])
```

## Supported versions and validation

- **Python**: 3.11 or later. CI runs the tests on Python 3.11 and installs
  and imports the wheel on Python 3.11 and 3.15.
- **Required dependencies**: torch 2.7 or later, transformers 5.18.0 or
  later, safetensors 0.8.0 or later, huggingface_hub 1.31.0 or later. The
  tests run with the versions in `uv.lock` (torch 2.15.0, transformers
  5.26.0). At the lower bounds (torch 2.7.0, transformers 5.18.0), CI only
  imports the wheel; the model, sampler, training, PEFT, offloading and
  bridge tests were run there by hand.
- **Extras**: accelerate 1.3.0, lightning 2.5, peft 0.22.0, datasets 5.1.0,
  diffusers 0.43.0 and lm-eval 0.4.13 or later. Diffusers and lm-eval are
  tested with these releases only.
- **CI** (CPU only, no downloads): the whole test suite with every extra,
  including the comparisons with the recorded reference outputs on tiny
  models, the documentation's examples, and the wheel checks above.
- **Opt-in local runs** (published weights, not in CI): the comparisons with
  the recorded reference outputs on the mdlm-owt, sedd-small, sedd-noeos-owt and
  ELF-B weights; the ports against the publishers' networks and generation
  routines (LLaDA-8B Base and Instruct, LLaDA 1.5, Dream-v0 Base and
  Instruct, DiffuCoder-7B-cpGRPO, on a GPU), and the Nemotron-Labs-Diffusion
  port's two attention modes (8B Instruct; compared in float32 on the CPU
  only, the bfloat16 comparison on a GPU has not been run); the
  pinned GPT-2 Large scorer; and
  manual GPU checks of bitsandbytes loading and of a 4-bit LoRA step on both
  Instruct ports, and QLoRA training and adapter reloading of
  LLaDA-8B-Instruct.

[docs/validation.md](docs/validation.md) summarises each comparison (what
was compared with what, hardware, precision and agreement), the results of
the training and fine-tuning runs, and what is not verified.

## Limitations

- Sampling switches the model to eval mode for its duration and restores each
  module's mode afterwards. Do not sample a model object while it is being
  trained, or sampled by another call, in another thread.
- LoRA on the published ports over 4-bit weights: LLaDA-8B-Instruct was
  fine-tuned at full size (QLoRA, 2,984 steps on 4 x 4 Sudoku) and its
  saved adapter, loaded back into a freshly loaded quantised base,
  reproduced the logits and generations bit for bit
  ([docs/validation.md](docs/validation.md#qlora-fine-tuning-of-llada-8b-instruct)); the task's
  solution boards recur in training, so the score shows that the path
  works, not reasoning ability. Dream-v0-Instruct-7B is checked only by one
  forward, backward and optimizer step. On the other ports, saving and
  reloading adapters is tested on DLMKit's own networks only.
- The published-model routines' options that change particular tokens'
  logits (LLaDA's `logits_eos_inf`, `confidence_eos_eot_inf` and the
  end-of-thinking boost) and LLaDA's `var_generate` are not reproduced.
  Nemotron-Labs-Diffusion's generation routines (block decoding with a
  causal prefix cache, self-speculation and its LoRA adapter) and its joint
  autoregressive and block-diffusion training loss are not implemented.
  Dream's context-adaptive noise rescheduling (CART) is not implemented: the
  paper does not determine it (the geometric distribution and its parameter,
  the loss normalisation). The presets' objective normalises per target
  token of the batch; LLaDA's supervised fine-tuning normalisation (per
  sequence by response length) is `MDLMObjective(normalization="sequence")`.

## Documentation

The documents under `docs/` are in English, except the Japanese version of
this README.

- [docs/concepts/](docs/concepts/index.md): the design (components, the model,
  samplers, block diffusion, data, evaluation, training and integrations,
  dependency rules)
- [docs/models/](docs/models/index.md): the ports of published models
  (loading, LLaDA and Dream, Nemotron-Labs-Diffusion, BD3-LMs, adding a port)
- [docs/validation.md](docs/validation.md): what was compared with what
  (recorded reference outputs, the publishers' networks and routines,
  published numbers), how closely it agreed, and what is not verified
- [docs/licensing.md](docs/licensing.md): the licence, the licences of the
  weights and datasets DLMKit can load, and the handling of reference
  implementations
- [docs/releases/](docs/releases/README.md): release notes and the release procedure

The same documents, except `docs/releases/` (the release notes and the release
procedure, which stay on GitHub), with an API reference generated from the
docstrings, are built into a site that each push to `main` deploys to
https://nishide-dev.github.io/dlmkit/.

## Development

DLMKit is developed with [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/nishide-dev/dlmkit.git
cd dlmkit
uv sync --all-extras
uv run ruff check . && uv run ruff format --check . && uv run ty check && uv run pytest -n 24
```

The tests that need an extra live in `tests/extras/<name>` and are skipped when
its libraries are missing; with
`DLMKIT_TEST_EXTRAS=accelerate,datasets,diffusers,lightning,lm-eval,peft` (as in
CI) such a skip fails the run. The torchao tests run with
`DLMKIT_TEST_EXTRAS=torchao uv run --group torchao pytest tests/extras/torchao`.
The DDP test starts two processes; `-m "not ddp"` deselects it.

`bash scripts/check_wheel.sh` builds the wheel, installs it without extras into a
fresh environment and imports it (`--python 3.15` for another Python, `--lowest`
for the lower bounds of the required dependencies).

The documentation site (https://nishide-dev.github.io/dlmkit/) is built with
[Zensical](https://zensical.org/) from the documents under `docs/` and the
docstrings, with the settings in `zensical.toml` and the dependency group
`docs`. `zensical serve` previews it at http://localhost:8000 and rebuilds it
on changes; `zensical build` writes the static site to `site/` and fails on
broken links, missing anchors and API references that do not resolve (strict
mode). Strict mode does not see Markdown that renders wrongly without breaking
a link, so `scripts/check_site_html.py` then reads the pages of a fresh
`zensical build --clean` (it does not notice a stale `site/`) and fails on a
line shown as text that starts with a list marker or a code fence, and on a page
whose numbers of code blocks and headings differ from its source's. Text meant
to start a line with a marker is reported too; each finding says what to do (put
it in a code span or rephrase it). The source counter understands ATX headings
and fences of backticks or tildes, also in list items, but not fences in
blockquotes, setext headings, raw HTML headings or indented code blocks; the
documents avoid these, and a test refuses the first three (a setext heading
inside a blockquote is not detected at all). On the API reference
pages, whose headings and code blocks come from the docstrings, only the text is
checked. CI builds and checks the site for every pull request and publishes it
from `main`.

```bash
uv run --only-group docs zensical serve
uv run --only-group docs zensical build --clean
uv run --only-group docs python scripts/check_site_html.py
```

The CI job `deploy` publishes the site only from the run of the commit that is
the head of `main` when the job starts; a run of an older commit publishes
nothing. If the head's run fails or is cancelled (or cannot read the head of
`main`), the site stays at an older commit until that run is re-run, on GitHub or
with `gh`: a failed run by re-running its failed jobs
(`gh run rerun <run id> --failed`), a cancelled run by re-running the whole
run (`gh run rerun <run id>`).

## License

Apache-2.0. See [LICENSE](LICENSE).
