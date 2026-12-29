# Train and sample a model

This guide goes through DLMKit's main steps with one model: a LLaDA network under the publishers' names, saved and read with transformers' Auto classes, and the diffusion method held outside it. You build and save a small network, generate with it, compute the loss, choose a sampler, swap the objective, evaluate, and train with Lightning and with transformers' `Trainer`. The later sections do the same, where they differ, with Dream, Nemotron-Labs-Diffusion, transformers' DiffusionGemma, MDLM, BD3-LM, FLUNG and Nemotron-Labs-Sigma. SEDD, UDLM, Duo, ELF and the diffusion over an embedding table have no section here: their pages ([SEDD](../models/mdlm-and-sedd.md#sedd), [UDLM and Duo](../models/udlm-and-duo.md#the-model), [ELF](../models/elf.md#the-model), [Diffusion over an embedding table](../models/embedding-diffusion.md)) have an example each. The test-suite runs the code blocks of this page on the CPU and without downloads: the blocks of sections 1 to 6 and 9 to 15 in order, like the cells of a notebook, and each training block (sections 7 and 8, which need an extra) in a separate run after the blocks of sections 1 to 6.

Status: implemented (since 0.4.0). The method and its presets are imported from `dlmkit.methods`, the models from `dlmkit.models`, and the two training entry points from `dlmkit.training`. [Models and methods](../concepts/methods.md) describes the design, and [What the tests compare](../validation/models-and-methods.md) what was checked.

## 1. Build a network

`import dlmkit.models` registers the publisher-named configurations and networks of LLaDA (`model_type` `"llada"`), and of [the other families](../concepts/methods.md#the-families), all but DiffusionGemma, with `AutoConfig` and `AutoModel` for this process. LLaDA's configuration takes the publishers' field names; transformers' standard names read the same fields.

```python
import tempfile

import torch
from transformers import AutoConfig, AutoModel

from dlmkit.models import LLaDAConfig, LLaDAModelLM

MASK = 63  # the last id of a vocabulary of 64
config = LLaDAConfig(
    d_model=32,
    n_layers=2,
    n_heads=4,
    mlp_hidden_size=48,
    vocab_size=64,
    max_sequence_length=64,
    mask_token_id=MASK,
    pad_token_id=0,
    eos_token_id=0,
)
assert config.hidden_size == config.d_model == 32
torch.manual_seed(0)
model = LLaDAModelLM(config)
# The parameters have the published checkpoint's names.
assert "model.transformer.blocks.0.q_proj.weight" in model.state_dict()

# save_pretrained writes the network alone; AutoModel reads it back.
with tempfile.TemporaryDirectory() as directory:
    model.save_pretrained(directory)
    assert AutoConfig.from_pretrained(directory).model_type == "llada"
    reloaded = AutoModel.from_pretrained(directory)
assert type(reloaded) is LLaDAModelLM
for name, value in model.state_dict().items():
    assert torch.equal(reloaded.state_dict()[name], value)
```

A published LLaDA-8B checkpoint is read the same way, with `AutoModel.from_pretrained(<its directory or repository>)`; this guide does not download one.

## 2. Generate

`model.generate` returns the prompts with the generated tokens after them. LLaDA's runs the publisher's generation routine, with its defaults for every setting that is left out: 128 new tokens in 128 steps. Fewer are enough here. The weights are random, so the tokens mean nothing.

```python
clean = torch.randint(0, MASK, (4, 12), generator=torch.Generator().manual_seed(0))
prompt = clean[:1, :4]
tokens = model.generate(
    prompt, max_new_tokens=8, steps=8, generator=torch.Generator().manual_seed(0)
)
assert tokens.shape == (1, 12)
assert torch.equal(tokens[:, :4], prompt)
```

LLaDA, Dream, Nemotron-Labs-Diffusion, Nemotron-Labs-Sigma and FLUNG have a `generate` of this kind. The arguments of these five are DLMKit's, not the publisher's: each takes a limited set of settings, some under another name than in the publisher's code, and refuses the rest (`TypeError`), so a call copied from a model card can fail. Each section has a table that sets the arguments beside the publisher's, and says what was checked: [LLaDA](../models/llada-and-dream.md#lladas-generate), [Dream and DiffuCoder](../models/llada-and-dream.md#dreams-generate), [Nemotron-Labs-Diffusion](../models/nemotron-labs-diffusion.md#generate), [Nemotron-Labs-Sigma](../models/nemotron-labs-sigma.md#generate) and [FLUNG](../models/flung.md#generate). DiffusionGemma's `generate` is transformers' own, with transformers' arguments. The other models are sampled with a sampler, as in section 4.

## 3. Compute the training loss

The method holds the noise process and the training objective. It is built in code: nothing about it was saved with the network. `llada_method` returns the components of LLaDA's training ([The presets](../concepts/methods.md#the-presets)); here its mask token is the small vocabulary's. `method.loss(model, batch, generator=...)` checks that the model fits the method and returns the objective's output. The batch is a dict of the training inputs: `input_ids`, and optionally `attention_mask`, `labels` and what the objective takes besides ([Prediction and loss](../concepts/model.md#prediction-and-loss)).

```python
from dlmkit.methods import llada_method

method = llada_method(mask_token_id=MASK)
model.train()
batch = {"input_ids": clean}
generator = torch.Generator().manual_seed(1)
output = method.loss(model, batch, generator=generator)
loss = output.loss
loss.backward()
assert model.get_input_embeddings().weight.grad is not None
model.zero_grad()
```

## 4. Sample

A sampler runs on any model whose method it fits, also on one without a `generate`, and takes the model and, as `method=`, the method. `llada_sampler()` returns the publisher's generation routine with its defaults (`LLaDASampler()`, 128 steps). `generate` runs this sampler, so the same settings and the same seed give the same tokens:

```python
from dlmkit.methods import llada_sampler
from dlmkit.samplers import LLaDASampler

assert llada_sampler().num_steps == 128
sampler = LLaDASampler(num_steps=8)
generator = torch.Generator().manual_seed(0)
out = sampler.sample(
    model, method=method, prompt_ids=prompt, seq_len=12, generator=generator
)
assert torch.equal(out.tokens, tokens)
```

The class of the model declares LLaDA's method, so `method=` can be left out here ([The defaults of a class](../concepts/samplers.md#the-defaults-of-a-class)). Pass it when the model was trained with another one.

The sampler puts the model and the method in evaluation mode while it runs and restores their modes afterwards.

## 5. Swap one component

A method's components are read-only. `swap` returns a new method, built from copies and checked when it is built; the original is unchanged. Here the objective normalises the loss per sequence instead of per token.

```python
from dlmkit.objectives import MDLMObjective
from dlmkit.schedules import UniformTimeSampler

per_sequence = method.swap(
    objective=MDLMObjective(
        UniformTimeSampler(eps=1e-3, low_discrepancy=False), normalization="sequence"
    )
)
assert per_sequence is not method
assert method.objective.normalization == "token"
assert per_sequence.objective.normalization == "sequence"

try:
    method.objective = MDLMObjective()
except AttributeError as error:
    print(error)
else:
    raise AssertionError("setting a component should have been refused")
```

A model that does not fit the method is refused by the loss, the samplers and the evaluation. The check reads declarations only: it cannot tell which method the weights were trained with ([what is checked](../concepts/methods.md#binding)).

```python
from dlmkit.exceptions import IncompatibleComponentsError
from dlmkit.methods import mdlm_method

try:
    mdlm_method(mask_token_id=100).loss(model, batch)
except IncompatibleComponentsError as error:
    print(error)  # the mask token is outside the network's vocabulary
else:
    raise AssertionError("the loss should have been refused")
```

## 6. Evaluate

`evaluate` takes the model and, as the samplers do, the method as `method=`; a task that generates also takes a sampler, as `sampler=`. Either may be left out when the model's class declares a default that needs no setting. Dream, Nemotron-Labs-Sigma and FLUNG declare a sampler that needs one, so a task that generates has to be given `sampler=` for them ([which, and why](../concepts/evaluation/index.md#running-and-records)). The record describes the network (its class and the SHA-256 of its configuration; the SHA-256 of its weights only with `weights_sha256=True`, as here) and the method (its components, its time input, and the SHA-256 of its own tensors, `None` here because LLaDA's method holds none).

```python
from dlmkit.evaluation import HeldOutBatchOneLoss, evaluate

result = evaluate(
    model,
    HeldOutBatchOneLoss(clean.tolist(), num_replicates=2),
    method=method,
    generator=torch.Generator().manual_seed(0),
    weights_sha256=True,
)
identity = result.conditions["model"]
assert identity["class"].endswith("LLaDAModelLM")
assert len(identity["weights_sha256"]) == 64
assert identity["components"]["objective"]["config"]["type"] == "mdlm"
assert identity["method"] == {"time_input": "t", "state_sha256": None}
print(result.metrics)
```

## 7. Train with Lightning (extra `lightning`)

`DiffusionModule(model, method, ...)` takes the seeds and the optimizer's settings after the model and the method ([Lightning](../concepts/data-and-training.md#lightning-extra-lightning)). A checkpoint holds the model's tensors and the method's own tensors (none here), and no hyperparameters: loading it needs the model and the method again, and the settings are passed again too.

```python extra=lightning
from pathlib import Path

import lightning as L

from dlmkit.data import DiffusionCollator
from dlmkit.training import DiffusionModule

collate = DiffusionCollator(pad_token_id=0)
batch = collate([{"input_ids": row} for row in clean.tolist()])
module = DiffusionModule(model, method, seed=0, learning_rate=1e-3)
with tempfile.TemporaryDirectory() as directory:
    trainer = L.Trainer(
        max_steps=2,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        limit_val_batches=0,
        default_root_dir=directory,
    )
    # Iterators of batches stand in for data loaders: two training batches,
    # and a validation batch that limit_val_batches=0 leaves unread.
    trainer.fit(module, iter([batch, batch]), iter([batch]))
    checkpoint = Path(directory) / "last.ckpt"
    trainer.save_checkpoint(checkpoint)
    restored = DiffusionModule.load_from_checkpoint(
        checkpoint,
        model=LLaDAModelLM(config),
        method=llada_method(mask_token_id=MASK),
        seed=0,
        learning_rate=1e-3,
    )
for name, value in module.model.state_dict().items():
    assert torch.equal(restored.model.state_dict()[name], value)
```

## 8. Train with transformers' `Trainer` (extra `accelerate`)

`DiffusionTrainer(model=..., method=..., ...)` is a `Trainer` whose loss is the method's. It keeps the batch's `labels` column, which the network's `forward` does not name, and `trainer.evaluate()` gives the method's loss. `StepSeedCallback` seeds the objective's draws at each step.

```python extra=accelerate
from transformers import TrainingArguments

from dlmkit.data import DiffusionCollator
from dlmkit.training import DiffusionTrainer, StepSeedCallback

examples = [{"input_ids": row} for row in clean.tolist()]
with tempfile.TemporaryDirectory() as directory:
    trainer = DiffusionTrainer(
        model=model,
        method=method,
        args=TrainingArguments(
            directory,
            max_steps=2,
            per_device_train_batch_size=2,
            use_cpu=True,
            report_to=[],
            save_strategy="no",
            disable_tqdm=True,
        ),
        train_dataset=examples * 2,
        eval_dataset=examples,
        data_collator=DiffusionCollator(pad_token_id=0),
        callbacks=[StepSeedCallback()],
    )
    trainer.train()
    metrics = trainer.evaluate()
assert "eval_loss" in metrics
```

The trainer refuses, when it is built, `compute_metrics`, `TrainingArguments.torch_compile`, and more than one visible GPU in one process without distributed training. It does not move the method to the model's device: for training on a GPU, call `method.to(device)` before training. Training on a GPU was checked with tiny models under mixed precision only ([`DiffusionTrainer` under mixed precision](../validation/models-and-methods.md#diffusiontrainer-under-mixed-precision)). Mixed precision can change the gradients of an objective that uses the network's raw output more than once ([Training](../concepts/methods.md#training)).

## 9. Dream and DiffuCoder

`DreamConfig` takes transformers' Qwen2 field names, which the publishers use. The steps of sections 2 to 8 are the same, with `dream_method` and `dream_sampler` (`diffucoder_sampler` for DiffuCoder). `generate` needs two arguments: the number of new tokens, and `eps`, the one setting in which the routines of the two models differ, `1e-3` for Dream and `1e-12` for DiffuCoder ([Dream's `generate`](../models/llada-and-dream.md#dreams-generate)). Training the class on a GPU or under mixed precision was not checked.

```python
from dlmkit.methods import dream_method, dream_sampler
from dlmkit.models import DreamConfig, DreamModel
from dlmkit.samplers import DreamSampler

sizes = {
    "vocab_size": 64,
    "hidden_size": 32,
    "intermediate_size": 48,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "mask_token_id": MASK,
}
special = {"pad_token_id": 0, "bos_token_id": 0, "eos_token_id": 0}
dream = DreamModel(DreamConfig(**sizes, **special))
with tempfile.TemporaryDirectory() as directory:
    dream.save_pretrained(directory)
    dream = AutoModel.from_pretrained(directory)
assert type(dream) is DreamModel

method = dream_method(mask_token_id=MASK)
loss = method.loss(
    dream, {"input_ids": clean}, generator=torch.Generator().manual_seed(1)
).loss
assert torch.isfinite(loss)

tokens = dream.generate(
    prompt,
    max_new_tokens=8,
    eps=1e-3,
    steps=8,
    generator=torch.Generator().manual_seed(0),
)

# The same with the sampler.
assert dream_sampler().num_steps == 512
out = DreamSampler(8).sample(
    dream,
    method=method,
    prompt_ids=prompt,
    seq_len=12,
    generator=torch.Generator().manual_seed(0),
)
assert torch.equal(out.tokens, tokens)
```

Three things to know with the published files:

- Read the tokenizer with `Qwen2Tokenizer.from_pretrained(...)`. `AutoTokenizer` raises, because the files name a class in the publisher's code.
- The weights load in the dtype the file names, `bfloat16`. Pass `dtype=` for another.
- Building a `DreamModel` changes the configuration object it is given. Use a new configuration, or a copy, for each model:

```python
import copy

shared = DreamConfig(**sizes, **special)
shared.num_hidden_layers = 1
DreamModel(copy.deepcopy(shared))
assert len(shared.layer_types) == 2  # the copy was changed, not this object
DreamModel(shared)
assert len(shared.layer_types) == 1
```

## 10. Nemotron-Labs-Diffusion

`nemotron_diffusion_sampler()` has the values of the model card's example for the 8B Instruct model: blocks of 32, a threshold of 0.9 and the end-of-sequence id 11. The published **Base** models end at 2, and nothing warns about the wrong id, so pass the id of the model's configuration, as here, or leave it to `generate` below. The output is padded after each row's end; `lengths` has the ends.

```python
from dlmkit.methods import nemotron_diffusion_method, nemotron_diffusion_sampler
from dlmkit.models import NemotronLabsDiffusionConfig, NemotronLabsDiffusionModel

nemotron = NemotronLabsDiffusionModel(
    NemotronLabsDiffusionConfig(**sizes, head_dim=8, eos_token_id=2)
).eval()
eos = nemotron.config.eos_token_id
sampler = nemotron_diffusion_sampler(block_length=4, eos_token_id=eos, pad_token_id=eos)
out = sampler.sample(
    nemotron,
    method=nemotron_diffusion_method(mask_token_id=MASK),
    prompt_ids=prompt,
    seq_len=prompt.shape[1] + 8,  # a whole number of blocks after the prompt
)
```

The model's `generate` does the same with the defaults of its class: it reads the end-of-sequence id from the configuration, and cuts the tokens where the longest row ends:

```python
ids = nemotron.generate(prompt, max_new_tokens=8, block_length=4)
assert torch.equal(ids, out.tokens[:, : out.lengths.max()])
```

It takes several prompts of one length, and with `return_dict_in_generate=True` returns the lengths and the counts too. Its settings and defaults, and what was compared and what was not, are in [`generate`](../models/nemotron-labs-diffusion.md#generate). The published tokenizer is read with `AutoTokenizer`.

## 11. DiffusionGemma

DLMKit's `DiffusionGemmaForBlockDiffusion` extends transformers' class of the same name. Import it from `dlmkit.models` and read the checkpoint with its `from_pretrained`: the Auto classes give transformers' class, which DLMKit's samplers refuse. The model is for inference only. This block builds a small one with random weights in the place of the published checkpoint.

```python
from transformers import DiffusionGemmaConfig

from dlmkit.methods import diffusion_gemma_method
from dlmkit.models import DiffusionGemmaForBlockDiffusion
from dlmkit.samplers import DiffusionGemmaSampler

heads = {"num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 8}
small = DiffusionGemmaForBlockDiffusion(
    DiffusionGemmaConfig(
        text_config={
            **heads,
            "vocab_size": 64,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "global_head_dim": 8,
            "num_global_key_value_heads": 1,
            "sliding_window": 8,
            "layer_types": ["sliding_attention", "full_attention"],
            "num_experts": 4,
            "top_k_experts": 2,
            "moe_intermediate_size": 16,
        },
        vision_config={
            **heads,
            "model_type": "gemma4_vision",
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "global_head_dim": 8,
        },
        canvas_length=6,
    )
)
with tempfile.TemporaryDirectory() as directory:
    small.save_pretrained(directory)
    model, info = DiffusionGemmaForBlockDiffusion.from_pretrained(
        directory, output_loading_info=True
    )
# A missing layer_scalar would be left undefined: check a file you do not know.
assert not info["missing_keys"]

# transformers' own generation, with transformers' arguments and defaults.
generated = model.generate(prompt, max_new_tokens=12, max_denoising_steps=4)
assert generated.sequences.shape[0] == 1

# DLMKit's sampler. The class declares its method, so ``method=`` can be left out.
out = DiffusionGemmaSampler(4, canvas_length=6, eos_token_id=None).sample(
    model,
    prompt_ids=prompt,
    seq_len=prompt.shape[1] + 12,  # two canvases
    generator=torch.Generator().manual_seed(0),
)
assert out.tokens.shape == (1, 16)

try:
    diffusion_gemma_method(vocab_size=64).loss(model, {"input_ids": clean})
except ValueError as error:
    print(error)  # the method is for inference only
else:
    raise AssertionError("the loss should have been refused")
```

The two ways to generate, on the same object:

| | `model.generate(...)` | `DiffusionGemmaSampler(...).sample(model, ...)` |
|---|---|---|
| Whose routine | transformers' | DLMKit's, compared with transformers' ([What the tests compare](../validation/models-and-methods.md)) |
| Settings | the checkpoint's generation configuration and keyword arguments | the sampler's arguments; `diffusion_gemma_sampler()` has the published values |
| Randomness | torch's global generator | `generator=` |
| Prompts of different lengths | transformers' call takes `attention_mask` | not taken |
| Returns | transformers' generation output, with `sequences` | `SamplerOutput`, with `tokens`, `lengths` and `nfe` |
| Evaluation and lm-evaluation-harness | not used | used |

For the published model, `diffusion_gemma_method()` and `diffusion_gemma_sampler()` have its vocabulary and generation settings. Two things to know:

- The vision tower is loaded with the text network, although DLMKit does not use it.
- Read it with DLMKit's class: transformers' class of the same name is not refused everywhere ([why](../models/diffusiongemma.md#a-bare-transformers-model-is-not-refused-everywhere)).

With `device_map`, put the token embeddings and `lm_head` on the device the model runs on, not on `"disk"`, nor on `"cpu"` when other modules are on a GPU: predictions with a self-conditioning estimate, which the sampler makes, are otherwise refused with an `IncompatibleComponentsError` ([Known limitations](../concepts/methods.md#known-limitations)). The other models can have their token embeddings offloaded: a sampler without `device=` then takes the device from Accelerate's hooks (checked on small models on the CPU, not on a GPU or on several devices; [the rule and its limits](../concepts/methods.md#known-limitations)).

## 12. MDLM

`MDLMConfig` takes the field names of the published `config.json`, and `MDLM` holds the DDiT network under the published parameter names. The steps of sections 3 to 8 are the same, with `mdlm_method` and `mdlm_sampler`; the class has no `generate`. Section 8's statements on GPU training and mixed precision do not carry over: the `MDLM` class was trained in tests on the CPU in float32 only, and the GPU runs with MDLM's method used DLMKit's own networks. `mdlm_method` has no default mask token.

```python
from dlmkit.methods import mdlm_sampler
from dlmkit.models import MDLM, MDLMConfig
from dlmkit.samplers import MaskedAncestralSampler
from dlmkit.schedules import LinearTimeGrid

ddit_sizes = {
    "vocab_size": 64,
    "hidden_dim": 32,
    "n_blocks": 2,
    "n_heads": 4,
    "cond_dim": 16,
    "model_length": 16,
}
mdlm = MDLM(MDLMConfig(**ddit_sizes))
with tempfile.TemporaryDirectory() as directory:
    mdlm.save_pretrained(directory)
    mdlm = AutoModel.from_pretrained(directory)
assert type(mdlm) is MDLM and not hasattr(mdlm, "generate")

method = mdlm_method(mask_token_id=MASK)
loss = method.loss(
    mdlm, {"input_ids": clean}, generator=torch.Generator().manual_seed(1)
).loss
assert torch.isfinite(loss)

assert mdlm_sampler().time_grid.num_steps == 1000
short = MaskedAncestralSampler(LinearTimeGrid(8, t_end=1e-5), final_step="argmax")
out = short.sample(
    mdlm,
    method=method,
    batch_size=2,
    seq_len=16,
    generator=torch.Generator().manual_seed(0),
)
assert out.tokens.shape == (2, 16)
```

Two things to know:

- The configuration states the length the network was trained on, `model_length` (1024 in the published file), and samplers refuse a longer canvas. The network itself has no such limit. [The length bound](../models/mdlm-and-sedd.md#the-length-bound) says where else it applies.
- The stored rotary frequencies are read, kept and saved, but the network computes its own, so a file with other values loads without a message.

```python
try:
    short.sample(mdlm, method=method, batch_size=1, seq_len=17)
except ValueError as error:
    print(error)  # above the 16 positions of model_length
else:
    raise AssertionError("the canvas should have been refused")
```

The network has no gradient checkpointing: enabling it raises `ValueError`.

## 13. BD3-LM

A BD3-LM checkpoint holds the block length of its method in its configuration and, unless its `var_min` is `False`, the range of training times in two scalar tensors. The method does not look inside a model, so read both from the model and pass them to the presets; `time_range()` returns `None` when `var_min` is `False`, and `bd3lm_method` takes that too. Read the range before casting the model: a cast can round the two scalars, so `time_range()` refuses them while they are not float32.

```python
from dlmkit.methods import bd3lm_method, bd3lm_sampler
from dlmkit.models import BD3LM, BD3LMConfig

bd3lm = BD3LM(
    BD3LMConfig(
        **ddit_sizes, block_size=4, sampling_eps_min=0.45, sampling_eps_max=0.95
    )
)
with tempfile.TemporaryDirectory() as directory:
    bd3lm.save_pretrained(directory)
    bd3lm, info = AutoModel.from_pretrained(directory, output_loading_info=True)
# A file without the two scalars loads too, with the configuration's range.
assert type(bd3lm) is BD3LM and not info["missing_keys"]

block_size, time_range = bd3lm.config.block_size, bd3lm.time_range()
assert (block_size, time_range) == (4, (0.45, 0.95))
method = bd3lm_method(mask_token_id=MASK, block_size=block_size, time_range=time_range)

bd3lm.to(torch.bfloat16)
try:
    bd3lm.time_range()
except ValueError as error:
    print(error)  # read it before casting the model
else:
    raise AssertionError("a range in bfloat16 should have been refused")

# The length of a training batch is a whole number of blocks (12 here).
loss = method.loss(
    bd3lm, {"input_ids": clean}, generator=torch.Generator().manual_seed(1)
).loss
assert torch.isfinite(loss)

out = bd3lm_sampler(block_size=block_size).sample(
    bd3lm,
    method=method,
    prompt_ids=prompt,
    seq_len=12,
    generator=torch.Generator().manual_seed(0),
)
assert torch.equal(out.tokens[:, :4], prompt)
```

A cast to a lower precision and back to float32 can round the range, and `time_range()` does not detect it. The steps of sections 7 and 8 are the same for this model, with batches whose length is a whole number of blocks; as for `MDLM`, the class was trained in tests on the CPU in float32 only. The length bound and the missing gradient checkpointing are those of `MDLM`.

## 14. FLUNG

The published model is for inference only: `flung_method()`, without an objective, refuses the loss. The network reads a continuous state and also holds the embedding table whose rows give the clean states; the sampler finds it through the model's own declaration, so there is nothing to pass. The preset sampler `flung_sampler()` has the published tokenizer's ids; the small vocabulary here needs its own. The model's [`generate`](../models/flung.md#generate) runs the same sampler.

```python
from dlmkit.methods import flung_method, flung_sampler
from dlmkit.models import FlungConfig, FlungModel
from dlmkit.samplers import FLUNGBlockSampler

flung = FlungModel(FlungConfig(vocab_size=64, d_model=32, depth=2, n_heads=4))
with tempfile.TemporaryDirectory() as directory:
    flung.save_pretrained(directory)
    flung = AutoModel.from_pretrained(directory)
assert type(flung) is FlungModel

method = flung_method()
assert flung_sampler().eos_token_id == 151645
out = FLUNGBlockSampler(4, max_new_tokens=8, eos_token_id=0, pad_token_id=0).sample(
    flung,
    method=method,
    prompt_ids=prompt,
    seq_len=prompt.shape[1] + 8,  # the prompt and max_new_tokens
    generator=torch.Generator().manual_seed(0),
)
assert torch.equal(out.tokens[:, :4], prompt)

# generate runs this method and this sampler, which the class declares.
# It returns the tokens up to the end of the row.
ids = flung.generate(
    prompt,
    max_new_tokens=8,
    steps=4,
    eos_token_id=0,
    pad_token_id=0,
    generator=torch.Generator().manual_seed(0),
)
assert torch.equal(ids, out.tokens[:, : out.lengths[0]])

try:
    flung_method().loss(flung, {"input_ids": clean})
except ValueError as error:
    print(error)  # the method is for inference only
else:
    raise AssertionError("the loss should have been refused")
```

To train the method, build a network of your own and give the method an objective, `flung_method(objective=flung_objective(...))`: [FLUNG's flow over a learned embedding](../models/embedding-diffusion.md#flungs-flow-over-a-learned-embedding).

The weights are licensed for non-commercial use only ([Licence](../models/flung.md#licence)).

## 15. Nemotron-Labs-Sigma

This model too is for inference only. A distilled checkpoint names the number of steps it was distilled for, `native_nfe`; the sampler refuses any other number. `sigma.generate(...)` reads it from the configuration and runs `nemotron_sigma_distilled_sampler` with it; for the Base and Instruct checkpoints, which name none, it runs `nemotron_sigma_sampler()` ([`generate`](../models/nemotron-labs-sigma.md#generate)). With a sampler, read the number yourself.

```python
from dlmkit.methods import nemotron_sigma_distilled_sampler, nemotron_sigma_method
from dlmkit.models import NemotronLabsSigmaConfig, NemotronLabsSigmaModel
from dlmkit.samplers import NemotronSigmaSampler

sigma = NemotronLabsSigmaModel(
    NemotronLabsSigmaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        native_family="phased_dmd",  # a distilled checkpoint's two fields
        native_nfe=4,
    )
)
with tempfile.TemporaryDirectory() as directory:
    sigma.save_pretrained(directory)
    sigma = AutoModel.from_pretrained(directory)
assert type(sigma) is NemotronLabsSigmaModel

method = nemotron_sigma_method()
preset = nemotron_sigma_distilled_sampler(sigma.config.native_nfe)
assert (preset.steps, preset.method, preset.block_length) == (4, "fresh_x0", 32)

# The preset with fewer new tokens and shorter blocks.
settings = {"block_length": 4, "score_temp": 1.0, "max_new_tokens": 8}
out = NemotronSigmaSampler(4, method="fresh_x0", **settings).sample(
    sigma,
    method=method,
    prompt_ids=prompt,
    seq_len=prompt.shape[1] + 8,  # the prompt and max_new_tokens
    generator=torch.Generator().manual_seed(0),
)
assert torch.equal(out.tokens[:, :4], prompt)

# The same with the model's generate, which takes the 4 steps from the configuration.
ids = sigma.generate(
    prompt,
    max_new_tokens=8,
    block_length=4,
    generator=torch.Generator().manual_seed(0),
)
assert torch.equal(ids, out.tokens)

try:
    NemotronSigmaSampler(8, method="fresh_x0", **settings).sample(
        sigma, method=method, prompt_ids=prompt, seq_len=prompt.shape[1] + 8
    )
except IncompatibleComponentsError as error:
    print(error)  # this checkpoint takes exactly 4 steps
else:
    raise AssertionError("another number of steps should have been refused")
```

The published files are in bfloat16 but for a few float32 tensors. `from_pretrained` without `dtype=` reads a file of this layout in bfloat16 throughout, which rounds two of them; saving that model writes them rounded. Pass `dtype=torch.float32` to keep the file's values. With `device_map`, keep the `replaid_*` modules and `gamma_bounds` on the device the model runs on ([Known limitations](../concepts/methods.md#known-limitations)).

What was compared for these four models, and what was not, is in [What the tests compare](../validation/models-and-methods.md); their published weights are treated apart, in [The published weights](../validation/models-and-methods.md#the-published-weights).
