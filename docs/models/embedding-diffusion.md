# Diffusion over an embedding table

This page covers DLMKit's own models of continuous diffusion over a learned embedding table: Gaussian embedding diffusion, and the flow of FLUNG's paper. DLMKit reads no published weights for them.

Status: implemented. `EmbeddingDiffusionModel` with its configuration, the methods outside the model, and FLUNG's flow, since 0.4.0; in 0.3.0 Gaussian diffusion over an `EmbeddingRepresentation` was built as a `DiffusionLanguageModel`, a class that 0.4.0 removed.

## A table and a network

`EmbeddingDiffusionConfig` and `EmbeddingDiffusionModel` (`model_type` `"dlmkit_embedding_diffusion"`), in `dlmkit.models`, hold an embedding table, whose rows are the clean states, and a network over continuous states. The names are DLMKit's, not a publisher's.

- **The children** are `network`, DLMKit's `TransformerModel` or `DDiTModel` reading continuous states, and `representation`, an `EmbeddingRepresentation`. `save_pretrained` writes their parameters as `network.*` and `representation.embedding.weight`.
- **The configuration** holds the two nested configurations, as objects or as dicts with their `model_type`. It refuses (`ValueError`) any other argument, a network of another class or one that reads tokens, a field of a nested configuration that its class does not define, a value of a nested configuration that its own constructor refuses (with that constructor's `ValueError` or `TypeError`, also when the value was set after the nested configuration was built), a network whose `embedding_dim` is not the table's or whose logits (`output="logits"`) are over another number of tokens than the table's, and `tie_word_embeddings` true. `use_cache`, which transformers' `Trainer` writes, is kept and not read. The model checks the configuration again when it is built, so a configuration changed in between to a refused value builds no model. A value set in between that a nested constructor takes is stored as that constructor stores it.
- **The call** is the network's: `forward` passes every argument to `network`. The model declares the network's `capabilities`, `reads_time`, `embedding_dim` and, for a network that returns logits, `vocab_size`, and the table, as `token_representation`, which a bound method gives as its `representation`. The objective encodes the data and rounds the predictions with it, and the samplers decode with it.
- **No gradient checkpointing** ([Known limitations](../concepts/methods.md#known-limitations)), and **no `generate`**: use a sampler.

The combinations of `gaussian_embedding_method`, `gaussian_ancestral_sampler` and `gaussian_ode_sampler` ([The presets](../concepts/methods.md#the-presets)) are DLMKit's choices.

```python
import tempfile

import torch

from dlmkit.methods import gaussian_ancestral_sampler, gaussian_embedding_method
from dlmkit.models import (
    EmbeddingDiffusionConfig,
    EmbeddingDiffusionModel,
    EmbeddingRepresentationConfig,
    TransformerConfig,
)

config = EmbeddingDiffusionConfig(
    network=TransformerConfig(
        embedding_dim=8, hidden_size=16, num_layers=2, num_heads=2
    ),
    representation=EmbeddingRepresentationConfig(vocab_size=32, embedding_dim=8),
)
torch.manual_seed(0)
model = EmbeddingDiffusionModel(config)
method = gaussian_embedding_method()  # the clean state, on the cosine schedule

batch = {"input_ids": torch.randint(0, 32, (2, 8))}
loss = method.loss(model, batch, generator=torch.Generator().manual_seed(0)).loss
loss.backward()
assert model.representation.embedding.weight.grad is not None  # the table learns

output = gaussian_ancestral_sampler(8).sample(
    model,
    method=method,
    batch_size=2,
    seq_len=8,
    generator=torch.Generator().manual_seed(1),
)
assert output.tokens.shape == (2, 8) and output.nfe == 8

with tempfile.TemporaryDirectory() as directory:
    model.save_pretrained(directory)
    again = EmbeddingDiffusionModel.from_pretrained(directory)
assert "representation.embedding.weight" in again.state_dict()
```

## FLUNG's flow over a learned embedding

FLUNG's method is a flow over an embedding table of fixed row norm, trained with the cross-entropy of the clean tokens and self-conditioning. Here it is DLMKit's model of the method of FLUNG's paper; nothing in the paper has been reproduced with it, and the published FLUNG 8B is [another model](flung-8b.md). The model is `EmbeddingDiffusionModel` with a DDiT that has `output="logits"` and `self_condition=True`, and a table with its `row_norm`. It then also declares the network's `vocab_size`, and its capabilities include `self_condition`. The method is `flung_method(...)` and the sampler `flung_sampler()` ([The presets](../concepts/methods.md#the-presets)). Which values come from the paper and which are DLMKit's choices is in [The mathematics of continuous diffusion](../continuous-diffusion.md#66-flungs-method-flung_method).

- **The values of the model's table are the caller's.** Without `time_mean`, the objective centres its times at the decodability boundary of the table's number of tokens, width and row norm. The method reads nothing from a model, so these three are required arguments: read them from `model.config.representation` (`vocab_size`, `embedding_dim`, `row_norm`). The three values are used only to compute the default time mean, and the method keeps none of them. The Gaussian process declares no vocabulary or width, so `bind` cannot compare them with the model's table: values that are not the model's bind without an error, and only the distribution of times moves. With `time_mean` or `objective` given, the three values are not used at all, though they are still required.
- **Self-conditioning.** The objective chooses each row with probability 0.5 and gives the chosen rows the estimate of the clean state from a first pass without gradient. `bind` and the loss refuse a network without `self_condition`; with a probability of 0 (`method.swap(objective=GaussianCrossEntropyObjective(0.0, ...))`) the method binds it, and `FLUNGSampler` still refuses it when sampling starts. The sampler gives each call the previous step's estimate, zeros at the first.

```python
import torch

from dlmkit.methods import flung_method, flung_sampler
from dlmkit.models import (
    DDiTConfig,
    EmbeddingDiffusionConfig,
    EmbeddingDiffusionModel,
    EmbeddingRepresentationConfig,
)
from dlmkit.samplers import FLUNGSampler
from dlmkit.schedules import LinearTimeGrid

network = DDiTConfig(  # reads states, returns logits
    vocab_size=32,
    embedding_dim=16,
    output="logits",
    self_condition=True,
    time_conditioning=True,
    hidden_size=32,
    num_layers=2,
    num_heads=2,
    cond_dim=8,
)
representation = EmbeddingRepresentationConfig(
    vocab_size=32, embedding_dim=16, row_norm=1.2
)
torch.manual_seed(0)
model = EmbeddingDiffusionModel(
    EmbeddingDiffusionConfig(network=network, representation=representation)
)
table = model.config.representation
method = flung_method(
    vocab_size=table.vocab_size,
    embedding_dim=table.embedding_dim,
    row_norm=table.row_norm,
)

batch = {"input_ids": torch.randint(0, 32, (4, 8))}
output = method.loss(model, batch, generator=torch.Generator().manual_seed(0))
output.loss.backward()
print(output.metrics["self_conditioned_rows"])  # the share of rows chosen

assert flung_sampler().time_grid.num_steps == 128
short = FLUNGSampler(LinearTimeGrid(8, t_end=0.01))  # the preset's, at 8 steps
sample = short.sample(
    model,
    method=method,
    batch_size=2,
    seq_len=8,
    generator=torch.Generator().manual_seed(1),
)
assert sample.tokens.shape == (2, 8) and sample.nfe == 8
```
