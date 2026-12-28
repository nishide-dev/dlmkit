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

FLUNG's method is a flow over an embedding table of fixed row norm, trained with the cross-entropy of the clean tokens and self-conditioning. It is the method of [the published model](flung.md), here with the paper's training loss over a table and a network of your own; nothing in the paper has been reproduced with it. The model is `EmbeddingDiffusionModel` with a DDiT that has `output="logits"` and `self_condition=True`, and a table with its `row_norm`. It then also declares the network's `vocab_size`, and its capabilities include `self_condition`. The method is `flung_method(objective=flung_objective(...))` ([The presets](../concepts/methods.md#the-presets)); without an objective, `flung_method()` is for inference only and refuses the loss. The sampler is `FLUNGSampler`, which generates the whole sequence at once. `flung_sampler()` returns the published model's block-by-block sampler, `FLUNGBlockSampler`, which refuses this model. Which values come from the paper and which are DLMKit's choices is in [The mathematics of continuous diffusion](../continuous-diffusion.md#66-flungs-method-flung_method).

- **The values of the model's table are the caller's.** `flung_objective` centres the times at the decodability boundary of the table's number of tokens, width and row norm, or at `time_mean`. An objective reads nothing from a model when it is built, so the caller gives these values: read them from `model.config.representation` (`vocab_size`, `embedding_dim`, `row_norm`). The three are used only to compute the time mean, and the objective keeps none of them. The Gaussian process declares no vocabulary or width, so `bind` cannot compare them with the model's table: values that are not the model's bind without an error, and only the distribution of times moves. Give either all three values or `time_mean` alone: with some of the three missing, or with `time_mean` and any of the three, `flung_objective` raises `ValueError` and names them.
- **Self-conditioning.** The objective chooses each row with probability 0.5 and gives the chosen rows the estimate of the clean state from a first pass without gradient. `bind` and the loss refuse a network without `self_condition`; with a probability of 0 (`flung_method(objective=GaussianCrossEntropyObjective(0.0, ...))`) the method binds it, and `FLUNGSampler` still refuses it when sampling starts. The sampler gives each call the previous step's estimate, zeros at the first.
- **The sampler's settings.** `FLUNGSampler(LinearTimeGrid(128, t_end=0.01))` has 128 steps on a linear grid and `gamma = 5`, the settings that the paper's larger models use per block, applied to the whole sequence at once. Temperature 1, top-p 1 and `t_end = 0.01` are DLMKit's choices. The paper's small-scale experiments use another sampler, which is not implemented ([the values and their sources](../continuous-diffusion.md#66-flungs-method-flung_method)).

```python
import torch

from dlmkit.methods import flung_method, flung_objective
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
    objective=flung_objective(
        vocab_size=table.vocab_size,
        embedding_dim=table.embedding_dim,
        row_norm=table.row_norm,
    )
)

batch = {"input_ids": torch.randint(0, 32, (4, 8))}
output = method.loss(model, batch, generator=torch.Generator().manual_seed(0))
output.loss.backward()
print(output.metrics["self_conditioned_rows"])  # the share of rows chosen

sampler = FLUNGSampler(LinearTimeGrid(8, t_end=0.01))  # few steps, for the example
sample = sampler.sample(
    model,
    method=method,
    batch_size=2,
    seq_len=8,
    generator=torch.Generator().manual_seed(1),
)
assert sample.tokens.shape == (2, 8) and sample.nfe == 8
```
