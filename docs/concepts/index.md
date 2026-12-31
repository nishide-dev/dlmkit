# Design

The Concepts pages describe the design DLMKit aims for and the reasons behind it: the components and how they combine, the networks and the methods, the registry, attention structure and time, samplers, block diffusion, data and training, evaluation, the integrations, and the rules on dtypes and dependencies. The published models (loading their weights, and the details of each model) are under [Models](../models/index.md).

Most sections begin with a status line that states how much of the section is implemented, naming the release where one applies. A section marked "not implemented" is a commitment about what is to be built, and it may change when it is built.

## Goals and non-goals

Status: policy (not an implementation target)

- To let researchers try discrete and continuous diffusion language models by swapping components.
- To load, generate with, train and evaluate published diffusion language models through the same entry point.
- To use what the Hugging Face ecosystem has (saving and loading, the Hub, PEFT, quantization, `device_map`, tokenizers, chat templates) without rewriting it.
- Non-goals: running with torch alone after `import dlmkit` (transformers is a required dependency); distributing datasets.

### Why build on the Hugging Face ecosystem

Published diffusion language models (LLaDA, Dream and others) are all distributed as transformers models. With everything that holds weights a transformers `PreTrainedModel`, the following work without DLMKit writing anything:

- `save_pretrained` / `from_pretrained` and publishing on the Hub.
- PEFT (LoRA and others), quantization with bitsandbytes or torchao, and distribution over devices and offloading to the CPU with `device_map`.
- `Trainer`, and use from Lightning.

## Components

Status: implemented (first released in 0.1.0; later additions are noted where they are described)

A method is expressed as a combination of the following components.

| Component | Role | Location | Status |
|---|---|---|---|
| Process | The forward process. Produces the state at time `t` from data (absorbing `MaskedDiffusion`, uniform `UniformDiffusion`, Gaussian `GaussianDiffusion`) | `dlmkit.processes` | Implemented |
| Schedule | Noise schedules, training time distributions (`TimeSampler`), inference time grids (`TimeGrid`) | `dlmkit.schedules` | Implemented |
| Network | Produces an output from the state (and the time). A `PreTrainedModel`, most of them named as their publisher names them (`MDLM`, `SEDD`, `LLaDAModelLM`, `DreamModel`, `ELF` and others; [The families](methods.md#the-families)) | `dlmkit.models` | Implemented |
| Parameterization | Maps the network's output to the quantities objectives and samplers use (the distribution of `x_0`, the score, `x_0`, the velocity) | `dlmkit.parameterizations` | Implemented |
| Objective | The loss (MDLM, D3PM, score entropy, Gaussian `x_0`, ELF, block diffusion (since 0.2.0)) | `dlmkit.objectives` | Implemented |
| Representation (optional) | A map between discrete tokens and a continuous space. Held by the model that has one: the learnable embedding of `EmbeddingDiffusionModel`; the frozen T5 encoder and the learnable unembedding of `ELF` | `dlmkit.models` | Implemented |

The three processes turn the same tokens into noise in different ways:

<figure class="dlm-figure">
--8<-- "forward-process.svg"
<figcaption>Eight tokens, here letters, at five times. The states are chosen by hand, not drawn at random: at time <code>t</code> the share <code>t</code> of the tokens is replaced, the expected share when <code>α(t) = 1 − t</code>. Masked: the mask token takes the token's place. Uniform: a token drawn from the whole vocabulary does, which can be the same token again (the U at <code>t = 1</code>); the state itself does not say which tokens were redrawn. Gaussian: noise is added to the embedding of every token; the dither is a picture of the noise level, not of real embeddings.</figcaption>
</figure>

`dlmkit.methods` holds a process, a parameterization and an objective together outside the model (`DiffusionMethod`), with functions that return the method or the sampler of a model family ([Models and methods](methods.md)).

The mathematics is in pure functions of `dlmkit.functional` (`masked`, `interpolating`, `uniform`, `gaussian`, `policy` for the losses of [reward-based training](reward-based-training.md), and family-independent categorical sampling). The derivation of the discrete-diffusion formulas and their cross-check against the papers are in [discrete-diffusion.md](../discrete-diffusion.md), whose sections the code's docstrings cite; those of the continuous (Gaussian and ELF) components are in [continuous-diffusion.md](../continuous-diffusion.md).

The names the components share are in four top-level modules, imported on first attribute access like the subpackages:

- `dlmkit.types`: containers for states, predictions and losses.
- `dlmkit.protocols`: capability protocols and the compatibility check.
- `dlmkit.exceptions`: `IncompatibleComponentsError`, and the registry's `ComponentConfigError` (the same class is also available from `dlmkit.registry`).
- `dlmkit.registry`: the registry.

Module naming:

- In the component packages (`objectives`, `samplers`, `processes`, `schedules`, `parameterizations`, `functional`), the public implementations are grouped by method or family in modules without an underscore, whose paths are public (`dlmkit.objectives.mdlm`, `dlmkit.samplers.llada`). Beside them are shared modules (`base.py`, `samplers/steps.py`) and underscore-prefixed private helpers (`functional/_categorical.py`, `samplers/_options.py`).
- `models` has one subpackage per model (the networks and the representations) and underscore-prefixed private modules (`_network.py` and others).
- `data`, `training`, `evaluation`, `methods` and `integrations` expose their public names from the package. Their implementation modules (underscore-prefixed, such as `dlmkit.data._packing`, the internal subpackages `evaluation/tasks` and `evaluation/metrics`, and `methods/method.py` and `methods/presets.py`) may move without notice.

A mention of a private module in these documents, or its use by the repository's own experiment scripts, does not make it public.

Where types live: `dlmkit.types` holds only the types every component shares (`DiffusionState`, `CorruptionOutput`, `Prediction`, `LossOutput`). A type that only one method uses lives with that method (transformers and Diffusers likewise put types that many models share in a common module, and types that only one model uses in that model's file). The ELF state `ELFState` is used only by the ELF objective, sampler and network, so it lives in the ELF objective's file (`dlmkit.objectives.elf`) and is imported from `dlmkit.objectives`. It is not in the ELF model package (`dlmkit.models.elf`) because the objective and the sampler importing it from there would form a cycle with the initialisation of `dlmkit.models` (which imports the objectives and the samplers).

The time grids live with the schedules (`dlmkit.schedules`), not with the samplers. A grid is a setting of a function of time, holds no weights, and enters a sampler's configuration as a registered name and arguments. Keeping it beside the training time distributions lets the time conventions (`t ∈ [0, 1]`, `t = 0` is data) be checked in one place.

The training time distributions draw one time per row of a batch. `UniformTimeSampler` (and `ClippedUniformTimeSampler`) stratify the batch with `low_discrepancy` (the default): each of the `B` equal strata of the range holds one time. `LogitNormalTimeSampler` and `LogitNormalMixtureTimeSampler` stratify the positions `u` they map to times, with a shared offset only: each of the `B` equal strata of `[0, 1)` holds one position, and each row's position (not its time) is uniform on `[0, 1)` whatever its place in the batch, so each row's time has the sampler's distribution. `independent_strata` and `permute_strata` are arguments of `UniformTimeSampler` and `ClippedUniformTimeSampler` only.

- With a shared offset (`independent_strata=False`), the strata are a rotation of the rows, so each row's time is uniform over the range whatever its place in the batch.
- With `independent_strata=True` (MDLM's reference draws, and the methods of MDLM and BD3-LMs), each stratum gets its own draw. By default (`permute_strata=False`), row `i` always takes stratum `i`: the estimate of an objective that weights the time is then unbiased over batches whose rows are exchangeable (shuffled data); for a batch whose row order is related to its rows' content (sorted or length-grouped rows, unshuffled or streamed data, a fixed batch) it can be biased, when the rows' losses depend differently on the time, also for rows of equal length. With `permute_strata=True`, the strata are assigned to the rows by a permutation drawn from the generator at each call, so each row's time is uniform over the range whatever its position and every call still has one time in each stratum; it is opt-in (no function of `dlmkit.methods` uses it) and draws differently from the same seed. Where training is assembled, ["Row order and per-row strata"](data-and-training.md#row-order-and-per-row-strata) lists the settings that break exchangeability.

Commitments:

- The mathematics is written as pure functions in `dlmkit.functional`, with mathematical tests. The main formulas also have tests that match recorded values bit for bit (`tests/functional/test_recorded_values.py`).
- Time is `t ∈ [0, 1]`; `t = 0` is data and `t = 1` is noise.
- Functions that use randomness take `generator: torch.Generator | None`.
- An incompatible combination of components raises `IncompatibleComponentsError` when the method is built, when it is bound to a model, or when a sampler starts.
  - Objectives and parameterizations declare what they require of the process and the representation (`requires`, `requires_representation`, `requires_prediction`, `provides`, `guarantees`). `dlmkit.protocols.check_components` checks these declarations. A method calls it when it is built (`method.swap` builds a new one); what an objective requires of the representation is checked by `method.bind(model)`, since the representation is the model's.
  - A component whose `check` needs a guarantee of the parameterization reads it with `dlmkit.protocols.declared_guarantees(parameterization)`, which checks the declaration's shape first (a string written for a one-element tuple would otherwise match a substring). The built-in masked samplers require `zero_mask_probability` this way. The guarantee `positionwise` (each position predicted from itself alone), which the cache of a clean prefix requires, is read with the rule of the capabilities: a subclass that overrides `forward` loses it unless it declares it again ([The cache of a clean prefix](attention-structure.md#the-cache-of-a-clean-prefix)).
  - Objectives and samplers also declare the capabilities they need of the network and the process (`requires_network`, `requires_process`), which the network and the process declare in `capabilities`. `dlmkit.protocols.check_capabilities` checks them when the method is bound and when a sampler starts (["Attention structure, position ids and a time per position"](attention-structure.md)).
  - The names these declarations use are closed sets: the fields of `Prediction`, the capabilities and the guarantees. An unknown name raises `ValueError`, so a misspelt name is caught before anything is computed and every name means something the library acts on. A method that needs more uses the extension points that keep the checks: a protocol of its own in `requires`, a subclass of `DiffusionState` with `state_type` and `state_inputs` for extra network inputs, a subclass of `Prediction` for a further output, and an override of `check` ([Extension points](../guides/new-method.md#extension-points), with their limits).
- Base classes contain only what every implemented method uses.
- These subpackages do not import transformers (they run with torch alone; `tests/test_import_boundary.py` checks this).
