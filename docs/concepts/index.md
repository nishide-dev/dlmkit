# Design

The Concepts pages describe the design DLMKit aims for and the reasons behind it: the components and how they combine, the composed model, the registry, attention structure and time, samplers, block diffusion, data and training, evaluation, the integrations, and the rules on dtypes and dependencies. Most sections begin with a status line that states how much of the section is implemented, naming the release where one applies. A section marked "not implemented" is a commitment about what is to be built, and it may change when it is built. The ports of published models (loading their weights, and the details of each model) are under [Models](../models/index.md). DLMKit grew out of an earlier internal prototype.

## Goals and non-goals

Status: policy (not an implementation target)

- To let researchers try discrete and continuous diffusion language models by swapping components.
- To load, generate with, train and evaluate published diffusion language models through the same entry point.
- To use what the Hugging Face ecosystem has (saving and loading, the Hub, PEFT, quantization, `device_map`, tokenizers, chat templates) without rewriting it.
- Non-goals: running with torch alone after `import dlmkit` (transformers is a required dependency); distributing datasets.

### Why build on the Hugging Face ecosystem

Published diffusion language models (LLaDA, Dream and others) are all distributed as transformers models. When everything that holds weights is a transformers `PreTrainedModel`, the following work without DLMKit writing anything.

- `save_pretrained` / `from_pretrained` and publishing on the Hub.
- PEFT (LoRA and others), quantization with bitsandbytes or torchao, and distribution over devices and offloading to the CPU with `device_map`.
- `Trainer`, and use from Lightning.

## Components

Status: implemented (since 0.1.0: the mathematics, processes, schedules, parameterizations, objectives and the registry, networks and representations, and the networks of the ports of published models)

A method is expressed as a combination of the following components. The emphasis is on changing part of a method by swapping just one component.

| Component | Role | Location | Status |
|---|---|---|---|
| Process | The forward process. Produces the state at time `t` from data (absorbing `MaskedDiffusion`, uniform `UniformDiffusion`, Gaussian `GaussianDiffusion`) | `dlmkit.processes` | Implemented |
| Schedule | Noise schedules, training time distributions (`TimeSampler`), inference time grids (`TimeGrid`) | `dlmkit.schedules` | Implemented |
| Network | Produces an output from the state (and the time). A `PreTrainedModel` (`DDiTModel`, `TransformerModel`, `ELFModel`, and the ports of published models `LLaDAModel` and `DreamModel`) | `dlmkit.models` | Implemented |
| Parameterization | Maps the network's output to the quantities objectives and samplers use (the distribution of `x_0`, the score, `x_0`, the velocity) | `dlmkit.parameterizations` | Implemented |
| Objective | The loss (MDLM, D3PM, score entropy, Gaussian `x_0`, ELF, block diffusion) | `dlmkit.objectives` | Implemented |
| Representation (optional) | A map between discrete tokens and a continuous space. A `PreTrainedModel` (the learnable embedding `EmbeddingRepresentation`; `ELFRepresentation`, with a frozen T5 encoder and a learnable unembedding) | `dlmkit.models` | Implemented |

The mathematics is in pure functions of `dlmkit.functional` (`masked`, `interpolating`, `uniform`, `gaussian`, and family-independent categorical sampling). The derivation of the discrete-diffusion formulas and their cross-check against the papers are in [discrete-diffusion.md](../discrete-diffusion.md), and the code's docstrings cite its sections. The names the components share are in four top-level modules: `dlmkit.types` (containers for states, predictions and losses), `dlmkit.protocols` (capability protocols and the compatibility check), `dlmkit.exceptions` (`IncompatibleComponentsError`, and the registry's `ComponentConfigError`; the same class of the latter is also available from `dlmkit.registry`) and `dlmkit.registry` (the registry). Like the subpackages, these are imported on first attribute access.

Module naming: in the component packages (`objectives`, `samplers`, `processes`, `schedules`, `parameterizations`, `functional`), the public implementations are grouped by method or family in modules without an underscore, whose paths are public (`dlmkit.objectives.mdlm`, `dlmkit.samplers.llada`), next to shared modules (`base.py`, `samplers/steps.py`) and underscore-prefixed private helpers (`functional/_categorical.py`, `samplers/_options.py`). `models` has one subpackage per model (the networks, the representations and the composed model), `conversion.py` and `presets.py`, and underscore-prefixed private modules (`_saving.py` and others). `data`, `training`, `evaluation` and `integrations` expose their public names from the package; their implementation modules (underscore-prefixed, such as `dlmkit.data._packing`, and the internal subpackages `evaluation/tasks` and `evaluation/metrics`) may move without notice. A mention of a private module in these documents, or its use by the repository's own experiment scripts, does not make it public.

Where types live: `dlmkit.types` holds only the types every component shares (`DiffusionState`, `CorruptionOutput`, `Prediction`, `LossOutput`). A type that only one method uses lives with that method (transformers and Diffusers likewise put types that many models share in a common module, and types that only one model uses in that model's file). The ELF state `ELFState` is used only by the ELF objective, sampler and network, so it lives in the ELF objective's file (`dlmkit.objectives.elf`) and is imported from `dlmkit.objectives`. It is not in the ELF model package (`dlmkit.models.elf`) because the objective and the sampler importing it from there would form a cycle with the initialisation of `dlmkit.models` (whose presets import the objectives and the samplers).

The time grids live with the schedules (`dlmkit.schedules`), not with the samplers. A grid is a setting of a function of time, holds no weights, and enters a sampler's configuration as a registered name and arguments. Being in the same place as the training time distributions lets the time conventions (`t ∈ [0, 1]`, `t = 0` is data) be checked in one place.

The training time distributions draw one time per row of a batch. `UniformTimeSampler` (and `ClippedUniformTimeSampler`) stratify the batch with `low_discrepancy` (the default): of the `B` equal strata of the range each holds one time. With a shared offset (`independent_strata=False`) the strata are a rotation of the rows, so each row's time is uniform over the range whatever its place in the batch. With `independent_strata=True` (MDLM's reference draws, and the presets of MDLM and BD3-LMs) each stratum gets its own draw and row `i` always takes stratum `i`: the estimate of an objective that weights the time is unbiased over batches whose row order is random (shuffled data); for one fixed, ordered batch it can be biased, when the rows' losses depend differently on the time. This is a property of the existing samplers, unchanged.

Commitments:

- The mathematics is written as pure functions in `dlmkit.functional`, with mathematical tests. The main formulas also have tests that match recorded values bit for bit (`tests/functional/test_recorded_values.py`).
- Time is `t ∈ [0, 1]`; `t = 0` is data and `t = 1` is noise.
- Functions that use randomness take `generator: torch.Generator | None`.
- An incompatible combination of components raises `IncompatibleComponentsError` at assembly or when a sampler starts. Objectives and parameterizations declare what they require of the process and the representation (`requires`, `requires_representation`, `requires_prediction`, `provides`, `guarantees`). `dlmkit.protocols.check_components` checks these declarations, and the model calls it at assembly and when a component is swapped. A component whose `check` needs a guarantee of the parameterization reads it with `dlmkit.protocols.declared_guarantees(parameterization)`, which checks the declaration's shape first (a string written for a one-element tuple would otherwise match a substring); the built-in masked samplers require `zero_mask_probability` this way. Objectives and samplers also declare the capabilities they need of the network and the process (`requires_network`, `requires_process`), which the network and the process declare in `capabilities`; `dlmkit.protocols.check_capabilities` checks them at the same moments (["Attention structure, position ids and a time per position"](attention-structure.md)).
- Base classes contain only what every implemented method uses.
- These subpackages do not import transformers (they run with torch alone; `tests/test_import_boundary.py` checks this).
