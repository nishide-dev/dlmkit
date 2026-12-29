# What the tests compare

This page says what the test suite compares for the [models and methods](../concepts/methods.md) that DLMKit ships, which of those comparisons can show a wrong value, what was run on the published weights, and what was not verified. The comparisons with the publishers' own networks and routines are recorded in [Agreement with the publishers' networks and routines](published-ports.md).

The tests run on the CPU, with small models with random weights, in float32 unless said otherwise. "Bit for bit" means the same dtype, shape and bit patterns: the sign of a zero counts, and a NaN matches only a NaN with the same payload.

## References, and checks of consistency

**References.** Only these are independent of the code they check, and can show that a value is wrong:

- **The recorded outputs** (`tests/baseline/test_weighted_baseline.py`, 68 cases): the outputs of DLMKit at the commit `4e1b35b`, with the recipe of the initial weights, compared bit for bit. They run only where the environment is the recorded one (library versions, torch's build, the CPU's instruction set), and skip elsewhere. They show that a value has not changed since the record, not that it was right.
- **The golden outputs** of the implementation before DLMKit ([Agreement with recorded reference outputs](reference-outputs.md)): bit for bit under the recorded torch release with one intra-op thread, and within a tolerance otherwise. Also samples of `LLaDASampler` recorded from an earlier DLMKit, as integers.
- **The publishers' recorded outputs**: those of FLUNG's and Nemotron-Labs-Sigma's own code on DLMKit's small random weights, bit for bit, in the recorded environment only.
- **transformers' own classes**, called by the test: DiffusionGemma's generation calls and `generate`, `Ministral3ForCausalLM` for the autoregressive mode of Nemotron-Labs-Diffusion, and the backbones of Dream and Nemotron-Labs-Diffusion.
- **Formulas and values written in the test**: ELF's loss from the calls the model made, the readings of a parameterization, a reference of Nemotron-Labs-Diffusion's routine written from its description, the settings of the presets and the messages of the refusals.

**Checks of consistency.** The rest compares two ways to compute the same thing: float32 or bfloat16 with float64, with and without a cache, the loop and the step form of a sampler, with and without gradient checkpointing, a class with DLMKit's own `DDiTModel` or with its parts held apart. They find where two paths disagree. They do not find a mistake that both sides share, such as one in the common code of a method, an objective or a sampler; the references above are there for that.

Before the tests were moved to this form, most of them compared these classes with the `DiffusionLanguageModel` of the same tree, in the same process, bit for bit. That comparison is no longer in the repository.

## Predictions, losses and samples

| Family | References | Checks of consistency |
|---|---|---|
| MDLM's method over DLMKit's Transformer | The records; the golden predictions, losses and samples; the prediction by its formula (relative and absolute 1e-5) | The loss, its metrics and the gradients with float64; the two forms of the sampler |
| D3PM, on absorbing and on uniform diffusion, over DLMKit's Transformer | The same, with the likelihood bound in the records | The same, and the bound with float64 |
| LLaDA | The records; the earlier samples of `LLaDASampler` | Predictions, loss and gradients with float64; gradient checkpointing; the cache; the two forms of the sampler |
| Dream | The records; transformers' `Qwen2Model` at loading | As LLaDA, with SDPA and eager attention (at valid positions) |
| Nemotron-Labs-Diffusion | The records; the written reference of the routine (logits of every cached call, tokens and calls, one row); `Ministral3ForCausalLM` in the autoregressive mode | As Dream |
| Block diffusion over LLaDA and Nemotron-Labs-Diffusion | The records | The two streams with separate calls; the cache; float64; gradient checkpointing |
| MDLM, BD3-LM, SEDD, UDLM, Duo | The records; the golden outputs of MDLM and SEDD | The same method over `DDiTModel` with the same weights, bit for bit: predictions in float64, float32 and bfloat16, loss, metrics and gradients also with dropout, samples, and the likelihood bounds of BD3-LM, SEDD, UDLM and Duo |
| Gaussian embedding diffusion and FLUNG's flow | The records; the golden outputs of the Gaussian method | The same method over the model's network and table held apart, bit for bit |
| ELF | The records; the golden predictions, losses and samples; the prediction as the network's own output, bit for bit; the loss, metrics and gradients by the formulas (relative 1e-5, absolute 1e-6) | The two forms of the sampler |
| DiffusionGemma | The records; transformers' own calls (float64 and bfloat16) and `generate` (float64, float32 and bfloat16) on another object, of transformers' own class with the same weights, bit for bit | The cache; without a `timestep`, every field of the output of transformers' call |
| FLUNG, Nemotron-Labs-Sigma | The records; the publishers' recorded calls and generation | The cache; other forms of the same call |

What the records hold differs by family. All have predictions and samples. DiffusionGemma, FLUNG and Nemotron-Labs-Sigma have no loss. A likelihood bound is recorded for BD3-LM, block diffusion, SEDD, UDLM, Duo and D3PM.

Some settings have no independent reference: `sampling_dtype="float64"` with D3PM, ELF's sampler at its 32 steps, and `duo_distilled_sampler()`.

## Loading and saving

For each family, a small file in the published layout is read with nothing missing, unexpected or mismatched, saved under the same names and values, and read back. Two families leave tensors of the published files out on purpose, without a report, so a save does not have them: `flow_velocity_head.*` of FLUNG, and `noise_schedule.increment_values` and `ar_head.weight` of Nemotron-Labs-Sigma; for these two the statement is about the other tensors. Moreover, the conversions of `sedd-small` and ELF-B are compared with the file's tensors. Sharded saves read back whole. The names and shapes of the full-size SEDD, UDLM, Duo and ELF networks are compared with lists made from the published files.

## Training, adapters, evaluation and placement

The families are those of [the table](../concepts/methods.md#the-families) that have a loss, unless one is named.

- **Trained weights.** The losses and weights after three steps are compared with the records for two models only: DLMKit's Transformer with MDLM, and LLaDA, with `DiffusionTrainer` (also with gradient accumulation) and with `DiffusionModule` (AdamW and Muon). For the other families no test compares the trained weights with a reference.
- **Both entry points**, for every family: training moves the weights, the evaluation uses the averaged weights, the validation loss is the method's, a resumed run gives the weights of an uninterrupted one, and in two CPU processes under DDP the gradients are the mean of each process's own (not for the velocity form of Gaussian embedding diffusion).
- **A method with weights of its own** in `DiffusionModule`: DDP, resuming and the moving average, with a component that only the tests have.
- **LoRA**: only the adapters train, for LLaDA, Dream, Nemotron-Labs-Diffusion, MDLM, BD3-LM, SEDD, UDLM, ELF and DLMKit's Transformer; saved adapters read back to the same predictions; with the adapters disabled the outputs are the base model's, bit for bit. Merged models are compared with the adapted ones within empirical thresholds, measured on these small models and not derived from an error bound. FLUNG, Nemotron-Labs-Sigma and DiffusionGemma are tested with seeded random adapters, for inference.
- **Evaluation.** The full record is compared with a recorded one for DLMKit's Transformer with MDLM and for LLaDA. For the other families the tests check that the tasks run and that the record names the model and the method that ran; their values are not compared with a reference.
- **The lm-evaluation-harness adapter**: its texts and likelihoods are those of the sampler and the bound called directly, for LLaDA, Dream, Nemotron-Labs-Diffusion and MDLM; texts only for SEDD, DiffusionGemma, FLUNG and Nemotron-Labs-Sigma.
- **`device_map`** on the CPU, and with a block on the disk, against the same save read whole: every family. Nothing was run across several devices in the test suite.
- **torchao**: int8 weight-only quantization of small Dream and Nemotron-Labs-Diffusion models, against the same models quantized with torchao directly.

## At the lower bounds of the dependencies

`scripts/check_wheel.sh --lowest --tests` runs the tests of the models and methods with torch 2.7.0, transformers 5.24.0 and the other declared lower bounds. The comparisons that hold in one recorded environment are not run there. The count of the last measured run, the versions, and the complete list with the reasons are in [Development](../development.md#the-wheel).

## `DiffusionTrainer` under mixed precision

In runs recorded by the maintainers (not part of the test suite, and made while `DiffusionLanguageModel` was the reference), `DiffusionTrainer` was compared with transformers' `Trainer` on a `DiffusionLanguageModel` with the same weights and components: tiny random models, three optimizer steps with AdamW, no gradient clipping, no dropout, `StepSeedCallback` and deterministic algorithms. Compared: the loss of every step, every gradient at `on_pre_optimizer_step` (with transformers 5.26.0 and accelerate 1.16.0, `Trainer` computes the gradient norm before that callback, which unscales `fp16` gradients, so they were compared unscaled), the final parameter values and the loss of `evaluate`, each for exact numerical equality (`torch.equal` after conversion to float64, which does not distinguish signed zeros). Nine configurations gave exactly that model's values on the CPU with `bf16`, and on one NVIDIA RTX 6000 Ada Generation GPU with `bf16` and with `fp16` and gradient scaling (recorded after every step on both paths: the scale stayed 65536 and Accelerate's `optimizer_step_was_skipped` was false, so no step was skipped): DLMKit's Transformer with MDLM, SEDD (absorbing and uniform), UDLM and DUO; `LLaDAModelLM` with `llada_method`; DDiT with MDLM and with BD3LM (block size 4), without and with the autoregressive term. In every run, on both paths and at every step, every gradient tensor had non-zero entries and all were finite, the loss changed from step to step, and every parameter's value changed over the three steps, so the equal gradients are not all-zero ones. Three of them (the Transformer with MDLM, LLaDA, and BD3LM with the autoregressive term) and the objective below were also run on the CPU with `bf16` with transformers 5.24.0 (the declared lower bound), accelerate 1.7.0 (the lower bound declared at the time; it is 1.15.0 now) and torch 2.15.0: the three were exactly equal, and the objective differed by the same rounded amounts. An objective written for the measurement, the MDLM loss plus a z-loss on the raw logits of the same prediction (the raw output used twice at the same positions), differed: no gradient tensor was equal at any of the three steps, and the largest per-step ratio of the largest gradient difference to the largest gradient magnitude was 6.8e-2 on the CPU with `bf16`, 6.7e-3 on the GPU with `bf16` and 1.6e-3 on the GPU with `fp16`. With `unwrap_model(model, keep_fp32_wrapper=False)` called when training begins, every configuration, that objective included, gave exactly that model's values; with it, `EvaluationTrainerCallback` refused the model under `bf16` (`ValueError`), on the CPU.

## The published weights

These are records of runs made by the maintainers on local copies of the published files. CI does not run them. They were made with the code of 0.4.0 or earlier and have not been repeated for 0.5.0, with one exception: the check that DLMKit's class `DiffusionGemmaForBlockDiffusion` reads the published files was made after 0.4.0, where the class was added, and compared no output. And no `generate` of 0.5.0 was run on published weights. The status that follows from them for each checkpoint, with its evidence, is in [The known checkpoints: status and evidence](published-ports.md#the-known-checkpoints-status-and-evidence). In the pages they link to, "publisher-named" names the classes described in [Models and methods](../concepts/methods.md), and "composed" the `DiffusionLanguageModel` of the commit of the run.

The files are named here by their present names. In the commits of these runs, where they exist, they have earlier ones: `published_gate*.py` is `plain_gate*.py`, and `test_published_ddit.py`, `test_published_score_ddit.py` and `test_published_elf.py` are `test_plain_published_ddit.py`, `test_plain_published_score_ddit.py` and `test_plain_published_elf.py`.

**The published LLaDA-8B-Instruct weights.** The harness `tests/models/ports/published_gate.py` was run by a maintainer on LLaDA-8B-Instruct at the pinned revision, from the local cache, offline: on one GPU in bfloat16 all 59 comparisons passed, and on the CPU in float32 all 15 passed (a GPU rerun after a fix to the harness's cache lookup also passed all 59). In those runs `LLaDAModelLM` loads with no missing, unexpected or mismatched keys; its logits equal the registered references bitwise; and on the GPU the sampler's tokens equal the registered generation references. The other comparisons of those runs were with the `DiffusionLanguageModel` of that commit, in the same process, and were equal. This is evidence on those finitely many comparisons, one GPU model and those dtypes; it does not prove that every cached file is the pinned revision's, and CI does not run it.

**The published Dream, DiffuCoder and Nemotron-Labs-Diffusion weights.** The harness `tests/models/ports/published_gate_families.py` was run by a maintainer on Dream-v0-Instruct-7B, Dream-v0-Base-7B, DiffuCoder-7B-cpGRPO and Nemotron-Labs-Diffusion 8B Instruct at their pinned revisions, offline, on the CPU in float32 and on one GPU in bfloat16. Every comparison passed. The models meet the registered criteria against the publishers' references, bitwise but for one structured call of Nemotron-Labs-Diffusion on the CPU, which has a registered tolerance: logits for the Dream models on both devices and for Nemotron-Labs-Diffusion on the CPU, generation for the Dream models on the GPU and for Nemotron-Labs-Diffusion on both. Nemotron-Labs-Diffusion's `generate` of that time, which had the publisher's arguments and count, returned the publisher's recorded ids and counts; the present one was not run on these weights. For Nemotron-Labs-Diffusion's generation sets, the registered criteria were applied to new runs. That is not a rerun of the registered comparisons, and the registered fails of the first CPU set and the first GPU confirmation set stand.

**LLaDA, Dream and DiffuCoder: the recorded references replayed with these classes.** The tests of `tests/models/ports/test_published_ports.py` and `test_published_generation.py` were run by a maintainer on LLaDA-8B-Base, LLaDA-8B-Instruct, LLaDA 1.5, Dream-v0-Base-7B, Dream-v0-Instruct-7B and DiffuCoder-7B-cpGRPO at the pinned revisions, and all passed: every file loads with nothing missing, unexpected or mismatched; the logits are the publishers' bit for bit, on seven fixed inputs in bfloat16 on one GPU (NVIDIA RTX 6000 Ada Generation, torch 2.15.0, transformers 5.26.0) and on three of them in float32 on the CPU; the sampler's tokens are those of the publishers' recorded generation runs (8 per checkpoint, 9 for DiffuCoder), in the loop and the step form, in bfloat16 on that GPU; and the tokenizers give the recorded token ids of two chat questions. The runs do not show generation on the CPU, other options of the samplers, another GPU model, a loss or training, structured masks or explicit position ids.

**What the two harnesses judge now.** At those commits they also ran the `DiffusionLanguageModel` of the time against the same references and compared the two models. The scripts in the repository no longer do: they compare the classes of this section with the publishers' references alone. A verdict `pass` therefore says that the comparison ran and met the registered criterion against those references, and nothing about another implementation. Whether the current scripts give the same verdicts on the published weights has not been checked by a run.

**The published DiffusionGemma weights.** The harness `tests/models/ports/published_gate_diffusion_gemma.py` compared transformers' model in DLMKit's wrapper of that time (`DiffusionGemmaWrapper`, since replaced by the class `DiffusionGemmaForBlockDiffusion`) with transformers' own calls and `generate` on the same loaded object, in one process, in bfloat16 on two GPUs: all 255 planned comparisons passed. The run used another split of the layers over the two GPUs than the registered comparison made earlier with DLMKit's own network, because runs with that split had stopped with a CUDA error at the largest input. The cause of the error is not established; the conditions under which it was and was not reported are in [the diagnosis](published-ports.md#the-cuda-error-at-the-largest-input-a-diagnosis). No comparison on the CPU is registered for these weights.

The numbers, the conditions and what these runs do not show, for the paragraphs above on Dream, DiffuCoder, Nemotron-Labs-Diffusion and DiffusionGemma, are in [The publisher-named models on the published weights](published-ports.md#the-publisher-named-models-on-the-published-weights).

**MDLM and BD3-LM: compared on the CPU in float32.** The tests of `tests/models/ports/test_published_ddit.py` were run locally on copies of `mdlm-owt` and the four BD3-LM checkpoints, and all passed. The files load, save and read back with the same names and bits, and the four stored time ranges are read as documented. BD3-LM's logits are those of the publishers' network on twelve recorded inputs. For `mdlm-owt` the recorded reference is DLMKit's earlier implementation, not the publisher's code. The 21 tests that read the published files need the weights and are skipped without them, in CI too; the other two check the SHA-256 check itself on small files and run in CI. The conditions, and what the runs do not show, are in [The publisher-named MDLM and BD3-LM models on the published files](published-ports.md#the-publisher-named-mdlm-and-bd3-lm-models-on-the-published-files).

**SEDD, UDLM, Duo and ELF: compared on the CPU in float32.** The tests of `tests/models/ports/test_published_score_ddit.py` and `tests/models/ports/test_published_elf.py` were run locally on copies of `sedd-small`, `sedd-noeos-owt`, `udlm-lm1b`, `duo`, `duo-distilled` and ELF-B with T5-small, and all passed. The predictions, a short sample, the loss and the gradients were those of the `DiffusionLanguageModel` of that commit, bit for bit. No publisher's code was run: the only recorded outputs, for the two SEDD files and ELF-B, are those of DLMKit's earlier implementation. The conditions, and what the runs do not show, are in [The publisher-named SEDD, UDLM, Duo and ELF models on the published files](published-ports.md#the-publisher-named-sedd-udlm-duo-and-elf-models-on-the-published-files).

**FLUNG and Nemotron-Labs-Sigma: compared with the publishers' code on one GPU in bfloat16.** One run compared `FlungModel` and `NemotronLabsSigmaModel`, each bound to its method, with the publishers' code on the published weights of `flung-8b` and of the Instruct and distilled Nemotron-Labs-Sigma 8B checkpoints. Every registered item passed, and so did the items about the loading: `AutoModel` gives the class with nothing missing, unexpected or mismatched, the names in the files are those of the model and of the ignored tensors, and the ignored tensors have the registered values in bfloat16. The agreement is on these items, in that run, on that GPU model and with those releases. The counts, the environment, the records and what the run does not show are in [The publisher-named FLUNG 8B and Nemotron-Labs-Sigma 8B models against the publishers' code](published-ports.md#the-publisher-named-flung-8b-and-nemotron-labs-sigma-8b-models-against-the-publishers-code).

## What was not verified

Nothing below was run, or no agreement was judged.

**Every family**

- Training beyond a few optimizer steps of small random models. With the published weights no optimizer step was made with any model of these classes: the loss alone was computed for LLaDA, Dream, DiffuCoder and Nemotron-Labs-Diffusion, and one loss with its gradients for SEDD, UDLM, Duo and ELF-B.
- Training on a GPU beyond the mixed-precision runs above; and in those, mixed precision with real-size models, longer training, gradient accumulation, gradient clipping or dropout, with PEFT, under DDP or across several GPUs, on GPUs at the dependency lower bounds, on a GPU without deterministic algorithms, and with other objectives and families than the measured ones. Those runs used DLMKit's own Transformer and DDiT and `LLaDAModelLM`; no other class was trained with `bf16` or `fp16`.
- Training across several GPUs and in other dtypes, and whether a method left on the CPU works with a model on another device.
- `device_map` across several GPUs other than the DiffusionGemma run above, and `device_map="auto"` other than with small MDLM and BD3-LM models on the CPU.
- torchao on models other than Dream and Nemotron-Labs-Diffusion, configurations other than int8 weight-only, saving a quantized model and evaluating one.
- Published weights at the lower bounds of the dependencies.

**LLaDA, Dream and Nemotron-Labs-Diffusion**: gradient checkpointing with `use_reentrant=True`; the published checkpoints not named above, among them the DiffuCoder Base and Instruct models and the other five Nemotron-Labs-Diffusion models; for LLaDA-8B-Base and LLaDA 1.5, everything beyond the replayed references above.

**DiffusionGemma**: images; `generate` and the outputs of the class `DiffusionGemmaForBlockDiffusion` on the published weights; PEFT configurations with a `task_type`.

**MDLM and BD3-LM**: a GPU with the two classes; on the published weights, the loss and the gradients, BD3-LM's sampler, and everything else beyond the runs above; the lm-evaluation-harness adapter with BD3-LM, and with MDLM beyond the one small example; merging LoRA adapters into BD3-LM; reading BD3-LM's range of times from an offloaded scalar.

**FLUNG and Nemotron-Labs-Sigma**: on the published weights, everything beyond the run above, among it another GPU model, another dtype or other releases, saving the weights and reading them back, the unrounded float32 values of Nemotron-Labs-Sigma's `noise_schedule.increment_values` (other than through the SHA-256 of the whole file), and the Nemotron-Labs-Sigma checkpoints other than those two; the lm-evaluation-harness adapter beyond the texts of small models; merging LoRA adapters into FLUNG, and whether merging into Nemotron-Labs-Sigma gives the adapted model's outputs; sampling from Nemotron-Labs-Sigma dispatched with `preload_module_classes`.

**SEDD, UDLM and Duo**

- An agreement of `SEDD`, `UDLM` and `DUO` with the publishers' code. The [comparison with that code](../models/udlm-and-duo.md#agreement-with-the-publishers-code) for UDLM and Duo was made with the `DiffusionLanguageModel` of that release; for SEDD the publishers' source was read and not run, so that the time input and the training times of `sedd_method` are those its publishers used is not verified.
- On the published weights: a GPU, bfloat16, the presets' samplers at their full number of steps, and the likelihood bounds. `louaaron/sedd-medium` was not read.
- Muon; training Duo and `BD3LM` in the layout of `sedd-noeos-owt` through the entry points, and LoRA with them; the lm-evaluation-harness adapter beyond the texts of one small SEDD.

**D3PM**: the training entry points, DDP, resuming, LoRA, `device_map` and sharded saves with its method, and any published weights.

**Gaussian embedding diffusion and FLUNG's flow**: LoRA and Muon; the velocity method under DDP; a GPU; the lm-evaluation-harness adapter; and, for the flow, anything against the publisher's code.

**ELF**

- An agreement with the publisher's code; on the published weights, a GPU and bfloat16. Reading the T5 encoder from the Hub.
- The loss and the sampler in float16, and the sampler in other dtypes than float32; quantized layers.
- Muon; merged adapters other than those on `decode_proj` and `unembedding`; the lm-evaluation-harness adapter.

**A method with weights of its own**: everything beyond the runs above, among it a GPU, other precisions, distributed strategies other than DDP, gradient accumulation and clipping, resuming under DDP, adapters, a parameter shared with the model under DDP, with Muon or in a resumed run, and a component of another kind (a process, a schedule or an objective).
