# Validation

This page summarises how DLMKit is checked: what was compared with what, on which hardware and at which precision, how closely it agreed, and what has not been verified. It describes the state of release 0.2.4. Release 0.2.4 added the evaluation task `HeldOutBatchOneLoss`, which is checked by tests in the repository ([below](#the-held-out-batch-one-loss)), and the model's components in the evaluation records, and changed none of the computations checked here; release 0.2.3 extended the masked-diffusion likelihood bound to schedules with `alpha(1) > 0`, which is checked by tests in the repository ([below](#the-likelihood-bound-when-alpha1-is-positive)), and changed none of the other computations checked here; release 0.2.2 changed none of them (the networks, the mathematics of the components, the samplers, the loading of published weights). Nothing was re-run against published weights or on a GPU for these three releases. Since 0.1.2, the opt-in real-weight tests were re-run through the loading entry points of 0.1.4 (below); three results were obtained on 0.2.0 development code, before that release: the comparison of the published BD3-LM checkpoints with the publishers' network, their perplexities from the truncated block-diffusion NELBO estimate against the paper's Table 4 on a subset of the validation split, and a one-hour fine-tune of the pretrained checkpoint to block size 16 (all below); and, for 0.2.1, the CPU float32 logit and tokenizer tests of LLaDA-8B-Instruct and Dream-v0-Instruct-7B were run on the code of the change that lets these ports take a structured mask and position ids, before it was merged (below). Nothing else was validated anew since 0.1.2. The numbers come from the run records; the scripts and tests that reproduce each check are named below. The detailed records up to release 0.1.2 (the protocols registered before the runs, the run records and a dated account of each check) are in the repository history at the tag `v0.1.2`, linked below, starting with [the detailed validation record](https://github.com/nishide-dev/dlmkit/blob/v0.1.2/docs/validation.md); later records are kept by the maintainers.

There are three kinds of evidence:

1. **Agreement with recorded reference outputs**, recorded from an implementation of the same methods that was validated before DLMKit ("Agreement with recorded reference outputs" below).
2. **Agreement with the publishers' networks and generation routines**, for the ports of published models (LLaDA, Dream, DiffuCoder, Nemotron-Labs-Diffusion, and the networks of the BD3-LM checkpoints). The BD3-LM comparison first missed its pre-registered criterion and met it after the port was corrected ("BD3-LMs: a missed criterion, its cause, and a re-run that met it" below).
3. **Validation by use**: training and fine-tuning runs at real size, compared with earlier runs or published numbers.

## How agreement is judged

Shapes, dtypes and integer outputs (tokens, numbers of model calls) must always match exactly. Floating-point values are compared in one of two ways:

- **Bit for bit**: every value equal bit for bit (`-0.0` and `0.0` count as different; NaN is compared by position). This applies to the recorded reference outputs (the goldens) under the torch release they were recorded with (2.15.0, the one in `uv.lock`) with one intra-op thread, and to the ports, whose references are stored as the SHA-256 of whole logits tensors and as complete token sequences. The BD3-LM references are the exception: the repository holds summaries, and the comparison's criterion needs the publishers' full logits, which are not distributed (section "BD3-LMs" below).
- **Within a tolerance**: elsewhere (other torch or transformers releases, more threads), NaN and infinities must sit at the same positions, and finite values may differ by at most `1e-5` times the tensor's largest absolute value.

## Agreement with recorded reference outputs

The reference values were recorded from an earlier internal implementation of the same methods, which is not public. There the methods were validated by loading published weights, comparing with the publishers' outputs and training runs. Its outputs on fixed inputs are stored as test data under `tests/golden/` (`tests/golden/README.md` says how they were generated), and DLMKit is compared with them. Agreement shows that DLMKit computes the same values as that implementation on the recorded inputs and configurations, so the conclusions of that validation carry over to them; it shows nothing about inputs and configurations that were not recorded, and the earlier implementation and its own validation records cannot be inspected.

| What | Inputs | Result | Where it runs |
|---|---|---|---|
| Networks, representations, predictions, losses and metrics | 12 tiny configurations with random weights (absorbing diffusion with SUBS, score entropy absorbing and uniform, uniform diffusion, D3PM, Gaussian embedding diffusion with `x_0` and velocity, ELF) on the DDiT with and without time conditioning, the Transformer and the ELF network | Bit for bit in the pinned environment (CPU, one thread); within the tolerance with torch 2.7.0 and transformers 5.18.0 | CI; the lower bounds by hand |
| Samplers, in their own loop and as a step form under the generic loop | 41 recorded sampler configurations on the tiny models: tokens, model calls and their times, final continuous states, the generator's state afterwards | Bit for bit in the pinned environment; the 41 combinations the reference rejected are rejected before any model call; within the tolerance at the lower bounds | CI; the lower bounds by hand |
| Published weights mdlm-owt, sedd-small, sedd-noeos-owt, ELF-B | Network inputs and outputs and predictions at two times, ELF-B's unembedding logits and T5 encoding, and a short sample from each preset's sampler (4 steps, batch 2, length 32) in both forms; float32 on the CPU | Bit for bit in the pinned environment; within the tolerance at the lower bounds | Opt-in, local only (the weights are not distributed) |
| Evaluation functions and packing | Scores under a tiny GPT-2-shaped scorer, perplexities, entropies, seed-cluster intervals, the frequent-word share, Student's t quantiles, equivalence verdicts; `pack_documents` against the three reference packing functions | Bit for bit or exactly; the same sequences, token counts and dropped counts | CI |
| The pinned GPT-2 Large scorer | Scores of three texts | Bit for bit | Opt-in, local only |

The tests are in `tests/models/test_golden_tiny.py`, `tests/samplers/test_golden_samples.py`, `tests/evaluation/test_golden_metrics.py` and `tests/data/test_packing.py`; the opt-in ones carry the markers `golden_published` (`DLMKIT_GOLDEN_PUBLISHED`) and `scorer_weights` (`DLMKIT_SCORER_WEIGHTS`). How the goldens were generated is in `tests/golden/README.md`.

The [recorded reference outputs](#agreement-with-recorded-reference-outputs) include the metrics, the scorer, the comparison rules and the packing rules, run on fixed inputs in the reference's pinned environment (`tests/golden/evaluation/`; `tests/golden/README.md` says how they were made). The comparison follows the golden rules ([Agreement with the recorded reference outputs](concepts/internals.md#agreement-with-the-recorded-reference-outputs)).

The scores under a small random GPT-2-shaped scorer (with a byte-level tokenizer; its three files are also in the test data) (ids, negative log-likelihoods, target marks, sums, counts, lengths, truncation), the perplexities, the entropies and the intervals matched bit for bit, and the t quantiles and word shares (Python float64 computations) and the verdict labels matched exactly.

The scores under the pinned GPT-2 Large matched bit for bit with local files (the test marked `scorer_weights`; pass the directory of the three files in `DLMKIT_SCORER_WEIGHTS`). CI downloads nothing, so it skips this test.

The evaluation tasks, the runner (`evaluate`) and the likelihood bound have no recorded reference outputs. The bound is checked against exact values computed by enumeration, against reproductions of each draw and against convergence tolerances derived in the tests; the tasks and the runner by end-to-end tests with stand-in models.

### Packing rules per method

The packing rule of each method ([Packing per method](concepts/data-and-training.md#packing-per-method)), what is checked against the [recorded reference outputs](#agreement-with-recorded-reference-outputs), and what is not verified. Which packing the training of each published model used is undecided; the table states what is known.

| Method | Checked | Not verified |
|---|---|---|
| MDLM (OpenWebText) | Gives the same sequences and counts on fixed inputs as the reference function that made MDLM's validation sequences (goldens) | MDLM's own data processing drops the remainder per group of documents (the grouping depends on the loading batches and the processes). `pack_documents` drops only the last remainder of one stream, and `packing_map` drops per batch. Neither is the same as MDLM's grouping. Whether the row order of the current OpenWebText parquet is the order MDLM read is not verified. The reference function made only validation sequences with this rule, not training data |
| SEDD (small) | Gives the same sequences and counts on fixed inputs as the reference function of an exploratory comparison on WikiText-103 (goldens) | SEDD's training packing is undecided. The rule of the WikiText-103 comparison was decided for that comparison, and cannot be said to be the same as the publisher's grouping or as the procedure of the paper's table (WikiText's detokenisation rules were not brought over) |
| SEDD no-EOS (BD3-LM's `sedd-noeos-owt`) | Gives the same sequences and counts on fixed inputs as the reference function (goldens) | This is BD3-LM's validation rule. If the settings of BD3-LM's training script are followed, the training data has EOS between documents and nothing before or after (the same as the rule of the SEDD row). But the publisher's code reads a cache if there is one, so the data actually used in training is not verified |
| ELF | Judged in a review to match the rules of the publisher's loading and training step; there is no reference function and no golden comparison. The tests check the rule on small rows | In a sample, about half of the rows of length 1,024 had no EOS. Its effect on the loss is not verified |

The golden comparisons check that the functions' rules are the same as the reference functions'. The "Not verified" items above (by which rule the distributed weights were trained) cannot be checked by these comparisons.

## Agreement with the publishers' networks and routines

The references were recorded by running the publishers' own code in an isolated, offline, disposable environment, at the transformers version each publisher pins (LLaDA 4.38.2, Dream 4.46.2, DiffuCoder the transformers commit its GitHub repository pins, Nemotron-Labs-Diffusion 5.0.0), with torch 2.15.0. They are stored in `tests/models/ports/references/` as hashes and summaries, never as tensors or weights. The weights were taken at full commit revisions, and each safetensors file's SHA-256 matched the Hub's LFS record. DLMKit side: Python 3.11.17, torch 2.15.0+cu132, transformers 5.26.0.

- **Logits.** Seven fixed inputs (random tokens; 40 %, 30 % and 50 % masks at lengths 16 to 512; left padding with an attention mask; chat-template questions followed by masks; two left-padded chat questions), compared as the SHA-256 of the whole logits tensor, in bfloat16 on one NVIDIA RTX 6000 Ada Generation GPU (CUDA 13.2, cuDNN 9.26.0, default numerical settings). Three of them (two short inputs and a padded one) also in float32 on the CPU with one thread.
- **Generation.** The ports' default samplers against the publishers' generation routines, as complete token sequences, in bfloat16 on the same GPU model, both in the sampler's own loop and as its step form under the generic loop.
- **Tokenizers and loading.** The transformers tokenizers give the publishers' chat-template tokens on the recorded questions, and loading reports no missing, unexpected or mismatched tensors.

All the LLaDA, Dream and DiffuCoder comparisons are of calls without a structured attention mask and without explicit position ids, the only calls the publishers' networks were trained with and the only ones they have references for. The ports also take a structure and positions (LLaDA always, Dream without `shift_logits`, [Attention structure, position ids and a time per position](concepts/attention-structure.md)); a call that passes neither runs the code path the comparisons cover.

| Model | Logits, GPU bfloat16 (7 inputs) | Logits, CPU float32 (3 inputs) | Generation |
|---|---|---|---|
| LLaDA-8B-Instruct | Bit for bit | Bit for bit | 8 configurations, identical tokens |
| LLaDA-8B-Base | Bit for bit | Bit for bit | 8 configurations, identical tokens |
| LLaDA 1.5 | Bit for bit | Bit for bit | 8 configurations, identical tokens |
| Dream-v0-Instruct-7B | Bit for bit | Bit for bit | 8 configurations, identical tokens |
| Dream-v0-Base-7B | Bit for bit | Bit for bit | 8 configurations, identical tokens |
| DiffuCoder-7B-cpGRPO | Bit for bit | Bit for bit | 9 configurations (including its routine's defaults and its model card's settings), identical tokens |
| DiffuCoder-7B-Base, -Instruct | Not run (weights not downloaded) | Not run | Not run |

The generation configurations cover the routines' defaults, temperature 0 and positive temperatures with seeds, blocks, random remasking, classifier-free guidance, left-padded batches, and Dream's four algorithms with top-p and the algorithm temperature. DiffuCoder-7B-Base and -Instruct use the same network code as cpGRPO, and their configurations differ only in fields the converter ignores, so the same port reads them; their logits and tokens are unverified.

**Nemotron-Labs-Diffusion, 8B Instruct (network only).** On four short recorded inputs, in float32 on the CPU with one thread: the diffusion-mode network call and `Ministral3ForCausalLM` from `load_published_causal_lm` give the publisher's logits bit for bit, and so does the publisher's block call computed with transformers' cache on the port's backbone. The one-pass structured mask gives the same argmax at every position, with differences of at most 5.36e-6 on 32 fixed coordinates. The bfloat16 comparison on a GPU has not been run (there is no reference file), and the other five Nemotron-Labs-Diffusion models are unverified.

**How the Nemotron-Labs-Diffusion comparison is made.** The logits of the publisher's network were recorded with the publisher's code in a disposable environment with the transformers of the version in the published `config.json` (5.0.0) (`tests/models/ports/generate_nemotron_diffusion_references.py`), and three kinds of call are compared (`tests/models/ports/test_published_nemotron_diffusion.py`, marked `published_ports`): the call in the diffusion mode (the whole sequence, bidirectional), the call in the AR mode (`Ministral3ForCausalLM`), and one call of the publisher's block decoding (bit for bit for the form that calls twice with the cache, and by the argmax and a bound on the difference for the form that passes once with the structured mask). For 8B Instruct in float32 on the CPU, the diffusion and AR modes and the two-call form with the cache matched bit for bit, and the one-pass form with the structured mask matched in the argmax, with differences of at most 5.36e-6 on 32 fixed coordinates. There is no record of a comparison in bf16 on the GPU.

These tests (marker `published_ports`, weights from `DLMKIT_PORT_WEIGHTS`) are in `tests/models/ports/`, with the scripts that generate the references. They are opt-in and run locally, not in CI.

### The references and tests of the LLaDA and Dream ports

The logits of the publishers' networks for fixed inputs (seven: random tokens, masks, left padding, chat-template questions with masks) were recorded with the publishers' code in a disposable environment with the transformers each publisher pins (LLaDA 4.38.2, Dream 4.46.2), and stored in the repository as small reference files (`tests/models/ports/references/`: the SHA-256 of the whole logits tensor, the argmax at every position, the values at fixed coordinates, the numerical settings). How they are made is in `tests/models/ports/generate_references.py`.

The comparisons that need downloaded weights are the tests marked `published_ports` (`tests/models/ports/test_published_ports.py`). They run only when `DLMKIT_PORT_WEIGHTS` points to a directory of weights (if it points to one and a model's directory is missing, they fail), and do not run in CI.

All seven matched bit for bit in bf16 on the GPU, and the two short inputs and one with padding in float32 on the CPU (the results are above). In the same way, references were also recorded for LLaDA-8B-Base, LLaDA 1.5, Dream-v0-Base-7B and DiffuCoder-7B-cpGRPO (for DiffuCoder only, the environment of the publisher's network had the transformers commit `acdbe627` that the publisher's GitHub pins); their results are above. The weights of DiffuCoder-7B-Base and -Instruct were not downloaded, and their agreement is not verified (their network code is the same file as cpGRPO's).

The properties that need no weights are CI tests on small random configurations (`tests/models/ports/test_ports.py`):

- construction;
- that the renaming exactly covers the published names;
- loading from files in the published layout;
- that saving and reading back matches bit for bit with DLMKit's names;
- bidirectional attention (changing a later token changes the logits at earlier positions);
- padding (a left-padded row gives the same output as the same sequence given alone; training on a left-padded prompt–completion batch);
- bf16;
- the SDPA kernel settings (restored after the call with sequential calls; never touched when disabled);
- the precision of the RoPE table and rotation;
- the handling of the publishers' configuration fields;
- the presets' shape and LLaDA's loss.

**Agreement.** The publishers' routines were run with the publishers' code in fixed environments (the same as for the logit references), and the tokens they produced were stored in reference files (`tests/models/ports/references/*.generation.json`, made by `generate_generation_references.py`). Seeded runs were called after `torch.manual_seed`. The configurations:

- LLaDA, 8: the routine's default, temperature 0, blocks, a left-padded batch of 3 questions, temperatures 0.7 and 0.5, `"random"`, guidance.
- Dream, 8: the default, the 3 confidences, a left-padded batch, temperature 0.2 with top-p, `"origin"` at temperature 0.2, `algorithm_temperature`.

The tests marked `published_ports` (`tests/models/ports/test_published_generation.py`) check that the samplers on the ports give the same tokens, in both the loop form and the step form. All 16 matched in bf16 on the GPU (above). In the same way, 33 more configurations also matched: LLaDA-8B-Base and LLaDA 1.5 (the same 8 as LLaDA; for Base, the questions were plain text), Dream-v0-Base-7B (the same 8 as Dream, with plain-text questions) and DiffuCoder-7B-cpGRPO (9, including runs with the model card's settings and questions).

**The SDPA kernel restriction of the LLaDA port** (`exact_attention_kernel`, [What a port is](models/index.md#what-a-port-is)). The tests check that, with sequential calls, the memory-efficient kernel is disabled inside a call and the settings are restored after it (`test_the_exact_kernel_excludes_the_memory_efficient_backend_and_restores_the_flags`), and that with the setting disabled `sdpa_kernel` is not called and the settings do not change (`test_without_the_exact_kernel_the_flags_are_never_touched`).

### Re-run through the 0.1.4 entry points

On 6 December 2026, with the code of the changes for 0.1.4 (Python 3.11.17, torch 2.15.0+cu132, transformers 5.26.0; the GPU tests in bfloat16 on one NVIDIA RTX 6000 Ada Generation GPU, the CPU tests in float32 with one thread), the opt-in tests were run again. They had not been run since the renames of 0.1.2. The runs used commit `5480f09`, nine commits before the tag `v0.1.4`, not the tagged code. The later commits changed only how provenance is reported (which known checkpoints are marked output-validated, the renamed origin field, the INFO line logged on loading, and the error that `load_published` raises for `preset=`), docstrings and documents; they did not change weight loading, the networks or the samplers. The tagged code itself was not run against the real weights. The weights were read from local copies of the published files with `DiffusionLanguageModel.from_pretrained(directory, preset=...)`, and the published MDLM, SEDD and ELF-B checkpoints with `convert_checkpoint`. Every comparison passed; no reference was changed.

| Tests | Models | Result |
|---|---|---|
| Logits, GPU bfloat16 (7 inputs) | LLaDA-8B-Base, LLaDA-8B-Instruct, LLaDA 1.5, Dream-v0-Base-7B, Dream-v0-Instruct-7B, DiffuCoder-7B-cpGRPO | Bit for bit |
| Logits, CPU float32 (3 inputs) | The same six | Bit for bit |
| Tokenizers and chat templates | The same six, and Nemotron-Labs-Diffusion 8B Instruct | The publishers' token ids |
| Generation with the default samplers, both forms | The same six | Identical tokens |
| Nemotron-Labs-Diffusion 8B Instruct, CPU float32 | Diffusion mode, autoregressive mode (`load_published_causal_lm`), block call with the cache, one-pass structured mask | Bit for bit, and the structured mask within its recorded bound |
| Recorded reference outputs on published weights (`golden_published`) | mdlm-owt, sedd-small, sedd-noeos-owt, ELF-B, read with `convert_checkpoint` | Bit for bit, predictions and samples in both forms |

In addition, `load_published` itself (the Hub repository at the pinned revision, read from the local Hub cache) was compared with the GPU references for LLaDA-8B-Instruct and Dream-v0-Instruct-7B: bit for bit, with `checkpoint_origin.verified` true. Not run: Nemotron-Labs-Diffusion in bfloat16 on a GPU (there is no reference), the other five Nemotron-Labs-Diffusion models and DiffuCoder-7B-Base and -Instruct (weights not downloaded), and `load_published` from the Hub for the other names.

### Re-run for the structured masks and positions of 0.2.1

On the code of the change that lets the LLaDA and Dream ports take a structured attention mask and `position_ids`, before it was merged, the opt-in CPU tests were run for the two checkpoints whose weights were at hand, LLaDA-8B-Instruct and Dream-v0-Instruct-7B, at the references' revisions: the logits in float32 on the CPU (3 inputs, compared as SHA-256) and the tokenizers. All passed (4 tests): the logits of calls without a structure or positions are unchanged, bit for bit. The record names neither the commit nor the environment. Not run: the GPU tests (logits in bfloat16, generation), the other checkpoints (LLaDA-8B-Base, LLaDA 1.5, Dream-v0-Base-7B, DiffuCoder), and any run on the merged or released code. The published weights were not trained with structured masks or explicit position ids; their behaviour and output quality under these inputs have not been validated (see Not verified).

## BD3-LMs: a missed criterion, its cause, and a re-run that met it

The four published OWT checkpoints of BD3-LMs (`kuleshov-group/bd3lm-owt-block_size4`, `_size8`, `_size16` and `_size1024-pretrain`) were read with `DiffusionLanguageModel.from_pretrained` (0.2.0 development code) and compared with the publishers' own network. The weights were taken at full commit revisions, and each `model.safetensors` (678,522,896 bytes) matched the Hub's LFS SHA-256. In order: the pre-registered comparison missed its criterion; a float64 comparison added afterwards traced the differences to the float32 expression of the rotary frequencies; the port was corrected to use the publishers' expression for these checkpoints; and the same comparison, re-run, met the criterion in every case.

**1. The pre-registered comparison (first run).** The references were recorded with `tests/models/ports/generate_bd3lm_references.py` in an isolated, offline environment with transformers 4.49.0 (the version in the published `config.json`) and torch 2.15.0, in float32 on the CPU with one thread (AVX-512). The publishers' network was read with `attn_backend="sdpa"`, which their sampling call requires; their training call then builds the same two-stream mask as a dense tensor. DLMKit side: Python 3.11.17, torch 2.15.0+cu132, transformers 5.26.0, float32 on the CPU with one thread. Inputs, at time 0 (the networks do not read the time): their training call on one sequence of the context length (1024 tokens, half of them masked) followed by the clean sequence, against DLMKit's two-stream input of `BlockDiffusionObjective` (the pretrained model of one block: their call on the noised sequence alone, against the noised half of DLMKit's two-stream input); and their sampling call without a cache on a clean prefix followed by a half-masked block, at two lengths, against the call of `BlockDiffusionSampler` (the block-causal structure).

The criterion was fixed before the comparison and is unchanged: over the full logits tensors, the same argmax at every position and a largest absolute difference of at most `1e-4`. Results of the first run (the largest difference over every element, from a comparison made when the references were recorded):

| Checkpoint | Training call (1 × 1024 × 50258) | Sampling call, short | Sampling call, 256 positions | Criterion |
|---|---|---|---|---|
| block size 4 | argmax identical; 6.95e-4 | argmax identical; 1.05e-5 (8 positions) | argmax identical; 9.73e-5 | Not met (training call) |
| block size 8 | argmax identical; 3.07e-4 | argmax identical; 2.29e-5 (16 positions) | argmax identical; 5.51e-5 | Not met (training call) |
| block size 16 | argmax identical; 4.20e-5 | argmax identical; 2.55e-5 (32 positions) | argmax identical; 4.14e-4 | Not met (sampling call) |
| block size 1024 (pretrain) | argmax identical; 5.10e-5 | argmax identical; 2.85e-5 (1024 positions) | argmax identical; 1.14e-4 (1024 positions) | Not met (sampling call) |

The argmax agreed at every position of every case; the largest differences exceeded `1e-4` in one case of each checkpoint. After this run no BD3-LM checkpoint was marked output-validated.

**2. Added afterwards: a float64 comparison and the cause of the differences.** After the pre-registered comparison, both networks were run in float64 on the same inputs and checkpoints, to find whether they compute the same function. The interpretation was fixed before this run: a largest difference of at most `1e-9` in every case means the same function, and the float32 differences come from rounding; a larger one means a real difference, to be localised. To run in float64, the publishers' network needed three local edits, made only in the disposable environment and not in the repository: their layer norm's upcast to float32 keeps the input's dtype; their float32 time features are cast to the dtype of the time MLP (they are cos 0 and sin 0 here, exact in any dtype); their rotary frequencies and angles are computed from their formula `1 / 10000^(2j / d)` in float64 (the stored buffer holds float32 values and stays float32 when the model is read in float64). DLMKit's DDiT computes its norms, rotation and rotary frequencies in float32 by design; for this run they were made to keep float64 by replacing those functions in the investigation script, not in the library. Result: in float64, with the stated modifications on both sides, the outputs of the twelve tested cases (four checkpoints, three calls each) agree within 1.3e-12 over the full tensors (training calls 2.8e-13 to 1.1e-12, sampling calls 3.2e-14 to 1.3e-12), with the argmax identical everywhere. By the interpretation rule fixed before this run, a result within `1e-9` in every case is read as the same function with float32 differences from rounding; this is a reading of these twelve cases on these inputs, not a statement about other inputs, checkpoints or configurations.

The rotary frequencies, on the same cases. The publishers' network computes them as `1 / 10000^(2j / d)` in float32 (the buffer stored in the checkpoints), DLMKit's DDiT as `10000^(-2j / d)` in float32; the two float32 values differ by up to 1.5e-8, and the angles, the products of positions up to 1023 with them, by more. On the twelve tested cases, substituting the publishers' expression in DLMKit's float32 run made DLMKit's logits identical to the publishers' float32 logits bit for bit (measured). Against the float64 result, DLMKit's float32 logits differ by 1.2e-5 to 9.1e-4 and the publishers' by 1.3e-5 to 9.5e-4, depending on the case; in the block-size-4 training call DLMKit's are 5.1e-4 from it and the publishers' 1.9e-4; on that case, as on the others, the two float32 runs become identical once the frequencies are the same, so the difference between them comes from the two float32 roundings of the frequencies. (An earlier measurement, against a DLMKit "float64" run whose norms, rotation and frequencies were still computed in float32, gave 6.1e-4 and 8.2e-5 for that case; that run was not a float64 reference.)

**3. The correction.** `DDiTConfig` has a field `rotary_frequencies` that selects the float32 expression of the rotary frequencies: `"negative_power"`, `10000^(-2j / d)` (the default, which the recorded reference outputs use: with it the DDiT reproduces the MDLM, SEDD and tiny goldens bit for bit; those goldens and their tests are unchanged), or `"reciprocal"`, `1 / 10000^(2j / d)`. The `bd3lm` published format builds its networks with `"reciprocal"`; `bd3lm_config` keeps the default. A configuration saved without the field reads the default. On the CPU, the frequencies the DDiT computes with `"reciprocal"` are equal bit for bit to the buffer stored in each of the four checkpoints (measured by comparing their bit patterns).

**4. The re-run.** On 6 December 2026, with the code of this correction (Python 3.11.17, torch 2.15.0+cu132, transformers 5.26.0; float32 on the CPU with one thread, GPUs hidden), the comparison was run again with the same criterion, the same twelve cases and the same publishers' references: the full logits recorded with the publishers' code at the first run, not recorded again.

| Checkpoint | Training call (1 × 1024 × 50258) | Sampling call, short | Sampling call, 256 positions | Criterion |
|---|---|---|---|---|
| block size 4 | argmax identical; 0 | argmax identical; 0 (8 positions) | argmax identical; 0 | Met |
| block size 8 | argmax identical; 0 | argmax identical; 0 (16 positions) | argmax identical; 0 | Met |
| block size 16 | argmax identical; 0 | argmax identical; 0 (32 positions) | argmax identical; 0 | Met |
| block size 1024 (pretrain) | argmax identical; 0 | argmax identical; 0 (1024 positions) | argmax identical; 0 (1024 positions) | Met |

In every case DLMKit's logits were equal to the publishers' bit for bit: their float32 bit patterns were compared and are identical (so the largest absolute difference is 0, and no sign of zero differs). The criterion is met in every case of the four checkpoints, which are marked output-validated (`KnownCheckpoint.validated` is True, so `checkpoint_origin.verified` is True when the files read are those of a known checkpoint at its pinned revision). This is a statement about these twelve inputs, in float32, on the CPU with one thread, with the torch release above; not about other inputs, devices, dtypes or releases.

The repository holds summaries, not tensors: the argmax at every position, the largest logit of every position and 32 sampled coordinates. `tests/models/ports/test_published_bd3lm.py` asserts the argmax unconditionally and, at the summaries' coordinates (a subset of the logits, not the pre-registered criterion), that the largest difference stays within twice the one measured there in the re-run, case by case; it was 0 everywhere, so the bound is 0. The pre-registered criterion itself needs the publishers' full logits, which are not distributed: with them in `DLMKIT_BD3LM_PUBLISHER_LOGITS` (as `generate_bd3lm_references.py --full` writes them), the test re-runs it, asserting the argmax, a largest difference of at most `1e-4`, that each full-tensor difference stays within twice the one measured in the re-run (0), and that the logits have the publishers' bit patterns.

Not verified for BD3-LMs: the GPU and bfloat16; other thread counts, CPU types and torch releases (the comparison ran with one thread on one CPU with AVX-512); inputs other than the twelve recorded; generation against the publishers' sampler (their draws come from global random states); the pre-registered Table 4 comparison on the full validation split (a subset was compared, and the full split was evaluated only afterwards, without a pre-registered verdict, below), the agreement of the publishers' own evaluation code with these numbers (not run), and the generative perplexities of Table 7; the tokenizer (the checkpoints ship none; they use GPT-2's, [BD3-LMs](models/bd3lm.md)); the publishers' newer `owt-bd3lm-s*` repositories, which use another format and are not read; the paper's fine-tuning at its length (only a one-hour trend run was made, below) and the publishers' training code.

## BD3-LMs against the paper's Table 4 (a subset of the validation split)

The block-diffusion NELBO of the three fine-tuned OWT checkpoints, truncated at `t_min = 1e-3`, was estimated with `masked_diffusion_nelbo(..., block_size=..., t_min=1e-3)` (0.2.0 development; ["Likelihood bound"](concepts/evaluation/likelihood-bound.md)), turned into a perplexity and compared with Table 4 of the paper (arXiv:2503.09573v3, "Test perplexities on OWT for models trained for 524B tokens": `L' = 16` ≤ 22.27, `L' = 8` ≤ 21.68, `L' = 4` ≤ 20.73). With `t_min > 0` the estimate leaves out the times below `t_min` and is not an upper bound on the negative log-likelihood (the library reports it as `truncated_nelbo`). The paper reports its values as upper bounds (≤); the publishers' evaluation code, as cited in the protocol below, draws `t` uniformly on `[1e-3, 1]`, so it estimates the same truncated quantity, divided by `1 − 1e-3`. The protocol, the subset rule and the verdict thresholds were written down before any run whose numbers are reported here and were not changed afterwards; the script is `experiments/bd3lm_table4/run.py` with its `config.json`.

**Protocol.** Data: the last 100,000 documents of the train split of `Skylion007/openwebtext` (revision `79d93d786212f7344586290adb811d4ae6a1762c`), as the paper's Suppl. C.1 and code define the validation split; each document encoded with GPT-2's tokenizer (`openai-community/gpt2` at `607a30d783dfa663caf39e06633721c8d4cfcd7e`) without special tokens and followed by `<|endoftext|>`; groups of 1,000 consecutive documents concatenated and cut into rows of 1,024 tokens, each group's remainder dropped, without BOS or EOS framing (the code's OWT evaluation configuration). This gives 110,259 rows. Subset: the first `N` rows; `N` was the smallest multiple of 8,192 for which a 256-row pilot's per-sequence spread predicted a relative standard error of at most 0.33% (the rule of the design; only the pilot's spread was read), which gave `N = 16,384`. The first 8,192 rows were also to be reported alongside; their standard error does not meet the 0.33% prerequisite and they are not the subset the rule selected, so they are shown below as a description, without a verdict. Estimator: position 0 of each row is context (clean, not scored; the code's `ignore_bos`), so 1,023 tokens are scored per row; one time per (row, block), `num_time_samples=1`, `num_replicates=1`, `t_min = 1e-3`, the checkpoint's block size; batches of 16 rows in order; one CUDA generator per checkpoint seeded with 0. The publishers' estimator draws `t` uniformly on `[1e-3, 1]` (their evaluation interval and weight `1 / t` in their code), so its expectation is the library's truncated estimate divided by `1 − 1e-3`; the perplexity compared is `exp(truncated_nelbo / (1 − 1e-3))`, the paper-scale conversion. Precision: float32 weights and computation, TF32 off, one GPU (NVIDIA RTX 6000 Ada Generation; Python 3.11.17, torch 2.15.0+cu132, transformers 5.26.0). The standard error is the per-sequence spread over `sqrt(N)`, read as the relative standard error of the perplexity; the rows are contiguous, so it is not that of a random sample of the split. Verdict on the relative difference `d = PPL / target − 1`: `|d| ≤ 1%` consistent, `1% < |d| ≤ 3%` inconclusive, `|d| > 3%` not reproduced.

**Results (pre-registered).**

| Checkpoint | Rows | Table 4 | DLMKit | Rel. standard error | Rel. difference | Verdict |
|---|---|---|---|---|---|---|
| block size 4 | 16,384 | 20.73 | 20.998 | 0.37% | +1.29% | inconclusive |
| block size 8 | 16,384 | 21.68 | 22.013 | 0.37% | +1.53% | inconclusive |
| block size 16 | 16,384 | 22.27 | 22.616 | 0.39% | +1.55% | inconclusive |
| block size 1024 (pretrain, no Table 4 row) | 16,384 | — | 24.277 | 1.43% | — | — |

Descriptive, no verdict: the first 8,192 rows of the same runs (a prefix of the subset; its standard error is above 0.33%).

| Checkpoint | Rows | Table 4 | DLMKit | Rel. standard error | Rel. difference | Would fall in |
|---|---|---|---|---|---|---|
| block size 4 | 8,192 | 20.73 | 20.859 | 0.51% | +0.62% | consistent |
| block size 8 | 8,192 | 21.68 | 21.863 | 0.52% | +0.84% | consistent |
| block size 16 | 8,192 | 22.27 | 22.547 | 0.55% | +1.24% | inconclusive |

By the pre-registered rule, all three checkpoints are **inconclusive** on the primary subset (relative differences of +1.3% to +1.6%). The standard errors measured on the subset (0.37% to 0.39%) are above the 0.33% that the pilot's spread predicted (the pilot's per-sequence standard deviations were 0.417 to 0.421 nats, the subset's 0.477 to 0.498). Each checkpoint took about 12.6 minutes for 16,384 rows.

**Added afterwards: the whole validation split.** After the pre-registered runs, to see whether the subset or the estimator explains the difference, the same script evaluated every row of the split (`--full-split`; same estimator, seed and precision; the code at a later commit that adds only this option). This run was not pre-registered and gives no verdict under the protocol.

| Checkpoint | Rows | Table 4 | DLMKit | Rel. standard error | Rel. difference |
|---|---|---|---|---|---|
| block size 4 | 110,259 | 20.73 | 20.721 | 0.14% | −0.05% |
| block size 8 | 110,259 | 21.68 | 21.663 | 0.14% | −0.08% |
| block size 16 | 110,259 | 22.27 | 22.266 | 0.15% | −0.02% |

On the full split DLMKit's values are within 0.08% of Table 4, inside one standard error. Each run took 83 to 86 minutes. The block-size-8 run's record marks the working tree as modified: only documents were uncommitted at the time, the code was that of the commit recorded. Within the primary subset, the second 8,192 rows give higher perplexities than the first (20.859 and 21.137 for block size 4, 21.863 and 22.163 for block size 8, 22.547 and 22.685 for block size 16). The subset's standard error treats its rows as independent draws from the split, which contiguous rows at the start of the split are not; on these numbers, the difference from Table 4 on the subset is better explained by which rows the subset holds than by the estimator. This reading is about these runs; it does not change the pre-registered verdicts.

Not verified for this comparison: the publishers' own evaluation code on these rows (not run); the document order of the publishers' dataset loading script (the parquet files at the revision above were read); the publishers' grouping when their preprocessing ran with several processes (the grouping here is that of one process); their shuffled loader, their distributed evaluation and their low-discrepancy assignment of times across the cells of a batch (DLMKit draws an independent time per cell); bfloat16 and other GPUs; replicates with other seeds.

## BD3-LMs: a one-hour fine-tune to block size 16 (trend only)

Validation by use of the training path: the published block-size-1024 pretrained checkpoint (`kuleshov-group/bd3lm-owt-block_size1024-pretrain`, which is an MDLM-style model of one block) was fine-tuned to block size 16 with `BlockDiffusionObjective` through `DiffusionLanguageModule` and Lightning, for one hour on one GPU, as the paper's fine-tuning stage does for 150K steps (Suppl. C.3). No value of the paper is claimed. The protocol, the seeds and the criterion were written down before any run whose numbers are reported here and were not changed afterwards; before that, only a short check of the pipeline and the memory was run (its losses and estimate were not used for any choice). The script is `experiments/bd3lm_finetune/run.py` with its `config.json`.

**Protocol.** Start: the pretrained checkpoint at revision `745abdce30b29e338dc50467422cf70a4e69cfd0`, float32 weights, read with `from_pretrained` (DDiT with dropout 0.1, as its `config.json` states), with `BlockDiffusionObjective(16, ClippedUniformTimeSampler(0.3, 0.8), resample=True)` swapped in (the publishers' OWT training script's block size and `resample`, and the range stored in their block-size-16 checkpoint); position 0 of each row is context, as the publishers' `ignore_bos`. Training data: the first 300,000 documents of the train split of `Skylion007/openwebtext` (same revision and tokenizer as the Table 4 comparison, far from the last 100,000 that form the validation split), each followed by `<|endoftext|>`, packed in groups of 1,000 documents into rows of 1,024 tokens without BOS or EOS framing, and the 332,265 rows put in one fixed order drawn from a seed (the publishers shuffle the rows of the whole split with a seeded sampler). Optimisation: AdamW (learning rate 3e-4, betas 0.9 and 0.999, eps 1e-8, no weight decay), a linear warmup from 0 over 3 optimizer steps and then a constant rate, gradient norm clipped at 1.0, 512 rows per optimizer step (8 rows per micro-batch, 64 micro-batches accumulated), `bf16-mixed` precision with float32 weights, per-step seeds derived from seed 1, and Lightning's `max_time` of 60 minutes of training. The publishers warm up over 2,500 of their 150,000 steps; the same fraction of the about 145 steps that fit in an hour (from the pipeline check's throughput) is 2.4, rounded up to 3. Micro-batches of 16 rows, the publishers' per-device batch, ran out of memory on the 48 GB GPU with the two-stream output sliced after `predict`; 8 rows fit, so no change to the library was needed. The weights were saved every 20 optimizer steps and at the end. Evaluation: the block-diffusion NELBO truncated at `t_min = 1e-3`, `masked_diffusion_nelbo(..., block_size=16, t_min=1e-3)`, times on `[1e-3, 1]` (the Table 4 comparison's conventions: position 0 context, one time per row and block); with `t_min > 0` it is not an upper bound on the negative log-likelihood, and it is called the truncated NELBO estimate below; `num_time_samples=1`, `num_replicates=4`, on the first 1,024 rows of the Table 4 validation rows, in float32 with TF32 off, with one generator seeded with 0 for every model (so every model sees the same times and masks). The standard error is that of the four Monte Carlo replicates (their standard deviation over 2): it describes the spread of the times and masks drawn on these fixed 1,024 rows, conditional on the rows; it does not treat the rows as draws from the split and says nothing about how representative they are.

Departures from the publishers' protocol, besides the length (one hour against 150K steps on 8 GPUs): no moving average of the weights (they keep one with decay 0.9999 and evaluate it; here the trained weights are evaluated; after 139 updates at that decay about 98.6% of the average's coefficient weight would still be on the starting weights; the effect of this departure on the result was not quantified); no search of the clipped range during training (the range is fixed); SDPA with a boolean mask instead of FlexAttention; DLMKit's assignment of the block times (a permutation of the cells) and its counting of a block's masked fraction over its valid, non-context positions in `resample`; the training loss per scored token (the publishers divide by all positions, position 0 included); the rows drawn from the first 300,000 documents instead of the whole split.

**Criterion (pre-registered).** Met if all three hold: every recorded micro-batch training loss is finite; the mean per-step training loss over the last tenth of the optimizer steps is below that over the first tenth by more than three standard errors of the difference; and the truncated NELBO estimate after training is below the estimate before it by more than three standard errors of the difference, each side's standard error being that of its replicates (combined as for independent estimates; this is stricter than three times the standard error of the value after training alone).

**Results.** On 6 December 2026, with the code of commit `e1cdbd2` (Python 3.11.17, torch 2.15.0+cu132, transformers 5.26.0, Lightning 2.6.6; one NVIDIA RTX 6000 Ada Generation GPU for training, another of the same model for the evaluations; TF32 for matrix products off and for cuDNN at its default, on, during training). The training record marks the working tree as modified when it was written at the end of the run: only documents were uncommitted, the code was that of the recorded commit. While the run trained, the evaluations of the earlier snapshots ran on the second GPU and the CPU test suite ran once.

The run made 139 optimizer steps (71,168 rows in completed steps, 25.7 seconds per step) in 3,579 seconds of training; the time limit fell inside the 140th step's accumulation, whose 52 micro-batches (416 rows; 71,584 rows drawn in all) were recorded and not used. Peak GPU memory: 22.4 GiB allocated (24.5 GiB reserved) in training, 20.6 GiB in evaluation. Each evaluation took about 3 minutes.

| Weights | Optimizer steps | Rows seen | Truncated NELBO estimate, nats per token (`t` in `[1e-3, 1]`) | Replicate standard error | `exp(estimate / (1 − 1e-3))` |
|---|---|---|---|---|---|
| Start (pretrained, block size 1024) | 0 | 0 | 3.4242 | 0.0033 | 30.80 |
| Snapshot | 20 | 10,240 | 3.2713 | 0.0034 | 26.43 |
| Snapshot | 40 | 20,480 | 3.2461 | 0.0031 | 25.77 |
| Snapshot | 60 | 30,720 | 3.2330 | 0.0031 | 25.44 |
| Snapshot | 80 | 40,960 | 3.2265 | 0.0030 | 25.27 |
| Snapshot | 100 | 51,200 | 3.2229 | 0.0031 | 25.18 |
| Snapshot | 120 | 61,440 | 3.2204 | 0.0031 | 25.12 |
| After training | 139 | 71,168 | 3.2177 | 0.0031 | 25.05 |
| Reference, no verdict: the published block-size-16 checkpoint | — | — | 3.1164 | 0.0029 | 22.63 |

- Training loss: all 8,948 recorded micro-batch losses were finite (2.37 to 3.92 nats per scored token). The mean per-step loss was 3.3253 over the first 13 steps and 3.1629 over the last 13, a decrease of 0.1624 with a standard error of 0.0145 (11.2 standard errors). This is the registered operational statistic, not a calibrated significance statement: the per-step losses in each window come from a changing model and different data and are serially dependent, so the standard error that treats them as independent understates the uncertainty of the difference.
- Truncated NELBO estimate: from 3.4242 to 3.2177, a decrease of 0.2064 nats per token with a standard error of 0.0045 (46 standard errors; the paired standard error of the replicate differences, with the same times and masks, is 0.0017).
- By the pre-registered rule, the criterion is **met**: finite and decreasing training loss, and a decrease of the truncated NELBO estimate larger than three standard errors.

What this shows: training with `BlockDiffusionObjective` (clipped range and `resample`) through the library's Lightning path, starting from the published pretrained weights, lowers the block-size-16 truncated NELBO estimate on held-out rows, steeply over the first 20 steps and more slowly afterwards, as the fine-tuning stage is meant to. It does not show that the paper's fine-tuning is reproduced: after 139 steps (about 0.1% of the paper's 150K) the estimate is 0.10 nats per token above that of the published block-size-16 checkpoint on the same rows; the last column is a transformation of the truncated estimate on 1,024 rows, not a Table 4 value. The estimate was made on the first 1,024 validation rows only; its replicate standard error is conditional on those rows (above), so how the trend would read on other rows of the split is not shown. One run, one seed.

Not verified for this run: longer training and whether the estimate approaches the published checkpoint's; other seeds, GPUs, precisions and micro-batch sizes; the effect of each departure listed above (the moving average, the range search, FlexAttention, the time assignment, the loss normalisation); the publishers' own training code on these rows (not run); the Trainer path (only the Lightning path was run); that the snapshot files evaluated are those this training run saved (its record holds no snapshot hashes or run identifier: a manifest of hashes written after the run ties the record and snapshot files present then to one another, not to the run; the script records both for later runs); that the evaluation used the validation rows' hash (checked by the code before each estimate, not recorded); the reason training stopped (not recorded for this run; the summary checks instead that the last completed step plus the longest step interval reaches the hour: 3,579 s plus 32 s). The summary verifies, from the records, the start checkpoint's hash, the data settings, the completeness of the loss record (steps 1 to 139, 64 micro-batch losses each with their mean, the incomplete tail apart), that the last snapshot is step 139, the validation settings and the start and reference checkpoints' hashes of every evaluation record, and that the record files and the snapshot hashes the evaluations name are those of the manifest.

## Behavioural tests of the mechanisms

### Structured attention and positions

What holds exactly (tests in `tests/models/test_structured_attention.py`, `tests/test_capabilities.py`, `tests/processes/test_positionwise_time.py`, all on the CPU, with small randomly initialised networks; the same tests run for every network that declares the structure: DDiT with and without time conditioning, Transformer, and the LLaDA, Dream (without `shift_logits`) and Nemotron-Labs-Diffusion ports):

- explicit positions `0 .. L - 1` give the network's output without them, bit for bit;
- a structure that allows everything gives the output without one, bit for bit on the CPU (both tested in float32 and bfloat16 for every network; the three ports pass a bias of zeros to the attention);
- a permutation of the tokens together with their positions gives the permuted output (within float32 rounding), and without the positions it does not, so the positions are encoded;
- a key that no other query may see changes only its own query's output, and under a block-causal structure changing later blocks leaves the outputs of earlier blocks unchanged, both bit for bit;
- padded keys stay hidden under a structure; a query whose structure allows only padded keys still has its own key (no NaN);
- two copies of a sequence that attend only within their copy and share positions give the output of the sequence alone (within float32 rounding, since the matrices have other shapes).

Block diffusion with the LLaDA port and the Dream port without the shift computes a finite loss and gradient (`tests/objectives/test_block_diffusion.py`).

### The likelihood bound

The tests (`tests/evaluation/test_likelihood.py`) mainly use checks that do not rely on probability.

- Exact values: for a model that does not read the time, enumerating the value `c_M` for each set `M` of the `n` targets that is masked gives the bound exactly as `Σ_M c_M (|M| − 1)!(n − |M|)!/n!` (a beta integral). For a model that predicts the exact posterior, the value averaged over the data distribution is checked to equal the data's entropy ((F) of [section 6.7](discrete-diffusion.md#67-the-full-bound-with-the-exact-posterior)) at relative `1e-12`.
- The parts of the estimator: the draws are reproduced by calling the generator in the same order as the estimator, and the integrand of each draw, read from the enumerated `c_M`, is compared with the estimator's per-replicate, per-sequence values (at relative `1e-12` for the exact posterior, and within float32 rounding for a small DDiT that does not read the time). Context positions are included.
- Another schedule: with `α(t) = 1 − sin(πt/2)`, defined in the test (its end values are exact in floating point), the bound of a model that does not read the time is also the same beta integral, through the substitution `a = α(t)`. The reproduction of each draw, and convergence (with a tolerance derived by Chebyshev's inequality from the second moment `c² π²/8`), are checked. It is checked that a subclass that does not change the values is accepted.
- End times: the function that makes the times of the strata (`stratified_times`) is given the float64 and float32 values just below 1, and 0, and it is checked that `0 < t ≤ 1` and that the weight is finite in every stratum. A run in which all the estimator's random numbers are just below 1 is also checked to give a finite value.
- Block diffusion (`tests/evaluation/test_block_likelihood.py`):
  - for a stand-in that predicts the exact block conditionals of a distribution over four tokens (reading only what the two-stream structure lets a noisy position see), the bound by enumeration (the sum over the blocks of the beta integrals of each block's `c_{b, M}`) averaged over the data equals the data's entropy at relative `1e-12` for block sizes 1, 2 and 4 (the chain rule);
  - the estimator's draws, replayed with the same generator calls, equal the enumerated integrand at relative `1e-12` for block sizes 1 and 2, with context positions and with a cut-off;
  - for a distribution of two blocks of two in which the second block depends on the first and a single masked token costs 0 (finite variance), the estimate is within a Chebyshev tolerance (failure probability `10⁻³`, derived from the closed-form per-cell variance) of the exact value;
  - with a small DDiT, one block equals the estimate without `block_size` bit for bit, blocks of one replay the autoregressive terms from a position-by-position reference within float32 rounding and converge to `1 − t_min` times the autoregressive negative log-likelihood within a Chebyshev tolerance (`t_min = 0.2`), padding tokens are neither read nor scored, and every refusal leaves the generator's state unchanged.
- Convergence: for a distribution in which masking only one target gives a negative log-likelihood of 0 (`(0, 0)` and `(1, 1)`, 1/2 each), the variance is finite, and the per-stratum variances have a closed form. A tolerance is derived from an upper bound on the variance of the stratified estimator with Chebyshev's inequality (failure probability `10⁻³`) (the derivation is written in the test), and the estimate is compared with the exact value `log 2 / 2`. The truncated value is checked the same way.

### The likelihood bound when alpha(1) is positive

The bound conditioned on the all-mask end ([Likelihood bound](concepts/evaluation/likelihood-bound.md), [section 6.9](discrete-diffusion.md#69-the-bound-conditioned-on-the-all-mask-end) of discrete-diffusion.md) is tested in `tests/evaluation/test_conditioned_likelihood.py` and `tests/functional/test_masked.py`, on the CPU, with float64 stand-in predictors and small randomly initialised DDiTs. Nothing was compared with published weights or published numbers.

- The mask probability `(1 − α(t))/(1 − α(1))` equals the posterior of the absorbing chain given the all-mask end, computed from its definition, at relative `1e-12` on 101 times for `α(1)` in `{0, 10⁻³, 0.3, 0.9}`; for the log-linear schedule it is `t` itself (relative `4e-16`) for `ε` in `{0, 10⁻³, 0.3}`.
- Finite grids, by exact enumeration (two positions, two clean tokens and the mask, a prediction that reads the time and the other position): for `α(1)` in `{0, 10⁻³, 0.3}`, three schedules (log-linear, a shifted sine, and a quadratic whose conditioned schedule depends on `α(1)`), grids of 1, 4 and 64 uniform steps and one uneven grid, and all four sequences, the discrete bound under the conditioned process is at or above the exact negative log-likelihood of that grid's chain from all masks (equal for one step, where both are the same quantity). Under the log-linear schedule both are the same for every `ε` (relative `1e-12`). Without the prior term, the sum of the diffusion terms under the unconditioned process falls below the likelihood (`ε = 0.3`, 64 steps, `x_0 = (0, 1)`: `1.131` nats against `1.458`; the conditioned bound is `1.490`).
- The continuous limit: the grids' conditioned bounds converge to the continuous integral (Simpson's rule on 4096 intervals, which agrees with 2048 at relative `1e-10`) at first order: the error falls by a factor of 1.85 to 2.02 per doubling of the steps from 16 to 64, and is 0.04% to 1.23% of the bound at 64 steps.
- The estimator: its draws, replayed with the same generator calls and the conditioned masks built from the definition, equal the integrand at relative `1e-12` (`α(1) = 0.3`, three schedules). For a prediction whose draws have a finite second moment, the estimate (`K = 128`, 32768 sequences of two tokens, `R = 4`) is within a Chebyshev tolerance (failure probability `10⁻³`, from the second moment computed by quadrature) of the continuous integral for `α(1)` in `{10⁻³, 0.3}` and the three schedules: errors of `9.7e-5` to `2.0e-4` nats per token, against tolerances of `7.3e-3` to `8.8e-3`. A schedule with a plateau at `α = 1` on `[0, 0.25]` gives finite values, and its estimate is within its tolerance of the exact `log 2 / 2` (error `1.9e-4`, tolerance `1.7e-2`).
- `α(1) = 0` is unchanged: the per-replicate, per-sequence values and the generator's next draw recorded before the change, for three float64 cases (the log-linear schedule with padding and context, a sine schedule, a cut-off), are reproduced bit for bit. A time-conditioned DDiT and a BD3-LM block estimate were also reproduced bit for bit, against values from before the change computed on the same machine (not part of the tests).
- The log-linear schedule: for a time-conditioned DDiT (it reads `t`, not the total noise), the estimate with `ε` in `{10⁻³, 0.3}` equalled the estimate after swapping in `ε = 0` bit for bit on the draws made (four seeds each); this is observed, not guaranteed by the arithmetic. A positive `α(1) = 10⁻¹²` (the conditioned route) and `α(1) = 0` (the `corrupt` route) agree within float32 rounding. With `α(1) = 0.2`, one block of the block-diffusion estimate equals the whole-sequence estimate bit for bit.
- Edge cases: a draw whose prediction gives a masked target probability 0, with a positive weight, makes the estimate `inf`, not NaN (also in the JSON record); probability on the mask token gives a larger value at every draw; `α(1) = 1 − 10⁻⁶` and `1 − 10⁻¹²` (log-linear) give finite values equal to those of `ε = 0` at relative `1e-6`; `α(1) = 1`, a negative `α(1)` and a process that is not `MaskedDiffusion` are refused, without drawing a random number; SEDD stays refused for its parameterization; a network that reads the total noise and predicts `log_probs` is accepted and given the drawn times.

### The discrete-time likelihood bound

The bound of the chain of `InterpolatingAncestralSampler` ([Likelihood bound](concepts/evaluation/likelihood-bound.md#the-discrete-time-bound-of-a-samplers-chain), [section 5.5](discrete-diffusion.md#55-the-bound-of-a-samplers-chain) of discrete-diffusion.md) is tested in `tests/evaluation/test_discrete_time_likelihood.py`, on the CPU, with a float64 stand-in predictor (two positions, three clean tokens, a prediction that reads the time, the other position and its own token, and does not concentrate on `x_t` as `t → 0`) and small randomly initialised DDiTs. The references are written from the definitions in float64 Python arithmetic, independently of the library's functions. Nothing was compared with published weights or published numbers.

- Exact enumeration: for uniform and absorbing diffusion with `ε` in `{0, 0.25}`, grids of 1, 4 and 16 uniform steps and one uneven grid, and all nine sequences, the chain's negative log-likelihood (the forward recursion over the joint states, from the prior) is at or below the bound computed term by term from its definition (equal at one step under absorbing diffusion, where both are the same quantity). For `x_0 = (0, 1)`, uniform `ε = 0`: likelihood `1.899713` and bound `2.079011` at `T = 1`; uniform `ε = 0.25` at `T = 64`: `2.038646` and `5.913043` (prior term `0.117783`); absorbing at `T = 16`: `1.996779` and `2.021139`, the same for `ε = 0` and `0.25`. Under uniform diffusion the diffusion term grows with `T` (`1.030`, `2.481`, `4.004` at `T = 4, 16, 64` for `ε = 0`) while the likelihood stays near 2.
- The prompt-conditioned chain (absorbing diffusion with a target mask): for `ε` in `{0, 0.25}`, the four grids, all nine sequences and either position as context, the bound is at or above the target's negative log-likelihood under the chain with the context fixed as its prompt, enumerated from the definitions (equal at one step), and the estimator's step KLs over every state of the target give that bound at relative `1e-11`. For `x_0 = (2, 1)` with position 1 as context and 4 steps (`ε = 0.25`): likelihood `1.655213`, bound `1.702710`, estimate `1.707492` from 8192 rows and 4 replicates, within a Chebyshev tolerance of `0.128` (standard error `0.004`).
- The library's pieces: at every state of positive probability and every step, the estimator's per-draw step KL (its schedule table, the prediction at the grid time, `step_kl`) equals the definition's KL over the joint states at relative `1e-11`, the variational process's change probability equals the definition's, and the prior term equals the definition's at relative `1e-13`.
- The estimator: its draws, replayed with the same generator calls and computed from the definitions, equal its per-replicate, per-sequence diffusion and reconstruction values at relative `1e-11` (both families, both `ε`, grids of 1, 4, 16 steps and the uneven grid, 0 to 3 strata), and the generator ends in the same state. With 2048 rows, 10 replicates and 3 strata over 15 steps, the estimate is within a Chebyshev tolerance (failure probability `10⁻³`, from the exact variance by enumeration) of the exact bound: differences of `−0.012` to `−0.008` nats per sequence against tolerances of `0.19` to `0.24` (standard errors of the mean `0.006` to `0.008`). With one step and absorbing diffusion every replicate equals the likelihood.
- The sampler: the real sampler's transition at each step, recorded during `sample`, equals the chain of the definitions at absolute `1e-14`, its five schedule values equal the estimator's bit for bit, the network read the grid times in order, and the estimator's step KL equals the KL to the recorded transition at relative `1e-10` (uneven grid, both families, both `ε`). For a float32 DDiT (absorbing and uniform), the sampler's float32 transition and the estimator's float64 transition agree within `1e-6` in probability.
- Near-zero and extreme KLs: for a prediction putting `1 − g` on `x_0` (`g` from 0 to `10⁻⁴`), the step KL agrees with a 60-digit decimal reference within `1e-13` (at most `4.4e-14` observed), is never negative, and is exactly 0 for `g = 0`. With log-probabilities of `−1000`, `−1e30` and `−3.4e38` (float32 and float64, `x_0` the likely or the unlikely token), `ε` in `{0, 1 − 10⁻⁶}` and steps from 1 to `1 − 2⁻²³`, of `2⁻²⁴` near 0.5, near `2⁻²⁰` and from `10⁻³⁰` to 0, the raw per-position values agree with a 120-digit reference within `1e-13` (relative above 1) and none is below `−1e-13`; a wider exploration outside the tests (3 and 50 states, 1728 cases) found residuals of at most `3.6e-15` in magnitude and errors of at most `4.7e-15`. Over the step KLs of an enumeration of both families with a sharply concentrated prediction, no raw value is below `−10⁻¹⁴`. The tolerance `10⁻¹⁰` is set from these measurements, not proven to bound the rounding. A value inside it is set to 0; a value of `−10⁻⁹` raises as a numerical failure.
- Relations: for absorbing diffusion the exact discrete bound approaches the continuous-time bound that `MaskedLikelihoodBound` estimates (Simpson's rule) to first order: the difference halves with each doubling of `T` from 16 to 64 and is below 1% of the bound at 64 steps (`x_0 = (0, 1)`: `2.0306` against `2.0339`, below it; `x_0 = (2, 2)`: `2.1898` against `2.1687`, above it). `D3PMObjective`'s `nll_bound` (65,536 rows, `λ = 0`) agrees with the exact bound within a Chebyshev tolerance (failure probability `10⁻³`) for uniform `ε = 0` (`T = 4`), uniform `ε = 0.25` (`T = 16`) and absorbing `ε = 0` (`T = 4, 16`): differences of `−0.010` to `−0.002` against tolerances of `0.20` to `0.75` nats per sequence (standard errors `0.006` to `0.024`).
- The continuous-time bound of uniform diffusion with a derived score: for the stand-in (`ε = 0.25`, `x_0 = (0, 1)`) the diffusion integral over `[t_min, 1]` grows by `5.005` per factor of 100 in `t_min` from `10⁻⁴` to `10⁻⁸`, equal to `C ln 100` with `C = 1.0868` read from the prediction (relative `1e-3`); the same prediction mixed with the point mass on `x_t` with weight `1 − t` converges (`2.02164` and `2.02165` at `10⁻⁶` and `10⁻⁸`). Quadrature: 48-point Gauss–Legendre per decade of `log t`.
- Edge cases: a prediction with probability 0 on a required token gives `inf` (not NaN) through the task, a NaN standard error, and `"inf"` and `"nan"` in the JSON record; a prediction that is 0 on the shown token at unmasked positions (not read) leaves the values bit for bit unchanged; a network reading the total noise is accepted; the training mode is restored.
- Refusals, each before any random number is drawn and without calling the model: `AnalyticScoreSampler`, `MaskedAncestralSampler`, a subclass of `InterpolatingAncestralSampler`, another process, a representation, a score parameterization, a schedule class that overrides `alpha`, a masked parameterization without the zero mask probability, an objective that requires an attention structure, a prior that is not all masks, context under uniform diffusion, strata out of range or of the wrong type, no replicate, a row of context only, the mask token and a token outside the vocabulary.
- The task: its record holds the estimand, the sampler's class and configuration, the chain's times, `num_steps` and the counts; the runner records no sampler of its own; the metrics' terms sum to the estimate; sequences of different lengths are scored per length without padding and equal the estimator on each group; the same generator state gives the same JSON record; `evaluate` refuses a sampler for the task.

The 124 tests take about 10 seconds on one CPU process with four threads (about 19 seconds with the import and collection).

Not verified: GPUs and other devices; the bound of the float32 implementation's distribution (the target is the exact transition); published numbers (no D3PM or uniform-diffusion weights were evaluated); trained models of realistic size.

### The held-out batch-one loss

The task `HeldOutBatchOneLoss` ([Evaluation](concepts/evaluation/index.md#the-held-out-batch-one-loss)) is tested in `tests/evaluation/test_held_out_loss.py`, on the CPU, with small randomly initialised DDiTs and stand-in objectives registered in the test. It computes no new mathematics; the tests establish its definition, its arithmetic and its contract, not the meaning of any objective's number.

- The two means: with scored tokens `n = (1, 9)` and losses `v = (10, 0)`, the token-weighted mean is exactly 1 and the sequence mean exactly 5 (with four context positions, `10/6` and 5); for MDLM with the time fixed at 1 under the linear schedule (every target masked, weight 1), with lengths 3, 9, 5 and 12 and context positions, the two metrics equal `Σ S_i / Σ n_i` and the mean of `S_i / n_i` computed from the model's predictions, at relative `1e-6` (the objective computes in float32), for both normalisations of the objective, and the two values differ.
- The definition: every per-replicate value equals a call of the model on the sequence alone, in evaluation mode, with a generator seeded by the seed the task draws in example order, bit for bit (MDLM with random times and dropout 0.1, context positions as labels of `-100`); no padding and no attention mask reach the objective.
- Time at a batch of one (4000 draws each, tolerances of 5 standard errors): uniform samplers span `[eps, 1]` with mean `(1 + eps)/2`, the shared-offset and ordered-strata samplers give the same draws bit for bit; the logit-normal sampler keeps its mean and standard deviation in logit space; the clipped sampler stays in its range and `(1, 1)` gives 1 while advancing the generator; the discrete sampler stays on its grid with equal frequencies. Through the task, MDLM asks for one time per call and block diffusion for one per block.
- Replicates: replicate `r` of every example is the same bit for bit in runs with 1, 2 and 4 replicates from the same generator state.
- Normal values: for 10,000 seeded random samples of 2 to 8 values between about `1e-30` and `1e30`, the mean and the standard error equal the straightforward formulas bit for bit (the power-of-two scaling is only a fallback). A sum whose partial sums overflow but whose residual is small (`[1e308, 1e308, -1e308, -1e308, 1e-20]`, on which `math.fsum` itself raises) keeps the residual: the mean is `1e-20 / 5`.
- Large values: losses of `1.5e308` (whose sum overflows) give means of exactly `1.5e308` and no non-finite count; replicates of both signs around `1e200` (whose squared deviations overflow) give the standard error of an exact reference (`statistics.stdev` on rescaled values) at relative `1e-12`.
- Order and batch size: with losses from `-1e16` to `1e16` chosen so that per-batch partial sums would differ, metrics and per-example values are equal bit for bit for `batch_size` 1, 2, 3 and all examples; reversing the order changes the data hash and the values, which equal those computed from the reversed order's seeds; duplicates are separate examples; the same generator state repeats the whole record, and a used generator does not.
- Refusals and failures: a sequence with no scored token, an empty sequence, masks of another length or number, and a non-positive `num_replicates` are refused when the task is built; context for score entropy on uniform diffusion, a length that is not a whole number of blocks, a network that takes only one length, and the mask token propagate their components' errors, with every module's mode restored; a model without an objective is refused before the generator draws. An infinite or NaN loss is reported (means `inf` or NaN, standard errors NaN, counted in `non_finite_losses`, written as strings in JSON); one replicate gives NaN standard errors.
- Modes: modules in mixed modes return to their modes after a run and after an exception; the objective sees every module in evaluation mode and gradients disabled.
- Objectives written outside the library: the `SetDiffusionObjective` of `examples/set_diffusion.py` runs unchanged, and a value equals the model called alone; the guide's capped objective runs in the guide's executed example. A deliberately batch-coupled objective gives its batch-one values (sequence mean 2), not its two-row loss (3).

Not verified: GPUs and other devices, dtypes other than float32 and float64, large models, ELF and Gaussian models through the task, and any relation between this number and a published one.

### Block diffusion against other methods

How the block size relates to the other methods (tests in `tests/objectives/test_block_diffusion.py`, on the CPU, with the network in eval mode and a dropout of 0):

- `L' = L` (one block): there is no clean context, and the loss equals `MDLMObjective`'s with the same time distribution and generator, bit for bit in float32 and float64, with and without padding and context positions. The times drawn, the corruption and the network's output on the noisy half are the same, and the weight is applied in the same arithmetic. This needs a deterministic forward pass (eval mode, or a dropout of 0): in training mode with dropout the two objectives call the network on inputs of different lengths (`2L` and `L`), draw different dropout masks and give different losses.
- `L' = 1` at `t = 1` (`ClippedUniformTimeSampler(1.0, 1.0)`) under the preset's linear schedule `α_t = 1 − t` (`LogLinearInterpolatingSchedule(eps=0.0)`: `α_1 = 0`, so every eligible token is masked, and the weight at `t = 1` is 1; another schedule need not give either): the loss is the autoregressive negative log-likelihood of eq. 21 (Suppl. B.4) per scored token, the mean over the scored positions of `-log p(x^i | m, x^{<i})`, equal to a position-by-position reference within float32 rounding (relative 1e-6; at most 1.3e-7 measured), also with padding and context positions, since the reference's matrices have other shapes. With times below 1 it equals that only in expectation over the masks, and only under assumptions: the linear schedule `α_t = 1 − t` (a position is masked with probability `t` and weighted by `1 / t`), the SUBS parameterization (an unmasked position contributes nothing), and a prediction at a masked position that does not depend on the time (true for a network without time conditioning, as the preset's DDiT).
- Any `L'`: the prediction of a block equals that of a model call on the clean earlier blocks followed by the noisy block, within float32 rounding for the same reason (at most 2.0e-6 relative and 5.7e-6 absolute, measured over eight seeds and block sizes 2, 4 and 8, so the tests use 5e-6 relative); with float64 parameters the log-probabilities are equal bit for bit, since the network's differences fall below float32 precision before SUBS computes in float32.

### The order of the time strata

`permute_strata` of `UniformTimeSampler` and `ClippedUniformTimeSampler` ([Row order and per-row strata](concepts/data-and-training.md#row-order-and-per-row-strata)) is tested in `tests/schedules/test_time_strata_order.py` and `tests/test_registry_omitted_defaults.py`, on the CPU. The tests establish the mechanism and its contract, not the size of the effect on any training run.

- The default is unchanged: an explicit `permute_strata=False` and the default give the same times and generator state bit for bit (`B` = 2, 8, 64). The existing tests of the ordered strata (the formula, the golden tiny cases with recorded `mdlm_strata` losses, the presets' configurations) pass unchanged.
- `permute_strata=True`: the times equal `eps + (1 − eps)(k_i + u_i)/B` with `u` and then the permutation `k` drawn from the generator in that order, and the generator's next draws match (`B` = 2, 8, 33); the same holds for the clipped sampler, and with `high = 1` the clipped sampler equals the uniform one bit for bit, generator state included.
- The joint stratification is kept: before the float32 rounding each call has exactly one time in each stratum (`B` = 2, 7, 64), and the returned times of 200 calls of 16 rows each cover every stratum.
- Each row's time (8 rows, 20,000 calls, tolerances of 5 standard errors from the number of calls): with `permute_strata=True` every row's mean time is the mean of the whole range and every row takes each stratum with frequency `1/8`; without it row `i`'s mean time is the centre of stratum `i`.
- A stand-in loss of a fixed, ordered batch: eight rows of equal length that differ only in a difficulty `a_i` (`1/8, …, 1`, ascending and descending), with loss `mean_i(θ a_i t_i)` at `θ = 1` (its gradient in `θ`, computed by autograd, equals it). Over 5,000 calls, without `permute_strata` the mean matches its exact stratum-wise expectation and differs from the full-range expectation by more than 10 tolerances; with it the mean matches the full-range expectation (tolerances of 5 standard errors from the sample standard deviation). Both samplers.
- A batch of one draws no permutation: `torch.randperm` is replaced by a function that fails, and both settings give the same time and generator state as one uniform draw. Through `MDLMObjective`, a batch of one gives the same loss and generator state with and without `permute_strata`, and a batch of four gives a different loss and generator state.
- Configurations: `permute_strata=False` is not written, so the configurations of the default samplers are the same dicts as before; `permute_strata=True` is written and read back, also nested in `MDLMObjective` and `BlockDiffusionObjective` and through `save_pretrained` and `from_pretrained`; a configuration without the argument reads as `False`; a value that is not a `bool`, `permute_strata=True` without `independent_strata`, and the registry's checks of the omitted-default list are refused. Guards: the default of `permute_strata` is pinned to `False` on both samplers, and a configuration without the argument draws the same times and leaves the generator in the same state as an explicit `permute_strata=False`, equal to the batch-order formula (B = 2 and 8), since a changed default would silently change the meaning of every configuration that omits it.

Checked once outside the tests, against the code before the option was added (not part of the test suite): for both samplers in every mode, batch sizes 1, 2, 7, 8, 64 and 1024, with an explicit generator and with the global one, three consecutive calls and the next draws were the same bit for bit; so were the configuration hashes of `mdlm_config()`, `bd3lm_config()` and `bd3lm_config` with a clipped sampler, and the losses and next draws of small MDLM and BD3-LM models.

Not verified: the size of the bias in real training, GPUs and other devices (the bypass for a batch of one does not depend on what `torch.randperm(1)` does to a device generator), and whether the publishers' training loaders shuffle.

## Training, fine-tuning and integrations

Behavioural tests on small random models, in CI without downloads: training with the Lightning module (loss decrease, bitwise reproducibility from a seed, per-step seeds, bfloat16 steps), DDP on the CPU (two processes, gloo: identical gradients and weights), `Trainer` without a subclass, bitwise resumption from a checkpoint with gradient accumulation and dropout, EMA, LoRA through PEFT (adapter save and reload bit for bit, `merge_and_unload`), `device_map` offloading to CPU and disk (bit for bit), torchao int8 loading, and the Diffusers and lm-evaluation-harness bridges (with Diffusers 0.43.0 and lm-eval 0.4.13, on the CPU).

At the lower bounds (torch 2.7.0+cpu, transformers 5.18.0), the training, PEFT, offloading and quantized-layer tests (162 tests) and the 47 bridge tests were run by hand.

By hand on one GPU, not in CI:

- bitsandbytes on a small random-weight MDLM: float32 loss 6.0953, 8-bit 6.0977, 4-bit (nf4, bfloat16 compute) 6.0924, and finite gradients through a LoRA over the 4-bit layers (`experiments/bitsandbytes_check.py`; [record](https://github.com/nishide-dev/dlmkit/blob/v0.1.2/docs/results/bitsandbytes-check.json)).
- One 4-bit LoRA training step (forward, backward, AdamW) on each Instruct port: LLaDA-8B-Instruct (loss 14.2448, peak GPU memory 6.45 GiB) and Dream-v0-Instruct-7B (loss 12.7133, 6.31 GiB), all gradients finite.
- The effect of computing ELF's projection and head in bfloat16 on the tokens chosen by the unembedding (`experiments/elf_bf16_unembedding.py`; [record](https://github.com/nishide-dev/dlmkit/blob/v0.1.2/docs/results/elf-bf16-unembedding.json); summary in [Dtypes](concepts/rules.md#dtypes)).

### ELF's projections and heads in bfloat16

The effect that computing ELF's projections and heads in bf16 with bf16 parameters has on the tokens the unembedding selects was measured on the decoding path (`decode=True` at time 0; the clean `x_0`, and inputs shaped like the objective's decoding rows) (`experiments/elf_bf16_unembedding.py`; the record is [the file as of v0.1.2](https://github.com/nishide-dev/dlmkit/blob/v0.1.2/docs/results/elf-bf16-unembedding.json)). The share of positions where each model chose the same token as the float32 model:

| Model | ELF-B (published weights, 4 sentences, 115 positions) | Small random ELF (256 positions) |
|---|---|---|
| All bf16 (DLMKit's computation) | 99.1% (both inputs) | 98.4% (both inputs) |
| bf16 with only the projection, the prefix positions and the heads kept in float32 (the reference computation) | 98.3% and 97.4% | 98.8% and 99.2% |

Within this measurement, computing the projections and heads in bf16 showed no difference beyond the 1–3% disagreement caused by bf16 itself.

### The Diffusers bridge

The tests (`tests/extras/diffusers/`, small random models on the CPU, nothing downloaded) check:

- that one class of scheduler written in the test as a researcher would write it (ancestral sampling that draws from the top-k) gives, under the generic loop, bit for bit the same tokens as the paired sampler that owns its loop, and that the same object, wrapped, gives the same tokens in an unmodified `LLaDA2Pipeline` (three seeds);
- that it runs with several blocks and prompts without leaving masks;
- that the built-in step forms (masked ancestral sampling with MDLM and LLaDA, confidence unmasking, `LLaDASampler` at temperature 0.5) give the same tokens as their samplers under the same conditions;
- that no run changes the state of the global generator, and that disturbing it gives the same result (random numbers come only from the generator passed in);
- that the rejections of [the Diffusers bridge](concepts/integrations.md#the-diffusers-bridge-extra-diffusers) (a `model_state` that changes tokens, a `model_state` that adds other inputs, a `step` that changes prompt or revealed tokens, each non-default pipeline option, stopping at EOS, a step form that does not take the number of steps, a DDIM with the corrector set) are rejected, and that the pipeline's default options pass.

### The lm-evaluation-harness exit

**Tests** (`tests/extras/lm-eval/`). A small random LLaDA and a word-level tokenizer built in the test are used. The harness runs two tasks defined in the test (JSON Lines written to `tmp_path` and read with the harness's `json` loader; generation and multiple choice) without network access. The tests check the content of the record, and that each method agrees with the result of passing the same requests directly to the sampler or the bound function it uses, with a generator of the same seed (left-padded batches, empty contexts, trailing whitespace in the context, splitting with a small BPE tokenizer that merges across the boundary, truncation, the rejections including the cache, and not using the global generator).

## Validation by use

Each comparison below had its target, its tolerance or band and its criterion written down and committed before its main runs; for the QLoRA comparison, this was after an exploratory timing and reload probe, which informed the step count and the zero tolerance of the reload check. The bands and verdicts were not changed after the results. Notes added after registration are marked as such. Every run used one GPU locally, not CI, and one training seed per configuration unless stated. The runs used code from before the renames of 0.1.2 (all or part of them) and have not been repeated since.

### MDLM on text8, both training paths

The configuration is the text8 MDLM validation configuration of the earlier internal implementation described in [Agreement with recorded reference outputs](#agreement-with-recorded-reference-outputs) (a 38.9M-parameter Transformer, 8,000 steps, EMA 0.999, `bf16-mixed`). With that same configuration, the model was trained from scratch on one NVIDIA RTX 6000 Ada Generation GPU, through `DiffusionLanguageModule` and through `Trainer` with `EMATrainerCallback`, and compared with the value recorded for the earlier runs of that configuration (1.86707). The compared value is the validation `diffusion_loss_bits` of the EMA weights, averaged over five validation seeds: the average over `t` in `[1e-3, 1]` of MDLM's integrand, which is not a NELBO (no likelihood bound is computed for this schedule).

| Run | Value | Earlier runs | Tolerance | Verdict |
|---|---|---|---|---|
| Lightning module | 1.86964 | 1.86707 | ±0.03 | Within |
| `Trainer` | 1.87227 | 1.86707 | ±0.03 | Within |

- With one seed per path, whether the differences lie within seed-to-seed variation cannot be said from these runs.
- A run resumed from a mid-epoch checkpoint reached the uninterrupted run's training and EMA weights bit for bit (deterministic algorithms). After 1,000 steps, the `bf16-true` validation value was within 0.018 of `32-true` (one seed each; the registered limit was 0.15).
- Deviation from the registered rule: the rule asks for every training loss to be finite, but per-step losses were not recorded; finiteness was checked only at the recorded values (the training loss every 50 steps and every validation).

Scripts: `experiments/validation_training/` (commands in `experiments/README.md`). Protocol and results: [validation-training.md](https://github.com/nishide-dev/dlmkit/blob/v0.1.2/docs/results/validation-training.md) at `v0.1.2`.

### Sudoku-Extreme against published numbers

A 28.6M masked diffusion model (MDLM's DDiT) was trained from scratch on 1,000 difficulty-balanced Sudoku-Extreme puzzles (40,000 steps, three seeds, `bf16-mixed`, one NVIDIA RTX 6000 Ada Generation GPU per run) and compared with the solve rates that Helbling et al. (2026) report for MDLM and for the adaptive MDLM of Kim et al. (2025). The verdict is on the mean of the three seeds over the same 1,000 test puzzles.

| Sampling | Published | Band | Seeds 0 / 1 / 2 | Mean | Verdict |
|---|---|---|---|---|---|
| Vanilla ancestral (MDLM) | 3.9 % | 1.9-5.9 % | 2.6 / 2.4 / 2.8 % | 2.60 % | Inside |
| Confidence unmasking (adaptive MDLM) | 19.1 % | 15.1-23.1 % | 15.3 / 15.0 / 14.5 % | 14.93 % | **Outside**, 0.17 points below |

- Confidence unmasking is above vanilla sampling on every seed. Seed 0 was inside its band, seeds 1 and 2 below it; the verdict is on the mean, as registered.
- The puzzles solved are almost all in the easiest rating bucket. Two candidate causes have a measurable size, and neither can be decided from what the source publishes: how the test subset is composed (reweighting the per-bucket rates to the composition of the whole test split, a calculation made after the results and not used for the verdict, gives 16.85 %) and the training length (validation solves were still rising at the last checkpoints).
- Noted after registration: the band's justification assumed that the three seeds' evaluations are independent, which they are not (they share the same 1,000 puzzles), so its "below 1 % chance of falling outside" is not shown for this evaluation. The seed 1 training took 69.7 minutes, over the one-hour limit per run (seeds 0 and 2 were within it).

Scripts: `experiments/sudoku_validation/`. Protocol and results: [sudoku-validation.md](https://github.com/nishide-dev/dlmkit/blob/v0.1.2/docs/results/sudoku-validation.md) at `v0.1.2`.

### QLoRA fine-tuning of LLaDA-8B-Instruct

A 4-bit NF4 base with LoRA of rank 16 on the seven linear layers was trained for 2,984 steps on 4 x 4 Sudoku training pairs whose puzzle strings exclude every test puzzle (50 minutes on one NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition GPU, one training seed). It was evaluated on the 256 test puzzles of the d1 convention, with the recorded zero-shot settings, on the same hardware.

| Model | Cell accuracy | Puzzles fully solved |
|---|---|---|
| Zero-shot, 4-bit base | 7.42 % | 0 of 256 |
| Fine-tuned (4-bit base and adapter) | 93.26 % | 217 of 256 |

- The registered criterion, an increase larger than three paired standard errors (4.27 points), was met.
- The adapter saved and loaded back in another process into a freshly loaded quantised base reproduced the logits bit for bit and every generated token (all four checkpoints in the selection run, and the selected one in the test run). All 2,984 recorded training losses were finite.
- **What it shows.** A 4 x 4 Sudoku has only 288 solution boards; the training examples hold all of them, and every test puzzle's board occurs as a training solution. Success on this task may reflect memorising recurring solution boards rather than solving Sudoku in general: the result shows that the fine-tuning path works at real size (4-bit base, LoRA training, adapter save and reload, evaluation), not reasoning ability.
- Noted after registration: the LoRA initialisation was not seeded in the recorded runs, so the adapter's initial values cannot be reproduced from the recorded seed (the script now seeds it); the runs after the timing probe used Python 3.12.7 instead of the registered 3.11.17, with the same torch, transformers, bitsandbytes, peft and CUDA versions.

Scripts: `experiments/llada_qlora/`. Protocol and results: [llada-qlora.md](https://github.com/nishide-dev/dlmkit/blob/v0.1.2/docs/results/llada-qlora.md) at `v0.1.2`.

### The prompted tasks against d1

- **Scoring.** DLMKit's 4 x 4 Sudoku and Countdown scorers, applied to the LLaDA-8B-Instruct generations that d1 (Zhao et al., 2025) published (256 per task and length), give the six aggregate scores of d1's Table 1 after rounding to one decimal: Sudoku 11.7 / 6.7 / 5.5 and Countdown 20.7 / 19.5 / 16.0 at lengths 128 / 256 / 512. This is agreement of the aggregates only; whether DLMKit judges each answer as d1's scorer does was not compared. The Countdown checker's safety bounds, added later, change none of the verdicts on the 768 published Countdown answers.
- **Generation.** The LLaDA-8B-Instruct port with `LLaDASampler` in d1's settings (half as many steps as positions, blocks of 32, temperature 0, d1's 256 problems; bfloat16 on one RTX 6000 Ada GPU) falls within the margin of ±3.0 points fixed before the runs:

| Task | Length 128 | Length 256 | Length 512 |
|---|---|---|---|
| 4 x 4 Sudoku, DLMKit (d1) | 10.45 % (11.7) | 6.49 % (6.7) | 6.15 % (5.5) |
| Countdown, DLMKit (d1) | 21.09 % (20.7) | 21.09 % (19.5) | Not run (16.0) |

Falling within the margin does not show that there is no difference: the settings differ from d1's (attention to padding, the precision of the confidence softmax, the batch size), each value is from one run on 256 problems, and the tokens were not compared with d1's.

Script: `experiments/model_comparison.py`. Criteria and results, including the runs below: [model-comparison.md](https://github.com/nishide-dev/dlmkit/blob/v0.1.2/docs/results/model-comparison.md) at `v0.1.2`.

### Other recorded runs

These record values under fixed settings and are not compared with published values.

- HumanEval single-line infilling with the reference line's length given (207 of the 1,033 examples, 32 steps, temperature 0): exact match 0.6812 for both LLaDA-8B-Instruct and Dream-v0-Instruct-7B (the results differ on 26 examples). This is not the pass rate that papers report.
- LLaDA-8B-Instruct on 4 x 4 Sudoku at length 128 with 16, 32 and 64 steps: cell accuracy 10.55 %, 10.84 % and 10.45 %.
- Unconditional samples of length 1,024 from each preset's default sampler, scored by GPT-2 Large (generative perplexity, unigram entropy in nats): mdlm-owt 109.02 and 5.611 (128 samples), sedd-small 61.21 and 5.437 (32), sedd-noeos-owt 65.23 and 5.441 (32), ELF-B 25.51 and 5.133 (64). One seed and few samples: not precise enough to compare the models.

## Limits

- One training seed per configuration in each validation by use (three for Sudoku-Extreme, evaluated on shared test puzzles); one GPU model per comparison.
- The comparisons that need published weights or a GPU run locally, not in CI.

## Not verified

**Ports of published models**

- The pinned GPT-2 Large scorer check has not been re-run since the renames of 0.1.2 (the ports against the publishers and the published-weight goldens were re-run for 0.1.4, above); the CI tests run on the current code.
- `load_published` reading from the Hub (through the local Hub cache at the pinned revision) was tried for LLaDA-8B-Instruct and Dream-v0-Instruct-7B only; the other names were checked through local copies read with `from_pretrained(directory, preset=...)`, or not at all (below).
- Other GPU types, other torch releases, inputs longer than 4096 tokens, agreement under the torch release the publishers specify, generation on the CPU, and generation option combinations other than those recorded (for example LLaDA's random remasking with blocks, or guidance with a positive temperature); the behaviour of the exact attention kernel option under concurrent use.
- DiffuCoder-7B-Base and DiffuCoder-7B-Instruct (weights not downloaded). They are known checkpoints of `load_published`, pinned and read with the same port, but not output-validated (`KnownCheckpoint.validated` is false, so their `checkpoint_origin.verified` is false).
- The 4-bit LoRA training step on LLaDA-8B-Base, LLaDA 1.5, Dream-v0-Base-7B and DiffuCoder-7B-cpGRPO (nor on DiffuCoder-7B-Base and -Instruct); real-size LoRA training on Dream (only one step was checked) and on the ports other than LLaDA-8B-Instruct.
- Nemotron-Labs-Diffusion: the comparison in bfloat16 on a GPU (there is no reference); the 3B and 14B models and the three Base models (known checkpoints, not output-validated); inputs longer than 16384 positions, padded inputs, other GPU types and other torch releases; the publisher's generation routine, which is not reproduced.
- The time cut-off of Dream's training loss, which its paper does not state (`dream_config` uses LLaDA's `1e-3`).
- LLaDA, Dream and DiffuCoder under a structured attention mask or explicit position ids (block diffusion, set diffusion): the published weights were not trained with structured masks or explicit position ids. Their behaviour and output quality under these inputs have not been validated; training may be needed for a particular use. No such training has been run or validated. What is tested is the mechanism, on small randomly initialised networks on the CPU ([Attention structure, position ids and a time per position](concepts/attention-structure.md)), not the quality of the published weights under a structure. Whether a structure that allows every key gives bit for bit the output without one on CUDA is not tested either.
- BD3-LMs: the items listed at the end of their sections above, including the fine-tuning at the paper's length (only a one-hour trend run was made).
- SEDD medium has no recorded goldens (its weights were not available when the goldens were made).

**Training and integrations**

- Multi-GPU training, Lightning's FSDP and DeepSpeed, `push_to_hub`; bitsandbytes in CI.
- `EMATrainerCallback` under distributed, sharded or multi-GPU training; resuming a `Trainer` run with `EMATrainerCallback` (refused by design); non-deterministic training reproducing the same weights.
- The Diffusers bridge and the lm-evaluation-harness bridge on a GPU, and Diffusers and lm-eval releases other than 0.43.0 and 0.4.13.

**Evaluation and data**

- The likelihood bound with `α(1) > 0` against published numbers (for example the MDLM paper's perplexity bounds): it was checked by exact enumeration and on small randomly initialised networks only.
- The discrete-time likelihood bound against published numbers (for example D3PM's text8 bounds), and for trained models: it was checked by exact enumeration and on small randomly initialised networks only.
- Whether the packing rules are the ones the published weights were trained with.
- d1 comparison: Countdown at length 512; Dream-v0-Instruct-7B on the prompted Sudoku and Countdown tasks; the MDLM step and precision sweep; per-answer agreement with d1's scorer.

**Validation by use**

- Other training seeds for all three validations; longer training; other GPU types.
- text8: the value on the test split; NELBO values; the licence of the Hub copy of text8 that was read (only its byte-for-byte identity with the original file was checked).
- Sudoku-Extreme: what the source's baselines used for training settings, network shape (including time conditioning), evaluation settings, the confidence rule and the test subset; the effect of the different augmentation random numbers; the effect of Gumbel noise in confidence unmasking and of revealing the argmax token instead of a drawn one; the weights without the moving average at the first checkpoints.
- QLoRA: Sudoku boards not seen in training (there are none in the test set); other tasks and instruction formats; the adapter on an unquantised bfloat16 base; training with `normalization="token"`; whether the fine-tuned model still writes d1-style reasoning; whether the test evaluation gives the same values from run to run on that hardware (the reload check, which compared logits and tokens across processes, was done); how much of the loss came from the padding positions and how much from the answer, and why one checkpoint's validation loss was two orders of magnitude larger than the others'.
