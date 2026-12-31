# UDLM and Duo

This page covers the models `UDLM` and `DUO`, their methods and samplers, and the published checkpoints: the repositories, what the presets fix and where each value comes from, the tokenizers, and what has not been checked. It is for anyone who loads these checkpoints or trains a model of the same kind.

Status: implemented (since 0.3.0). The checkpoints are read as they are into the publisher-named classes `UDLM` and `DUO` ([The model](#the-model)). Unless they name the current classes, the comparisons below were made with the `DiffusionLanguageModel` of 0.3.0 (its presets `udlm_config` and `duo_config`; "the converted models" on this page), into which `convert_checkpoint` of 0.3.0 renamed the same tensors; `UDLM` and `DUO` were compared with those converted models on the published files, on the CPU in float32 ([the runs](../validation/published-ports.md#the-publisher-named-sedd-udlm-duo-and-elf-models-on-the-published-files)). After 0.5.0 `UDLM` on `udlm-lm1b` and `DUO` on `duo` and `duo-distilled` were compared with the publishers' networks on fixed inputs, on the CPU in float32, by a rule registered before the run, and passed ([Agreement with the publishers' code](#agreement-with-the-publishers-code)); the three have the status validated on that basis ([the evidence, with what it does not cover](../validation/published-ports.md#evidence-udlm-and-duo)); they were not compared with the publishers' numbers. The converted `duo` and `udlm-lm1b` networks were compared with the publishers' networks on the CPU in float32, with flash-attn's GPU kernels replaced by PyTorch computations, and the presets' sampler was compared with the publishers' sampling loops on a stand-in network ([Agreement with the publishers' code](#agreement-with-the-publishers-code)). Numbers published for Duo have been compared with DLMKit's by two rules, each registered before its run. The `duo` checkpoint's likelihood bound on OpenWebText against Duo's Table 1 (25.2) is **consistent** under its rule, with `P` = 25.239 and `d` = +0.153% within the registered band of 1.238% (["OpenWebText likelihood bound of Duo"](../concepts/evaluation/benchmarks.md#openwebtext-likelihood-bound-of-duo)). Ancestral sampling with 128 steps against Duo's Table 5 (Gen PPL 80.02, entropy 5.55): the entropy is **consistent** under its rule: the main run's estimate (the publisher's precision path) is 5.5482, with `d` = -0.033% within the registered band of 0.5%, and the independently sampled float32 run also fell within the band (5.5365, `d` = -0.243%); the qualifications are on the benchmarks page. The generative perplexity has **no verdict**, because its relative standard error (1.511%) missed the registered gate of 1.5%; its estimate was 79.70 (["Unconditional generation of Duo with 128 steps"](../concepts/evaluation/benchmarks.md#unconditional-generation-of-duo-with-128-steps)). Each is one run per precision with one seed; neither shows that the Hub file is the paper's checkpoint. One number published for UDLM has been compared by a rule registered before its run: the `udlm-lm1b` checkpoint's likelihood bound on the LM1B test split, in the padded convention of UDLM's evaluation script, against UDLM's Table 1 (≤31.28) is **consistent** under its rule, with `P` = 31.373 and `d` = +0.299% within the registered band of 1.087% (one run with one seed; ["LM1B likelihood bound of UDLM"](../concepts/evaluation/benchmarks.md#lm1b-likelihood-bound-of-udlm), where the unverified points are listed: which rows produced the published value, and whether the Hub file is the paper's checkpoint). Nothing here says that DLMKit reproduces the papers' other results. Apart from that comparison of the networks with the current classes, made after 0.5.0, the results on published weights on this page, among them the published numbers and the sampling, are from the code of 0.4.0 or earlier and are not repeated yet for 0.5.0 ([what this means](../validation/published-ports.md#the-known-checkpoints-status-and-evidence)).

What was run on the published files: the three files were downloaded at the pinned revisions, and on the CPU each was checked for its size and SHA-256, converted into the models of 0.3.0, and run forward once (finite log-probabilities that sum to one). That test compares no output; the comparison with the publishers' networks was run separately ([below](#agreement-with-the-publishers-code)). Other tests read the same files, with the `config.json` beside each, into the `UDLM` and `DUO` classes and compare them with the converted models ([the runs](../validation/published-ports.md#the-publisher-named-sedd-udlm-duo-and-elf-models-on-the-published-files)). All are marked `published_files` and are skipped unless `DLMKIT_PUBLISHED_FILES` names a directory that holds the files in the Hugging Face cache layout (`model.safetensors` and `config.json` in `pretrained/models--<owner>--<name>/snapshots/<revision>/`); with it set, a missing file fails:

```bash
DLMKIT_PUBLISHED_FILES=<directory> uv run pytest -m published_files
```

The two methods are UDLM (Schiff et al., "Simple Guidance Mechanisms for Discrete Diffusion Models", arXiv:2412.10193) and Duo (Sahoo et al., "The Diffusion Duality", arXiv:2506.10892). Both use uniform diffusion and read the network's output with the plug-in reverse step (["The plug-in reading of UDLM and Duo"](../discrete-diffusion.md#37-the-plug-in-reading-of-udlm-and-duo)).

## The model

`UDLM` reads files in the layout of `kuleshov-group/udlm-lm1b`, and `DUO` those of `s-sahoo/duo` and `s-sahoo/duo-distilled`, which have the same fields and layout and differ in the weights. Both follow the rules of [the DDiT classes](mdlm-and-sedd.md#the-shared-configuration-and-loading-rules), [the length bound](mdlm-and-sedd.md#the-length-bound) included.

- **The configuration.** For UDLM, `time_conditioning` must be `True`, `cfg` `False` and `cfg_num_classes` `-1`: a network trained for classifier-free guidance has a label embedding, which the class does not have. For Duo, `causal` must be `False`, and `var_min` is kept and not read. Duo's file has no `time_conditioning` field; the network always reads the time, and giving the field is refused.
- **The publishers' code.** The files' `auto_map` names it. After `import dlmkit.models`, `AutoConfig` and `AutoModel` use the classes here, also with `trust_remote_code=True`: transformers prefers a registered class that is not its own. The classes are not registered with `AutoModelForMaskedLM`, which the `auto_map` also names.
- **The call.** `timestep` is required: the total noise, one value per row. The logits are the raw output of the last layer.
- **The rotary frequencies** are computed as `1 / 10000^(2j / d)` in float32.
- **A Duo file read with `BD3LM`.** After `import dlmkit.models`, `AutoConfig` and `AutoModel` give Duo's classes. `BD3LM.from_pretrained` on the same file is not refused, because `BD3LMConfig` accepts every field the file has: transformers warns that the model types differ, the resulting network does not read the time, and the two scalars of the range of training times, which the file does not hold, are reported in `missing_keys`. Use `DUO` or `AutoModel`.
- **No `generate`**: use a sampler.
- **The method.** `udlm_method(vocab_size=30522)` and `duo_method(vocab_size=50258)` for the published files: `model.config.vocab_size`. The two have the same components; the families differ in the sampler. The files hold no value of the method. Binding a network of another vocabulary raises `IncompatibleComponentsError`.
- **The sampler.** `udlm_sampler()` takes 128 steps in the model's precision and stops at `t = 1e-5`. `duo_sampler()` takes 1,024 steps in float64 and one more call at `1e-5`, from which it draws. `duo_distilled_sampler()` is the few-step setting of `duo-distilled`: 8 steps in float64 and one more call, whose most likely token is taken at every position (`"greedy"`, which has no step form). The files do not say which of the two a checkpoint needs, and neither sampler refuses the other's checkpoint.

```python
import torch

from dlmkit.methods import duo_distilled_sampler, duo_method, duo_sampler
from dlmkit.models import DUO, DUOConfig

torch.manual_seed(0)
duo = DUO(
    DUOConfig(
        vocab_size=64,
        hidden_dim=32,
        n_blocks=2,
        n_heads=4,
        cond_dim=16,
        model_length=16,
    )
)
method = duo_method(vocab_size=duo.config.vocab_size)
batch = {"input_ids": torch.randint(0, 64, (2, 16))}
loss = method.loss(duo, batch, generator=torch.Generator().manual_seed(0)).loss
assert loss.ndim == 0 and torch.isfinite(loss)

assert duo_sampler().time_grid.num_steps == 1024
output = duo_distilled_sampler().sample(
    duo,
    method=method,
    batch_size=2,
    seq_len=16,
    generator=torch.Generator().manual_seed(0),
)
assert output.nfe == 9
```

## The checkpoints

| Name | Repository | Pinned revision | Method and sampler | `model.safetensors` (bytes, SHA-256) |
|---|---|---|---|---|
| `udlm-lm1b` | `kuleshov-group/udlm-lm1b` | `00dfee2a0578719ea93739884173d4393906a8fd` | `udlm_method(vocab_size=30522)`, `udlm_sampler()` | 557,185,800, `066245589f1e513300f3b0a6dcb253fdefbf6db3058c6b1e52918dec177dc189` |
| `duo` | `s-sahoo/duo` | `ef8ad7a25a4bf9624306230913dd7ae5cb2a00bd` | `duo_method(vocab_size=50258)`, `duo_sampler()` | 678,522,728, `c9e98629579f5dc7c7fcf15cd10c66f585fd6cfa31a9ce4ac09255bc84ec9ad3` |
| `duo-distilled` | `s-sahoo/duo-distilled` | `08ee71faabfc0e2eaaa6cb1833ed3a486931ef2b` | `duo_method(vocab_size=50258)`, `duo_distilled_sampler()` | 678,522,728, `c4b66c48780483f7079e47b1a56e6245a12d83057533455f447e822ef20fe93f` |

The revisions, sizes and hashes are read from the Hub's metadata of each repository (the hash is the one the Hub records for the file). Read a repository at its revision, and give the sampler the model and the method (this example has not been run):

```python downloads
import torch
from transformers import AutoModel

import dlmkit.models  # registers DUO and UDLM with AutoModel
from dlmkit.methods import duo_method, duo_sampler

model = AutoModel.from_pretrained(
    "s-sahoo/duo", revision="ef8ad7a25a4bf9624306230913dd7ae5cb2a00bd"
)
output = duo_sampler().sample(
    model.eval(),
    method=duo_method(vocab_size=model.config.vocab_size),
    batch_size=1,
    seq_len=1024,
    generator=torch.Generator().manual_seed(0),
)
```

`duo-distilled` holds weights only: its model card does not say which distillation round or which algorithm produced them, and DLMKit does not know either. The paper reports five rounds of its distillation (Section 5.2 and its tables); which of them, if any, these weights are is not known. No result of the distilled model is compared here or planned in this form.

What the files hold, read from their safetensors headers at the pinned revisions: 131 float32 tensors each. `duo` and `duo-distilled` have the same names, shapes and dtypes. `udlm-lm1b` differs from them only in the vocabulary dimension of `backbone.vocab_embed.embedding`, `backbone.output_layer.linear.weight` and `backbone.output_layer.linear.bias` (30,522 against 50,258). All three hold the time-conditioning tensors (`backbone.sigma_map.*`, and `adaLN_modulation` in every block and in the output layer) and the rotary buffer `backbone.rotary_emb.inv_freq`.

`UDLM` and `DUO` keep these names, and all 131 tensors are loaded. The rotary buffer is compared with `1 / 10000^(2j / d)`, the expression the network computes; stored values that deviate from it are refused. The stored buffers of the three files are equal bit for bit to that expression computed in float32 on the CPU (read with a range request on each file's bytes; ["BD3-LMs"](bd3lm.md) explains why the expression matters).

## What the presets fix, and where each value comes from

The network's values are those of the checkpoints' `config.json`, which `UDLMConfig` and `DUOConfig` read; the process, the parameterization and the objective are those of `udlm_method` and `duo_method`, and the grid, the final step and the sampling precision those of `udlm_sampler` and `duo_sampler`.

The sources are marked as follows: "paper" (the arXiv versions above), "code" (the publishers' code at a pinned commit: UDLM's `kuleshov-group/discrete-diffusion-guidance` at `edb0f8c28b7caeb4ea7a06a2fee8d74ab6da1661`, Duo's `s-sahoo/duo` at `9604c0bbf4be87d2700f5165df973f4f987e7aca`, branch `ch-1`), "config" (the checkpoint's `config.json` at the pinned revision), "header" (the checkpoint's safetensors header) and "card" (the model card at the pinned revision). DLMKit's tests do not run the publishers' code.

| Value | UDLM | Duo | Source |
|---|---|---|---|
| Network | `hidden_dim=768`, `n_blocks=12`, `n_heads=12`, `cond_dim=128`, `dropout=0.1` | the same | config (`hidden_dim`, `n_blocks`, `n_heads`, `cond_dim`, `dropout`) and header |
| `vocab_size` | 30,522 | 50,258 | config and header |
| The network reads the time | yes | yes | UDLM: config. Duo: its `config.json` has no such field; the header holds the `sigma_map` tensors, the network code in the repository always applies them, and the code's algorithm configuration sets `time_conditioning: True` |
| `time_input="total_noise"` | yes | yes | code: both pass `−log α_t` to the network |
| Rotary frequencies `1 / 10000^(2j / d)` | yes | yes | code and the repositories' network code (`1 / base^(2j / d)`), and the stored buffers (above) |
| `UniformDiffusion(LogLinearInterpolatingSchedule(eps=1e-3), V)` | `V` = 30,522 | `V` = 50,258 | code: `α_t = 1 − (1 − 10⁻³) t` (UDLM's `LogLinearNoise`, Duo's `LogLinear`, which fixes `ε` itself) |
| `PlugInParameterization()` | yes | yes | paper (UDLM equation (15), Duo equation (5)) and code |
| `ScoreEntropyObjective(UniformTimeSampler(eps=1e-3, low_discrepancy=True), score_from="log_score")` | yes | yes | UDLM's loss written as score entropy (["Discrete diffusion"](../discrete-diffusion.md), section 6); the time floor and the stratified draw: code (`sampling_eps: 1e-3`, `antithetic_sampling: True`) |
| Sampling grid `LinearTimeGrid(T, t_end=1e-5)` | `T` = 128 | `T` = 1,024 | `t_end`: code (`linspace(1, 1e-5, T + 1)` in both). `T`: see below |
| `final_step` | `"stop"` | `"denoise"` | code: UDLM's sampler stops at `t_end`; Duo's makes one more call there and draws (its default `noise_removal: ancestral`) |
| `sampling_dtype` | `None` (the model's dtype) | `"float64"` | code: `use_float64: False` (UDLM's configuration and LM1B evaluation script), `use_float64: True` (Duo's configuration) |
| Context length | 128 | 1,024 | config (`model_length`) and card. It bounds the length samplers take ([The length bound](mdlm-and-sedd.md#the-length-bound)) |

The default number of steps `T` is a choice of these presets, not a value the publishers fix for every use. For UDLM, 128 is the default of the code's configuration and of its LM1B generation script. For Duo, 1,024 is the paper's base setting: it reports `T` from 8 to 1,024 and its speed-ups relative to 1,024 steps; Duo's code defaults to 1,000 steps. Build another `InterpolatingAncestralSampler` for another number.

For `duo-distilled`, the paper's few-step setting is 8 steps with Greedy-Tail (Section 5.2, Fig. 4): `InterpolatingAncestralSampler(LinearTimeGrid(8, t_end=1e-5), sampling_dtype="float64", final_step="greedy")`, 9 model calls. `dlmkit.methods.duo_distilled_sampler()` returns it. That the sampling is in float64 is from Duo's configuration (the table above), not from that figure.

Not represented: the Duo paper describes a curriculum for training (Section 4 and Appendix C.7). The objective of `duo_method` omits it, and whether the released weights were trained with it is not verified.

## The tokenizers

Neither checkpoint ships a tokenizer.

- `udlm-lm1b`: `bert-base-uncased` (card), 30,522 ids, the vocabulary of `google-bert/bert-base-uncased` (revision looked at: `86b5e0934494bd15c9632b12f734a8a67f723594`). Its special tokens `[PAD]` (0), `[UNK]` (100), `[CLS]` (101), `[SEP]` (102) and `[MASK]` (103) are ordinary states of the uniform process: the prior gives each the same mass, and nothing masks or carries over `[MASK]`.
- `duo`, `duo-distilled`: the cards load GPT-2's tokenizer (`gpt2`, 50,257 ids). The publisher's data code adds a `[PAD]` token when the tokenizer has none, which gives id 50257 and the 50,258 rows of the checkpoints (code). Id 50257 is an ordinary state of the uniform process, not a mask: the prior draws it like any other id. Read GPT-2's tokenizer from `openai-community/gpt2` (revision looked at: `607a30d783dfa663caf39e06633721c8d4cfcd7e`) and add `[PAD]` to reproduce the 50,258 ids.

## Agreement with the publishers' code

Run outside the test suite, each once, with the scripts in `experiments/publisher_agreement/` (its README says what each does and in which environment it runs); the records are committed in its `results/` (the per-sample records of its GPU sampling check, which this page does not quote, are kept outside the repository), and a test checks the figures of the comparisons below against them (the differences, the p-values and the numbers of samples; not the sizes of the inputs or of the logits). The publishers' code is Duo's `s-sahoo/duo` at `9604c0bbf4be87d2700f5165df973f4f987e7aca` (branch `ch-1`) and UDLM's `kuleshov-group/discrete-diffusion-guidance` at `edb0f8c28b7caeb4ea7a06a2fee8d74ab6da1661`, run on the CPU in one of two environments. For the comparison of the networks with the current classes it was a smaller one without transformers, with torch 2.3.1 in the package index's build (for CUDA 12.1, GPUs hidden); its record is `network/results/judgement.json`. For the others it was torch 2.3.1 (CPU build) with transformers 4.38.2. DLMKit's side ran at commit `d138b12`, unless another is named, with torch 2.15.0 and transformers 5.26.0.

- **Networks.** The publishers' DiT (`models/dit.py`) with the published `duo` and `udlm-lm1b` weights, against the networks that `convert_checkpoint` of that commit read, on the CPU in float32, on two rows of 128 random token ids with the time inputs (the total noise) 0.25 and 3.0. The publishers' code imports flash-attn, which needs a GPU. A stand-in package supplies flash-attn's own pure-PyTorch rotary function (its file at v2.7.4.post1, unedited), which Duo's block calls; for UDLM it also replaces flash-attn's two GPU kernels, the Triton rotary kernel by that function and the variable-length attention by PyTorch's scaled dot-product attention (valid for rows of equal length without dropout, the case here). The largest logit difference was 1.2 × 10⁻⁴ for Duo (logits up to 35 in magnitude) and 1.5 × 10⁻⁵ for UDLM (up to 29), and the argmax agreed at every position. `duo-distilled` was not compared.
- **Networks, with the current classes.** The publishers' DiT was run again, since its earlier outputs had not been kept, and compared by [a rule registered before the run](https://github.com/nishide-dev/dlmkit/blob/main/experiments/publisher_agreement/network/registration.md) with `UDLM` and `DUO`, read with `from_pretrained` and bound to `udlm_method` and `duo_method`, at commit `4bb92b6`, on the CPU in float32 with one thread, with the same stand-in for flash-attn. The inputs are pairs of rows with one time per row: 128 tokens of noised text at the times (0.001, 1), (0.25, 0.75) and (0.5, 0.9), 128 random ids at (0.25, 0.75), and for the two Duo checkpoints also 1,024 tokens of noised text. Both networks were given the total noise that DLMKit's method computes, so the publishers' noise schedules were not compared here (the comparison of the sampling chains below covers the time inputs of their loops). All three checkpoints passed in the one run: every element of the logits and of their log-softmax is within the registered tolerance, `2^-10` of the RMS plus `2^-10` of the element. The largest logit difference was at most 2.1 × 10⁻⁵ (`udlm-lm1b`), 7.2 × 10⁻⁴ (`duo`) and 2.1 × 10⁻⁴ (`duo-distilled`), and the most likely token was the same at every position. The largest one of `duo` is on the random ids and is larger than that of the earlier comparison, on other inputs; its cause was not examined. The rule was taken over from another comparison, knowing the earlier values, and is much wider than them. For UDLM the attention is not an independent reference, because the stand-in replaces it. This shows that the networks agree on these inputs within this tolerance; it says nothing about the losses, sampling or the published numbers.
- **Sampling chains.** The publishers' sampling loops (Duo's `generate_samples` with its ancestral step, ending with its ancestral or greedy step; UDLM's `_diffusion_sample` with the settings of its LM1B generation script), called on a deterministic stand-in network that both sides share (not the published weights), against `InterpolatingAncestralSampler` with the presets' settings. Run on the publishers' recorded states, each step's distribution agreed within 3.2 × 10⁻⁷ (Duo, ancestral ending) and 5.0 × 10⁻⁷ (UDLM) in probability, with the same number of network calls and time inputs within 1.3 × 10⁻⁵; Duo's greedy ending gave the publisher's tokens on its last state. Run end to end with 200,000 samples on each side (a vocabulary of 5, three positions, 4 steps), a two-sample chi-square test over the 125 sequences did not separate the two: p = 0.13 (Duo) and p = 0.63 (UDLM).
- **Sampling chains, with the current methods and samplers.** The files recorded from the publishers' loops above were compared again, by [a rule registered before the run](https://github.com/nishide-dev/dlmkit/blob/main/experiments/publisher_agreement/chain/registration.md), with `duo_method` and `udlm_method` and the samplers `duo_sampler`, `duo_distilled_sampler` (the greedy ending) and `udlm_sampler`, run through `sampler.sample` at commit `1de7454` on the CPU, with the records' numbers of steps (8 and 4). The network is again the stand-in, not `UDLM` or `DUO`. For the comparison of the steps, the prior and the draws were replaced by the publishers' recorded states. All five cases passed in the one run: each step's distribution agreed within 3.2 × 10⁻⁷ (Duo, ancestral ending), 1.5 × 10⁻⁷ (Duo, greedy ending) and 5.0 × 10⁻⁷ (UDLM) in probability, with the same number of network calls and time inputs within 1.3 × 10⁻⁵, and the greedy ending gave the publisher's tokens. With 200,000 new samples from DLMKit, the chi-square test did not separate the two sides: p = 0.29 (Duo) and p = 0.22 (UDLM). The bounds were chosen knowing the earlier values. This shows that the methods and the samplers agree with the publishers' loops in these settings, within these bounds; it says nothing about the published weights or networks.
- Not covered: the GPU, bfloat16 and flash-attn's GPU kernels; other inputs, lengths and settings; the published weights inside a sampling chain; any published number.

## Not verified

- The networks against the publishers' on a GPU, in bfloat16, with flash-attn's GPU kernels, and on other inputs (the comparisons above are on the CPU in float32 with the stated substitutions).
- Any published number beyond the four compared in the three registered comparisons (Duo's OpenWebText bound; Duo's generative perplexity and entropy at 128 steps; UDLM's LM1B bound): the other perplexities, generative perplexities and entropies, and the distilled model's results.
- Whether the published numbers were produced with these Hub weights.
- Which distillation round and algorithm produced `duo-distilled`.
- Duo's code can keep the first position clean during training (an `ignore_bos` option of its uniform process, `False` in the code's algorithm configurations); whether the published Duo weights were trained with it is not known. `duo_method` does not keep any position clean.
- The GPU and any precision other than float32.
