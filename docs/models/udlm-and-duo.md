# UDLM and Duo

This page covers the presets `udlm_config` and `duo_config` and the published UDLM and Duo checkpoints that `convert_checkpoint` reads: the repositories, what the presets fix and where each value comes from, the tokenizers, and what has not been checked. It is for anyone who loads these checkpoints or trains a model of the same kind.

Status: implemented, unreleased. The checkpoints are read and their tensors are renamed into the presets' models. Their outputs have not been compared with the publishers' code, and no number published for UDLM or Duo has been compared with DLMKit's. Nothing here says that DLMKit reproduces the papers' results.

What was run on the published files: the three files were downloaded at the pinned revisions, and on the CPU each was checked for its size and SHA-256, converted with `convert_checkpoint`, and run forward once (finite log-probabilities that sum to one). No output was compared with anything. The test is marked `published_files` and is skipped unless `DLMKIT_PUBLISHED_FILES` names a directory that holds the files in the Hugging Face cache layout (`pretrained/models--<owner>--<name>/snapshots/<revision>/model.safetensors`); with it set, a missing file fails:

```bash
DLMKIT_PUBLISHED_FILES=<directory> uv run pytest -m published_files
```

The two methods are UDLM (Schiff et al., "Simple Guidance Mechanisms for Discrete Diffusion Models", arXiv:2412.10193) and Duo (Sahoo et al., "The Diffusion Duality", arXiv:2506.10892). Both use uniform diffusion and read the network's output with the plug-in reverse step (["The plug-in reading of UDLM and Duo"](../discrete-diffusion.md#37-the-plug-in-reading-of-udlm-and-duo)).

## The checkpoints

| Name for `convert_checkpoint` | Repository | Pinned revision | Preset | `model.safetensors` (bytes, SHA-256) |
|---|---|---|---|---|
| `udlm-lm1b` | `kuleshov-group/udlm-lm1b` | `00dfee2a0578719ea93739884173d4393906a8fd` | `udlm_config()` | 557,185,800, `066245589f1e513300f3b0a6dcb253fdefbf6db3058c6b1e52918dec177dc189` |
| `duo` | `s-sahoo/duo` | `ef8ad7a25a4bf9624306230913dd7ae5cb2a00bd` | `duo_config()` | 678,522,728, `c9e98629579f5dc7c7fcf15cd10c66f585fd6cfa31a9ce4ac09255bc84ec9ad3` |
| `duo-distilled` | `s-sahoo/duo-distilled` | `08ee71faabfc0e2eaaa6cb1833ed3a486931ef2b` | `duo_config()` | 678,522,728, `c4b66c48780483f7079e47b1a56e6245a12d83057533455f447e822ef20fe93f` |

The revisions, sizes and hashes are read from the Hub's metadata of each repository (the hash is the one the Hub records for the file). Download a repository at its revision and pass the directory:

```python downloads
from huggingface_hub import snapshot_download

from dlmkit.models import convert_checkpoint

path = snapshot_download(
    "s-sahoo/duo", revision="ef8ad7a25a4bf9624306230913dd7ae5cb2a00bd"
)
model = convert_checkpoint("duo", path)
```

`duo-distilled` holds weights only: its model card does not say which distillation round or which algorithm produced them, and DLMKit does not know either. The paper reports five rounds of its distillation (Section 5.2 and its tables); which of them, if any, these weights are is not known. No result of the distilled model is compared here or planned in this form.

What the files hold, read from their safetensors headers at the pinned revisions: 131 float32 tensors each. `duo` and `duo-distilled` have the same names, shapes and dtypes. `udlm-lm1b` differs from them only in the vocabulary dimension of `backbone.vocab_embed.embedding`, `backbone.output_layer.linear.weight` and `backbone.output_layer.linear.bias` (30,522 against 50,258). All three hold the time-conditioning tensors (`backbone.sigma_map.*`, and `adaLN_modulation` in every block and in the output layer) and the rotary buffer `backbone.rotary_emb.inv_freq`.

The conversion is that of `mdlm-owt` (the `backbone.` prefix; `vocab_embed.embedding` becomes the DDiT's `embedding.weight`, `output_layer.linear.*` its `head.*`, the other names keep theirs under `backbone`). 130 tensors are loaded. The rotary buffer is required, compared with `1 / 10000^(2j / d)` and dropped, as for the other DDiT checkpoints. The stored buffers of the three files are equal bit for bit to that expression computed in float32 on the CPU (read with a range request on each file's bytes), and the presets select it with `rotary_frequencies="reciprocal"` (["BD3-LMs"](bd3lm.md) explains why the expression matters).

## What the presets fix, and where each value comes from

The sources are marked as follows: "paper" (the arXiv versions above), "code" (the publishers' code at a pinned commit: UDLM's `kuleshov-group/discrete-diffusion-guidance` at `edb0f8c28b7caeb4ea7a06a2fee8d74ab6da1661`, Duo's `s-sahoo/duo` at `9604c0bbf4be87d2700f5165df973f4f987e7aca`, branch `ch-1`), "config" (the checkpoint's `config.json` at the pinned revision), "header" (the checkpoint's safetensors header) and "card" (the model card at the pinned revision). DLMKit's tests do not run the publishers' code.

| Value | `udlm_config` | `duo_config` | Source |
|---|---|---|---|
| Network | `DDiTConfig(hidden_size=768, num_layers=12, num_heads=12, cond_dim=128, dropout=0.1)` | the same | config (`hidden_dim`, `n_blocks`, `n_heads`, `cond_dim`, `dropout`) and header |
| `vocab_size` | 30,522 | 50,258 | config and header |
| `time_conditioning=True` | yes | yes | UDLM: config. Duo: its `config.json` has no such field; the header holds the `sigma_map` tensors, the network code in the repository always applies them, and the code's algorithm configuration sets `time_conditioning: True` |
| `time_input="total_noise"` | yes | yes | code: both pass `−log α_t` to the network |
| `rotary_frequencies="reciprocal"` | yes | yes | code and the repositories' network code (`1 / base^(2j / d)`), and the stored buffers (above) |
| `UniformDiffusion(LogLinearInterpolatingSchedule(eps=1e-3), V)` | `V` = 30,522 | `V` = 50,258 | code: `α_t = 1 − (1 − 10⁻³) t` (UDLM's `LogLinearNoise`, Duo's `LogLinear`, which fixes `ε` itself) |
| `PlugInParameterization()` | yes | yes | paper (UDLM equation (15), Duo equation (5)) and code |
| `ScoreEntropyObjective(UniformTimeSampler(eps=1e-3, low_discrepancy=True), score_from="log_score")` | yes | yes | UDLM's loss written as score entropy (["Discrete diffusion"](../discrete-diffusion.md), section 6); the time floor and the stratified draw: code (`sampling_eps: 1e-3`, `antithetic_sampling: True`) |
| Sampling grid `LinearTimeGrid(T, t_end=1e-5)` | `T` = 128 | `T` = 1,024 | `t_end`: code (`linspace(1, 1e-5, T + 1)` in both). `T`: see below |
| `final_step` | `"stop"` | `"denoise"` | code: UDLM's sampler stops at `t_end`; Duo's makes one more call there and draws (its default `noise_removal: ancestral`) |
| `sampling_dtype` | `None` (the model's dtype) | `"float64"` | code: `use_float64: False` (UDLM's configuration and LM1B evaluation script), `use_float64: True` (Duo's configuration) |
| Context length | 128 | 1,024 | config (`model_length`) and card. Not set by the presets, as in `mdlm_config` and `sedd_config`: samplers do not bound the length unless `max_position_embeddings` is given as a network option |

The default number of steps `T` is a choice of these presets, not a value the publishers fix for every use. For UDLM, 128 is the default of the code's configuration and of its LM1B generation script. For Duo, 1,024 is the paper's base setting: it reports `T` from 8 to 1,024 and its speed-ups relative to 1,024 steps; Duo's code defaults to 1,000 steps. Give another sampler with `sampler=` or by setting `model.config.sampler`.

For `duo-distilled`, the paper's few-step setting is 8 steps with Greedy-Tail (Section 5.2, Fig. 4): `InterpolatingAncestralSampler(LinearTimeGrid(8, t_end=1e-5), sampling_dtype="float64", final_step="greedy")`, 9 model calls.

Not represented: the Duo paper describes a curriculum for training (Section 4 and Appendix C.7). The preset's objective omits it, and whether the released weights were trained with it is not verified.

## The tokenizers

Neither checkpoint ships a tokenizer.

- `udlm-lm1b`: `bert-base-uncased` (card), 30,522 ids, the vocabulary of `google-bert/bert-base-uncased` (revision looked at: `86b5e0934494bd15c9632b12f734a8a67f723594`). Its special tokens `[PAD]` (0), `[UNK]` (100), `[CLS]` (101), `[SEP]` (102) and `[MASK]` (103) are ordinary states of the uniform process: the prior gives each the same mass, and nothing masks or carries over `[MASK]`.
- `duo`, `duo-distilled`: the cards load GPT-2's tokenizer (`gpt2`, 50,257 ids). The publisher's data code adds a `[PAD]` token when the tokenizer has none, which gives id 50257 and the 50,258 rows of the checkpoints (code). Id 50257 is an ordinary state of the uniform process, not a mask: the prior draws it like any other id. Read GPT-2's tokenizer from `openai-community/gpt2` (revision looked at: `607a30d783dfa663caf39e06633721c8d4cfcd7e`) and add `[PAD]` to reproduce the 50,258 ids.

## Not verified

- The outputs of the converted networks against the publishers' code (the publishers' network code imports `flash_attn`; the comparison has not been run).
- Any published number: perplexities, generative perplexities, entropies, or the distilled model's results.
- Whether the published numbers were produced with these Hub weights.
- Which distillation round and algorithm produced `duo-distilled`.
- Duo's code can keep the first position clean during training (an `ignore_bos` option of its uniform process, `False` in the code's algorithm configurations); whether the published Duo weights were trained with it is not known. The preset does not keep any position clean.
- The GPU and any precision other than float32.
